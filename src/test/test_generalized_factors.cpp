// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/slam/PriorFactor.h>

#include <gtsam_points/factors/smart_geometry_factor.hpp>
#include <gtsam_points/factors/registration_factor.hpp>

#include <cmath>
#include <random>
#include <vector>

using namespace gtsam;
using namespace gtsam_points;

namespace {

template <class POSE>
void checkGeometryDerivatives(const SmartGeometryFactor<POSE>& factor, const Values& values, double grad_tol = 1e-6, double hess_tol = 1e-5) {
  constexpr int DoF = SmartGeometryFactor<POSE>::DoF;
  const KeyVector& keys = factor.keys();
  const size_t K = keys.size();
  const int total_dof = static_cast<int>(K) * DoF;

  const auto gf = gtsam_points::dynamic_pointer_cast<HessianFactor>(factor.linearize(values));
  ASSERT_NE(gf, nullptr);

  const Matrix info = gf->augmentedInformation();
  const Matrix H_ana = info.topLeftCorner(total_dof, total_dof);
  const Vector grad_ana = -info.topRightCorner(total_dof, 1);

  auto evalAt = [&](const Vector& xi) {
    Values perturbed = values;
    for (size_t k = 0; k < K; ++k) {
      const POSE p = values.at<POSE>(keys[k]);
      perturbed.update(keys[k], p.retract(xi.segment<DoF>(static_cast<int>(k) * DoF)));
    }
    return factor.error(perturbed);
  };

  const double eps_g = 1e-6;
  const double eps_h = 1e-4;
  const double e0 = evalAt(Vector::Zero(total_dof));
  Vector grad_num = Vector::Zero(total_dof);
  Matrix H_num = Matrix::Zero(total_dof, total_dof);

  for (int i = 0; i < total_dof; ++i) {
    Vector ei = Vector::Zero(total_dof);
    ei[i] = eps_g;
    grad_num[i] = (evalAt(ei) - evalAt(-ei)) / (2.0 * eps_g);

    Vector hi = Vector::Zero(total_dof);
    hi[i] = eps_h;
    H_num(i, i) = (evalAt(hi) - 2.0 * e0 + evalAt(-hi)) / (eps_h * eps_h);

    for (int j = i + 1; j < total_dof; ++j) {
      Vector hj = Vector::Zero(total_dof);
      hj[j] = eps_h;
      const double hij = (evalAt(hi + hj) - evalAt(hi - hj) - evalAt(-hi + hj) + evalAt(-hi - hj)) /
                         (4.0 * eps_h * eps_h);
      H_num(i, j) = hij;
      H_num(j, i) = hij;
    }
  }

  const double grad_rel = (grad_ana - grad_num).cwiseAbs().maxCoeff() / std::max(1.0, grad_num.cwiseAbs().maxCoeff());
  const double hess_rel = (H_ana - H_num).cwiseAbs().maxCoeff() / std::max(1.0, H_num.cwiseAbs().maxCoeff());
  EXPECT_LT(grad_rel, grad_tol);
  EXPECT_LT(hess_rel, hess_tol);
}

}  // namespace

TEST(SmartGeometryFactorTest, NumericalDerivatives3D) {
  std::mt19937 rng(42);
  std::normal_distribution<double> noise(0.0, 0.15);
  std::uniform_real_distribution<double> uni(-2.0, 2.0);

  Values values;
  for (int k = 0; k < 4; ++k) {
    Vector6 xi;
    xi << 0.2 * k - 0.1, -0.15 * k + 0.05, 0.1 * k, 1.0 * k, -0.5 * k, 0.3 * k;
    values.insert(k, Pose3::Expmap(xi));
  }

  auto plane = SmartGeometryFactor3D::Plane(2.5, /*project_psd=*/false);
  for (int k = 0; k < 4; ++k) {
    const Pose3 p = values.at<Pose3>(k);
    for (int i = 0; i < 25; ++i) {
      plane->add(p.transformTo(Point3(uni(rng), uni(rng), noise(rng))), k);
    }
  }
  checkGeometryDerivatives(*plane, values);

  // Degenerate edge (exact lambda_0 == lambda_1)
  auto deg_edge = SmartGeometryFactor3D::Edge(1.5, /*project_psd=*/false);
  for (int k = 0; k < 4; ++k) {
    const Pose3 p = values.at<Pose3>(k);
    const double z = -2.0 + 1.3 * k;
    for (int s = 0; s < 4; ++s) {
      const double ang = s * M_PI * 0.5;
      deg_edge->add(p.transformTo(Point3(0.1 * std::cos(ang), 0.1 * std::sin(ang), z)), k);
    }
  }
  checkGeometryDerivatives(*deg_edge, values);
}

TEST(SmartGeometryFactorTest, NumericalDerivatives2D) {
  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 0.1);
  std::uniform_real_distribution<double> uni(-2.0, 2.0);

  Values values;
  values.insert(0, Pose2(0.0, 0.0, 0.0));
  values.insert(1, Pose2(0.8, -0.4, 0.2));
  values.insert(2, Pose2(1.6, -0.8, 0.45));

  auto line = SmartGeometryFactor2D::Line2D(3.0, /*project_psd=*/false);
  for (int k = 0; k < 3; ++k) {
    const Pose2 p = values.at<Pose2>(k);
    for (int i = 0; i < 20; ++i) {
      line->add(p.transformTo(Point2(uni(rng), noise(rng))), k);
    }
  }
  checkGeometryDerivatives(*line, values);
}

TEST(SmartGeometryFactorTest, OptimizationLMAndISAM2) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> uni(-3.0, 3.0);
  std::normal_distribution<double> pnoise(0.0, 0.08);

  constexpr int K = 4;
  std::vector<Pose3> gt(K);
  for (int k = 0; k < K; ++k) {
    Vector6 xi;
    xi << 0.1 * k, -0.12 * k, 0.15 * k, 1.2 * k, 0.4 * k, -0.3 * k;
    gt[k] = Pose3::Expmap(xi);
  }

  NonlinearFactorGraph graph;
  Values initial;
  graph.addPrior(0, gt[0], noiseModel::Isotropic::Sigma(6, 1e-5));
  initial.insert(0, gt[0]);
  for (int k = 1; k < K; ++k) {
    Vector6 pert;
    for (int a = 0; a < 6; ++a) pert[a] = pnoise(rng);
    initial.insert(k, gt[k].retract(pert));
  }

  for (int p = 0; p < 3; ++p) {
    auto factor = SmartGeometryFactor3D::Plane(10.0, /*project_psd=*/true);
    for (int k = 0; k < K; ++k) {
      for (int i = 0; i < 30; ++i) {
        Point3 pw(uni(rng), uni(rng), uni(rng));
        pw[p] = 0.0;
        factor->add(gt[k].transformTo(pw), k);
      }
    }
    graph.add(factor);
  }

  LevenbergMarquardtOptimizer lm(graph, initial);
  Values lm_res = lm.optimize();
  for (int k = 1; k < K; ++k) {
    EXPECT_LT(gt[k].localCoordinates(lm_res.at<Pose3>(k)).norm(), 1e-4);
  }

  ISAM2Params isam_params;
  isam_params.relinearizeThreshold = 0.01;
  isam_params.relinearizeSkip = 1;
  ISAM2 isam(isam_params);
  isam.update(graph, initial);
  for (int it = 0; it < 5; ++it) isam.update();
  Values isam_res = isam.calculateEstimate();
  for (int k = 1; k < K; ++k) {
    EXPECT_LT(gt[k].localCoordinates(isam_res.at<Pose3>(k)).norm(), 1e-3);
  }
}

TEST(RegistrationFactorTest, NumericalGradient3D) {
  std::mt19937 rng(99);
  std::uniform_real_distribution<double> uni(-3.0, 3.0);

  const Pose3 T_t = Pose3::Expmap((Vector6() << 0.1, -0.2, 0.15, 1.0, -0.5, 0.3).finished());
  const Pose3 T_s = Pose3::Expmap((Vector6() << -0.15, 0.25, -0.1, 1.4, -0.2, 0.8).finished());

  std::vector<RegistrationFactor3D::Correspondence> p2pl;
  for (int i = 0; i < 30; ++i) {
    Point3 ps(uni(rng), uni(rng), uni(rng));
    Point3 pt(uni(rng), uni(rng), uni(rng));
    Point3 n(uni(rng), uni(rng), uni(rng));
    p2pl.push_back(RegistrationFactor3D::Correspondence::PointToPlane(ps, pt, n));
  }

  RegistrationFactor3D factor(0, 1, p2pl, /*huber_delta=*/0.2);
  Values values;
  values.insert(0, T_t);
  values.insert(1, T_s);

  const auto gf = gtsam_points::dynamic_pointer_cast<HessianFactor>(factor.linearize(values));
  ASSERT_NE(gf, nullptr);
  const Vector grad_ana = -gf->augmentedInformation().topRightCorner(12, 1);

  const double eps = 1e-6;
  Vector grad_num = Vector::Zero(12);
  for (int a = 0; a < 6; ++a) {
    Vector6 d = Vector6::Zero();
    d[a] = eps;

    Values vp0 = values, vm0 = values;
    vp0.update(0, T_t.retract(d));
    vm0.update(0, T_t.retract(-d));
    grad_num[a] = (factor.error(vp0) - factor.error(vm0)) / (2.0 * eps);

    Values vp1 = values, vm1 = values;
    vp1.update(1, T_s.retract(d));
    vm1.update(1, T_s.retract(-d));
    grad_num[6 + a] = (factor.error(vp1) - factor.error(vm1)) / (2.0 * eps);
  }

  const double rel = (grad_ana - grad_num).cwiseAbs().maxCoeff() / std::max(1.0, grad_num.cwiseAbs().maxCoeff());
  EXPECT_LT(rel, 1e-6);
}

TEST(RegistrationFactorTest, GICPOptimization3DAndUnary2D) {
  std::mt19937 rng(99);
  std::uniform_real_distribution<double> uni(-3.0, 3.0);

  const Pose3 T0 = Pose3::Identity();
  const Pose3 T1_gt(Rot3::RzRyRx(0.2, -0.15, 0.3), Point3(1.5, -0.7, 0.4));
  const Pose3 T1_init = T1_gt.retract((Vector6() << 0.1, -0.08, 0.09, 0.2, -0.15, 0.12).finished());

  std::vector<RegistrationFactor3D::Correspondence> gicp_corrs;
  for (int i = 0; i < 40; ++i) {
    Point3 ps(uni(rng), uni(rng), uni(rng));
    Point3 pt = T1_gt.transformFrom(ps);
    Vector3 n(uni(rng), uni(rng), uni(rng));
    n.normalize();
    Matrix3 cov_t = Matrix3::Identity() - 0.99 * (n * n.transpose());
    Vector3 n_s = T1_gt.rotation().unrotate(n);
    Matrix3 cov_s = Matrix3::Identity() - 0.99 * (n_s * n_s.transpose());
    gicp_corrs.push_back(RegistrationFactor3D::Correspondence::GICP(ps, cov_s, pt, cov_t));
  }

  NonlinearFactorGraph graph;
  graph.addPrior(0, T0, noiseModel::Isotropic::Sigma(6, 1e-6));
  graph.add(gtsam_points::make_shared_ptr<RegistrationFactor3D>(0, 1, gicp_corrs, /*huber_delta=*/0.5));

  Values initial;
  initial.insert(0, T0);
  initial.insert(1, T1_init);

  LevenbergMarquardtOptimizer opt(graph, initial);
  Values res = opt.optimize();
  EXPECT_LT(T1_gt.localCoordinates(res.at<Pose3>(1)).norm(), 1e-5);

  // 2D Unary Point-to-Point test
  const Pose2 T2_0(0.5, -0.3, 0.2);
  const Pose2 T2_1_gt(1.8, 0.6, -0.35);
  const Pose2 Delta2_gt = T2_0.between(T2_1_gt);
  std::vector<RegistrationFactor2D::Correspondence> corrs2d;
  for (int i = 0; i < 20; ++i) {
    Point2 ps(uni(rng), uni(rng));
    corrs2d.push_back(RegistrationFactor2D::Correspondence::PointToPoint(ps, Delta2_gt.transformFrom(ps)));
  }
  NonlinearFactorGraph g2;
  g2.add(gtsam_points::make_shared_ptr<RegistrationFactor2D>(T2_0, 1, corrs2d));
  Values init2;
  init2.insert(1, T2_1_gt.retract(Vector3(0.15, -0.12, 0.1)));
  Values res2 = LevenbergMarquardtOptimizer(g2, init2).optimize();
  EXPECT_LT(T2_1_gt.localCoordinates(res2.at<Pose2>(1)).norm(), 1e-5);
}
