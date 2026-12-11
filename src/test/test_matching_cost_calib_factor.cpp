#include <random>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/slam/PriorFactor.h>

#include <gtsam_points/config.hpp>
#include <gtsam_points/features/covariance_estimation.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_cpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/factors/integrated_matching_cost_calib_factor.hpp>
#include <gtsam_points/optimizers/levenberg_marquardt_ext.hpp>

#ifdef GTSAM_POINTS_USE_CUDA
#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#endif

using gtsam::symbol_shorthand::E;
using gtsam::symbol_shorthand::X;

namespace {

gtsam_points::PointCloudCPU::Ptr make_room_cloud(std::mt19937& rng, int n_per_plane = 600) {
  std::uniform_real_distribution<double> u(-4.0, 4.0);
  std::vector<Eigen::Vector4d> pts;
  pts.reserve(static_cast<size_t>(n_per_plane) * 3);

  for (int i = 0; i < n_per_plane; ++i) {
    pts.emplace_back(u(rng), u(rng), -1.0, 1.0);  // floor
    pts.emplace_back(3.5, u(rng), u(rng), 1.0);   // +x wall
    pts.emplace_back(u(rng), 3.5, u(rng), 1.0);   // +y wall
  }

  auto covs = gtsam_points::estimate_covariances(pts);
  auto cloud = std::make_shared<gtsam_points::PointCloudCPU>();
  cloud->add_points(pts);
  cloud->add_covs(covs);
  return cloud;
}

gtsam_points::PointCloudCPU::Ptr transform_cloud(const gtsam_points::PointCloudCPU& src, const gtsam::Pose3& T) {
  const Eigen::Matrix4d M = T.matrix();
  std::vector<Eigen::Vector4d> pts(src.size());
  std::vector<Eigen::Matrix4d> covs(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    pts[i] = M * src.points[i];
    covs[i] = M * src.covs[i] * M.transpose();
  }
  auto dst = std::make_shared<gtsam_points::PointCloudCPU>();
  dst->add_points(pts);
  dst->add_covs(covs);
  return dst;
}

void check_finite_diff_gradient(
  const gtsam::NonlinearFactor& factor,
  const gtsam::Values& values,
  const gtsam::KeyVector& keys,
  double tol = 1e-4) {
  // Linearize once at the operating point; correspondences remain fixed during finite-diff
  // Note: gtsam_points factors return error = r^T M r (factor of 2 relative to 0.5 * r^T M r).
  auto gf = std::dynamic_pointer_cast<gtsam::HessianFactor>(factor.linearize(values));
  ASSERT_NE(gf, nullptr);

  const gtsam::Vector grad_ana = -gf->linearTerm();
  gtsam::Vector grad_num(grad_ana.size());

  const double eps = 1e-6;
  int offset = 0;
  for (const auto key : keys) {
    const gtsam::Pose3 base = values.at<gtsam::Pose3>(key);
    for (int k = 0; k < 6; ++k) {
      gtsam::Vector6 d = gtsam::Vector6::Zero();
      d[k] = eps;

      gtsam::Values vp = values;
      vp.update(key, base.retract(d));
      gtsam::Values vm = values;
      vm.update(key, base.retract(-d));

      grad_num[offset + k] = 0.5 * (factor.error(vp) - factor.error(vm)) / (2.0 * eps);
    }
    offset += 6;
  }

  const double norm_num = grad_num.norm();
  ASSERT_GT(norm_num, 1e-8);
  const double rel_err = (grad_ana - grad_num).norm() / norm_num;
  EXPECT_LT(rel_err, tol) << "grad_ana: " << grad_ana.transpose() << "\ngrad_num: " << grad_num.transpose();
}

}  // namespace

TEST(MatchingCostCalibFactorTest, BinaryAndUnaryFiniteDiffJacobian) {
  std::mt19937 rng(42);
  auto world_cloud = make_room_cloud(rng, 400);

  const gtsam::Pose3 T_i(gtsam::Rot3::Ypr(0.25, -0.15, 0.10), gtsam::Point3(0.4, -0.2, 0.1));
  const gtsam::Pose3 T_j(gtsam::Rot3::Ypr(0.32, -0.10, 0.14), gtsam::Point3(0.65, -0.35, 0.18));
  const gtsam::Pose3 T_c(gtsam::Rot3::Ypr(0.05, -0.04, 0.03), gtsam::Point3(0.12, -0.08, 0.25));

  auto target_cloud = transform_cloud(*world_cloud, (T_i * T_c).inverse());
  auto source_cloud = transform_cloud(*world_cloud, (T_j * T_c).inverse());

  auto target_voxels = std::make_shared<gtsam_points::GaussianVoxelMapCPU>(0.5);
  target_voxels->insert(*target_cloud);

  // Perturb T_c slightly so residuals and gradients are non-zero
  const gtsam::Pose3 T_c_pert = T_c.retract((gtsam::Vector6() << 0.02, -0.015, 0.01, 0.02, -0.01, 0.015).finished());

  // 1. Binary mode: (X(0), X(1), E(0))
  {
    auto vgicp = std::make_shared<gtsam_points::IntegratedVGICPFactor>(X(0), X(1), target_voxels, source_cloud);
    auto calib_factor = std::make_shared<gtsam_points::IntegratedMatchingCostCalibFactor>(vgicp, E(0));

    gtsam::Values vals;
    vals.insert(X(0), T_i);
    vals.insert(X(1), T_j);
    vals.insert(E(0), T_c_pert);

    check_finite_diff_gradient(*calib_factor, vals, {X(0), X(1), E(0)});
  }

  // 2. Unary mode with fixed_target_in_sensor_frame = true: (X(1), E(0))
  {
    const gtsam::Pose3 T_target_sensor = T_i * T_c;
    auto vgicp = std::make_shared<gtsam_points::IntegratedVGICPFactor>(T_target_sensor, X(1), target_voxels, source_cloud);
    auto calib_factor = std::make_shared<gtsam_points::IntegratedMatchingCostCalibFactor>(vgicp, E(0), true);

    gtsam::Values vals;
    vals.insert(X(1), T_j);
    vals.insert(E(0), T_c_pert);

    check_finite_diff_gradient(*calib_factor, vals, {X(1), E(0)});
  }

  // 3. Unary mode with fixed_target_in_sensor_frame = false: (X(1), E(0))
  {
    auto vgicp = std::make_shared<gtsam_points::IntegratedVGICPFactor>(T_i, X(1), target_voxels, source_cloud);
    auto calib_factor = std::make_shared<gtsam_points::IntegratedMatchingCostCalibFactor>(vgicp, E(0), false);

    gtsam::Values vals;
    vals.insert(X(1), T_j);
    vals.insert(E(0), T_c_pert);

    check_finite_diff_gradient(*calib_factor, vals, {X(1), E(0)});
  }
}

TEST(MatchingCostCalibFactorTest, MultiMotionExtrinsicConvergence) {
  std::mt19937 rng(11);
  auto world_cloud = make_room_cloud(rng, 700);

  const gtsam::Pose3 T_calib_true(gtsam::Rot3::Ypr(0.05, -0.04, 0.03), gtsam::Point3(0.08, -0.05, 0.22));

  // Non-collinear 3D motions so all 6 extrinsic DOFs are observable
  const std::vector<gtsam::Pose3> body_poses = {
    gtsam::Pose3::Identity(),
    gtsam::Pose3(gtsam::Rot3::Ypr(0.35, 0.15, -0.10), gtsam::Point3(0.4, 0.2, 0.05)),
    gtsam::Pose3(gtsam::Rot3::Ypr(-0.22, -0.18, 0.20), gtsam::Point3(-0.3, 0.35, -0.08)),
    gtsam::Pose3(gtsam::Rot3::Ypr(0.10, -0.25, -0.22), gtsam::Point3(0.15, -0.30, 0.15)),
  };

  auto target_cloud = transform_cloud(*world_cloud, (body_poses[0] * T_calib_true).inverse());
  auto target_voxels = std::make_shared<gtsam_points::GaussianVoxelMapCPU>(0.5);
  target_voxels->insert(*target_cloud);

  gtsam::NonlinearFactorGraph graph;
  auto prior_noise = gtsam::noiseModel::Isotropic::Sigma(6, 1e-4);
  for (size_t i = 0; i < body_poses.size(); ++i) {
    graph.add(gtsam::PriorFactor<gtsam::Pose3>(X(i), body_poses[i], prior_noise));
  }

  for (size_t i = 1; i < body_poses.size(); ++i) {
    auto src_cloud = transform_cloud(*world_cloud, (body_poses[i] * T_calib_true).inverse());
    auto vgicp = std::make_shared<gtsam_points::IntegratedVGICPFactor>(X(0), X(i), target_voxels, src_cloud);
    graph.add(std::make_shared<gtsam_points::IntegratedMatchingCostCalibFactor>(vgicp, E(0)));
  }

  gtsam::Values init;
  for (size_t i = 0; i < body_poses.size(); ++i) {
    init.insert(X(i), body_poses[i]);
  }
  init.insert(E(0), gtsam::Pose3::Identity());

  gtsam_points::LevenbergMarquardtExtParams params;
  params.maxIterations = 30;
  gtsam_points::LevenbergMarquardtOptimizerExt optimizer(graph, init, params);
  const gtsam::Values result = optimizer.optimize();

  const gtsam::Pose3 T_calib_est = result.at<gtsam::Pose3>(E(0));
  const gtsam::Vector6 err = gtsam::Pose3::Logmap(T_calib_true.between(T_calib_est));
  EXPECT_LT(err.head<3>().norm(), 5e-3);
  EXPECT_LT(err.tail<3>().norm(), 5e-3);
}

#ifdef GTSAM_POINTS_USE_CUDA
TEST(MatchingCostCalibFactorTest, GPUFiniteDiffJacobian) {
  std::mt19937 rng(42);
  auto world_cloud = make_room_cloud(rng, 400);

  const gtsam::Pose3 T_i(gtsam::Rot3::Ypr(0.25, -0.15, 0.10), gtsam::Point3(0.4, -0.2, 0.1));
  const gtsam::Pose3 T_j(gtsam::Rot3::Ypr(0.32, -0.10, 0.14), gtsam::Point3(0.65, -0.35, 0.18));
  const gtsam::Pose3 T_c(gtsam::Rot3::Ypr(0.05, -0.04, 0.03), gtsam::Point3(0.12, -0.08, 0.25));

  auto target_cpu = transform_cloud(*world_cloud, (T_i * T_c).inverse());
  auto source_cpu = transform_cloud(*world_cloud, (T_j * T_c).inverse());
  auto source_gpu = gtsam_points::PointCloudGPU::clone(*source_cpu);

  auto target_voxels = std::make_shared<gtsam_points::GaussianVoxelMapGPU>(0.5);
  target_voxels->insert(*target_cpu);

  const gtsam::Pose3 T_c_pert = T_c.retract((gtsam::Vector6() << 0.02, -0.015, 0.01, 0.02, -0.01, 0.015).finished());

  auto vgicp_gpu = std::make_shared<gtsam_points::IntegratedVGICPFactorGPU>(X(0), X(1), E(0), target_voxels, source_gpu);
  gtsam::Values vals;
  vals.insert(X(0), T_i);
  vals.insert(X(1), T_j);
  vals.insert(E(0), T_c_pert);

  check_finite_diff_gradient(*vgicp_gpu, vals, {X(0), X(1), E(0)}, 1e-2);
}
#endif
