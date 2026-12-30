// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/linear/VectorValues.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_points/factors/stateless_icp_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace {
using namespace gtsam_points;
using gtsam::Pose3;
using gtsam::Point3;
using gtsam::Rot3;

auto cloud(std::initializer_list<Eigen::Vector3d> coordinates) {
  return std::make_shared<PointCloudCPU>(std::vector<Eigen::Vector3d>(coordinates));
}
auto translated(double x) {
  return Pose3(Rot3(), Point3(x, 0, 0));
}
auto unary_values(double x) {
  gtsam::Values values;
  values.insert(7, translated(x));
  return values;
}
auto zero_delta(std::initializer_list<gtsam::Key> keys) {
  gtsam::VectorValues delta;
  for (const auto key : keys) delta.insert(key, gtsam::Vector6::Zero());
  return delta;
}
}  // namespace

TEST(StatelessICP, DeterministicAndClippedObjective) {
  const auto target = cloud({{0, 0, 0}, {3, 0, 0}});
  const auto source = cloud({{0, 0, 0}});
  StatelessICPFactor factor(Pose3::Identity(), 7, target, source, 1.0);
  const auto a = unary_values(0.2), b = unary_values(2.8), far = unary_values(1.5);
  EXPECT_NEAR(factor.error(a), 0.02, 1e-12);
  EXPECT_NEAR(factor.error(b), 0.02, 1e-12);
  EXPECT_DOUBLE_EQ(factor.error(far), 0.5);
  const auto H1 = factor.linearize(a);
  EXPECT_DOUBLE_EQ(factor.linearize(far)->error(zero_delta({7})), 0.5);
  EXPECT_DOUBLE_EQ(factor.linearize(unary_values(1.0))->error(zero_delta({7})), 0.5);
  EXPECT_NEAR(factor.error(a), 0.02, 1e-12);
  EXPECT_TRUE(H1->equals(*factor.linearize(a), 1e-12));

  for (const auto& values : {a, b, far, unary_values(1.0)}) {
    EXPECT_DOUBLE_EQ(factor.error(values), factor.linearize(values)->error(zero_delta({7})));
  }
  auto outlier_delta = zero_delta({7});
  outlier_delta.at(7) = gtsam::Vector6::Ones();
  EXPECT_DOUBLE_EQ(factor.linearize(far)->error(outlier_delta), 0.5);
  EXPECT_DOUBLE_EQ(factor.linearize(unary_values(1.0))->error(outlier_delta), 0.5);
  EXPECT_DOUBLE_EQ(factor.error(unary_values(1.0)), 0.5);

  target->points[0].x() = 100.0;
  source->points[0].x() = 100.0;
  EXPECT_NEAR(factor.error(a), 0.02, 1e-12);
  EXPECT_TRUE(factor.equals(*factor.clone()));
}

TEST(StatelessICP, EmptyTargetAndSource) {
  const auto empty = std::make_shared<PointCloudCPU>();
  const auto source = cloud({{0, 0, 0}, {1, 0, 0}});
  const StatelessICPFactor factor(Pose3(), 7, empty, source, 2.0);
  EXPECT_DOUBLE_EQ(factor.error(unary_values(0)), 4.0);
  EXPECT_DOUBLE_EQ(factor.linearize(unary_values(0))->error(zero_delta({7})), 4.0);
  const StatelessICPFactor no_source(Pose3(), 7, source, empty);
  EXPECT_DOUBLE_EQ(no_source.error(unary_values(0)), 0.0);
  EXPECT_THROW(StatelessICPFactor(Pose3(), 7, source, empty, 0.0), std::invalid_argument);
}

TEST(StatelessICP, AnalyticBinaryJacobian) {
  const auto target = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}});
  const auto source = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}, {10, 10, 10}});
  // Reverse-sorted keys also exercise Hessian block ordering.
  const StatelessICPFactor factor(7, 2, target, source, 2.0);
  const Pose3 target_pose(Rot3::RzRyRx(0.04, -0.03, 0.05), Point3(0.1, 0.2, -0.2));
  const Pose3 source_pose(Rot3::RzRyRx(-0.02, 0.04, -0.01), Point3(0.2, 0.3, 0.1));
  gtsam::Values values;
  values.insert(7, target_pose);
  values.insert(2, source_pose);
  const auto linear = factor.linearize(values);
  EXPECT_DOUBLE_EQ(factor.error(values), linear->error(zero_delta({7, 2})));
  const double h = 1e-6;
  for (auto key : {gtsam::Key(7), gtsam::Key(2)}) {
    for (int d = 0; d < 6; ++d) {
      gtsam::Vector6 step = gtsam::Vector6::Zero();
      step(d) = h;
      auto plus = values, minus = values;
      plus.update(key, values.at<Pose3>(key).retract(step));
      minus.update(key, values.at<Pose3>(key).retract(-step));
      auto delta_plus = zero_delta({7, 2}), delta_minus = zero_delta({7, 2});
      delta_plus.at(key) = step;
      delta_minus.at(key) = -step;
      const double numerical = (factor.error(plus) - factor.error(minus)) / (2 * h);
      const double analytic = (linear->error(delta_plus) - linear->error(delta_minus)) / (2 * h);
      EXPECT_NEAR(analytic, numerical, 1e-7);
    }
  }
}

TEST(StatelessICP, StandardLMAndISAM2SingleInsertion) {
  const auto target = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}});
  const auto source = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}});
  gtsam::NonlinearFactorGraph graph;
  graph.add(make_shared_ptr<StatelessICPFactor>(Pose3::Identity(), 7, target, source, 2.0));
  gtsam::Values initial;
  initial.insert(7, Pose3(Rot3::RzRyRx(0.09, -0.07, 0.05), Point3(0.2, -0.1, 0.3)));
  const auto optimized = gtsam::LevenbergMarquardtOptimizer(graph, initial).optimize();
  EXPECT_NEAR(graph.error(optimized), 0.0, 1e-10);
  EXPECT_TRUE(optimized.at<Pose3>(7).equals(Pose3::Identity(), 1e-5));

  gtsam::ISAM2Params params;
  params.relinearizeSkip = 1;
  params.relinearizeThreshold = 1e-9;
  gtsam::ISAM2 isam(params);
  isam.update(graph, initial);
  for (int i = 0; i < 8; ++i) isam.update();
  EXPECT_TRUE(isam.calculateEstimate<Pose3>(7).equals(Pose3::Identity(), 1e-5));
  EXPECT_EQ(isam.getFactorsUnsafe().size(), 1);
}

TEST(StatelessICP, StandardOptimizersRematchAfterPoseUpdate) {
  std::vector<Eigen::Vector4d> src, dst;
  for (int y : {-1, 1}) {
    for (int z : {-1, 1}) {
      src.emplace_back(0, y, z, 1);
      src.emplace_back(-2, y, z, 1);
      for (double x : {0.0, 1.0, -0.35}) dst.emplace_back(x, y, z, 1);
    }
  }
  auto source = std::make_shared<PointCloudCPU>(src);
  auto target = std::make_shared<PointCloudCPU>(dst);
  gtsam::NonlinearFactorGraph graph;
  graph.add(make_shared_ptr<StatelessICPFactor>(Pose3::Identity(), 7, target, source));
  graph.add(gtsam::PriorFactor<Pose3>(7, translated(0.8), gtsam::noiseModel::Isotropic::Sigma(6, 0.2)));
  const auto initial = unary_values(0);

  // First update crosses a nearest-neighbor switch and brings previously
  // rejected points inside the gate. The second update must use fresh matches.
  const double expected = (25 * 0.8 + 4 * 1.0 + 4 * 1.65) / 33;
  const auto result = gtsam::LevenbergMarquardtOptimizer(graph, initial).optimize();
  EXPECT_NEAR(expected, result.at<Pose3>(7).x(), 1e-5);

  gtsam::ISAM2Params params;
  params.relinearizeSkip = 1;
  params.relinearizeThreshold = 1e-8;
  gtsam::ISAM2 isam(params);
  isam.update(graph, initial);
  for (int i = 0; i < 6; ++i) isam.update();
  EXPECT_NEAR(expected, isam.calculateEstimate<Pose3>(7).x(), 1e-5);
  EXPECT_EQ(isam.getFactorsUnsafe().size(), 2);
}
