// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <gtsam_points/config.hpp>

#ifdef GTSAM_POINTS_USE_CUDA
#include <cuda_runtime.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/linear/VectorValues.h>
#include <gtsam/linear/GaussianFactor.h>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>

TEST(ImmutableVGICPGPU, FrozenSupportAndMetric) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "No CUDA device";
  using namespace gtsam_points;
  std::vector<Eigen::Vector4d> points;
  for (double x : {.1, 1.1, 2.1})
    for (double y : {.1, 1.1})
      points.emplace_back(x, y, .1, 1.0);
  auto cpu = std::make_shared<PointCloudCPU>(points);
  Eigen::Matrix4d covariance = Eigen::Matrix4d::Zero();
  covariance.diagonal() << .02, .08, .12, 0.;
  cpu->add_covs(std::vector<Eigen::Matrix4d>(points.size(), covariance));
  auto source = PointCloudGPU::clone(*cpu);
  auto target = std::make_shared<GaussianVoxelMapGPU>(1.0);
  target->insert(*source);
  IntegratedVGICPFactorGPU prototype(gtsam::Pose3(), 0, target, source);
  gtsam::Values identity, moved;
  identity.insert(0, gtsam::Pose3());
  moved.insert(0, gtsam::Pose3(gtsam::Rot3::Rz(.1), gtsam::Point3(.8, 0, 0)));
  const auto first = prototype.create_correspondence_factor(identity);
  EXPECT_NEAR(first->error(identity), 0., 1e-5);
  const double old_error = first->error(moved);
  EXPECT_GT(old_error, 0.);
  gtsam::VectorValues zero;
  zero.insert(0, gtsam::Vector6::Zero());
  EXPECT_NEAR(first->linearize(moved)->error(zero), old_error, 1e-4 * old_error);
  const auto* provider = dynamic_cast<const CorrespondenceSnapshotProvider*>(first.get());
  ASSERT_TRUE(provider);
  const auto second = provider->create_correspondence_snapshot(moved);
  EXPECT_NE(first.get(), second.get());
  EXPECT_NEAR(first->error(moved), old_error, 1e-6 * old_error);
  // The frozen factor must not consult the live target even after offloading it.
  if (target->offload_gpu()) {
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_NEAR(first->error(moved), old_error, 1e-6 * old_error);
    EXPECT_NEAR(first->linearize(moved)->error(zero), old_error, 1e-4 * old_error);
  }
  EXPECT_NEAR(first->clone()->error(moved), old_error, 1e-6 * old_error);
}
#endif
