// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <gtsam/linear/VectorValues.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam_points/factors/integrated_vgicp_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace {
using namespace gtsam;
using namespace gtsam_points;

std::shared_ptr<PointCloudCPU> make_cloud(double dx, double covariance_scale = 1.0) {
  std::vector<Vector4> points;
  for (int y : {0, 2}) {
    for (int z : {0, 2}) {
      points.emplace_back(.25 + dx, y + .25, z + .25, 1.);
    }
  }
  auto cloud = std::make_shared<PointCloudCPU>(points);
  Matrix4 cov = Matrix4::Zero();
  cov.diagonal() << .3, .5, .7, 0;
  cloud->add_covs(std::vector<Matrix4>(points.size(), covariance_scale * cov));
  return cloud;
}

Values at_pose(const Pose3& pose) {
  Values values;
  values.insert(0, pose);
  return values;
}

TEST(ImmutableVGICP, OwnsMatchedVoxels) {
  const auto source = make_cloud(0.);
  const auto anchor = at_pose(Pose3());
  const auto trial = at_pose(Pose3(Rot3::Rz(.17), Point3(.08, .05, 0)));
  VectorValues zero;
  zero.insert(0, Vector6::Zero());
  double full_reference = 0.0;
  for (auto mode : {FusedCovCacheMode::FULL, FusedCovCacheMode::COMPACT, FusedCovCacheMode::NONE}) {
    const auto map = std::make_shared<GaussianVoxelMapCPU>(1.);
    map->insert(*make_cloud(.2));
    IntegratedVGICPFactor prototype(Pose3(), 0, map, source);
    prototype.set_fused_cov_cache_mode(mode);
    const auto old = prototype.create_correspondence_factor(anchor);
    const auto frozen = gtsam_points::dynamic_pointer_cast<IntegratedVGICPFactor>(old);
    ASSERT_TRUE(frozen);
    EXPECT_EQ(frozen->num_inliers(), 4);
    EXPECT_DOUBLE_EQ(frozen->inlier_fraction(), 1.);
    const double expected = frozen->error(trial);
    ASSERT_GT(expected, 0.);
    if (mode == FusedCovCacheMode::FULL) full_reference = expected;
    EXPECT_NEAR(expected, full_reference, mode == FusedCovCacheMode::COMPACT ? 1e-6 : 1e-12);

    // Changing existing voxel statistics must not modify the published snapshot.
    map->insert(*make_cloud(.5, 2.0));
    EXPECT_DOUBLE_EQ(frozen->error(trial), expected);
    const auto next = frozen->create_correspondence_factor(anchor);
    EXPECT_NE(next->error(trial), expected);
    EXPECT_NEAR(frozen->linearize(trial)->error(zero), expected, 1e-12);

    // Clearing the map invalidates all the legacy correspondence pointers.
    map->clear();
    EXPECT_DOUBLE_EQ(frozen->error(trial), expected);
    EXPECT_NEAR(frozen->linearize(trial)->error(zero), expected, 1e-12);
    EXPECT_EQ(frozen->num_inliers(), 4);
    EXPECT_DOUBLE_EQ(frozen->clone()->error(trial), expected);
    EXPECT_THROW(frozen->set_fused_cov_cache_mode(FusedCovCacheMode::NONE), std::logic_error);
    EXPECT_THROW(frozen->set_num_threads(2), std::logic_error);

    const auto empty = frozen->create_correspondence_factor(anchor);
    EXPECT_DOUBLE_EQ(empty->error(trial), 0.);
    EXPECT_DOUBLE_EQ(empty->linearize(trial)->error(zero), 0.);
    EXPECT_DOUBLE_EQ(frozen->error(trial), expected);
  }
}
}  // namespace
