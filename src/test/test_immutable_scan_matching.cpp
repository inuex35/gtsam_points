// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <gtsam/linear/VectorValues.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_points/factors/integrated_icp_factor.hpp>
#include <gtsam_points/ann/ivox.hpp>
#include <gtsam_points/factors/integrated_gicp_factor.hpp>
#include <gtsam_points/registration/scan_matching.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace {
using namespace gtsam;
using namespace gtsam_points;

Values at_x(double x) {
  Values values;
  values.insert(0, Pose3(Rot3(), Point3(x, 0, 0)));
  return values;
}

struct Clouds {
  std::shared_ptr<PointCloudCPU> target, source;
  Clouds() {
    std::vector<Vector4> src, dst;
    for (int y : {-1, 1}) {
      for (int z : {-1, 1}) {
        src.emplace_back(0, y, z, 1);
        src.emplace_back(-2, y, z, 1);
        for (double x : {0., 1., -0.35}) dst.emplace_back(x, y, z, 1);
      }
    }
    target = std::make_shared<PointCloudCPU>(dst);
    source = std::make_shared<PointCloudCPU>(src);
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << .5, .5, .5, 0;
    target->add_covs(std::vector<Matrix4>(dst.size(), cov));
    source->add_covs(std::vector<Matrix4>(src.size(), cov));
  }
};

void check_snapshot(const IntegratedMatchingCostFactor& prototype) {
  const Values zero = at_x(0.0);
  const Values moved = at_x(20.0 / 29);
  const auto first = prototype.create_correspondence_factor(zero);
  EXPECT_TRUE(first->has_fixed_correspondences());
  EXPECT_FALSE(prototype.has_fixed_correspondences());
  EXPECT_DOUBLE_EQ(first->error(zero), 0.0);
  const double old_error = first->error(moved);
  const auto linear = first->linearize(moved);
  VectorValues dx;
  dx.insert(0, Vector6::Zero());
  EXPECT_NEAR(linear->error(dx), old_error, 1e-12);
  EXPECT_DOUBLE_EQ(first->error(zero), 0.0);

  // At the new pose, four points switch neighbors and four new points enter
  // the gate. Their support is fixed even when evaluated at the old pose.
  const auto second = first->create_correspondence_factor(moved);
  EXPECT_NE(first.get(), second.get());
  EXPECT_NEAR(second->error(zero), 7.445, 1e-10);
  EXPECT_NEAR(second->error(zero), second->linearize(zero)->error(dx), 1e-12);
  EXPECT_DOUBLE_EQ(first->error(zero), 0.0);
  EXPECT_NEAR(first->error(moved), old_error, 1e-12);
  EXPECT_THROW(first->update_correspondences(first->calc_delta(moved)), std::logic_error);

  // No matches is a valid snapshot, not a request to search again later.
  const auto empty = prototype.create_correspondence_factor(at_x(100.0));
  EXPECT_DOUBLE_EQ(empty->error(zero), 0.0);
  EXPECT_DOUBLE_EQ(empty->linearize(zero)->error(dx), 0.0);
  EXPECT_DOUBLE_EQ(empty->error(zero), 0.0);

  const auto clone = gtsam_points::dynamic_pointer_cast<IntegratedMatchingCostFactor>(second->clone());
  ASSERT_TRUE(clone);
  EXPECT_TRUE(clone->has_fixed_correspondences());
  EXPECT_NEAR(clone->error(zero), 7.445, 1e-10);
}

TEST(ImmutableScanMatching, ICP) {
  Clouds clouds;
  IntegratedICPFactor prototype(Pose3(), 0, clouds.target, clouds.source);
  check_snapshot(prototype);
  auto frozen = gtsam_points::dynamic_pointer_cast<IntegratedICPFactor>(prototype.create_correspondence_factor(at_x(0)));
  ASSERT_TRUE(frozen);
  EXPECT_THROW(frozen->set_max_correspondence_distance(2), std::logic_error);
  EXPECT_THROW(frozen->set_point_to_plane_distance(true), std::logic_error);
}

TEST(ImmutableScanMatching, GICPAllCacheModes) {
  Clouds clouds;
  IntegratedGICPFactor prototype(Pose3(), 0, clouds.target, clouds.source);
  for (auto mode : {FusedCovCacheMode::FULL, FusedCovCacheMode::COMPACT, FusedCovCacheMode::NONE}) {
    prototype.set_fused_cov_cache_mode(mode);
    check_snapshot(prototype);
  }
}

TEST(ImmutableScanMatching, CorrespondenceUpdateTolerance) {
  Clouds clouds;
  IntegratedICPFactor prototype(Pose3(), 0, clouds.target, clouds.source);
  prototype.set_correspondence_update_tolerance(1.0, 1.0);
  const auto first = prototype.create_correspondence_factor(at_x(0.0));
  const auto second = first->create_correspondence_factor(at_x(20.0 / 29));
  const auto fresh = prototype.create_correspondence_factor(at_x(20.0 / 29));
  // Reusing the previous snapshot also preserves the tolerance policy;
  // an independently created snapshot still computes the new correspondences.
  EXPECT_DOUBLE_EQ(second->error(at_x(0)), 0.0);
  EXPECT_NEAR(fresh->error(at_x(0)), 7.445, 1e-10);
  EXPECT_DOUBLE_EQ(first->error(at_x(0)), 0.0);
}

TEST(ImmutableScanMatching, GICPMetricAnchor) {
  Clouds clouds;
  // Anisotropic source covariance makes the frozen metric depend on the
  // rotation at the snapshot's creation, including in NONE cache mode.
  Matrix4 cov = Matrix4::Zero();
  cov.diagonal() << .2, .7, 1.5, 0;
  clouds.source->add_covs(std::vector<Matrix4>(clouds.source->size(), cov));
  Values a = at_x(.1), b;
  b.insert(0, Pose3(Rot3::Rz(.2), Point3(.1, 0, 0)));
  double full_reference = 0.0;
  for (auto mode : {FusedCovCacheMode::FULL, FusedCovCacheMode::COMPACT, FusedCovCacheMode::NONE}) {
    IntegratedGICPFactor prototype(Pose3(), 0, clouds.target, clouds.source);
    prototype.set_fused_cov_cache_mode(mode);
    const auto old = prototype.create_correspondence_factor(a);
    const double expected = old->error(b);
    if (mode == FusedCovCacheMode::FULL) full_reference = expected;
    EXPECT_NEAR(expected, full_reference, mode == FusedCovCacheMode::COMPACT ? 1e-6 : 1e-12);
    old->linearize(b);
    const auto next = old->create_correspondence_factor(b);
    next->linearize(a);
    EXPECT_NEAR(old->error(b), expected, 1e-12);
  }
}

TEST(ImmutableScanMatching, BinaryFactor) {
  Clouds clouds;
  IntegratedICPFactor prototype(1, 2, clouds.target, clouds.source);
  Values initial;
  initial.insert(1, Pose3(Rot3::Rz(.2), Point3(10, 5, 0)));
  initial.insert(2, initial.at<Pose3>(1));
  const auto snapshot = prototype.create_correspondence_factor(initial);
  EXPECT_NEAR(snapshot->error(initial), 0.0, 1e-12);
  Values moved = initial;
  moved.update(2, initial.at<Pose3>(1).compose(Pose3(Rot3(), Point3(20.0 / 29, 0, 0))));
  const double e = snapshot->error(moved);
  EXPECT_GT(e, 0.0);
  snapshot->linearize(moved);
  EXPECT_NEAR(snapshot->error(initial), 0.0, 1e-12);
  EXPECT_NEAR(snapshot->clone()->error(moved), e, 1e-12);
}

TEST(ImmutableScanMatching, MutableMapSnapshots) {
  auto source = std::make_shared<PointCloudCPU>(std::vector<Vector4>{{.2, .2, .2, 1}, {2.2, .2, .2, 1}, {.2, 2.2, .2, 1}});
  auto make_target = [&](double shift) {
    std::vector<Vector4> pts;
    for (size_t i = 0; i < source->size(); ++i) pts.push_back(source->points[i] + Vector4(shift, 0, 0, 0));
    auto cloud = std::make_shared<PointCloudCPU>(pts);
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << .3, .5, .7, 0;
    cloud->add_covs(std::vector<Matrix4>(pts.size(), cov));
    return cloud;
  };
  Matrix4 source_cov = Matrix4::Zero();
  source_cov.diagonal() << .3, .5, .7, 0;
  source->add_covs(std::vector<Matrix4>(source->size(), source_cov));
  auto map = std::make_shared<iVox>(1.0);
  map->insert(*make_target(.1));
  IntegratedICPFactor_<iVox, PointCloud> icp(Pose3(), 0, map, source, map);
  IntegratedGICPFactor_<iVox, PointCloud> gicp(Pose3(), 0, map, source, map);
  gicp.set_fused_cov_cache_mode(FusedCovCacheMode::NONE);
  icp.set_correspondence_update_tolerance(1.0, 1.0);
  gicp.set_correspondence_update_tolerance(1.0, 1.0);
  const auto first = icp.create_correspondence_factor(at_x(0));
  const auto second = gicp.create_correspondence_factor(at_x(0));
  const double e1 = first->error(at_x(0)), e2 = second->error(at_x(0));
  ASSERT_GT(e1, 0.0);
  ASSERT_GT(e2, 0.0);
  map->clear();
  map->insert(*make_target(.5));
  EXPECT_DOUBLE_EQ(first->error(at_x(0)), e1);
  EXPECT_DOUBLE_EQ(second->error(at_x(0)), e2);
  EXPECT_GT(first->create_correspondence_factor(at_x(0))->error(at_x(0)), e1);
  EXPECT_GT(second->create_correspondence_factor(at_x(0))->error(at_x(0)), e2);
  map->clear();
  EXPECT_DOUBLE_EQ(first->error(at_x(0)), e1);
  EXPECT_DOUBLE_EQ(second->error(at_x(0)), e2);
}

TEST(ImmutableScanMatching, GraphReplacement) {
  Clouds clouds;
  NonlinearFactorGraph graph;
  const auto prototype = gtsam_points::make_shared_ptr<IntegratedICPFactor>(Pose3(), 0, clouds.target, clouds.source);
  const auto prior = gtsam_points::make_shared_ptr<PriorFactor<Pose3>>(0, Pose3(), noiseModel::Isotropic::Sigma(6, 1.0));
  graph.add(prototype);
  graph.add(prior);
  const auto first = make_correspondence_graph(graph, at_x(0));
  const auto second = make_correspondence_graph(first, at_x(20.0 / 29));
  EXPECT_EQ(first.at(1).get(), prior.get());
  EXPECT_EQ(second.at(1).get(), prior.get());
  EXPECT_NE(first.at(0).get(), prototype.get());
  EXPECT_NE(first.at(0).get(), second.at(0).get());
  EXPECT_FALSE(prototype->has_fixed_correspondences());
  EXPECT_DOUBLE_EQ(first.error(at_x(0)), 0.0);
  EXPECT_NEAR(second.error(at_x(0)), 7.445, 1e-10);
}
}  // namespace
