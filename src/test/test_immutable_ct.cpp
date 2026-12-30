// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <cmath>
#include <gtsam/linear/VectorValues.h>
#include <gtsam_points/factors/integrated_ct_icp_factor.hpp>
#include <gtsam_points/factors/integrated_ct_gicp_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/registration/scan_matching.hpp>

namespace {
using namespace gtsam;
using namespace gtsam_points;

Values endpoints(double a, double b) {
  Values values;
  values.insert(0, Pose3(Rot3(), Point3(a, 0, 0)));
  values.insert(1, Pose3(Rot3(), Point3(b, 0, 0)));
  return values;
}

template<class Factor>
void verify_ct_snapshot() {
  const std::vector<Vector4> src{{0,0,0,1}, {0,5,0,1}};
  const std::vector<Vector4> dst{{0,0,0,1}, {0,5,0,1}, {3,5,0,1}};
  auto source = std::make_shared<PointCloudCPU>(src);
  auto target = std::make_shared<PointCloudCPU>(dst);
  source->add_times(std::vector<double>{0.0, 1.0});
  target->add_normals(std::vector<Vector4>(dst.size(), Vector4(1,0,0,0)));
  Matrix4 cov = Matrix4::Zero();
  cov.diagonal() << .5, .5, .5, 0;
  source->add_covs(std::vector<Matrix4>(src.size(), cov));
  target->add_covs(std::vector<Matrix4>(dst.size(), cov));

  auto factor = gtsam_points::make_shared_ptr<Factor>(0, 1, target, source);
  const auto initial = endpoints(0, 0);
  const auto moved = endpoints(0, 3);
  auto old = factor->create_correspondence_factor(initial);
  auto next = old->create_correspondence_factor(moved);
  EXPECT_FALSE(factor->has_fixed_correspondences());
  EXPECT_TRUE(old->has_fixed_correspondences());
  EXPECT_TRUE(next->has_fixed_correspondences());
  EXPECT_NE(old.get(), next.get());
  EXPECT_NEAR(old->error(initial), 0, 1e-12);
  EXPECT_NEAR(old->error(moved), 4.5, 1e-12);
  EXPECT_NEAR(next->error(initial), 4.5, 1e-12);
  EXPECT_NEAR(next->error(moved), 0, 1e-12);

  VectorValues dx;
  dx.insert(0, Vector6::Zero());
  dx.insert(1, Vector6::Zero());
  EXPECT_NEAR(old->linearize(moved)->error(dx), old->error(moved), 1e-12);
  EXPECT_NEAR(next->linearize(initial)->error(dx), next->error(initial), 1e-12);
  // The old interpolation anchor is not mutated by evaluation or linearization.
  ASSERT_EQ(old->get_source_poses().size(), 2u);
  EXPECT_NEAR(old->get_source_poses().back().x(), 0.0, 1e-12);
  EXPECT_NEAR(old->deskewed_source_points(moved).back().x(), 3.0, 1e-12);
  EXPECT_NEAR(old->get_source_poses().back().x(), 0.0, 1e-12);
  EXPECT_THROW(old->update_poses(moved), std::logic_error);
  EXPECT_THROW(old->set_max_correspondence_distance(4.0), std::logic_error);
  EXPECT_NEAR(old->error(initial), 0, 1e-12);

  NonlinearFactorGraph graph;
  graph.add(factor);
  auto fixed_graph = make_correspondence_graph(graph, moved);
  EXPECT_NE(fixed_graph.at(0).get(), factor.get());
  EXPECT_NEAR(fixed_graph.error(initial), 4.5, 1e-12);
  const auto empty = factor->create_correspondence_factor(endpoints(100, 100));
  EXPECT_NEAR(empty->error(initial), 0.0, 1e-12);

  // Even when target indices no longer refer to the same point cloud data,
  // previously created snapshots retain their matched points and normals.
  auto changed = dst;
  for (auto& p : changed) p.x() += 10.0;
  target->add_points(changed);
  target->add_normals(std::vector<Vector4>(dst.size(), Vector4(0,1,0,0)));
  EXPECT_NEAR(old->error(moved), 4.5, 1e-12);
  EXPECT_NEAR(next->error(initial), 4.5, 1e-12);
}
TEST(ImmutableContinuousTime, GICPMetricAnchor) {
  auto source = std::make_shared<PointCloudCPU>(std::vector<Vector4>{{0,0,0,1}, {0,0,0,1}});
  auto target = std::make_shared<PointCloudCPU>(std::vector<Vector4>{{0,0,0,1}});
  source->add_times(std::vector<double>{0,1});
  Matrix4 a = Matrix4::Zero(), b = Matrix4::Zero();
  a.diagonal() << .5, 2.0, 1.0, 0;
  b.diagonal() << .5, .5, .5, 0;
  source->add_covs(std::vector<Matrix4>(2, a));
  target->add_covs(std::vector<Matrix4>(1, b));
  IntegratedCT_GICPFactor factor(0, 1, target, source);
  auto old = factor.create_correspondence_factor(endpoints(0,0));
  Values rotated;
  Pose3 pose(Rot3::Rz(std::acos(-1.0) / 2.0), Point3(.5,0,0));
  rotated.insert(0, pose);
  rotated.insert(1, pose);
  auto next = old->create_correspondence_factor(rotated);
  EXPECT_NEAR(old->error(rotated), .25, 1e-12);
  EXPECT_NEAR(next->error(rotated), .1, 1e-12);
  old->linearize(rotated);
  EXPECT_NEAR(old->error(rotated), .25, 1e-12);
}
TEST(ImmutableContinuousTime, ICP) { verify_ct_snapshot<IntegratedCT_ICPFactor>(); }
TEST(ImmutableContinuousTime, GICP) { verify_ct_snapshot<IntegratedCT_GICPFactor>(); }
}
