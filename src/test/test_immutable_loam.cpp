// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <gtsam/linear/VectorValues.h>
#include <gtsam_points/factors/integrated_loam_factor.hpp>
#include <gtsam_points/registration/scan_matching.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace {
using namespace gtsam;
using namespace gtsam_points;

Values at_x(double x) {
  Values values;
  values.insert(0, Pose3());
  values.insert(1, Pose3(Rot3(), Point3(x, 0, 0)));
  return values;
}

struct LoamClouds {
  std::shared_ptr<PointCloudCPU> edges, planes, source;
  LoamClouds() {
    std::vector<Vector4> e, p;
    for (double x : {0., 4.}) {
      e.emplace_back(x, -.25, 0., 1.);
      e.emplace_back(x, .25, 0., 1.);
      p.emplace_back(x, -.25, 0., 1.);
      p.emplace_back(x, .25, 0., 1.);
      p.emplace_back(x, 0., .25, 1.);
    }
    edges = std::make_shared<PointCloudCPU>(e);
    planes = std::make_shared<PointCloudCPU>(p);
    source = std::make_shared<PointCloudCPU>(std::vector<Vector4>{Vector4(0, 0, 0, 1)});
  }
};

void verify(const IntegratedMatchingCostFactor& prototype, double cost) {
  const Values zero = at_x(0.0), moved = at_x(4.0);
  auto first = prototype.create_correspondence_factor(zero);
  ASSERT_TRUE(first->has_fixed_correspondences());
  EXPECT_FALSE(prototype.has_fixed_correspondences());
  EXPECT_NEAR(first->error(zero), 0.0, 1e-12);
  EXPECT_NEAR(first->error(moved), cost, 1e-12);
  VectorValues dx;
  dx.insert(0, Vector6::Zero());
  dx.insert(1, Vector6::Zero());
  EXPECT_NEAR(first->linearize(moved)->error(dx), cost, 1e-12);
  auto second = first->create_correspondence_factor(moved);
  EXPECT_NEAR(second->error(zero), cost, 1e-12);
  EXPECT_NEAR(second->error(moved), 0.0, 1e-12);
  EXPECT_NEAR(first->error(zero), 0.0, 1e-12);
  EXPECT_NEAR(first->error(moved), cost, 1e-12);
  EXPECT_THROW(first->update_correspondences(first->calc_delta(moved)), std::logic_error);
  auto empty = prototype.create_correspondence_factor(at_x(100.0));
  EXPECT_DOUBLE_EQ(empty->linearize(zero)->error(dx), 0.0);
  EXPECT_DOUBLE_EQ(empty->error(zero), 0.0);
  EXPECT_NEAR(second->clone()->error(zero), cost, 1e-12);
}

TEST(ImmutableLOAM, EdgeAndPlane) {
  LoamClouds clouds;
  IntegratedPointToEdgeFactor edge(0, 1, clouds.edges, clouds.source);
  IntegratedPointToPlaneFactor plane(0, 1, clouds.planes, clouds.source);
  verify(edge, 8.0);
  verify(plane, 8.0);
  const auto frozen = gtsam_points::dynamic_pointer_cast<IntegratedPointToEdgeFactor>(edge.create_correspondence_factor(at_x(0)));
  EXPECT_THROW(frozen->set_max_correspondence_distance(2.0), std::logic_error);
  const auto frozen_plane = gtsam_points::dynamic_pointer_cast<IntegratedPointToPlaneFactor>(plane.create_correspondence_factor(at_x(0)));
  EXPECT_THROW(frozen_plane->set_num_threads(2), std::logic_error);
}

TEST(ImmutableLOAM, Composite) {
  LoamClouds clouds;
  IntegratedLOAMFactor prototype(0, 1, clouds.edges, clouds.planes, clouds.source, clouds.source);
  verify(prototype, 16.0);
  const auto frozen = gtsam_points::dynamic_pointer_cast<IntegratedLOAMFactor>(prototype.create_correspondence_factor(at_x(0)));
  EXPECT_THROW(frozen->set_enable_correspondence_validation(true), std::logic_error);
  EXPECT_THROW(frozen->set_correspondence_update_tolerance(1.0, 1.0), std::logic_error);
  // Deep copies of both children own the matched target geometry. Once a
  // snapshot has been built, changing the backing target frame cannot alter it.
  const auto next = frozen->create_correspondence_factor(at_x(4.0));
  clouds.edges->add_points(std::vector<Vector4>{Vector4(100, 0, 0, 1)});
  clouds.planes->add_points(std::vector<Vector4>{Vector4(100, 0, 0, 1)});
  EXPECT_NEAR(frozen->error(at_x(4.0)), 16.0, 1e-12);
  EXPECT_NEAR(next->error(at_x(0.0)), 16.0, 1e-12);
  VectorValues dx;
  dx.insert(0, Vector6::Zero());
  dx.insert(1, Vector6::Zero());
  EXPECT_NEAR(frozen->linearize(at_x(4.0))->error(dx), 16.0, 1e-12);
}

TEST(ImmutableLOAM, RetainsTolerance) {
  LoamClouds clouds;
  IntegratedLOAMFactor prototype(0, 1, clouds.edges, clouds.planes, clouds.source, clouds.source);
  prototype.set_correspondence_update_tolerance(1.0, 5.0);
  const auto first = prototype.create_correspondence_factor(at_x(0.0));
  const auto second = first->create_correspondence_factor(at_x(4.0));
  const auto fresh = prototype.create_correspondence_factor(at_x(4.0));
  EXPECT_NEAR(first->error(at_x(4.0)), 16.0, 1e-12);
  EXPECT_NEAR(second->error(at_x(4.0)), 16.0, 1e-12);
  EXPECT_NEAR(fresh->error(at_x(4.0)), 0.0, 1e-12);
}
}  // namespace
