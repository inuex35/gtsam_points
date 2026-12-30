// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <gtsam/linear/VectorValues.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam_points/ann/kdtree.hpp>
#include <gtsam_points/factors/integrated_colored_gicp_factor.hpp>
#include <gtsam_points/factors/integrated_color_consistency_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace {
using namespace gtsam;
using namespace gtsam_points;

Values at_x(double x) {
  Values values;
  values.insert(0, Pose3(Rot3(), Point3(x, 0, 0)));
  return values;
}

template <typename Factor>
void check_colored_snapshot() {
  auto target = std::make_shared<PointCloudCPU>(std::vector<Vector4>{{0, 0, 0, 1}, {1, 0, 0, 1}});
  auto source = std::make_shared<PointCloudCPU>(std::vector<Vector4>{{0, 0, 0, 1}});
  target->add_normals(std::vector<Vector4>(2, Vector4(0, 0, 1, 0)));
  target->add_intensities(std::vector<double>{0, 3});
  source->add_intensities(std::vector<double>{0});
  Matrix4 cov = Matrix4::Zero();
  cov.diagonal() << .5, .5, .5, 0;
  target->add_covs(std::vector<Matrix4>(2, cov));
  source->add_covs(std::vector<Matrix4>(1, cov));
  auto gradients = std::make_shared<IntensityGradients>();
  gradients->intensity_gradients.assign(2, Vector4(1, 0, 0, 0));
  auto tree = std::make_shared<KdTree>(target->points, target->size());
  Factor prototype(Pose3(), 0, target, source, tree, gradients);
  const auto zero = at_x(0.0), moved = at_x(0.7);
  const auto first = prototype.create_correspondence_factor(zero);
  ASSERT_TRUE(first->has_fixed_correspondences());
  EXPECT_FALSE(prototype.has_fixed_correspondences());
  EXPECT_DOUBLE_EQ(first->error(zero), 0.0);
  const double old_error = first->error(moved);
  EXPECT_GT(old_error, 0.0);
  VectorValues dx;
  dx.insert(0, Vector6::Zero());
  EXPECT_NEAR(first->linearize(moved)->error(dx), old_error, 1e-12);
  EXPECT_DOUBLE_EQ(first->error(zero), 0.0);
  const auto second = first->create_correspondence_factor(moved);
  EXPECT_GT(second->error(zero), 0.0);
  EXPECT_DOUBLE_EQ(first->error(zero), 0.0);
  EXPECT_NEAR(first->error(moved), old_error, 1e-12);
  EXPECT_THROW(first->update_correspondences(first->calc_delta(moved)), std::logic_error);
  auto cast = gtsam_points::dynamic_pointer_cast<Factor>(first);
  ASSERT_TRUE(cast);
  EXPECT_THROW(cast->set_photometric_term_weight(.5), std::logic_error);
  EXPECT_THROW(cast->set_max_correspondence_distance(2), std::logic_error);
  const auto empty = prototype.create_correspondence_factor(at_x(100.0));
  EXPECT_DOUBLE_EQ(empty->error(zero), 0.0);
  EXPECT_DOUBLE_EQ(empty->linearize(zero)->error(dx), 0.0);
  const auto cloned = first->clone();
  EXPECT_NEAR(cloned->error(moved), old_error, 1e-12);

  // Frozen target attributes are owned by the snapshot. Replacing map
  // intensities and gradients changes future snapshots, not earlier costs.
  target->add_intensities(std::vector<double>{5, 6});
  gradients->intensity_gradients.assign(2, Vector4(2, 0, 0, 0));
  EXPECT_DOUBLE_EQ(first->error(zero), 0.0);
  EXPECT_NEAR(first->error(moved), old_error, 1e-12);
  const auto refreshed = first->create_correspondence_factor(zero);
  EXPECT_GT(refreshed->error(zero), 0.0);
}

TEST(ImmutableColored, ColoredGICP) {
  check_colored_snapshot<IntegratedColoredGICPFactor>();
}

TEST(ImmutableColored, ColorConsistency) {
  check_colored_snapshot<IntegratedColorConsistencyFactor>();
}
}  // namespace
