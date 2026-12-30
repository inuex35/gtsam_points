// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#include <gtsam_points/factors/integrated_matching_cost_factor.hpp>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>
#include <stdexcept>
#include <typeinfo>

namespace gtsam_points {

IntegratedMatchingCostFactor::IntegratedMatchingCostFactor(gtsam::Key target_key, gtsam::Key source_key)
: gtsam::NonlinearFactor(gtsam::KeyVector{target_key, source_key}),
  is_binary(true),
  fixed_target_pose(Eigen::Isometry3d::Identity()) {}

IntegratedMatchingCostFactor::IntegratedMatchingCostFactor(const gtsam::Pose3& fixed_target_pose, gtsam::Key source_key)
: gtsam::NonlinearFactor(gtsam::KeyVector{source_key}),
  is_binary(false),
  fixed_target_pose(fixed_target_pose.matrix()) {}

IntegratedMatchingCostFactor::~IntegratedMatchingCostFactor() {}

void IntegratedMatchingCostFactor::print(const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << s << "IntegratedMatchingCostFactor";
  if (is_binary) {
    std::cout << "(" << keyFormatter(this->keys()[0]) << ", " << keyFormatter(this->keys()[1]) << ")" << std::endl;
  } else {
    std::cout << "(fixed, " << keyFormatter(this->keys()[0]) << ")" << std::endl;
  }
}

double IntegratedMatchingCostFactor::error(const gtsam::Values& values) const {
  Eigen::Isometry3d delta = calc_delta(values);
  return 0.5 * evaluate(delta);
}

gtsam::GaussianFactor::shared_ptr IntegratedMatchingCostFactor::linearize(const gtsam::Values& values) const {
  Eigen::Isometry3d delta = calc_delta(values);

  if (!fixed_correspondences_) {
    update_correspondences(delta);
  }
  return linearize_fixed(delta);
}

IntegratedMatchingCostFactor::shared_ptr IntegratedMatchingCostFactor::create_correspondence_factor(const gtsam::Values& values) const {
  if (!supports_correspondence_snapshot()) {
    throw std::logic_error("This matching factor does not support fixed correspondence snapshots");
  }
  auto snapshot = gtsam_points::dynamic_pointer_cast<IntegratedMatchingCostFactor>(clone());
  if (!snapshot || snapshot.get() == this || typeid(*snapshot) != typeid(*this)) {
    throw std::logic_error("Matching factor clone must preserve the dynamic type and return a new object");
  }
  // Only the new object is mutable while it is being prepared. In particular,
  // a previous snapshot can supply the correspondence cache for tolerance checks.
  snapshot->fixed_correspondences_ = false;
  snapshot->update_correspondences(snapshot->calc_delta(values));
  snapshot->freeze_correspondences();
  snapshot->fixed_correspondences_ = true;
  return snapshot;
}

void IntegratedMatchingCostFactor::require_mutable_correspondences() const {
  if (fixed_correspondences_) {
    throw std::logic_error("Fixed correspondence snapshot cannot be modified; construct a new one with create_correspondence_factor()");
  }
}

gtsam::GaussianFactor::shared_ptr IntegratedMatchingCostFactor::linearize_fixed(const Eigen::Isometry3d& delta) const {
  Eigen::Matrix<double, 6, 6> H_target, H_source, H_target_source;
  Eigen::Matrix<double, 6, 1> b_target, b_source;
  double error = evaluate(delta, &H_target, &H_source, &H_target_source, &b_target, &b_source);

  gtsam::HessianFactor::shared_ptr factor;

  if (is_binary) {
    factor.reset(new gtsam::HessianFactor(keys()[0], keys()[1], H_target, H_target_source, -b_target, H_source, -b_source, error));
  } else {
    factor.reset(new gtsam::HessianFactor(keys()[0], H_source, -b_source, error));
  }

  return factor;
}

Eigen::Isometry3d IntegratedMatchingCostFactor::calc_delta(const gtsam::Values& values) const {
  if (is_binary) {
    gtsam::Pose3 target_pose = values.at<gtsam::Pose3>(keys()[0]);
    gtsam::Pose3 source_pose = values.at<gtsam::Pose3>(keys()[1]);
    Eigen::Isometry3d delta((target_pose.inverse() * source_pose).matrix());
    return delta;
  } else {
    gtsam::Pose3 target_pose(fixed_target_pose.matrix());
    gtsam::Pose3 source_pose = values.at<gtsam::Pose3>(keys()[0]);
    Eigen::Isometry3d delta((target_pose.inverse() * source_pose).matrix());
    return delta;
  }
}

size_t IntegratedMatchingCostFactor::memory_usage() const {
  return sizeof(*this);
}

}  // namespace gtsam_points