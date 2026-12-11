// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#include <gtsam_points/factors/integrated_matching_cost_calib_factor.hpp>
#include <gtsam_points/factors/impl/calib_hessian_helper.hpp>

#include <iostream>

namespace gtsam_points {

gtsam::KeyVector IntegratedMatchingCostCalibFactor::make_keys(const IntegratedMatchingCostFactor::shared_ptr& factor, gtsam::Key calib_key) {
  gtsam::KeyVector ks = factor->keys();
  ks.push_back(calib_key);
  return ks;
}

IntegratedMatchingCostCalibFactor::IntegratedMatchingCostCalibFactor(
  const IntegratedMatchingCostFactor::shared_ptr& factor,
  gtsam::Key calib_key,
  bool fixed_target_in_sensor_frame)
: gtsam::NonlinearFactor(make_keys(factor, calib_key)),
  is_binary(factor->keys().size() == 2),
  fixed_target_in_sensor_frame(fixed_target_in_sensor_frame),
  factor(factor) {}

IntegratedMatchingCostCalibFactor::~IntegratedMatchingCostCalibFactor() {}

void IntegratedMatchingCostCalibFactor::print(const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << s << "IntegratedMatchingCostCalibFactor(";
  if (is_binary) {
    std::cout << keyFormatter(keys()[0]) << ", " << keyFormatter(keys()[1]) << ", " << keyFormatter(keys()[2]) << ")" << std::endl;
  } else {
    std::cout << "fixed, " << keyFormatter(keys()[0]) << ", " << keyFormatter(keys()[1]) << ")" << std::endl;
  }
  factor->print(s + "  ", keyFormatter);
}

gtsam::NonlinearFactor::shared_ptr IntegratedMatchingCostCalibFactor::clone() const {
  auto cloned_inner = gtsam_points::dynamic_pointer_cast<IntegratedMatchingCostFactor>(factor->clone());
  return gtsam_points::make_shared_ptr<IntegratedMatchingCostCalibFactor>(cloned_inner, keys().back(), fixed_target_in_sensor_frame);
}

Eigen::Isometry3d IntegratedMatchingCostCalibFactor::calc_delta(const gtsam::Values& values) const {
  return detail::calc_calib_delta(
    is_binary,
    factor->get_fixed_target_pose(),
    fixed_target_in_sensor_frame,
    keys(),
    values,
    keys().back());
}

double IntegratedMatchingCostCalibFactor::error(const gtsam::Values& values) const {
  const Eigen::Isometry3d delta = calc_delta(values);
  return factor->evaluate(delta);
}

gtsam::GaussianFactor::shared_ptr IntegratedMatchingCostCalibFactor::linearize(const gtsam::Values& values) const {
  const Eigen::Isometry3d delta = calc_delta(values);
  factor->update_correspondences(delta);

  Eigen::Matrix<double, 6, 6> H_target = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 6> H_source = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 6> H_target_source = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> b_target = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> b_source = Eigen::Matrix<double, 6, 1>::Zero();

  const double err = factor->evaluate(delta, &H_target, &H_source, &H_target_source, &b_target, &b_source);
  const gtsam::Pose3 T_calib = values.at<gtsam::Pose3>(keys().back());

  return detail::build_calib_hessian_factor(
    is_binary,
    fixed_target_in_sensor_frame,
    keys(),
    T_calib,
    H_target,
    H_source,
    H_target_source,
    b_target,
    b_source,
    err);
}

size_t IntegratedMatchingCostCalibFactor::memory_usage() const {
  return sizeof(*this) + factor->memory_usage();
}

}  // namespace gtsam_points
