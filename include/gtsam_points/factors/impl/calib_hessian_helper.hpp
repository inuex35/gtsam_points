// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/Values.h>

namespace gtsam_points {
namespace detail {

inline Eigen::Isometry3d calc_calib_delta(
  bool is_binary,
  const Eigen::Isometry3d& fixed_target_pose,
  bool fixed_target_in_sensor_frame,
  const gtsam::KeyVector& keys,
  const gtsam::Values& values,
  gtsam::Key calib_key) {
  const gtsam::Pose3 T_calib = values.at<gtsam::Pose3>(calib_key);

  if (is_binary) {
    const gtsam::Pose3 T_target = values.at<gtsam::Pose3>(keys[0]) * T_calib;
    const gtsam::Pose3 T_source = values.at<gtsam::Pose3>(keys[1]) * T_calib;
    return Eigen::Isometry3d((T_target.inverse() * T_source).matrix());
  }

  const gtsam::Pose3 T_source = values.at<gtsam::Pose3>(keys[0]) * T_calib;
  gtsam::Pose3 T_target(fixed_target_pose.matrix());
  if (!fixed_target_in_sensor_frame) {
    T_target = T_target * T_calib;
  }
  return Eigen::Isometry3d((T_target.inverse() * T_source).matrix());
}

inline gtsam::HessianFactor::shared_ptr build_calib_hessian_factor(
  bool is_binary,
  bool fixed_target_in_sensor_frame,
  const gtsam::KeyVector& keys,
  const gtsam::Pose3& T_calib,
  const Eigen::Matrix<double, 6, 6>& H_tt,
  const Eigen::Matrix<double, 6, 6>& H_ss,
  const Eigen::Matrix<double, 6, 6>& H_ts,
  const Eigen::Matrix<double, 6, 1>& b_t,
  const Eigen::Matrix<double, 6, 1>& b_s,
  double error) {
  // Sensor perturbation:
  //   delta_xi_s_i = A * delta_xi_i + delta_xi_c   (if active or body-fixed)
  //   delta_xi_s_j = A * delta_xi_j + delta_xi_c
  // where A = Ad_{T_calib^{-1}}.
  const Eigen::Matrix<double, 6, 6> A = T_calib.inverse().AdjointMap();
  const Eigen::Matrix<double, 6, 6> AT = A.transpose();

  if (is_binary) {
    Eigen::Matrix<double, 6, 6> H_ii = AT * H_tt * A;
    Eigen::Matrix<double, 6, 6> H_jj = AT * H_ss * A;
    const Eigen::Matrix<double, 6, 6> H_ij = AT * H_ts * A;
    const Eigen::Matrix<double, 6, 6> H_ic = AT * (H_tt + H_ts);
    const Eigen::Matrix<double, 6, 6> H_jc = AT * (H_ts.transpose() + H_ss);
    Eigen::Matrix<double, 6, 6> H_cc = H_tt + H_ts + H_ts.transpose() + H_ss;

    H_ii = 0.5 * (H_ii + H_ii.transpose());
    H_jj = 0.5 * (H_jj + H_jj.transpose());
    H_cc = 0.5 * (H_cc + H_cc.transpose());

    const Eigen::Matrix<double, 6, 1> b_i = AT * b_t;
    const Eigen::Matrix<double, 6, 1> b_j = AT * b_s;
    const Eigen::Matrix<double, 6, 1> b_c = b_t + b_s;

    return gtsam_points::make_shared_ptr<gtsam::HessianFactor>(
      keys[0],
      keys[1],
      keys[2],
      H_ii,
      H_ij,
      H_ic,
      -b_i,
      H_jj,
      H_jc,
      -b_j,
      H_cc,
      -b_c,
      error);
  }

  Eigen::Matrix<double, 6, 6> H_jj = AT * H_ss * A;
  H_jj = 0.5 * (H_jj + H_jj.transpose());
  const Eigen::Matrix<double, 6, 1> b_j = AT * b_s;

  if (fixed_target_in_sensor_frame) {
    const Eigen::Matrix<double, 6, 6> H_jc = AT * H_ss;
    Eigen::Matrix<double, 6, 6> H_cc = H_ss;
    H_cc = 0.5 * (H_cc + H_cc.transpose());
    const Eigen::Matrix<double, 6, 1> b_c = b_s;

    return gtsam_points::make_shared_ptr<gtsam::HessianFactor>(keys[0], keys[1], H_jj, H_jc, -b_j, H_cc, -b_c, error);
  }

  const Eigen::Matrix<double, 6, 6> H_jc = AT * (H_ts.transpose() + H_ss);
  Eigen::Matrix<double, 6, 6> H_cc = H_tt + H_ts + H_ts.transpose() + H_ss;
  H_cc = 0.5 * (H_cc + H_cc.transpose());
  const Eigen::Matrix<double, 6, 1> b_c = b_t + b_s;

  return gtsam_points::make_shared_ptr<gtsam::HessianFactor>(keys[0], keys[1], H_jj, H_jc, -b_j, H_cc, -b_c, error);
}

}  // namespace detail
}  // namespace gtsam_points
