// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#pragma once

#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam_points/util/gtsam_migration.hpp>
#include <gtsam_points/factors/integrated_matching_cost_factor.hpp>

namespace gtsam_points {

/**
 * @brief Wrapper factor that augments an IntegratedMatchingCostFactor (e.g., VGICP, GICP, ICP)
 *        with a 6-DOF extrinsic calibration variable T_body_sensor (gtsam::Pose3).
 *
 *        In binary mode (target_key, source_key, calib_key):
 *          T_target_sensor = T_target * T_calib
 *          T_source_sensor = T_source * T_calib
 *
 *        In fixed-target mode (fixed_target_pose, source_key, calib_key):
 *          If fixed_target_in_sensor_frame is true (default), fixed_target_pose is the target
 *          sensor/world pose and T_source_sensor = T_source * T_calib.
 *          If false, fixed_target_pose is a fixed body pose and T_target_sensor = fixed_target_pose * T_calib.
 */
class IntegratedMatchingCostCalibFactor : public gtsam::NonlinearFactor {
public:
  using shared_ptr = gtsam_points::shared_ptr<IntegratedMatchingCostCalibFactor>;

  /**
   * @brief Wrap a binary or unary IntegratedMatchingCostFactor with an extrinsic Pose3 key.
   * @param factor                        Underlying matching cost factor
   * @param calib_key                     Extrinsic calibration key (gtsam::Pose3: T_body_sensor)
   * @param fixed_target_in_sensor_frame  For unary factors, whether fixed_target_pose is in sensor/world frame (true) or body frame (false)
   */
  IntegratedMatchingCostCalibFactor(
    const IntegratedMatchingCostFactor::shared_ptr& factor,
    gtsam::Key calib_key,
    bool fixed_target_in_sensor_frame = true);

  virtual ~IntegratedMatchingCostCalibFactor() override;

  virtual size_t dim() const override { return is_binary ? 18 : 12; }

  virtual void print(const std::string& s = "", const gtsam::KeyFormatter& keyFormatter = gtsam::DefaultKeyFormatter) const override;

  virtual gtsam::NonlinearFactor::shared_ptr clone() const override;

  virtual double error(const gtsam::Values& values) const override;
  virtual gtsam::GaussianFactor::shared_ptr linearize(const gtsam::Values& values) const override;

  virtual size_t memory_usage() const;

  const IntegratedMatchingCostFactor::shared_ptr& get_factor() const { return factor; }

private:
  static gtsam::KeyVector make_keys(const IntegratedMatchingCostFactor::shared_ptr& factor, gtsam::Key calib_key);

  Eigen::Isometry3d calc_delta(const gtsam::Values& values) const;

private:
  bool is_binary;
  bool fixed_target_in_sensor_frame;
  IntegratedMatchingCostFactor::shared_ptr factor;
};

}  // namespace gtsam_points
