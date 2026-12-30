// SPDX-License-Identifier: MIT
#pragma once

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam_points/types/point_cloud.hpp>
#include <gtsam_points/util/gtsam_migration.hpp>

namespace gtsam_points {

/**
 * @brief Experimental stateless CPU point-to-point ICP factor.
 *
 * Minimizes 0.5 sum_i min(d^2, min_j ||q_j - T_target^-1 T_source p_i||^2).
 * Both error() and linearize() perform their own exact nearest-neighbor search,
 * using immutable point coordinates copied at construction. No correspondence
 * cache or optimizer hooks are required. The Gauss-Newton approximation holds
 * the selected neighbor fixed locally; outliers contribute constant d^2/2.
 *
 * At a correspondence switch or gate boundary the objective is generally not
 * differentiable. At the gate boundary the constant (zero-gradient) branch is
 * selected. This is a point-to-point objective, not a general GICP formulation.
 */
class StatelessICPFactor : public gtsam::NonlinearFactor {
public:
  using shared_ptr = gtsam_points::shared_ptr<StatelessICPFactor>;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  StatelessICPFactor(
    gtsam::Key target_key,
    gtsam::Key source_key,
    const PointCloud::ConstPtr& target,
    const PointCloud::ConstPtr& source,
    double max_correspondence_distance = 1.0);

  StatelessICPFactor(
    const gtsam::Pose3& fixed_target_pose,
    gtsam::Key source_key,
    const PointCloud::ConstPtr& target,
    const PointCloud::ConstPtr& source,
    double max_correspondence_distance = 1.0);

  ~StatelessICPFactor() override;
  size_t dim() const override;
  double error(const gtsam::Values& values) const override;
  gtsam::GaussianFactor::shared_ptr linearize(const gtsam::Values& values) const override;
  gtsam::NonlinearFactor::shared_ptr clone() const override;
  bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;
  void print(const std::string& s = "", const gtsam::KeyFormatter& keyFormatter = gtsam::DefaultKeyFormatter) const override;

private:
  struct Geometry;
  struct Quadratic;

  gtsam::Pose3 relative_pose(const gtsam::Values& values) const;
  double evaluate(const gtsam::Pose3& delta, Quadratic* quadratic) const;

  bool binary_;
  gtsam::Pose3 fixed_target_pose_;
  double gate_sq_;
  std::shared_ptr<const Geometry> geometry_;
};

}  // namespace gtsam_points
