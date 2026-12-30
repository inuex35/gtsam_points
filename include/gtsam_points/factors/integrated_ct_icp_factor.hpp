// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#pragma once

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>

#include <gtsam_points/util/gtsam_migration.hpp>
#include <gtsam_points/factors/correspondence_snapshot_provider.hpp>
#include <stdexcept>
#include <gtsam_points/types/point_cloud.hpp>

namespace gtsam_points {

struct NearestNeighborSearch;

/**
 * @brief Continuous Time ICP Factor
 *        Bellenbach et al., "CT-ICP: Real-time Elastic LiDAR Odometry with Loop Closure", 2021
 */
template <typename TargetFrame = gtsam_points::PointCloud, typename SourceFrame = gtsam_points::PointCloud>
class IntegratedCT_ICPFactor_ : public gtsam::NonlinearFactor, public CorrespondenceSnapshotProvider {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  using shared_ptr = gtsam_points::shared_ptr<IntegratedCT_ICPFactor_<TargetFrame, SourceFrame>>;

  /**
   * @brief Constructor
   * @param source_t0_key   Key of the source pose at the beginning of the scan
   * @param source_t1_key   Key of the source pose at the end of the scan
   * @param target          Target point cloud
   * @param source          Source point cloud
   * @param target_tree     NN search for the target point cloud
   */
  IntegratedCT_ICPFactor_(
    gtsam::Key source_t0_key,
    gtsam::Key source_t1_key,
    const std::shared_ptr<const TargetFrame>& target,
    const std::shared_ptr<const SourceFrame>& source,
    const std::shared_ptr<const NearestNeighborSearch>& target_tree);

  /**
   * @brief Constructor
   * @param source_t0_key   Key of the source pose at the beginning of the scan
   * @param source_t1_key   Key of the source pose at the end of the scan
   * @param target          Target point cloud
   * @param source          Source point cloud
   */
  IntegratedCT_ICPFactor_(
    gtsam::Key source_t0_key,
    gtsam::Key source_t1_key,
    const std::shared_ptr<const TargetFrame>& target,
    const std::shared_ptr<const SourceFrame>& source);

  virtual ~IntegratedCT_ICPFactor_() override;

  /// @brief Print the factor information.
  virtual void print(const std::string& s = "", const gtsam::KeyFormatter& keyFormatter = gtsam::DefaultKeyFormatter) const override;

  virtual size_t memory_usage() const;

  virtual size_t dim() const override { return 6; }
  virtual double error(const gtsam::Values& values) const override;
  virtual gtsam::GaussianFactor::shared_ptr linearize(const gtsam::Values& values) const override;

  /// Create an independent fixed-correspondence factor at the given poses.
  /// The source cloud must stay immutable while snapshots are used.
  shared_ptr create_correspondence_factor(const gtsam::Values& values) const;
  bool supports_correspondence_snapshot() const override { return true; }
  gtsam::NonlinearFactor::shared_ptr create_correspondence_snapshot(const gtsam::Values& values) const override {
    return create_correspondence_factor(values);
  }
  bool has_fixed_correspondences() const { return fixed_correspondences_; }
  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return gtsam::NonlinearFactor::shared_ptr(new IntegratedCT_ICPFactor_(*this));
  }

  void set_num_threads(int n) { require_mutable_correspondences(); num_threads = n; }
  void set_max_correspondence_distance(double dist) { require_mutable_correspondences(); max_correspondence_distance_sq = dist * dist; }

  const std::vector<double>& get_time_table() const { return time_table; }
  const std::vector<int>& get_time_indices() const { return time_indices; }
  const std::vector<gtsam::Pose3>& get_source_poses() const { return source_poses; }

  std::vector<Eigen::Vector4d> deskewed_source_points(const gtsam::Values& values, bool local = false);

public:
  virtual void update_poses(const gtsam::Values& values) const;

protected:
  virtual void update_correspondences() const;
  void require_mutable_correspondences() const {
    if (fixed_correspondences_) throw std::logic_error("Fixed CT correspondence snapshot cannot be modified");
  }
  // Evaluation uses these call-local buffers on fixed snapshots rather than
  // changing the cache or interpolation anchor stored by the factor.
  struct PoseCache {
    std::vector<gtsam::Pose3> poses;
    std::vector<gtsam::Matrix6> derivatives_t0, derivatives_t1;
  };
  void compute_poses(const gtsam::Values& values, std::vector<gtsam::Pose3>& poses,
                     std::vector<gtsam::Matrix6>& derivatives_t0, std::vector<gtsam::Matrix6>& derivatives_t1) const;
  void prepare_evaluation(const gtsam::Values& values, PoseCache& local, bool linearizing) const;
  Eigen::Vector4d matched_point(int i) const;
  Eigen::Vector4d matched_normal(int i) const;

protected:
  int num_threads;
  double max_correspondence_distance_sq;

  std::shared_ptr<const NearestNeighborSearch> target_tree;

  std::vector<double> time_table;
  mutable std::vector<gtsam::Pose3> source_poses;
  mutable std::vector<gtsam::Matrix6> pose_derivatives_t0;
  mutable std::vector<gtsam::Matrix6> pose_derivatives_t1;

  std::vector<int> time_indices;
  mutable std::vector<long> correspondences;

  bool fixed_correspondences_ = false;
  std::vector<Eigen::Vector4d> fixed_target_points_;
  std::vector<Eigen::Vector4d> fixed_target_normals_;

  std::shared_ptr<const TargetFrame> target;
  std::shared_ptr<const SourceFrame> source;
};

using IntegratedCT_ICPFactor = IntegratedCT_ICPFactor_<>;

}  // namespace gtsam_points
