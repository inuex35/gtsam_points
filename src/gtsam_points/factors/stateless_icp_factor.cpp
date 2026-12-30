// SPDX-License-Identifier: MIT
#include <gtsam_points/factors/stateless_icp_factor.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam_points/ann/kdtree2.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace gtsam_points {
namespace {
double squared_gate(double distance) {
  if (!(distance > 0.0) || !std::isfinite(distance * distance) || distance * distance == 0.0)
    throw std::invalid_argument("ICP correspondence distance must have a positive, finite square");
  return distance * distance;
}

PointCloudCPU::ConstPtr copy_points(const PointCloud::ConstPtr& input) {
  if (!input || (input->size() && !input->points))
    throw std::invalid_argument("Stateless ICP requires CPU point coordinates");
  auto result = std::make_shared<PointCloudCPU>();
  if (input->size() > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Point cloud is too large");
  for (size_t i = 0; i < input->size(); ++i) {
    if (!input->points[i].allFinite() || input->points[i].w() != 1.0)
      throw std::invalid_argument("Stateless ICP requires finite homogeneous points (x,y,z,1)");
  }
  if (input->size()) result->add_points(input->points, static_cast<int>(input->size()));
  return result;
}

bool equal_points(const PointCloudCPU& a, const PointCloudCPU& b, double tol) {
  if (&a == &b) return true;
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if ((a.points[i] - b.points[i]).norm() > tol) return false;
  }
  return true;
}
}  // namespace

struct StatelessICPCloud::Impl {
  Impl(const PointCloud::ConstPtr& input, bool build_tree)
  : points(copy_points(input)),
    tree(build_tree && points->size() ? std::make_unique<KdTree2<PointCloud>>(points) : nullptr) {}
  const PointCloudCPU::ConstPtr points;
  const std::unique_ptr<const KdTree2<PointCloud>> tree;
};

StatelessICPCloud::StatelessICPCloud(const PointCloud::ConstPtr& cloud) : StatelessICPCloud(cloud, true) {}
StatelessICPCloud::StatelessICPCloud(const PointCloud::ConstPtr& cloud, bool build_tree)
: impl_(std::make_shared<Impl>(cloud, build_tree)) {}
StatelessICPCloud::~StatelessICPCloud() = default;
size_t StatelessICPCloud::size() const { return impl_->points->size(); }

struct StatelessICPFactor::Quadratic {
  Eigen::Matrix3d pp = Eigen::Matrix3d::Zero();
  Eigen::Vector3d p_sum = Eigen::Vector3d::Zero();
  gtsam::Vector6 b = gtsam::Vector6::Zero();
  size_t n = 0;

  gtsam::Matrix6 hessian() const {
    gtsam::Matrix6 H = gtsam::Matrix6::Zero();
    H.topLeftCorner<3,3>() = -pp;
    H(0,0) = pp(1,1) + pp(2,2);
    H(1,1) = pp(0,0) + pp(2,2);
    H(2,2) = pp(0,0) + pp(1,1);
    H.topRightCorner<3,3>() = gtsam::SO3::Hat(p_sum);
    H.bottomLeftCorner<3,3>() = -H.topRightCorner<3,3>();
    H.bottomRightCorner<3,3>().diagonal().setConstant(static_cast<double>(n));
    return H;
  }
};

StatelessICPFactor::StatelessICPFactor(
  gtsam::Key target_key, gtsam::Key source_key,
  const PointCloud::ConstPtr& target, const PointCloud::ConstPtr& source, double max_distance)
: StatelessICPFactor(target_key, source_key,
    std::make_shared<StatelessICPCloud>(target),
    StatelessICPCloud::ConstPtr(new StatelessICPCloud(source, false)), max_distance) {}

StatelessICPFactor::StatelessICPFactor(
  const gtsam::Pose3& fixed_target_pose, gtsam::Key source_key,
  const PointCloud::ConstPtr& target, const PointCloud::ConstPtr& source, double max_distance)
: StatelessICPFactor(fixed_target_pose, source_key,
    std::make_shared<StatelessICPCloud>(target),
    StatelessICPCloud::ConstPtr(new StatelessICPCloud(source, false)), max_distance) {}

StatelessICPFactor::StatelessICPFactor(
  gtsam::Key target_key, gtsam::Key source_key,
  StatelessICPCloud::ConstPtr target, StatelessICPCloud::ConstPtr source,
  double max_distance)
: gtsam::NonlinearFactor(gtsam::KeyVector{target_key, source_key}), binary_(true),
  fixed_target_pose_(gtsam::Pose3::Identity()), gate_sq_(squared_gate(max_distance)),
  target_(std::move(target)), source_(std::move(source)) {
  if (target_key == source_key) throw std::invalid_argument("Stateless ICP requires two distinct keys");
  if (!target_ || !source_) throw std::invalid_argument("Stateless ICP requires valid point clouds");
}

StatelessICPFactor::StatelessICPFactor(
  const gtsam::Pose3& fixed_target_pose, gtsam::Key source_key,
  StatelessICPCloud::ConstPtr target, StatelessICPCloud::ConstPtr source,
  double max_distance)
: gtsam::NonlinearFactor(gtsam::KeyVector{source_key}), binary_(false),
  fixed_target_pose_(fixed_target_pose), gate_sq_(squared_gate(max_distance)),
  target_(std::move(target)), source_(std::move(source)) {
  if (!target_ || !source_) throw std::invalid_argument("Stateless ICP requires valid point clouds");
}

StatelessICPFactor::~StatelessICPFactor() = default;
size_t StatelessICPFactor::dim() const { return 3 * source_->size(); }

gtsam::Pose3 StatelessICPFactor::relative_pose(const gtsam::Values& values) const {
  const auto& target_pose = binary_ ? values.at<gtsam::Pose3>(keys()[0]) : fixed_target_pose_;
  const auto& source_pose = values.at<gtsam::Pose3>(keys().back());
  return target_pose.between(source_pose);
}

double StatelessICPFactor::evaluate(const gtsam::Pose3& delta, Quadratic* quadratic) const {
  const Eigen::Matrix3d R = delta.rotation().matrix();
  const Eigen::Vector3d t = delta.translation();
  const auto& target = *target_->impl_->points;
  const auto& source = *source_->impl_->points;
  const auto& tree = target_->impl_->tree;
  double cost = 0.0;
  for (size_t i = 0; i < source.size(); ++i) {
    const Eigen::Vector3d p = source.points[i].head<3>();
    const Eigen::Vector3d query = R * p + t;
    size_t index = 0;
    double distance_sq = 0.0;
    KnnSetting setting;
    setting.max_sq_dist = gate_sq_;
    if (!tree || !tree->index->knn_search<1>(query, &index, &distance_sq, setting)) {
      cost += gate_sq_;
      continue;
    }
    const Eigen::Vector3d residual = target.points[index].head<3>() - query;
    const double residual_sq = residual.squaredNorm();
    if (residual_sq >= gate_sq_) {
      cost += gate_sq_;
      continue;
    }
    cost += residual_sq;
    if (!quadratic) continue;

    // J_relative = R [hat(p), -I]. Accumulate the 3x3 moments rather than
    // constructing a 3x6 Jacobian and multiplying three 6x6 blocks per point.
    quadratic->pp.noalias() += p * p.transpose();
    quadratic->p_sum += p;
    const Eigen::Vector3d local_residual = R.transpose() * residual;
    quadratic->b.head<3>() += local_residual.cross(p);
    quadratic->b.tail<3>() -= local_residual;
    ++quadratic->n;
  }
  return cost;
}

double StatelessICPFactor::error(const gtsam::Values& values) const {
  return 0.5 * evaluate(relative_pose(values), nullptr);
}

gtsam::GaussianFactor::shared_ptr StatelessICPFactor::linearize(const gtsam::Values& values) const {
  const auto delta = relative_pose(values);
  Quadratic quadratic;
  const double constant = evaluate(delta, &quadratic);
  const gtsam::Matrix6 H = quadratic.hessian();
  if (binary_) {
    // Right local coordinates: d(delta) = d(source) - Ad(delta^-1) d(target).
    // All factors of relative pose can use this chain rule once per factor.
    const gtsam::Matrix6 A = -delta.inverse().AdjointMap();
    const gtsam::Matrix6 cross = A.transpose() * H;
    const gtsam::Matrix6 H_target = cross * A;
    const gtsam::Vector6 b_target = A.transpose() * quadratic.b;
    return gtsam::GaussianFactor::shared_ptr(new gtsam::HessianFactor(
      keys()[0], keys()[1], H_target, cross, -b_target, H, -quadratic.b, constant));
  }
  return gtsam::GaussianFactor::shared_ptr(new gtsam::HessianFactor(keys()[0], H, -quadratic.b, constant));
}

gtsam::NonlinearFactor::shared_ptr StatelessICPFactor::clone() const {
  return gtsam::NonlinearFactor::shared_ptr(new StatelessICPFactor(*this));
}

bool StatelessICPFactor::equals(const gtsam::NonlinearFactor& other, double tol) const {
  const auto* f = dynamic_cast<const StatelessICPFactor*>(&other);
  if (!f || !gtsam::NonlinearFactor::equals(other, tol) || binary_ != f->binary_ ||
      !fixed_target_pose_.equals(f->fixed_target_pose_, tol) || std::abs(gate_sq_ - f->gate_sq_) > tol) return false;
  return equal_points(*source_->impl_->points, *f->source_->impl_->points, tol) &&
         equal_points(*target_->impl_->points, *f->target_->impl_->points, tol);
}

void StatelessICPFactor::print(const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << s << "StatelessICPFactor(";
  if (binary_) std::cout << keyFormatter(keys()[0]);
  else std::cout << "fixed";
  std::cout << ", " << keyFormatter(keys().back()) << "), gate=" << std::sqrt(gate_sq_)
            << ", target=" << target_->size() << ", source=" << source_->size() << "\n";
}
}  // namespace gtsam_points
