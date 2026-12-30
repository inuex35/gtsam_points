// SPDX-License-Identifier: MIT
#include <gtsam_points/factors/stateless_icp_factor.hpp>

#include <cmath>
#include <stdexcept>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam_points/ann/kdtree2.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace gtsam_points {

namespace {
double squared_gate(double distance) {
  if (!(distance > 0.0) || !std::isfinite(distance * distance) || distance * distance == 0.0) {
    throw std::invalid_argument("ICP correspondence distance must have a positive, finite square");
  }
  return distance * distance;
}

PointCloudCPU::ConstPtr copy_points(const PointCloud::ConstPtr& input) {
  if (!input || (input->size() && !input->points)) {
    throw std::invalid_argument("Stateless ICP requires CPU point coordinates");
  }
  auto result = std::make_shared<PointCloudCPU>();
  if (input->size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Point cloud is too large");
  }
  for (size_t i = 0; i < input->size(); ++i) {
    if (!input->points[i].allFinite() || input->points[i].w() != 1.0) {
      throw std::invalid_argument("Stateless ICP requires finite homogeneous points (x,y,z,1)");
    }
  }
  if (input->size()) result->add_points(input->points, static_cast<int>(input->size()));
  return result;
}

bool equal_points(const PointCloudCPU& a, const PointCloudCPU& b, double tol) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if ((a.points[i] - b.points[i]).norm() > tol) return false;
  }
  return true;
}
}  // namespace

struct StatelessICPFactor::Geometry {
  Geometry(const PointCloud::ConstPtr& target, const PointCloud::ConstPtr& source)
  : target(copy_points(target)),
    source(copy_points(source)),
    tree(this->target->size() ? std::make_unique<KdTree2<PointCloud>>(this->target) : nullptr) {}

  const PointCloudCPU::ConstPtr target;
  const PointCloudCPU::ConstPtr source;
  const std::unique_ptr<const KdTree2<PointCloud>> tree;
};

struct StatelessICPFactor::Quadratic {
  using Matrix6 = Eigen::Matrix<double, 6, 6>;
  using Vector6 = Eigen::Matrix<double, 6, 1>;
  Matrix6 H_target = Matrix6::Zero(), H_source = Matrix6::Zero(), H_cross = Matrix6::Zero();
  Vector6 b_target = Vector6::Zero(), b_source = Vector6::Zero();
};

StatelessICPFactor::StatelessICPFactor(
  gtsam::Key target_key,
  gtsam::Key source_key,
  const PointCloud::ConstPtr& target,
  const PointCloud::ConstPtr& source,
  double max_correspondence_distance)
: gtsam::NonlinearFactor(gtsam::KeyVector{target_key, source_key}),
  binary_(true),
  fixed_target_pose_(gtsam::Pose3::Identity()),
  gate_sq_(squared_gate(max_correspondence_distance)),
  geometry_(std::make_shared<Geometry>(target, source)) {
  if (target_key == source_key) throw std::invalid_argument("Stateless ICP requires two distinct keys");
}

StatelessICPFactor::StatelessICPFactor(
  const gtsam::Pose3& fixed_target_pose,
  gtsam::Key source_key,
  const PointCloud::ConstPtr& target,
  const PointCloud::ConstPtr& source,
  double max_correspondence_distance)
: gtsam::NonlinearFactor(gtsam::KeyVector{source_key}),
  binary_(false),
  fixed_target_pose_(fixed_target_pose),
  gate_sq_(squared_gate(max_correspondence_distance)),
  geometry_(std::make_shared<Geometry>(target, source)) {}

StatelessICPFactor::~StatelessICPFactor() = default;

size_t StatelessICPFactor::dim() const {
  return 3 * geometry_->source->size();
}

gtsam::Pose3 StatelessICPFactor::relative_pose(const gtsam::Values& values) const {
  const auto& target_pose = binary_ ? values.at<gtsam::Pose3>(keys()[0]) : fixed_target_pose_;
  const auto& source_pose = values.at<gtsam::Pose3>(keys().back());
  return target_pose.between(source_pose);
}

double StatelessICPFactor::evaluate(const gtsam::Pose3& delta, Quadratic* quadratic) const {
  const Eigen::Matrix3d R = delta.rotation().matrix();
  const Eigen::Vector3d t = delta.translation();
  double cost = 0.0;
  for (size_t i = 0; i < geometry_->source->size(); ++i) {
    const Eigen::Vector3d p = geometry_->source->points[i].head<3>();
    const Eigen::Vector3d transformed = R * p + t;
    const Eigen::Vector4d query(transformed.x(), transformed.y(), transformed.z(), 1.0);
    size_t index = 0;
    double distance_sq = 0.0;
    if (!geometry_->tree || !geometry_->tree->knn_search(query.data(), 1, &index, &distance_sq, gate_sq_)) {
      cost += gate_sq_;
      continue;
    }
    const Eigen::Vector3d residual = geometry_->target->points[index].head<3>() - transformed;
    const double residual_sq = residual.squaredNorm();
    if (residual_sq >= gate_sq_) {
      cost += gate_sq_;
      continue;
    }
    cost += residual_sq;
    if (!quadratic) continue;

    // Right-local Pose3 perturbations, consistent with GTSAM's retract().
    // r = q - (R p + t); H = J^T J, b = J^T r.
    Eigen::Matrix<double, 3, 6> J_source;
    J_source << R * gtsam::SO3::Hat(p), -R;
    quadratic->H_source.noalias() += J_source.transpose() * J_source;
    quadratic->b_source.noalias() += J_source.transpose() * residual;

    if (binary_) {
      Eigen::Matrix<double, 3, 6> J_target;
      J_target << -gtsam::SO3::Hat(transformed), Eigen::Matrix3d::Identity();
      quadratic->H_target.noalias() += J_target.transpose() * J_target;
      quadratic->H_cross.noalias() += J_target.transpose() * J_source;
      quadratic->b_target.noalias() += J_target.transpose() * residual;
    }
  }
  return cost;
}

double StatelessICPFactor::error(const gtsam::Values& values) const {
  return 0.5 * evaluate(relative_pose(values), nullptr);
}

gtsam::GaussianFactor::shared_ptr StatelessICPFactor::linearize(const gtsam::Values& values) const {
  Quadratic quadratic;
  const double constant = evaluate(relative_pose(values), &quadratic);
  if (binary_) {
    return gtsam::GaussianFactor::shared_ptr(new gtsam::HessianFactor(
      keys()[0], keys()[1], quadratic.H_target, quadratic.H_cross, -quadratic.b_target, quadratic.H_source, -quadratic.b_source, constant));
  }
  return gtsam::GaussianFactor::shared_ptr(new gtsam::HessianFactor(keys()[0], quadratic.H_source, -quadratic.b_source, constant));
}

gtsam::NonlinearFactor::shared_ptr StatelessICPFactor::clone() const {
  return gtsam::NonlinearFactor::shared_ptr(new StatelessICPFactor(*this));
}

bool StatelessICPFactor::equals(const gtsam::NonlinearFactor& other, double tol) const {
  const auto* f = dynamic_cast<const StatelessICPFactor*>(&other);
  if (!f || !gtsam::NonlinearFactor::equals(other, tol) || binary_ != f->binary_ ||
      !fixed_target_pose_.equals(f->fixed_target_pose_, tol) || std::abs(gate_sq_ - f->gate_sq_) > tol) return false;
  return geometry_ == f->geometry_ ||
         (equal_points(*geometry_->source, *f->geometry_->source, tol) && equal_points(*geometry_->target, *f->geometry_->target, tol));
}

void StatelessICPFactor::print(const std::string& s, const gtsam::KeyFormatter& keyFormatter) const {
  std::cout << s << "StatelessICPFactor(";
  if (binary_) std::cout << keyFormatter(keys()[0]);
  else std::cout << "fixed";
  std::cout << ", " << keyFormatter(keys().back()) << "), gate=" << std::sqrt(gate_sq_)
            << ", target=" << geometry_->target->size() << ", source=" << geometry_->source->size() << "\n";
}

}  // namespace gtsam_points
