// SPDX-License-Identifier: MIT
#include <gtsam_points/factors/stateless_icp_factor.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <array>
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
// Shared exact candidate certificates for occupied spatial cells. Unlike
// a per-factor anchor, a spatial cell is useful throughout the trajectory.
using CellKey = std::array<int32_t,3>;
struct CellHash {
  size_t operator()(const CellKey& k) const {
    size_t h=0;
    for (int32_t x:k) h ^= std::hash<int32_t>{}(x) + 0x9e3779b9U + (h<<6) + (h>>2);
    return h;
  }
};
struct SpatialCertificates {
  SpatialCertificates(const PointCloudCPU& points, const KdTree2<PointCloud>& tree,
                      const StatelessICPCloud::GridOptions& opts)
  : cell_size(opts.cell_size), count(std::min(opts.cached_neighbors,points.size())) {
    const size_t k=std::min(count+1,points.size());
    std::vector<size_t> ids(k);
    std::vector<double> distances(k);
    cells.reserve(points.size());
    for(size_t i=0;i<points.size();++i) {
      CellKey key;
      if(!key_of(points.points[i].head<3>(),key) || cells.count(key)) continue;
      const auto center=cell_center(key);
      if(!center.allFinite()) continue;
      if(tree.index->knn_search(center,static_cast<int>(k),ids.data(),distances.data())!=k) continue;
      const size_t slot=outside.size();
      cells.emplace(key,slot);
      outside.push_back(k==count ? std::numeric_limits<double>::infinity() : std::sqrt(distances[count]));
      for(size_t j=0;j<count;++j) indices.push_back(static_cast<uint32_t>(ids[j]));
    }
  }
  bool key_of(const Eigen::Vector3d& q,CellKey& key) const {
    for(int j=0;j<3;++j) {
      const double x=std::floor(q(j)/cell_size);
      if(!std::isfinite(x) || x<std::numeric_limits<int32_t>::min() || x>std::numeric_limits<int32_t>::max()) return false;
      key[j]=static_cast<int32_t>(x);
    }
    return true;
  }
  Eigen::Vector3d cell_center(const CellKey& key) const {
    return cell_size*Eigen::Vector3d(double(key[0])+.5,double(key[1])+.5,double(key[2])+.5);
  }
  const double cell_size;
  const size_t count;
  std::unordered_map<CellKey,size_t,CellHash> cells;
  std::vector<uint32_t> indices;
  std::vector<double> outside;
};
std::unique_ptr<const SpatialCertificates> make_grid(
  const PointCloudCPU& points, const KdTree2<PointCloud>* tree,
  const std::optional<StatelessICPCloud::GridOptions>& opts) {
  if(!opts) return nullptr;
  if(!(opts->cell_size>0.0) || !std::isfinite(opts->cell_size) || opts->cached_neighbors<1 || opts->cached_neighbors>64)
    throw std::invalid_argument("invalid spatial certificate options");
  if(!tree) return nullptr;
  return std::make_unique<SpatialCertificates>(points,*tree,*opts);
}

// Exact certification, including a candidate upper bound when the proof
// fails. When the lower bound is <=0, no certificate can succeed; avoid
// enumerating all K candidates and use only the first for a search bound.
bool resolve_candidates(const PointCloudCPU& target,const Eigen::Vector3d& query,
                        const Eigen::Vector3d& center,const uint32_t* candidates,
                        size_t count,double outside,double gate_sq,double gate,
                        size_t& index,double& best_sq,bool& matched,KnnSetting& setting) {
  const double displacement=(query-center).norm();
  const double scale=1.0+query.cwiseAbs().sum()+center.cwiseAbs().sum()+
    (std::isfinite(outside)?outside:0.0);
  const double margin=128.0*std::numeric_limits<double>::epsilon()*scale;
  if(!std::isfinite(margin) || !std::isfinite(displacement)) return false;
  const double bound=outside-displacement-margin;
  const size_t check=bound>0.0?count:1;
  double second_sq=std::numeric_limits<double>::infinity();
  best_sq=std::numeric_limits<double>::infinity();
  for(size_t j=0;j<check;++j) {
    const size_t k=candidates[j];
    const double d=(target.points[k].head<3>()-query).squaredNorm();
    if(d<best_sq) {second_sq=best_sq;best_sq=d;index=k;}
    else if(d<second_sq) second_sq=d;
  }
  const double best=std::sqrt(best_sq);
  if(!std::isfinite(best)) return false;
  if(check==count && best_sq>=gate_sq && bound>gate) {
    matched=false;
    return true;
  }
  if(check==count && best_sq<gate_sq && bound>best && std::sqrt(second_sq)>best+margin) {
    matched=true;
    return true;
  }
  if(best_sq<gate_sq) setting.max_sq_dist=std::min(setting.max_sq_dist,(best+margin)*(best+margin));
  return false;
}
}  // namespace

struct StatelessICPCloud::Impl {
  Impl(const PointCloud::ConstPtr& input, bool build_tree,
       std::optional<GridOptions> options = std::nullopt)
  : points(copy_points(input)),
    tree(build_tree && points->size() ? std::make_unique<KdTree2<PointCloud>>(points) : nullptr),
    grid(make_grid(*points,tree.get(),options)) {}
  const PointCloudCPU::ConstPtr points;
  const std::unique_ptr<const KdTree2<PointCloud>> tree;
  const std::unique_ptr<const SpatialCertificates> grid;
};

StatelessICPCloud::StatelessICPCloud(const PointCloud::ConstPtr& cloud) : StatelessICPCloud(cloud, true) {}
StatelessICPCloud::StatelessICPCloud(const PointCloud::ConstPtr& cloud, bool build_tree)
: impl_(std::make_shared<Impl>(cloud, build_tree)) {}
StatelessICPCloud::StatelessICPCloud(const PointCloud::ConstPtr& cloud,const GridOptions& grid)
: impl_(std::make_shared<Impl>(cloud,true,grid)) {}
StatelessICPCloud::~StatelessICPCloud() = default;
size_t StatelessICPCloud::size() const { return impl_->points->size(); }

// For each source point remember K nearest target point IDs and the distance
// to the (K+1)th neighbor at the anchor. Triangle inequality provides a lower
// bound on all omitted candidates at a new query. No updates after creation.
struct StatelessICPFactor::Certificate {
  Certificate(const gtsam::Pose3& anchor, size_t count, size_t n)
  : R(anchor.rotation().matrix()), t(anchor.translation()), count(count),
    indices(n * count), outside_distance(n) {}
  const Eigen::Matrix3d R;
  const Eigen::Vector3d t;
  const size_t count;
  std::vector<uint32_t> indices;
  std::vector<double> outside_distance;
};

std::shared_ptr<const StatelessICPFactor::Certificate> StatelessICPFactor::create_certificate(
  const std::optional<gtsam::Pose3>& anchor, size_t count) const {
  if (!anchor || count == 0 || target_->size() == 0 || source_->size() == 0) return nullptr;
  if (count > 64) throw std::invalid_argument("cached_neighbors must not exceed 64");
  count = std::min(count, target_->size());
  const size_t k = std::min(count + 1, target_->size());
  auto cert = std::make_shared<Certificate>(*anchor, count, source_->size());
  if (!cert->R.allFinite() || !cert->t.allFinite())
    throw std::invalid_argument("relative anchor must be finite");
  std::vector<size_t> ids(k);
  std::vector<double> distances(k);
  for (size_t i = 0; i < source_->size(); ++i) {
    const Eigen::Vector3d query = cert->R * source_->impl_->points->points[i].head<3>() + cert->t;
    if (!query.allFinite()) return nullptr; // disable optimization for extreme values
    const size_t n = target_->impl_->tree->index->knn_search(query, static_cast<int>(k), ids.data(), distances.data());
    if (n != k) return nullptr;
    for (size_t j = 0; j < count; ++j) cert->indices[i * count + j] = static_cast<uint32_t>(ids[j]);
    cert->outside_distance[i] = k == count ? std::numeric_limits<double>::infinity() : std::sqrt(distances[count]);
  }
  return cert;
}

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
  double max_distance, std::optional<gtsam::Pose3> anchor, size_t count)
: gtsam::NonlinearFactor(gtsam::KeyVector{target_key, source_key}), binary_(true),
  fixed_target_pose_(gtsam::Pose3::Identity()), gate_sq_(squared_gate(max_distance)),
  target_(std::move(target)), source_(std::move(source)) {
  if (target_key == source_key) throw std::invalid_argument("Stateless ICP requires two distinct keys");
  if (!target_ || !source_) throw std::invalid_argument("Stateless ICP requires valid point clouds");
  certificate_ = create_certificate(anchor, count);
}

StatelessICPFactor::StatelessICPFactor(
  const gtsam::Pose3& fixed_target_pose, gtsam::Key source_key,
  StatelessICPCloud::ConstPtr target, StatelessICPCloud::ConstPtr source,
  double max_distance, std::optional<gtsam::Pose3> anchor, size_t count)
: gtsam::NonlinearFactor(gtsam::KeyVector{source_key}), binary_(false),
  fixed_target_pose_(fixed_target_pose), gate_sq_(squared_gate(max_distance)),
  target_(std::move(target)), source_(std::move(source)) {
  if (!target_ || !source_) throw std::invalid_argument("Stateless ICP requires valid point clouds");
  certificate_ = create_certificate(anchor, count);
}

StatelessICPFactor::~StatelessICPFactor() = default;
size_t StatelessICPFactor::dim() const { return 3 * source_->size(); }

gtsam::Pose3 StatelessICPFactor::relative_pose(const gtsam::Values& values) const {
  const auto& target_pose = binary_ ? values.at<gtsam::Pose3>(keys()[0]) : fixed_target_pose_;
  const auto& source_pose = values.at<gtsam::Pose3>(keys().back());
  return target_pose.between(source_pose);
}

double StatelessICPFactor::evaluate(const gtsam::Pose3& delta, Quadratic* quadratic, SearchStatistics* stats) const {
  const Eigen::Matrix3d R = delta.rotation().matrix();
  const Eigen::Vector3d t = delta.translation();
  const auto& target = *target_->impl_->points;
  const auto& source = *source_->impl_->points;
  const auto& tree = target_->impl_->tree;
  double cost = 0.0;
  const double gate = std::sqrt(gate_sq_);
  for (size_t i = 0; i < source.size(); ++i) {
    const Eigen::Vector3d p = source.points[i].head<3>();
    const Eigen::Vector3d query = R * p + t;
    size_t index = 0;
    double best_sq = gate_sq_;
    bool resolved = !tree, matched = false;
    KnnSetting setting;
    setting.max_sq_dist = gate_sq_;
    if (certificate_) {
      const Eigen::Vector3d anchor_query=certificate_->R*p+certificate_->t;
      resolved=resolve_candidates(target,query,anchor_query,
        certificate_->indices.data()+i*certificate_->count,certificate_->count,
        certificate_->outside_distance[i],gate_sq_,gate,index,best_sq,matched,setting);
      if(resolved && stats) ++stats->certified;
    }
    if(!resolved && target_->impl_->grid) {
      const auto& grid=*target_->impl_->grid;
      CellKey key;
      if(grid.key_of(query,key)) {
        const auto cell=grid.cells.find(key);
        if(cell!=grid.cells.end()) {
          const size_t slot=cell->second;
          resolved=resolve_candidates(target,query,grid.cell_center(key),
            grid.indices.data()+slot*grid.count,grid.count,grid.outside[slot],
            gate_sq_,gate,index,best_sq,matched,setting);
          if(resolved && stats) {++stats->certified;++stats->grid_certified;}
        }
      }
    }
    if (!resolved) {
      if (stats) ++stats->tree_searches;
      matched = tree->index->knn_search<1>(query, &index, &best_sq, setting) != 0;
      // A rounded bound must never reject a valid closest point.
      if (!matched && setting.max_sq_dist < gate_sq_) {
        setting.max_sq_dist = gate_sq_;
        matched = tree->index->knn_search<1>(query, &index, &best_sq, setting) != 0;
      }
    }
    if (!matched) {
      cost += gate_sq_;
      if (stats) ++stats->outliers;
      continue;
    }
    const Eigen::Vector3d residual = target.points[index].head<3>() - query;
    const double residual_sq = residual.squaredNorm();
    if (residual_sq >= gate_sq_) {
      cost += gate_sq_;
      if (stats) ++stats->outliers;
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

StatelessICPFactor::SearchStatistics StatelessICPFactor::search_statistics(const gtsam::Values& values) const {
  SearchStatistics stats;
  evaluate(relative_pose(values), nullptr, &stats);
  return stats;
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
