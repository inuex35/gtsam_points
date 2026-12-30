// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam_points/factors/integrated_icp_factor.hpp>
#include <gtsam_points/factors/stateless_icp_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/util/read_points.hpp>

namespace {
using namespace gtsam;
using namespace gtsam_points;
using Clock = std::chrono::steady_clock;

constexpr double gate = 2.0;
struct Data {
  std::vector<PointCloudCPU::ConstPtr> clouds;
  std::vector<Pose3> initial, reference;
  std::vector<std::vector<Key>> neighbors;
  size_t loop_edges = 0;
};

Data load_data(const std::string& directory) {
  Data data;
  std::ifstream graph(directory + "/graph.txt");
  if (!graph) throw std::runtime_error("missing graph.txt");
  for (int i = 0; ; ++i) {
    std::string token;
    if (!(graph >> token)) break;
    double x,y,z,qx,qy,qz,qw;
    if (!(graph >> x >> y >> z >> qx >> qy >> qz >> qw) ||
        token != "v" + std::to_string(i))
      throw std::runtime_error("invalid pose in graph.txt");
    const Pose3 pose(Rot3::Quaternion(qw,qx,qy,qz), Point3(x,y,z));
    data.reference.push_back(pose);
    std::ostringstream path;
    path << directory << "/" << std::setw(6) << std::setfill('0') << i << "/points.bin";
    auto points = gtsam_points::read_points(path.str());
    if (points.empty()) throw std::runtime_error("empty point cloud");
    data.clouds.push_back(std::make_shared<PointCloudCPU>(points));
  }
  if (data.clouds.size() < 2) throw std::runtime_error("need at least two frames");
  for (size_t i=0; i<data.clouds.size(); ++i) {
    const double n = data.clouds.size() <= 5 ? double(i) : std::sin(0.23*i);
    Vector6 perturbation;
    perturbation << 0.018*n, -0.007*n, 0.012*n, 0.08*n, -0.04*n, 0.025*n;
    data.initial.push_back(data.reference[i].retract(perturbation));
    std::vector<Key> targets;
    if (i>0) targets.push_back(i-1);
    if (i>1) targets.push_back(i-2);
    // Reference-assisted loop association, not an evaluated loop detector.
    if (i>=20) {
      double best=8.0;
      Key nearest=0;
      bool found=false;
      for (Key k=0; k<=i-20; ++k) {
        const double d=(data.reference[i].translation()-data.reference[k].translation()).norm();
        if (d<best) { best=d; nearest=k; found=true; }
      }
      if (found) { targets.push_back(nearest); ++data.loop_edges; }
    }
    data.neighbors.push_back(std::move(targets));
  }
  return data;
}

double ms(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end-start).count();
}

struct Edge {
  Key target, source;
  size_t index = 0;
  IntegratedICPFactor::shared_ptr prototype;
  StatelessICPFactor::shared_ptr stateless;
};

struct Result {
  double prepare = 0, update = 0, estimate = 0, total = 0, cost = 0;
  size_t added = 0, replaced = 0, reeliminated = 0, recalculated = 0, updates = 0;
  std::vector<double> update_times, loop_times;
  size_t certified_final=0, search_final=0;
  Values values;
};

Result run(const Data& data, size_t method, double threshold, bool evaluate_error,
           int iterations, size_t cached_neighbors) {
  const bool snapshot=method==0;
  const bool certified=method==2;
  const bool grid=method==3;
  ISAM2Params params;
  params.relinearizeSkip = 1;
  params.relinearizeThreshold = threshold;
  params.enablePartialRelinearizationCheck = false;
  params.findUnusedFactorSlots = true;
  params.evaluateNonlinearError = evaluate_error;
  params.enableAdaptiveReorder = false;
  params.setOptimizationParams(ISAM2GaussNewtonParams(0.0));
  ISAM2 isam(params);

  Result result;
  std::vector<Edge> edges;
  std::vector<StatelessICPCloud::ConstPtr> shared(data.clouds.size());
  Values initial;
  initial.insert(0, data.initial[0]);
  NonlinearFactorGraph prior;
  prior.add(PriorFactor<Pose3>(0, data.initial[0], noiseModel::Isotropic::Sigma(6, 0.001)));
  isam.update(prior, initial);
  result.values = isam.calculateEstimate();

  for (Key frame=1; frame<data.clouds.size(); ++frame) {
    for (int iteration=0; iteration<iterations; ++iteration) {
      const auto begin = Clock::now();
      NonlinearFactorGraph add;
      Values new_values;
      FactorIndices remove;
      std::vector<size_t> incoming;
      // Predict the actual next linearization point with the configured full
      // threshold check. The graph has no marginalized/fixed variables.
      Values anchor;
      std::vector<bool> relin(frame+1, false);
      if (snapshot) {
        anchor = isam.getLinearizationPoint();
        const auto& delta = isam.getDelta();
        for (const auto& kv : delta) {
          if (kv.second.lpNorm<Eigen::Infinity>() >= threshold) {
            relin.at(kv.first) = true;
            anchor.update(kv.first, result.values.at<Pose3>(kv.first));
          }
        }
        for (size_t j=0; j<edges.size(); ++j) {
          auto& edge = edges[j];
          if (!relin[edge.target] && !relin[edge.source]) continue;
          add.push_back(edge.prototype->create_correspondence_factor(anchor));
          remove.push_back(edge.index);
          incoming.push_back(j);
          ++result.replaced;
        }
      }
      if (iteration == 0) {
        new_values.insert(frame, data.initial[frame]);
        if (snapshot) anchor.insert(frame, data.initial[frame]);
        for (Key target : data.neighbors[frame]) {
          Edge edge{target,frame};
          if (snapshot) {
            edge.prototype = make_shared_ptr<IntegratedICPFactor>(
                target,frame,data.clouds[target],data.clouds[frame]);
            edge.prototype->set_num_threads(1);
            edge.prototype->set_max_correspondence_distance(gate);
            add.push_back(edge.prototype->create_correspondence_factor(anchor));
            incoming.push_back(edges.size());
          } else {
            auto make_cloud=[&](Key k) {
              return grid ? std::make_shared<StatelessICPCloud>(data.clouds[k],StatelessICPCloud::GridOptions{0.5,cached_neighbors}) :
                std::make_shared<StatelessICPCloud>(data.clouds[k]);
            };
            if (!shared[target]) shared[target]=make_cloud(target);
            if (!shared[frame]) shared[frame]=make_cloud(frame);
            const std::optional<Pose3> hint=certified ?
              std::optional<Pose3>(result.values.at<Pose3>(target).between(data.initial[frame])) : std::nullopt;
            edge.stateless=make_shared_ptr<StatelessICPFactor>(
                target,frame,shared[target],shared[frame],gate,hint,cached_neighbors);
            add.push_back(edge.stateless);
          }
          edges.push_back(std::move(edge));
          ++result.added;
        }
        // Weak reference-derived odometry keeps the large test numerically
        // connected even if some sparse point-cloud overlap is poor. This is
        // a controlled performance comparison, not odometry accuracy testing.
        if (data.clouds.size()>5) {
          Vector6 sigmas;
          sigmas << 0.1,0.1,0.1,0.5,0.5,0.5;
          add.add(BetweenFactor<Pose3>(frame-1,frame,
              data.reference[frame-1].between(data.reference[frame]),
              noiseModel::Diagonal::Sigmas(sigmas)));
        }
      }
      const auto prepared = Clock::now();
      auto update = isam.update(add, new_values, remove);
      // Keep slot indices from ISAM2 (including slots reused after removal).
      if (snapshot) {
        if (update.newFactorsIndices.size() != add.size() || incoming.size()>add.size())
          throw std::runtime_error("unexpected factor index count");
        for (size_t j=0; j<incoming.size(); ++j)
          edges[incoming[j]].index = update.newFactorsIndices[j];
      }
      const auto updated = Clock::now();
      result.values = isam.calculateEstimate();
      const auto estimated = Clock::now();
      result.prepare += ms(begin, prepared);
      result.update += ms(prepared, updated);
      result.estimate += ms(updated, estimated);
      const double duration=ms(begin, estimated);
      result.total += duration;
      result.update_times.push_back(duration);
      if (iteration==0 && data.neighbors[frame].size()>2) result.loop_times.push_back(duration);
      result.reeliminated += update.variablesReeliminated;
      result.recalculated += update.factorsRecalculated;
      ++result.updates;
    }
  }
  // Common capped nearest-neighbor objective, independent of frozen matches.
  // It is evaluated outside the measured region and is not ground truth.
  for (const auto& edge : edges) {
    if (edge.stateless) {
      result.cost += edge.stateless->error(result.values);
      const auto stats=edge.stateless->search_statistics(result.values);
      result.certified_final+=stats.certified;
      result.search_final+=stats.tree_searches;
    } else {
      StatelessICPFactor f(edge.target,edge.source,data.clouds[edge.target],data.clouds[edge.source],gate);
      result.cost += f.error(result.values);
    }
  }
  if (!std::isfinite(result.cost)) throw std::runtime_error("non-finite result");
  return result;
}

double percentile(std::vector<double> xs, double p) {
  if (xs.empty()) return 0;
  std::sort(xs.begin(),xs.end());
  return xs.at(static_cast<size_t>(std::ceil(p*xs.size()))-1);
}
template <class Getter>
double median(const std::vector<Result>& results, Getter get) {
  std::vector<double> xs;
  for (const auto& x : results) xs.push_back(get(x));
  std::sort(xs.begin(), xs.end());
  const auto n=xs.size();
  return n%2 ? xs[n/2] : 0.5*(xs[n/2-1]+xs[n/2]);
}

void compare(const Data& data, double threshold, bool error, int repeats, int iterations,
             size_t cached_neighbors) {
  constexpr std::array<const char*,4> names{"snapshot","shared-stateless","certified-stateless","grid-stateless"};
  std::array<std::vector<Result>,names.size()> results;
  std::cout << "threshold=" << threshold << " evaluateNonlinearError=" << error << "\n";
  for (int trial=0; trial<=repeats; ++trial) {
    std::array<Result,names.size()> row;
    for (size_t offset=0; offset<names.size(); ++offset) {
      size_t method=(offset+trial)%names.size();
      row[method]=run(data,method,threshold,error,iterations,cached_neighbors);
      std::cout << "finished trial=" << trial << " method=" << names[method] << " total_ms=" << row[method].total << std::endl;
    }
    for (size_t method=0;method<names.size();++method) {
      const auto& r=row[method];
      double maxT=0,maxR=0;
      for (Key k=0;k<data.clouds.size();++k) {
        auto diff=row[0].values.at<Pose3>(k).between(r.values.at<Pose3>(k));
        maxT=std::max(maxT,diff.translation().norm());
        maxR=std::max(maxR,Rot3::Logmap(diff.rotation()).norm());
      }
      std::cout << "trial=" << trial << " method=" << names[method]
                << " prepare_ms=" << r.prepare << " update_ms=" << r.update
                << " estimate_ms=" << r.estimate << " total_ms=" << r.total
                << " added=" << r.added << " replaced=" << r.replaced
                << " reeliminated=" << r.reeliminated << " recalculated=" << r.recalculated
                << " updates=" << r.updates
                << " p95_update_ms=" << percentile(r.update_times,0.95)
                << " p95_loop_insert_ms=" << percentile(r.loop_times,0.95)
                << " certified_final=" << r.certified_final << " tree_searches_final=" << r.search_final
                << " cost=" << r.cost
                << " max_pose_delta_m=" << maxT << " max_pose_delta_rad=" << maxR << "\n";
      if (trial) results[method].push_back(r);
    }
    std::cout.flush();
  }
  for (size_t method=0;method<names.size();++method) {
    const auto& v=results[method];
    std::cout << "median method=" << names[method]
              << " prepare_ms=" << median(v,[](const Result& r){return r.prepare;})
              << " update_ms=" << median(v,[](const Result& r){return r.update;})
              << " estimate_ms=" << median(v,[](const Result& r){return r.estimate;})
              << " total_ms=" << median(v,[](const Result& r){return r.total;})
              << " p95_update_ms=" << median(v,[](const Result& r){return percentile(r.update_times,0.95);})
              << " p95_loop_insert_ms=" << median(v,[](const Result& r){return percentile(r.loop_times,0.95);})
              << " replaced=" << v.front().replaced << " reeliminated=" << v.front().reeliminated
              << " recalculated=" << v.front().recalculated << "\n";
  }
}
}  // namespace

int main(int argc,char** argv) {
  try {
    if (argc>7) throw std::invalid_argument("too many arguments");
    const std::string directory=argc>1?argv[1]:"data/kitti_07_dump";
    const int repeats=argc>2?std::stoi(argv[2]):6;
    const int iterations=argc>3?std::stoi(argv[3]):5;
    if (repeats<1 || iterations<1) throw std::invalid_argument("positive repeats/iterations required");
    const auto data=load_data(directory);
    const size_t cached_neighbors=argc>6?std::stoul(argv[6]):8;
    if (cached_neighbors<1 || cached_neighbors>64) throw std::invalid_argument("cached_neighbors must be 1..64");
    const std::vector<double> thresholds=argc>4?std::vector<double>{std::stod(argv[4])}:std::vector<double>{0.0,0.01,0.1};
    const std::vector<bool> error_flags=argc>5?std::vector<bool>{std::stoi(argv[5])!=0}:std::vector<bool>{false,true};
    for (double t:thresholds) if (!(t>=0) || !std::isfinite(t)) throw std::invalid_argument("invalid threshold");
    size_t points=0,edges=0;
    for (const auto& c:data.clouds) points+=c->size();
    for (const auto& targets:data.neighbors) edges+=targets.size();
    std::cout << std::setprecision(10) << data.clouds.size() << " KITTI frames, " << edges << " ICP edges, "
              << data.loop_edges << " reference-selected loop edges, gate=" << gate
              << "m, cached_neighbors=" << cached_neighbors << " repeats=" << repeats << " updates_per_frame=" << iterations << " total_points=" << points << "\n";
    for (double threshold:thresholds)
      for (bool error:error_flags)
        compare(data,threshold,error,repeats,iterations,cached_neighbors);
  } catch(const std::exception& e) {
    std::cerr << e.what() << "\nUsage: compare_scan_matching_isam2 [dataset_dir] [repeats] [updates_per_frame] [threshold] [evaluate_error_0_or_1] [cached_neighbors]\n";
    return 1;
  }
}
