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
#include <gtsam_points/factors/integrated_icp_factor.hpp>
#include <gtsam_points/factors/stateless_icp_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include <gtsam_points/util/read_points.hpp>

namespace {
using namespace gtsam;
using namespace gtsam_points;
using Clock = std::chrono::steady_clock;

constexpr int nframes = 5;
constexpr double gate = 2.0;
struct Data {
  std::array<PointCloudCPU::ConstPtr, nframes> clouds;
  std::array<Pose3, nframes> initial;
};

Data load_data(const std::string& directory) {
  Data data;
  std::ifstream graph(directory + "/graph.txt");
  if (!graph) throw std::runtime_error("missing graph.txt");
  for (int i = 0; i < nframes; ++i) {
    std::string token;
    double x,y,z,qx,qy,qz,qw;
    if (!(graph >> token >> x >> y >> z >> qx >> qy >> qz >> qw) ||
        token != "v" + std::to_string(i))
      throw std::runtime_error("invalid pose in graph.txt");
    const Pose3 pose(Rot3::Quaternion(qw,qx,qy,qz), Point3(x,y,z));
    // Deterministic seed perturbation, identical for both methods.
    Vector6 perturbation;
    perturbation << 0.018*i, -0.007*i, 0.012*i, 0.08*i, -0.04*i, 0.025*i;
    data.initial[i] = pose.retract(perturbation);
    std::ostringstream path;
    path << directory << "/" << std::setw(6) << std::setfill('0') << i << "/points.bin";
    auto points = gtsam_points::read_points(path.str());
    if (points.empty()) throw std::runtime_error("empty point cloud");
    data.clouds[i] = std::make_shared<PointCloudCPU>(points);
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
};

struct Result {
  double prepare = 0, update = 0, estimate = 0, total = 0, cost = 0;
  size_t added = 0, replaced = 0, reeliminated = 0, recalculated = 0, updates = 0;
  Values values;
};

Result run(const Data& data, bool snapshot, double threshold, bool evaluate_error,
           int iterations) {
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
  Values initial;
  initial.insert(0, data.initial[0]);
  NonlinearFactorGraph prior;
  prior.add(PriorFactor<Pose3>(0, data.initial[0], noiseModel::Isotropic::Sigma(6, 0.001)));
  isam.update(prior, initial);
  result.values = isam.calculateEstimate();

  for (Key frame=1; frame<nframes; ++frame) {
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
        const Key first = frame > 1 ? frame-2 : 0;
        for (Key target=first; target<frame; ++target) {
          Edge edge{target,frame};
          if (snapshot) {
            edge.prototype = make_shared_ptr<IntegratedICPFactor>(
                target,frame,data.clouds[target],data.clouds[frame]);
            edge.prototype->set_num_threads(1);
            edge.prototype->set_max_correspondence_distance(gate);
            add.push_back(edge.prototype->create_correspondence_factor(anchor));
            incoming.push_back(edges.size());
          } else {
            add.push_back(make_shared_ptr<StatelessICPFactor>(
                target,frame,data.clouds[target],data.clouds[frame],gate));
          }
          edges.push_back(std::move(edge));
          ++result.added;
        }
      }
      const auto prepared = Clock::now();
      auto update = isam.update(add, new_values, remove);
      // Keep slot indices from ISAM2 (including slots reused after removal).
      if (snapshot) {
        if (incoming.size() != update.newFactorsIndices.size())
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
      result.total += ms(begin, estimated);
      result.reeliminated += update.variablesReeliminated;
      result.recalculated += update.factorsRecalculated;
      ++result.updates;
    }
  }
  // Common capped nearest-neighbor objective, independent of frozen matches.
  // It is evaluated outside the measured region and is not ground truth.
  for (const auto& edge : edges) {
    StatelessICPFactor f(edge.target,edge.source,data.clouds[edge.target],data.clouds[edge.source],gate);
    result.cost += f.error(result.values);
  }
  if (!std::isfinite(result.cost)) throw std::runtime_error("non-finite result");
  return result;
}

template <class Getter>
double median(const std::vector<Result>& results, Getter get) {
  std::vector<double> xs;
  for (const auto& x : results) xs.push_back(get(x));
  std::sort(xs.begin(), xs.end());
  const auto n=xs.size();
  return n%2 ? xs[n/2] : 0.5*(xs[n/2-1]+xs[n/2]);
}

void compare(const Data& data, double threshold, bool error, int repeats, int iterations) {
  std::array<std::vector<Result>,2> results;
  std::cout << "threshold=" << threshold << " evaluateNonlinearError=" << error << "\n";
  for (int trial=0; trial<=repeats; ++trial) {
    std::array<Result,2> row;
    for (int offset=0; offset<2; ++offset) {
      int method=(offset+trial)%2;
      row[method]=run(data,method==0,threshold,error,iterations);
    }
    double maxT=0,maxR=0;
    for (Key k=0;k<nframes;++k) {
      auto diff=row[0].values.at<Pose3>(k).between(row[1].values.at<Pose3>(k));
      maxT=std::max(maxT,diff.translation().norm());
      maxR=std::max(maxR,Rot3::Logmap(diff.rotation()).norm());
    }
    for (int method=0;method<2;++method) {
      const auto& r=row[method];
      std::cout << "trial=" << trial << " method=" << (method==0?"snapshot":"stateless")
                << " prepare_ms=" << r.prepare << " update_ms=" << r.update
                << " estimate_ms=" << r.estimate << " total_ms=" << r.total
                << " added=" << r.added << " replaced=" << r.replaced
                << " reeliminated=" << r.reeliminated << " recalculated=" << r.recalculated
                << " updates=" << r.updates << " cost=" << r.cost
                << " max_pose_delta_m=" << maxT << " max_pose_delta_rad=" << maxR << "\n";
      if (trial) results[method].push_back(r);
    }
    std::cout.flush();
  }
  for (int method=0;method<2;++method) {
    const auto& v=results[method];
    std::cout << "median method=" << (method==0?"snapshot":"stateless")
              << " prepare_ms=" << median(v,[](const Result& r){return r.prepare;})
              << " update_ms=" << median(v,[](const Result& r){return r.update;})
              << " estimate_ms=" << median(v,[](const Result& r){return r.estimate;})
              << " total_ms=" << median(v,[](const Result& r){return r.total;})
              << " replaced=" << v.front().replaced << " reeliminated=" << v.front().reeliminated
              << " recalculated=" << v.front().recalculated << "\n";
  }
}
}  // namespace

int main(int argc,char** argv) {
  try {
    if (argc>4) throw std::invalid_argument("too many arguments");
    const std::string directory=argc>1?argv[1]:"data/kitti_07_dump";
    const int repeats=argc>2?std::stoi(argv[2]):6;
    const int iterations=argc>3?std::stoi(argv[3]):5;
    if (repeats<1 || iterations<1) throw std::invalid_argument("positive repeats/iterations required");
    const auto data=load_data(directory);
    std::cout << std::setprecision(10) << "5 KITTI frames, sequential and skip-one edges, gate=" << gate
              << "m, repeats=" << repeats << " updates_per_frame=" << iterations << " points:";
    for (const auto& cloud:data.clouds) std::cout << " " << cloud->size();
    std::cout << "\n";
    for (double threshold:{0.0,0.01,0.1})
      for (bool error:{false,true})
        compare(data,threshold,error,repeats,iterations);
  } catch(const std::exception& e) {
    std::cerr << e.what() << "\nUsage: compare_scan_matching_isam2 [dataset_dir] [repeats] [updates_per_frame]\n";
    return 1;
  }
}
