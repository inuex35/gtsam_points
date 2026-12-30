// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam_points/factors/integrated_icp_factor.hpp>
#include <gtsam_points/factors/stateless_icp_factor.hpp>
#include <gtsam_points/registration/scan_matching.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>
#include "scan_matching_lm.hpp"

namespace {
using namespace gtsam_points;
using Clock = std::chrono::steady_clock;
constexpr std::array<const char*, 9> names{"legacy", "snapshot", "stateless", "cert1", "cert4", "cert8", "cert16", "grid05", "grid10"};
constexpr std::array<size_t, 4> counts{1,4,8,16};

struct Options {
  std::string target = "data/kitti_00/000000.bin";
  std::string source = "data/kitti_00/000001.bin";
  size_t stride = 4;
  double gate = 1.0;
  size_t repeats = 6;
  size_t iterations = 15;
  bool phase_times = false;
};

void usage(const char* program) {
  std::cout << "Usage: " << program << " [--target PATH] [--source PATH] [--stride N]"
               " [--gate METERS] [--repeats N] [--iterations N] [--phase-times]\n"
               "Input is raw little-endian float32 xyz (three values per point, no intensity).\n"
               "Defaults: bundled KITTI_00 scans, stride 4, gate 1m, 6 measured repeats, 15 iterations.\n"
               "One additional warm-up per method is discarded. Run from the source directory.\n";
}

size_t positive_integer(const std::string& s) {
  if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("expected a positive integer: " + s);
  const auto n = std::stoull(s);
  if (!n || n > static_cast<unsigned long long>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("integer outside supported range: " + s);
  return n;
}

double positive_gate(const std::string& s) {
  size_t end = 0;
  const double d = std::stod(s, &end);
  if (end != s.size() || !(d > 0) || !std::isfinite(d*d) || d*d == 0)
    throw std::invalid_argument("invalid finite positive gate: " + s);
  return d;
}

Options parse(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--phase-times") { options.phase_times = true; continue; }
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
    const std::string value = argv[++i];
    if (option == "--target") options.target = value;
    else if (option == "--source") options.source = value;
    else if (option == "--stride") options.stride = positive_integer(value);
    else if (option == "--gate") options.gate = positive_gate(value);
    else if (option == "--repeats") options.repeats = positive_integer(value);
    else if (option == "--iterations") options.iterations = positive_integer(value);
    else throw std::invalid_argument("unknown option " + option);
  }
  return options;
}

PointCloudCPU::ConstPtr read_cloud(const std::string& path, size_t stride) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  constexpr std::streamsize record_size = 3 * sizeof(float);
  const auto bytes = static_cast<std::streamsize>(in.tellg());
  if (bytes <= 0 || bytes % record_size)
    throw std::runtime_error("expected nonempty float32 xyz file: " + path);
  const auto n = static_cast<size_t>(bytes / record_size);
  const auto sampled = (n - 1) / stride + 1;
  if (sampled > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("too many sampled points in " + path);

  std::vector<Eigen::Vector4d> points;
  points.reserve(sampled);
  in.seekg(0);
  std::array<float, 3> xyz;
  for (size_t i = 0; i < n; ++i) {
    if (!in.read(reinterpret_cast<char*>(xyz.data()), record_size))
      throw std::runtime_error("incomplete read: " + path);
    if (i % stride) continue;
    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]))
      throw std::runtime_error("non-finite sampled point in " + path);
    points.emplace_back(xyz[0], xyz[1], xyz[2], 1.0);
  }
  return std::make_shared<PointCloudCPU>(points);
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

struct Result {
  double setup_ms = 0;
  double solve_ms = 0;
  size_t iterations = 0;
  double capped_cost = 0;
  gtsam::Pose3 pose;
  size_t certified_initial=0, certified_final=0, source_points=0;
};

Result run(
  size_t method,
  const Options& options,
  const PointCloudCPU::ConstPtr& target,
  const PointCloudCPU::ConstPtr& source,
  const gtsam::Values& initial,
  const StatelessICPFactor& evaluator) {
  Result result;
  auto setup_start = Clock::now();
  gtsam::NonlinearFactorGraph graph;
  StatelessICPFactor::shared_ptr stateless;
  if (method >= 2) {
    if (method == 2) stateless = make_shared_ptr<StatelessICPFactor>(gtsam::Pose3::Identity(),0,target,source,options.gate);
    else if (method>=7) stateless = make_shared_ptr<StatelessICPFactor>(gtsam::Pose3::Identity(),0,
      std::make_shared<StatelessICPCloud>(target,StatelessICPCloud::GridOptions{method==7?0.5:1.0,8}),
      std::make_shared<StatelessICPCloud>(source),options.gate);
    else stateless = make_shared_ptr<StatelessICPFactor>(gtsam::Pose3::Identity(),0,
      std::make_shared<StatelessICPCloud>(target),std::make_shared<StatelessICPCloud>(source),
      options.gate,initial.at<gtsam::Pose3>(0),counts.at(method-3));
    graph.add(stateless);
  } else {
    auto factor = make_shared_ptr<IntegratedICPFactor>(gtsam::Pose3::Identity(), 0, target, source);
    factor->set_max_correspondence_distance(options.gate);
    factor->set_num_threads(1);
    graph.add(factor);
  }
  gtsam::LevenbergMarquardtParams params;
  params.maxIterations = options.iterations;
  params.absoluteErrorTol = 0;
  params.relativeErrorTol = 0;
  params.errorTol = 0;
  const auto solve_start = Clock::now();
  gtsam::Values values;
  if (method >= 2) {
    gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial, params);
    values = optimizer.optimize();
    result.iterations = optimizer.iterations();
  } else {
    auto on_step = [&](size_t iteration, const gtsam::Values&) { result.iterations = iteration; };
    values = method == 0 ?
      demo::optimize_scan_matching(graph, initial, params, on_step) :
      optimize_scan_matching(graph, initial, params, on_step);
  }
  auto solve_end = Clock::now();
  result.setup_ms = elapsed_ms(setup_start, solve_start);
  result.solve_ms = elapsed_ms(solve_start, solve_end);
  result.pose = values.at<gtsam::Pose3>(0);
  // Evaluate every result using the same capped objective, outside timed region.
  result.capped_cost = evaluator.error(values);
  if (stateless) {
    result.source_points = source->size();
    result.certified_initial = stateless->search_statistics(initial).certified;
    result.certified_final = stateless->search_statistics(values).certified;
  }
  return result;
}

struct PhaseTimes {
  double prepare_ms = 0;
  double error_ms = 0;
  double linearize_ms = 0;
};

PhaseTimes measure_phases(
  size_t method, const Options& options, const PointCloudCPU::ConstPtr& target,
  const PointCloudCPU::ConstPtr& source, const gtsam::Values& values) {
  // Separate fresh factor: these measurements cannot prime the timed solver's cache.
  PhaseTimes times;
  gtsam::NonlinearFactor::shared_ptr factor;
  if (method >= 2) {
    if (method == 2) factor = make_shared_ptr<StatelessICPFactor>(gtsam::Pose3::Identity(),0,target,source,options.gate);
    else if (method>=7) factor = make_shared_ptr<StatelessICPFactor>(gtsam::Pose3::Identity(),0,
      std::make_shared<StatelessICPCloud>(target,StatelessICPCloud::GridOptions{method==7?0.5:1.0,8}),
      std::make_shared<StatelessICPCloud>(source),options.gate);
    else factor = make_shared_ptr<StatelessICPFactor>(gtsam::Pose3::Identity(),0,
      std::make_shared<StatelessICPCloud>(target),std::make_shared<StatelessICPCloud>(source),
      options.gate,values.at<gtsam::Pose3>(0),counts.at(method-3));
  } else {
    auto prototype = make_shared_ptr<IntegratedICPFactor>(gtsam::Pose3::Identity(), 0, target, source);
    prototype->set_max_correspondence_distance(options.gate);
    prototype->set_num_threads(1);
    const auto start = Clock::now();
    if (method == 1) factor = prototype->create_correspondence_factor(values);
    else factor = prototype;
    if (method == 1) times.prepare_ms = elapsed_ms(start, Clock::now());
  }
  // Legacy linearize performs matching; subsequent error uses that mutable cache.
  // Snapshot linearize/error use the prepared matches. Stateless each rematch.
  const auto linearize_start = Clock::now();
  const auto linear = factor->linearize(values);
  const auto error_start = Clock::now();
  const double error = factor->error(values);
  const auto end = Clock::now();
  if (!linear || !std::isfinite(error)) throw std::runtime_error("non-finite phase evaluation");
  times.linearize_ms = elapsed_ms(linearize_start, error_start);
  times.error_ms = elapsed_ms(error_start, end);
  return times;
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const auto n = values.size();
  return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
      usage(argv[0]);
      return 0;
    }
    const Options options = parse(argc, argv);
    const auto target = read_cloud(options.target, options.stride);
    const auto source = read_cloud(options.source, options.stride);
    gtsam::Values initial;
    initial.insert(0, gtsam::Pose3::Identity());
    StatelessICPFactor evaluator(gtsam::Pose3::Identity(), 0, target, source, options.gate);

    std::cout << std::setprecision(12)
              << "target=" << options.target << " target_points=" << target->size()
              << " source=" << options.source << " source_points=" << source->size()
              << " stride=" << options.stride << " gate_m=" << options.gate
              << " repeats=" << options.repeats << " max_iterations=" << options.iterations
              << " matching_threads=1 init=identity initial_capped_cost=" << evaluator.error(initial) << "\n"
              << "No ground truth. Legacy/snapshot use fixed, gated inlier objectives; stateless uses capped NN cost.\n"
              << "Capped cost is comparable across final poses; it is not necessarily the optimized cost for every method.\n"
              << "Timing excludes file loading and common final evaluation; setup includes factor/KD-tree creation.\n";

    // One warm-up per method, followed by rotating-order measured trials.
    std::array<std::vector<Result>, names.size()> results;
    std::array<std::vector<PhaseTimes>, names.size()> phase_results;
    for (size_t trial = 0; trial <= options.repeats; ++trial) {
      std::array<Result, names.size()> row;
      for (size_t offset = 0; offset < names.size(); ++offset) {
        const size_t method = (trial + offset) % names.size();
        row[method] = run(method, options, target, source, initial, evaluator);
      }
      for (size_t offset = 0; offset < names.size(); ++offset) {
        const size_t method = (trial + offset) % names.size();
        const auto& result = row[method];
        const auto relative = row[2].pose.between(result.pose);
        std::cout << (trial == 0 ? "warmup" : "trial=" + std::to_string(trial))
                  << " method=" << names[method]
                  << " setup_ms=" << result.setup_ms << " solve_ms=" << result.solve_ms
                  << " iterations=" << result.iterations << " capped_cost=" << result.capped_cost
                  << " certified_initial=" << result.certified_initial
                  << " certified_final=" << result.certified_final
                  << " source_points=" << result.source_points
                  << " pose_logmap=[" << gtsam::Pose3::Logmap(result.pose).transpose() << "]"
                  << " delta_from_stateless_translation_m=" << relative.translation().norm()
                  << " delta_from_stateless_rotation_rad=" << gtsam::Rot3::Logmap(relative.rotation()).norm() << "\n";
        if (trial > 0) results[method].push_back(result);
      }
      if (options.phase_times) {
        for (size_t offset = 0; offset < names.size(); ++offset) {
          const size_t method = (trial + offset) % names.size();
          const auto phase = measure_phases(method, options, target, source, initial);
          if (trial > 0) phase_results[method].push_back(phase);
        }
      }
      std::cout.flush();
    }
    for (size_t method = 0; method < names.size(); ++method) {
      std::vector<double> setup, solve, total;
      for (const auto& result : results[method]) {
        setup.push_back(result.setup_ms);
        solve.push_back(result.solve_ms);
        total.push_back(result.setup_ms + result.solve_ms);
      }
      std::cout << "median method=" << names[method]
                << " setup_ms=" << median(setup) << " solve_ms=" << median(solve)
                << " total_ms=" << median(total) << "\n";
    }
    if (options.phase_times) {
      std::cout << "Fixed-state phase medians at identity, fresh factor per trial; factor setup excluded.\n"
                << "Snapshot prepare creates frozen matches; legacy/stateless linearize rematch; stateless error also rematches.\n";
      for (size_t method = 0; method < names.size(); ++method) {
        std::vector<double> prepare, linearize, error;
        for (const auto& phase : phase_results[method]) {
          prepare.push_back(phase.prepare_ms);
          linearize.push_back(phase.linearize_ms);
          error.push_back(phase.error_ms);
        }
        std::cout << "phase_median method=" << names[method]
                  << " prepare_ms=" << median(prepare)
                  << " linearize_ms=" << median(linearize) << " error_ms=" << median(error) << "\n";
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "compare_scan_matching: " << e.what() << "\n";
    usage(argv[0]);
    return 1;
  }
}
