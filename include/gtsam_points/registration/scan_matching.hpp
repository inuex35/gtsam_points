// SPDX-License-Identifier: MIT
#pragma once

#include <functional>
#include <stdexcept>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam_points/factors/correspondence_snapshot_provider.hpp>
#include <gtsam_points/util/gtsam_migration.hpp>

namespace gtsam_points {

/**
 * Create a fresh graph from correspondence-snapshot matching factors at the given estimate.
 * Ordinary factors (e.g. priors and odometry) are shared unchanged and must
 * themselves be immutable. Unsupported correspondence-snapshot providers
 * are rejected rather than silently updating their correspondence state.
 * Other stateful factor types are not supported by this helper.
 */
inline gtsam::NonlinearFactorGraph make_correspondence_graph(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& values) {
  gtsam::NonlinearFactorGraph result;
  result.reserve(graph.size());
  for (const auto& factor : graph) {
    const auto matching = gtsam_points::dynamic_pointer_cast<CorrespondenceSnapshotProvider>(factor);
    if (matching) {
      if (!matching->supports_correspondence_snapshot()) {
        throw std::logic_error("Matching factor does not support immutable correspondence snapshots");
      }
      result.push_back(matching->create_correspondence_snapshot(values));
    } else {
      result.push_back(factor);
    }
  }
  return result;
}

/**
 * Scan matching outer loop: refresh correspondence snapshots, then perform
 * one ordinary LM iteration. Every damping trial uses the same graph and
 * metric; carry damping across iterations as in the previous batch helper.
 * Use the preceding snapshot graph as the next source so correspondence
 * update tolerances still have their previous anchor. The original graph is
 * never modified. Other factor types must satisfy the contract above.
 */
inline gtsam::Values optimize_scan_matching(
  const gtsam::NonlinearFactorGraph& graph,
  gtsam::Values values,
  gtsam::LevenbergMarquardtParams params = {},
  const std::function<void(size_t, const gtsam::Values&)>& on_step = {}) {
  auto snapshot_graph = graph;
  for (size_t i = 0; i < params.maxIterations; ++i) {
    snapshot_graph = make_correspondence_graph(snapshot_graph, values);
    gtsam::LevenbergMarquardtOptimizer step(snapshot_graph, values, params);
    const double before = step.error();
    if (before <= params.errorTol) break;
    step.iterate();
    values = step.values();
    params.lambdaInitial = step.lambda();
    if (on_step) on_step(i + 1, values);
    if (gtsam::checkConvergence(params, before, step.error())) break;
  }
  return values;
}

}  // namespace gtsam_points
