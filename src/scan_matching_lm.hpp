// SPDX-License-Identifier: MIT
#pragma once

#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <functional>

namespace gtsam_points::demo {

// Refresh matches before GTSAM initializes the cost for each LM step.
// Reuse that linearization across all damping trials, including rejected ones.
inline gtsam::Values optimize_scan_matching(
  const gtsam::NonlinearFactorGraph& graph,
  gtsam::Values values,
  gtsam::LevenbergMarquardtParams params = {},
  const std::function<void(size_t, const gtsam::Values&)>& on_step = {}) {
  struct Step final : gtsam::LevenbergMarquardtOptimizer {
    using LevenbergMarquardtOptimizer::LevenbergMarquardtOptimizer;
    gtsam::GaussianFactorGraph::shared_ptr linear;
    gtsam::GaussianFactorGraph::shared_ptr linearize() const override { return linear; }
  };

  for (size_t i = 0; i < params.maxIterations; ++i) {
    auto linear = graph.linearize(values);
    Step step(graph, values, params);
    step.linear = std::move(linear);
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
}  // namespace gtsam_points::demo
