// SPDX-License-Identifier: MIT
#pragma once
#include <functional>

#include <gtsam/nonlinear/LevenbergMarquardtParams.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>

namespace gtsam_points {
/// Run standard LM with refreshed CPU matching factors at each outer step.
/// Matching factors mutate their correspondence caches. Do not share them between concurrent solves.
gtsam::Values optimize_scan_matching(
  const gtsam::NonlinearFactorGraph& graph,
  const gtsam::Values& initial,
  gtsam::LevenbergMarquardtParams params = {},
  const std::function<void(size_t, const gtsam::Values&)>& on_step = {});
}  // namespace gtsam_points
