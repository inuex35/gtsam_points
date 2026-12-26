// SPDX-License-Identifier: MIT
#include <gtsam_points/optimizers/scan_matching.hpp>
#include <gtsam_points/util/gtsam_migration.hpp>
#include <gtsam/linear/GaussianFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>

namespace gtsam_points {
namespace {
// Valid for exactly one iterate() call. All damping trials use the same matches.
class PreparedFactor final : public gtsam::NonlinearFactor {
public:
  PreparedFactor(const gtsam::NonlinearFactor::shared_ptr& factor, const gtsam::GaussianFactor::shared_ptr& model)
  : NonlinearFactor(factor->keys()),
    factor_(factor),
    model_(model) {}
  size_t dim() const override { return factor_->dim(); }
  double error(const gtsam::Values& x) const override { return factor_->error(x); }
  gtsam::GaussianFactor::shared_ptr linearize(const gtsam::Values&) const override { return model_; }

private:
  gtsam::NonlinearFactor::shared_ptr factor_;
  gtsam::GaussianFactor::shared_ptr model_;
};
}  // namespace

gtsam::Values optimize_scan_matching(
  const gtsam::NonlinearFactorGraph& graph,
  const gtsam::Values& initial,
  gtsam::LevenbergMarquardtParams params,
  const std::function<void(size_t, const gtsam::Values&)>& on_step) {
  gtsam::Values values(initial);
  for (size_t i = 0; i < params.maxIterations; ++i) {
    // LM computes its baseline error in the constructor, before linearize().
    // Continuous-time and GPU factors also refresh internal state during linearization.
    const auto linear = graph.linearize(values);
    auto prepared = graph;
    for (size_t k = 0; k < graph.size(); ++k) {
      if (graph[k]) prepared[k] = make_shared_ptr<PreparedFactor>(graph[k], (*linear)[k]);
    }
    gtsam::LevenbergMarquardtOptimizer step(prepared, values, params);
    const double before = step.error();
    if (before <= params.errorTol) break;
    step.iterate();
    values = step.values();
    params.lambdaInitial = step.lambda();
    if (on_step) on_step(i + 1, values);
    if (params.iterationHook) params.iterationHook(i + 1, before, step.error());
    if (!step.iterations() || gtsam::checkConvergence(params, before, step.error())) break;
  }
  return values;
}
}  // namespace gtsam_points
