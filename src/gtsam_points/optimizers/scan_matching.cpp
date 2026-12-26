// SPDX-License-Identifier: MIT
#include <gtsam_points/optimizers/scan_matching.hpp>
#include <gtsam_points/factors/integrated_matching_cost_factor.hpp>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>

namespace gtsam_points {
namespace {
// Valid for exactly one iterate() call. All damping trials use the same matches.
class PreparedMatch final : public gtsam::NonlinearFactor {
public:
  PreparedMatch(const IntegratedMatchingCostFactor::shared_ptr& match, const gtsam::Values& x)
  : NonlinearFactor(match->keys()),
    match_(match),
    model_(match->linearize(x)) {}
  size_t dim() const override { return match_->dim(); }
  double error(const gtsam::Values& x) const override { return match_->error(x); }
  gtsam::GaussianFactor::shared_ptr linearize(const gtsam::Values&) const override { return model_; }

private:
  IntegratedMatchingCostFactor::shared_ptr match_;
  gtsam::GaussianFactor::shared_ptr model_;
};
}  // namespace

gtsam::Values optimize_scan_matching(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& initial, gtsam::LevenbergMarquardtParams params) {
  gtsam::Values values(initial);
  for (size_t i = 0; i < params.maxIterations; ++i) {
    // LM computes its baseline error in the constructor, before linearize().
    auto prepared = graph;
    for (auto& factor : prepared) {
      if (auto match = gtsam_points::dynamic_pointer_cast<IntegratedMatchingCostFactor>(factor)) {
        factor = make_shared_ptr<PreparedMatch>(match, values);
      }
    }
    gtsam::LevenbergMarquardtOptimizer step(prepared, values, params);
    const double before = step.error();
    if (before <= params.errorTol) break;
    step.iterate();
    values = step.values();
    params.lambdaInitial = step.lambda();
    if (params.iterationHook) params.iterationHook(i + 1, before, step.error());
    if (!step.iterations() || gtsam::checkConvergence(params, before, step.error())) break;
  }
  return values;
}
}  // namespace gtsam_points
