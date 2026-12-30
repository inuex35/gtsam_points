# gtsam_points

**Use [gtsam_points](https://github.com/koide3/gtsam_points) without building GTSAM from source.** This fork supports CPU ICP and GICP with iSAM2 and incremental fixed lag using prebuilt GTSAM 4.3.0.

See the [upstream README](https://github.com/koide3/gtsam_points#readme) for the full factor list, demos, and citation.

## Installation

With the GTSAM 4.3.0 development package installed, build only gtsam_points.

```bash
git clone --branch develop https://github.com/inuex35/gtsam_points.git
cd gtsam_points
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
sudo cmake --install build
```

If CMake cannot find GTSAM, set `GTSAM_DIR` to the directory containing `GTSAMConfig.cmake`.

## What changes in this fork

- Use GTSAM's own optimizers instead of the Ext optimizers. CPU matching costs follow GTSAM's half-squared error convention.
- CPU batch ICP/GICP can create fixed correspondence Factors via `create_correspondence_factor(values)`. `optimize_scan_matching()` uses standard LM with a fresh graph for each correspondence update. See below.
- The existing incremental path is unchanged: with iSAM2 or `IncrementalFixedLagSmoother`, add each measurement once. The factor updates correspondences during linearization. An extra `update()` allows further refinement if the relinearization criteria are met. See the [working examples](src/test/test_incremental_correspondences.cpp).
- Standard optimizers do not automatically batch GPU evaluations or recover from fixed-lag failures.

## Immutable CPU batch scan matching

Use the ICP/GICP object as a matching prototype, then create a new factor at
an estimate. The returned factor has frozen correspondence indices and GICP
weights (including the metric anchor in `NONE` cache mode). Repeated error
and linearization calls do not change the support or weights. Point clouds
and search structures are shared, so do not modify them while using snapshots.

```cpp
#include <gtsam_points/registration/scan_matching.hpp>

// graph contains configured IntegratedICPFactor or IntegratedGICPFactor
// prototypes and ordinary immutable factors (e.g. priors).
auto fixed_graph = gtsam_points::make_correspondence_graph(graph, initial);
gtsam::LevenbergMarquardtOptimizer lm(fixed_graph, initial);
auto fixed_result = lm.optimize();  // one fixed correspondence objective

// Or re-match externally, taking one ordinary LM iteration per snapshot:
auto result = gtsam_points::optimize_scan_matching(graph, initial);
```

This CPU batch path is opt-in and is used in the ICP/GICP examples. The
legacy mutable correspondence path remains for existing incremental, GPU,
and other matching factors until they have their own snapshot implementation.
An immutable incremental graph must explicitly replace old factors rather
than expect an ordinary iSAM2 update to rematch a published snapshot.

## Experimental stateless point-to-point ICP

An alternative to fixed correspondence snapshots is a single nonlinear factor
with a well-defined nearest-neighbor objective. `StatelessICPFactor` owns a
copy of the CPU point coordinates and builds an immutable target KD-tree.
Each call to `error(values)` or `linearize(values)` performs a fresh exact
nearest-neighbor search:

$$
E(T) = \frac{1}{2} \sum_i \min\left(d^2, \min_j \|q_j - Tp_i\|^2\right)
$$

Here T is the relative source pose in the target frame and d is the distance
gate. An unmatched source point contributes the constant cost d²/2, not zero,
so a trial step cannot improve its objective merely by dropping a match.
The analytic local Gauss-Newton approximation aggregates the point Jacobians
into a Hessian factor, including this constant. At neighbor switches the
objective is continuous but generally not differentiable; at the gate
boundary we choose the constant branch (zero derivative).

```cpp
#include <gtsam_points/factors/stateless_icp_factor.hpp>

// Fixed target, estimated source; a two-pose constructor is also available.
graph.add(gtsam_points::make_shared_ptr<gtsam_points::StatelessICPFactor>(
    target_pose, source_key, target_cloud, source_cloud, 1.0));
gtsam::LevenbergMarquardtOptimizer lm(graph, initial);
auto result = lm.optimize();

// Alternatively, insert the factor into ordinary iSAM2 once.
// Correspondences are recomputed whenever iSAM2 relinearizes the factor.
```

This is a CPU point-to-point prototype. It incurs a nearest-neighbor query on
every cost evaluation and currently accumulates serially. Large perturbations
can leave all points outside the gate and the resulting objective is flat;
good initialization or other factors are still necessary. iSAM2 retains its
usual relinearization threshold and scheduling, so rematching is not forced
on every update. To change the target cloud, construct a new factor.

This objective does not directly extend to point-to-plane or GICP: selecting
the nearest Euclidean neighbor does not necessarily minimize a plane or
Mahalanobis residual, and GICP's rotated covariances also depend on the pose.
Such extensions need their own objective and derivative definition.

## License

The library uses the [MIT license](LICENSE). The bundled test data from [KITTI](https://www.cvlibs.net/datasets/kitti/) and [Newer College](https://ori-drs.github.io/newer-college-dataset/) are for noncommercial use only (CC BY-NC-SA 3.0 and 4.0).
