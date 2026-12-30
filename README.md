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

## Compare three CPU ICP approaches

Build the standalone CPU comparison (no visualization dependency), then run
from the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target compare_scan_matching --parallel 4
OMP_NUM_THREADS=1 ./build/compare_scan_matching --stride 4 --gate 1 --iterations 15 --repeats 6 --phase-times
```

Optionally specify `--target` and `--source` as raw little-endian float32 XYZ
files (three floats per point, no intensity). Defaults are the bundled
two KITTI_00 scans. Methods are the legacy mutable correspondence demo,
the immutable snapshot outer loop, and ordinary LM with `StatelessICPFactor`.
All use identity initialization, identical sampled points, distance gate and
iteration limit. Method order rotates, one warm-up is excluded, and the tool
reports setup and solve times, actual iteration counts, common capped cost,
final Pose3 logmap, pose differences relative to stateless, and median times.
Optional phase medians separately show snapshot creation, linearization and
error evaluation at the same initial pose. In legacy/snapshot evaluations
the correspondences are fixed; stateless rematches during both evaluation
and linearization, so phase times have different meanings.

The methods do not necessarily optimize the same objective. The final capped
cost provides a common reference, not a guarantee of equivalent optimization.
There is no ground truth in this comparison, so pose differences are not
absolute accuracy. Timing depends on CPU, build flags and system load.

## Compare incremental ICP with iSAM2

The CPU-only incremental benchmark inserts five bundled KITTI_07 point clouds
in order, with consecutive and skip-one binary ICP edges and a prior on the
first pose. Both methods start from the same perturbed poses and use the same
distance gate and number of updates. The snapshot method replaces only factors
incident to keys expected to relinearize (using the configured full scalar
threshold check); the stateless method adds each factor once. Snapshot creation
uses the next linearization point, including new keys. No marginalization is
performed.

```bash
cmake --build build --target compare_scan_matching_isam2 --parallel 4
OMP_NUM_THREADS=1 ./build/compare_scan_matching_isam2 data/kitti_07_dump 6 5
```

The optional positional arguments specify the dataset directory, measured
repeats, and updates per frame. Each configuration runs one warm-up and
alternates method order. It measures factor preparation, iSAM2 update,
estimate retrieval, replaced factors and re-eliminations at thresholds
0, 0.01 and 0.1, with nonlinear error diagnostics disabled and enabled.
Threshold zero forces relinearization at every update; nonzero thresholds
allow caching. The reported `recalculated` is the iSAM2 result field, not a
count of actual linearize calls (batch reordering may include unused slots).
The common final capped cost and pose differences are reported
outside the timed region. This is a small real-point-cloud experiment, not a
long-running SLAM or fixed-lag evaluation; the provided poses are initial
guesses, not independently verified ground truth.

### Larger real-data iSAM2 experiment

Prepare the official KITTI odometry sequence 07 (Python, NumPy and SciPy
required). The script samples every sixth scan and every sixteenth point
using HTTP range reads, avoiding the full Velodyne ZIP download.

```bash
python scripts/prepare_kitti07_benchmark.py /tmp/kitti07-large
OMP_NUM_THREADS=1 ./build/compare_scan_matching_isam2 /tmp/kitti07-large 3 2 0.1 0
```

The optional fourth and fifth arguments select a single relinearization
threshold and nonlinear-error flag. Without them, all six original conditions
are run. The large data set contains 184 poses, 365 local ICP edges and 12
reference-selected loop edges. The supplied reference poses determine initial
values, weak relative odometry and loop candidates; this is a controlled
runtime experiment, **not** an independent SLAM accuracy test. The benchmark
also prints the p95 per-update and loop insertion times. Dataset points
are kept outside the repository.

## License

The library uses the [MIT license](LICENSE). The bundled test data from [KITTI](https://www.cvlibs.net/datasets/kitti/) and [Newer College](https://ori-drs.github.io/newer-college-dataset/) are for noncommercial use only (CC BY-NC-SA 3.0 and 4.0).
