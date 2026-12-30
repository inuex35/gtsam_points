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

This is a CPU point-to-point prototype. It computes exact nearest neighbors on
every cost evaluation and currently accumulates serially; optional immutable
certificates can avoid the tree traversal. Large perturbations
can leave all points outside the gate and the resulting objective is flat;
good initialization or other factors are still necessary. iSAM2 retains its
usual relinearization threshold and scheduling, so rematching is not forced
on every update. To change the target cloud, construct a new factor.

This objective does not directly extend to point-to-plane or GICP: selecting
the nearest Euclidean neighbor does not necessarily minimize a plane or
Mahalanobis residual, and GICP's rotated covariances also depend on the pose.
Such extensions need their own objective and derivative definition.

## Compare CPU ICP approaches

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
the immutable snapshot outer loop, and ordinary LM with `StatelessICPFactor`
without and with exact search certificates.
All use identity initialization, identical sampled points, distance gate and
iteration limit. Method order rotates, one warm-up is excluded, and the tool
reports setup and solve times, actual iteration counts, common capped cost,
final Pose3 logmap, pose differences relative to stateless, and median times.
Optional phase medians separately show snapshot creation, linearization and
error evaluation at the same initial pose. In legacy/snapshot evaluations
the correspondences are fixed; stateless resolves exact matches during both evaluation
and linearization, so phase times have different meanings.

The methods do not necessarily optimize the same objective. The final capped
cost provides a common reference, not a guarantee of equivalent optimization.
There is no ground truth in this comparison, so pose differences are not
absolute accuracy. Timing depends on CPU, build flags and system load.

## Compare incremental ICP with iSAM2

The CPU-only incremental benchmark inserts five bundled KITTI_07 point clouds
in order, with consecutive and skip-one binary ICP edges and a prior on the
first pose. All methods start from the same perturbed poses and use the same
distance gate and number of updates. The snapshot method replaces only factors
incident to keys expected to relinearize (using the configured full scalar
threshold check); stateless adds each factor once. Snapshot creation
uses the next linearization point, including new keys. No marginalization is
performed.

```bash
cmake --build build --target compare_scan_matching_isam2 --parallel 4
OMP_NUM_THREADS=1 ./build/compare_scan_matching_isam2 data/kitti_07_dump 6 5
```

The optional positional arguments specify the dataset directory, measured
repeats, and updates per frame. Each configuration runs one warm-up and
rotates method order. It measures factor preparation, iSAM2 update,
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

## Exact, immutable accelerated ICP

```cpp
auto target_data = std::make_shared<gtsam_points::StatelessICPCloud>(target);
auto source_data = std::make_shared<gtsam_points::StatelessICPCloud>(source);
// Share these objects with all factors that use the same point clouds.
auto factor = gtsam_points::make_shared_ptr<gtsam_points::StatelessICPFactor>(
    target_key, source_key, target_data, source_data, 1.0,
    initial_target_pose.between(initial_source_pose), 8);
graph.add(factor);
```

The optional relative-pose anchor and candidate count are numerical search
hints, not extra variables, priors or fixed correspondences. Omit the
anchor to use exact tree searches. A cloud owns a private copy of its
coordinates and a search index; copies of a factor only share immutable data.
For each source point, the certificate stores K nearest IDs and the distance
to the (K+1)th neighbor at the anchor. If the query moves by D and the nearest
of the stored candidates has distance b, then every other point is at least
d_(K+1) - D away. When b is strictly below this bound (with a numerical
margin), the selected candidate is the exact nearest neighbor. If not, the
candidate distance provides a conservative upper bound for exact KD-tree
search. Outliers retain their constant gate cost. Ties and uncertain
bounds fall back to exact search. The certificate never changes, even
when the optimizer relinearizes or evaluates a different state.

The analytic calculation uses the relative pose once:
J_s = R [hat(p), -I], J_t = -J_s Ad(T_rel^-1).
Instead of forming each full Jacobian and all three Hessian blocks per
point, the factor accumulates the source point moments and gradient,
then maps the relative-pose Hessian into the two variable blocks.
The same chain rule is valid for arbitrary residuals that depend only
on the relative pose; GICP's pose-dependent metric and point-to-plane
association objective need their own consistent derivatives.

An alternative stores the exact candidate certificate at each occupied voxel
cell center inside the shared target cloud, not at a factor's initial pose:
```cpp
auto target_data = std::make_shared<gtsam_points::StatelessICPCloud>(
    target, gtsam_points::StatelessICPCloud::GridOptions{0.5, 8});
```
The same triangle-inequality proof applies to the query's displacement
from that cell center. Empty cells and uncertified queries fall back to the
tree; no nearest-neighbor approximation is involved. This shares the lookup
table across all factors and avoids stale pose anchors. The grid has an
upfront construction cost and extra memory; whether it helps depends on
point density and motion. Anchor and grid certificates can also be combined.

The batch comparison includes 1, 4, 8 and 16 nearest-candidate
anchor certificates and spatial certificates with 0.5m and 1m cell sizes. It reports both setup time (including certificate creation)
and exact objective agreement. iSAM2 compares snapshot, shared stateless,
certified stateless, and grid stateless; an optional final argument sets the certificate
size (default 8, shared grid cells 0.5m):

```bash
OMP_NUM_THREADS=1 ./build/compare_scan_matching --phase-times
OMP_NUM_THREADS=1 ./build/compare_scan_matching_isam2 /tmp/kitti07-large 3 2 0.1 0 8
```

`certified_final` and `tree_searches_final` are measured in a separate final
state evaluation, not mutable counters inside a factor or measurements of
the actual optimizer's evaluation mix.

## License

The library uses the [MIT license](LICENSE). The bundled test data from [KITTI](https://www.cvlibs.net/datasets/kitti/) and [Newer College](https://ori-drs.github.io/newer-college-dataset/) are for noncommercial use only (CC BY-NC-SA 3.0 and 4.0).
