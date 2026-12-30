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
- ICP, GICP, VGICP, Colored GICP, Color Consistency, LOAM, Point-to-Plane/Edge, CT-ICP, CT-GICP and CUDA VGICP can create fixed correspondence Factors via `create_correspondence_factor(values)`. `optimize_scan_matching()` uses standard LM with a fresh graph for each correspondence update. See below.
- The existing incremental path is unchanged: with iSAM2 or `IncrementalFixedLagSmoother`, add each measurement once. The factor updates correspondences during linearization. An extra `update()` allows further refinement if the relinearization criteria are met. See the [working examples](src/test/test_incremental_correspondences.cpp).
- Standard optimizers do not automatically batch GPU evaluations or recover from fixed-lag failures.

## Immutable batch scan matching

Use a matching factor as a prototype, then create a new factor at an estimate.
`CorrespondenceSnapshotProvider` is the common interface; `create_correspondence_factor(values)`
is available on each supported prototype. The returned factor has fixed support
and measurement weights. Repeated `error()` and `linearize()` calls do not
rematch the scan. ICP/GICP retain the shared const point-cloud inputs; snapshots
of mutable target maps own the matched geometry (VGICP owns the matched voxels).
Colored factors own matched target attributes; LOAM owns matched line/plane
points, and CT matching recomputes per-point pose interpolation and Jacobians
at the current Values while keeping the correspondence and metric fixed.
Keep shared source point clouds unchanged while snapshots are in use. The
CUDA VGICP path owns independent device-side matches/weights and evaluates
through the ordinary GTSAM factor interface; a CUDA-enabled build and device
are required.

```cpp
#include <gtsam_points/registration/scan_matching.hpp>

// graph contains supported matching prototypes
// and ordinary immutable factors (e.g. priors).
auto fixed_graph = gtsam_points::make_correspondence_graph(graph, initial);
gtsam::LevenbergMarquardtOptimizer lm(fixed_graph, initial);
auto fixed_result = lm.optimize();  // one fixed correspondence objective

// Or re-match externally, taking one ordinary LM iteration per snapshot:
auto result = gtsam_points::optimize_scan_matching(graph, initial);
```

This batch path is opt-in. Existing incremental and legacy GPU batching
behavior remains available. Experimental expression-based matching retains
its legacy evaluation path.
An immutable incremental graph must explicitly replace old factors rather
than expect an ordinary iSAM2 update to rematch a published snapshot.

## License

The library uses the [MIT license](LICENSE). The bundled test data from [KITTI](https://www.cvlibs.net/datasets/kitti/) and [Newer College](https://ori-drs.github.io/newer-college-dataset/) are for noncommercial use only (CC BY-NC-SA 3.0 and 4.0).
