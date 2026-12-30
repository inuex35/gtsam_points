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
- With iSAM2 or `IncrementalFixedLagSmoother`, add each measurement once. The factor updates correspondences during linearization. An extra `update()` allows further refinement if the relinearization criteria are met. See the [working examples](src/test/test_incremental_correspondences.cpp).
- Standard optimizers do not automatically batch GPU evaluations or recover from fixed-lag failures.

## Stateless point-to-point ICP

This branch adds a standard GTSAM nonlinear factor with no mutable
correspondence state and no optimizer hooks. The exact objective is the
sum of squared nearest-neighbor distances, capped at the squared
correspondence gate. Both error and linearization evaluate the same
objective at the requested pose; outliers contribute a constant cost.

```cpp
#include <gtsam_points/factors/stateless_icp_factor.hpp>

auto target_data = std::make_shared<gtsam_points::StatelessICPCloud>(target);
auto source_data = std::make_shared<gtsam_points::StatelessICPCloud>(source);
graph.add(gtsam_points::make_shared_ptr<gtsam_points::StatelessICPFactor>(
    target_key, source_key, target_data, source_data, 1.0));
```

Reuse the shared data for all factors incident to the same scan. Its private
point copy and exact search tree cannot be modified externally. The
linearization accumulates the relative-pose point moments, then maps the
Hessian to the target and source Pose3 blocks using the relative-pose adjoint.
Ordinary LM and iSAM2 require no changes. This branch implements CPU
point-to-point ICP only; other matching objectives require their own
consistent residuals and derivatives.

## Optional exact search certificates

This experimental branch extends the shared immutable ICP implementation.
A read-only certificate stores K nearby target candidates at a relative
pose anchor, or at the centers of occupied spatial cells in the shared
target cloud. A triangle-inequality bound certifies the actual nearest
neighbor; uncertain queries and ties fall back to exact tree search.
The certificate never changes the objective, the optimization variables,
or the graph's Factor lifecycle.

```cpp
auto shared = std::make_shared<gtsam_points::StatelessICPCloud>(
    target, gtsam_points::StatelessICPCloud::GridOptions{0.5, 8});
auto factor = gtsam_points::make_shared_ptr<gtsam_points::StatelessICPFactor>(
    target_key, source_key, shared, source_data, 1.0, initial_relative_pose, 8);
```

Omit the anchor for spatial certificates only, or omit both for ordinary
exact tree searches. Certificate creation adds memory and setup work;
the large KITTI comparison favored shared plain Stateless ICP over both
certificate variants. See the separate comparison branch for reproducible
benchmarks. The base branch `feature/stateless-icp-core` does not include
these experimental options.

## License

The library uses the [MIT license](LICENSE). The bundled test data from [KITTI](https://www.cvlibs.net/datasets/kitti/) and [Newer College](https://ori-drs.github.io/newer-college-dataset/) are for noncommercial use only (CC BY-NC-SA 3.0 and 4.0).
