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

**Optional LM examples.** Some demos, examples, and tests use `LevenbergMarquardtParams::recomputeError` and require a [custom GTSAM build](https://github.com/inuex35/gtsam/tree/feature/lm-recompute-error). The default build skips them.

## License

The library uses the [MIT license](LICENSE). The bundled test data from [KITTI](https://www.cvlibs.net/datasets/kitti/) and [Newer College](https://ori-drs.github.io/newer-college-dataset/) are for noncommercial use only (CC BY-NC-SA 3.0 and 4.0).
