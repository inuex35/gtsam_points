# gtsam_points

This fork of [gtsam_points](https://github.com/koide3/gtsam_points) provides point cloud factors for range-based SLAM with [GTSAM](https://gtsam.org/). The default branch, `develop`, uses GTSAM's Levenberg–Marquardt optimizer and iSAM2 directly.

**GTSAM requirement.** The LM scan matching examples and tests require `LevenbergMarquardtParams::recomputeError`. See [Install from source](#install-from-source) for the build instructions.

[![DOI](https://zenodo.org/badge/819211095.svg)](https://zenodo.org/doi/10.5281/zenodo.13378351) [![Doc](https://img.shields.io/badge/API_list-Doxygen-blue)](https://koide3.github.io/gtsam_points/doc_cpp/index.html)

## Upstream release history

- 2026/07/12 : v1.2.2 released. Minor fix for GTSAM 4.3a1..
- 2026/06/14 : v1.2.1 released. Support for GTSAM 4.3a1 and CUDA 13.3.
- 2026/01/24 : v1.2.0 released. Support for both GTSAM 4.2a9 and GTSAM 4.3a0, and CUDA 13.1. Intensity support for Gaussian voxelmap.
- 2025/06/15 : The base GTSAM version has been changed. Make sure you have rebuilt and installed **GTSAM 4.3a1**.

## Factors

### Scan Matching Factors

- **IntegratedICPFactor & IntegratedPointToPlaneICPFactor**  
    The conventional point-to-point and point-to-plane ICP [[1]](#ICP).
- **IntegratedGICPFactor**  
    Generalized ICP based on the distribution-to-distribution distance [[2]](#GICP).
- **IntegratedVGICPFactor**  
    GICP with voxel-based data association and multi-distribution-correspondence [[3]](#VGICP1)[[4]](#VGICP2).
- **IntegratedVGICPFactorGPU**  
    GPU implementation of VGICP [[3]](#VGICP1)[[4]](#VGICP2).  
    To enable this factor, set ```-DBUILD_WITH_CUDA=ON```.
- **IntegratedLOAMFactor**  
    Matching cost factor based on the combination of point-to-plane and point-to-edge distances [[5]](#LOAM)[[6]](#LEGO).


### Colored Scan Matching Factors

- **IntegratedColorConsistencyFactor**  
    Photometric ICP error [[7]](#COLORED).
- **IntegratedColoredGICPFactor**  
    Photometric ICP error + GICP geometric error [[2]](#GICP)[[7]](#COLORED).


### Continuous-time ICP Factors

- **IntegratedCT_ICPFactor**  
    Continuous Time ICP Factor [[8]](#CTICP).
- **IntegratedCT_GICPFactor**  
    Continuous Time ICP with GICP's D2D matching cost [[2]](#GICP)[[8]](#CTICP).


### Bundle Adjustment Factors

- **PlaneEVMFactor and EdgeEVMFactor**  
    Bundle adjustment factor based on Eigenvalue minimization [[9]](#BA_EVM).
- **LsqBundleAdjustmentFactor**  
    Bundle adjustment factor based on EVM and EF optimal condition satisfaction [[10]](#BA_LSQ).


## CPU scan matching with standard GTSAM

ICP and GICP update correspondences during linearization. Even at the same pose, the new matches can change the cost. Set `recomputeError` to evaluate the current pose with the new matches before LM tests candidate poses.

```cpp
gtsam::LevenbergMarquardtParams params;
params.recomputeError = true;
gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial, params);
const auto result = optimizer.optimize();
```

One optimizer handles the entire solve. The option adds one nonlinear graph evaluation per outer iteration. All damping trials in that iteration share the same baseline.

The [headless example](src/standard_scan_matching.cpp) estimates the source pose in the target frame from the bundled KITTI pair. It runs LM and iSAM2 independently, with separate factors because the factors cache correspondences. For iSAM2 it checks for relinearization on every update.

Run these commands from the repository root after configuring the build.

```sh
cmake --build build --target standard_scan_matching
./build/standard_scan_matching
```

### Incremental ICP with iSAM2 and fixed lag

CPU ICP and GICP work directly with stock GTSAM 4.3.0 in the incremental tests. Add each measurement once and keep the same solver. The factor updates its correspondences when iSAM2 calls its `linearize()` method.

```cpp
gtsam::ISAM2Params params;
params.relinearizeSkip = 1;
params.setRelinearizeThreshold(1e-6);  // Tight test setting
gtsam::ISAM2 isam(params);

isam.update(prior_graph, target_initial);  // Anchor the target pose.
gtsam::NonlinearFactorGraph graph;
graph.emplace_shared<gtsam_points::IntegratedICPFactor>(
    target_key, source_key, target, source);
gtsam::Values initial;
initial.insert(source_key, initial_pose);
isam.update(graph, initial);
isam.update();  // Optional additional refinement
```

For incremental fixed lag, use `gtsam::IncrementalFixedLagSmoother smoother(lag, params)`, supply timestamps in `smoother.update(graph, initial, timestamps)`, and call `smoother.update()` for additional refinement.

An empty update gives iSAM2 another chance to relinearize. It does not guarantee a fresh search or convergence. Tune the relinearization threshold for your state variables and runtime budget. To skip searches for small relative motions, configure `set_correspondence_update_tolerance(angle_rad, translation_m)` on the factor before insertion. Nonlinear error values across updates may reflect different point pairs.

### Migrating from the Ext optimizers

- Use `gtsam::LevenbergMarquardtOptimizer` and `gtsam::ISAM2` with the point cloud factors. The CPU matching cost follows GTSAM's half-squared error convention.
- Use GTSAM's dogleg and fixed-lag implementations. Applications that relied on automatic fixed-lag recovery must handle failures explicitly.
- GPU factors remain available. The standard optimizers do not automatically batch GPU factor evaluations.

## Nearest Neighbor Search
- **KdTree**
    KdTree with parallel tree construction. Derived from [nanoflann](https://github.com/jlblancoc/nanoflann).
- **IncrementalVoxelMap**
    Incremental voxel-based nearest neighbor search (iVox) [[11]](#IVOX).
- **IncrementalCovarianceVoxelMap**
    Incremental voxelmap with online normal and covariance estimation.
- **FastOccupancyGrid**
    Binary occupancy grid with bit blocks and flat hashing for efficient point cloud overlap estimation.

## Point Features and Global Point Cloud Registration
- **Point Feature Histogram (PFH)** [[13]](#PFH)
- **Fast Point Feature Histogram (FPFH)** [[14]](#FPFH)
- **RANSAC**
    RANSAC-based global point cloud registration. Supports 6DoF and 4DoF (XYZ + Yaw) estimation [[15]](#RANSAC).
- **Graduated Non-Convexity**
    Graduated Non-Contexity-based global point cloud registration. Supports 6DoF and 4DoF (XYZ + Yaw) estimation [[16]](#GNC).

## Object Segmentation
- **Region Growing Segmentation** [[17]](#RegionGrowing)
- **Min-Cut Segmentation** [[18]](#MinCut)

## Continuous-Time Trajectory (Under development)
- **B-Spline**
    Cubic B-Spline-based interpolation and linear acceleration and angular velocity expressions [[12]](#BSPLINE_D).
- **ContinuousTrajectory**
    Cubic B-Spline-based continuous trajectory representation for offline batch optimization.


## Installation

### Install from source

Use a GTSAM revision that includes `LevenbergMarquardtParams::recomputeError`. The commands below check for this option before building. If it is missing from upstream `develop`, use the [compatible GTSAM branch](https://github.com/inuex35/gtsam/tree/feature/lm-recompute-error) instead. Rebuild dependent binaries against the same GTSAM installation.

```bash
git clone --branch develop https://github.com/borglab/gtsam.git
grep -q 'bool recomputeError' gtsam/gtsam/nonlinear/LevenbergMarquardtParams.h || (
  git -C gtsam fetch https://github.com/inuex35/gtsam.git feature/lm-recompute-error &&
  git -C gtsam switch --detach FETCH_HEAD
)
cmake -S gtsam -B gtsam/build -DCMAKE_BUILD_TYPE=Release \
  -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
  -DGTSAM_BUILD_TESTS=OFF \
  -DGTSAM_BUILD_UNSTABLE=OFF \
  -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF
cmake --build gtsam/build --parallel 4
sudo cmake --install gtsam/build

git clone --branch develop https://github.com/inuex35/gtsam_points.git
cd gtsam_points
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGTSAM_DIR="$PWD/../gtsam/build"
cmake --build build --parallel 4
sudo cmake --install build
```

To use an existing GTSAM build, set `GTSAM_DIR` to the directory containing its `GTSAMConfig.cmake`. The upstream PPA packages track upstream releases and may lack the changes in this fork.

### Optional components

Pass the following options when configuring gtsam_points.

| CMake option | Purpose |
|---|---|
| `-DBUILD_TESTS=ON` | Build unit tests |
| `-DBUILD_DEMO=ON` | Build interactive demos |
| `-DBUILD_EXAMPLE=ON` | Build visualization examples |
| `-DBUILD_TOOLS=ON` | Build tools |
| `-DBUILD_WITH_TBB=ON` | Enable TBB |
| `-DBUILD_WITH_OPENMP=OFF` | Disable OpenMP |
| `-DBUILD_WITH_CUDA=ON` | Enable CUDA |
| `-DBUILD_WITH_CUDA_MULTIARCH=ON` | Build for multiple CUDA architectures |
| `-DCMAKE_CUDA_ARCHITECTURES=89` | Select a specific CUDA architecture |

## Demo

Install [Iridescence](https://github.com/koide3/iridescence) for the interactive demos, visualization examples and tools. From the gtsam_points repository root, run the following commands.

```bash
cmake -S . -B build -DBUILD_DEMO=ON
cmake --build build --parallel 4
./build/demo_matching_cost_factors
./build/demo_bundle_adjustment
./build/demo_continuous_time
./build/demo_continuous_trajectory
./build/demo_colored_registration
```

## Videos

- [Multi-scan registration of 5 frames (= A graph with 10 registration factors)](https://youtu.be/HCXCWlx_VOM)
- [Bundle adjustment factor](https://youtu.be/tuDV0GCOZXg)
- [Continuous-time ICP factor](https://youtu.be/Xv2-qDlzQYM)
- [Colored ICP factor](https://youtu.be/xEQmiFV79LU)
- [Incremental voxel mapping and normal estimation](https://youtu.be/gDiKqQDc7yo)
- [SE3 BSpline interpolation](https://youtu.be/etAI8go3b8U)

## License

This library is released under the MIT license.

## Citation

```
@software{gtsam_points,
  author       = {Kenji Koide},
  title        = {gtsam_points : A collection of GTSAM factors and optimizers for point cloud SLAM},
  month        = Aug,
  year         = 2024,
  publisher    = {Zenodo},
  version      = {1.0.4},
  doi          = {10.5281/zenodo.13378352},
  url          = {https://github.com/koide3/gtsam_points)}}
}
```

## Dependencies
- [Eigen](https://eigen.tuxfamily.org/index.php)
- [nanoflann](https://github.com/jlblancoc/nanoflann)
- [GTSAM](https://gtsam.org/)
- [optional] [PCL]([https://www.openmp.org/](https://pointclouds.org/))
- [optional] [OpenMP](https://www.openmp.org/)
- [optional] [CUDA](https://developer.nvidia.com/cuda-toolkit)
- [optional] [iridescence](https://github.com/koide3/iridescence)


## Disclaimer

The test data in ```data``` directory are generated from [The KITTI Vision Benchmark Suite](http://www.cvlibs.net/datasets/kitti/) and [The Newer College Dataset](https://ori-drs.github.io/newer-college-dataset/). Because they employ ```Creative Commons BY-NC-SA License 3.0 and 4.0```, the test data must not be used for commercial purposes.

## References
<a name="ICP"></a> [1] Zhang, "Iterative Point Matching for Registration of Free-Form Curve", IJCV1994  
<a name="GICP"></a> [2] Segal et al., "Generalized-ICP", RSS2005  
<a name="VGICP1"></a> [3] Koide et al., "Voxelized GICP for Fast and Accurate 3D Point Cloud Registration", ICRA2021  
<a name="VGICP2"></a> [4] Koide et al., "Globally Consistent 3D LiDAR Mapping with GPU-accelerated GICP Matching Cost Factors", RA-L2021  
<a name="LOAM"></a> [5] Zhang and Singh, "Low-drift and real-time lidar odometry and mapping", Autonomous Robots, 2017  
<a name="LEGO"></a> [6] Tixiao and Brendan, "LeGO-LOAM: Lightweight and Ground-Optimized Lidar Odometry and Mapping on Variable Terrain", IROS2018  
<a name="COLORED"></a> [7] Park et al., "Colored Point Cloud Registration Revisited", ICCV2017  
<a name="CTICP"></a> [8] Bellenbach et al., "CT-ICP: Real-time Elastic LiDAR Odometry with Loop Closure", 2021  
<a name="BA_EVM"></a> [9] Liu and Zhang, "BALM: Bundle Adjustment for Lidar Mapping", IEEE RA-L, 2021  
<a name="BA_LSQ"></a> [10] Huang et al, "On Bundle Adjustment for Multiview Point Cloud Registration", IEEE RA-L, 2021  
<a name="IVOX"></a> [11] Bai et al., "Faster-LIO: Lightweight Tightly Coupled Lidar-Inertial Odometry Using Parallel Sparse Incremental Voxels", IEEE RA-L, 2022  
<a name="BSPLINE_D"></a> [12] Sommer et al., "Efficient Derivative Computation for Cumulative B-Splines on Lie Groups", CVPR2020  
<a name="PFH"></a> [13] Rusu et al., "ligning Point Cloud Views using Persistent Feature Histograms", IROS2008  
<a name="FPFH"></a> [14] Rusu et al., "Fast Point Feature Histograms (FPFH) for 3D Registration", ICRA2009  
<a name="RANSAC"></a> [15] Buch et al., "Pose Estimation using Local Structure-Specific Shape and Appearance Context", ICRA2013  
<a name="GNC"></a> [16] Zhou et al., "Fast Global Registration", ECCV2016  
<a name="RegionGrowing"></a> [17] Rabbani et al., "Segmentation of Point Clouds Using Smoothness Constraint", Remote Sensing and Spatial Information Sciences, 2006  
<a name="MinCut"></a> [18] Golovinskiy et al., "Min-Cut Based Segmentation of Point Clouds", S3DV-WS@ICCV2009  


