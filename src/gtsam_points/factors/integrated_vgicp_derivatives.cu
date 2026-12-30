// SPDX-License-Identifier: MIT
// Copyright (c) 2021  Kenji Koide (k.koide@aist.go.jp)

#include <gtsam_points/factors/integrated_vgicp_derivatives.cuh>

#include <iostream>
#include <stdexcept>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <gtsam_points/cuda/kernels/lookup_voxels.cuh>

#include <gtsam_points/cuda/check_error.cuh>
#include <gtsam_points/cuda/kernels/linearized_system.cuh>
#include <gtsam_points/cuda/kernels/vgicp_derivatives.cuh>
#include <gtsam_points/cuda/stream_temp_buffer_roundrobin.hpp>
#include <gtsam_points/cuda/cuda_malloc_async.hpp>

#include <gtsam_points/types/point_cloud_gpu.hpp>
#include <gtsam_points/types/gaussian_voxelmap_gpu.hpp>

namespace gtsam_points {

IntegratedVGICPDerivatives::IntegratedVGICPDerivatives(
  const GaussianVoxelMapGPU::ConstPtr& target,
  const PointCloud::ConstPtr& source,
  CUstream_st* ext_stream,
  std::shared_ptr<TempBufferManager> temp_buffer)
: enable_offloading(false),
  enable_surface_validation(false),
  inlier_update_thresh_trans(1e-6),
  inlier_update_thresh_angle(1e-6),
  target(target),
  source(source),
  external_stream(true),
  stream(ext_stream),
  temp_buffer(temp_buffer),
  num_inliers(0),
  source_inliers(nullptr) {
  //
  if (stream == nullptr) {
    external_stream = false;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  }

  if (this->temp_buffer == nullptr) {
    this->temp_buffer.reset(new TempBufferManager());
  }

  check_error << cudaMallocAsync(&num_inliers_gpu, sizeof(int), stream);
  // check_error << cudaHostRegister(&num_inliers, sizeof(int), cudaHostRegisterDefault);
}

IntegratedVGICPDerivatives::~IntegratedVGICPDerivatives() {
  check_error << cudaFreeAsync(source_inliers, stream);
  check_error << cudaFreeAsync(num_inliers_gpu, stream);
  // check_error << cudaHostUnregister(&num_inliers);

  if (!external_stream) {
    cudaStreamDestroy(stream);
  }
}

void IntegratedVGICPDerivatives::sync_stream() {
  check_error << cudaStreamSynchronize(stream);
}

void IntegratedVGICPDerivatives::touch_points() {
  if (!enable_offloading) {
    return;
  }

  auto target_ = const_cast<GaussianVoxelMapGPU*>(target.get());
  target_->touch(stream);

  auto source_gpu_const = dynamic_cast<const PointCloudGPU*>(source.get());
  if (!source_gpu_const) {
    return;
  }

  auto source_gpu = const_cast<PointCloudGPU*>(source_gpu_const);
  source_gpu->touch(stream);
}

LinearizedSystem6 IntegratedVGICPDerivatives::linearize(const Eigen::Isometry3f& x) {
  thrust::device_vector<Eigen::Isometry3f> x_ptr(1);
  thrust::device_vector<LinearizedSystem6> output_ptr(1);

  x_ptr[0] = x;

  reset_inliers(x, thrust::raw_pointer_cast(x_ptr.data()));
  issue_linearize(thrust::raw_pointer_cast(x_ptr.data()), thrust::raw_pointer_cast(output_ptr.data()));
  sync_stream();

  LinearizedSystem6 linearized = output_ptr[0];

  return linearized;
}

double IntegratedVGICPDerivatives::compute_error(const Eigen::Isometry3f& d_xl, const Eigen::Isometry3f& d_xe) {
  thrust::device_vector<Eigen::Isometry3f> xs_ptr(2);
  xs_ptr[0] = d_xl;
  xs_ptr[1] = d_xe;
  thrust::device_vector<float> output_ptr(1);

  issue_compute_error(
    thrust::raw_pointer_cast(xs_ptr.data()),
    thrust::raw_pointer_cast(xs_ptr.data() + 1),
    thrust::raw_pointer_cast(output_ptr.data()));
  sync_stream();

  float error = output_ptr[0];
  return error;
}


namespace {
struct FrozenMatch {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  Eigen::Vector3f source_mean;
  Eigen::Vector3f target_mean;
  Eigen::Matrix3f weight;
  bool valid;
  __host__ __device__ FrozenMatch()
      : source_mean(Eigen::Vector3f::Zero()), target_mean(Eigen::Vector3f::Zero()),
        weight(Eigen::Matrix3f::Zero()), valid(false) {}
};

struct FreezeMatch {
  lookup_voxels_kernel lookup;
  const Eigen::Vector3f* source_means;
  const Eigen::Matrix3f* source_covs;
  const Eigen::Vector3f* target_means;
  const Eigen::Matrix3f* target_covs;
  Eigen::Matrix3f rotation;

  __device__ FrozenMatch operator()(int index) const {
    FrozenMatch match;
    const auto corr = lookup(index);
    if (corr.first < 0 || corr.second < 0) return match;
    match.valid = true;
    match.source_mean = source_means[corr.first];
    match.target_mean = target_means[corr.second];
    const Eigen::Matrix3f sum = target_covs[corr.second] +
      rotation * source_covs[corr.first] * rotation.transpose();
    match.weight = sum.inverse();
    return match;
  }
};

struct FrozenError {
  Eigen::Matrix3f rotation;
  Eigen::Vector3f translation;
  __device__ float operator()(const FrozenMatch& match) const {
    if (!match.valid) return 0.0f;
    const Eigen::Vector3f error = match.target_mean - (rotation * match.source_mean + translation);
    return error.dot(match.weight * error);
  }
};

struct FrozenLinearize {
  Eigen::Matrix3f rotation;
  Eigen::Vector3f translation;
  __device__ LinearizedSystem6 operator()(const FrozenMatch& match) const {
    if (!match.valid) return LinearizedSystem6::zero();
    const Eigen::Vector3f transformed = rotation * match.source_mean + translation;
    const Eigen::Vector3f error = match.target_mean - transformed;
    Eigen::Matrix<float, 3, 6> J_target, J_source;
    J_target.block<3, 3>(0, 0) = -skew_symmetric(transformed);
    J_target.block<3, 3>(0, 3) = Eigen::Matrix3f::Identity();
    J_source.block<3, 3>(0, 0) = rotation * skew_symmetric(match.source_mean);
    J_source.block<3, 3>(0, 3) = -rotation;
    const Eigen::Matrix<float, 6, 3> target_weight = J_target.transpose() * match.weight;
    const Eigen::Matrix<float, 6, 3> source_weight = J_source.transpose() * match.weight;
    LinearizedSystem6 result;
    result.num_inliers = 1;
    result.error = error.dot(match.weight * error);
    result.H_target = target_weight * J_target;
    result.H_source = source_weight * J_source;
    result.H_target_source = target_weight * J_source;
    result.b_target = target_weight * error;
    result.b_source = source_weight * error;
    return result;
  }
};

void require_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}  // namespace

class FrozenVGICPSnapshot::Impl {
public:
  thrust::device_vector<FrozenMatch> matches;
};

FrozenVGICPSnapshot::FrozenVGICPSnapshot(
    const GaussianVoxelMapGPU::ConstPtr& target, const PointCloud::ConstPtr& source,
    const Eigen::Isometry3f& anchor, bool surface_validation, bool offloading)
    : impl(new Impl) {
  // Snapshot creation is synchronous: wait for previous uploads or map construction.
  // No map/source pointers survive in the snapshot's device data.
  if (offloading) {
    const_cast<GaussianVoxelMapGPU*>(target.get())->touch();
    if (auto gpu = dynamic_cast<const PointCloudGPU*>(source.get()))
      const_cast<PointCloudGPU*>(gpu)->touch();
  }
  require_cuda(cudaDeviceSynchronize());
  if (!source->size() || !target->voxelmap_info.num_voxels) return;
  if (!target->voxelmap_info_ptr || !target->buckets || !target->voxel_means || !target->voxel_covs ||
      !source->points_gpu || !source->covs_gpu || (surface_validation && !source->normals_gpu))
    throw std::runtime_error("VGICP GPU snapshot requires resident voxel and source data");
  thrust::device_vector<Eigen::Isometry3f> device_anchor(1, anchor);
  const auto* anchor_ptr = thrust::raw_pointer_cast(device_anchor.data());
  FreezeMatch freeze{lookup_voxels_kernel(surface_validation, *target, source->points_gpu, source->normals_gpu, anchor_ptr),
                     source->points_gpu, source->covs_gpu, target->voxel_means, target->voxel_covs, anchor.linear()};
  impl->matches.resize(source->size());
  thrust::transform(thrust::device, thrust::make_counting_iterator<int>(0),
                    thrust::make_counting_iterator<int>(source->size()), impl->matches.begin(), freeze);
  require_cuda(cudaDeviceSynchronize());
}

FrozenVGICPSnapshot::~FrozenVGICPSnapshot() = default;

LinearizedSystem6 FrozenVGICPSnapshot::linearize(const Eigen::Isometry3f& value) const {
  return thrust::transform_reduce(thrust::device, impl->matches.cbegin(), impl->matches.cend(),
                                  FrozenLinearize{value.linear(), value.translation()}, LinearizedSystem6::zero(),
                                  thrust::plus<LinearizedSystem6>());
}

double FrozenVGICPSnapshot::error(const Eigen::Isometry3f& value) const {
  return thrust::transform_reduce(thrust::device, impl->matches.cbegin(), impl->matches.cend(),
                                  FrozenError{value.linear(), value.translation()}, 0.0f, thrust::plus<float>());
}

}  // namespace gtsam_points