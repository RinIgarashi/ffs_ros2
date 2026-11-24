/**
 * Group-wise correlation (GWC) volume kernels used by the FFSGWCVolume TensorRT plugin
 * (gwc_volume_plugin.cpp). Copied verbatim from Fast-FoundationStereo
 * cpp/src/depth_kernels.cu (sections 1 and the GWC host wrappers).
 *
 * Copyright (c) 2026-Present, NVIDIA Corporation & affiliates. All rights reserved.
 * Licensed under the NVIDIA Source Code License (see LICENSE.NVIDIA).
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <device_launch_parameters.h>
#include <math_constants.h>
#include <cstdint>

namespace ffs_depth {
namespace cuda {

// =========================================================================
// 1. GWC Volume
// =========================================================================
template <typename T>
__device__ __forceinline__ float toFloat(T v) {
    return static_cast<float>(v);
}

template <>
__device__ __forceinline__ float toFloat<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T fromFloat(float v) {
    return static_cast<T>(v);
}

template <>
__device__ __forceinline__ __half fromFloat<__half>(float v) {
    return __float2half(v);
}

template <typename InputT, typename OutputT>
__global__ void buildGWCVolumeKernel(
    const InputT* __restrict__ feat_left,
    const InputT* __restrict__ feat_right,
    OutputT* __restrict__ gwc_volume,
    int B, int C, int H, int W,
    int max_disp, int num_groups, bool normalize)
{
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    const int dgb = blockIdx.z;

    if (w >= W || h >= H) return;

    const int d = dgb % max_disp;
    const int g = (dgb / max_disp) % num_groups;
    const int b = dgb / (max_disp * num_groups);
    if (b >= B) return;

    const int K = C / num_groups;
    const int w_right = w - d;

    const int out_idx = ((b * num_groups + g) * max_disp + d) * H * W + h * W + w;

    if (w_right < 0) { gwc_volume[out_idx] = fromFloat<OutputT>(0.0f); return; }

    float dot = 0.f, nl = 0.f, nr = 0.f;
    const int left_base  = (b * C + g * K) * H * W + h * W + w;
    const int right_base = (b * C + g * K) * H * W + h * W + w_right;
    const int stride = H * W;

    for (int k = 0; k < K; ++k) {
        float l = toFloat<InputT>(feat_left [left_base  + k * stride]);
        float r = toFloat<InputT>(feat_right[right_base + k * stride]);
        dot += l * r;  nl += l * l;  nr += r * r;
    }
    if (normalize)
        gwc_volume[out_idx] = fromFloat<OutputT>(dot / (sqrtf(nl) * sqrtf(nr) + 1e-5f));
    else
        gwc_volume[out_idx] = fromFloat<OutputT>(dot);
}

extern "C" {

void ffsCudaBuildGWCVolumeFloat(
    const float* d_fl, const float* d_fr, float* d_gwc,
    int B, int C, int H, int W, int max_disp, int ngroups, bool normalize, cudaStream_t s)
{
    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16, B * ngroups * max_disp);
    buildGWCVolumeKernel<float, float><<<grd, blk, 0, s>>>(d_fl, d_fr, d_gwc, B, C, H, W, max_disp, ngroups, normalize);
}

void ffsCudaBuildGWCVolumeHalf(
    const __half* d_fl, const __half* d_fr, __half* d_gwc,
    int B, int C, int H, int W, int max_disp, int ngroups, bool normalize, cudaStream_t s)
{
    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16, B * ngroups * max_disp);
    buildGWCVolumeKernel<__half, __half><<<grd, blk, 0, s>>>(d_fl, d_fr, d_gwc, B, C, H, W, max_disp, ngroups, normalize);
}

void ffsCudaBuildGWCVolumeHalfToFloat(
    const __half* d_fl, const __half* d_fr, float* d_gwc,
    int B, int C, int H, int W, int max_disp, int ngroups, bool normalize, cudaStream_t s)
{
    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16, B * ngroups * max_disp);
    buildGWCVolumeKernel<__half, float><<<grd, blk, 0, s>>>(d_fl, d_fr, d_gwc, B, C, H, W, max_disp, ngroups, normalize);
}

void ffsCudaBuildGWCVolumeMixed(
    const float* d_fl, const float* d_fr, __half* d_gwc,
    int B, int C, int H, int W, int max_disp, int ngroups, bool normalize, cudaStream_t s)
{
    dim3 blk(16, 16);
    dim3 grd((W + 15) / 16, (H + 15) / 16, B * ngroups * max_disp);
    buildGWCVolumeKernel<float, __half><<<grd, blk, 0, s>>>(d_fl, d_fr, d_gwc, B, C, H, W, max_disp, ngroups, normalize);
}

}  // extern "C"

}  // namespace cuda
}  // namespace ffs_depth
