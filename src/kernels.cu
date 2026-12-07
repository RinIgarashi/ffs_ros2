// Pre/post-processing CUDA kernels for ffs_ros2.
// Resize/pad, disparity crop/upsample and disparity-to-depth are adapted from
// Fast-FoundationStereo cpp/src/depth_kernels.cu
// (Copyright (c) 2026-Present, NVIDIA Corporation & affiliates; NVIDIA Source Code License,
// see LICENSE.NVIDIA). Extended for mono/RGB/BGR input, ImageNet normalization, depth range
// filtering, uint16 depth and point cloud generation.

#include "ffs_ros2/kernels.hpp"

#include <math_constants.h>

namespace ffs_ros2
{
namespace cuda
{
namespace
{

struct Rot3
{
  float m[9];
};

inline dim3 grid2d(int w, int h, const dim3 & blk)
{
  return dim3((w + blk.x - 1) / blk.x, (h + blk.y - 1) / blk.y);
}

// ImageNet mean/std in 0-255 scale, RGB order.
__constant__ float kMean[3] = {123.675f, 116.28f, 103.53f};
__constant__ float kInvStd[3] = {1.0f / 58.395f, 1.0f / 57.12f, 1.0f / 57.375f};

__device__ __forceinline__ int srcChannelIndex(int c_rgb, int channels, bool bgr)
{
  if (channels == 1) {return 0;}
  return bgr ? (2 - c_rgb) : c_rgb;
}

// -----------------------------------------------------------------------------
// Uniform resize + replicate padding (cf. resizeUniformAndPadKernel in depth_kernels.cu).
// Pixels in [0, scaled_w) x [0, scaled_h) are bilinear-sampled from src; the rest replicate
// the nearest edge of the scaled region. When scaled == src the sampling is exact.
// -----------------------------------------------------------------------------
__global__ void preprocessKernel(
  const uint8_t * __restrict__ src, int src_h, int src_w, int src_step, int channels, bool bgr,
  float * __restrict__ dst, int scaled_h, int scaled_w, int dst_h, int dst_w, bool normalize)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= dst_h) {return;}

  const int hw = dst_h * dst_w;
  const int idx = y * dst_w + x;

  const int cx = min(x, scaled_w - 1);
  const int cy = min(y, scaled_h - 1);

  const float sx = static_cast<float>(src_w) / scaled_w;
  const float sy = static_cast<float>(src_h) / scaled_h;
  const float fx = (cx + 0.5f) * sx - 0.5f;
  const float fy = (cy + 0.5f) * sy - 0.5f;

  const int x0 = max(0, min(__float2int_rd(fx), src_w - 1));
  const int y0 = max(0, min(__float2int_rd(fy), src_h - 1));
  const int x1 = min(x0 + 1, src_w - 1);
  const int y1 = min(y0 + 1, src_h - 1);
  const float wx = fminf(fmaxf(fx - x0, 0.f), 1.f);
  const float wy = fminf(fmaxf(fy - y0, 0.f), 1.f);

  const uint8_t * r0 = src + static_cast<size_t>(y0) * src_step;
  const uint8_t * r1 = src + static_cast<size_t>(y1) * src_step;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int sc = srcChannelIndex(c, channels, bgr);
    const float v00 = r0[x0 * channels + sc];
    const float v01 = r0[x1 * channels + sc];
    const float v10 = r1[x0 * channels + sc];
    const float v11 = r1[x1 * channels + sc];
    float v = (1.f - wy) * ((1.f - wx) * v00 + wx * v01) + wy * ((1.f - wx) * v10 + wx * v11);
    if (normalize) {v = (v - kMean[c]) * kInvStd[c];}
    dst[c * hw + idx] = v;
  }
}

// -----------------------------------------------------------------------------
// clamp + crop + nearest upsample (cf. clamp/crop/upsampleDisparityKernel).
// -----------------------------------------------------------------------------
template<typename T>
__device__ __forceinline__ float loadF(const T * p, int i) {return static_cast<float>(p[i]);}
template<>
__device__ __forceinline__ float loadF<__half>(const __half * p, int i) {return __half2float(p[i]);}

template<typename T>
__global__ void postprocessDispKernel(
  const T * __restrict__ src, int model_w, int scaled_h, int scaled_w,
  float * __restrict__ dst, int dst_h, int dst_w, float disp_scale)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= dst_h) {return;}

  const float sx = static_cast<float>(scaled_w) / dst_w;
  const float sy = static_cast<float>(scaled_h) / dst_h;
  const int x0 = max(0, min(__float2int_rn((x + 0.5f) * sx - 0.5f), scaled_w - 1));
  const int y0 = max(0, min(__float2int_rn((y + 0.5f) * sy - 0.5f), scaled_h - 1));

  const float d = fmaxf(loadF<T>(src, y0 * model_w + x0), 0.f);
  dst[y * dst_w + x] = d * disp_scale;
}

// -----------------------------------------------------------------------------
// disparity -> depth (cf. dispToDepthKernel) with range filtering; invalid = NaN.
// -----------------------------------------------------------------------------
__global__ void dispToDepthKernel(
  const float * __restrict__ disp, float * __restrict__ depth, int height, int width,
  float fx, float baseline, float min_depth, float max_depth, bool remove_invisible)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {return;}
  const int i = y * width + x;

  const float d = disp[i];
  float z = CUDART_NAN_F;
  const bool visible = !remove_invisible || (static_cast<float>(x) - d >= 0.f);
  if (d > 0.f && isfinite(d) && visible) {
    const float zz = fx * baseline / d;
    if (zz >= min_depth && zz <= max_depth) {z = zz;}
  }
  depth[i] = z;
}

__global__ void depthToU16Kernel(const float * __restrict__ depth, uint16_t * __restrict__ out, int n)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {return;}
  const float mm = rintf(depth[i] * 1000.f);
  out[i] = (isfinite(mm) && mm > 0.f && mm <= 65535.f) ? static_cast<uint16_t>(mm) : 0;
}

// Occlusion test tolerance: a point keeps the color camera's color when its depth (in the
// color camera) is within kOccRel * z + kOccAbs of the nearest point seen in that z-buffer cell.
constexpr float kOccRel = 0.02f;
constexpr float kOccAbs = 0.01f;  // [m]

struct CloudGeometry
{
  const float * depth;
  int height;
  int width;
  float fx;
  float fy;
  float cx;
  float cy;
  Rot3 rot;
  int dec;
  int out_w;
  int out_h;
};

/// Back-project output grid cell (u, v) into the output frame. Returns false for invalid depth.
__device__ __forceinline__ bool cloudPoint(const CloudGeometry & g, int u, int v, float3 & p)
{
  const int x = u * g.dec;
  const int y = v * g.dec;
  const float z = g.depth[y * g.width + x];
  if (!isfinite(z)) {return false;}
  const float xr = (x - g.cx) * z / g.fx;
  const float yr = (y - g.cy) * z / g.fy;
  p.x = g.rot.m[0] * xr + g.rot.m[1] * yr + g.rot.m[2] * z;
  p.y = g.rot.m[3] * xr + g.rot.m[4] * yr + g.rot.m[5] * z;
  p.z = g.rot.m[6] * xr + g.rot.m[7] * yr + g.rot.m[8] * z;
  return true;
}

/// Project an output-frame point into the color image (OpenCV pinhole + distortion model).
/// Returns false when the point is behind the camera or outside the image.
__device__ __forceinline__ bool projectToColor(
  const ColorProjection & cp, const float3 & p, int & px, int & py, float & zc)
{
  const ColorCamera & c = cp.camera;
  const float X = c.R[0] * p.x + c.R[1] * p.y + c.R[2] * p.z + c.t[0];
  const float Y = c.R[3] * p.x + c.R[4] * p.y + c.R[5] * p.z + c.t[1];
  const float Z = c.R[6] * p.x + c.R[7] * p.y + c.R[8] * p.z + c.t[2];
  if (!(Z > 1e-6f)) {return false;}
  const float x = X / Z;
  const float y = Y / Z;
  const float r2 = x * x + y * y;
  if (r2 > c.max_r2) {return false;}
  const float * d = c.dist;
  const float radial = (1.f + r2 * (d[0] + r2 * (d[1] + r2 * d[4]))) /
    (1.f + r2 * (d[5] + r2 * (d[6] + r2 * d[7])));
  const float xd = x * radial + 2.f * d[2] * x * y + d[3] * (r2 + 2.f * x * x);
  const float yd = y * radial + d[2] * (r2 + 2.f * y * y) + 2.f * d[3] * x * y;
  px = __float2int_rn(c.fx * xd + c.cx);
  py = __float2int_rn(c.fy * yd + c.cy);
  zc = Z;
  return px >= 0 && py >= 0 && px < cp.layout.width && py < cp.layout.height;
}

/// Pass 1: nearest depth per color pixel (positive floats compare as ints). Each point covers
/// a (2r+1)^2 footprint so that sparse points of a surface still hide what is behind it.
__global__ void colorZBufferKernel(CloudGeometry g, ColorProjection cp)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= g.out_w || v >= g.out_h) {return;}
  float3 p;
  int px, py;
  float zc;
  if (!cloudPoint(g, u, v, p) || !projectToColor(cp, p, px, py, zc)) {return;}
  const int r = cp.splat_radius;
  const int zi = __float_as_int(zc);
  for (int y = max(0, py - r); y <= min(cp.layout.height - 1, py + r); ++y) {
    for (int x = max(0, px - r); x <= min(cp.layout.width - 1, px + r); ++x) {
      atomicMin(cp.zbuf + y * cp.layout.width + x, zi);
    }
  }
}

__device__ __forceinline__ uint32_t packRgb(
  const uint8_t * img, int step, int channels, bool bgr, int x, int y)
{
  const uint8_t * px = img + static_cast<size_t>(y) * step + x * channels;
  const uint32_t r = px[srcChannelIndex(0, channels, bgr)];
  const uint32_t g = px[srcChannelIndex(1, channels, bgr)];
  const uint32_t b = px[srcChannelIndex(2, channels, bgr)];
  return (r << 16) | (g << 8) | b;
}

/// Pass 2: write points; color from the color camera if visible there, else from the left image.
__global__ void depthToPointCloudKernel(
  CloudGeometry g, const uint8_t * __restrict__ color, int c_step, int c_channels, bool c_bgr,
  bool use_proj, ColorProjection cp, PointXYZRGB * __restrict__ out)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= g.out_w || v >= g.out_h) {return;}

  PointXYZRGB o;
  float3 p;
  const bool valid = cloudPoint(g, u, v, p);
  if (valid) {
    o.x = p.x;
    o.y = p.y;
    o.z = p.z;
  } else {
    o.x = o.y = o.z = CUDART_NAN_F;
  }

  uint32_t rgb = 0;
  bool done = false;
  if (use_proj && valid) {
    int px, py;
    float zc;
    if (projectToColor(cp, p, px, py, zc)) {
      const float znear = __int_as_float(cp.zbuf[py * cp.layout.width + px]);
      if (zc <= znear + kOccRel * znear + kOccAbs) {
        rgb = packRgb(cp.image, cp.layout.step, cp.layout.channels, cp.layout.bgr, px, py);
        done = true;
      }
    }
  }
  if (!done && color) {
    rgb = packRgb(color, c_step, c_channels, c_bgr, u * g.dec, v * g.dec);
  }
  o.rgb = __uint_as_float(rgb);
  out[v * g.out_w + u] = o;
}

}  // namespace

void launchPreprocess(
  const uint8_t * src, const ImageLayout & l, float * dst_chw,
  int scaled_h, int scaled_w, int dst_h, int dst_w, bool imagenet_normalize, cudaStream_t stream)
{
  const dim3 blk(32, 8);
  preprocessKernel<<<grid2d(dst_w, dst_h, blk), blk, 0, stream>>>(
    src, l.height, l.width, l.step, l.channels, l.bgr,
    dst_chw, scaled_h, scaled_w, dst_h, dst_w, imagenet_normalize);
}

void launchPostprocessDisparity(
  const void * model_disp, bool is_half, int model_w, int scaled_h, int scaled_w,
  float * out_disp, int out_h, int out_w, float disp_scale, cudaStream_t stream)
{
  const dim3 blk(32, 8);
  const dim3 grd = grid2d(out_w, out_h, blk);
  if (is_half) {
    postprocessDispKernel<__half><<<grd, blk, 0, stream>>>(
      static_cast<const __half *>(model_disp), model_w, scaled_h, scaled_w,
      out_disp, out_h, out_w, disp_scale);
  } else {
    postprocessDispKernel<float><<<grd, blk, 0, stream>>>(
      static_cast<const float *>(model_disp), model_w, scaled_h, scaled_w,
      out_disp, out_h, out_w, disp_scale);
  }
}

void launchDispToDepth(
  const float * disp, float * depth, int height, int width,
  float fx, float baseline, float min_depth, float max_depth, bool remove_invisible,
  cudaStream_t stream)
{
  const dim3 blk(32, 8);
  dispToDepthKernel<<<grid2d(width, height, blk), blk, 0, stream>>>(
    disp, depth, height, width, fx, baseline, min_depth, max_depth, remove_invisible);
}

void launchDepthToU16(const float * depth, uint16_t * out, int count, cudaStream_t stream)
{
  const int threads = 256;
  depthToU16Kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(depth, out, count);
}

void launchDepthToPointCloud(
  const float * depth, int height, int width,
  const uint8_t * color, const ImageLayout & cl,
  float fx, float fy, float cx, float cy, const float rot_out[9], int decimation,
  const ColorProjection * proj, PointXYZRGB * out, cudaStream_t stream)
{
  CloudGeometry g;
  g.depth = depth;
  g.height = height;
  g.width = width;
  g.fx = fx;
  g.fy = fy;
  g.cx = cx;
  g.cy = cy;
  for (int i = 0; i < 9; ++i) {g.rot.m[i] = rot_out[i];}
  g.dec = decimation < 1 ? 1 : decimation;
  g.out_w = (width + g.dec - 1) / g.dec;
  g.out_h = (height + g.dec - 1) / g.dec;

  const dim3 blk(32, 8);
  const dim3 grd = grid2d(g.out_w, g.out_h, blk);
  ColorProjection cp;
  if (proj) {
    cp = *proj;
    // 0x7f7f7f7f is a large positive float: "nothing seen yet".
    cudaMemsetAsync(
      cp.zbuf, 0x7f, static_cast<size_t>(cp.layout.width) * cp.layout.height * sizeof(int),
      stream);
    colorZBufferKernel<<<grd, blk, 0, stream>>>(g, cp);
  }
  depthToPointCloudKernel<<<grd, blk, 0, stream>>>(
    g, color, cl.step, cl.channels, cl.bgr, proj != nullptr, cp, out);
}

}  // namespace cuda
}  // namespace ffs_ros2
