// CUDA kernels for ffs_ros2 (pre/post-processing around the TensorRT engine).
// Pre/post-processing is derived from Fast-FoundationStereo cpp/src/depth_kernels.cu
// (NVIDIA Source Code License, see LICENSE.NVIDIA).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ffs_ros2
{
namespace cuda
{

/// Point layout written by launchDepthToPointCloud (matches PointCloud2 x,y,z,rgb FLOAT32 fields).
struct PointXYZRGB
{
  float x;
  float y;
  float z;
  float rgb;  // packed 0x00RRGGBB reinterpreted as float (PCL / RViz convention)
};

/// Channel layout of an interleaved uint8 image on the device.
struct ImageLayout
{
  int height = 0;
  int width = 0;
  int step = 0;      // bytes per row
  int channels = 3;  // 1 (mono), 3 or 4
  bool bgr = false;  // true: B,G,R(,A) order; false: R,G,B(,A) order (ignored for mono)
};

/// Uniform (aspect-preserving) bilinear resize of an interleaved uint8 image into the
/// top-left (scaled_h x scaled_w) region of a planar RGB float tensor (dst_h x dst_w),
/// replicate-padding the rest. Optionally applies ImageNet normalization.
void launchPreprocess(
  const uint8_t * src, const ImageLayout & layout, float * dst_chw,
  int scaled_h, int scaled_w, int dst_h, int dst_w, bool imagenet_normalize,
  cudaStream_t stream);

/// Clamp (>=0), crop the valid (scaled) region from the model disparity and nearest-neighbour
/// upsample it to the input resolution, rescaling values into input-pixel units.
void launchPostprocessDisparity(
  const void * model_disp, bool model_disp_is_half, int model_w,
  int scaled_h, int scaled_w, float * out_disp, int out_h, int out_w,
  float disp_scale, cudaStream_t stream);

/// depth = fx * baseline / disparity. Invalid pixels (disparity <= 0, x - d < 0 when
/// remove_invisible, depth outside [min_depth, max_depth]) are set to NaN.
void launchDispToDepth(
  const float * disp, float * depth, int height, int width,
  float fx, float baseline, float min_depth, float max_depth, bool remove_invisible,
  cudaStream_t stream);

/// float meters (NaN invalid) -> uint16 millimeters (0 invalid, REP 118).
void launchDepthToU16(const float * depth, uint16_t * out, int count, cudaStream_t stream);

/// Separate color camera used to colorize the cloud: pinhole K with OpenCV distortion
/// (k1, k2, p1, p2, k3, k4, k5, k6; unused terms 0) and pose X_cam = R * X_out + t, where
/// X_out is a point in the cloud output frame.
struct ColorCamera
{
  float fx = 0.f;
  float fy = 0.f;
  float cx = 0.f;
  float cy = 0.f;
  float dist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float max_r2 = 0.f;  // limit of the undistorted radius^2 inside the image (guards wrap-around)
  float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float t[3] = {0, 0, 0};
};

/// Device-side inputs for colorizing the cloud from a ColorCamera.
struct ColorProjection
{
  const uint8_t * image = nullptr;  // device image (layout.step = device row bytes)
  ImageLayout layout;
  ColorCamera camera;
  int * zbuf = nullptr;  // occlusion buffer, one cell per color pixel (layout.height x layout.width)
  int splat_radius = 0;  // each point also covers this many color pixels around its projection
};

/// Organized point cloud: (ceil(h/decimation) x ceil(w/decimation)) points. Points are
/// back-projected in the rectified frame and rotated by rot_out (row-major 3x3) into the
/// output frame. Invalid points are NaN. Color is taken from the color camera when `proj` is
/// given and the point is visible there (inside the image and not occluded); otherwise from
/// the (rectified) left image `color`.
void launchDepthToPointCloud(
  const float * depth, int height, int width,
  const uint8_t * color, const ImageLayout & color_layout,
  float fx, float fy, float cx, float cy, const float rot_out[9], int decimation,
  const ColorProjection * proj, PointXYZRGB * out, cudaStream_t stream);

}  // namespace cuda
}  // namespace ffs_ros2
