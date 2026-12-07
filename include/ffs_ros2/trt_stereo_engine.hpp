// TensorRT wrapper for Fast-FoundationStereo engines.
// Based on FFSSingleEngineInference (Fast-FoundationStereo cpp/src/ffs_depth_single_tensorrt.cpp,
// NVIDIA Source Code License, see LICENSE.NVIDIA).
#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "ffs_ros2/kernels.hpp"

namespace ffs_ros2
{

/// Host-side interleaved uint8 image (mono8 / rgb8 / bgr8 / rgba8 / bgra8).
struct HostImage
{
  const uint8_t * data = nullptr;
  cuda::ImageLayout layout;
};

struct StereoParams
{
  float fx = 0.f;   // rectified focal length [px] at input resolution
  float fy = 0.f;
  float cx = 0.f;
  float cy = 0.f;
  float baseline = 0.f;  // [m]
  float min_depth = 0.f;
  float max_depth = 1e9f;
  bool remove_invisible = true;
  // Rotation applied to points (row-major), e.g. rectified -> optical frame.
  float cloud_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  int cloud_decimation = 1;
};

/// Optional color camera used to colorize the point cloud (see cuda::ColorCamera).
struct ColorInput
{
  HostImage image;
  cuda::ColorCamera camera;
};

/// Host output buffers (nullptr = not requested). Sizes are the caller's responsibility:
///   depth_f32: H*W floats, depth_u16: H*W uint16, cloud: ceil(H/d)*ceil(W/d) points.
struct StereoOutputs
{
  float * depth_f32 = nullptr;
  uint16_t * depth_u16 = nullptr;
  cuda::PointXYZRGB * cloud = nullptr;
};

class TrtStereoEngine
{
public:
  enum class Normalization { kAuto, kImageNet, kNone };
  using LogFn = std::function<void (int severity, const std::string & msg)>;  // 0=err,1=warn,2=info
  /// Called once the depth is ready (after inference), so that a color image that arrives
  /// later than the stereo pair can still be used. Returns nullptr to use the left image colors.
  using ColorProvider = std::function<const ColorInput * ()>;

  TrtStereoEngine(const std::string & engine_path, Normalization normalization, LogFn log = nullptr);
  ~TrtStereoEngine();
  TrtStereoEngine(const TrtStereoEngine &) = delete;
  TrtStereoEngine & operator=(const TrtStereoEngine &) = delete;

  /// Full pipeline: upload -> preprocess -> TRT -> disparity -> depth (+ cloud) -> download.
  /// `color` (optional) supplies a separate camera to colorize the cloud; without it the cloud
  /// takes its color from the left image. Blocking (synchronizes the internal stream).
  void process(
    const HostImage & left, const HostImage & right, const StereoParams & params,
    const StereoOutputs & outputs, const ColorProvider & color = nullptr);

  /// Run inference on synthetic input `iterations` times (TRT lazy init / autotuning).
  void warmup(int iterations);

  int modelHeight() const {return model_h_;}
  int modelWidth() const {return model_w_;}
  bool imagenetNormalized() const {return normalize_;}
  const std::string & formatName() const {return format_name_;}
  /// GPU time of the last process() call [ms] (preprocess..download).
  float lastGpuMs() const {return last_gpu_ms_;}

private:
  void loadEngine(const std::string & path);
  void ensureInputBuffers(size_t bytes_per_image);
  void ensureOutputBuffers(int h, int w, int decimation);
  void runModel(int in_h, int in_w);

  LogFn log_;
  std::unique_ptr<nvinfer1::ILogger> trt_logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t ev_start_ = nullptr;
  cudaEvent_t ev_stop_ = nullptr;

  std::string left_name_, right_name_, disp_name_, format_name_;
  bool normalize_ = true;
  bool disp_is_half_ = false;
  int model_h_ = 0;
  int model_w_ = 0;
  int scaled_h_ = 0;
  int scaled_w_ = 0;

  // device buffers
  float * d_left_ = nullptr;
  float * d_right_ = nullptr;
  void * d_model_disp_ = nullptr;
  uint8_t * d_left_u8_ = nullptr;
  uint8_t * d_right_u8_ = nullptr;
  size_t u8_capacity_ = 0;
  float * d_disp_ = nullptr;
  float * d_depth_ = nullptr;
  uint16_t * d_depth_u16_ = nullptr;
  size_t pix_capacity_ = 0;
  cuda::PointXYZRGB * d_cloud_ = nullptr;
  size_t cloud_capacity_ = 0;
  uint8_t * d_color_u8_ = nullptr;
  size_t color_capacity_ = 0;
  int * d_zbuf_ = nullptr;
  size_t zbuf_capacity_ = 0;

  float last_gpu_ms_ = 0.f;
};

}  // namespace ffs_ros2
