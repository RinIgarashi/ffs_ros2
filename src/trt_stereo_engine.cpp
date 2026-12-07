// TensorRT wrapper for Fast-FoundationStereo engines.
// Engine loading / pre- and post-processing flow follows FFSSingleEngineInference
// (Fast-FoundationStereo cpp/src/ffs_depth_single_tensorrt.cpp, NVIDIA Source Code License,
// see LICENSE.NVIDIA). Extended to support both engine flavours:
//   * single ONNX  (scripts/make_single_onnx.py): left_image/right_image -> disparity,
//                  ImageNet-normalized input, no plugin
//   * plugin ONNX  (scripts/make_plugin_onnx.py): left/right -> disp, raw 0-255 input,
//                  FFSGWCVolume plugin (gwc_volume_plugin.cpp)

#include "ffs_ros2/trt_stereo_engine.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "ffs_gwc_plugin.hpp"

namespace ffs_ros2
{
namespace
{

void check(cudaError_t err, const char * what)
{
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("[ffs_ros2] ") + what + ": " + cudaGetErrorString(err));
  }
}

template<typename T>
void reallocDevice(T *& ptr, size_t bytes, const char * what)
{
  if (ptr) {
    cudaFree(ptr);
    ptr = nullptr;
  }
  check(cudaMalloc(reinterpret_cast<void **>(&ptr), bytes), what);
}

template<typename T>
void freeDevice(T *& ptr)
{
  if (ptr) {
    cudaFree(ptr);
    ptr = nullptr;
  }
}

class TrtLogger : public nvinfer1::ILogger
{
public:
  explicit TrtLogger(TrtStereoEngine::LogFn fn)
  : fn_(std::move(fn)) {}
  void log(Severity severity, const char * msg) noexcept override
  {
    if (severity > Severity::kWARNING) {return;}
    const int sev = severity <= Severity::kERROR ? 0 : 1;
    if (fn_) {
      fn_(sev, std::string("[TRT] ") + msg);
    } else {
      std::cerr << "[TRT] " << msg << std::endl;
    }
  }

private:
  TrtStereoEngine::LogFn fn_;
};

}  // namespace

TrtStereoEngine::TrtStereoEngine(
  const std::string & engine_path, Normalization normalization, LogFn log)
: log_(std::move(log))
{
  trt_logger_ = std::make_unique<TrtLogger>(log_);
  check(cudaStreamCreate(&stream_), "cudaStreamCreate");
  check(cudaEventCreate(&ev_start_), "cudaEventCreate");
  check(cudaEventCreate(&ev_stop_), "cudaEventCreate");

  loadEngine(engine_path);
  if (normalization == Normalization::kImageNet) {
    normalize_ = true;
  } else if (normalization == Normalization::kNone) {
    normalize_ = false;
  }

  const size_t hw = static_cast<size_t>(model_h_) * model_w_;
  reallocDevice(d_left_, 3 * hw * sizeof(float), "alloc left tensor");
  reallocDevice(d_right_, 3 * hw * sizeof(float), "alloc right tensor");
  reallocDevice(d_model_disp_, hw * (disp_is_half_ ? 2 : 4), "alloc disparity tensor");
  context_->setTensorAddress(left_name_.c_str(), d_left_);
  context_->setTensorAddress(right_name_.c_str(), d_right_);
  context_->setTensorAddress(disp_name_.c_str(), d_model_disp_);

  if (log_) {
    log_(
      2, "Loaded " + format_name_ + " engine " + engine_path + " (model " +
      std::to_string(model_w_) + "x" + std::to_string(model_h_) + ", input normalization: " +
      (normalize_ ? "imagenet" : "none") + ", disparity dtype: " + (disp_is_half_ ? "fp16" : "fp32") +
      ")");
  }
}

TrtStereoEngine::~TrtStereoEngine()
{
  if (stream_) {cudaStreamSynchronize(stream_);}
  context_.reset();
  engine_.reset();
  runtime_.reset();
  freeDevice(d_left_);
  freeDevice(d_right_);
  freeDevice(d_model_disp_);
  freeDevice(d_left_u8_);
  freeDevice(d_right_u8_);
  freeDevice(d_disp_);
  freeDevice(d_depth_);
  freeDevice(d_depth_u16_);
  freeDevice(d_cloud_);
  freeDevice(d_color_u8_);
  freeDevice(d_zbuf_);
  if (ev_start_) {cudaEventDestroy(ev_start_);}
  if (ev_stop_) {cudaEventDestroy(ev_stop_);}
  if (stream_) {cudaStreamDestroy(stream_);}
}

void TrtStereoEngine::loadEngine(const std::string & path)
{
  std::ifstream f(path, std::ios::binary);
  if (!f.good()) {
    throw std::runtime_error("[ffs_ros2] Cannot open engine file: " + path);
  }
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

  // Registering the plugin is harmless for plugin-free engines and required before
  // deserializing an engine that contains FFSGWCVolume.
  if (!ffs_depth::registerFFSGWCPlugin()) {
    throw std::runtime_error("[ffs_ros2] Failed to register FFSGWCVolume plugin");
  }
  runtime_.reset(nvinfer1::createInferRuntime(*trt_logger_));
  if (!runtime_) {throw std::runtime_error("[ffs_ros2] createInferRuntime failed");}
  engine_.reset(runtime_->deserializeCudaEngine(buf.data(), buf.size()));
  if (!engine_) {
    throw std::runtime_error(
            "[ffs_ros2] Failed to deserialize " + path +
            " (engine must be built with the same TensorRT version / GPU; rebuild it on this machine)");
  }
  context_.reset(engine_->createExecutionContext());
  if (!context_) {throw std::runtime_error("[ffs_ros2] createExecutionContext failed");}

  std::vector<std::string> inputs, outputs;
  for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
    const char * name = engine_->getIOTensorName(i);
    (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? inputs : outputs)
    .emplace_back(name);
  }
  auto has = [](const std::vector<std::string> & v, const char * n) {
      return std::find(v.begin(), v.end(), n) != v.end();
    };

  if (has(inputs, "left_image") && has(inputs, "right_image") && has(outputs, "disparity")) {
    left_name_ = "left_image";
    right_name_ = "right_image";
    disp_name_ = "disparity";
    normalize_ = true;
    format_name_ = "single-onnx";
  } else if (has(inputs, "left") && has(inputs, "right") && has(outputs, "disp")) {
    left_name_ = "left";
    right_name_ = "right";
    disp_name_ = "disp";
    normalize_ = false;
    format_name_ = "plugin-onnx";
  } else if (inputs.size() == 2 && outputs.size() == 1) {
    left_name_ = inputs[0];
    right_name_ = inputs[1];
    disp_name_ = outputs[0];
    normalize_ = true;
    format_name_ = "generic";
    if (log_) {
      log_(
        1, "Unknown engine I/O names; assuming inputs (" + left_name_ + ", " + right_name_ +
        ") -> " + disp_name_ + " with ImageNet normalization (override with input_normalization)");
    }
  } else {
    throw std::runtime_error("[ffs_ros2] Engine must have 2 inputs (left, right) and 1 output (disparity)");
  }

  for (const auto & n : {left_name_, right_name_}) {
    if (engine_->getTensorDataType(n.c_str()) != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error("[ffs_ros2] Input tensor '" + n + "' must be float32");
    }
  }
  const auto dims = engine_->getTensorShape(left_name_.c_str());
  if (dims.nbDims != 4 || dims.d[0] != 1 || dims.d[1] != 3 || dims.d[2] <= 0 || dims.d[3] <= 0) {
    throw std::runtime_error(
            "[ffs_ros2] Input tensor must have a static shape [1,3,H,W]. For ONNX models with "
            "dynamic dimensions, build the engine with models/build_engine.sh (fixes the shape)");
  }
  model_h_ = static_cast<int>(dims.d[2]);
  model_w_ = static_cast<int>(dims.d[3]);
  const auto out_dims = engine_->getTensorShape(disp_name_.c_str());
  int64_t out_count = 1;
  for (int i = 0; i < out_dims.nbDims; ++i) {out_count *= out_dims.d[i];}
  if (out_count != static_cast<int64_t>(model_h_) * model_w_) {
    throw std::runtime_error("[ffs_ros2] Disparity output must have H x W elements");
  }

  const auto dt = engine_->getTensorDataType(disp_name_.c_str());
  if (dt == nvinfer1::DataType::kHALF) {
    disp_is_half_ = true;
  } else if (dt != nvinfer1::DataType::kFLOAT) {
    throw std::runtime_error("[ffs_ros2] Disparity output must be float32 or float16");
  }
}

void TrtStereoEngine::ensureInputBuffers(size_t bytes)
{
  if (bytes <= u8_capacity_) {return;}
  reallocDevice(d_left_u8_, bytes, "alloc left image");
  reallocDevice(d_right_u8_, bytes, "alloc right image");
  u8_capacity_ = bytes;
}

void TrtStereoEngine::ensureOutputBuffers(int h, int w, int decimation)
{
  const size_t pix = static_cast<size_t>(h) * w;
  if (pix > pix_capacity_) {
    reallocDevice(d_disp_, pix * sizeof(float), "alloc disparity");
    reallocDevice(d_depth_, pix * sizeof(float), "alloc depth");
    reallocDevice(d_depth_u16_, pix * sizeof(uint16_t), "alloc depth u16");
    pix_capacity_ = pix;
  }
  const int dec = std::max(1, decimation);
  const size_t npts = static_cast<size_t>((h + dec - 1) / dec) * ((w + dec - 1) / dec);
  if (npts > cloud_capacity_) {
    reallocDevice(d_cloud_, npts * sizeof(cuda::PointXYZRGB), "alloc cloud");
    cloud_capacity_ = npts;
  }
}

void TrtStereoEngine::runModel(int in_h, int in_w)
{
  // Uniform (aspect-preserving) scaling into the model canvas, as in the official runtime.
  if (in_h == model_h_ && in_w == model_w_) {
    scaled_h_ = model_h_;
    scaled_w_ = model_w_;
  } else {
    const float s = std::min(
      static_cast<float>(model_w_) / in_w, static_cast<float>(model_h_) / in_h);
    scaled_w_ = std::clamp(static_cast<int>(std::lround(in_w * s)), 1, model_w_);
    scaled_h_ = std::clamp(static_cast<int>(std::lround(in_h * s)), 1, model_h_);
  }
}

void TrtStereoEngine::process(
  const HostImage & left, const HostImage & right, const StereoParams & p,
  const StereoOutputs & out, const ColorProvider & color_provider)
{
  const auto & ll = left.layout;
  const auto & rl = right.layout;
  if (!left.data || !right.data) {throw std::invalid_argument("[ffs_ros2] null image");}
  if (ll.height != rl.height || ll.width != rl.width || ll.channels != rl.channels) {
    throw std::invalid_argument("[ffs_ros2] left/right image size or channel mismatch");
  }
  const int H = ll.height;
  const int W = ll.width;
  const size_t row = static_cast<size_t>(W) * ll.channels;
  ensureInputBuffers(row * H);
  ensureOutputBuffers(H, W, p.cloud_decimation);
  runModel(H, W);

  check(cudaEventRecord(ev_start_, stream_), "cudaEventRecord");
  check(
    cudaMemcpy2DAsync(
      d_left_u8_, row, left.data, ll.step, row, H, cudaMemcpyHostToDevice, stream_),
    "upload left");
  check(
    cudaMemcpy2DAsync(
      d_right_u8_, row, right.data, rl.step, row, H, cudaMemcpyHostToDevice, stream_),
    "upload right");

  cuda::ImageLayout dev = ll;
  dev.step = static_cast<int>(row);
  cuda::ImageLayout dev_r = rl;
  dev_r.step = static_cast<int>(row);
  cuda::launchPreprocess(
    d_left_u8_, dev, d_left_, scaled_h_, scaled_w_, model_h_, model_w_, normalize_, stream_);
  cuda::launchPreprocess(
    d_right_u8_, dev_r, d_right_, scaled_h_, scaled_w_, model_h_, model_w_, normalize_, stream_);

  if (!context_->enqueueV3(stream_)) {
    throw std::runtime_error("[ffs_ros2] TensorRT enqueueV3 failed");
  }

  const float disp_scale = static_cast<float>(W) / scaled_w_;
  cuda::launchPostprocessDisparity(
    d_model_disp_, disp_is_half_, model_w_, scaled_h_, scaled_w_, d_disp_, H, W, disp_scale,
    stream_);
  cuda::launchDispToDepth(
    d_disp_, d_depth_, H, W, p.fx, p.baseline, p.min_depth, p.max_depth, p.remove_invisible,
    stream_);

  const size_t pix = static_cast<size_t>(H) * W;
  if (out.depth_f32) {
    check(
      cudaMemcpyAsync(out.depth_f32, d_depth_, pix * sizeof(float), cudaMemcpyDeviceToHost, stream_),
      "download depth");
  }
  if (out.depth_u16) {
    cuda::launchDepthToU16(d_depth_, d_depth_u16_, static_cast<int>(pix), stream_);
    check(
      cudaMemcpyAsync(
        out.depth_u16, d_depth_u16_, pix * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_),
      "download depth u16");
  }
  if (out.cloud) {
    const int dec = std::max(1, p.cloud_decimation);
    const size_t npts = static_cast<size_t>((H + dec - 1) / dec) * ((W + dec - 1) / dec);
    const ColorInput * color = nullptr;
    if (color_provider) {
      // Pick the color image only after inference (~100 ms): a color frame that arrives later
      // than the stereo pair (larger image, separate sensor) is then already available.
      check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
      color = color_provider();
    }
    cuda::ColorProjection proj;
    const bool use_color = color && color->image.data;
    if (use_color) {
      const auto & cl = color->image.layout;
      const size_t crow = static_cast<size_t>(cl.width) * cl.channels;
      if (crow * cl.height > color_capacity_) {
        reallocDevice(d_color_u8_, crow * cl.height, "alloc color image");
        color_capacity_ = crow * cl.height;
      }
      check(
        cudaMemcpy2DAsync(
          d_color_u8_, crow, color->image.data, cl.step, crow, cl.height, cudaMemcpyHostToDevice,
          stream_),
        "upload color image");
      proj.image = d_color_u8_;
      proj.layout = cl;
      proj.layout.step = static_cast<int>(crow);
      proj.camera = color->camera;
      // Spacing of neighbouring cloud points in the color image: each point covers half of it
      // around its projection so that a surface leaves no holes for the background to show.
      const float px_per_point = color->camera.fx * dec / std::max(p.fx, 1e-3f);
      proj.splat_radius = static_cast<int>(px_per_point / 2.f);
      const size_t cells = static_cast<size_t>(cl.width) * cl.height;
      if (cells > zbuf_capacity_) {
        reallocDevice(d_zbuf_, cells * sizeof(int), "alloc z-buffer");
        zbuf_capacity_ = cells;
      }
      proj.zbuf = d_zbuf_;
    }
    cuda::launchDepthToPointCloud(
      d_depth_, H, W, d_left_u8_, dev, p.fx, p.fy, p.cx, p.cy, p.cloud_rotation, dec,
      use_color ? &proj : nullptr, d_cloud_, stream_);
    check(
      cudaMemcpyAsync(
        out.cloud, d_cloud_, npts * sizeof(cuda::PointXYZRGB), cudaMemcpyDeviceToHost, stream_),
      "download cloud");
  }
  check(cudaEventRecord(ev_stop_, stream_), "cudaEventRecord");
  check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
  check(cudaGetLastError(), "kernel launch");
  cudaEventElapsedTime(&last_gpu_ms_, ev_start_, ev_stop_);
}

void TrtStereoEngine::warmup(int iterations)
{
  std::vector<uint8_t> img(static_cast<size_t>(model_h_) * model_w_ * 3, 128);
  HostImage h;
  h.data = img.data();
  h.layout.height = model_h_;
  h.layout.width = model_w_;
  h.layout.step = model_w_ * 3;
  h.layout.channels = 3;
  StereoParams p;
  p.fx = p.fy = 500.f;
  p.cx = model_w_ / 2.f;
  p.cy = model_h_ / 2.f;
  p.baseline = 0.05f;
  for (int i = 0; i < iterations; ++i) {
    process(h, h, p, StereoOutputs{});
  }
}

}  // namespace ffs_ros2
