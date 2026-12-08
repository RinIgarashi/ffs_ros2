# Preparing the model

English | [日本語](README_ja.md)

How to build the TensorRT engine used by ffs_ros2 from the ONNX published by NVIDIA.
This directory is excluded from the colcon build (`COLCON_IGNORE`). The downloaded ONNX (`onnx/`) and the generated engines (`engines/`) are not tracked by git.

## Model

| Item | Details |
|---|---|
| Model | C-Fast-FoundationStereo ([nvidia/c-fast-foundationstereo](https://huggingface.co/nvidia/c-fast-foundationstereo)) |
| License | [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/) (commercial use allowed) |
| ONNX | `c_fast_foundationstereo_bp2_dynbatch_480x736.onnx` (fixed 480×736 input, default)<br>`c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx` (input resolution can be changed) |

For reproducibility, `download.sh` fetches a pinned Hugging Face revision.

## Steps

```bash
cd <ffs_ros2 directory>/models

# 1. Download the ONNX (you are asked to accept the license)
./download.sh                      # 480x736 version
./download.sh --dynhw              # also fetch the variable-resolution version

# 2. Convert to a TensorRT engine (FP16; takes about 25 min on an RTX 3060 Laptop)
./build_engine.sh onnx/c_fast_foundationstereo_bp2_dynbatch_480x736.onnx
#   -> engines/c_fast_foundationstereo_bp2_dynbatch_480x736_fp16.engine

# For the variable-resolution version, specify the resolution (multiples of 32)
./build_engine.sh onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx --height 480 --width 864

# 3. Launch with the generated engine
ros2 launch ffs_ros2 ffs.launch.py \
  engine_path:=<ffs_ros2 directory>/models/engines/c_fast_foundationstereo_bp2_dynbatch_480x736_fp16.engine
```

- An engine depends on the GPU and the TensorRT version. Build it on the PC that runs it, and rebuild it when the GPU or TensorRT changes.
- The conversion uses the system `trtexec` (`libnvinfer-bin` from apt), so the engine is built with the same TensorRT as the node.
- Input images are downscaled to the engine resolution with the aspect ratio preserved. Both the 848×480 images of the D405 / D435i and the 1280×800 images of the Gemini 305 work as is with the 480×736 version.
