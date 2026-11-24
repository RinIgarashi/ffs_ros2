cmake_minimum_required(VERSION 3.18)

# CUDA architectures must be known before enabling the CUDA language.
# Default: RTX 30xx (sm_86). Override e.g. -DCMAKE_CUDA_ARCHITECTURES="86;89".
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()
if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()

project(ffs_ros2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d)
find_package(CUDAToolkit REQUIRED)

# ---- TensorRT (apt: libnvinfer-dev installs into /usr/{lib,include}/x86_64-linux-gnu) ----
set(TENSORRT_ROOT "" CACHE PATH "TensorRT installation prefix (optional)")
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT} /usr/local/tensorrt ${CUDAToolkit_TARGET_DIR}
  PATH_SUFFIXES include include/x86_64-linux-gnu)
find_library(NVINFER_LIB nvinfer
  HINTS ${TENSORRT_ROOT} /usr/local/tensorrt ${CUDAToolkit_TARGET_DIR}
  PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu)
if(NOT TENSORRT_INCLUDE_DIR OR NOT NVINFER_LIB)
  message(FATAL_ERROR "TensorRT not found. Install libnvinfer-dev or set -DTENSORRT_ROOT=...")
endif()
file(STRINGS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" _trt_ver REGEX "#define TRT_(MAJOR|MINOR|PATCH)_ENTERPRISE")
if(NOT _trt_ver)
  file(STRINGS "${TENSORRT_INCLUDE_DIR}/NvInferVersion.h" _trt_ver REGEX "#define NV_TENSORRT_(MAJOR|MINOR|PATCH) ")
endif()
message(STATUS "TensorRT: ${NVINFER_LIB} (${_trt_ver})")

# ---- core library: TensorRT engine wrapper, CUDA kernels, GWC plugin, rectifier ----
add_library(ffs_core SHARED
  src/trt_stereo_engine.cpp
  src/stereo_rectifier.cpp
  src/kernels.cu
  src/gwc_kernels.cu
  src/gwc_volume_plugin.cpp
)
target_include_directories(ffs_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${TENSORRT_INCLUDE_DIR}
  PRIVATE src)
target_link_libraries(ffs_core PUBLIC ${NVINFER_LIB} CUDA::cudart ${OpenCV_LIBS})
ament_target_dependencies(ffs_core PUBLIC sensor_msgs)
# The vendored plugin implements the (deprecated in TRT 10) IPluginV2DynamicExt API.
set_source_files_properties(src/gwc_volume_plugin.cpp src/trt_stereo_engine.cpp
  PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations;-Wno-unused-parameter")
target_compile_options(ffs_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>)

# ---- ROS 2 component + standalone executable ----
add_library(ffs_node_component SHARED src/ffs_node.cpp)
target_link_libraries(ffs_node_component ffs_core)
ament_target_dependencies(ffs_node_component
  rclcpp rclcpp_components sensor_msgs geometry_msgs message_filters tf2 tf2_ros)
rclcpp_components_register_node(ffs_node_component
  PLUGIN "ffs_ros2::FfsStereoNode"
  EXECUTABLE ffs_node)

install(TARGETS ffs_core ffs_node_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  set(ament_cmake_uncrustify_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_export_include_directories(include)
ament_export_libraries(ffs_core)
ament_package()
