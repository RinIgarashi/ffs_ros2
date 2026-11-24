// Fast-FoundationStereo ROS 2 node (sensor agnostic).
#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "ffs_ros2/stereo_rectifier.hpp"
#include "ffs_ros2/trt_stereo_engine.hpp"

namespace ffs_ros2
{

class FfsStereoNode : public rclcpp::Node
{
public:
  explicit FfsStereoNode(const rclcpp::NodeOptions & options);
  ~FfsStereoNode() override;

private:
  using Image = sensor_msgs::msg::Image;
  using CameraInfo = sensor_msgs::msg::CameraInfo;
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

  struct Frame
  {
    Image::ConstSharedPtr left;
    Image::ConstSharedPtr right;
  };

  enum class BaselineSource { kAuto, kCameraInfo, kTf, kParam };

  void declareParameters();
  void onStereo(const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right);
  void workerLoop();
  void processFrame(const Frame & frame);
  std::optional<StereoRectifier::Extrinsics> lookupExtrinsics(
    const std::string & left_frame, const std::string & right_frame);
  std::optional<double> resolveBaseline(
    const CameraInfo & left, const CameraInfo & right, const StereoRectifier::Model & model);

  // parameters
  std::string engine_path_;
  std::string depth_encoding_;
  std::string frame_id_override_;
  double min_depth_ = 0.0;
  double max_depth_ = 0.0;
  bool remove_invisible_ = true;
  bool publish_cloud_ = true;
  int cloud_decimation_ = 1;
  BaselineSource baseline_source_ = BaselineSource::kAuto;
  double baseline_fallback_ = 0.0;
  double stats_period_ = 5.0;

  std::unique_ptr<TrtStereoEngine> engine_;
  std::unique_ptr<StereoRectifier> rectifier_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  // ROS interfaces
  message_filters::Subscriber<Image> left_sub_;
  message_filters::Subscriber<Image> right_sub_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Subscription<CameraInfo>::SharedPtr left_info_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr right_info_sub_;
  rclcpp::Publisher<Image>::SharedPtr depth_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr depth_info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;

  // shared state
  std::mutex info_mutex_;
  CameraInfo::ConstSharedPtr left_info_;
  CameraInfo::ConstSharedPtr right_info_;

  std::mutex frame_mutex_;
  std::condition_variable frame_cv_;
  std::optional<Frame> pending_;
  std::atomic<bool> running_{true};
  std::thread worker_;

  // worker-only state
  cv::Mat rect_left_, rect_right_;
  std::string baseline_origin_;
  double baseline_ = 0.0;
  std::optional<double> tf_baseline_;
  std::optional<StereoRectifier::Extrinsics> extrinsics_;
  rclcpp::Time last_tf_try_{0, 0, RCL_ROS_TIME};
  std::string last_warning_;

  // statistics
  uint64_t received_ = 0;
  uint64_t dropped_ = 0;
  uint64_t processed_ = 0;
  double sum_latency_ms_ = 0.0;
  double sum_gpu_ms_ = 0.0;
  rclcpp::Time stats_start_;
};

}  // namespace ffs_ros2
