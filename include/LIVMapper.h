/* 
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#ifndef LIV_MAPPER_H
#define LIV_MAPPER_H

#include "IMU_Processing.h"
#include "vio.h"
#include "preprocess.h"
#if __has_include(<cv_bridge/cv_bridge.hpp>)
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <image_transport/image_transport.hpp>
#include <functional>
#include <atomic>
#include <thread>
#include <cstdint>
#include <fstream>
#include <chrono>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <vikit/camera_loader.h>

class LIVMapper
{
public:
  LIVMapper(rclcpp::Node::SharedPtr &node, std::string node_name,
            const rclcpp::NodeOptions& node_options = rclcpp::NodeOptions());
  ~LIVMapper();
  void initializeSubscribersAndPublishers(rclcpp::Node::SharedPtr &nh, image_transport::ImageTransport &it_);
  // 仅创建输出发布器（拆分 VIO 节点使用）；不创建雷达/IMU/图像订阅和传播定时器。
  void initializePublishers(rclcpp::Node::SharedPtr &nh, image_transport::ImageTransport &it_);
  void initializeSensorSubscriptions();
  void initializeComponents(rclcpp::Node::SharedPtr &node);
  void initializeFiles();
  void run(rclcpp::Node::SharedPtr &node);
  void gravityAlignment();
  void handleFirstFrame();
  void stateEstimationAndMapping();
  void handleVIO();
  void handleLIO();
  void savePCD();
  void processImu();
  
  bool sync_packages(LidarMeasureGroup &meas);
  void prop_imu_once(StatesGroup &imu_prop_state, const double dt, V3D acc_avr, V3D angvel_avr);
  void imu_prop_callback();
  void transformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud, PointCloudXYZI::Ptr &trans_cloud);
  void pointBodyToWorld(const PointType &pi, PointType &po);
  void RGBpointBodyLidarToIMU(PointType const *const pi, PointType *const po);
  void RGBpointBodyToWorld(PointType const *const pi, PointType *const po);
  void standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg);
  void livox_pcl_cbk(const livox_custom_msg::CustomMsg::ConstSharedPtr &msg_in);
#if defined(USE_LIVOX_ROS_DRIVER2) && defined(USE_LIVOX_INTERFACES)
  void livox_interfaces_pcl_cbk(const livox_interfaces::msg::CustomMsg::ConstSharedPtr &msg_in);
#endif
  void imu_cbk(const sensor_msgs::msg::Imu::ConstSharedPtr &msg_in);
  void img_cbk(const sensor_msgs::msg::Image::ConstSharedPtr &msg_in);
  // Split LIO: VIO forwards only the image stamp after applying the same
  // offset. This preserves LIVO cut scheduling without a second image stream.
  void imageTimeCbk(const std_msgs::msg::Float64::ConstSharedPtr &msg_in);
  void publish_img_rgb(const image_transport::Publisher &pubImage, VIOManagerPtr vio_manager);
  void publish_frame_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudFullRes, VIOManagerPtr vio_manager);
  void publish_visual_sub_map(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubSubVisualMap);
  void publish_effect_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudEffect, const std::vector<PointToPlane> &ptpl_list);
  void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr &pmavros_pose_publisherubOdomAftMapped);
  void publish_mavros(const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &mavros_pose_publisher);
  void publish_path(const rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr &pubPath);
  void readParameters(rclcpp::Node::SharedPtr &node);

  // 拆分/组合适配钩子：在 LIO 地图更新、状态与点方差就绪后调用。
  // 默认空实现，不改变原单体行为；回调不得修改状态或长期阻塞 LIO 线程。
  std::function<void(LIVMapper &)> lio_update_hook;
  // Split LIO has vio_update_en=false, so handleVIO() is skipped even though
  // processImu() has already propagated _state to the image cut time. This
  // read-only observation hook runs after that propagation and before the
  // no-op VIO branch returns. Default empty preserves native behavior.
  std::function<void(LIVMapper &)> image_state_hook;
  // Default empty: native processFrame runs locally. In parity mode the split
  // LIO uses this boundary for a synchronous VIO request/response.
  std::function<void(LIVMapper &)> vio_process_hook;
  void parityTrace(const char *stage, const char *result = nullptr);
  void parityInputTrace(const char *stage, const char *topic, double stamp,
                        size_t bytes, const std::string &content_sha256,
                        uint64_t bag_index = 0, int64_t bag_timestamp_ns = -1);
  bool parityDirectPump();
  void parityDirectFinish(const std::string &status, const std::string &reason);
  std::string parity_trace_path_;
  std::ofstream parity_trace_stream_;
  uint64_t parity_sequence_{0};
  uint64_t parity_input_sequence_{0};
  double parity_guard_head_gap_{-1.0}, parity_guard_tail_gap_{-1.0};
  double parity_guard_lidar_gap_{-1.0};
  bool parity_odom_lidar_published_{false};
  std::string parity_last_odom_lidar_sha256_;
  bool parity_trace_enabled_{false};
  std::vector<int64_t> parity_visual_trace_sequences_;
  std::string parity_visual_selection_sha_;
  bool parity_native_image_input_{false};
  bool parity_preload_enabled_{false};
  int parity_preload_lidar_{0};
  int parity_preload_imu_{0};
  int parity_preload_image_{0};
  std::atomic<int> parity_recv_lidar_{0};
  std::atomic<int> parity_recv_imu_{0};
  std::atomic<int> parity_recv_image_{0};
  std::string parity_direct_bag_;
  std::string parity_direct_done_path_;
  std::string parity_runtime_elf_path_;
  double parity_direct_start_{0.0};
  double parity_direct_window_{0.0};
  double parity_direct_stall_timeout_{120.0};
  uint64_t parity_direct_bag_origin_ns_{0};
  uint64_t parity_direct_end_ns_{0};
  uint64_t parity_direct_next_index_{0};
  uint64_t parity_direct_accepted_{0};
  uint64_t parity_direct_last_queue_size_{0};
  uint64_t parity_direct_unchanged_syncs_{0};
  bool parity_direct_enabled_{false};
  bool parity_vio_client_{false};
  bool parity_direct_preload_all_{false};
  bool parity_direct_initialized_{false};
  bool parity_direct_eof_{false};
  bool parity_direct_finished_{false};
  std::shared_ptr<void> parity_direct_reader_;
  std::shared_ptr<void> parity_direct_pending_;
  std::chrono::steady_clock::time_point parity_direct_wait_since_;
  std::thread parity_watchdog_thread_;
  std::atomic<bool> parity_watchdog_stop_{true};
  std::atomic<int64_t> parity_watch_heartbeat_ns_{0};
  std::atomic<uint64_t> parity_watch_sequence_{0};
  std::atomic<uint64_t> parity_watch_bag_index_{0};
  void startParityWatchdog();
  void stopParityWatchdog();
  template <typename T> void set_posestamp(T &out);
  template <typename T> void pointBodyToWorld(const Eigen::Matrix<T, 3, 1> &pi, Eigen::Matrix<T, 3, 1> &po);
  template <typename T> Eigen::Matrix<T, 3, 1> pointBodyToWorld(const Eigen::Matrix<T, 3, 1> &pi);
  cv::Mat getImageFromMsg(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg);

  std::mutex mtx_buffer, mtx_buffer_imu_prop;
  std::condition_variable sig_buffer;

  SLAM_MODE slam_mode_;
  std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> voxel_map;
  
  string root_dir;
  string lid_topic, imu_topic, seq_name, img_topic;
  V3D extT;
  M3D extR;

  int feats_down_size = 0, max_iterations = 0;

  double res_mean_last = 0.05;
  double gyr_cov = 0, acc_cov = 0, inv_expo_cov = 0;
  double blind_rgb_points = 0.0;
  /// 点云着色 ROI：只对投影落在图像中心 color_crop_ratio×宽高窗口内的点染色，
  /// 窗口外的点丢弃。1.0 = 全幅（原行为）；0.5 = 中心 1/2 宽高（=1/4 面积，
  /// 相当于 1280x1024 中的 640x512）。跟踪仍用全幅图像，只是染色收敛到中心。
  double color_crop_ratio = 1.0;
  double last_timestamp_lidar = -1.0, last_timestamp_imu = -1.0, last_timestamp_img = -1.0;
  double filter_size_surf_min = 0;
  double filter_size_pcd = 0;
  double _first_lidar_time = 0.0;
  double match_time = 0, solve_time = 0, solve_const_H_time = 0;

  bool lidar_map_inited = false, pcd_save_en = false, img_save_en = false, pub_effect_point_en = false, pose_output_en = false, ros_driver_fix_en = false, hilti_en = false;
  int img_save_interval = 1, pcd_save_interval = -1, pcd_save_type = 0;
  /// 视觉稀疏地图滚动窗口（秒）。<=0 关闭（官方行为：地图点永久保留）。
  /// 每个 VisualPoint 都持有建点那一帧的整幅图像金字塔（1600x1200 约 7.6 MB），
  /// 旧点不删则旧金字塔一直存活，内存随序列线性增长（实测约 50 MB/s）。
  double visual_map_window_sec = 0.0;

  /// 坏帧护栏（对齐 Super-LIO Guard 判据）：数据断档（雷达帧头间隔过大）或
  /// IMU 欠载（包窗口首/尾 IMU 缺口过大）的包不参与 EKF 观测与建图，只让
  /// IMU 预传播推进，避免 scan-to-map 错误跳变污染状态与地图（实测坏帧
  /// 配准一次跳 1~3.7 m 且不可恢复）。
  bool guard_en_ = true;
  double guard_frame_gap_max_ = 0.2;   // 雷达帧头间隔上限（s）
  double guard_imu_cover_max_ = 0.03;  // 包窗口首/尾 IMU 缺口上限（s）
  int guard_max_consecutive_ = 9;      // 连续跳过安全阀：强制放行一帧防纯 IMU 漂移
  double guard_cur_lidar_hdr_ = -1.0;  // 本包包含的最近雷达帧头时间（sync_packages 内更新）
  double guard_prev_lidar_hdr_ = -1.0; // 上一个 LIO 包的最近雷达帧头时间
  int guard_consec_skip_ = 0;
  long guard_skip_total_ = 0;
  long guard_frame_num_ = 0;
  int guard_batch_count_ = 0;
  double guard_batch_first_hdr_ = -1.0;
  double guard_batch_prev_hdr_ = -1.0;
  double guard_batch_inner_max_gap_ = 0.0;

  int pub_scan_num = 1;

  StatesGroup imu_propagate, latest_ekf_state;

  bool new_imu = false, state_update_flg = false, imu_prop_enable = true, ekf_finish_once = false;
  deque<sensor_msgs::msg::Imu> prop_imu_buffer;
  sensor_msgs::msg::Imu newest_imu;
  double latest_ekf_time;
  nav_msgs::msg::Odometry imu_prop_odom;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubImuPropOdom;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pubImuPropMeta;
  uint64_t imu_posterior_seq_{0};
  double imu_time_offset = 0.0;
  double lidar_time_offset = 0.0;

  bool gravity_align_en = false, gravity_align_finished = false;

  bool sync_jump_flag = false;

  bool lidar_pushed = false, imu_en, gravity_est_en, flg_reset = false, ba_bg_est_en = true;
  bool dense_map_en = false;
  // false 时保留图像参与 LIO 切包与时间同步，但不执行 VIO 光度更新（LIO 拆分节点）。
  bool vio_update_en = true;
  int img_en = 1, imu_int_frame = 3;
  bool normal_en = true;
  bool exposure_estimate_en = false;
  double exposure_time_init = 0.0;
  bool inverse_composition_en = false;
  bool raycast_en = false;
  int lidar_en = 1;
  bool is_first_frame = false;
  int grid_size, patch_size, grid_n_width, grid_n_height, patch_pyrimid_level;
  int outlier_threshold;
  double plot_time;
  int frame_cnt;
  bool undistort_en = true;
  std::vector<double> cam_dist_coeffs;
  double img_time_offset = 0.0;
  bool rolling_shutter_enable = false;
  double rs_tr_readout = 0.0;
  double rs_anchor_factor = 0.5;
  bool rs_debug_print = false;

  // online td estimator
  bool td_estimate_enable = false;
  double td_step_alpha = 0.1;
  double td_step_cap = 0.0005;
  double td_lambda = 100.0;
  double td_min_jac_sq = 1.0;

  // bracketing IMU samples around img_capture_time, captured during sync_packages
  // drainage so they survive measures.clear() before handleVIO runs.
  sensor_msgs::msg::Imu rs_imu_prev;
  sensor_msgs::msg::Imu rs_imu_next;
  double rs_imu_prev_t = -1.0;
  double rs_imu_next_t = -1.0;
  deque<PointCloudXYZI::Ptr> lid_raw_data_buffer;
  deque<double> lid_header_time_buffer;
  deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;
  deque<cv::Mat> img_buffer;
  deque<double> img_time_buffer;
  vector<pointWithVar> _pv_list;
  vector<double> extrinT;
  vector<double> extrinR;
  vector<double> cameraextrinT;
  vector<double> cameraextrinR;
  int IMG_POINT_COV;

  PointCloudXYZI::Ptr visual_sub_map;
  PointCloudXYZI::Ptr feats_undistort;
  PointCloudXYZI::Ptr feats_down_body;
  PointCloudXYZI::Ptr feats_down_world;
  PointCloudXYZI::Ptr pcl_w_wait_pub;
  PointCloudXYZI::Ptr pcl_wait_pub;
  PointCloudXYZRGB::Ptr pcl_wait_save;
  PointCloudXYZI::Ptr pcl_wait_save_intensity;

  ofstream fout_pre, fout_out, fout_visual_pos, fout_lidar_pos, fout_points;

  pcl::VoxelGrid<PointType> downSizeFilterSurf;

  V3D euler_cur;

  LidarMeasureGroup LidarMeasures;
  StatesGroup _state;
  StatesGroup  state_propagat;

  nav_msgs::msg::Path path;
  nav_msgs::msg::Odometry odomAftMapped;
  geometry_msgs::msg::Quaternion geoQuat;
  geometry_msgs::msg::PoseStamped msg_body_pose;

  PreprocessPtr p_pre;
  ImuProcessPtr p_imu;
  VoxelMapManagerPtr voxelmap_manager;
  VIOManagerPtr vio_manager;

  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr plane_pub;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr voxel_pub;
  std::shared_ptr<rclcpp::SubscriptionBase> sub_pcl;
#if defined(USE_LIVOX_ROS_DRIVER2) && defined(USE_LIVOX_INTERFACES)
  std::shared_ptr<rclcpp::SubscriptionBase> sub_pcl_livox_interfaces;
#endif
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_image_time;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudFullRes;
  // 体系(LiDAR 系)去畸变点云：供外部着色节点（方案 A/B）做逐点运动补偿
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudBody;
  // LiDAR 位姿（FL2 原生 _state 是 IMU 位姿，这里额外给出同刻的 LiDAR 位姿）
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMappedLidar;
  // 视觉-惯性(VIO)光度更新之后的同刻 LiDAR 位姿，即官方染色实际使用的最终位姿
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomVioLidar;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pubNormal;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubSubVisualMap;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudEffect;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudMap;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubOdomAftMapped;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr pubPath;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudDyn;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudDynRmed;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pubLaserCloudDynDbg;
  image_transport::Publisher pubImage;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr mavros_pose_publisher;
  rclcpp::TimerBase::SharedPtr imu_prop_timer;
  rclcpp::Node::SharedPtr node;

  int frame_num = 0;
  double aver_time_consu = 0;
  double aver_time_icp = 0;
  double aver_time_map_inre = 0;
  bool colmap_output_en = false;
};
#endif