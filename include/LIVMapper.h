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
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/path.hpp>
#include <vikit/camera_loader.h>
#include "offline_color_map.h"

class LIVMapper
{
public:
  struct LidarPoseSample
  {
    double t = -1.0;
    M3D R = M3D::Identity();
    V3D p = V3D::Zero();
  };

  LIVMapper(rclcpp::Node::SharedPtr &node, std::string node_name);
  ~LIVMapper();
  void initializeSubscribersAndPublishers(rclcpp::Node::SharedPtr &nh, image_transport::ImageTransport &it_);
  void initializeComponents(rclcpp::Node::SharedPtr &node);
  void initializeFiles();
  int run(rclcpp::Node::SharedPtr &node);
  void gravityAlignment();
  void handleFirstFrame();
  void stateEstimationAndMapping();
  void handleVIO();
  void handleLIO();
  void savePCD();
  void runOfflineRecolor();
  void processImu();
  
  bool sync_packages(LidarMeasureGroup &meas);
  bool prepareLivoLioMeasure(LidarMeasureGroup &meas);
  bool prepareLivoVioMeasure(LidarMeasureGroup &meas);
  bool prepareLivoVioOnlyMeasure(LidarMeasureGroup &meas, double img_t);
  void prop_imu_once(StatesGroup &imu_prop_state, const double dt, V3D acc_avr, V3D angvel_avr);
  bool interpolateLioColorPose(double t, M3D &Rwi, V3D &Pwi) const;
  bool selectColorImageByOffset(double base_t, cv::Mat &selected, double &selected_t,
                                double *selected_raw_t = nullptr);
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
  void publish_img_rgb(const image_transport::Publisher &pubImage, VIOManagerPtr vio_manager);
  void publish_frame_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudFullRes, VIOManagerPtr vio_manager);
  void publish_visual_sub_map(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubSubVisualMap);
  void publish_effect_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudEffect, const std::vector<PointToPlane> &ptpl_list);
  void publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr &pmavros_pose_publisherubOdomAftMapped);
  void publish_mavros(const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &mavros_pose_publisher);
  void publish_path(const rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr &pubPath);
  void readParameters(rclcpp::Node::SharedPtr &node);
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
  double guard_cur_lidar_hdr_ = -1.0;  // 当前雷达输入帧头时间（sync_packages 内更新）
  double guard_cur_lidar_gap_ = 0.0;   // 本包对应的真实雷达输入帧头间隔；同扫描后续分段为 0
  double guard_imu_head_gap_ = 1e9;    // 本包窗口首部 IMU 覆盖缺口
  double guard_imu_tail_gap_ = 1e9;    // 本包窗口尾部 IMU 覆盖缺口
  double guard_win_beg_ = -1.0;        // 本包传播窗口起点（诊断）
  int guard_consec_skip_ = 0;
  long guard_skip_total_ = 0;
  long guard_frame_num_ = 0;

  // LIO 与 VIO 解耦：每个雷达扫描都按顺序推进，图像只是可选的后续观测。
  double vio_max_frame_gap_ = 0.2;     // 相邻视觉帧允许的最大间隔（s），<=0 关闭
  bool vio_pending_ = false;
  bool vio_isolated_ = false;
  cv::Mat vio_pending_img_;
  double vio_pending_time_ = -1.0;
  double vio_pending_img_time_ = -1.0;
  double vio_pending_img_raw_time_ = -1.0;
  double vio_gap_anchor_time_ = -1.0;
  long lio_executed_total_ = 0;
  long vio_accepted_total_ = 0;
  long vio_timeout_dropped_ = 0;
  long vio_expired_dropped_ = 0;
  long vio_guard_blocked_ = 0;

  // 当前雷达扫描的未消费部分。cur_scan_cloud_ 保留驱动输出的扫描内相对时间，
  // 构造每个 LIO 包时再换算成相对于上一次传播终点的 curvature。
  bool scan_active_ = false;
  PointCloudXYZI::Ptr cur_scan_cloud_;
  double cur_scan_header_ = -1.0;
  double cur_scan_end_ = -1.0;
  size_t cur_scan_next_ = 0;
  double cur_scan_real_gap_ = 0.0;
  double last_consumed_imu_t_ = -1.0;
  double last_real_lidar_header_ = -1.0;
  bool cur_scan_first_segment_ = false;
  // 整帧 PointCloud2 扫描到达时，同时间戳图像可能晚几毫秒进入缓冲；记录等待起点
  // （steady_clock 秒），超时后不再等待直接按无图处理。
  double scan_wait_img_wall_ = -1.0;

  int pub_scan_num = 1;
  // Keep every queued world point in the RGB save cloud. Points without a valid
  // image observation are stored as black instead of being silently dropped.
  bool keep_uncolored_points = true;
  // Livox reflectivity/intensity is carried by pcl_wait_pub. Weak returns are
  // usually ground multipath / dust; below this value they are kept as black
  // geometry but never sampled from the image. <=0 disables the gate.
  double min_color_intensity = 0.0;
  // Optional upper reflectivity gate. >0 rejects I>=max_color_intensity for
  // image sampling. Geometry is always retained; <=0 disables the upper gate.
  double max_color_intensity = 0.0;
  // Diagnostic only: dump one raw intensity per saved RGB point, in identical
  // order, so threshold A/B variants can be regenerated without another replay.
  bool save_color_intensity = false;
  std::vector<float> color_intensity_save_;
  // rgb: project image colour. depth: colour by camera-frame z (diagnostic).
  // intensity: colour by reflectivity (diagnostic). Geometry is never removed.
  std::string color_mode = "rgb";
  double depth_color_min = 1.0;
  double depth_color_max = 12.0;
  double intensity_color_max = 80.0;
  // Per-image depth test before sampling RGB. A point behind a nearer return
  // is kept in the geometry cloud but does not inherit the foreground colour.
  bool occlusion_color_test = true;
  double occlusion_depth_bias = 0.12;
  double occlusion_rel_depth_bias = 0.02;
  // 在当前像素两侧寻找“近-远”深度断裂，仅拒绝贴近远侧表面的点。
  // 不用邻域最小深度，避免掠射地面被成片误杀。
  bool occlusion_edge_test = true;
  int occlusion_edge_radius = 2;
  bool occlusion_surface_test = true;
  double occlusion_surface_max_edge_px = 14.0;
  // 追平上游着色：LIO 段不在本段立即着色，累积到下一 VIO 帧用视觉优化位姿着色。
  bool color_on_vio = true;
  // Reuse the nearest already-processed image for the adjacent LIO segment,
  // but always project that segment with its own LIO-end pose.
  double color_image_max_age = 0.15;
  // Relative index in the received camera-image sequence: 0 = selected/base
  // image, -1 = previous image, +1 = next image. Coloring only; VIO and state
  // estimation keep consuming their original image at the original timestamp.
  int color_image_frame_offset = 0;
  int color_image_history_size = 64;
  long color_image_shift_missing_total_ = 0;
  long color_image_shift_applied_total_ = 0;
  struct ColorImageSample
  {
    double t = -1.0;
    double raw_t = -1.0;
    cv::Mat image;
  };
  std::deque<ColorImageSample> color_image_history_;
  // For an LIO segment borrowing a past image, project at the image-time
  // camera pose interpolated from adjacent LIO states. This affects coloring
  // only; it never rewrites the EKF or map. Disabled preserves old behavior.
  bool color_pose_at_image_time = false;
  double color_pose_interp_max_gap = 0.25;
  bool color_reject_future_image = false;
  bool color_debug_log = false;
  std::deque<LidarPoseSample> color_lio_pose_history_;
  long color_pose_interp_total_ = 0;
  long color_pose_interp_fallback_total_ = 0;
  long color_future_image_total_ = 0;
  cv::Mat last_color_image_;
  double last_color_image_time_ = -1.0;
  double last_color_image_actual_time_ = -1.0;
  double last_color_image_raw_time_ = -1.0;
  M3D color_Rcw_ = M3D::Identity();
  V3D color_Pcw_ = V3D::Zero();
  double color_pose_time_ = -1.0;
  struct DepthHistoryEntry
  {
    PointCloudXYZI::Ptr cloud;
    double time = -1.0;
  };
  std::deque<DepthHistoryEntry> depth_history_;
  double depth_history_window = 0.30;

  // Offline map/recolour. The default online path never writes task records.
  std::string offline_mode = "online";
  std::string offline_map_dir;
  std::string offline_source_map_dir_;
  std::string offline_play_done_file;
  bool offline_global_occlusion = true;
  bool offline_only_inferred_raw = false;
  std::string offline_recolor_mode = "tasks";
  double offline_global_max_distance = 8.0;
  double offline_global_color_radius = 12.0;
  double offline_global_voxel_size = 0.05;
  double offline_mean_voxel_size = 0.005;
  bool offline_global_keep_uncolored = true;
  bool offline_global_dedup_images = true;
  bool offline_global_export_raw = true;
  std::string offline_global_fusion = "both";
  std::string offline_cell_color_stat = "mean";
  bool photometric_compensation = false;
  double photometric_min_gain = 0.5;
  double photometric_max_gain = 2.0;
  double photometric_reference_inv_expo = 0.0;  // <=0: median of map records
  std::unique_ptr<fl2_offline::ColorMapWriter> color_map_writer_;
  uint64_t color_task_id_ = 0;
  std::ofstream vio_pose_log_;
  std::vector<fl2_offline::ColorTask> loaded_color_tasks_;
  struct GlobalMapChunk
  {
    int ix = 0, iy = 0, iz = 0;
    std::vector<fl2_offline::ColorPoint> points;
  };
  std::vector<GlobalMapChunk> global_map_chunks_;
  struct GlobalVoxelChunk
  {
    int ix = 0, iy = 0, iz = 0;
    std::vector<int64_t> keys;
  };
  std::vector<GlobalVoxelChunk> global_voxel_chunks_;
  size_t global_occ_projected_total_ = 0;
  void buildGlobalOcclusionIndex();
  struct GlobalMeanCell
  {
    float x = 0, y = 0, z = 0;
    uint32_t observations = 0;
    double weighted_r = 0, weighted_g = 0, weighted_b = 0, weight_sum = 0;
    std::array<uint32_t, 7> rgb_samples{};  // packed 0x00RRGGBB, deterministic sample subset
    // Hybrid (best + consensus) fields, filled only when cell_color_stat=hybrid.
    // best_rgb holds the packed colour sampled with the owning voxel's best view;
    // when hybrid_fallback=1 it is replaced by the multi-view mean colour so
    // the raw export can reuse a single lookup.
    uint32_t best_rgb = 0;
    uint32_t best_observations = 0;
    uint8_t hybrid_fallback = 0;
  };
  struct GlobalColorVoxel
  {
    float x = 0, y = 0, z = 0;
    float intensity = 0;
    int ix = 0, iy = 0, iz = 0;
    std::vector<int64_t> mean_cells;
    uint32_t observations = 0;
    double best_score = -1.0;
    uint8_t best_r = 0, best_g = 0, best_b = 0;
    const fl2_offline::ColorTask *best_task = nullptr;
    double best_gain = 1.0;
    double weighted_r = 0, weighted_g = 0, weighted_b = 0, weight_sum = 0;
  };
  std::unordered_map<int64_t, GlobalColorVoxel> global_color_voxels_;
  std::unordered_map<int64_t, GlobalMeanCell> global_mean_cells_;
  std::vector<int64_t> global_frame_voxel_ids_;
  std::unordered_set<uint64_t> global_skip_task_ids_;
  double global_voxel_size_ = 0.05;
  uint64_t global_color_candidates_ = 0;
  uint64_t global_color_accepted_ = 0;
  uint64_t global_color_duplicate_images_ = 0;
  bool global_color_active_ = false;
  bool self_recolor_active_ = false;
  void buildGlobalColorVoxels();
  void selectGlobalVoxelsForFrame(const V3D &camera_center);
  void accumulateGlobalColor(size_t point_index, const PointTypeRGB &color, double depth,
                             float u, float v, int image_w, int image_h);
  void accumulateMeanCellsForVoxel(int64_t voxel_key, const M3D &Rcw, const V3D &Pcw,
                                   const cv::Mat &image, double gain, const cv::Mat &zmin,
                                   const cv::Mat &surface_depth, int image_w, int image_h);
  void computeHybridCellColors();
  void saveGlobalColorCloud();
  // Self-view mode: colour each frame's own points with that frame's pose/image,
  // using the modelled global map only for occlusion, then accumulate into the
  // 5mm model cells. No cross-view colour reprojection is performed.
  void accumulateSelfPointColor(const PointTypeRGB &color, const PointTypeRGB &world_point,
                                double depth, float u, float v, int image_w, int image_h);
  void saveSelfColorCloud();
  PointCloudXYZRGB::Ptr self_raw_cloud_;
  std::deque<size_t> pending_recolor_tasks_;
  bool recolor_active_ = false;
  size_t recolor_cursor_ = 0;
  bool recolor_play_drain_done_ = false;
  size_t recolor_image_count_ = 0;
  size_t recolor_missing_image_count_ = 0;
  double recolor_median_inv_expo_ = 1.0;
  const fl2_offline::ColorTask *recolor_task_ = nullptr;
  struct RecolorImage
  {
    double raw_time = -1.0;
    double corrected_time = -1.0;
    cv::Mat image;
  };
  std::deque<RecolorImage> recolor_image_queue_;
  std::map<double, cv::Mat> recolor_images_by_raw_;
  double recolor_last_raw_time_ = -1.0;
  cv::Mat recolor_last_image_;
  cv::Mat recolor_image_;
  double recolor_gain_ = 1.0;
  uint64_t recolor_colored_total_ = 0;
  uint64_t recolor_uncolored_total_ = 0;
  void recordColorTask(double raw_image_time, double selected_image_time,
                       double fallback_image_time = -1.0, bool pose_interpolated = false);
  bool processNextRecolorTask(bool wait_for_image);

  StatesGroup imu_propagate, latest_ekf_state;

  bool new_imu = false, state_update_flg = false, imu_prop_enable = true, ekf_finish_once = false;
  deque<sensor_msgs::msg::Imu> prop_imu_buffer;
  sensor_msgs::msg::Imu newest_imu;
  double latest_ekf_time;
  nav_msgs::msg::Odometry imu_prop_odom;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pubImuPropOdom;
  double imu_time_offset = 0.0;
  double lidar_time_offset = 0.0;

  bool gravity_align_en = false, gravity_align_finished = false;

  bool sync_jump_flag = false;

  bool lidar_pushed = false, imu_en, gravity_est_en, flg_reset = false, ba_bg_est_en = true;
  bool dense_map_en = false;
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
  // Optional affine clock mapping: t_lidar = img_time_scale * t_img_raw + img_time_offset.
  // Scale 1.0 keeps the legacy fixed-offset behavior unchanged.
  double img_time_scale = 1.0;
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
  sensor_msgs::msg::Imu::ConstSharedPtr rs_imu_next_ptr;
  double rs_imu_prev_t = -1.0;
  double rs_imu_next_t = -1.0;
  deque<PointCloudXYZI::Ptr> lid_raw_data_buffer;
  deque<double> lid_header_time_buffer;
  deque<sensor_msgs::msg::Imu::ConstSharedPtr> imu_buffer;
  deque<cv::Mat> img_buffer;
  deque<double> img_time_buffer;
  deque<double> img_raw_time_buffer;
  vector<pointWithVar> _pv_list;
  // 自上次 VIO 以来累积的 LIO 点（用于 VIO 光度约束）。
  // 每个图像时刻的 LIO 段只覆盖该扫描内图像时刻之前的少量点，
  // 直接使用 _pv_list 会让 VIO 退化为几十个点的弱约束；按窗口累积后
  // 与上游“按图像时刻切窗”的 VIO 点集一致（约 100ms 的全部点）。
  vector<pointWithVar> vio_pv_accum_;
  // true 表示 vio_pv_accum_ 已被一次 VIO 消费；下一次 LIO 追加前先清空。
  bool vio_pv_accum_consumed_ = true;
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
  bool pcl_w_wait_pub_queued_ = false;
  bool pcl_w_wait_pub_settled_ = false;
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