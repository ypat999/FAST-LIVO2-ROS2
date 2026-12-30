/* 
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "LIVMapper.h"
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <vikit/camera_loader.h>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <thread>

using namespace Sophus;

namespace {

// PCD has no separate sampling-status field. Carry it in alpha while saving:
// 255 = an image/diagnostic colour was sampled (RGB may legitimately be 0,0,0
// for a black tyre), 254 = no colour was sampled and RGB is only a placeholder.
// Both values are effectively opaque in PCD viewers; final exports normalize
// alpha to 255 after splitting by this explicit status.
constexpr uint8_t kColorSampledAlpha = 255;
constexpr uint8_t kUncoloredAlpha = 254;

int64_t globalVoxelKey(int ix, int iy, int iz)
{
  // 21 signed bits per axis, biased into unsigned bits. Reject rather than
  // silently collide for maps beyond +/- (2^20 * voxel_size).
  constexpr int kMin = -(1 << 20);
  constexpr int kMax = (1 << 20) - 1;
  if (ix < kMin || ix > kMax || iy < kMin || iy > kMax || iz < kMin || iz > kMax)
    throw std::runtime_error("global colour voxel coordinate exceeds 21-bit key range");
  const uint64_t x = static_cast<uint64_t>(ix - kMin) & 0x1fffffULL;
  const uint64_t y = static_cast<uint64_t>(iy - kMin) & 0x1fffffULL;
  const uint64_t z = static_cast<uint64_t>(iz - kMin) & 0x1fffffULL;
  return static_cast<int64_t>((x << 42) | (y << 21) | z);
}

// #region debug-point A:pose-evidence
bool poseDiagEnabled()
{
  static const bool enabled = std::getenv("LIVO_POSE_DIAG") != nullptr;
  return enabled;
}

void poseDiagQuat(const M3D &R, double &qx, double &qy, double &qz, double &qw)
{
  Eigen::Quaterniond q(R);
  q.normalize();
  qx = q.x(); qy = q.y(); qz = q.z(); qw = q.w();
}
// #endregion

// TURBO LUT: low t is blue/purple, high t is red/yellow.
void diagnosticColor(float t, uint8_t &r, uint8_t &g, uint8_t &b)
{
  static cv::Mat lut;
  if (lut.empty())
  {
    cv::Mat values(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i) values.at<uint8_t>(0, i) = static_cast<uint8_t>(i);
    cv::applyColorMap(values, lut, cv::COLORMAP_TURBO);
  }
  t = std::max(0.0f, std::min(1.0f, t));
  const cv::Vec3b bgr = lut.at<cv::Vec3b>(0, static_cast<int>(t * 255.0f));
  r = bgr[2]; g = bgr[1]; b = bgr[0];
}

}  // namespace
LIVMapper::LIVMapper(rclcpp::Node::SharedPtr &node, std::string node_name)
    : node(std::make_shared<rclcpp::Node>(node_name)),
      extT(0, 0, 0),
      extR(M3D::Identity())
{
  extrinT.assign(3, 0.0);
  extrinR.assign(9, 0.0);
  cameraextrinT.assign(3, 0.0);
  cameraextrinR.assign(9, 0.0);
  
  p_pre.reset(new Preprocess());
  p_imu.reset(new ImuProcess());

  readParameters(this->node);
  VoxelMapConfig voxel_config;
  loadVoxelConfig(this->node, voxel_config);

  visual_sub_map.reset(new PointCloudXYZI());
  cur_scan_cloud_.reset(new PointCloudXYZI());
  feats_undistort.reset(new PointCloudXYZI());
  feats_down_body.reset(new PointCloudXYZI());
  feats_down_world.reset(new PointCloudXYZI());
  pcl_w_wait_pub.reset(new PointCloudXYZI());
  pcl_wait_pub.reset(new PointCloudXYZI());
  pcl_wait_save.reset(new PointCloudXYZRGB());
  pcl_wait_save_intensity.reset(new PointCloudXYZI());
  voxelmap_manager.reset(new VoxelMapManager(voxel_config, voxel_map));
  vio_manager.reset(new VIOManager());
  root_dir = ROOT_DIR;
  initializeFiles();
  initializeComponents(this->node);          // initialize components errors
  path.header.stamp = this->node->now();
  path.header.frame_id = "camera_init";
}

LIVMapper::~LIVMapper() {}

void LIVMapper::readParameters(rclcpp::Node::SharedPtr &node)
{
  // declare parameters
  this->node->declare_parameter<std::string>("common.lid_topic", "/livox/lidar");
  this->node->declare_parameter<std::string>("common.imu_topic", "/livox/imu");
  this->node->declare_parameter<bool>("common.ros_driver_bug_fix", false);
  this->node->declare_parameter<int>("common.img_en", 1);
  this->node->declare_parameter<int>("common.lidar_en", 1);
  this->node->declare_parameter<std::string>("common.img_topic", "/left_camera/image");

  this->node->declare_parameter<bool>("vio.normal_en", true);
  this->node->declare_parameter<bool>("vio.inverse_composition_en", false);
  this->node->declare_parameter<int>("vio.max_iterations", 5);
  this->node->declare_parameter<int>("vio.img_point_cov", 100);
  this->node->declare_parameter<double>("vio.max_frame_gap", 0.2);
  this->node->declare_parameter<double>("vio.visual_map_window_sec", 0.0);

  this->node->declare_parameter<bool>("vio.raycast_en", false);
  this->node->declare_parameter<bool>("vio.exposure_estimate_en", true);
  this->node->declare_parameter<double>("vio.inv_expo_cov", 0.1);
  this->node->declare_parameter<int>("vio.grid_size", 5);
  this->node->declare_parameter<int>("vio.grid_n_height", 17);
  this->node->declare_parameter<int>("vio.patch_pyrimid_level", 4);
  this->node->declare_parameter<int>("vio.patch_size", 8);
  this->node->declare_parameter<int>("vio.outlier_threshold", 100);
  this->node->declare_parameter<double>("time_offset.exposure_time_init", 0.0);
  this->node->declare_parameter<double>("time_offset.img_time_offset", 0.0);
  this->node->declare_parameter<double>("time_offset.img_time_scale", 1.0);
  this->node->declare_parameter<double>("time_offset.imu_time_offset", 0.0);
  this->node->declare_parameter<double>("time_offset.lidar_time_offset", 0.0);
  this->node->declare_parameter<bool>("rolling_shutter.enable", false);
  this->node->declare_parameter<double>("rolling_shutter.tr_readout", 0.0);
  this->node->declare_parameter<double>("rolling_shutter.anchor_factor", 0.5);
  this->node->declare_parameter<bool>("rolling_shutter.debug_print", false);
  this->node->declare_parameter<bool>("rolling_shutter.td_estimate_enable", false);
  this->node->declare_parameter<double>("rolling_shutter.td_step_alpha", 0.1);
  this->node->declare_parameter<double>("rolling_shutter.td_step_cap", 0.0005);
  this->node->declare_parameter<double>("rolling_shutter.td_lambda", 100.0);
  this->node->declare_parameter<double>("rolling_shutter.td_min_jac_sq", 1.0);
  this->node->declare_parameter<bool>("uav.imu_rate_odom", false);
  this->node->declare_parameter<bool>("uav.gravity_align_en", false);

  this->node->declare_parameter<std::string>("evo.seq_name", "01");
  this->node->declare_parameter<bool>("evo.pose_output_en", false);
  this->node->declare_parameter<double>("imu.gyr_cov", 1.0);
  this->node->declare_parameter<double>("imu.acc_cov", 1.0);
  this->node->declare_parameter<int>("imu.imu_int_frame", 30);
  this->node->declare_parameter<bool>("imu.imu_en", true);
  this->node->declare_parameter<bool>("imu.gravity_est_en", true);
  this->node->declare_parameter<bool>("imu.ba_bg_est_en", true);

  this->node->declare_parameter<double>("preprocess.blind", 0.01);
    this->node->declare_parameter<bool>("preprocess.hilti_en", false);
  this->node->declare_parameter<double>("preprocess.filter_size_surf", 0.5);
  this->node->declare_parameter<int>("preprocess.lidar_type", AVIA);
  this->node->declare_parameter<int>("preprocess.scan_line",6);
  this->node->declare_parameter<int>("preprocess.point_filter_num", 3);
  this->node->declare_parameter<bool>("preprocess.feature_extract_enabled", false);

  this->node->declare_parameter<int>("pcd_save.interval", -1);
  this->node->declare_parameter<bool>("pcd_save.pcd_save_en", false);
  this->node->declare_parameter<bool>("image_save.img_save_en", false);
  this->node->declare_parameter<int>("image_save.interval", 1);

  this->node->declare_parameter<int>("pcd_save.type", 0);
  this->node->declare_parameter<bool>("pcd_save.colmap_output_en", false);
  this->node->declare_parameter<double>("pcd_save.filter_size_pcd", 0.5);
  this->node->declare_parameter<vector<double>>("extrin_calib.extrinsic_T", vector<double>{});
  this->node->declare_parameter<vector<double>>("extrin_calib.extrinsic_R", vector<double>{});
  this->node->declare_parameter<vector<double>>("extrin_calib.Pcl", vector<double>{});
  this->node->declare_parameter<vector<double>>("extrin_calib.Rcl", vector<double>{});
  this->node->declare_parameter<double>("debug.plot_time", -10);
  this->node->declare_parameter<int>("debug.frame_cnt", 6);
  this->node->declare_parameter<bool>("camera.undistort_en", true);
  this->node->declare_parameter<vector<double>>("camera.dist_coeffs", vector<double>{});

  this->node->declare_parameter<double>("publish.blind_rgb_points", 0.01);
  this->node->declare_parameter<double>("publish.color_crop_ratio", 1.0);
  this->node->declare_parameter<int>("publish.pub_scan_num", 1);
  this->node->declare_parameter<bool>("publish.keep_uncolored_points", true);
  this->node->declare_parameter<double>("publish.min_color_intensity", 0.0);
  this->node->declare_parameter<double>("publish.max_color_intensity", 0.0);
  this->node->declare_parameter<bool>("publish.save_color_intensity", false);
  this->node->declare_parameter<std::string>("publish.color_mode", "rgb");
  this->node->declare_parameter<double>("publish.depth_color_min", 1.0);
  this->node->declare_parameter<double>("publish.depth_color_max", 12.0);
  this->node->declare_parameter<double>("publish.intensity_color_max", 80.0);
  this->node->declare_parameter<bool>("publish.occlusion_color_test", true);
  this->node->declare_parameter<double>("publish.occlusion_depth_bias", 0.12);
  this->node->declare_parameter<double>("publish.occlusion_rel_depth_bias", 0.02);
  this->node->declare_parameter<bool>("publish.occlusion_edge_test", true);
  this->node->declare_parameter<int>("publish.occlusion_edge_radius", 2);
  this->node->declare_parameter<bool>("publish.occlusion_surface_test", true);
  this->node->declare_parameter<double>("publish.occlusion_surface_max_edge_px", 14.0);
  this->node->declare_parameter<bool>("publish.color_on_vio", true);
  this->node->declare_parameter<double>("publish.color_image_max_age", 0.15);
  this->node->declare_parameter<int>("publish.color_image_frame_offset", 0);
  this->node->declare_parameter<int>("publish.color_image_history_size", 64);
  this->node->declare_parameter<bool>("publish.color_pose_at_image_time", false);
  this->node->declare_parameter<double>("publish.color_pose_interp_max_gap", 0.25);
  this->node->declare_parameter<bool>("publish.color_reject_future_image", false);
  this->node->declare_parameter<bool>("publish.color_debug_log", false);
  this->node->declare_parameter<double>("publish.depth_history_window", 0.30);
  this->node->declare_parameter<bool>("publish.pub_effect_point_en", false);
  this->node->declare_parameter<bool>("publish.dense_map_en", false);
  this->node->declare_parameter<std::string>("offline.mode", "online");
  this->node->declare_parameter<std::string>("offline.map_dir", "");
  this->node->declare_parameter<std::string>("offline.play_done_file", "");
  this->node->declare_parameter<bool>("offline.global_occlusion", true);
  this->node->declare_parameter<bool>("offline.only_inferred_raw", false);
  this->node->declare_parameter<std::string>("offline.recolor_mode", "tasks");
  this->node->declare_parameter<double>("offline.global_max_distance", 8.0);
  this->node->declare_parameter<double>("offline.global_color_radius", 12.0);
  this->node->declare_parameter<double>("offline.global_voxel_size", 0.05);
  this->node->declare_parameter<double>("offline.mean_voxel_size", 0.005);
  this->node->declare_parameter<bool>("offline.global_keep_uncolored", true);
  this->node->declare_parameter<bool>("offline.global_dedup_images", true);
  this->node->declare_parameter<bool>("offline.global_export_raw", true);
  this->node->declare_parameter<std::string>("offline.global_fusion", "both");
  this->node->declare_parameter<std::string>("offline.cell_color_stat", "mean");
  this->node->declare_parameter<bool>("publish.photometric_compensation", false);
  this->node->declare_parameter<double>("publish.photometric_min_gain", 0.5);
  this->node->declare_parameter<double>("publish.photometric_max_gain", 2.0);
  this->node->declare_parameter<double>("publish.photometric_reference_inv_expo", 0.0);

  // get parameter
  this->node->get_parameter("common.lid_topic", lid_topic);
  this->node->get_parameter("common.imu_topic", imu_topic);
  this->node->get_parameter("common.ros_driver_bug_fix", ros_driver_fix_en);
  this->node->get_parameter("common.img_en", img_en);
  this->node->get_parameter("common.lidar_en", lidar_en);
  this->node->get_parameter("common.img_topic", img_topic);

  this->node->get_parameter("vio.normal_en", normal_en);
  this->node->get_parameter("vio.inverse_composition_en", inverse_composition_en);
  this->node->get_parameter("vio.max_iterations", max_iterations);
  this->node->get_parameter("vio.img_point_cov", IMG_POINT_COV);
  this->node->get_parameter("vio.max_frame_gap", vio_max_frame_gap_);
  this->node->get_parameter("vio.visual_map_window_sec", visual_map_window_sec);

  this->node->get_parameter("vio.raycast_en", raycast_en);
  this->node->get_parameter("vio.exposure_estimate_en", exposure_estimate_en);
  this->node->get_parameter("vio.inv_expo_cov", inv_expo_cov);
  this->node->get_parameter("vio.grid_size", grid_size);
  this->node->get_parameter("vio.grid_n_height", grid_n_height);
  this->node->get_parameter("vio.patch_pyrimid_level", patch_pyrimid_level);
  this->node->get_parameter("vio.patch_size", patch_size);
  this->node->get_parameter("vio.outlier_threshold", outlier_threshold);
  this->node->get_parameter("time_offset.exposure_time_init", exposure_time_init);
  this->node->get_parameter("time_offset.img_time_offset", img_time_offset);
  this->node->get_parameter("time_offset.img_time_scale", img_time_scale);
  this->node->get_parameter("time_offset.imu_time_offset", imu_time_offset);
  this->node->get_parameter("time_offset.lidar_time_offset", lidar_time_offset);
  this->node->get_parameter("rolling_shutter.enable", rolling_shutter_enable);
  this->node->get_parameter("rolling_shutter.tr_readout", rs_tr_readout);
  this->node->get_parameter("rolling_shutter.anchor_factor", rs_anchor_factor);
  this->node->get_parameter("rolling_shutter.debug_print", rs_debug_print);
  this->node->get_parameter("rolling_shutter.td_estimate_enable", td_estimate_enable);
  this->node->get_parameter("rolling_shutter.td_step_alpha", td_step_alpha);
  this->node->get_parameter("rolling_shutter.td_step_cap", td_step_cap);
  this->node->get_parameter("rolling_shutter.td_lambda", td_lambda);
  this->node->get_parameter("rolling_shutter.td_min_jac_sq", td_min_jac_sq);
  this->node->get_parameter("uav.imu_rate_odom", imu_prop_enable);
  this->node->get_parameter("uav.gravity_align_en", gravity_align_en);

  this->node->get_parameter("evo.seq_name", seq_name);
  this->node->get_parameter("evo.pose_output_en", pose_output_en);
  this->node->get_parameter("imu.gyr_cov", gyr_cov);
  this->node->get_parameter("imu.acc_cov", acc_cov);
  this->node->get_parameter("imu.imu_int_frame", imu_int_frame);
  this->node->get_parameter("imu.imu_en", imu_en);
  this->node->get_parameter("imu.gravity_est_en", gravity_est_en);
  this->node->get_parameter("imu.ba_bg_est_en", ba_bg_est_en);

  this->node->get_parameter("preprocess.blind", p_pre->blind);
  // blind_sqr 在本 fork 中从未被赋值（构造/set() 都漏了），必须显式同步，
  // 否则近距过滤失效，(0,0,0) 无效点会进入建图与 ICP。
  p_pre->blind_sqr = p_pre->blind * p_pre->blind;
  this->node->get_parameter("preprocess.filter_size_surf", filter_size_surf_min);
  this->node->get_parameter("preprocess.lidar_type", p_pre->lidar_type);
  this->node->get_parameter("preprocess.scan_line", p_pre->N_SCANS);
  this->node->get_parameter("preprocess.point_filter_num", p_pre->point_filter_num);
  this->node->get_parameter("preprocess.feature_extract_enabled", p_pre->feature_enabled);

  this->node->get_parameter("pcd_save.interval", pcd_save_interval);
  this->node->get_parameter("pcd_save.pcd_save_en", pcd_save_en);
  this->node->get_parameter("pcd_save.colmap_output_en", colmap_output_en);
  this->node->get_parameter("pcd_save.filter_size_pcd", filter_size_pcd);
  // 此前只 declare 未 get，导致 image_save.* 永远取默认值（img_save_en=false），
  // 配置里打开也不会写 PNG；这里补齐读取。
  this->node->get_parameter("image_save.img_save_en", img_save_en);
  this->node->get_parameter("image_save.interval", img_save_interval);
  this->node->get_parameter("extrin_calib.extrinsic_T", extrinT);
  this->node->get_parameter("extrin_calib.extrinsic_R", extrinR);
  this->node->get_parameter("extrin_calib.Pcl", cameraextrinT);
  this->node->get_parameter("extrin_calib.Rcl", cameraextrinR);
  this->node->get_parameter("debug.plot_time", plot_time);
  this->node->get_parameter("debug.frame_cnt", frame_cnt);
  this->node->get_parameter("camera.undistort_en", undistort_en);
  this->node->get_parameter("camera.dist_coeffs", cam_dist_coeffs);

  this->node->get_parameter("publish.blind_rgb_points", blind_rgb_points);
  this->node->get_parameter("publish.color_crop_ratio", color_crop_ratio);
  this->node->get_parameter("publish.pub_scan_num", pub_scan_num);
  this->node->get_parameter("publish.keep_uncolored_points", keep_uncolored_points);
  this->node->get_parameter("publish.min_color_intensity", min_color_intensity);
  this->node->get_parameter("publish.max_color_intensity", max_color_intensity);
  this->node->get_parameter("publish.save_color_intensity", save_color_intensity);
  this->node->get_parameter("publish.color_mode", color_mode);
  this->node->get_parameter("publish.depth_color_min", depth_color_min);
  this->node->get_parameter("publish.depth_color_max", depth_color_max);
  this->node->get_parameter("publish.intensity_color_max", intensity_color_max);
  this->node->get_parameter("publish.occlusion_color_test", occlusion_color_test);
  this->node->get_parameter("publish.occlusion_depth_bias", occlusion_depth_bias);
  this->node->get_parameter("publish.occlusion_rel_depth_bias", occlusion_rel_depth_bias);
  this->node->get_parameter("publish.occlusion_edge_test", occlusion_edge_test);
  this->node->get_parameter("publish.occlusion_edge_radius", occlusion_edge_radius);
  occlusion_edge_radius = std::max(1, std::min(5, occlusion_edge_radius));
  this->node->get_parameter("publish.occlusion_surface_test", occlusion_surface_test);
  this->node->get_parameter("publish.occlusion_surface_max_edge_px", occlusion_surface_max_edge_px);
  this->node->get_parameter("publish.color_on_vio", color_on_vio);
  this->node->get_parameter("publish.color_image_max_age", color_image_max_age);
  this->node->get_parameter("publish.color_image_frame_offset", color_image_frame_offset);
  this->node->get_parameter("publish.color_image_history_size", color_image_history_size);
  color_image_history_size = std::max(8, color_image_history_size);
  this->node->get_parameter("publish.color_pose_at_image_time", color_pose_at_image_time);
  this->node->get_parameter("publish.color_pose_interp_max_gap", color_pose_interp_max_gap);
  this->node->get_parameter("publish.color_reject_future_image", color_reject_future_image);
  this->node->get_parameter("publish.color_debug_log", color_debug_log);
  this->node->get_parameter("publish.depth_history_window", depth_history_window);
  this->node->get_parameter("publish.pub_effect_point_en", pub_effect_point_en);
  this->node->get_parameter("publish.dense_map_en", dense_map_en);
  this->node->get_parameter("offline.mode", offline_mode);
  this->node->get_parameter("offline.map_dir", offline_map_dir);
  this->node->get_parameter("offline.play_done_file", offline_play_done_file);
  this->node->get_parameter("offline.global_occlusion", offline_global_occlusion);
  this->node->get_parameter("offline.only_inferred_raw", offline_only_inferred_raw);
  this->node->get_parameter("offline.recolor_mode", offline_recolor_mode);
  this->node->get_parameter("offline.global_max_distance", offline_global_max_distance);
  this->node->get_parameter("offline.global_color_radius", offline_global_color_radius);
  this->node->get_parameter("offline.global_voxel_size", offline_global_voxel_size);
  this->node->get_parameter("offline.mean_voxel_size", offline_mean_voxel_size);
  this->node->get_parameter("offline.global_keep_uncolored", offline_global_keep_uncolored);
  this->node->get_parameter("offline.global_dedup_images", offline_global_dedup_images);
  this->node->get_parameter("offline.global_export_raw", offline_global_export_raw);
  this->node->get_parameter("offline.global_fusion", offline_global_fusion);
  this->node->get_parameter("offline.cell_color_stat", offline_cell_color_stat);
  this->node->get_parameter("publish.photometric_compensation", photometric_compensation);
  this->node->get_parameter("publish.photometric_min_gain", photometric_min_gain);
  this->node->get_parameter("publish.photometric_max_gain", photometric_max_gain);
  this->node->get_parameter("publish.photometric_reference_inv_expo", photometric_reference_inv_expo);
  if (photometric_max_gain < photometric_min_gain) std::swap(photometric_min_gain, photometric_max_gain);
  if (offline_mode == "recolor")
  {
    img_en = 1;
    pcd_save_en = true;
    pcd_save_interval = -1;
    offline_source_map_dir_ = offline_map_dir;
    offline_map_dir.clear();
  }
  if (offline_mode != "online" && offline_mode != "livo_map" &&
      offline_mode != "recolor")
    throw std::runtime_error("unknown offline.mode: " + offline_mode);
  if (offline_mode == "recolor" && offline_source_map_dir_.empty())
    throw std::runtime_error("offline.map_dir is required for offline.mode=recolor");
  if (offline_mode == "recolor" && offline_recolor_mode != "tasks" &&
      offline_recolor_mode != "global" && offline_recolor_mode != "self")
    throw std::runtime_error("offline.recolor_mode must be tasks, global or self");
  if (offline_global_voxel_size < 0.01 || offline_global_voxel_size > 1.0)
    throw std::runtime_error("offline.global_voxel_size must be in [0.01, 1.0] m");
  if (offline_mean_voxel_size < 0.002 || offline_mean_voxel_size > offline_global_voxel_size)
    throw std::runtime_error("offline.mean_voxel_size must be in [0.002, global_voxel_size] m");
  if (offline_global_color_radius < 1.0)
    throw std::runtime_error("offline.global_color_radius must be >= 1.0 m");
  if (offline_global_fusion != "both" && offline_global_fusion != "best" &&
      offline_global_fusion != "mean")
    throw std::runtime_error("offline.global_fusion must be both, best or mean");
  if (offline_cell_color_stat != "mean" && offline_cell_color_stat != "median" &&
      offline_cell_color_stat != "hybrid")
    throw std::runtime_error("offline.cell_color_stat must be mean, median or hybrid");
}

void LIVMapper::initializeComponents(rclcpp::Node::SharedPtr &node) 
{
  // filter_size_surf <= 0 表示不做体素降采样：LIO 与着色都直接用去畸变原始点。
  if (filter_size_surf_min > 0.0) {
    downSizeFilterSurf.setLeafSize(filter_size_surf_min, filter_size_surf_min, filter_size_surf_min);
  } else {
    std::cout << "[ Init ] filter_size_surf<=0，跳过体素降采样，使用原始点云" << std::endl;
  }
  
  // extrinT.assign({0.04165, 0.02326, -0.0284});
  // extrinR.assign({1, 0, 0, 0, 1, 0, 0, 0, 1});
  // cameraextrinT.assign({0.0194384, 0.104689,-0.0251952});
  // cameraextrinR.assign({0.00610193,-0.999863,-0.0154172,-0.00615449,0.0153796,-0.999863,0.999962,0.00619598,-0.0060598});

  extT << VEC_FROM_ARRAY(extrinT);
  extR << MAT_FROM_ARRAY(extrinR);

  voxelmap_manager->extT_ << VEC_FROM_ARRAY(extrinT);
  voxelmap_manager->extR_ << MAT_FROM_ARRAY(extrinR);

  if (!vk::camera_loader::loadFromRosNs(this->node, "parameter_blackboard", vio_manager->cam)) throw std::runtime_error("Camera model not correctly specified.");

  vio_manager->grid_size = grid_size;
  vio_manager->patch_size = patch_size;
  vio_manager->outlier_threshold = outlier_threshold;
  vio_manager->setImuToLidarExtrinsic(extT, extR);
  vio_manager->setLidarToCameraExtrinsic(cameraextrinR, cameraextrinT);
  vio_manager->state = &_state;
  vio_manager->state_propagat = &state_propagat;
  vio_manager->max_iterations = max_iterations;
  vio_manager->img_point_cov = IMG_POINT_COV;
  vio_manager->normal_en = normal_en;
  vio_manager->inverse_composition_en = inverse_composition_en;
  vio_manager->raycast_en = raycast_en;
  vio_manager->grid_n_width = grid_n_width;
  vio_manager->grid_n_height = grid_n_height;
  vio_manager->patch_pyrimid_level = patch_pyrimid_level;
  vio_manager->exposure_estimate_en = exposure_estimate_en;
  vio_manager->colmap_output_en = colmap_output_en;
  vio_manager->rs_enable = rolling_shutter_enable;
  vio_manager->rs_tr_readout = rs_tr_readout;
  vio_manager->rs_anchor_factor = rs_anchor_factor;
  vio_manager->rs_debug_print = rs_debug_print;
  vio_manager->td_estimate_enable = td_estimate_enable;
  vio_manager->td_step_alpha = td_step_alpha;
  vio_manager->td_step_cap = td_step_cap;
  vio_manager->td_lambda = td_lambda;
  vio_manager->td_min_jac_sq = td_min_jac_sq;
  vio_manager->initializeVIO();

  p_imu->set_extrinsic(extT, extR);
  p_imu->set_gyr_cov_scale(V3D(gyr_cov, gyr_cov, gyr_cov));
  p_imu->set_acc_cov_scale(V3D(acc_cov, acc_cov, acc_cov));
  p_imu->set_inv_expo_cov(inv_expo_cov);
  p_imu->set_gyr_bias_cov(V3D(0.0001, 0.0001, 0.0001));
  p_imu->set_acc_bias_cov(V3D(0.0001, 0.0001, 0.0001));
  p_imu->set_imu_init_frame_num(imu_int_frame);

  if (!imu_en) p_imu->disable_imu();
  if (!gravity_est_en) p_imu->disable_gravity_est();
  if (!ba_bg_est_en) p_imu->disable_bias_est();
  if (!exposure_estimate_en) p_imu->disable_exposure_est();

  slam_mode_ = (img_en && lidar_en) ? LIVO : imu_en ? ONLY_LIO : ONLY_LO;
}

void LIVMapper::initializeFiles() 
{
  if (pcd_save_en && colmap_output_en)
  {
      const std::string folderPath = std::string(ROOT_DIR) + "/scripts/colmap_output.sh";
      
      std::string chmodCommand = "chmod +x " + folderPath;
      
      int chmodRet = system(chmodCommand.c_str());  
      if (chmodRet != 0) {
          std::cerr << "Failed to set execute permissions for the script." << std::endl;
          return;
      }

      int executionRet = system(folderPath.c_str());
      if (executionRet != 0) {
          std::cerr << "Failed to execute the script." << std::endl;
          return;
      }
  }
  if(colmap_output_en) fout_points.open(std::string(ROOT_DIR) + "Log/Colmap/sparse/0/points3D.txt", std::ios::out);
  if(pcd_save_en) fout_lidar_pos.open(std::string(ROOT_DIR) + "Log/pcd/lidar_poses.txt", std::ios::out);
  if(img_save_en) fout_visual_pos.open(std::string(ROOT_DIR) + "Log/image/image_poses.txt", std::ios::out);
  fout_pre.open(DEBUG_FILE_DIR("mat_pre.txt"), std::ios::out);
  fout_out.open(DEBUG_FILE_DIR("mat_out.txt"), std::ios::out);
  if (offline_mode == "livo_map" || offline_mode == "full")
  {
    std::error_code ec;
    std::filesystem::create_directories(std::string(ROOT_DIR) + "Log/offline", ec);
    color_map_writer_ = std::make_unique<fl2_offline::ColorMapWriter>();
    std::string error;
    const std::string path = std::string(ROOT_DIR) + "Log/offline/color_tasks.bin";
    if (!color_map_writer_->open(path, error))
      throw std::runtime_error(error);
    vio_pose_log_.open(std::string(ROOT_DIR) + "Log/offline/vio_frames.txt", std::ios::out);
    vio_pose_log_ << "# image_raw_time image_time seg_time inv_expo source px py pz qx qy qz qw Rcw(row-major 9)\n";
  }
}

void LIVMapper::initializeSubscribersAndPublishers(rclcpp::Node::SharedPtr &node, image_transport::ImageTransport &it_)
{
  image_transport::ImageTransport it(this->node);
  if (offline_mode == "recolor")
  {
    RCLCPP_INFO(this->node->get_logger(), "[Offline] recolour subscribes only to images; LIO/IMU callbacks disabled");
  }
  else if (p_pre->lidar_type == AVIA || p_pre->lidar_type == MID360) {
    // livox_msg_type 也可取 "pointcloud2"：MID360 数据以 sensor_msgs/PointCloud2
    // 回放时（如 room bag）走 standard_pcl_cbk → mid360_handler 分支。
    std::string livox_msg_type = "livox_ros_driver2";
    this->node->declare_parameter<std::string>("common.livox_msg_type", "livox_ros_driver2");
    this->node->get_parameter("common.livox_msg_type", livox_msg_type);
    if (livox_msg_type == "pointcloud2") {
      sub_pcl = this->node->create_subscription<sensor_msgs::msg::PointCloud2>(lid_topic, 200000, std::bind(&LIVMapper::standard_pcl_cbk, this, std::placeholders::_1));
      RCLCPP_INFO(this->node->get_logger(), "Using sensor_msgs::msg::PointCloud2 for '%s'", lid_topic.c_str());
    } else {
#if defined(USE_LIVOX_ROS_DRIVER2) && defined(USE_LIVOX_INTERFACES)
    // Both livox msg packages available — use livox_msg_type param to select
    // Options: "livox_ros_driver2" (default), "livox_interfaces" (legacy driver)
    if (livox_msg_type == "livox_interfaces") {
      sub_pcl = this->node->create_subscription<livox_interfaces::msg::CustomMsg>(lid_topic, 200000, std::bind(&LIVMapper::livox_interfaces_pcl_cbk, this, std::placeholders::_1));
      RCLCPP_INFO(this->node->get_logger(), "Using livox_interfaces::msg::CustomMsg for '%s'", lid_topic.c_str());
    } else {
      sub_pcl = this->node->create_subscription<livox_custom_msg::CustomMsg>(lid_topic, 200000, std::bind(&LIVMapper::livox_pcl_cbk, this, std::placeholders::_1));
      RCLCPP_INFO(this->node->get_logger(), "Using livox_ros_driver2::msg::CustomMsg for '%s'", lid_topic.c_str());
    }
#else
    sub_pcl = this->node->create_subscription<livox_custom_msg::CustomMsg>(lid_topic, 200000, std::bind(&LIVMapper::livox_pcl_cbk, this, std::placeholders::_1));
#endif
    }
  } else {
    sub_pcl = this->node->create_subscription<sensor_msgs::msg::PointCloud2>(lid_topic, 200000, std::bind(&LIVMapper::standard_pcl_cbk, this, std::placeholders::_1));
  }
  if (offline_mode != "recolor" && std::getenv("LIVO_NO_AUX_THREAD") == nullptr)
  {
    // Dedicated IMU + image intake thread. The mapping loop spends ~100 ms per
    // LiDAR frame (VIO + map publish) and only drains the executor briefly
    // between frames, so the 200 Hz IMU and 10 Hz image queues grew faster than
    // they drained (IMU lag -> jumps/loop-back -> skipped frames; image backlog
    // eventually starving VIO, seen on hku/rtk/Bright). Both callbacks only fill
    // mutex-protected buffers (mtx_buffer / mtx_buffer_imu_prop), so servicing
    // them from a private node spun by its own thread keeps the buffers fed
    // independently of mapping cost.
    auto aux_node = std::make_shared<rclcpp::Node>("aux_aux");
    auto aux_imu_sub = aux_node->create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, 200000, std::bind(&LIVMapper::imu_cbk, this, std::placeholders::_1));
    auto aux_img_sub = aux_node->create_subscription<sensor_msgs::msg::Image>(
        img_topic, 200000, std::bind(&LIVMapper::img_cbk, this, std::placeholders::_1));
    std::thread([aux_node, aux_imu_sub, aux_img_sub]() {
      rclcpp::executors::SingleThreadedExecutor exec;
      exec.add_node(aux_node);
      exec.spin();
    }).detach();
  }
  else
  {
    if (offline_mode != "recolor")
    {
      // Legacy single-node intake (LIVO_NO_AUX_THREAD=1): needed for bags whose
      // 10 Hz images arrive just after the LiDAR scan that contains them; with
      // instant intake the scan is consumed before its image shows up and every
      // image is dropped as expired (room).
      sub_imu = this->node->create_subscription<sensor_msgs::msg::Imu>(
          imu_topic, 200000, std::bind(&LIVMapper::imu_cbk, this, std::placeholders::_1));
    }
    sub_img = this->node->create_subscription<sensor_msgs::msg::Image>(img_topic, 200000, std::bind(&LIVMapper::img_cbk, this, std::placeholders::_1));
  }
  
  pubLaserCloudFullRes = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered", 100);
  pubLaserCloudBody = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_registered_body", 100);
  pubOdomAftMappedLidar = this->node->create_publisher<nav_msgs::msg::Odometry>("/aft_mapped_lidar_to_init", 100);
  // VIO 光度修正后的 LiDAR 位姿（与 /cloud_registered_body 同戳配对）
  pubOdomVioLidar = this->node->create_publisher<nav_msgs::msg::Odometry>("/vio/odom_lidar", 100);
  pubNormal = this->node->create_publisher<visualization_msgs::msg::MarkerArray>("/visualization_marker", 100);
  pubSubVisualMap = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_visual_sub_map_before", 100);
  pubLaserCloudEffect = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_effected", 100);
  pubLaserCloudMap = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/Laser_map", 100);
  pubOdomAftMapped = this->node->create_publisher<nav_msgs::msg::Odometry>("/aft_mapped_to_init", 10);
  pubPath = this->node->create_publisher<nav_msgs::msg::Path>("/path", 10);
  plane_pub = this->node->create_publisher<visualization_msgs::msg::Marker>("/planner_normal", 1);
  voxel_pub = this->node->create_publisher<visualization_msgs::msg::MarkerArray>("/voxels", 1);
  pubLaserCloudDyn = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj", 100);
  pubLaserCloudDynRmed = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj_removed", 100);
  pubLaserCloudDynDbg = this->node->create_publisher<sensor_msgs::msg::PointCloud2>("/dyn_obj_dbg_hist", 100);
  mavros_pose_publisher = this->node->create_publisher<geometry_msgs::msg::PoseStamped>("/mavros/vision_pose/pose", 10);
  pubImage = it.advertise("/rgb_img", 1);
  pubImuPropOdom = this->node->create_publisher<nav_msgs::msg::Odometry>("/LIVO2/imu_propagate", 10000);
  if (offline_mode != "recolor")
    imu_prop_timer = this->node->create_wall_timer(0.004s, std::bind(&LIVMapper::imu_prop_callback, this));
  voxelmap_manager->voxel_map_pub_= this->node->create_publisher<visualization_msgs::msg::MarkerArray>("/planes", 10000);
}

void LIVMapper::handleFirstFrame() 
{
  if (!is_first_frame)
  {
    _first_lidar_time = LidarMeasures.last_lio_update_time;
    p_imu->first_lidar_time = _first_lidar_time; // Only for IMU data log
    is_first_frame = true;
    cout << "FIRST LIDAR FRAME!" << endl;
  }
}

void LIVMapper::gravityAlignment() 
{
  if (!p_imu->imu_need_init && !gravity_align_finished) 
  {
    std::cout << "Gravity Alignment Starts" << std::endl;
    V3D ez(0, 0, -1), gz(_state.gravity);
    Eigen::Quaterniond G_q_I0 = Eigen::Quaterniond::FromTwoVectors(gz, ez);
    M3D G_R_I0 = G_q_I0.toRotationMatrix();

    _state.pos_end = G_R_I0 * _state.pos_end;
    _state.rot_end = G_R_I0 * _state.rot_end;
    _state.vel_end = G_R_I0 * _state.vel_end;
    _state.gravity = G_R_I0 * _state.gravity;
    gravity_align_finished = true;
    std::cout << "Gravity Alignment Finished" << std::endl;
  }
}

void LIVMapper::processImu() 
{
  // double t0 = omp_get_wtime();

  p_imu->Process2(LidarMeasures, _state, feats_undistort);

  if (gravity_align_en) gravityAlignment();

  state_propagat = _state;
  voxelmap_manager->state_ = _state;
  voxelmap_manager->feats_undistort_ = feats_undistort;

  // double t_prop = omp_get_wtime();

  // std::cout << "[ Mapping ] feats_undistort: " << feats_undistort->size() << std::endl;
  // std::cout << "[ Mapping ] predict cov: " << _state.cov.diagonal().transpose() << std::endl;
  // std::cout << "[ Mapping ] predict sta: " << state_propagat.pos_end.transpose() << state_propagat.vel_end.transpose() << std::endl;
}

void LIVMapper::stateEstimationAndMapping() 
{
  switch (LidarMeasures.lio_vio_flg) 
  {
    case VIO:
      handleVIO();
      break;
    case LIO:
    case LO:
      handleLIO();
      break;
  }
}

void LIVMapper::handleVIO() 
{
  euler_cur = RotMtoEuler(_state.rot_end);
  fout_pre << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
            << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
            << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << std::endl;
    
  // pcl_w_wait_pub 在每次 VIO 发布后会清空；LIO 与 VIO 解耦后，不能用它
  // 判断是否还有可供投影的雷达点。_pv_list 是最近一次成功 LIO 的点列表，
  // VIO-only（扫描间隙）和连续 VIO 都依赖它。
  if (vio_pv_accum_.empty() && !_pv_list.empty())
  {
    // 没有新的 LIO 段（扫描间隙的 VIO-only）：沿用最近一次 LIO 的点
    vio_pv_accum_ = _pv_list;
  }
  if (vio_pv_accum_.empty())
  {
    std::cout << "[ VIO ] No LiDAR points available for projection!!!" << std::endl;
    return;
  }
    
  std::cout << "[ VIO ] Raw feature num: " << pcl_w_wait_pub->points.size() << std::endl;

  if (fabs((LidarMeasures.last_lio_update_time - _first_lidar_time) - plot_time) < (frame_cnt / 2 * 0.1)) 
  {
    vio_manager->plot_flag = true;
  } 
  else 
  {
    vio_manager->plot_flag = false;
  }

  if (vio_manager->rs_enable)
  {
    const double img_t = LidarMeasures.measures.back().vio_time;
    V3D omg_b = V3D::Zero();
    V3D acc_b = V3D::Zero();
    double t_used = 0.0;
    const char *src = "none";

    if (rs_imu_prev_t > 0.0 && rs_imu_next_t > rs_imu_prev_t + 1e-9)
    {
      // proper bracketing interpolation
      const double alpha = (img_t - rs_imu_prev_t) / (rs_imu_next_t - rs_imu_prev_t);
      omg_b << rs_imu_prev.angular_velocity.x + alpha * (rs_imu_next.angular_velocity.x - rs_imu_prev.angular_velocity.x),
               rs_imu_prev.angular_velocity.y + alpha * (rs_imu_next.angular_velocity.y - rs_imu_prev.angular_velocity.y),
               rs_imu_prev.angular_velocity.z + alpha * (rs_imu_next.angular_velocity.z - rs_imu_prev.angular_velocity.z);
      acc_b << rs_imu_prev.linear_acceleration.x + alpha * (rs_imu_next.linear_acceleration.x - rs_imu_prev.linear_acceleration.x),
               rs_imu_prev.linear_acceleration.y + alpha * (rs_imu_next.linear_acceleration.y - rs_imu_prev.linear_acceleration.y),
               rs_imu_prev.linear_acceleration.z + alpha * (rs_imu_next.linear_acceleration.z - rs_imu_prev.linear_acceleration.z);
      t_used = img_t;
      src = "interp";
    }
    else if (rs_imu_prev_t > 0.0)
    {
      // one-sided: only prev available
      omg_b << rs_imu_prev.angular_velocity.x, rs_imu_prev.angular_velocity.y, rs_imu_prev.angular_velocity.z;
      acc_b << rs_imu_prev.linear_acceleration.x, rs_imu_prev.linear_acceleration.y, rs_imu_prev.linear_acceleration.z;
      t_used = rs_imu_prev_t;
      src = "prev";
    }
    else
    {
      // fallback to newest_imu
      omg_b << newest_imu.angular_velocity.x, newest_imu.angular_velocity.y, newest_imu.angular_velocity.z;
      acc_b << newest_imu.linear_acceleration.x, newest_imu.linear_acceleration.y, newest_imu.linear_acceleration.z;
      t_used = stamp2Sec(newest_imu.header.stamp);
      src = "newest";
    }

    vio_manager->rs_omega_b = omg_b - _state.bias_g;
    vio_manager->rs_accel_w = _state.rot_end * (acc_b - _state.bias_a) + _state.gravity;

    if (rs_debug_print)
    {
      const double t_newest = stamp2Sec(newest_imu.header.stamp);
      RCLCPP_INFO(this->node->get_logger(),
        "[ RS ] img_t=%.6f  src=%s  imu_used_t=%.6f (Δ=%+.4f ms)  prev_t=%.6f next_t=%.6f  newest_t=%.6f (Δ=%+.4f ms)  |ω|=%.4f  |a_w|=%.4f",
        img_t, src, t_used, (t_used - img_t) * 1e3,
        rs_imu_prev_t, rs_imu_next_t,
        t_newest, (t_newest - img_t) * 1e3,
        vio_manager->rs_omega_b.norm(), vio_manager->rs_accel_w.norm());
    }
  }

  // 扫描间隙的 VIO-only 没有新的 LIO 世界点；用当前传播位姿更新最近一次
  // LIO 点的世界坐标。point_b/point_i 与列表顺序保持不变，供后续 LIO 复用。
  if (LidarMeasures.measures.back().lio_time < LidarMeasures.last_lio_update_time - 1e-6)
  {
    for (auto &pv : vio_pv_accum_)
    {
      const V3D p_imu = extR * pv.point_b + extT;
      pv.point_w = _state.rot_end * p_imu + _state.pos_end;
    }
  }

  ++vio_accepted_total_;
  // #region debug-point C:vio-before-after
  if (poseDiagEnabled())
  {
    double qx, qy, qz, qw;
    poseDiagQuat(_state.rot_end, qx, qy, qz, qw);
    RCLCPP_INFO(this->node->get_logger(),
                "[POSEDIAG] ev=vio_before seg=%.6f img=%.6f img_actual=%.6f p=%.9f %.9f %.9f q=%.9f %.9f %.9f %.9f pv=%zu",
                LidarMeasures.last_lio_update_time, LidarMeasures.measures.back().vio_time,
                LidarMeasures.measures.back().img_time, _state.pos_end.x(), _state.pos_end.y(),
                _state.pos_end.z(), qx, qy, qz, qw, vio_pv_accum_.size());
  }
  // #endregion
  vio_manager->processFrame(LidarMeasures.measures.back().img, vio_pv_accum_, voxelmap_manager->voxel_map_, LidarMeasures.measures.back().vio_time - _first_lidar_time);
  vio_pv_accum_consumed_ = true;
  // #region debug-point C:vio-before-after
  if (poseDiagEnabled())
  {
    double qx, qy, qz, qw;
    double cqx, cqy, cqz, cqw;
    poseDiagQuat(_state.rot_end, qx, qy, qz, qw);
    const V3D cp = vio_manager->new_frame_->T_f_w_.translation();
    const M3D cR = vio_manager->new_frame_->T_f_w_.rotationMatrix();
    const V3D cwi = -cR.transpose() * cp;
    poseDiagQuat(cR.transpose(), cqx, cqy, cqz, cqw);
    RCLCPP_INFO(this->node->get_logger(),
                "[POSEDIAG] ev=vio_after seg=%.6f img=%.6f p=%.9f %.9f %.9f q=%.9f %.9f %.9f %.9f cam_center=%.9f %.9f %.9f cam_q=%.9f %.9f %.9f %.9f points=%zu",
                LidarMeasures.last_lio_update_time, LidarMeasures.measures.back().vio_time,
                _state.pos_end.x(), _state.pos_end.y(), _state.pos_end.z(), qx, qy, qz, qw,
                cwi.x(), cwi.y(), cwi.z(), cqx, cqy, cqz, cqw, pcl_wait_pub->size());
  }
  // #endregion

  if (color_pose_at_image_time)
  {
    const double pose_t = LidarMeasures.last_lio_update_time;
    for (auto it = color_lio_pose_history_.rbegin(); it != color_lio_pose_history_.rend(); ++it)
    {
      if (std::abs(it->t - pose_t) < 1e-6)
      {
        it->R = _state.rot_end;
        it->p = _state.pos_end;
        break;
      }
      if (it->t < pose_t - 1e-6) break;
    }
  }

  if (vio_manager->td_estimate_enable && vio_manager->td_step_pending != 0.0)
  {
    const double old_offset = img_time_offset;
    img_time_offset += vio_manager->td_step_pending;
    if (rs_debug_print)
    {
      RCLCPP_INFO(this->node->get_logger(),
        "[ TD ] step=%+.4f ms  img_time_offset: %.6f -> %.6f  (grad=%.4f  jac^2=%.4f)",
        vio_manager->td_step_pending * 1e3,
        old_offset, img_time_offset,
        vio_manager->td_last_grad_sum, vio_manager->td_last_jac_sq_sum);
    }
    vio_manager->td_step_pending = 0.0;
  }

  if (imu_prop_enable) 
  {
    ekf_finish_once = true;
    latest_ekf_state = _state;
    latest_ekf_time = LidarMeasures.last_lio_update_time;
    state_update_flg = true;
  }

  // int size_sub_map = vio_manager->visual_sub_map_cur.size();
  // visual_sub_map->reserve(size_sub_map);
  // for (int i = 0; i < size_sub_map; i++) 
  // {
  //   PointType temp_map;
  //   temp_map.x = vio_manager->visual_sub_map_cur[i]->pos_[0];
  //   temp_map.y = vio_manager->visual_sub_map_cur[i]->pos_[1];
  //   temp_map.z = vio_manager->visual_sub_map_cur[i]->pos_[2];
  //   temp_map.intensity = 0.;
  //   visual_sub_map->push_back(temp_map);
  // }

  // 此时 _state 已被视觉光度更新修正，new_frame_->T_f_w_ 与官方 publish_frame_world
  // 染色所用的相机位姿严格一致；这里导出同刻 LiDAR 位姿，供离线染色复现使用。
  {
    nav_msgs::msg::Odometry odom_vio_lidar;
    odom_vio_lidar.header.frame_id = "camera_init";
    odom_vio_lidar.child_frame_id = "vio_lidar";
    odom_vio_lidar.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
    M3D R_wl = _state.rot_end * extR;
    V3D t_wl = _state.rot_end * extT + _state.pos_end;
    Eigen::Quaterniond q_wl(R_wl);
    odom_vio_lidar.pose.pose.position.x = t_wl[0];
    odom_vio_lidar.pose.pose.position.y = t_wl[1];
    odom_vio_lidar.pose.pose.position.z = t_wl[2];
    odom_vio_lidar.pose.pose.orientation.x = q_wl.x();
    odom_vio_lidar.pose.pose.orientation.y = q_wl.y();
    odom_vio_lidar.pose.pose.orientation.z = q_wl.z();
    odom_vio_lidar.pose.pose.orientation.w = q_wl.w();
    if (offline_mode == "online" && rclcpp::ok()) pubOdomVioLidar->publish(odom_vio_lidar);
  }

  publish_frame_world(pubLaserCloudFullRes, vio_manager);
  if (offline_mode == "online" && rclcpp::ok()) publish_img_rgb(pubImage, vio_manager);

  euler_cur = RotMtoEuler(_state.rot_end);
  fout_out << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
            << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
            << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << " " << feats_undistort->points.size() << std::endl;
}

void LIVMapper::handleLIO() 
{    
  euler_cur = RotMtoEuler(_state.rot_end);
  fout_pre << setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
           << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
           << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << endl;
           
  if (feats_undistort->empty() || (feats_undistort == nullptr)) 
  {
    std::cout << "[ LIO ]: No point!!!" << std::endl;
    return;
  }

  double t0 = omp_get_wtime();

  if (filter_size_surf_min > 0.0) {
    downSizeFilterSurf.setInputCloud(feats_undistort);
    downSizeFilterSurf.filter(*feats_down_body);
  } else {
    // 不降采样：直接使用去畸变原始点，保证着色输入为全量点
    *feats_down_body = *feats_undistort;
  }
  
  double t_down = omp_get_wtime();

  feats_down_size = feats_down_body->points.size();
  voxelmap_manager->feats_down_body_ = feats_down_body;
  transformLidar(_state.rot_end, _state.pos_end, feats_down_body, feats_down_world);
  voxelmap_manager->feats_down_world_ = feats_down_world;
  voxelmap_manager->feats_down_size_ = feats_down_size;
  
  if (!lidar_map_inited) 
  {
    lidar_map_inited = true;
    voxelmap_manager->BuildVoxelMap();
  }

  double t1 = omp_get_wtime();

  voxelmap_manager->StateEstimation(state_propagat);
  _state = voxelmap_manager->state_;
  _pv_list = voxelmap_manager->pv_list_;

  if (color_pose_at_image_time)
  {
    const double pose_t = LidarMeasures.last_lio_update_time;
    if (std::isfinite(pose_t) && pose_t > 0.0)
    {
      if (!color_lio_pose_history_.empty() &&
          std::abs(color_lio_pose_history_.back().t - pose_t) < 1e-6)
      {
        color_lio_pose_history_.back().R = _state.rot_end;
        color_lio_pose_history_.back().p = _state.pos_end;
      }
      else if (color_lio_pose_history_.empty() || pose_t > color_lio_pose_history_.back().t)
      {
        color_lio_pose_history_.push_back({pose_t, _state.rot_end, _state.pos_end});
      }
      while (!color_lio_pose_history_.empty() && color_lio_pose_history_.front().t < pose_t - 5.0)
        color_lio_pose_history_.pop_front();
    }
  }

  double t2 = omp_get_wtime();

  if (imu_prop_enable) 
  {
    ekf_finish_once = true;
    latest_ekf_state = _state;
    latest_ekf_time = LidarMeasures.last_lio_update_time;
    state_update_flg = true;
  }

  if (pose_output_en) 
  {
    static bool pos_opend = false;
    static int ocount = 0;
    std::ofstream outFile, evoFile;
    if (!pos_opend) 
    {
      evoFile.open(std::string(ROOT_DIR) + "Log/result/" + seq_name + ".txt", std::ios::out);
      pos_opend = true;
      if (!evoFile.is_open()) RCLCPP_ERROR(this->node->get_logger(), "open fail\n");
    } 
    else 
    {
      evoFile.open(std::string(ROOT_DIR) + "Log/result/" + seq_name + ".txt", std::ios::app);
      if (!evoFile.is_open()) RCLCPP_ERROR(this->node->get_logger(), "open fail\n");
    }
    Eigen::Matrix4d outT;
    Eigen::Quaterniond q(_state.rot_end);
    evoFile << std::fixed;
    evoFile << LidarMeasures.last_lio_update_time << " " << _state.pos_end[0] << " " << _state.pos_end[1] << " " << _state.pos_end[2] << " "
            << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
  }
  
  euler_cur = RotMtoEuler(_state.rot_end);
  geoQuat = tf::createQuaternionMsgFromRollPitchYaw(euler_cur(0), euler_cur(1), euler_cur(2));
  if (offline_mode == "online" && rclcpp::ok()) publish_odometry(pubOdomAftMapped);

  double t3 = omp_get_wtime();

  PointCloudXYZI::Ptr world_lidar(new PointCloudXYZI());
  transformLidar(_state.rot_end, _state.pos_end, feats_down_body, world_lidar);
  for (size_t i = 0; i < world_lidar->points.size(); i++) 
  {
    voxelmap_manager->pv_list_[i].point_w << world_lidar->points[i].x, world_lidar->points[i].y, world_lidar->points[i].z;
    M3D point_crossmat = voxelmap_manager->cross_mat_list_[i];
    M3D var = voxelmap_manager->body_cov_list_[i];
    var = (_state.rot_end * extR) * var * (_state.rot_end * extR).transpose() +
          (-point_crossmat) * _state.cov.block<3, 3>(0, 0) * (-point_crossmat).transpose() + _state.cov.block<3, 3>(3, 3);
    voxelmap_manager->pv_list_[i].var = var;
  }
  voxelmap_manager->UpdateVoxelMap(voxelmap_manager->pv_list_);
  std::cout << "[ LIO ] Update Voxel Map" << std::endl;
  _pv_list = voxelmap_manager->pv_list_;
  if (img_en)
  {
    if (vio_pv_accum_consumed_ || vio_pv_accum_.size() > 100000)
    {
      vio_pv_accum_.clear();
      vio_pv_accum_consumed_ = false;
    }
    vio_pv_accum_.insert(vio_pv_accum_.end(), _pv_list.begin(), _pv_list.end());
  }
  
  double t4 = omp_get_wtime();

  if(voxelmap_manager->config_setting_.map_sliding_en)
  {
    voxelmap_manager->mapSliding();
  }
  
  PointCloudXYZI::Ptr laserCloudFullRes((dense_map_en || filter_size_surf_min <= 0.0) ? feats_undistort : feats_down_body);
  int size = laserCloudFullRes->points.size();
  PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));

  for (int i = 0; i < size; i++) 
  {
    RGBpointBodyToWorld(&laserCloudFullRes->points[i], &laserCloudWorld->points[i]);
  }
  *pcl_w_wait_pub = *laserCloudWorld;
  // This is a new LIO segment. Any previous copy lives in pcl_wait_pub; the new
  // segment still has to be queued exactly once by publish_frame_world().
  pcl_w_wait_pub_queued_ = false;
  pcl_w_wait_pub_settled_ = false;

  // #region debug-point A:lio-world-transform
  if (poseDiagEnabled())
  {
    double qx, qy, qz, qw;
    poseDiagQuat(_state.rot_end, qx, qy, qz, qw);
    const auto &b0 = laserCloudFullRes->points.front();
    const auto &w0 = laserCloudWorld->points.front();
    RCLCPP_INFO(this->node->get_logger(),
                "[POSEDIAG] ev=lio_world seg=%.6f scan_hdr=%.6f next=%zu/%zu n=%d saved_before=%zu p=%.9f %.9f %.9f q=%.9f %.9f %.9f %.9f body0=%.6f %.6f %.6f world0=%.6f %.6f %.6f",
                LidarMeasures.last_lio_update_time, cur_scan_header_, cur_scan_next_,
                cur_scan_cloud_ ? cur_scan_cloud_->size() : 0, size, pcl_wait_save->size(),
                _state.pos_end.x(), _state.pos_end.y(), _state.pos_end.z(), qx, qy, qz, qw,
                b0.x, b0.y, b0.z, w0.x, w0.y, w0.z);
  }
  // #endregion

  publish_frame_world(pubLaserCloudFullRes, vio_manager);

  // 体系(LiDAR 系)去畸变点云 + 同刻 LiDAR 位姿，供方案 A/B 着色节点做逐点运动补偿。
  // 注意：feats_undistort 在 LiDAR 系，_state 是 IMU 位姿，故位姿需右乘 LiDAR->IMU 外参。
  {
    sensor_msgs::msg::PointCloud2 body_msg;
    pcl::toROSMsg(*feats_undistort, body_msg);
    body_msg.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
    body_msg.header.frame_id = "body";
    if (offline_mode == "online" && rclcpp::ok()) pubLaserCloudBody->publish(body_msg);

    nav_msgs::msg::Odometry odom_lidar;
    odom_lidar.header.frame_id = "camera_init";
    odom_lidar.child_frame_id = "aft_mapped_lidar";
    odom_lidar.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
    M3D R_wl = _state.rot_end * extR;
    V3D t_wl = _state.rot_end * extT + _state.pos_end;
    Eigen::Quaterniond q_wl(R_wl);
    odom_lidar.pose.pose.position.x = t_wl[0];
    odom_lidar.pose.pose.position.y = t_wl[1];
    odom_lidar.pose.pose.position.z = t_wl[2];
    odom_lidar.pose.pose.orientation.x = q_wl.x();
    odom_lidar.pose.pose.orientation.y = q_wl.y();
    odom_lidar.pose.pose.orientation.z = q_wl.z();
    odom_lidar.pose.pose.orientation.w = q_wl.w();
    if (offline_mode == "online" && rclcpp::ok()) pubOdomAftMappedLidar->publish(odom_lidar);
  }

  if (offline_mode == "online" && rclcpp::ok())
  {
    if (pub_effect_point_en) publish_effect_world(pubLaserCloudEffect, voxelmap_manager->ptpl_list_);
    if (voxelmap_manager->config_setting_.is_pub_plane_map_) voxelmap_manager->pubVoxelMap();
    publish_path(pubPath);
    publish_mavros(mavros_pose_publisher);
  }

  frame_num++;
  aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num + (t4 - t0) / frame_num;

  // aver_time_icp = aver_time_icp * (frame_num - 1) / frame_num + (t2 - t1) / frame_num;
  // aver_time_map_inre = aver_time_map_inre * (frame_num - 1) / frame_num + (t4 - t3) / frame_num;
  // aver_time_solve = aver_time_solve * (frame_num - 1) / frame_num + (solve_time) / frame_num;
  // aver_time_const_H_time = aver_time_const_H_time * (frame_num - 1) / frame_num + solve_const_H_time / frame_num;
  // printf("[ mapping time ]: per scan: propagation %0.6f downsample: %0.6f match: %0.6f solve: %0.6f  ICP: %0.6f  map incre: %0.6f total: %0.6f \n"
  //         "[ mapping time ]: average: icp: %0.6f construct H: %0.6f, total: %0.6f \n",
  //         t_prop - t0, t1 - t_prop, match_time, solve_time, t3 - t1, t5 - t3, t5 - t0, aver_time_icp, aver_time_const_H_time, aver_time_consu);

  // printf("\033[1;36m[ LIO mapping time ]: current scan: icp: %0.6f secs, map incre: %0.6f secs, total: %0.6f secs.\033[0m\n"
  //         "\033[1;36m[ LIO mapping time ]: average: icp: %0.6f secs, map incre: %0.6f secs, total: %0.6f secs.\033[0m\n",
  //         t2 - t1, t4 - t3, t4 - t0, aver_time_icp, aver_time_map_inre, aver_time_consu);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m|                         LIO Mapping Time                    |\033[0m\n");
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;34m| %-29s | %-27s |\033[0m\n", "Algorithm Stage", "Time (secs)");
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "DownSample", t_down - t0);
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "ICP", t2 - t1);
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "updateVoxelMap", t4 - t3);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "Current Total Time", t4 - t0);
  printf("\033[1;36m| %-29s | %-27f |\033[0m\n", "Average Total Time", aver_time_consu);
  printf("\033[1;34m+-------------------------------------------------------------+\033[0m\n");

  euler_cur = RotMtoEuler(_state.rot_end);
  fout_out << std::setw(20) << LidarMeasures.last_lio_update_time - _first_lidar_time << " " << euler_cur.transpose() * 57.3 << " "
            << _state.pos_end.transpose() << " " << _state.vel_end.transpose() << " " << _state.bias_g.transpose() << " "
            << _state.bias_a.transpose() << " " << V3D(_state.inv_expo_time, 0, 0).transpose() << " " << feats_undistort->points.size() << std::endl;
}

void LIVMapper::savePCD() 
{
  if (pcd_save_en && (pcl_wait_save->points.size() > 0 || pcl_wait_save_intensity->points.size() > 0) && pcd_save_interval < 0) 
  {
    std::string raw_points_dir = std::string(ROOT_DIR) + "Log/pcd/all_raw_points.pcd";
    std::string downsampled_points_dir = std::string(ROOT_DIR) + "Log/pcd/all_downsampled_points.pcd";
    pcl::PCDWriter pcd_writer;

    if (img_en)
    {
      // By convention filter_size_pcd <= 0 means "save every raw point and do
      // not create a second, downsampled PCD". The raw cloud is never modified.
      pcl::PointCloud<pcl::PointXYZRGB>::Ptr downsampled_cloud = pcl_wait_save;
      const bool downsample_pcd = filter_size_pcd > 0.0;
      if (downsample_pcd)
      {
        downsampled_cloud.reset(new pcl::PointCloud<pcl::PointXYZRGB>);
        pcl::VoxelGrid<pcl::PointXYZRGB> voxel_filter;
        voxel_filter.setInputCloud(pcl_wait_save);
        voxel_filter.setLeafSize(filter_size_pcd, filter_size_pcd, filter_size_pcd);
        voxel_filter.filter(*downsampled_cloud);
      }

      const int pcd_rc = pcd_writer.writeBinary(raw_points_dir, *pcl_wait_save);
      if (offline_mode != "online" && pcd_rc != 0)
        throw std::runtime_error("failed writing PCD: " + raw_points_dir +
                                 " (pcl rc=" + std::to_string(pcd_rc) + ")");
      std::cout << GREEN << "Raw point cloud data saved to: " << raw_points_dir 
                << " with point count: " << pcl_wait_save->points.size() << RESET << std::endl;

      if (save_color_intensity)
      {
        const std::string intensity_dir = std::string(ROOT_DIR) + "Log/pcd/all_raw_points.intensity.bin";
        if (color_intensity_save_.size() != pcl_wait_save->points.size())
        {
          const std::string message = "Color intensity sidecar size mismatch: intensity=" +
              std::to_string(color_intensity_save_.size()) +
              " rgb=" + std::to_string(pcl_wait_save->points.size());
          if (offline_mode != "online") throw std::runtime_error(message);
          std::cerr << message << std::endl;
        }
        else
        {
          std::ofstream intensity_file(intensity_dir, std::ios::binary);
          const uint64_t count = color_intensity_save_.size();
          intensity_file.write(reinterpret_cast<const char *>(&count), sizeof(count));
          intensity_file.write(reinterpret_cast<const char *>(color_intensity_save_.data()),
                               static_cast<std::streamsize>(count * sizeof(float)));
          intensity_file.close();
          if (offline_mode != "online" && !intensity_file)
            throw std::runtime_error("failed writing color intensity sidecar: " + intensity_dir);
          std::cout << GREEN << "Raw color intensity sidecar saved to: " << intensity_dir
                    << " with point count: " << count << RESET << std::endl;
        }
      }

      if (downsample_pcd)
      {
        const int downsample_rc = pcd_writer.writeBinary(downsampled_points_dir, *downsampled_cloud);
        if (offline_mode != "online" && downsample_rc != 0)
          throw std::runtime_error("failed writing downsampled PCD: " + downsampled_points_dir +
                                   " (pcl rc=" + std::to_string(downsample_rc) + ")");
        std::cout << GREEN << "Downsampled point cloud data saved to: " << downsampled_points_dir
                  << " with point count after filtering: " << downsampled_cloud->points.size() << RESET << std::endl;
      }
      else
      {
        std::cout << "PCD downsampling disabled (filter_size_pcd=" << filter_size_pcd
                  << "); no duplicate downsampled cloud written." << std::endl;
      }

      if(colmap_output_en)
      {
        fout_points << "# 3D point list with one line of data per point\n";
        fout_points << "#  POINT_ID, X, Y, Z, R, G, B, ERROR\n";
        for (size_t i = 0; i < downsampled_cloud->size(); ++i) 
        {
            const auto& point = downsampled_cloud->points[i];
            fout_points << i << " "
                        << std::fixed << std::setprecision(6)
                        << point.x << " " << point.y << " " << point.z << " "
                        << static_cast<int>(point.r) << " "
                        << static_cast<int>(point.g) << " "
                        << static_cast<int>(point.b) << " "
                        << 0 << std::endl;
        }
      }
    }
    else
    {      
      const int intensity_pcd_rc = pcd_writer.writeBinary(raw_points_dir, *pcl_wait_save_intensity);
      if (offline_mode != "online" && intensity_pcd_rc != 0)
        throw std::runtime_error("failed writing intensity PCD: " + raw_points_dir +
                                 " (pcl rc=" + std::to_string(intensity_pcd_rc) + ")");
      std::cout << GREEN << "Raw point cloud data saved to: " << raw_points_dir 
                << " with point count: " << pcl_wait_save_intensity->points.size() << RESET << std::endl;
    }
  }
}

int LIVMapper::run(rclcpp::Node::SharedPtr &node)
{
  if (offline_mode == "recolor")
  {
    runOfflineRecolor();
    return 0;
  }
  // Persistent executor + bounded drain: the free spin_some() built a fresh
  // executor on every loop turn and only serviced ~1 queued message per
  // subscription, so at 200 Hz IMU the backlog grew faster than it drained
  // (seen as IMU lag/jumps and skipped frames). Draining ready work for up to
  // 2 ms per turn keeps the IMU queue empty without delaying mapping.
  // Idle pacing uses steady-clock sleep instead of rclcpp::Rate: Rate tracks
  // system time, and a backwards wall-clock step (seen on WSL2 every ~30 s)
  // made it sleep for the whole step (~2 s), stalling message intake.
  auto exec = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
  exec->add_node(this->node);
  while (rclcpp::ok()) 
  {
    exec->spin_some(std::chrono::milliseconds(2));
    if (!sync_packages(LidarMeasures)) 
    {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      continue;
    }
    handleFirstFrame();

    // ---- 坏帧护栏 ----
    // 判据对齐 Super-LIO Guard（frame_gap_guard_en / frame_gap_max=0.2 /
    // imu_cover_max=0.03 / max_consecutive=9）。窗口时间在 processImu 内会被
    // 改写（meas.last_lio_update_time = prop_end_time），必须先取窗再传播。
    // 跳过的包只丢 EKF 观测与建图，IMU 预传播照常推进（时间簿记不变）。
    ++guard_frame_num_;
    const EKF_STATE guard_flg = LidarMeasures.lio_vio_flg;
    const bool guard_was_initializing = p_imu->imu_need_init;
    const double guard_imu_head_gap = guard_imu_head_gap_;
    const double guard_imu_tail_gap = guard_imu_tail_gap_;
    processImu();
    bool guard_pass = true;
    if (guard_en_ && guard_flg == LIO && !guard_was_initializing && !p_imu->imu_need_init) {
      // cur_scan_real_gap_ 只在新雷达扫描的第一段非零；同扫描按图像切分
      // 的后续段不构成雷达丢帧，缺图也不会再制造跨扫描长窗口。
      const double lidar_gap = guard_cur_lidar_gap_;
      if (guard_cur_lidar_hdr_ >= 0.0 &&
          (lidar_gap > guard_frame_gap_max_ || guard_imu_head_gap > guard_imu_cover_max_ ||
           guard_imu_tail_gap > guard_imu_cover_max_)) {
        ++guard_consec_skip_;
        ++guard_skip_total_;
        guard_pass = false;
        if (guard_max_consecutive_ > 0 && guard_consec_skip_ >= guard_max_consecutive_) {
          // 安全阀：连续跳过过多时强制放行，避免雷达频率低于阈值时永久跳过。
          guard_pass = true;
          guard_consec_skip_ = 0;
          RCLCPP_WARN(this->node->get_logger(),
                      "[Guard] safety valve: forced pass after %d consecutive skips, total_skipped=%ld",
                      guard_max_consecutive_, guard_skip_total_);
        } else if (guard_consec_skip_ == 1 || guard_skip_total_ % 20 == 0) {
          RCLCPP_WARN(this->node->get_logger(),
                      "[Guard] skip untrusted frame: lidar_gap=%.1f ms, imu_head_gap=%.1f ms, imu_tail_gap=%.1f ms, consec=%d, total_skipped=%ld, win=[%.6f,%.6f], last_imu=%.6f, imu_n=%zu",
                      lidar_gap * 1000.0, guard_imu_head_gap * 1000.0,
                      guard_imu_tail_gap * 1000.0, guard_consec_skip_, guard_skip_total_,
                      guard_win_beg_, LidarMeasures.measures.back().lio_time,
                      last_consumed_imu_t_, LidarMeasures.measures.back().imu.size());
        }
      } else {
        guard_consec_skip_ = 0;
      }
    }
    if (guard_pass)
    {
      stateEstimationAndMapping();
      if (guard_flg == LIO)
      {
        ++lio_executed_total_;
        vio_isolated_ = false;
        if (lio_executed_total_ % 100 == 0)
        {
          RCLCPP_INFO(this->node->get_logger(),
                      "[Sync] LIO=%ld VIO accepted=%ld timeout_drop=%ld expired_drop=%ld guard_block=%ld guard_skip=%ld",
                      lio_executed_total_, vio_accepted_total_, vio_timeout_dropped_,
                      vio_expired_dropped_, vio_guard_blocked_, guard_skip_total_);
        }
      }
    }
    else if (guard_flg == LIO && vio_pending_)
    {
      // 不可信 LIO 的传播结果不能作为视觉初值；对应图像只跳过视觉观测，
      // 不影响后续雷达扫描继续执行 LIO。
      vio_pending_img_.release();
      vio_pending_time_ = -1.0;
      vio_pending_ = false;
      vio_isolated_ = true;
      ++vio_guard_blocked_;
    }
  }

  // Flush the last LIO segment if playback ends before its matching VIO frame.
  // Uncolored points are appended only when keep_uncolored_points is enabled;
  // otherwise the saved map must contain successfully colored points only.
  if (color_map_writer_ && !pcl_wait_pub->empty()) recordColorTask(-1.0, -1.0);
  if (pcd_save_en && img_en && pcd_save_interval < 0 && !pcl_wait_pub->empty())
  {
    if (keep_uncolored_points)
    {
      PointCloudXYZRGB::Ptr tail(new PointCloudXYZRGB());
      tail->reserve(pcl_wait_pub->size());
      if (save_color_intensity) color_intensity_save_.reserve(color_intensity_save_.size() + pcl_wait_pub->size());
      for (const auto &p : pcl_wait_pub->points)
      {
        PointTypeRGB rgb;
        rgb.x = p.x; rgb.y = p.y; rgb.z = p.z;
        rgb.r = rgb.g = rgb.b = 0;
        rgb.a = kUncoloredAlpha;
        tail->push_back(rgb);
        if (save_color_intensity) color_intensity_save_.push_back(p.intensity);
      }
      *pcl_wait_save += *tail;
    }
    PointCloudXYZI().swap(*pcl_wait_pub);
    pcl_w_wait_pub_queued_ = false;
    pcl_w_wait_pub_settled_ = false;
  }
  savePCD();
  if (color_map_writer_)
  {
    if (!color_map_writer_->close())
      throw std::runtime_error("failed finalizing color map");
    std::ofstream manifest(std::string(ROOT_DIR) + "Log/offline/manifest.txt", std::ios::out);
    manifest << "version 1\nstage livo_map\ntasks " << color_map_writer_->taskCount()
             << "\npoints " << color_map_writer_->pointCount()
             << "\nimage_width " << vio_manager->cam->width()
             << "\nimage_height " << vio_manager->cam->height()
             << "\ncamera_fx " << vio_manager->cam->fx()
             << "\ncamera_fy " << vio_manager->cam->fy()
             << "\ncamera_cx " << vio_manager->cam->cx()
             << "\ncamera_cy " << vio_manager->cam->cy()
             << "\nimg_time_scale " << img_time_scale
             << "\nimg_time_offset " << img_time_offset
             << "\nexposure_time_init " << exposure_time_init
             << "\ncolor_image_frame_offset " << color_image_frame_offset
             << "\nRcl";
    for (double v : cameraextrinR) manifest << ' ' << v;
    manifest << "\nPcl";
    for (double v : cameraextrinT) manifest << ' ' << v;
    manifest << "\nextR";
    for (double v : extrinR) manifest << ' ' << v;
    manifest << "\nextT";
    for (double v : extrinT) manifest << ' ' << v;
    manifest << "\ncolor_tasks color_tasks.bin\nvio_frames vio_frames.txt\n"
             << "dist_coeffs" << (cam_dist_coeffs.empty() ? 0 : cam_dist_coeffs.size());
    for (double v : cam_dist_coeffs) manifest << ' ' << v;
    manifest << "\nundistort_en " << (undistort_en ? 1 : 0)
             << "\nrolling_shutter_enable " << (rolling_shutter_enable ? 1 : 0)
             << "\nrs_tr_readout " << rs_tr_readout
             << "\nrs_anchor_factor " << rs_anchor_factor << '\n';
    vio_pose_log_.close();
    RCLCPP_INFO(this->node->get_logger(), "[Offline] map saved tasks=%llu points=%llu",
                static_cast<unsigned long long>(color_map_writer_->taskCount()),
                static_cast<unsigned long long>(color_map_writer_->pointCount()));
    color_map_writer_.reset();
  }
  return 0;
}

void LIVMapper::recordColorTask(double raw_image_time, double selected_image_time,
                                double fallback_image_time, bool pose_interpolated)
{
  if (!color_map_writer_ || !pcl_wait_pub) return;
  fl2_offline::ColorTask task;
  task.setIdentityPoses();
  task.id = color_task_id_++;
  task.image_raw_time = raw_image_time;
  task.image_time = selected_image_time;
  task.seg_time = LidarMeasures.last_lio_update_time;
  task.inv_expo_time = _state.inv_expo_time;
  task.Rcw = {color_Rcw_(0,0), color_Rcw_(0,1), color_Rcw_(0,2),
              color_Rcw_(1,0), color_Rcw_(1,1), color_Rcw_(1,2),
              color_Rcw_(2,0), color_Rcw_(2,1), color_Rcw_(2,2)};
  task.Pcw = {color_Pcw_.x(), color_Pcw_.y(), color_Pcw_.z()};
  task.Rwi = {_state.rot_end(0,0), _state.rot_end(0,1), _state.rot_end(0,2),
              _state.rot_end(1,0), _state.rot_end(1,1), _state.rot_end(1,2),
              _state.rot_end(2,0), _state.rot_end(2,1), _state.rot_end(2,2)};
  task.Pwi = {_state.pos_end.x(), _state.pos_end.y(), _state.pos_end.z()};
  task.source = LidarMeasures.lio_vio_flg == VIO ? 1u : 0u;
  if (pose_interpolated) task.source = 2u;
  task.width = vio_manager->cam->width();
  task.height = vio_manager->cam->height();
  task.flags = fallback_image_time > 0.0 ? 1u : 0u;
  task.points.reserve(pcl_wait_pub->size());
  for (const auto &p : pcl_wait_pub->points)
    task.points.push_back({p.x, p.y, p.z, p.intensity});
  std::string error;
  if (!color_map_writer_->writeTask(task, error))
    throw std::runtime_error(error);
  if (vio_pose_log_.is_open())
  {
    Eigen::Quaterniond q(_state.rot_end);
    vio_pose_log_ << std::fixed << std::setprecision(9)
                  << task.image_raw_time << ' ' << task.image_time << ' ' << task.seg_time << ' '
                  << task.inv_expo_time << ' ' << task.source << ' '
                  << task.Pwi[0] << ' ' << task.Pwi[1] << ' ' << task.Pwi[2] << ' '
                  << q.x() << ' ' << q.y() << ' ' << q.z() << ' ' << q.w();
    for (double v : task.Rcw) vio_pose_log_ << ' ' << v;
    vio_pose_log_ << '\n';
  }
}

bool LIVMapper::processNextRecolorTask(bool wait_for_image)
{
  if (recolor_cursor_ >= loaded_color_tasks_.size()) return false;
  recolor_task_ = &loaded_color_tasks_[recolor_cursor_];
  const auto &task = *recolor_task_;
  recolor_image_.release();
  if (task.image_raw_time > 0.0 && std::abs(task.image_raw_time - recolor_last_raw_time_) <= 1e-4)
    recolor_image_ = recolor_last_image_;
  img_buffer.clear();
  img_time_buffer.clear();
  img_raw_time_buffer.clear();
  if (depth_history_window > 0)
  {
    while (!depth_history_.empty() &&
           task.seg_time - depth_history_.front().time > depth_history_window)
      depth_history_.pop_front();
  }
  LidarMeasures.last_lio_update_time = task.seg_time;
  LidarMeasures.lio_vio_flg = task.source == 0u ? LIO : VIO;
  LidarMeasures.measures.clear();
  MeasureGroup measure;
  measure.lio_time = task.seg_time;
  measure.vio_time = task.image_time;
  measure.img_time = task.image_time;
  measure.img_raw_time = task.image_raw_time;
  LidarMeasures.measures.push_back(measure);
  PointCloudXYZI::Ptr cloud(new PointCloudXYZI());
  cloud->reserve(task.points.size());
  for (const auto &p : task.points)
  {
    PointType point;
    point.x = p.x; point.y = p.y; point.z = p.z; point.intensity = p.intensity;
    cloud->push_back(point);
  }
  *pcl_wait_pub = *cloud;
  *pcl_w_wait_pub = *cloud;
  pcl_w_wait_pub_queued_ = true;
  pcl_w_wait_pub_settled_ = false;
  const double expo = task.inv_expo_time;
  if (photometric_compensation && std::isfinite(expo) && expo > 1e-6 &&
      std::isfinite(recolor_median_inv_expo_) && recolor_median_inv_expo_ > 1e-6)
    // VIO photometric residual uses inv_expo * I. Align the current frame's
    // normalized intensity to the reference by multiplying by expo/ref.
    recolor_gain_ = std::clamp(expo / recolor_median_inv_expo_,
                               photometric_min_gain, photometric_max_gain);
  else
    recolor_gain_ = 1.0;

  const bool needs_image = task.image_raw_time > 0.0 || task.image_time > 0.0;
  const double deadline = this->node->now().seconds() + (wait_for_image ? 120.0 : 0.0);
  auto next_play_done_check = std::chrono::steady_clock::now();
  while (rclcpp::ok() && recolor_image_.empty() && needs_image)
  {
    rclcpp::spin_some(this->node);
    if (task.image_raw_time > 0.0)
    {
      auto exact = recolor_images_by_raw_.find(task.image_raw_time);
      if (exact != recolor_images_by_raw_.end()) recolor_image_ = exact->second;
      else if (task.raw_inferred)
      {
        auto next_raw = recolor_images_by_raw_.lower_bound(task.image_raw_time);
        auto best_raw = recolor_images_by_raw_.end();
        double best_dt = 0.02;
        for (auto it = next_raw; it != recolor_images_by_raw_.end() &&
             it->first <= task.image_raw_time + best_dt; ++it)
        {
          const double dt = std::abs(it->first - task.image_raw_time);
          if (dt <= best_dt) { best_dt = dt; best_raw = it; }
          break;
        }
        if (next_raw != recolor_images_by_raw_.begin())
        {
          auto prev_raw = std::prev(next_raw);
          const double dt = std::abs(prev_raw->first - task.image_raw_time);
          if (dt <= best_dt) best_raw = prev_raw;
        }
        if (best_raw != recolor_images_by_raw_.end()) recolor_image_ = best_raw->second;
      }
    }
    for (auto it = recolor_image_queue_.begin(); recolor_image_.empty() && it != recolor_image_queue_.end(); ++it)
    {
      const bool exact_raw = task.image_raw_time > 0.0 &&
          std::abs(it->raw_time - task.image_raw_time) <= (task.raw_inferred ? 0.02 : 1e-4);
      const bool corrected = std::abs(it->corrected_time + exposure_time_init +
          (rolling_shutter_enable ? (0.5 - rs_anchor_factor) * rs_tr_readout : 0.0) -
          task.image_time) <= 0.02;
      if (exact_raw || corrected)
      {
        recolor_image_ = it->image;
        recolor_last_image_ = it->image;
        recolor_last_raw_time_ = it->raw_time;
        while (recolor_image_queue_.begin() != it) recolor_image_queue_.pop_front();
        break;
      }
    }
    if (!recolor_image_.empty()) break;
    if (task.image_raw_time > 0.0)
    {
      auto next = recolor_images_by_raw_.lower_bound(task.image_raw_time - 0.05);
      if (next != recolor_images_by_raw_.end() && next->first > task.image_raw_time + 0.05)
        break;
    }
    if (!offline_play_done_file.empty() &&
        std::chrono::steady_clock::now() >= next_play_done_check)
    {
      std::ifstream done_file(offline_play_done_file);
      if (done_file.good()) recolor_play_drain_done_ = true;
      next_play_done_check = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    }
    if (recolor_play_drain_done_ || !wait_for_image ||
        this->node->now().seconds() > deadline) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  if (recolor_image_.empty())
  {
    // Let the common projection path account for missing imagery; it also
    // preserves uncolored points when that output mode is enabled.
    RCLCPP_WARN(this->node->get_logger(),
                "[Recolor] image unavailable task=%llu raw_t=%.9f corrected_t=%.6f",
                static_cast<unsigned long long>(task.id), task.image_raw_time, task.image_time);
    ++recolor_missing_image_count_;
  }
  publish_frame_world(pubLaserCloudFullRes, vio_manager);
  ++recolor_cursor_;
  recolor_task_ = nullptr;
  return true;
}

void LIVMapper::buildGlobalOcclusionIndex()
{
  global_map_chunks_.clear();
  if (!offline_global_occlusion || offline_recolor_mode == "global") return;
  constexpr double kChunk = 16.0;
  std::map<std::tuple<int, int, int>, size_t> lookup;
  size_t total = 0;
  for (const auto &task : loaded_color_tasks_)
  {
    total += task.points.size();
    for (const auto &p : task.points)
    {
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      const std::tuple<int, int, int> key(
          static_cast<int>(std::floor(p.x / kChunk)),
          static_cast<int>(std::floor(p.y / kChunk)),
          static_cast<int>(std::floor(p.z / kChunk)));
      auto [it, inserted] = lookup.emplace(key, global_map_chunks_.size());
      if (inserted)
      {
        GlobalMapChunk chunk;
        chunk.ix = std::get<0>(key); chunk.iy = std::get<1>(key); chunk.iz = std::get<2>(key);
        global_map_chunks_.push_back(std::move(chunk));
      }
      global_map_chunks_[it->second].points.push_back(p);
    }
  }
  RCLCPP_INFO(this->node->get_logger(), "[Offline] global occlusion index: %zu chunks, %zu points",
              global_map_chunks_.size(), total);
}

void LIVMapper::buildGlobalColorVoxels()
{
  global_color_voxels_.clear();
  global_mean_cells_.clear();
  global_voxel_chunks_.clear();
  global_voxel_size_ = offline_global_voxel_size;
  const bool enable_mean = self_recolor_active_ || offline_global_fusion != "best";
  if (enable_mean) global_mean_cells_.reserve(21000000);
  const size_t reserve_hint = std::min<size_t>(3000000, loaded_color_tasks_.size() * 700);
  global_color_voxels_.reserve(reserve_hint);
  for (const auto &task : loaded_color_tasks_)
  {
    for (const auto &p : task.points)
    {
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
      const double fx = std::floor(p.x / global_voxel_size_);
      const double fy = std::floor(p.y / global_voxel_size_);
      const double fz = std::floor(p.z / global_voxel_size_);
      constexpr double kMinCoord = -(1 << 20);
      constexpr double kMaxCoord = (1 << 20) - 1;
      if (fx < kMinCoord || fx > kMaxCoord || fy < kMinCoord || fy > kMaxCoord ||
          fz < kMinCoord || fz > kMaxCoord)
        throw std::runtime_error("global colour voxel coordinate outside supported map range");
      const int ix = static_cast<int>(fx);
      const int iy = static_cast<int>(fy);
      const int iz = static_cast<int>(fz);
      const int64_t key = globalVoxelKey(ix, iy, iz);
      auto [it, inserted] = global_color_voxels_.try_emplace(key);
      if (inserted)
      {
        auto &v = it->second;
        v.x = p.x; v.y = p.y; v.z = p.z; v.intensity = p.intensity;
        v.ix = ix; v.iy = iy; v.iz = iz;
      }
      if (enable_mean)
      {
        const int mx = static_cast<int>(std::floor(p.x / offline_mean_voxel_size));
        const int my = static_cast<int>(std::floor(p.y / offline_mean_voxel_size));
        const int mz = static_cast<int>(std::floor(p.z / offline_mean_voxel_size));
        const int64_t mkey = globalVoxelKey(mx, my, mz);
        auto [mit, minserted] = global_mean_cells_.try_emplace(mkey);
        if (minserted)
        {
          mit->second.x = p.x; mit->second.y = p.y; mit->second.z = p.z;
          it->second.mean_cells.push_back(mkey);
        }
      }
    }
  }
  std::map<std::tuple<int, int, int>, size_t> chunk_lookup;
  for (const auto &[key, v] : global_color_voxels_)
  {
    constexpr double kChunk = 16.0;
    const int cx = static_cast<int>(std::floor(v.x / kChunk));
    const int cy = static_cast<int>(std::floor(v.y / kChunk));
    const int cz = static_cast<int>(std::floor(v.z / kChunk));
    const std::tuple<int, int, int> ck(cx, cy, cz);
    auto [it, inserted] = chunk_lookup.emplace(ck, global_voxel_chunks_.size());
    if (inserted)
    {
      GlobalVoxelChunk chunk;
      chunk.ix = cx; chunk.iy = cy; chunk.iz = cz;
      global_voxel_chunks_.push_back(std::move(chunk));
    }
    global_voxel_chunks_[it->second].keys.push_back(key);
  }
  RCLCPP_INFO(this->node->get_logger(),
              "[Offline] global colour voxels: %zu at %.3f m (from %zu candidate observations)",
              global_color_voxels_.size(), global_voxel_size_,
              std::accumulate(loaded_color_tasks_.begin(), loaded_color_tasks_.end(), size_t(0),
                              [](size_t n, const auto &t) { return n + t.points.size(); }));
}

void LIVMapper::selectGlobalVoxelsForFrame(const V3D &camera_center)
{
  global_frame_voxel_ids_.clear();
  const double radius = offline_global_color_radius;
  const double radius_sq = radius * radius;
  const int range = std::max(1, static_cast<int>(std::ceil(radius / 16.0)));
  const int cx = static_cast<int>(std::floor(camera_center.x() / 16.0));
  const int cy = static_cast<int>(std::floor(camera_center.y() / 16.0));
  const int cz = static_cast<int>(std::floor(camera_center.z() / 16.0));
  global_frame_voxel_ids_.reserve(200000);
  for (const auto &chunk : global_voxel_chunks_)
  {
    if (std::abs(chunk.ix - cx) > range || std::abs(chunk.iy - cy) > range ||
        std::abs(chunk.iz - cz) > range) continue;
    for (const auto key : chunk.keys)
    {
      const auto &v = global_color_voxels_.at(key);
      const double dx = v.x - camera_center.x();
      const double dy = v.y - camera_center.y();
      const double dz = v.z - camera_center.z();
      if (dx * dx + dy * dy + dz * dz > radius_sq) continue;
      global_frame_voxel_ids_.push_back(key);
    }
  }
  ++global_color_candidates_;
}

void LIVMapper::accumulateGlobalColor(size_t point_index, const PointTypeRGB &color, double depth,
                                      float u, float v, int image_w, int image_h)
{
  if (point_index >= global_frame_voxel_ids_.size()) return;
  const int64_t key = global_frame_voxel_ids_[point_index];
  auto it = global_color_voxels_.find(key);
  if (it == global_color_voxels_.end()) return;
  auto &voxel = it->second;
  const float dx = (u - 0.5f * image_w) / std::max(1.0f, 0.5f * image_w);
  const float dy = (v - 0.5f * image_h) / std::max(1.0f, 0.5f * image_h);
  const double center = std::clamp(1.0 - 0.35 * (dx * dx + dy * dy), 0.35, 1.0);
  // Prefer central, reasonably close observations. All candidates reaching
  // here have already passed the same occlusion tests as the task mode.
  const double score = center / (1.0 + 0.05 * std::max(0.0, depth));
  if (score > voxel.best_score)
  {
    voxel.best_score = score;
    voxel.best_r = color.r; voxel.best_g = color.g; voxel.best_b = color.b;
    voxel.best_task = recolor_task_;
    voxel.best_gain = recolor_gain_;
  }
  const double w = score;
  voxel.weighted_r += w * color.r;
  voxel.weighted_g += w * color.g;
  voxel.weighted_b += w * color.b;
  voxel.weight_sum += w;
  ++voxel.observations;
  ++global_color_accepted_;
}

void LIVMapper::accumulateMeanCellsForVoxel(int64_t voxel_key, const M3D &Rcw, const V3D &Pcw,
                                            const cv::Mat &image, double gain,
                                            const cv::Mat &zmin, const cv::Mat &surface_depth,
                                            int image_w, int image_h)
{
  auto vit = global_color_voxels_.find(voxel_key);
  if (vit == global_color_voxels_.end()) return;
  for (const int64_t mkey : vit->second.mean_cells)
  {
    auto mit = global_mean_cells_.find(mkey);
    if (mit == global_mean_cells_.end()) continue;
    auto &cell = mit->second;
    const V3D pf = Rcw * V3D(cell.x, cell.y, cell.z) + Pcw;
    if (pf.z() <= 0.1) continue;
    const V2D pc = vio_manager->cam->world2cam(pf);
    if (!pc.allFinite() || pc.x() < 1.0 || pc.x() > image_w - 2.0 ||
        pc.y() < 1.0 || pc.y() > image_h - 2.0) continue;
    const int iu = static_cast<int>(pc.x()), iv = static_cast<int>(pc.y());
    const float zref = zmin.at<float>(iv, iu);
    const float threshold = zref + occlusion_depth_bias + occlusion_rel_depth_bias * zref;
    if (zref < std::numeric_limits<float>::max() * 0.5f && pf.z() > threshold) continue;
    if (occlusion_color_test && occlusion_surface_test)
    {
      const float surface_z = surface_depth.at<float>(iv, iu);
      if (std::isfinite(surface_z) && surface_z > 0.1f &&
          surface_z < std::numeric_limits<float>::max() * 0.5f &&
          pf.z() > surface_z + std::max(0.5f, 0.15f * surface_z))
        continue;
    }
    V3F pixel = vio_manager->getInterpolatedPixel(image, pc);
    if (photometric_compensation)
    {
      pixel[0] = std::clamp(pixel[0] * static_cast<float>(gain), 0.0f, 255.0f);
      pixel[1] = std::clamp(pixel[1] * static_cast<float>(gain), 0.0f, 255.0f);
      pixel[2] = std::clamp(pixel[2] * static_cast<float>(gain), 0.0f, 255.0f);
    }
    const double dx = (pc.x() - 0.5 * image_w) / std::max(1.0, 0.5 * image_w);
    const double dy = (pc.y() - 0.5 * image_h) / std::max(1.0, 0.5 * image_h);
    const double center = std::clamp(1.0 - 0.35 * (dx * dx + dy * dy), 0.35, 1.0);
    const double w = center / (1.0 + 0.05 * std::max(0.0, pf.z()));
    cell.weighted_r += w * pixel[2];
    cell.weighted_g += w * pixel[1];
    cell.weighted_b += w * pixel[0];
    cell.weight_sum += w;
    const uint32_t packed = (static_cast<uint32_t>(pixel[2]) << 16) |
                            (static_cast<uint32_t>(pixel[1]) << 8) |
                            static_cast<uint32_t>(pixel[0]);
    const uint32_t sample_index = cell.observations;
    if (offline_cell_color_stat == "median" || offline_cell_color_stat == "hybrid")
    {
      if (sample_index < cell.rgb_samples.size())
        cell.rgb_samples[sample_index] = packed;
      else if (sample_index % 8u == 0u)
        cell.rgb_samples[(sample_index / 8u) % cell.rgb_samples.size()] = packed;
    }
    ++cell.observations;
  }
}

void LIVMapper::accumulateSelfPointColor(const PointTypeRGB &color,
                                          const PointTypeRGB &world_point,
                                          double depth, float u, float v,
                                          int image_w, int image_h)
{
  const double cell_size = offline_mean_voxel_size;
  const int cx = static_cast<int>(std::floor(world_point.x / cell_size));
  const int cy = static_cast<int>(std::floor(world_point.y / cell_size));
  const int cz = static_cast<int>(std::floor(world_point.z / cell_size));
  const double dx = (u - 0.5f * image_w) / std::max(1.0f, 0.5f * image_w);
  const double dy = (v - 0.5f * image_h) / std::max(1.0f, 0.5f * image_h);
  const double center = std::clamp(1.0 - 0.35 * (dx * dx + dy * dy), 0.35, 1.0);
  const double w = center / (1.0 + 0.05 * std::max(0.0, depth));
  const int64_t mkey = globalVoxelKey(cx, cy, cz);
  auto mit = global_mean_cells_.find(mkey);
  if (mit == global_mean_cells_.end()) return;
  auto &cell = mit->second;
  cell.weighted_r += w * color.r;
  cell.weighted_g += w * color.g;
  cell.weighted_b += w * color.b;
  cell.weight_sum += w;
  ++cell.observations;

  const double voxel_size = offline_global_voxel_size;
  const int vx = static_cast<int>(std::floor(world_point.x / voxel_size));
  const int vy = static_cast<int>(std::floor(world_point.y / voxel_size));
  const int vz = static_cast<int>(std::floor(world_point.z / voxel_size));
  auto vit = global_color_voxels_.find(globalVoxelKey(vx, vy, vz));
  if (vit == global_color_voxels_.end()) return;
  auto &voxel = vit->second;
  voxel.weighted_r += w * color.r;
  voxel.weighted_g += w * color.g;
  voxel.weighted_b += w * color.b;
  voxel.weight_sum += w;
  ++voxel.observations;
}

void LIVMapper::saveSelfColorCloud()
{
  PointCloudXYZRGB cells;
  cells.reserve(global_mean_cells_.size());
  size_t observed_cells = 0;
  size_t fallback_cells = 0;
  for (const auto &[vkey, voxel] : global_color_voxels_)
  {
    const bool voxel_has_color = voxel.weight_sum > 0.0 && voxel.observations > 0;
    uint8_t vr = 0, vg = 0, vb = 0;
    if (voxel_has_color)
    {
      vr = static_cast<uint8_t>(std::clamp(voxel.weighted_r / voxel.weight_sum + 0.5, 0.0, 255.0));
      vg = static_cast<uint8_t>(std::clamp(voxel.weighted_g / voxel.weight_sum + 0.5, 0.0, 255.0));
      vb = static_cast<uint8_t>(std::clamp(voxel.weighted_b / voxel.weight_sum + 0.5, 0.0, 255.0));
    }
    for (const int64_t mkey : voxel.mean_cells)
    {
      auto mit = global_mean_cells_.find(mkey);
      if (mit == global_mean_cells_.end()) continue;
      const auto &cell = mit->second;
      PointTypeRGB p;
      p.x = cell.x; p.y = cell.y; p.z = cell.z;
      if (cell.observations > 0 && cell.weight_sum > 0.0)
      {
        p.r = static_cast<uint8_t>(std::clamp(cell.weighted_r / cell.weight_sum + 0.5, 0.0, 255.0));
        p.g = static_cast<uint8_t>(std::clamp(cell.weighted_g / cell.weight_sum + 0.5, 0.0, 255.0));
        p.b = static_cast<uint8_t>(std::clamp(cell.weighted_b / cell.weight_sum + 0.5, 0.0, 255.0));
        ++observed_cells;
      }
      else if (voxel_has_color)
      {
        p.r = vr; p.g = vg; p.b = vb;
        ++fallback_cells;
      }
      else
      {
        continue;
      }
      p.a = kColorSampledAlpha;
      cells.push_back(p);
    }
  }
  const std::string dir = std::string(ROOT_DIR) + "Log/pcd/";
  std::filesystem::create_directories(dir);
  auto write = [&](const std::string &name, const PointCloudXYZRGB &cloud) {
    if (cloud.empty()) return;
    pcl::PCDWriter writer;
    const int rc = writer.writeBinary(dir + name, cloud);
    if (rc != 0) throw std::runtime_error("failed writing self colour PCD " + name);
    RCLCPP_INFO(this->node->get_logger(), "[Offline] self PCD %s points=%zu",
                name.c_str(), cloud.size());
  };
  write("global_color_self.pcd", cells);
  if (offline_global_export_raw && self_raw_cloud_ && !self_raw_cloud_->empty())
    write("global_color_self_raw.pcd", *self_raw_cloud_);
  RCLCPP_INFO(this->node->get_logger(),
              "[Offline] self colour: observed cells=%zu fallback cells=%zu total cells=%zu raw points=%zu",
              observed_cells, fallback_cells, global_mean_cells_.size(),
              self_raw_cloud_ ? self_raw_cloud_->size() : size_t(0));
  if (self_raw_cloud_) self_raw_cloud_.reset();
}

// Hybrid export: keep the sharp per-point best-view colour except where it
// diverges strongly from the multi-view consensus (weighted mean). Requiring a
// high spatial step was too strict: the wrong dark samples caused by occluded
// ground/car-body visibility holes are spatially coherent (low gradient), so
// they survived as large dark patches. Any cell or voxel whose best-view
// colour deviates from the multi-view mean by kHybridDivThreshold is replaced
// with that mean, which is dominated by the bright consistent views.
constexpr int kHybridDivThreshold = 48;

void LIVMapper::computeHybridCellColors()
{

  // Pass A: sample each cell centre with its owning voxel's best view.
  for (const auto &[key, v] : global_color_voxels_)
  {
    if (v.mean_cells.empty() || !(v.best_task && v.best_task->image_raw_time > 0.0)) continue;
    auto image_it = recolor_images_by_raw_.find(v.best_task->image_raw_time);
    if (image_it == recolor_images_by_raw_.end() || image_it->second.empty()) continue;
    const auto &t = *v.best_task;
    const M3D R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(t.Rcw.data());
    const V3D P(t.Pcw[0], t.Pcw[1], t.Pcw[2]);
    for (const int64_t mkey : v.mean_cells)
    {
      auto mit = global_mean_cells_.find(mkey);
      if (mit == global_mean_cells_.end()) continue;
      auto &cell = mit->second;
      const V3D pf = R * V3D(cell.x, cell.y, cell.z) + P;
      if (pf.z() <= 0.1) continue;
      const V2D pc = vio_manager->cam->world2cam(pf);
      if (!pc.allFinite() || pc.x() < 0.0 || pc.y() < 0.0 ||
          pc.x() > image_it->second.cols - 1 || pc.y() > image_it->second.rows - 1)
        continue;
      V3F pixel = vio_manager->getInterpolatedPixel(image_it->second, pc);
      if (photometric_compensation)
      {
        pixel[0] = std::clamp(pixel[0] * static_cast<float>(v.best_gain), 0.0f, 255.0f);
        pixel[1] = std::clamp(pixel[1] * static_cast<float>(v.best_gain), 0.0f, 255.0f);
        pixel[2] = std::clamp(pixel[2] * static_cast<float>(v.best_gain), 0.0f, 255.0f);
      }
      cell.best_rgb = (static_cast<uint32_t>(pixel[2]) << 16) |
                      (static_cast<uint32_t>(pixel[1]) << 8) |
                      static_cast<uint32_t>(pixel[0]);
      cell.best_observations = 1;
    }
  }

  // Pass B: replace cells whose best-view colour is a strong outlier against
  // the multi-view weighted-mean consensus; write the final colour back into
  // best_rgb so exports need a single lookup.
  size_t hybrid_fallback_cells = 0;
  for (auto &[key, cell] : global_mean_cells_)
  {
    (void)key;
    if (cell.best_observations == 0 || cell.weight_sum <= 0.0) continue;
    const uint8_t mr = static_cast<uint8_t>(
        std::clamp(std::lround(cell.weighted_r / cell.weight_sum), 0L, 255L));
    const uint8_t mg = static_cast<uint8_t>(
        std::clamp(std::lround(cell.weighted_g / cell.weight_sum), 0L, 255L));
    const uint8_t mb = static_cast<uint8_t>(
        std::clamp(std::lround(cell.weighted_b / cell.weight_sum), 0L, 255L));
    const int div = std::max({std::abs(static_cast<int>((cell.best_rgb >> 16) & 0xff) - static_cast<int>(mr)),
                              std::abs(static_cast<int>((cell.best_rgb >> 8) & 0xff) - static_cast<int>(mg)),
                              std::abs(static_cast<int>(cell.best_rgb & 0xff) - static_cast<int>(mb))});
    if (div >= kHybridDivThreshold)
    {
      cell.hybrid_fallback = 1;
      cell.best_rgb = (static_cast<uint32_t>(mr) << 16) |
                      (static_cast<uint32_t>(mg) << 8) |
                      static_cast<uint32_t>(mb);
      ++hybrid_fallback_cells;
    }
  }

  // Pass C: apply the same consensus guard to the 5 cm voxel best colours so
  // the best-view cloud does not keep coherent through-window / occluded dark
  // patches.
  size_t voxel_consensus_replaced = 0;
  for (auto &[key, v] : global_color_voxels_)
  {
    (void)key;
    if (v.weight_sum <= 0.0) continue;
    const uint8_t mr = static_cast<uint8_t>(
        std::clamp(std::lround(v.weighted_r / v.weight_sum), 0L, 255L));
    const uint8_t mg = static_cast<uint8_t>(
        std::clamp(std::lround(v.weighted_g / v.weight_sum), 0L, 255L));
    const uint8_t mb = static_cast<uint8_t>(
        std::clamp(std::lround(v.weighted_b / v.weight_sum), 0L, 255L));
    const int div = std::max({std::abs(static_cast<int>(v.best_r) - static_cast<int>(mr)),
                              std::abs(static_cast<int>(v.best_g) - static_cast<int>(mg)),
                              std::abs(static_cast<int>(v.best_b) - static_cast<int>(mb))});
    if (div >= kHybridDivThreshold)
    {
      v.best_r = mr;
      v.best_g = mg;
      v.best_b = mb;
      ++voxel_consensus_replaced;
    }
  }
  RCLCPP_INFO(this->node->get_logger(),
              "[Offline] hybrid: div>=%d; fallback cells %zu / %zu; voxel consensus replaced %zu / %zu",
              kHybridDivThreshold,
              hybrid_fallback_cells, global_mean_cells_.size(),
              voxel_consensus_replaced, global_color_voxels_.size());
}

void LIVMapper::saveGlobalColorCloud()
{
  if (offline_cell_color_stat == "hybrid") computeHybridCellColors();
  PointCloudXYZRGB best;
  PointCloudXYZRGB mean;
  best.reserve(global_color_voxels_.size());
  if (offline_global_fusion != "best") mean.reserve(global_mean_cells_.size());
  size_t colored = 0;
  for (const auto &[key, v] : global_color_voxels_)
  {
    if (v.observations == 0 && !offline_global_keep_uncolored) continue;
    PointTypeRGB p;
    p.x = v.x; p.y = v.y; p.z = v.z;
    p.a = v.observations > 0 ? kColorSampledAlpha : kUncoloredAlpha;
    if (v.observations > 0)
    {
      ++colored;
      p.r = v.best_r; p.g = v.best_g; p.b = v.best_b;
    }
    else p.r = p.g = p.b = 0;
    if (offline_global_fusion == "both" || offline_global_fusion == "best") best.push_back(p);
  }
  size_t mean_colored = 0;
  if (offline_global_fusion != "best")
  {
    for (const auto &[key, cell] : global_mean_cells_)
    {
      if (cell.observations == 0) continue;
      PointTypeRGB p;
      p.x = cell.x; p.y = cell.y; p.z = cell.z;
      p.a = cell.observations > 0 ? kColorSampledAlpha : kUncoloredAlpha;
      if (cell.observations > 0)
      {
        ++mean_colored;
        const size_t count = std::min<size_t>(cell.observations, cell.rgb_samples.size());
        if (offline_cell_color_stat == "median" || offline_cell_color_stat == "hybrid")
        {
          std::array<uint8_t, 7> rr{}, gg{}, bb{};
          for (size_t i = 0; i < count; ++i)
          {
            rr[i] = (cell.rgb_samples[i] >> 16) & 0xff;
            gg[i] = (cell.rgb_samples[i] >> 8) & 0xff;
            bb[i] = cell.rgb_samples[i] & 0xff;
          }
          const size_t mid = count / 2;
          std::nth_element(rr.begin(), rr.begin() + mid, rr.begin() + count);
          std::nth_element(gg.begin(), gg.begin() + mid, gg.begin() + count);
          std::nth_element(bb.begin(), bb.begin() + mid, bb.begin() + count);
          if (offline_cell_color_stat == "median" || cell.best_observations == 0 || count == 0)
          {
            p.r = rr[mid]; p.g = gg[mid]; p.b = bb[mid];
          }
          else
          {
            // Hybrid final colour: consensus (median) where fallback was
            // triggered, otherwise the sharp best-view sample.
            p.r = (cell.best_rgb >> 16) & 0xff;
            p.g = (cell.best_rgb >> 8) & 0xff;
            p.b = cell.best_rgb & 0xff;
          }
        }
        else
        {
          p.r = static_cast<uint8_t>(std::clamp(cell.weighted_r / cell.weight_sum + 0.5, 0.0, 255.0));
          p.g = static_cast<uint8_t>(std::clamp(cell.weighted_g / cell.weight_sum + 0.5, 0.0, 255.0));
          p.b = static_cast<uint8_t>(std::clamp(cell.weighted_b / cell.weight_sum + 0.5, 0.0, 255.0));
        }
      }
      else p.r = p.g = p.b = 0;
      mean.push_back(p);
    }
    RCLCPP_INFO(this->node->get_logger(), "[Offline] cell color stat=%s; cells %.4f m: %zu colored / %zu total",
                offline_cell_color_stat.c_str(), offline_mean_voxel_size,
                mean_colored, global_mean_cells_.size());
  }
  const std::string dir = std::string(ROOT_DIR) + "Log/pcd/";
  std::filesystem::create_directories(dir);
  auto write = [&](const std::string &name, const PointCloudXYZRGB &cloud) {
    if (cloud.empty()) return;
    pcl::PCDWriter writer;
    const int rc = writer.writeBinary(dir + name, cloud);
    if (rc != 0) throw std::runtime_error("failed writing global colour PCD " + name);
    RCLCPP_INFO(this->node->get_logger(), "[Offline] global PCD %s points=%zu",
                name.c_str(), cloud.size());
  };
  if (offline_global_fusion == "both" || offline_global_fusion == "best")
    write("global_color_best.pcd", best);
  if (offline_global_fusion == "both" || offline_global_fusion == "mean")
  {
    std::string mean_name;
    if (offline_cell_color_stat == "median") mean_name = "global_color_median.pcd";
    else if (offline_cell_color_stat == "hybrid") mean_name = "global_color_hybrid.pcd";
    else mean_name = "global_color_mean.pcd";
    write(mean_name, mean);
  }
  if (offline_global_export_raw)
  {
    PointCloudXYZRGB raw_best;
    PointCloudXYZRGB raw_mean;
    raw_best.reserve(colored * 2);
    raw_mean.reserve(colored * 2);
    size_t raw_bilinear_samples = 0;
    size_t raw_fallback_samples = 0;
    for (const auto &task : loaded_color_tasks_)
    {
      for (const auto &p : task.points)
      {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        const double fx = std::floor(p.x / global_voxel_size_);
        const double fy = std::floor(p.y / global_voxel_size_);
        const double fz = std::floor(p.z / global_voxel_size_);
        const auto it = global_color_voxels_.find(globalVoxelKey(
            static_cast<int>(fx), static_cast<int>(fy), static_cast<int>(fz)));
        if (it == global_color_voxels_.end() || it->second.observations == 0) continue;
        const auto &v = it->second;
        PointTypeRGB q;
        q.x = p.x; q.y = p.y; q.z = p.z; q.a = kColorSampledAlpha;
        if (offline_global_fusion == "both" || offline_global_fusion == "best")
        {
          bool sampled = false;
          if (v.best_task && v.best_task->image_raw_time > 0.0)
          {
            auto image_it = recolor_images_by_raw_.find(v.best_task->image_raw_time);
            if (image_it != recolor_images_by_raw_.end() && !image_it->second.empty())
            {
              const auto &t = *v.best_task;
              const M3D R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(t.Rcw.data());
              const V3D P(t.Pcw[0], t.Pcw[1], t.Pcw[2]);
              const V3D pf = R * V3D(p.x, p.y, p.z) + P;
              if (pf.z() > 0.1)
              {
                const V2D pc = vio_manager->cam->world2cam(pf);
                if (pc.allFinite() && pc.x() >= 0.0 && pc.y() >= 0.0 &&
                    pc.x() <= image_it->second.cols - 1 &&
                    pc.y() <= image_it->second.rows - 1)
                {
                  V3F pixel = vio_manager->getInterpolatedPixel(image_it->second, pc);
                  if (photometric_compensation)
                  {
                    pixel[0] = std::clamp(pixel[0] * static_cast<float>(v.best_gain), 0.0f, 255.0f);
                    pixel[1] = std::clamp(pixel[1] * static_cast<float>(v.best_gain), 0.0f, 255.0f);
                    pixel[2] = std::clamp(pixel[2] * static_cast<float>(v.best_gain), 0.0f, 255.0f);
                  }
                  q.r = pixel[2]; q.g = pixel[1]; q.b = pixel[0];
                  sampled = true;
                  ++raw_bilinear_samples;
                }
              }
            }
          }
          if (!sampled)
          {
            q.r = v.best_r; q.g = v.best_g; q.b = v.best_b;
            ++raw_fallback_samples;
          }
          if (offline_cell_color_stat == "hybrid")
          {
            const double cmx = std::floor(p.x / offline_mean_voxel_size);
            const double cmy = std::floor(p.y / offline_mean_voxel_size);
            const double cmz = std::floor(p.z / offline_mean_voxel_size);
            auto mit = global_mean_cells_.find(globalVoxelKey(
                static_cast<int>(cmx), static_cast<int>(cmy), static_cast<int>(cmz)));
            if (mit != global_mean_cells_.end() && mit->second.hybrid_fallback)
            {
              const uint32_t c = mit->second.best_rgb;
              q.r = (c >> 16) & 0xff; q.g = (c >> 8) & 0xff; q.b = c & 0xff;
            }
          }
          raw_best.push_back(q);
        }
        // raw_mean requires retaining every selected view for per-point
        // reprojection. Until then only raw_best is exported at raw resolution.
      }
    }
    RCLCPP_INFO(this->node->get_logger(),
                "[Offline] raw best bilinear samples=%zu fallback=%zu",
                raw_bilinear_samples, raw_fallback_samples);
    if (offline_global_fusion == "both" || offline_global_fusion == "best")
      write("global_color_raw_best.pcd", raw_best);
    if (offline_global_fusion == "both" || offline_global_fusion == "mean")
      RCLCPP_WARN(this->node->get_logger(),
                  "[Offline] raw mean export is disabled; use voxel mean or raw best bilinear");
  }
  recolor_colored_total_ = colored;
  recolor_uncolored_total_ = global_color_voxels_.size() - colored;
}

void LIVMapper::runOfflineRecolor()
{
  const std::string path = offline_source_map_dir_ + "/color_tasks.bin";
  std::string error;
  if (!fl2_offline::ColorMapReader::read(path, loaded_color_tasks_, error))
    throw std::runtime_error(error);
  if (loaded_color_tasks_.empty()) throw std::runtime_error("offline color map has no tasks");
  // Compatibility with early complete maps: LIO borrowed an already consumed
  // image but raw was recovered from a queue that no longer contained it.
  // Recover the local fixed/TD mapping image_time-raw from nearby records.
  size_t inferred_raw_count = 0;
  for (size_t i = 0; i < loaded_color_tasks_.size(); ++i)
  {
    auto &task = loaded_color_tasks_[i];
    if (task.image_raw_time > 0.0 || task.image_time <= 0.0 || task.source != 0u) continue;
    constexpr size_t kMaxNeighborDistance = 64;
    size_t prev = i, next = i + 1;
    while (prev > 0 && i - prev < kMaxNeighborDistance)
    {
      --prev;
      const auto &candidate = loaded_color_tasks_[prev];
      if (candidate.image_raw_time > 0.0 && candidate.image_time > 0.0) break;
    }
    if (prev < i && !(loaded_color_tasks_[prev].image_raw_time > 0.0 &&
                      loaded_color_tasks_[prev].image_time > 0.0)) prev = i;
    while (next < loaded_color_tasks_.size() && next - i <= kMaxNeighborDistance)
    {
      const auto &candidate = loaded_color_tasks_[next];
      if (candidate.image_raw_time > 0.0 && candidate.image_time > 0.0) break;
      ++next;
    }
    if (next >= loaded_color_tasks_.size() ||
        !(loaded_color_tasks_[next].image_raw_time > 0.0 &&
          loaded_color_tasks_[next].image_time > 0.0)) next = loaded_color_tasks_.size();
    double delta = 0.0;
    if (prev < i && next < loaded_color_tasks_.size())
    {
      const double d0 = loaded_color_tasks_[prev].image_time - loaded_color_tasks_[prev].image_raw_time;
      const double d1 = loaded_color_tasks_[next].image_time - loaded_color_tasks_[next].image_raw_time;
      const double a = static_cast<double>(i - prev) / static_cast<double>(next - prev);
      delta = (1.0 - a) * d0 + a * d1;
    }
    else if (prev < i)
      delta = loaded_color_tasks_[prev].image_time - loaded_color_tasks_[prev].image_raw_time;
    else if (next < loaded_color_tasks_.size())
      delta = loaded_color_tasks_[next].image_time - loaded_color_tasks_[next].image_raw_time;
    else
      continue;
    task.image_raw_time = task.image_time - delta;
    task.raw_inferred = true;
    ++inferred_raw_count;
  }
  std::vector<double> exposures;
  exposures.reserve(loaded_color_tasks_.size());
  for (const auto &task : loaded_color_tasks_)
    if (std::isfinite(task.inv_expo_time) && task.inv_expo_time > 1e-6)
      exposures.push_back(task.inv_expo_time);
  if (!exposures.empty())
  {
    std::sort(exposures.begin(), exposures.end());
    recolor_median_inv_expo_ = exposures[exposures.size() / 2];
  }
  if (photometric_reference_inv_expo > 1e-6)
    recolor_median_inv_expo_ = photometric_reference_inv_expo;
  const bool global_mode = offline_recolor_mode == "global";
  const bool self_mode = offline_recolor_mode == "self";
  self_recolor_active_ = self_mode;
  if (global_mode || self_mode) buildGlobalColorVoxels();
  if (self_mode)
  {
    self_raw_cloud_.reset(new PointCloudXYZRGB());
    self_raw_cloud_->reserve(8000000);
  }
  buildGlobalOcclusionIndex();
  RCLCPP_INFO(this->node->get_logger(),
              "[Offline] recolor loaded %zu tasks, %zu points, mode=%s reference_inv_expo=%.9f photometric=%d global_occ=%d",
              loaded_color_tasks_.size(),
              std::accumulate(loaded_color_tasks_.begin(), loaded_color_tasks_.end(), size_t(0),
                              [](size_t n, const auto &t) { return n + t.points.size(); }),
              offline_recolor_mode.c_str(), recolor_median_inv_expo_,
              photometric_compensation ? 1 : 0, offline_global_occlusion ? 1 : 0);
  if (inferred_raw_count > 0)
    RCLCPP_WARN(this->node->get_logger(),
                "[Offline] inferred raw stamps for %zu legacy borrowed-image tasks",
                inferred_raw_count);
  if (offline_only_inferred_raw)
  {
    std::vector<fl2_offline::ColorTask> selected;
    selected.reserve(inferred_raw_count);
    for (auto &task : loaded_color_tasks_)
      if (task.raw_inferred)
      {
        task.original_id = task.id;
        selected.push_back(std::move(task));
      }
    loaded_color_tasks_ = std::move(selected);
    if (loaded_color_tasks_.empty())
      throw std::runtime_error("offline.only_inferred_raw requested but no inferred-raw tasks");
    RCLCPP_WARN(this->node->get_logger(),
                "[Offline] recovery mode: reproject %zu inferred-raw tasks only",
                loaded_color_tasks_.size());
  }
  if (global_mode && offline_global_dedup_images)
  {
    std::unordered_map<int64_t, size_t> best_by_raw;
    auto rank = [](const fl2_offline::ColorTask &t) {
      return t.source == 1u ? 2 : (t.source == 2u ? 1 : 0);
    };
    for (size_t i = 0; i < loaded_color_tasks_.size(); ++i)
    {
      const auto &t = loaded_color_tasks_[i];
      if (t.image_raw_time <= 0.0) continue;
      const int64_t raw_key = static_cast<int64_t>(std::llround(t.image_raw_time * 1e6));
      auto [it, inserted] = best_by_raw.emplace(raw_key, i);
      if (!inserted && rank(t) > rank(loaded_color_tasks_[it->second]))
      {
        global_skip_task_ids_.insert(loaded_color_tasks_[it->second].id);
        it->second = i;
      }
      else if (!inserted) global_skip_task_ids_.insert(t.id);
    }
  }
  global_color_active_ = global_mode;
  recolor_active_ = true;
  while (rclcpp::ok() && recolor_cursor_ < loaded_color_tasks_.size())
  {
    // Keep spinning between tasks so images queued by the ROS executor are
    // moved into the offline queue even when no task is currently waiting.
    rclcpp::spin_some(this->node);
    const auto &next_task = loaded_color_tasks_[recolor_cursor_];
    if (global_mode && global_skip_task_ids_.count(next_task.id))
    {
      ++global_color_duplicate_images_;
      ++recolor_cursor_;
      continue;
    }
    processNextRecolorTask(true);
  }
  recolor_active_ = false;
  global_color_active_ = false;
  if (recolor_cursor_ != loaded_color_tasks_.size())
    throw std::runtime_error("recolour interrupted after " + std::to_string(recolor_cursor_) +
                             "/" + std::to_string(loaded_color_tasks_.size()) + " tasks");
  if (global_mode) saveGlobalColorCloud();
  else if (self_mode) saveSelfColorCloud();
  else savePCD();
  std::ofstream summary(std::string(ROOT_DIR) + "Log/offline_recolor_summary.txt", std::ios::out);
  if (!summary) throw std::runtime_error("cannot write offline recolor summary");
  summary << "status " << (recolor_missing_image_count_ == 0 ? "success" : "completed_with_missing_images")
          << "\nmode " << offline_recolor_mode
          << "\ncell_color_stat " << offline_cell_color_stat
          << "\nmean_voxel_size " << offline_mean_voxel_size
          << "\ntasks " << recolor_cursor_ << "\nimages " << recolor_image_count_
          << "\nmissing_images " << recolor_missing_image_count_
          << "\ncolored " << recolor_colored_total_
          << "\nuncolored " << recolor_uncolored_total_
          << "\nreference_inv_expo " << recolor_median_inv_expo_
          << "\nglobal_occ_projected " << global_occ_projected_total_;
  if (global_mode)
    summary << "\nvoxels " << global_color_voxels_.size()
            << "\ncolor_observations " << global_color_accepted_
            << "\nduplicate_image_tasks_skipped " << global_color_duplicate_images_;
  if (self_mode)
  {
    size_t observed_cells = 0;
    for (const auto &[key, cell] : global_mean_cells_)
      if (cell.observations > 0) ++observed_cells;
    summary << "\nvoxels " << global_color_voxels_.size()
            << "\ncells " << global_mean_cells_.size()
            << "\nself_observed_cells " << observed_cells;
  }
  summary << "\n";
  RCLCPP_INFO(this->node->get_logger(),
              "[Offline] recolor done tasks=%zu missing_images=%zu colored=%llu uncolored=%llu",
              recolor_cursor_, recolor_missing_image_count_,
              static_cast<unsigned long long>(recolor_colored_total_),
              static_cast<unsigned long long>(recolor_uncolored_total_));
}

bool LIVMapper::interpolateLioColorPose(double t, M3D &Rwi, V3D &Pwi) const
{
  if (color_lio_pose_history_.size() < 2) return false;
  const auto &last = color_lio_pose_history_.back();
  if (t > last.t + 1e-6 || t < color_lio_pose_history_.front().t - 1e-6) return false;

  auto upper = color_lio_pose_history_.begin();
  while (upper != color_lio_pose_history_.end() && upper->t < t) ++upper;
  if (upper == color_lio_pose_history_.end() || upper == color_lio_pose_history_.begin())
  {
    if (upper != color_lio_pose_history_.end() && std::abs(upper->t - t) < 1e-6)
    {
      Rwi = upper->R;
      Pwi = upper->p;
      return true;
    }
    return false;
  }
  auto lower = upper - 1;
  const double dt = upper->t - lower->t;
  if (dt <= 1e-6 || dt > color_pose_interp_max_gap) return false;
  const double a = std::max(0.0, std::min(1.0, (t - lower->t) / dt));
  const M3D dR = lower->R.transpose() * upper->R;
  const double angle = std::acos(std::max(-1.0, std::min(1.0, (dR.trace() - 1.0) * 0.5)));
  if (!std::isfinite(angle) || angle > 0.35) return false;  // >20 deg over one gap: likely a jump.
  const V3D w = angle > 1e-8 ? V3D(0.5 * angle * (dR(2, 1) - dR(1, 2)) / std::sin(angle),
                                   0.5 * angle * (dR(0, 2) - dR(2, 0)) / std::sin(angle),
                                   0.5 * angle * (dR(1, 0) - dR(0, 1)) / std::sin(angle))
                             : V3D::Zero();
  Rwi = lower->R * Exp(V3D(a * w));
  Eigen::Quaterniond qr(Rwi);
  qr.normalize();
  Rwi = qr.toRotationMatrix();
  Pwi = (1.0 - a) * lower->p + a * upper->p;
  return true;
}

bool LIVMapper::selectColorImageByOffset(double base_t, cv::Mat &selected, double &selected_t,
                                          double *selected_raw_t)
{
  selected.release();
  selected_t = -1.0;
  if (selected_raw_t) *selected_raw_t = -1.0;
  if (color_image_frame_offset == 0) return false;
  if (base_t <= 0.0)
  {
    ++color_image_shift_missing_total_;
    return false;
  }

  std::lock_guard<std::mutex> lock(mtx_buffer);
  if (color_image_history_.empty())
  {
    ++color_image_shift_missing_total_;
    return false;
  }

  size_t base_i = 0;
  double best_dt = std::numeric_limits<double>::max();
  for (size_t i = 0; i < color_image_history_.size(); ++i)
  {
    const double dt = std::abs(color_image_history_[i].t - base_t);
    if (dt < best_dt)
    {
      best_dt = dt;
      base_i = i;
    }
  }
  // The base image itself must be in this same received-frame history.
  if (best_dt > 0.02)
  {
    ++color_image_shift_missing_total_;
    if (color_image_shift_missing_total_ <= 10 || color_image_shift_missing_total_ % 200 == 0)
      RCLCPP_WARN(this->node->get_logger(),
                  "[ColorImage] base image not in history: base=%.6f nearest_dt=%.4f k=%d missing=%ld",
                  base_t, best_dt, color_image_frame_offset, color_image_shift_missing_total_);
    return false;
  }

  const long target = static_cast<long>(base_i) + color_image_frame_offset;
  if (target < 0 || target >= static_cast<long>(color_image_history_.size()))
  {
    ++color_image_shift_missing_total_;
    if (color_image_shift_missing_total_ <= 10 || color_image_shift_missing_total_ % 200 == 0)
      RCLCPP_WARN(this->node->get_logger(),
                  "[ColorImage] requested frame unavailable: base=%.6f base_index=%zu k=%d history=%zu missing=%ld",
                  base_t, base_i, color_image_frame_offset, color_image_history_.size(),
                  color_image_shift_missing_total_);
    return false;
  }

  const auto &sample = color_image_history_[static_cast<size_t>(target)];
  if (sample.image.empty())
  {
    ++color_image_shift_missing_total_;
    return false;
  }
  selected = sample.image.clone();
  selected_t = sample.t;
  if (selected_raw_t) *selected_raw_t = sample.raw_t;
  ++color_image_shift_applied_total_;
  if (color_image_shift_applied_total_ <= 10 || color_image_shift_applied_total_ % 200 == 0)
    RCLCPP_INFO(this->node->get_logger(),
                "[ColorImage] base=%.6f selected=%.6f dt=%+.4f k=%d ok=%ld missing=%ld",
                base_t, selected_t, selected_t - base_t, color_image_frame_offset,
                color_image_shift_applied_total_, color_image_shift_missing_total_);
  return true;
}

void LIVMapper::prop_imu_once(StatesGroup &imu_prop_state, const double dt, V3D acc_avr, V3D angvel_avr)
{
  double mean_acc_norm = p_imu->IMU_mean_acc_norm;
  acc_avr = acc_avr * G_m_s2 / mean_acc_norm - imu_prop_state.bias_a;
  angvel_avr -= imu_prop_state.bias_g;

  M3D Exp_f = Exp(angvel_avr, dt);
  /* propogation of IMU attitude */
  imu_prop_state.rot_end = imu_prop_state.rot_end * Exp_f;

  /* Specific acceleration (global frame) of IMU */
  V3D acc_imu = imu_prop_state.rot_end * acc_avr + V3D(imu_prop_state.gravity[0], imu_prop_state.gravity[1], imu_prop_state.gravity[2]);

  /* propogation of IMU */
  imu_prop_state.pos_end = imu_prop_state.pos_end + imu_prop_state.vel_end * dt + 0.5 * acc_imu * dt * dt;

  /* velocity of IMU */
  imu_prop_state.vel_end = imu_prop_state.vel_end + acc_imu * dt;
}

void LIVMapper::imu_prop_callback()
{
  if (p_imu->imu_need_init || !new_imu || !ekf_finish_once) { return; }
  mtx_buffer_imu_prop.lock();
  new_imu = false; // 控制 propagate 频率和 IMU 频率一致
  if (imu_prop_enable && !prop_imu_buffer.empty())
  {
    static double last_t_from_lidar_end_time = 0;
    if (state_update_flg)
    {
      imu_propagate = latest_ekf_state;
      // drop all useless imu pkg
      while ((!prop_imu_buffer.empty() && stamp2Sec(prop_imu_buffer.front().header.stamp) < latest_ekf_time))
      {
        prop_imu_buffer.pop_front();
      }
      last_t_from_lidar_end_time = 0;
      for (int i = 0; i < prop_imu_buffer.size(); i++)
      {
        double t_from_lidar_end_time = stamp2Sec(prop_imu_buffer[i].header.stamp) - latest_ekf_time;
        double dt = t_from_lidar_end_time - last_t_from_lidar_end_time;
        // cout << "prop dt" << dt << ", " << t_from_lidar_end_time << ", " << last_t_from_lidar_end_time << endl;
        V3D acc_imu(prop_imu_buffer[i].linear_acceleration.x, prop_imu_buffer[i].linear_acceleration.y, prop_imu_buffer[i].linear_acceleration.z);
        V3D omg_imu(prop_imu_buffer[i].angular_velocity.x, prop_imu_buffer[i].angular_velocity.y, prop_imu_buffer[i].angular_velocity.z);
        prop_imu_once(imu_propagate, dt, acc_imu, omg_imu);
        last_t_from_lidar_end_time = t_from_lidar_end_time;
      }
      state_update_flg = false;
    }
    else
    {
      V3D acc_imu(newest_imu.linear_acceleration.x, newest_imu.linear_acceleration.y, newest_imu.linear_acceleration.z);
      V3D omg_imu(newest_imu.angular_velocity.x, newest_imu.angular_velocity.y, newest_imu.angular_velocity.z);
      double t_from_lidar_end_time = stamp2Sec(newest_imu.header.stamp) - latest_ekf_time;
      double dt = t_from_lidar_end_time - last_t_from_lidar_end_time;
      prop_imu_once(imu_propagate, dt, acc_imu, omg_imu);
      last_t_from_lidar_end_time = t_from_lidar_end_time;
    }

    V3D posi, vel_i;
    Eigen::Quaterniond q;
    posi = imu_propagate.pos_end;
    vel_i = imu_propagate.vel_end;
    q = Eigen::Quaterniond(imu_propagate.rot_end);
    imu_prop_odom.header.frame_id = "world";
    imu_prop_odom.header.stamp = newest_imu.header.stamp;
    imu_prop_odom.pose.pose.position.x = posi.x();
    imu_prop_odom.pose.pose.position.y = posi.y();
    imu_prop_odom.pose.pose.position.z = posi.z();
    imu_prop_odom.pose.pose.orientation.w = q.w();
    imu_prop_odom.pose.pose.orientation.x = q.x();
    imu_prop_odom.pose.pose.orientation.y = q.y();
    imu_prop_odom.pose.pose.orientation.z = q.z();
    imu_prop_odom.twist.twist.linear.x = vel_i.x();
    imu_prop_odom.twist.twist.linear.y = vel_i.y();
    imu_prop_odom.twist.twist.linear.z = vel_i.z();
    pubImuPropOdom->publish(imu_prop_odom);
  }
  mtx_buffer_imu_prop.unlock();
}

void LIVMapper::transformLidar(const Eigen::Matrix3d rot, const Eigen::Vector3d t, const PointCloudXYZI::Ptr &input_cloud, PointCloudXYZI::Ptr &trans_cloud)
{
  PointCloudXYZI().swap(*trans_cloud);
  trans_cloud->reserve(input_cloud->size());
  for (size_t i = 0; i < input_cloud->size(); i++)
  {
    pcl::PointXYZINormal p_c = input_cloud->points[i];
    Eigen::Vector3d p(p_c.x, p_c.y, p_c.z);
    p = (rot * (extR * p + extT) + t);
    PointType pi;
    pi.x = p(0);
    pi.y = p(1);
    pi.z = p(2);
    pi.intensity = p_c.intensity;
    trans_cloud->points.push_back(pi);
  }
}

void LIVMapper::pointBodyToWorld(const PointType &pi, PointType &po)
{
  V3D p_body(pi.x, pi.y, pi.z);
  V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
  po.x = p_global(0);
  po.y = p_global(1);
  po.z = p_global(2);
  po.intensity = pi.intensity;
}

template <typename T> void LIVMapper::pointBodyToWorld(const Matrix<T, 3, 1> &pi, Matrix<T, 3, 1> &po)
{
  V3D p_body(pi[0], pi[1], pi[2]);
  V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
  po[0] = p_global(0);
  po[1] = p_global(1);
  po[2] = p_global(2);
}

template <typename T> Matrix<T, 3, 1> LIVMapper::pointBodyToWorld(const Matrix<T, 3, 1> &pi)
{
  V3D p(pi[0], pi[1], pi[2]);
  p = (_state.rot_end * (extR * p + extT) + _state.pos_end);
  Eigen::Matrix<T, 3, 1> po(p[0], p[1], p[2]);
  return po;
}

void LIVMapper::RGBpointBodyToWorld(PointType const *const pi, PointType *const po)
{
  V3D p_body(pi->x, pi->y, pi->z);
  V3D p_global(_state.rot_end * (extR * p_body + extT) + _state.pos_end);
  po->x = p_global(0);
  po->y = p_global(1);
  po->z = p_global(2);
  po->intensity = pi->intensity;
  po->curvature = pi->curvature;
  po->normal_x = pi->normal_x;
  po->normal_y = pi->normal_y;
  po->normal_z = pi->normal_z;
}

void LIVMapper::RGBpointBodyLidarToIMU(PointType const *const pi, PointType *const po)
{
  V3D p_body_lidar(pi->x, pi->y, pi->z);
  V3D p_body_imu(extR * p_body_lidar + extT);

  po->x = p_body_imu(0);
  po->y = p_body_imu(1);
  po->z = p_body_imu(2);
  po->intensity = pi->intensity;
  po->curvature = pi->curvature;
  po->normal_x = pi->normal_x;
  po->normal_y = pi->normal_y;
  po->normal_z = pi->normal_z;
}

void LIVMapper::standard_pcl_cbk(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg)
{
  if (!lidar_en) return;
  mtx_buffer.lock();

  double cur_head_time = stamp2Sec(msg->header.stamp) + lidar_time_offset;
  // cout<<"got feature"<<endl;
  if (cur_head_time < last_timestamp_lidar)
  {
    RCLCPP_ERROR(this->node->get_logger(),"lidar loop back, clear buffer");
    lid_raw_data_buffer.clear();
  }
  // ROS_INFO("get point cloud at time: %.6f", stamp2Sec(msg->header.stamp));
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);
  lid_raw_data_buffer.push_back(ptr);
  lid_header_time_buffer.push_back(cur_head_time);
  last_timestamp_lidar = cur_head_time;

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

void LIVMapper::livox_pcl_cbk(const livox_custom_msg::CustomMsg::ConstSharedPtr &msg_in)
{
  if (!lidar_en) return;
  mtx_buffer.lock();
  livox_custom_msg::CustomMsg::SharedPtr msg(new livox_custom_msg::CustomMsg(*msg_in));
  // if ((abs(stamp2Sec(msg->header.stamp) - last_timestamp_lidar) > 0.2 && last_timestamp_lidar > 0) || sync_jump_flag)
  // {
  //   ROS_WARN("lidar jumps %.3f\n", stamp2Sec(msg->header.stamp) - last_timestamp_lidar);
  //   sync_jump_flag = true;
  //   msg->header.stamp = rclcpp::Time().fromSec(last_timestamp_lidar + 0.1);
  // }
  if (abs(last_timestamp_imu - stamp2Sec(msg->header.stamp)) > 1.0 && !imu_buffer.empty())
  {
    double timediff_imu_wrt_lidar = last_timestamp_imu - stamp2Sec(msg->header.stamp);
    RCLCPP_INFO(this->node->get_logger(), "\033[95mSelf sync IMU and LiDAR, HARD time lag is %.10lf \n\033[0m", timediff_imu_wrt_lidar - 0.100);
    // imu_time_offset = timediff_imu_wrt_lidar;
  }

  double cur_head_time = stamp2Sec(msg->header.stamp);
  RCLCPP_INFO(this->node->get_logger(), "Get LiDAR, its header time: %.6f", cur_head_time);
  if (cur_head_time < last_timestamp_lidar)
  {
    RCLCPP_ERROR(this->node->get_logger(), "lidar loop back, clear buffer");
    lid_raw_data_buffer.clear();
  }
  RCLCPP_INFO(this->node->get_logger(), "get point cloud at time: %.6f", stamp2Sec(msg->header.stamp));
  PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
  p_pre->process(msg, ptr);

  if (!ptr || ptr->empty()) {
    RCLCPP_ERROR(this->node->get_logger(), "Received an empty point cloud");
    mtx_buffer.unlock();
    return;
  }

  lid_raw_data_buffer.push_back(ptr);
  lid_header_time_buffer.push_back(cur_head_time);
  last_timestamp_lidar = cur_head_time;

  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

#if defined(USE_LIVOX_ROS_DRIVER2) && defined(USE_LIVOX_INTERFACES)
void LIVMapper::livox_interfaces_pcl_cbk(const livox_interfaces::msg::CustomMsg::ConstSharedPtr &msg_in)
{
  // Convert livox_interfaces::msg::CustomMsg to livox_ros_driver2::msg::CustomMsg
  auto converted = std::make_shared<livox_custom_msg::CustomMsg>();
  converted->header = msg_in->header;
  converted->timebase = msg_in->timebase;
  converted->point_num = msg_in->point_num;
  converted->lidar_id = msg_in->lidar_id;
  converted->rsvd = msg_in->rsvd;
  converted->points.resize(msg_in->points.size());
  for (size_t i = 0; i < msg_in->points.size(); ++i) {
    converted->points[i].offset_time = msg_in->points[i].offset_time;
    converted->points[i].x = msg_in->points[i].x;
    converted->points[i].y = msg_in->points[i].y;
    converted->points[i].z = msg_in->points[i].z;
    converted->points[i].reflectivity = msg_in->points[i].reflectivity;
    converted->points[i].tag = msg_in->points[i].tag;
    converted->points[i].line = msg_in->points[i].line;
  }
  livox_pcl_cbk(converted);
}
#endif

void LIVMapper::imu_cbk(const sensor_msgs::msg::Imu::ConstSharedPtr &msg_in)
{
  if (!imu_en) return;

  if (last_timestamp_lidar < 0.0) return;
  // Per-message IMU logging (RCLCPP_INFO + flushed cout) at 200 Hz dominated the
  // single-threaded executor and made the IMU queue fall behind playback. Log a
  // progress sample every 100 messages instead (still enough to track drain).
  static uint64_t imu_log_cnt = 0;
  if ((imu_log_cnt++ % 100) == 0)
    RCLCPP_INFO(this->node->get_logger(), "get imu at time: %.6f", stamp2Sec(msg_in->header.stamp));
  sensor_msgs::msg::Imu::SharedPtr msg(new sensor_msgs::msg::Imu(*msg_in));
  msg->header.stamp = sec2Stamp(stamp2Sec(msg->header.stamp) - imu_time_offset);
  double timestamp = stamp2Sec(msg->header.stamp);

  // Rate-limit this warning: once the IMU queue falls behind by >0.5 s this fires
  // for every 200 Hz message, and the WARN (formatting + rosout publish) costs
  // ~0.7 ms per callback, which caps the executor drain rate and turns a small
  // transient into a runaway backlog.
  if (fabs(last_timestamp_lidar - timestamp) > 0.5 && (!ros_driver_fix_en))
  {
    static uint64_t unsync_log_cnt = 0;
    if ((unsync_log_cnt++ % 200) == 0)
      RCLCPP_WARN(this->node->get_logger(), "IMU and LiDAR not synced! delta time: %lf .\n", last_timestamp_lidar - timestamp);
  }

  if (ros_driver_fix_en) timestamp += std::round(last_timestamp_lidar - timestamp);
  msg->header.stamp = sec2Stamp(timestamp);

  mtx_buffer.lock();

  if (last_timestamp_imu > 0.0 && timestamp < last_timestamp_imu)
  {
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    RCLCPP_ERROR(this->node->get_logger(), "imu loop back, offset: %lf \n", last_timestamp_imu - timestamp);
    return;
  }

  if (last_timestamp_imu > 0.0 && timestamp > last_timestamp_imu + 0.2)
  {
    RCLCPP_WARN(this->node->get_logger(), "imu time stamp Jumps %0.4lf seconds, resetting IMU timeline\n", timestamp - last_timestamp_imu);
    imu_buffer.clear();
  }

  last_timestamp_imu = timestamp;

  imu_buffer.push_back(msg);
  mtx_buffer.unlock();
  {
    mtx_buffer_imu_prop.lock();
    if (imu_prop_enable && !p_imu->imu_need_init) { prop_imu_buffer.push_back(*msg); }
    newest_imu = *msg;
    new_imu = true;
    mtx_buffer_imu_prop.unlock();
  }
  sig_buffer.notify_all();
}

cv::Mat LIVMapper::getImageFromMsg(const sensor_msgs::msg::Image::ConstSharedPtr &img_msg)
{
  cv::Mat img;
  img = cv_bridge::toCvCopy(img_msg, "bgr8")->image;
  return img;
}

// static int i = 0;
void LIVMapper::img_cbk(const sensor_msgs::msg::Image::ConstSharedPtr &msg_in)
{
  if (!img_en) return;
  sensor_msgs::msg::Image::SharedPtr msg(new sensor_msgs::msg::Image(*msg_in));
  // if ((abs(stamp2Sec(msg->header.stamp) - last_timestamp_img) > 0.2 && last_timestamp_img > 0) || sync_jump_flag)
  // {
  //   RCLCPP_WARN(this->node->get_logger(), "img jumps %.3f\n", stamp2Sec(msg->header.stamp) - last_timestamp_img);
  //   sync_jump_flag = true;
  //   msg->header.stamp = rclcpp::Time().fromSec(last_timestamp_img + 0.1);
  // }

  // Hiliti2022 40Hz
  if (hilti_en)
  {
    static int frame_counter = 0;
    if (++frame_counter % 4 != 0) return;
  }
  // double msg_header_time =  stamp2Sec(msg->header.stamp);
  // Online TD refinements are additive corrections to the original fixed offset.
  // Apply scale only to the raw device clock, not to the estimated correction.
  const double msg_stamp_sec = stamp2Sec(msg->header.stamp);
  double msg_header_time = img_time_scale * msg_stamp_sec + img_time_offset;
  if (!recolor_active_ && abs(msg_header_time - last_timestamp_img) < 0.001) return;
  RCLCPP_INFO(this->node->get_logger(), "Get image, its header time: %.6f", msg_header_time);
  if (last_timestamp_lidar < 0 && offline_mode != "recolor") return;
  if (!recolor_active_ && msg_header_time < last_timestamp_img)
  {
    RCLCPP_ERROR(this->node->get_logger(), "image loop back. \n");
    return;
  }

  mtx_buffer.lock();

  double img_time_correct = msg_header_time; // last_timestamp_lidar + 0.105;

  if (!recolor_active_ && img_time_correct - last_timestamp_img < 0.02)
  {
    RCLCPP_WARN(this->node->get_logger(), "Image need Jumps: %.6f", img_time_correct);
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    return;
  }

  cv::Mat img_cur = getImageFromMsg(msg);

  // 相机畸变补偿：
  // FAST-Calib 求外参时是「先 cv::undistort 去畸变、再用纯针孔 K 投影」，
  // 而 vikit 的 PinholeCamera 只做针孔投影（cam_d0..d3 被读取但不使用）。
  // 于是 FAST-LIVO2 拿针孔模型去投影原始畸变图，视场中部约差 9 px、边缘反向
  // 约差 7 px，表现为标定板中心尚可、墙面/门框边缘明显着色错位。
  // 这里按同一套 K / D 先把图去畸变，使投影模型与实际像素一一对应。
  {
    static cv::Mat map1, map2;
    if (undistort_en && cam_dist_coeffs.size() >= 4 && map1.empty())
    {
      const double k1 = cam_dist_coeffs[0];
      const double k2 = cam_dist_coeffs[1];
      const double p1 = cam_dist_coeffs[2];
      const double p2 = cam_dist_coeffs[3];
      const vk::AbstractCamera *cam = vio_manager->cam;
      const cv::Mat K = (cv::Mat_<double>(3, 3) << cam->fx(), 0.0, cam->cx(),
                                                 0.0, cam->fy(), cam->cy(),
                                                 0.0, 0.0, 1.0);
      const cv::Mat D = (cv::Mat_<double>(1, 4) << k1, k2, p1, p2);
      cv::initUndistortRectifyMap(K, D, cv::Mat(), K, cv::Size(cam->width(), cam->height()), CV_16SC2, map1, map2);
      RCLCPP_INFO(this->node->get_logger(),
                  "[ IMG ] undistort enabled: k1=%.6f k2=%.6f p1=%.8f p2=%.8f %dx%d",
                  k1, k2, p1, p2, cam->width(), cam->height());
    }
    if (!map1.empty())
    {
      cv::Mat img_ud;
      cv::remap(img_cur, img_ud, map1, map2, cv::INTER_LINEAR);
      img_cur = img_ud;
    }
  }

  if (color_image_frame_offset != 0)
  {
    const double rs_bulk_shift = rolling_shutter_enable ? (0.5 - rs_anchor_factor) * rs_tr_readout : 0.0;
    const double actual_img_t = img_time_correct + exposure_time_init + rs_bulk_shift;
    color_image_history_.push_back({actual_img_t, msg_stamp_sec, img_cur.clone()});
    while (static_cast<int>(color_image_history_.size()) > color_image_history_size)
      color_image_history_.pop_front();
  }

  if (recolor_active_)
  {
    recolor_image_queue_.push_back({msg_stamp_sec, img_time_correct, img_cur});
    recolor_images_by_raw_[msg_stamp_sec] = img_cur;
    ++recolor_image_count_;
  }
  if (!recolor_active_)
  {
    img_buffer.push_back(img_cur);
    img_time_buffer.push_back(img_time_correct);
    img_raw_time_buffer.push_back(msg_stamp_sec);
  }

  // ROS_INFO("Correct Image time: %.6f", img_time_correct);

  last_timestamp_img = img_time_correct;
  // cv::imshow("img", img);
  // cv::waitKey(1);
  // cout<<"last_timestamp_img:::"<<last_timestamp_img<<endl;
  mtx_buffer.unlock();
  sig_buffer.notify_all();
}

bool LIVMapper::prepareLivoVioMeasure(LidarMeasureGroup &meas)
{
  if (!vio_pending_) return false;

  if (vio_pending_time_ < meas.last_lio_update_time - 1e-6)
  {
    if (std::getenv("LIVO_SYNC_DEBUG") != nullptr)
    {
      static long dbg_vp = 0;
      if (++dbg_vp <= 5 || dbg_vp % 200 == 0)
        RCLCPP_WARN(this->node->get_logger(),
                    "[SYNC] vio pending expired pending_t=%.6f last_lio_t=%.6f n=%ld",
                    vio_pending_time_, meas.last_lio_update_time, dbg_vp);
    }
    ++vio_expired_dropped_;
    vio_pending_img_.release();
    vio_pending_ = false;
    return false;
  }

  struct MeasureGroup m;
  m.vio_time = vio_pending_time_;
  m.img_time = vio_pending_img_time_;
  m.img_raw_time = vio_pending_img_raw_time_;
  m.lio_time = meas.last_lio_update_time;
  m.img = vio_pending_img_;
  meas.measures.clear();
  meas.measures.push_back(m);

  vio_pending_img_.release();
  vio_pending_time_ = -1.0;
  vio_pending_img_time_ = -1.0;
  vio_pending_img_raw_time_ = -1.0;
  vio_pending_ = false;
  vio_gap_anchor_time_ = m.vio_time;
  meas.lio_vio_flg = VIO;
  return true;
}

bool LIVMapper::prepareLivoVioOnlyMeasure(LidarMeasureGroup &meas, double img_t)
{
  if (img_t <= meas.last_lio_update_time + 1e-6) return false;
  if (imu_en && (imu_buffer.empty() || stamp2Sec(imu_buffer.back()->header.stamp) < img_t - 1e-6))
    return false;

  const double prop_beg = meas.last_lio_update_time;
  struct MeasureGroup m;
  m.vio_time = img_t;
  m.img_time = img_t;
  m.img_raw_time = img_raw_time_buffer.empty() ? -1.0 : img_raw_time_buffer.front();
  m.lio_time = prop_beg;
  m.img = img_buffer.front();
  double last_dequeued_imu_t = last_consumed_imu_t_;
  rs_imu_prev_t = last_consumed_imu_t_;
  rs_imu_next_t = -1.0;

  while (!imu_buffer.empty())
  {
    const double imu_t = stamp2Sec(imu_buffer.front()->header.stamp);
    if (imu_t > img_t)
    {
      rs_imu_next = *imu_buffer.front();
      rs_imu_next_ptr = imu_buffer.front();
      rs_imu_next_t = imu_t;
      break;
    }
    if (imu_t > prop_beg + 1e-9) m.imu.push_back(imu_buffer.front());
    rs_imu_prev = *imu_buffer.front();
    rs_imu_prev_t = imu_t;
    last_dequeued_imu_t = imu_t;
    imu_buffer.pop_front();
  }
  if (last_dequeued_imu_t >= 0.0 && last_dequeued_imu_t <= img_t + 1e-6)
    last_consumed_imu_t_ = last_dequeued_imu_t;
  // 把边界后的首个 IMU 样本作为插值括号传给 UndistortPcl；它仍留在
  // imu_buffer 中，下一段会再次使用，不能视为已消费。
  if (rs_imu_next_t > img_t) m.imu.push_back(rs_imu_next_ptr);

  img_buffer.pop_front();
  img_time_buffer.pop_front();
  if (!img_raw_time_buffer.empty()) img_raw_time_buffer.pop_front();
  meas.measures.clear();
  meas.measures.push_back(m);
  meas.lio_vio_flg = VIO;
  vio_gap_anchor_time_ = img_t;
  return true;
}

bool LIVMapper::prepareLivoLioMeasure(LidarMeasureGroup &meas)
{
  std::lock_guard<std::mutex> lock(mtx_buffer);
  const double prop_beg = meas.last_lio_update_time;
  const double rs_bulk_shift = rolling_shutter_enable ? (0.5 - rs_anchor_factor) * rs_tr_readout : 0.0;

  // 先清理已经落后于传播状态的图像，以及跨越大缺口的视觉帧。超时后以被丢
  // 图像的时间重新武装，保证连续缺图后的下一张新图能够重新尝试 VIO。
  while (!img_time_buffer.empty())
  {
    const double img_t = img_time_buffer.front() + exposure_time_init + rs_bulk_shift;
    if (vio_isolated_)
    {
      img_buffer.pop_front();
      img_time_buffer.pop_front();
  if (!img_raw_time_buffer.empty()) img_raw_time_buffer.pop_front();
      vio_gap_anchor_time_ = img_t;
      ++vio_guard_blocked_;
      continue;
    }
    if (prop_beg >= 0.0 && img_t <= prop_beg + 1e-6)
    {
      static const bool sync_dbg = std::getenv("LIVO_SYNC_DEBUG") != nullptr;
      if (sync_dbg)
      {
        static long dbg_exp = 0;
        if (++dbg_exp <= 5 || dbg_exp % 200 == 0)
          RCLCPP_WARN(this->node->get_logger(),
                      "[SYNC] expire img=%.6f prop=%.6f scan=[%.6f,%.6f] remain=%zu n=%ld",
                      img_t, prop_beg, cur_scan_header_, cur_scan_end_,
                      img_time_buffer.size(), dbg_exp);
      }
      img_buffer.pop_front();
      img_time_buffer.pop_front();
  if (!img_raw_time_buffer.empty()) img_raw_time_buffer.pop_front();
      ++vio_expired_dropped_;
      continue;
    }
    if (vio_max_frame_gap_ > 0.0 && vio_gap_anchor_time_ >= 0.0 &&
        img_t - vio_gap_anchor_time_ > vio_max_frame_gap_ + 1e-6)
    {
      const double gap = img_t - vio_gap_anchor_time_;
      img_buffer.pop_front();
      img_time_buffer.pop_front();
  if (!img_raw_time_buffer.empty()) img_raw_time_buffer.pop_front();
      vio_gap_anchor_time_ = img_t;
      ++vio_timeout_dropped_;
      if (vio_timeout_dropped_ == 1 || vio_timeout_dropped_ % 20 == 0)
      {
        RCLCPP_WARN(this->node->get_logger(),
                    "[VIO] drop timeout image: gap=%.1f ms > %.1f ms, total=%ld, lio_t=%.6f",
                    gap * 1000.0, vio_max_frame_gap_ * 1000.0,
                    vio_timeout_dropped_, prop_beg);
      }
      continue;
    }
    break;
  }

  if (!scan_active_ && lid_raw_data_buffer.empty())
  {
    // 下一雷达帧头未知时，不能把状态传播到任意未来图像：那张图可能
    // 晚于即将到达的扫描终点，导致随后 LIO 时间回退。此处等待下一扫描；
    // 已知下一帧头后的扫描间隙由下面的 VIO-only 分支处理。
    return false;
  }

  if (!scan_active_)
  {
    if (img_en && !vio_isolated_ && img_time_buffer.empty())
    {
      // 整帧 PointCloud2（一帧一条消息）与同戳图像在 bag 中相邻录制时，图像可能
      // 比扫描消息晚几毫秒到达。若立刻按无图处理，整帧会推进到帧尾，随后图像
      // 因 img_t <= prop_beg 全部过期，VIO 永久停摆。这里短暂等待同戳图像。
      const double now_wall = std::chrono::duration<double>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      if (scan_wait_img_wall_ < 0.0)
      {
        scan_wait_img_wall_ = now_wall;
        return false;
      }
      if (now_wall - scan_wait_img_wall_ < 0.3) return false;
    }
    scan_wait_img_wall_ = -1.0;
    cur_scan_cloud_ = lid_raw_data_buffer.front();
    cur_scan_header_ = lid_header_time_buffer.front();
    lid_raw_data_buffer.pop_front();
    lid_header_time_buffer.pop_front();
    cur_scan_next_ = 0;
    cur_scan_end_ = cur_scan_header_;
    cur_scan_real_gap_ = last_real_lidar_header_ < 0.0 ? 0.0 : cur_scan_header_ - last_real_lidar_header_;
    last_real_lidar_header_ = cur_scan_header_;

    if (!cur_scan_cloud_ || cur_scan_cloud_->empty())
    {
      scan_active_ = false;
      RCLCPP_WARN(this->node->get_logger(), "[ LIO ] empty LiDAR scan skipped at %.6f", cur_scan_header_);
      return false;
    }

    std::sort(cur_scan_cloud_->points.begin(), cur_scan_cloud_->points.end(), time_list);
    cur_scan_end_ = cur_scan_header_ + cur_scan_cloud_->points.back().curvature / 1000.0;
    scan_active_ = true;
    cur_scan_first_segment_ = true;
  }

  // 图像时间位于当前扫描内时，以图像时刻为边界；否则先处理到扫描终点。
  double boundary = cur_scan_end_;
  bool has_image_boundary = false;
  if (!img_time_buffer.empty())
  {
    const double img_t = img_time_buffer.front() + exposure_time_init + rs_bulk_shift;
    if (!p_imu->imu_need_init && !_pv_list.empty() && img_t > prop_beg + 1e-6 && img_t < cur_scan_header_ - 1e-6)
    {
      // 上一扫描已结束、下一扫描尚未开始：先做纯 IMU 传播 + VIO，不阻塞
      // 后续雷达扫描，也不制造空的 LIO 点段。
      return prepareLivoVioOnlyMeasure(meas, img_t);
    }
    if (!p_imu->imu_need_init && img_t <= cur_scan_end_ + 1e-6 && img_t > prop_beg + 1e-6)
    {
      boundary = std::min(img_t, cur_scan_end_);
      if (boundary >= cur_scan_end_ - 1e-6) boundary = cur_scan_end_;
      has_image_boundary = true;
    }
  }

  if (std::getenv("LIVO_SYNC_DEBUG") != nullptr)
  {
    static long dbg_bnd = 0;
    if (++dbg_bnd <= 8 || dbg_bnd % 100 == 0)
    {
      const double ft = img_time_buffer.empty() ? -1.0 : img_time_buffer.front() + exposure_time_init + rs_bulk_shift;
      RCLCPP_WARN(this->node->get_logger(),
                  "[SYNC] bnd has=%d img_front=%.6f prop=%.6f scan=[%.6f,%.6f] next=%zu/%zu init=%d pv=%zu imubuf=%zu imutail=%.6f n=%ld",
                  has_image_boundary ? 1 : 0, ft, prop_beg, cur_scan_header_, cur_scan_end_,
                  cur_scan_next_, cur_scan_cloud_->size(), p_imu->imu_need_init ? 1 : 0,
                  _pv_list.size(), imu_buffer.size(),
                  imu_buffer.empty() ? -1.0 : stamp2Sec(imu_buffer.back()->header.stamp), dbg_bnd);
    }
  }

  // cur_scan_next_ 是唯一的消费位置；不要按 prop_beg 再跳过同时间戳点，
  // 否则帧头/图像边界上的点可能被误删或重复加入。
  if (cur_scan_next_ >= cur_scan_cloud_->size())
  {
    scan_active_ = false;
    return false;
  }

  // 图像早于当前扫描的下一个待处理点时，本次没有可放入 LIO 的点段。
  // 先在该图像时刻做 IMU+VIO，再从原索引继续扫描，不能因此丢弃图像或
  // 把传播终点倒退。
  if (has_image_boundary)
  {
    const double next_pt_t = cur_scan_header_ + cur_scan_cloud_->points[cur_scan_next_].curvature / 1000.0;
    if (next_pt_t > boundary + 1e-7 && !_pv_list.empty())
      return prepareLivoVioOnlyMeasure(meas, boundary);
    if (next_pt_t > boundary + 1e-7)
    {
      // 首个 LIO 尚未建立 _pv_list：先处理完整扫描，图像留待过期清理。
      boundary = cur_scan_end_;
      has_image_boundary = false;
    }
  }

  if (boundary <= prop_beg + 1e-6)
  {
    RCLCPP_ERROR(this->node->get_logger(),
                 "[Sync] non-forward LIO boundary avoided: beg=%.6f end=%.6f scan=[%.6f,%.6f]",
                 prop_beg, boundary, cur_scan_header_, cur_scan_end_);
    scan_active_ = false;
    return false;
  }

  if (imu_en)
  {
    if (imu_buffer.empty() || stamp2Sec(imu_buffer.back()->header.stamp) < boundary - 1e-6)
    {
      if (std::getenv("LIVO_SYNC_DEBUG") != nullptr)
      {
        static long dbg_imu = 0;
        if (++dbg_imu <= 5 || dbg_imu % 200 == 0)
          RCLCPP_WARN(this->node->get_logger(),
                      "[SYNC] imu not covering boundary=%.6f imutail=%.6f ibuf=%zu n=%ld",
                      boundary, imu_buffer.empty() ? -1.0 : stamp2Sec(imu_buffer.back()->header.stamp),
                      imu_buffer.size(), dbg_imu);
      }
      return false;
    }
  }

  struct MeasureGroup m;
  m.lio_time = boundary;
  m.imu.clear();
  double first_new_imu_t = -1.0;
  double last_dequeued_imu_t = last_consumed_imu_t_;
  rs_imu_prev_t = last_consumed_imu_t_;
  rs_imu_next_t = -1.0;
  while (!imu_buffer.empty())
  {
    const double imu_t = stamp2Sec(imu_buffer.front()->header.stamp);
    if (imu_t > boundary)
    {
      rs_imu_next = *imu_buffer.front();
      rs_imu_next_ptr = imu_buffer.front();
      rs_imu_next_t = imu_t;
      break;
    }
    if (imu_t > prop_beg + 1e-9)
    {
      if (first_new_imu_t < 0.0) first_new_imu_t = imu_t;
      m.imu.push_back(imu_buffer.front());
    }
    rs_imu_prev = *imu_buffer.front();
    rs_imu_prev_t = imu_t;
    last_dequeued_imu_t = imu_t;
    imu_buffer.pop_front();
  }
  // 与 VIO-only 相同，边界后的首个样本只作为积分括号，仍保留在队列中。
  if (!p_imu->imu_need_init && rs_imu_next_t > boundary) m.imu.push_back(rs_imu_next_ptr);

  guard_cur_lidar_hdr_ = cur_scan_header_;
  guard_win_beg_ = prop_beg;
  guard_cur_lidar_gap_ = cur_scan_first_segment_ ? cur_scan_real_gap_ : 0.0;
  guard_imu_head_gap_ = first_new_imu_t >= 0.0 ? first_new_imu_t - prop_beg
                                                : (rs_imu_next_t >= 0.0 ? rs_imu_next_t - prop_beg : 1e9);
  guard_imu_tail_gap_ = last_dequeued_imu_t >= 0.0 ? boundary - last_dequeued_imu_t : 1e9;
  if (last_dequeued_imu_t >= 0.0 && last_dequeued_imu_t <= boundary + 1e-6)
    last_consumed_imu_t_ = last_dequeued_imu_t;

  PointCloudXYZI().swap(*meas.pcl_proc_cur);
  meas.pcl_proc_cur->reserve(cur_scan_cloud_->size() - cur_scan_next_);
  const size_t segment_begin = cur_scan_next_;
  while (cur_scan_next_ < cur_scan_cloud_->size())
  {
    const PointType &src = cur_scan_cloud_->points[cur_scan_next_];
    const double pt_t = cur_scan_header_ + src.curvature / 1000.0;
    if (pt_t > boundary + 1e-7) break;

    PointType pt = src;
    if (prop_beg >= 0.0)
    {
      // 无论是否启用 IMU，后续处理都以 meas.lidar_frame_beg_time=prop_beg
      // 解释 curvature，因此每个分段都要重算相对偏移。
      pt.curvature = static_cast<float>((pt_t - prop_beg) * 1000.0);
    }
    meas.pcl_proc_cur->points.push_back(pt);
    ++cur_scan_next_;
  }

  if (meas.pcl_proc_cur->empty())
  {
    // 正常情况下已由上面的扫描首点检查避免；保留防御，绝不执行空 LIO。
    cur_scan_next_ = segment_begin;
    return false;
  }

  meas.lidar = meas.pcl_proc_cur;
  meas.lidar_frame_beg_time = prop_beg >= 0.0 ? prop_beg : cur_scan_header_;
  meas.lidar_frame_end_time = boundary;
  meas.lio_vio_flg = LIO;
  meas.measures.clear();
  meas.measures.push_back(m);
  lidar_pushed = true;

  if (has_image_boundary)
  {
    vio_pending_img_ = img_buffer.front();
    vio_pending_time_ = boundary;
    vio_pending_img_time_ = img_time_buffer.front() + exposure_time_init + rs_bulk_shift;
    vio_pending_img_raw_time_ = img_raw_time_buffer.empty() ? -1.0 : img_raw_time_buffer.front();
    vio_pending_ = true;
    img_buffer.pop_front();
    img_time_buffer.pop_front();
  if (!img_raw_time_buffer.empty()) img_raw_time_buffer.pop_front();
  }

  if (cur_scan_next_ >= cur_scan_cloud_->size()) scan_active_ = false;
  cur_scan_first_segment_ = false;
  return true;
}

bool LIVMapper::sync_packages(LidarMeasureGroup &meas)
{
  if (lid_raw_data_buffer.empty() && !scan_active_ && !vio_pending_ && lidar_en &&
      (slam_mode_ != LIVO || img_buffer.empty())) return false;
  // LIVO 下图像是可选观测，不能因 img/imu 队列为空阻塞雷达；IMU 是否覆盖
  // 当前 LIO 边界由 prepareLivoLioMeasure 单独判断。
  if (slam_mode_ != LIVO)
  {
    if (img_buffer.empty() && img_en) return false;
    if (imu_buffer.empty() && imu_en) return false;
  }

  switch (slam_mode_)
  {
  case ONLY_LIO:
  {
    if (meas.last_lio_update_time < 0.0) meas.last_lio_update_time = lid_header_time_buffer.front();
    if (!lidar_pushed)
    {
      // If not push the lidar into measurement data buffer
      meas.lidar = lid_raw_data_buffer.front(); // push the first lidar topic
      if (meas.lidar->points.size() <= 1) return false;

      meas.lidar_frame_beg_time = lid_header_time_buffer.front();                                                // generate lidar_frame_beg_time
      meas.lidar_frame_end_time = meas.lidar_frame_beg_time + meas.lidar->points.back().curvature / double(1000); // calc lidar scan end time
      guard_cur_lidar_hdr_ = meas.lidar_frame_beg_time; // 坏帧护栏：记录本包最近雷达帧头
      guard_cur_lidar_gap_ = last_real_lidar_header_ < 0.0
                                 ? 0.0
                                 : meas.lidar_frame_beg_time - last_real_lidar_header_;
      last_real_lidar_header_ = meas.lidar_frame_beg_time;
      meas.pcl_proc_cur = meas.lidar;
      lidar_pushed = true;                                                                                       // flag
    }

    if (imu_en && last_timestamp_imu < meas.lidar_frame_end_time)
    { // waiting imu message needs to be
      // larger than _lidar_frame_end_time,
      // make sure complete propagate.
      // ROS_ERROR("out sync");
      return false;
    }

    struct MeasureGroup m; // standard method to keep imu message.

    m.imu.clear();
    m.lio_time = meas.lidar_frame_end_time;
    mtx_buffer.lock();
    while (!imu_buffer.empty())
    {
      if (stamp2Sec(imu_buffer.front()->header.stamp) > meas.lidar_frame_end_time) break;
      m.imu.push_back(imu_buffer.front());
      imu_buffer.pop_front();
    }
    lid_raw_data_buffer.pop_front();
    lid_header_time_buffer.pop_front();
    // ONLY_LIO 在上面的循环里直接消费 IMU；LIVO 分段路径使用另一套簿记。
    // 同步护栏的窗口覆盖指标，避免把正常整帧误判为 IMU 欠载。
    if (!m.imu.empty())
    {
      const double imu_head_t = stamp2Sec(m.imu.front()->header.stamp);
      const double imu_tail_t = stamp2Sec(m.imu.back()->header.stamp);
      guard_imu_head_gap_ = std::max(0.0, imu_head_t - meas.last_lio_update_time);
      guard_imu_tail_gap_ = std::max(0.0, meas.lidar_frame_end_time - imu_tail_t);
      last_consumed_imu_t_ = imu_tail_t;
    }
    mtx_buffer.unlock();
    sig_buffer.notify_all();

    meas.lio_vio_flg = LIO; // process lidar topic, so timestamp should be lidar scan end.
    meas.measures.push_back(m);
    // ROS_INFO("ONlY HAS LiDAR and IMU, NO IMAGE!");
    lidar_pushed = false; // sync one whole lidar scan.
    return true;

    break;
  }

  case LIVO:
  {
    // 初始化时间取首个雷达帧头；之后 last_lio_update_time 只随已处理边界前进。
    if (meas.last_lio_update_time < 0.0)
    {
      std::lock_guard<std::mutex> lock(mtx_buffer);
      if (lid_header_time_buffer.empty()) return false;
      meas.last_lio_update_time = lid_header_time_buffer.front();
    }

    // LIO 后只有在本次边界确实有待处理图像时才插入 VIO；否则直接推进
    // 下一段雷达，无图不会阻塞 LIO，也不会强制消费另一张未来图像。
    if (meas.lio_vio_flg == LIO && vio_pending_)
    {
      return prepareLivoVioMeasure(meas);
    }
    return prepareLivoLioMeasure(meas);
  }

  case ONLY_LO:
  {
    if (!lidar_pushed) 
    { 
      // If not in lidar scan, need to generate new meas
      if (lid_raw_data_buffer.empty())  return false;
      meas.lidar = lid_raw_data_buffer.front(); // push the first lidar topic
      meas.lidar_frame_beg_time = lid_header_time_buffer.front(); // generate lidar_beg_time
      meas.lidar_frame_end_time  = meas.lidar_frame_beg_time + meas.lidar->points.back().curvature / double(1000); // calc lidar scan end time
      guard_cur_lidar_hdr_ = meas.lidar_frame_beg_time; // 坏帧护栏：记录本包最近雷达帧头
      lidar_pushed = true;
    }
    struct MeasureGroup m; // standard method to keep imu message.
    m.lio_time = meas.lidar_frame_end_time;
    mtx_buffer.lock();
    lid_raw_data_buffer.pop_front();
    lid_header_time_buffer.pop_front();
    mtx_buffer.unlock();
    sig_buffer.notify_all();
    lidar_pushed = false; // sync one whole lidar scan.
    meas.lio_vio_flg = LO; // process lidar topic, so timestamp should be lidar scan end.
    meas.measures.push_back(m);
    return true;
    break;
  }

  default:
  {
    printf("!! WRONG SLAM TYPE !!");
    return false;
  }
  }
  RCLCPP_ERROR(this->node->get_logger(), "out sync");
}

void LIVMapper::publish_img_rgb(const image_transport::Publisher &pubImage, VIOManagerPtr vio_manager)
{
  cv::Mat img_rgb = vio_manager->img_cp.clone(); // deep copy to prevent FFMPEG transport buffer corruption
  cv_bridge::CvImage out_msg;
  out_msg.header.stamp = this->node->get_clock()->now();
  // out_msg.header.frame_id = "camera_init";
  out_msg.encoding = sensor_msgs::image_encodings::BGR8;
  out_msg.image = img_rgb;
  pubImage.publish(out_msg.toImageMsg());
}

// Provide output format for LiDAR-visual BA
void LIVMapper::publish_frame_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudFullRes, VIOManagerPtr vio_manager)
{
  static const bool save_diag = std::getenv("LIVO_SAVE_DIAG") != nullptr;
  static long diag_calls = 0, diag_empty = 0, diag_lio_new = 0, diag_lio_app = 0,
              diag_lio_drop = 0, diag_drop_pts = 0, diag_settle = 0, diag_settle_pts = 0,
              diag_queued_pts = 0, diag_visible_pts = 0;
  if (save_diag) ++diag_calls;
  if (pcl_w_wait_pub->empty())
  {
    if (save_diag) ++diag_empty;
    return;
  }
  PointCloudXYZRGB::Ptr laserCloudWorldRGB(new PointCloudXYZRGB());
  PointCloudXYZRGB::Ptr laserCloudWorldRGBSave(new PointCloudXYZRGB());
  static int pub_num = 1;
  pub_num++;
  const bool color_profile = std::getenv("LIVO_COLOR_PROFILE") != nullptr;
  const auto profile_start = std::chrono::steady_clock::now();
  auto profile_mark = [&](const char *stage, size_t count = 0) {
    if (!color_profile) return;
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - profile_start).count();
    fprintf(stderr, "[ColorProfile] t=%.6f stage=%s count=%zu elapsed_ms=%.1f\n",
            LidarMeasures.last_lio_update_time, stage, count, ms);
  };

  bool projection_run = false;
  size_t colored_points = 0;
  size_t low_intensity_points = 0;
  size_t high_intensity_points = 0;
  size_t occluded_points = 0;
  size_t edge_occluded_points = 0;
  size_t surface_occluded_points = 0;
  size_t no_image_points = 0;

  // 每个 LIO 分段只保存自己的点。图像在 LIO 分段边界上同步：
  //   * 有 pending 图像：紧接着的 VIO 使用该图像和视觉优化位姿；
  //   * 边界无图：在 150ms 内找最近的待处理/上一帧图像，并用本段位姿；
  //   * 超过窗口或没有图像：保留黑色几何，绝不借用较远时刻的 VIO 位姿。
  // 每段只结算一次；后续 VIO-only 不会重复保存同一段。
  if (LidarMeasures.lio_vio_flg == LIO)
  {
    if (color_on_vio && !pcl_wait_pub->empty())
    {
      // 上一 LIO 段尚未着色：追加，等紧随的 VIO 帧用视觉优化位姿统一着色。
      *pcl_wait_pub += *pcl_w_wait_pub;
      if (save_diag) ++diag_lio_app;
    }
    else if (!pcl_w_wait_pub_queued_)
    {
      *pcl_wait_pub = *pcl_w_wait_pub;
      pcl_w_wait_pub_queued_ = true;
      if (save_diag) ++diag_lio_new;
    }
    else if (save_diag)
    {
      ++diag_lio_drop;
      diag_drop_pts += pcl_w_wait_pub->size();
    }
    if (color_on_vio)
    {
      pcl_w_wait_pub_queued_ = true;
      pcl_w_wait_pub_settled_ = false;
    }
  }
  else if (LidarMeasures.lio_vio_flg == VIO && !pcl_w_wait_pub_settled_)
  {
    if (!pcl_w_wait_pub_queued_)
    {
      *pcl_wait_pub = *pcl_w_wait_pub;
      pcl_w_wait_pub_queued_ = true;
    }
  }

  if ((LidarMeasures.lio_vio_flg == LIO && !vio_pending_ && !color_on_vio) ||
      (LidarMeasures.lio_vio_flg == VIO && !pcl_w_wait_pub_settled_))
  {
    if (!pcl_w_wait_pub_queued_)
    {
      *pcl_wait_pub = *pcl_w_wait_pub;
      pcl_w_wait_pub_queued_ = true;
    }

    if(pub_num >= (recolor_active_ ? 1 : pub_scan_num))
    {
      pub_num = 1;
      projection_run = true;
      size_t size = pcl_wait_pub->points.size();
      if (save_diag) diag_queued_pts += size;
      size_t valid_projection_points = 0;
      laserCloudWorldRGB->reserve(size);
      laserCloudWorldRGBSave->reserve(size);

      cv::Mat img_rgb;
      double image_age = -1.0;
      double selected_image_time = -1.0;
      double base_image_time = -1.0;
      double selected_raw_time = -1.0;
      bool pose_interpolated = false;
      if (recolor_active_ && recolor_task_)
      {
        img_rgb = recolor_image_;
        selected_image_time = recolor_task_->image_time;
        base_image_time = recolor_task_->image_time;
        color_Rcw_ = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
            recolor_task_->Rcw.data());
        color_Pcw_ = V3D(recolor_task_->Pcw[0], recolor_task_->Pcw[1], recolor_task_->Pcw[2]);
        color_pose_time_ = recolor_task_->seg_time;
        image_age = 0.0;
        if (global_color_active_)
        {
          selectGlobalVoxelsForFrame(-color_Rcw_.transpose() * color_Pcw_);
          PointCloudXYZI::Ptr voxels(new PointCloudXYZI());
          voxels->reserve(global_frame_voxel_ids_.size());
          for (const auto key : global_frame_voxel_ids_)
          {
            const auto &v = global_color_voxels_.at(key);
            PointType p;
            p.x = v.x; p.y = v.y; p.z = v.z; p.intensity = v.intensity;
            voxels->push_back(p);
          }
          pcl_wait_pub = voxels;
          pcl_w_wait_pub = voxels;
          size = pcl_wait_pub->size();
          laserCloudWorldRGB->reserve(size);
          laserCloudWorldRGBSave->reserve(size);
        }
      }
      else if (LidarMeasures.lio_vio_flg == VIO)
      {
        // 与当前 VIO 帧严格对应的图像和视觉优化位姿。
        img_rgb = vio_manager->img_rgb;
        last_color_image_ = img_rgb.clone();
        last_color_image_time_ = LidarMeasures.measures.back().vio_time;
        last_color_image_actual_time_ = LidarMeasures.measures.back().img_time > 0.0
            ? LidarMeasures.measures.back().img_time : LidarMeasures.measures.back().vio_time;
        last_color_image_raw_time_ = LidarMeasures.measures.back().img_raw_time;
        selected_raw_time = last_color_image_raw_time_;
        color_Rcw_ = vio_manager->new_frame_->T_f_w_.rotationMatrix();
        color_Pcw_ = vio_manager->new_frame_->T_f_w_.translation();
        color_pose_time_ = LidarMeasures.last_lio_update_time;
        selected_image_time = LidarMeasures.measures.back().vio_time;
        base_image_time = last_color_image_actual_time_;
        image_age = 0.0;
      }
      else
      {
        // 没有恰好落在段边界的图像：在已接收但尚未被 VIO 消费的图像里找
        // 时间最近的一张（只复制、不弹出），再退回最近处理过的图像。
        // 默认沿用段末位姿；实验开关可对过去图像插值到图像时刻。
        const double seg_t = LidarMeasures.last_lio_update_time;
        const double rs_bulk_shift = rolling_shutter_enable ? (0.5 - rs_anchor_factor) * rs_tr_readout : 0.0;
        double best_dt = std::numeric_limits<double>::max();
        double best_t = -1.0;
        {
          std::lock_guard<std::mutex> lock(mtx_buffer);
          for (size_t k = 0; k < img_time_buffer.size() && k < img_buffer.size(); ++k)
          {
            const double t = img_time_buffer[k] + exposure_time_init + rs_bulk_shift;
            if (color_reject_future_image && t > seg_t + 1e-6) continue;
            const double dt = std::abs(t - seg_t);
            if (dt < best_dt)
            {
              best_dt = dt;
              best_t = t;
              if (dt <= color_image_max_age)
              {
                img_rgb = img_buffer[k].clone();
                if (k < img_raw_time_buffer.size()) selected_raw_time = img_raw_time_buffer[k];
              }
            }
          }
        }
        if (best_dt <= color_image_max_age)
        {
          image_age = best_dt;
          selected_image_time = best_t;
          base_image_time = best_t;
        }
        else if (!last_color_image_.empty() && last_color_image_time_ > 0.0)
        {
          const double past_dt = std::abs(seg_t - last_color_image_time_);
          if (past_dt <= color_image_max_age)
          {
            img_rgb = last_color_image_;
            image_age = past_dt;
            selected_image_time = last_color_image_time_;
            base_image_time = last_color_image_actual_time_ > 0.0
                ? last_color_image_actual_time_ : last_color_image_time_;
            selected_raw_time = last_color_image_raw_time_;
          }
        }
        M3D Rwi = _state.rot_end;
        V3D Pwi = _state.pos_end;
        if (selected_image_time > seg_t + 1e-6) ++color_future_image_total_;
        if (color_pose_at_image_time && selected_image_time > 0.0 &&
            selected_image_time <= seg_t + 1e-6)
        {
          if (interpolateLioColorPose(selected_image_time, Rwi, Pwi))
          {
            pose_interpolated = true;
            ++color_pose_interp_total_;
          }
          else
          {
            Rwi = _state.rot_end;
            Pwi = _state.pos_end;
            ++color_pose_interp_fallback_total_;
          }
        }
        color_Rcw_ = vio_manager->Rci * Rwi.transpose();
        color_Pcw_ = -vio_manager->Rci * Rwi.transpose() * Pwi + vio_manager->Pci;
        color_pose_time_ = pose_interpolated ? selected_image_time : seg_t;
      }

      if (!recolor_active_ && color_image_frame_offset != 0 && base_image_time > 0.0)
      {
        cv::Mat shifted_image;
        double shifted_time = -1.0;
        if (selectColorImageByOffset(base_image_time, shifted_image, shifted_time, &selected_raw_time))
        {
          img_rgb = shifted_image;
          selected_image_time = shifted_time;
        }
        else
        {
          // Do not silently fall back to k=0: a missing requested frame must
          // result in uncolored geometry and visible counters in the log.
          img_rgb.release();
          selected_image_time = -1.0;
        }

        // Optional experiment: project the actually selected image at its own
        // timestamp. Disabled by default so k=-1 retains the prior baseline
        // behavior when testing another variable such as camera extrinsic.
        if (color_pose_at_image_time && !img_rgb.empty() && selected_image_time > 0.0)
        {
          M3D shifted_Rwi;
          V3D shifted_Pwi;
          if (interpolateLioColorPose(selected_image_time, shifted_Rwi, shifted_Pwi))
          {
            color_Rcw_ = vio_manager->Rci * shifted_Rwi.transpose();
            color_Pcw_ = -vio_manager->Rci * shifted_Rwi.transpose() * shifted_Pwi + vio_manager->Pci;
            color_pose_time_ = selected_image_time;
            pose_interpolated = true;
            ++color_pose_interp_total_;
          }
          else
          {
            img_rgb.release();
            selected_image_time = -1.0;
            ++color_pose_interp_fallback_total_;
            RCLCPP_WARN_THROTTLE(this->node->get_logger(), *this->node->get_clock(), 5000,
                                 "[ColorPose] no history for shifted image: seg=%.6f selected=%.6f k=%d; geometry kept uncolored",
                                 LidarMeasures.last_lio_update_time, selected_image_time,
                                 color_image_frame_offset);
          }
        }
      }

      if (!recolor_active_ && color_map_writer_)
      {
        double raw_t = -1.0;
        if (selected_raw_time > 0.0)
          raw_t = selected_raw_time;
        else if (!img_raw_time_buffer.empty() && selected_image_time > 0.0)
        {
          std::lock_guard<std::mutex> lock(mtx_buffer);
          double best_dt = std::numeric_limits<double>::max();
          const double rs_bulk_shift = rolling_shutter_enable ? (0.5 - rs_anchor_factor) * rs_tr_readout : 0.0;
          for (size_t k = 0; k < img_time_buffer.size() && k < img_raw_time_buffer.size(); ++k)
          {
            const double dt = std::abs(img_time_buffer[k] + exposure_time_init + rs_bulk_shift - selected_image_time);
            if (dt < best_dt) { best_dt = dt; raw_t = img_raw_time_buffer[k]; }
          }
          if (best_dt > 0.02) raw_t = -1.0;
        }
        recordColorTask(raw_t, selected_image_time, base_image_time, pose_interpolated);
      }

      const int img_w = img_rgb.empty() ? vio_manager->cam->width() : img_rgb.cols;
      const int img_h = img_rgb.empty() ? vio_manager->cam->height() : img_rgb.rows;
      const bool roi_on = color_crop_ratio < 1.0;
      const float roi_cx = 0.5f * img_w;
      const float roi_cy = 0.5f * img_h;
      const float roi_hw = 0.5f * img_w * (float)color_crop_ratio;
      const float roi_hh = 0.5f * img_h * (float)color_crop_ratio;

      struct Projection
      {
        bool valid = false;
        float u = 0.0f, v = 0.0f, z = 0.0f;
      };
      std::vector<Projection> projections(size);
      profile_mark("begin", size);
      cv::Mat zbuf(img_h, img_w, CV_32F, cv::Scalar(std::numeric_limits<float>::max()));
      cv::Mat surface_depth(img_h, img_w, CV_32F, cv::Scalar(std::numeric_limits<float>::max()));

      // 用最近一小段时间的世界几何补全遮挡深度。历史点只参与深度比较，
      // 不参与当前段取色；因此不会把另一帧的颜色/位姿带进来。
      if (occlusion_color_test && color_mode == "rgb" && depth_history_window > 0)
      {
        const double now_t = LidarMeasures.last_lio_update_time;
        while (!depth_history_.empty() && now_t - depth_history_.front().time > depth_history_window)
          depth_history_.pop_front();
        for (const auto &entry : depth_history_)
        {
          for (const auto &p : entry.cloud->points)
          {
            V3D pf = color_Rcw_ * V3D(p.x, p.y, p.z) + color_Pcw_;
            if (pf[2] < 0.1) continue;
            V2D pc = vio_manager->cam->world2cam(pf);
            if (!vio_manager->cam->isInFrame(pc.cast<int>(), 1)) continue;
            const int iu = static_cast<int>(pc[0]);
            const int iv = static_cast<int>(pc[1]);
            float &old_z = zbuf.at<float>(iv, iu);
            if (pf[2] < old_z) old_z = static_cast<float>(pf[2]);
          }
        }
      }

      if (recolor_active_ && !global_color_active_ && offline_global_occlusion &&
          occlusion_color_test && color_mode == "rgb" && recolor_task_)
      {
        const V3D camera_center = -color_Rcw_.transpose() * color_Pcw_;
        const double radius = std::max(1.0, offline_global_max_distance);
        const int cx = static_cast<int>(std::floor(camera_center.x() / 16.0));
        const int cy = static_cast<int>(std::floor(camera_center.y() / 16.0));
        const int cz = static_cast<int>(std::floor(camera_center.z() / 16.0));
        const int range = std::max(1, static_cast<int>(std::ceil(radius / 16.0)));
        size_t candidates = 0;
        for (const auto &chunk : global_map_chunks_)
        {
          if (std::abs(chunk.ix - cx) > range || std::abs(chunk.iy - cy) > range ||
              std::abs(chunk.iz - cz) > range) continue;
          for (const auto &p : chunk.points)
          {
            if ((V3D(p.x, p.y, p.z) - camera_center).norm() > radius) continue;
            V3D pf = color_Rcw_ * V3D(p.x, p.y, p.z) + color_Pcw_;
            if (pf[2] < 0.1 || pf[2] > radius) continue;
            V2D pc = vio_manager->cam->world2cam(pf);
            if (!vio_manager->cam->isInFrame(pc.cast<int>(), 1)) continue;
            const int iu = static_cast<int>(pc[0]);
            const int iv = static_cast<int>(pc[1]);
            float &old_z = zbuf.at<float>(iv, iu);
            if (pf[2] < old_z) old_z = static_cast<float>(pf[2]);
            ++candidates;
          }
        }
        global_occ_projected_total_ += candidates;
      }

      // Global recolour: the pseudo cloud only holds 5 cm voxel centres, which
      // leaves pixel-sized depth holes (and misses returns inside glass /
      // vehicle interiors). Occluded ground and car points then slip through the
      // sparse zbuf and sample dark pixels through the car. Fill the depth
      // buffer with dense raw returns from temporally neighbouring scans of the
      // (static) map; only depth is used, never colours or poses from them.
      if (recolor_active_ && global_color_active_ && offline_global_occlusion &&
          occlusion_color_test && color_mode == "rgb" && recolor_task_ &&
          !loaded_color_tasks_.empty())
      {
        constexpr double kOccWindow = 0.5;
        const double t_cur = recolor_task_->seg_time;
        const double radius = std::max(1.0, offline_global_max_distance);
        size_t lo = 0, hi = loaded_color_tasks_.size();
        while (lo < hi)
        {
          const size_t mid = (lo + hi) / 2;
          if (loaded_color_tasks_[mid].seg_time < t_cur - kOccWindow) lo = mid + 1;
          else hi = mid;
        }
        size_t candidates = 0;
        for (size_t k = lo; k < loaded_color_tasks_.size(); ++k)
        {
          const auto &tk = loaded_color_tasks_[k];
          if (tk.seg_time > t_cur + kOccWindow) break;
          for (const auto &p : tk.points)
          {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
            const V3D pf = color_Rcw_ * V3D(p.x, p.y, p.z) + color_Pcw_;
            if (pf[2] < 0.1 || pf[2] > radius) continue;
            const V2D pc = vio_manager->cam->world2cam(pf);
            if (!vio_manager->cam->isInFrame(pc.cast<int>(), 1)) continue;
            const int iu = static_cast<int>(pc[0]);
            const int iv = static_cast<int>(pc[1]);
            float &old_z = zbuf.at<float>(iv, iu);
            if (pf[2] < old_z) old_z = static_cast<float>(pf[2]);
            ++candidates;
          }
        }
        global_occ_projected_total_ += candidates;
      }

      // 第一遍：仅投影当前 LIO 段，记录每个待着色点的投影。
      for (size_t i = 0; i < size; ++i)
      {
        const auto &p = pcl_wait_pub->points[i];
        V3D p_w(p.x, p.y, p.z);
        V3D pf = color_Rcw_ * p_w + color_Pcw_;
        if (pf[2] < 0 || pf.norm() <= blind_rgb_points) continue;

        V2D pc = vio_manager->cam->world2cam(pf);
        if (!vio_manager->cam->isInFrame(pc.cast<int>(), 3)) continue;
        if (roi_on && (pc[0] < roi_cx - roi_hw || pc[0] > roi_cx + roi_hw ||
                       pc[1] < roi_cy - roi_hh || pc[1] > roi_cy + roi_hh)) continue;

        Projection &pr = projections[i];
        pr.valid = true;
        ++valid_projection_points;
        pr.u = static_cast<float>(pc[0]);
        pr.v = static_cast<float>(pc[1]);
        pr.z = static_cast<float>(pf[2]);
        const int iu = std::max(0, std::min(img_w - 1, static_cast<int>(pc[0])));
        const int iv = std::max(0, std::min(img_h - 1, static_cast<int>(pc[1])));
        float &old_z = zbuf.at<float>(iv, iu);
        if (pr.z < old_z) old_z = pr.z;
      }

      profile_mark("history_and_projection", valid_projection_points);

      // 只在同一像素内比较深度。不要用邻域最小深度：地面在掠射角下，
      // 相邻像素的真实深度差可能超过遮挡阈值，会把正常地面成片误杀。
      cv::Mat zmin = zbuf;

      const float depth_invalid = std::numeric_limits<float>::max();
      auto depth_at = [&](int x, int y) -> float {
        if (x < 0 || x >= img_w || y < 0 || y >= img_h) return depth_invalid;
        return zmin.at<float>(y, x);
      };
      // 只接受相邻像素上的近/远深度突变，且当前点必须位于远侧。
      // 这样不会把连续的地面深度梯度当成遮挡，也不会误拒近侧边缘点。
      auto has_depth_edge_occluder = [&](int iu, int iv, float z) -> bool {
        if (!occlusion_edge_test) return false;
        const int r = occlusion_edge_radius;
        const auto edge_jump = [](float zn) {
          return std::max(0.35f, 0.15f * zn);
        };
        const float far_match = std::max(0.30f, 0.15f * z);
        for (int y = std::max(1, iv - r); y <= std::min(img_h - 2, iv + r); ++y)
        {
          for (int x = std::max(1, iu - r); x < std::min(img_w - 1, iu + r); ++x)
          {
            const float z0 = depth_at(x, y);
            const float z1 = depth_at(x + 1, y);
            if (z0 >= depth_invalid * 0.5f || z1 >= depth_invalid * 0.5f) continue;
            const float zn = std::min(z0, z1);
            const float zf = std::max(z0, z1);
            if (zf - zn < edge_jump(zn)) continue;
            if (z > zf + far_match || z < zf - far_match) continue;
            if (z > zn + edge_jump(zn)) return true;
          }
        }
        for (int x = std::max(1, iu - r); x <= std::min(img_w - 2, iu + r); ++x)
        {
          for (int y = std::max(1, iv - r); y < std::min(img_h - 1, iv + r); ++y)
          {
            const float z0 = depth_at(x, y);
            const float z1 = depth_at(x, y + 1);
            if (z0 >= depth_invalid * 0.5f || z1 >= depth_invalid * 0.5f) continue;
            const float zn = std::min(z0, z1);
            const float zf = std::max(z0, z1);
            if (zf - zn < edge_jump(zn)) continue;
            if (z > zf + far_match || z < zf - far_match) continue;
            if (z > zn + edge_jump(zn)) return true;
          }
        }
        return false;
      };

      // 可选：保存实际送进取色阶段的图像和投影，供离线检查（默认关闭）。
      const char *overlay_dir_env = std::getenv("LIVO_OVERLAY_DIR");
      bool overlay_active = overlay_dir_env != nullptr && overlay_dir_env[0] != '\0' && !img_rgb.empty();
      cv::Mat color_overlay;
      if (overlay_active)
      {
        static double last_overlay_image_time = -1.0;
        if (std::abs(selected_image_time - last_overlay_image_time) < 1e-5)
          overlay_active = false;  // 同一图像的 LIO/VIO 分段只保存一次。
        else
        {
          last_overlay_image_time = selected_image_time;
          color_overlay = img_rgb.clone();
          // 先绘制全部有效几何投影，再执行 RGB 取色/遮挡判定。
          // 颜色仅表示相机系深度，不表示最终是否成功染色。
          for (const Projection &pr : projections)
          {
            if (!pr.valid) continue;
            uint8_t dr, dg, db;
            const float t = (pr.z - depth_color_min) /
                            std::max(1e-3, depth_color_max - depth_color_min);
            diagnosticColor(t, dr, dg, db);
            cv::circle(color_overlay, cv::Point(cvRound(pr.u), cvRound(pr.v)),
                       1, cv::Scalar(db, dg, dr), -1);
          }
        }
      }

      profile_mark("overlay");
      if (occlusion_color_test && occlusion_surface_test)
      {
        cv::Subdiv2D subdiv(cv::Rect(0, 0, img_w, img_h));
        std::unordered_map<int, float> surface_z;
        for (int y = 0; y < img_h; ++y)
        {
          for (int x = 0; x < img_w; ++x)
          {
            const float z = zmin.at<float>(y, x);
            if (!std::isfinite(z) || z <= 0.1f || z >= depth_invalid * 0.5f || z > 8.0f) continue;
            subdiv.insert(cv::Point2f(static_cast<float>(x), static_cast<float>(y)));
            surface_z[y * img_w + x] = z;
          }
        }
        std::vector<cv::Vec6f> triangle_list;
        subdiv.getTriangleList(triangle_list);
        profile_mark("subdiv", surface_z.size());
        const float max_edge_sqr = static_cast<float>(
            occlusion_surface_max_edge_px * occlusion_surface_max_edge_px);
        for (const cv::Vec6f &t : triangle_list)
        {
          cv::Point2f p[3] = {cv::Point2f(t[0], t[1]), cv::Point2f(t[2], t[3]),
                              cv::Point2f(t[4], t[5])};
          float z[3];
          bool good = true;
          float min_z = depth_invalid;
          for (int k = 0; k < 3; ++k)
          {
            const int x = cvRound(p[k].x), y = cvRound(p[k].y);
            const auto it = surface_z.find(y * img_w + x);
            if (x < 0 || x >= img_w || y < 0 || y >= img_h || it == surface_z.end())
            {
              good = false;
              break;
            }
            z[k] = it->second;
            min_z = std::min(min_z, z[k]);
          }
          if (!good) continue;
          float max_edge = 0.0f;
          for (int a = 0; a < 3; ++a)
            for (int b = a + 1; b < 3; ++b)
              max_edge = std::max(max_edge, static_cast<float>((p[a] - p[b]).dot(p[a] - p[b])));
          if (max_edge > max_edge_sqr) continue;
          const float depth_span = *std::max_element(z, z + 3) - min_z;
          if (depth_span > std::max(0.35f, 0.12f * min_z)) continue;
          const int xmin = std::max(0, static_cast<int>(std::floor(std::min({p[0].x, p[1].x, p[2].x}))));
          const int xmax = std::min(img_w - 1, static_cast<int>(std::ceil(std::max({p[0].x, p[1].x, p[2].x}))));
          const int ymin = std::max(0, static_cast<int>(std::floor(std::min({p[0].y, p[1].y, p[2].y}))));
          const int ymax = std::min(img_h - 1, static_cast<int>(std::ceil(std::max({p[0].y, p[1].y, p[2].y}))));
          const cv::Point2f e0 = p[1] - p[0], e1 = p[2] - p[0];
          const float den = e0.x * e1.y - e0.y * e1.x;
          if (std::abs(den) < 1e-5f) continue;
          for (int yy = ymin; yy <= ymax; ++yy)
          {
            for (int xx = xmin; xx <= xmax; ++xx)
            {
              const cv::Point2f q(static_cast<float>(xx), static_cast<float>(yy));
              const cv::Point2f e2 = q - p[0];
              const float w1 = (e2.x * e1.y - e2.y * e1.x) / den;
              const float w2 = (e0.x * e2.y - e0.y * e2.x) / den;
              const float w0 = 1.0f - w1 - w2;
              if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
              const float inv_z = w0 / z[0] + w1 / z[1] + w2 / z[2];
              if (inv_z <= 0.0f) continue;
              // Keep the nearest surface: triangles are rasterized in Delaunay
              // order, so overwriting unconditionally lets a farther background
              // triangle hide a nearer car/occluder surface and defeats the
              // occlusion test.
              const float depth = 1.0f / inv_z;
              float &dst = surface_depth.at<float>(yy, xx);
              if (depth < dst) dst = depth;
            }
          }
        }
        profile_mark("rasterize", triangle_list.size());
      }

      auto interpolate_surface_depth = [&](int u, int v, float &surface_z_out) -> bool {
        if (u < 0 || u >= img_w || v < 0 || v >= img_h) return false;
        const float z = surface_depth.at<float>(v, u);
        if (!std::isfinite(z) || z >= depth_invalid * 0.5f) return false;
        surface_z_out = z;
        return true;
      };

      profile_mark("before_sample", size);
      // 第二遍：图像取色。遮挡/弱回波只失去颜色，点本身全部保留。
      for (size_t i = 0; i < size; i++)
      {
        if (color_profile && i > 0 && i % 1000 == 0)
        {
          fprintf(stderr, "[ColorProfile] t=%.6f stage=sample_progress count=%zu/%zu\n",
                  LidarMeasures.last_lio_update_time, i, size);
        }
        PointTypeRGB pointRGB;
        pointRGB.x = pcl_wait_pub->points[i].x;
        pointRGB.y = pcl_wait_pub->points[i].y;
        pointRGB.z = pcl_wait_pub->points[i].z;
        pointRGB.r = pointRGB.g = pointRGB.b = 0;
        pointRGB.a = kUncoloredAlpha;

        const float intensity = pcl_wait_pub->points[i].intensity;
        const bool weak_return = min_color_intensity > 0.0 && intensity < min_color_intensity;
        const bool excessive_return = max_color_intensity > 0.0 && intensity >= max_color_intensity;
        if (weak_return) ++low_intensity_points;
        if (excessive_return) ++high_intensity_points;

        const Projection &pr = projections[i];
        bool have_color = false;
        if (pr.valid)
        {
          if (color_mode == "depth" || color_mode == "intensity")
          {
            float t = 0.0f;
            if (color_mode == "depth")
              t = (pr.z - depth_color_min) / std::max(1e-3, depth_color_max - depth_color_min);
            else
              t = intensity / std::max(1.0, intensity_color_max);
            diagnosticColor(t, pointRGB.r, pointRGB.g, pointRGB.b);
            pointRGB.a = kColorSampledAlpha;
            have_color = true;
            ++colored_points;
          }
          else if (!weak_return && !excessive_return && !img_rgb.empty())
          {
            bool occluded = false;
            bool edge_occluded = false;
            int iu = std::max(0, std::min(img_w - 1, static_cast<int>(pr.u)));
            int iv = std::max(0, std::min(img_h - 1, static_cast<int>(pr.v)));
            if (occlusion_color_test)
            {
              const float zref = zmin.at<float>(iv, iu);
              const float threshold = zref + occlusion_depth_bias +
                                       occlusion_rel_depth_bias * zref;
              if (zref < std::numeric_limits<float>::max() * 0.5f && pr.z > threshold)
                occluded = true;
              if (!occluded && has_depth_edge_occluder(iu, iv, pr.z))
              {
                occluded = true;
                edge_occluded = true;
                ++edge_occluded_points;
              }
              float surface_z_value = 0.0f;
              if (!occluded &&
                  interpolate_surface_depth(iu, iv, surface_z_value) &&
                  pr.z > surface_z_value + std::max(0.5f, 0.15f * surface_z_value))
              {
                occluded = true;
                ++surface_occluded_points;
              }
            }

            if (occluded)
            {
              ++occluded_points;
            }
            else
            {
              V2D pc(pr.u, pr.v);
              V3F pixel = vio_manager->getInterpolatedPixel(img_rgb, pc);
              if (recolor_active_ && photometric_compensation)
              {
                const float gain = static_cast<float>(recolor_gain_);
                pixel[0] = std::clamp(pixel[0] * gain, 0.0f, 255.0f);
                pixel[1] = std::clamp(pixel[1] * gain, 0.0f, 255.0f);
                pixel[2] = std::clamp(pixel[2] * gain, 0.0f, 255.0f);
              }
              pointRGB.r = pixel[2];
              pointRGB.g = pixel[1];
              pointRGB.b = pixel[0];
              pointRGB.a = kColorSampledAlpha;
              have_color = true;
              ++colored_points;
            }
          }
        }
        // Save exactly the published colored cloud. With
        // keep_uncolored_points=false this guarantees there are no black
        // placeholders and no divergence between ROS output and the PCD map.
        if (have_color && global_color_active_)
        {
          accumulateGlobalColor(i, pointRGB, pr.z, pr.u, pr.v, img_w, img_h);
          if (offline_global_fusion != "best")
            accumulateMeanCellsForVoxel(global_frame_voxel_ids_[i], color_Rcw_, color_Pcw_,
                                        img_rgb, recolor_gain_, zmin, surface_depth,
                                        img_w, img_h);
        }
        else if (have_color && self_recolor_active_)
        {
          accumulateSelfPointColor(pointRGB, pointRGB, pr.z, pr.u, pr.v, img_w, img_h);
          if (self_raw_cloud_) self_raw_cloud_->push_back(pointRGB);
        }
        else if (have_color)
        {
          laserCloudWorldRGB->push_back(pointRGB);
          laserCloudWorldRGBSave->push_back(pointRGB);
          if (save_color_intensity) color_intensity_save_.push_back(intensity);
        }
        else if (keep_uncolored_points && !global_color_active_)
        {
          laserCloudWorldRGBSave->push_back(pointRGB);
          if (save_color_intensity) color_intensity_save_.push_back(intensity);
        }
      }
      if (overlay_active)
      {
        static int overlay_index = 0;
        cv::putText(color_overlay, "depth colour (camera z): blue=1m red=12m; all valid projections",
                    cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "frame %04d  t=%.3f", overlay_index, selected_image_time);
        cv::putText(color_overlay, buf, cv::Point(8, 36), cv::FONT_HERSHEY_SIMPLEX,
                    0.42, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        char name[512];
        std::snprintf(name, sizeof(name), "%s/overlay_%04d.png", overlay_dir_env, overlay_index++);
        cv::imwrite(name, color_overlay);
      }
      const double signed_image_lag = selected_image_time > 0.0
          ? LidarMeasures.last_lio_update_time - selected_image_time : -1.0;
      // #region debug-point C:color-projection-pose
      if (poseDiagEnabled())
      {
        double cqx, cqy, cqz, cqw;
        const V3D color_cwi = -color_Rcw_.transpose() * color_Pcw_;
        poseDiagQuat(color_Rcw_.transpose(), cqx, cqy, cqz, cqw);
        RCLCPP_INFO(this->node->get_logger(),
                    "[POSEDIAG] ev=color_project seg=%.6f phase=%s source=%s saved_before=%zu n=%zu visible=%zu colored=%zu occluded=%zu base=%.6f selected=%.6f pose_t=%.6f interp=%d img_age=%.4f cam_center=%.9f %.9f %.9f cam_q=%.9f %.9f %.9f %.9f",
                    LidarMeasures.last_lio_update_time,
                    LidarMeasures.lio_vio_flg == VIO ? "VIO" : "LIO",
                    LidarMeasures.lio_vio_flg == VIO ? "vio_opt" : "lio_or_interp",
                    pcl_wait_save->size(), size, valid_projection_points, colored_points,
                    occluded_points, base_image_time, selected_image_time, color_pose_time_,
                    pose_interpolated ? 1 : 0, image_age, color_cwi.x(), color_cwi.y(),
                    color_cwi.z(), cqx, cqy, cqz, cqw);
      }
      // #endregion
      if (color_debug_log && LidarMeasures.lio_vio_flg == LIO)
      {
        RCLCPP_INFO(this->node->get_logger(),
                    "[ColorPose] seg=%.6f img_lag=%+.4f interp=%d pose_t=%.6f age=%.3f "
                    "interp_ok=%ld fallback=%ld future=%ld",
                    LidarMeasures.last_lio_update_time, signed_image_lag, pose_interpolated ? 1 : 0,
                    color_pose_time_, image_age, color_pose_interp_total_,
                    color_pose_interp_fallback_total_, color_future_image_total_);
      }
      RCLCPP_INFO_THROTTLE(this->node->get_logger(), *this->node->get_clock(), 5000,
                           "[Color] mode=%s I=[%.1f,%.1f) occ=%d edge=%d surf=%d age=%.3f lag=%+.3f interp=%d queued=%zu visible=%zu colored=%zu weak=%zu high=%zu occluded=%zu edge_reject=%zu surf_reject=%zu published=%zu saved=%zu",
                           color_mode.c_str(), min_color_intensity,
                           max_color_intensity > 0.0 ? max_color_intensity : 256.0,
                           occlusion_color_test ? 1 : 0, occlusion_edge_test ? 1 : 0,
                           occlusion_surface_test ? 1 : 0,
                           image_age, signed_image_lag, pose_interpolated ? 1 : 0,
                           size, valid_projection_points, colored_points, low_intensity_points,
                           high_intensity_points, occluded_points, edge_occluded_points,
                           surface_occluded_points,
                           laserCloudWorldRGB->size(), laserCloudWorldRGBSave->size());
      if (save_diag) { diag_visible_pts += valid_projection_points; }
    }
  }

  /*** Publish Frame ***/
  sensor_msgs::msg::PointCloud2 laserCloudmsg;
  if (slam_mode_ == LIVO && LidarMeasures.lio_vio_flg == VIO)
  {
    pcl::toROSMsg(*laserCloudWorldRGB, laserCloudmsg);
  }
  if (slam_mode_ == ONLY_LIO || slam_mode_ == ONLY_LO)
  { 
    pcl::toROSMsg(*pcl_w_wait_pub, laserCloudmsg); 
  }
  laserCloudmsg.header.stamp = this->node->get_clock()->now(); //.fromSec(last_timestamp_lidar);
  laserCloudmsg.header.frame_id = "camera_init";
  if (offline_mode == "online" && rclcpp::ok()) pubLaserCloudFullRes->publish(laserCloudmsg);

  /**************** save map ****************/
  /* 1. make sure you have enough memories
  /* 2. noted that pcd save will influence the real-time performences **/
  double update_time = 0.0;
  if (LidarMeasures.lio_vio_flg == VIO) {
    update_time = LidarMeasures.measures.back().vio_time;
  } else { // LIO / LO
    update_time = LidarMeasures.measures.back().lio_time;
  }
  std::stringstream ss_time;
  ss_time << std::fixed << std::setprecision(6) << update_time;

  profile_mark("sample_done", laserCloudWorldRGBSave->size());
  if (pcd_save_en && !global_color_active_ && !self_recolor_active_)
  {
    static int scan_wait_num = 0;

    switch (pcd_save_type)
    {
      case 0: /** world frame **/
        if (slam_mode_ == LIVO)
        {
          *pcl_wait_save += *laserCloudWorldRGBSave;
          if (save_diag) { ++diag_settle; diag_settle_pts += laserCloudWorldRGBSave->size(); }
        }
        else
        {
          *pcl_wait_save_intensity += *pcl_w_wait_pub;
        }
        if(LidarMeasures.lio_vio_flg == LIO || LidarMeasures.lio_vio_flg == LO) scan_wait_num++;
        break;

      case 1: /** body frame **/
        if (LidarMeasures.lio_vio_flg == LIO || LidarMeasures.lio_vio_flg == LO)
        {
          int size = feats_undistort->points.size();
          PointCloudXYZI::Ptr laserCloudBody(new PointCloudXYZI(size, 1));
          for (int i = 0; i < size; i++)
          {
            RGBpointBodyLidarToIMU(&feats_undistort->points[i], &laserCloudBody->points[i]);
          }
          *pcl_wait_save_intensity += *laserCloudBody;
          scan_wait_num++;
          cout << "save body frame points: " << pcl_wait_save_intensity->points.size() << endl;
        }
        pcd_save_interval = 1;
        
        break;

      default:
        pcd_save_interval = 1;
        scan_wait_num++;
        break;
    }
    if ((pcl_wait_save->size() > 0 || pcl_wait_save_intensity->size() > 0) && pcd_save_interval > 0 && scan_wait_num >= pcd_save_interval)
    {
      string all_points_dir(string(string(ROOT_DIR) + "Log/pcd/") + ss_time.str() + string(".pcd"));

      pcl::PCDWriter pcd_writer;

      cout << "current scan saved to " << all_points_dir << endl;
      if (pcl_wait_save->points.size() > 0)
      {
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save); // pcl::io::savePCDFileASCII(all_points_dir, *pcl_wait_save);
        PointCloudXYZRGB().swap(*pcl_wait_save);
      }
      if(pcl_wait_save_intensity->points.size() > 0)
      {
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save_intensity);
        PointCloudXYZI().swap(*pcl_wait_save_intensity);
      }
      scan_wait_num = 0;

      // 滚动窗口：本片彩色点云已经落盘，把这批帧的原始数据（整幅图像 + 视觉地图点）
      // 一起释放；stamp_ == update_time 的当前帧点保留，留到下一轮继续匹配。
      if (slam_mode_ == LIVO && img_en) vio_manager->pruneVisualMap(update_time);
    }
    
    if(LidarMeasures.lio_vio_flg == LIO || LidarMeasures.lio_vio_flg == LO)
    {
      Eigen::Quaterniond q(_state.rot_end);
      fout_lidar_pos << std::fixed << std::setprecision(6);
      fout_lidar_pos <<  LidarMeasures.measures.back().lio_time << " " << _state.pos_end[0] << " " << _state.pos_end[1] << " " << _state.pos_end[2] << " " << q.x() << " " << q.y() << " " << q.z()
          << " " << q.w() << " " << endl;
    }
  }

  // 视觉地图滚动窗口：只保留最近 visual_map_window_sec 秒的视觉地图点，
  // 从而释放旧帧的图像金字塔（官方默认不裁剪，长序列会 OOM）。
  if (slam_mode_ == LIVO && img_en && visual_map_window_sec > 0)
  {
    static int prune_scan_cnt = 0;
    if (++prune_scan_cnt >= 100)
    {
      prune_scan_cnt = 0;
      vio_manager->pruneVisualMap(update_time - visual_map_window_sec);
    }
  }
  if (img_save_en && LidarMeasures.lio_vio_flg == VIO)
  {
    static int img_wait_num = 0;
    img_wait_num++;

    if (img_save_interval > 0 && img_wait_num >= img_save_interval)
    {
      imwrite(string(string(ROOT_DIR) + "Log/image/") + ss_time.str() + string(".png"), vio_manager->img_rgb);
      
      Eigen::Quaterniond q(_state.rot_end);
      fout_visual_pos << std::fixed << std::setprecision(6);
      fout_visual_pos << LidarMeasures.measures.back().vio_time << " " << _state.pos_end[0] << " " << _state.pos_end[1] << " " << _state.pos_end[2] << " "
            << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
      img_wait_num = 0;
    }
  }

  // Only clear after the queued points were actually traversed by a projection.
  // Otherwise an image-less/incomplete VIO attempt must not lose LIO geometry.
  if (projection_run)
  {
    if (recolor_active_ && recolor_task_)
    {
      const size_t task_point_count = pcl_wait_pub->size();
      if (!global_color_active_ && !self_recolor_active_)
      {
        recolor_colored_total_ += colored_points;
        recolor_uncolored_total_ += task_point_count - colored_points;
      }
      else if (self_recolor_active_)
      {
        recolor_colored_total_ += colored_points;
        recolor_uncolored_total_ += task_point_count - colored_points;
      }
      RCLCPP_INFO(this->node->get_logger(),
                  "[Recolor] mode=%s task=%llu/%llu raw_t=%.6f src=%u expo=%.6f gain=%.4f points=%zu colored=%zu occluded=%zu saved=%zu totals(color=%llu uncolored=%llu)",
                  global_color_active_ ? "global" : (self_recolor_active_ ? "self" : "tasks"),
                  static_cast<unsigned long long>(recolor_task_->original_id ? recolor_task_->original_id : recolor_task_->id),
                  static_cast<unsigned long long>(recolor_cursor_),
                  recolor_task_->image_raw_time, recolor_task_->source,
                  recolor_task_->inv_expo_time, recolor_gain_, task_point_count, colored_points,
                  occluded_points, laserCloudWorldRGBSave->size(),
                  static_cast<unsigned long long>(recolor_colored_total_),
                  static_cast<unsigned long long>(recolor_uncolored_total_));
      if (!global_color_active_ && !self_recolor_active_ && depth_history_window > 0 && !pcl_wait_pub->empty())
      {
        depth_history_.push_back(
            {PointCloudXYZI::Ptr(new PointCloudXYZI(*pcl_wait_pub)), recolor_task_->seg_time});
      }
      PointCloudXYZI().swap(*pcl_wait_pub);
      PointCloudXYZI().swap(*pcl_w_wait_pub);
      pcl_w_wait_pub_queued_ = false;
      pcl_w_wait_pub_settled_ = true;
      recolor_task_ = nullptr;
      recolor_image_.release();
      profile_mark("function_exit");
      return;
    }
    if (occlusion_color_test && depth_history_window > 0 && !pcl_wait_pub->empty())
    {
      PointCloudXYZI::Ptr history_cloud(new PointCloudXYZI(*pcl_wait_pub));
      depth_history_.push_back({history_cloud, LidarMeasures.last_lio_update_time});
    }
    PointCloudXYZI().swap(*pcl_wait_pub);
    pcl_w_wait_pub_queued_ = false;
    pcl_w_wait_pub_settled_ = true;
  }
  if(LidarMeasures.lio_vio_flg == VIO || projection_run) PointCloudXYZI().swap(*pcl_w_wait_pub);
  if (save_diag && diag_calls % 50 == 0)
  {
    RCLCPP_INFO(this->node->get_logger(),
                "[SaveDiag] calls=%ld empty=%ld lio_new=%ld lio_app=%ld lio_drop=%ld drop_pts=%ld settle=%ld settle_pts=%ld queued_pts=%ld visible_pts=%ld",
                diag_calls, diag_empty, diag_lio_new, diag_lio_app, diag_lio_drop,
                diag_drop_pts, diag_settle, diag_settle_pts, diag_queued_pts, diag_visible_pts);
  }
  profile_mark("function_exit");
}

void LIVMapper::publish_visual_sub_map(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubSubVisualMap)
{
  PointCloudXYZI::Ptr laserCloudFullRes(visual_sub_map);
  int size = laserCloudFullRes->points.size(); if (size == 0) return;
  PointCloudXYZI::Ptr sub_pcl_visual_map_pub(new PointCloudXYZI());
  *sub_pcl_visual_map_pub = *laserCloudFullRes;
  if (1)
  {
    sensor_msgs::msg::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*sub_pcl_visual_map_pub, laserCloudmsg);
    laserCloudmsg.header.stamp = this->node->get_clock()->now();
    laserCloudmsg.header.frame_id = "camera_init";
    pubSubVisualMap->publish(laserCloudmsg);
  }
}

void LIVMapper::publish_effect_world(const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr &pubLaserCloudEffect, const std::vector<PointToPlane> &ptpl_list)
{
  int effect_feat_num = ptpl_list.size();
  PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(effect_feat_num, 1));
  for (int i = 0; i < effect_feat_num; i++)
  {
    laserCloudWorld->points[i].x = ptpl_list[i].point_w_[0];
    laserCloudWorld->points[i].y = ptpl_list[i].point_w_[1];
    laserCloudWorld->points[i].z = ptpl_list[i].point_w_[2];
  }
  sensor_msgs::msg::PointCloud2 laserCloudFullRes3;
  pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
  laserCloudFullRes3.header.stamp = this->node->get_clock()->now();
  laserCloudFullRes3.header.frame_id = "camera_init";
  pubLaserCloudEffect->publish(laserCloudFullRes3);
}

template <typename T> void LIVMapper::set_posestamp(T &out)
{
  out.position.x = _state.pos_end(0);
  out.position.y = _state.pos_end(1);
  out.position.z = _state.pos_end(2);
  out.orientation.x = geoQuat.x;
  out.orientation.y = geoQuat.y;
  out.orientation.z = geoQuat.z;
  out.orientation.w = geoQuat.w;
}

void LIVMapper::publish_odometry(const rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr &pubOdomAftMapped)
{
  odomAftMapped.header.frame_id = "camera_init";
  odomAftMapped.child_frame_id = "aft_mapped";
  // [Super-LIVO 消融仪器化] 发布时刻改用 lidar 帧时刻（与 Log/result/*.txt 同基）。
  // 原始实现为 node->get_clock()->now()（墙钟，含 0~110ms 发布延迟）。
  odomAftMapped.header.stamp = sec2Stamp(LidarMeasures.last_lio_update_time);
  set_posestamp(odomAftMapped.pose.pose);

  static std::shared_ptr<tf2_ros::TransformBroadcaster> br;
  br = std::make_shared<tf2_ros::TransformBroadcaster>(this->node);
  tf2::Transform transform;
  tf2::Quaternion q;
  transform.setOrigin(tf2::Vector3(_state.pos_end(0), _state.pos_end(1), _state.pos_end(2)));
  q.setW(geoQuat.w);
  q.setX(geoQuat.x);
  q.setY(geoQuat.y);
  q.setZ(geoQuat.z);
  transform.setRotation(q);
  br->sendTransform(geometry_msgs::msg::TransformStamped(createTransformStamped(transform, odomAftMapped.header.stamp, "camera_init", "aft_mapped")));
  pubOdomAftMapped->publish(odomAftMapped);
}

void LIVMapper::publish_mavros(const rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr &mavros_pose_publisher)
{
  msg_body_pose.header.stamp = this->node->get_clock()->now();
  msg_body_pose.header.frame_id = "camera_init";
  set_posestamp(msg_body_pose.pose);
  mavros_pose_publisher->publish(msg_body_pose);
}

void LIVMapper::publish_path(const rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr &pubPath)
{
  set_posestamp(msg_body_pose.pose);
  msg_body_pose.header.stamp = this->node->get_clock()->now();
  msg_body_pose.header.frame_id = "camera_init";
  path.poses.push_back(msg_body_pose);
  pubPath->publish(path);
}