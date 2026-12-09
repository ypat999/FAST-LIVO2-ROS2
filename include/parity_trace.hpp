#ifndef FAST_LIVO_PARITY_TRACE_HPP
#define FAST_LIVO_PARITY_TRACE_HPP

#include "common_lib.h"
#include "voxel_map.h"
#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <mutex>
#include <ostream>
#include <string>

namespace fast_livo_parity {

inline std::mutex &traceMutex()
{
  static std::mutex mutex;
  return mutex;
}

inline std::string hexDigest(const unsigned char *digest, unsigned int length);

inline std::string bytesSha256(const void *data, size_t size)
{
  SHA256_CTX ctx;
  SHA256_Init(&ctx);
  if (size != 0) SHA256_Update(&ctx, data, size);
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  SHA256_Final(digest.data(), &ctx);
  return hexDigest(digest.data(), digest.size());
}

inline std::string hexDigest(const unsigned char *digest, unsigned int length)
{
  static const char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(length * 2);
  for (unsigned int i = 0; i < length; ++i) {
    result.push_back(digits[digest[i] >> 4]);
    result.push_back(digits[digest[i] & 0x0f]);
  }
  return result;
}

template <typename Derived>
void updateMatrixSha(SHA256_CTX &ctx, const Eigen::MatrixBase<Derived> &matrix)
{
  for (Eigen::Index r = 0; r < matrix.rows(); ++r) {
    for (Eigen::Index c = 0; c < matrix.cols(); ++c) {
      const double value = static_cast<double>(matrix(r, c));
      SHA256_Update(&ctx, &value, sizeof(value));
    }
  }
}

inline std::string pvListSha256(const std::vector<pointWithVar> &points)
{
  SHA256_CTX ctx;
  SHA256_Init(&ctx);
  const uint64_t count = points.size();
  SHA256_Update(&ctx, &count, sizeof(count));
  for (const auto &p : points) {
    updateMatrixSha(ctx, p.point_b);
    updateMatrixSha(ctx, p.point_i);
    updateMatrixSha(ctx, p.point_w);
    updateMatrixSha(ctx, p.var_nostate);
    updateMatrixSha(ctx, p.body_var);
    updateMatrixSha(ctx, p.var);
    updateMatrixSha(ctx, p.point_crossmat);
    updateMatrixSha(ctx, p.normal);
  }
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  SHA256_Final(digest.data(), &ctx);
  return hexDigest(digest.data(), digest.size());
}

inline std::string pointCloudSha256(const PointCloudXYZI::Ptr &cloud)
{
  SHA256_CTX ctx;
  SHA256_Init(&ctx);
  const uint64_t count = cloud ? cloud->size() : 0;
  SHA256_Update(&ctx, &count, sizeof(count));
  if (cloud) {
    for (const auto &p : cloud->points) {
      const float fields[4] = {p.x, p.y, p.z, p.intensity};
      SHA256_Update(&ctx, fields, sizeof(fields));
    }
  }
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  SHA256_Final(digest.data(), &ctx);
  return hexDigest(digest.data(), digest.size());
}

inline void updateRawSha(SHA256_CTX &ctx, const void *data, size_t size)
{
  SHA256_Update(&ctx, data, size);
}

template <typename Scalar>
void updateScalarSha(SHA256_CTX &ctx, const Scalar &value)
{
  updateRawSha(ctx, &value, sizeof(value));
}

inline void updatePlaneSha(SHA256_CTX &ctx, const VoxelPlane &plane)
{
  updateMatrixSha(ctx, plane.center_);
  updateMatrixSha(ctx, plane.normal_);
  // y/x_normal_ are assigned only for planar nodes; avoid hashing
  // uninitialized storage on the non-planar branch.
  updateScalarSha(ctx, plane.is_plane_);
  if (plane.is_plane_) {
    updateMatrixSha(ctx, plane.y_normal_);
    updateMatrixSha(ctx, plane.x_normal_);
  }
  updateMatrixSha(ctx, plane.covariance_);
  updateMatrixSha(ctx, plane.plane_var_);
  updateScalarSha(ctx, plane.radius_);
  updateScalarSha(ctx, plane.min_eigen_value_);
  updateScalarSha(ctx, plane.mid_eigen_value_);
  updateScalarSha(ctx, plane.max_eigen_value_);
  updateScalarSha(ctx, plane.d_);
  updateScalarSha(ctx, plane.points_size_);
  updateScalarSha(ctx, plane.is_init_);
  updateScalarSha(ctx, plane.id_);
  updateScalarSha(ctx, plane.is_update_);
}

inline void updateOctreeSha(SHA256_CTX &ctx, const VoxelOctoTree *node)
{
  const uint8_t present = node ? 1 : 0;
  updateScalarSha(ctx, present);
  if (!node) return;
  updateScalarSha(ctx, node->layer_);
  updateScalarSha(ctx, node->octo_state_);
  updateScalarSha(ctx, node->voxel_center_);
  updateScalarSha(ctx, node->quater_length_);
  updateScalarSha(ctx, node->planer_threshold_);
  updateScalarSha(ctx, node->points_size_threshold_);
  updateScalarSha(ctx, node->update_size_threshold_);
  updateScalarSha(ctx, node->max_points_num_);
  updateScalarSha(ctx, node->max_layer_);
  updateScalarSha(ctx, node->new_points_);
  updateScalarSha(ctx, node->init_octo_);
  updateScalarSha(ctx, node->update_enable_);
  const uint64_t temp_count = node->temp_points_.size();
  updateScalarSha(ctx, temp_count);
  for (const auto &p : node->temp_points_) {
    updateMatrixSha(ctx, p.point_b);
    updateMatrixSha(ctx, p.point_i);
    updateMatrixSha(ctx, p.point_w);
    updateMatrixSha(ctx, p.var_nostate);
    updateMatrixSha(ctx, p.body_var);
    updateMatrixSha(ctx, p.var);
    updateMatrixSha(ctx, p.point_crossmat);
    updateMatrixSha(ctx, p.normal);
  }
  const uint8_t has_plane = node->plane_ptr_ ? 1 : 0;
  updateScalarSha(ctx, has_plane);
  if (node->plane_ptr_) updatePlaneSha(ctx, *node->plane_ptr_);
  for (int i = 0; i < 8; ++i) updateOctreeSha(ctx, node->leaves_[i]);
}

inline std::string voxelMapSha256(
    const std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> &voxel_map)
{
  std::vector<const VOXEL_LOCATION *> keys;
  keys.reserve(voxel_map.size());
  for (const auto &entry : voxel_map) keys.push_back(&entry.first);
  std::sort(keys.begin(), keys.end(), [](const auto *a, const auto *b) {
    if (a->x != b->x) return a->x < b->x;
    if (a->y != b->y) return a->y < b->y;
    return a->z < b->z;
  });
  SHA256_CTX ctx;
  SHA256_Init(&ctx);
  const uint64_t count = keys.size();
  updateScalarSha(ctx, count);
  for (const auto *key : keys) {
    updateScalarSha(ctx, key->x);
    updateScalarSha(ctx, key->y);
    updateScalarSha(ctx, key->z);
    const auto iter = voxel_map.find(*key);
    updateOctreeSha(ctx, iter->second);
  }
  std::array<unsigned char, SHA256_DIGEST_LENGTH> digest{};
  SHA256_Final(digest.data(), &ctx);
  return hexDigest(digest.data(), digest.size());
}

inline void writeStateJson(std::ostream &out, const char *name, const StatesGroup &state)
{
  out << '"' << name << "\":{\"rot\":[";
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (r != 0 || c != 0) out << ',';
      out << state.rot_end(r, c);
    }
  }
  out << "],\"pos\":[";
  for (int i = 0; i < 3; ++i) out << (i ? ',' : ' ') << state.pos_end(i);
  out << "],\"vel\":[";
  for (int i = 0; i < 3; ++i) out << (i ? ',' : ' ') << state.vel_end(i);
  out << "],\"bias_g\":[";
  for (int i = 0; i < 3; ++i) out << (i ? ',' : ' ') << state.bias_g(i);
  out << "],\"bias_a\":[";
  for (int i = 0; i < 3; ++i) out << (i ? ',' : ' ') << state.bias_a(i);
  out << "],\"gravity\":[";
  for (int i = 0; i < 3; ++i) out << (i ? ',' : ' ') << state.gravity(i);
  out << "],\"inv_expo\":" << state.inv_expo_time;
  out << ",\"cov\":[";
  for (int r = 0; r < DIM_STATE; ++r) {
    for (int c = 0; c < DIM_STATE; ++c) {
      if (r != 0 || c != 0) out << ',';
      out << state.cov(r, c);
    }
  }
  out << "]}";
}

}  // namespace fast_livo_parity

#endif
