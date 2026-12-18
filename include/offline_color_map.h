#ifndef FL2_OFFLINE_COLOR_MAP_H
#define FL2_OFFLINE_COLOR_MAP_H

#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace fl2_offline
{

constexpr uint32_t kColorMapVersion = 1;
constexpr size_t kColorMapHeaderBytes = 64;
constexpr size_t kColorTaskHeaderBytes = 320;

struct ColorPoint
{
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float intensity = 0.0f;
};

struct ColorTask
{
  uint64_t id = 0;
  double image_raw_time = -1.0;
  double image_time = -1.0;
  double seg_time = -1.0;
  double inv_expo_time = 1.0;
  // Row-major camera-from-world rotation and translation.
  std::array<double, 9> Rcw{};
  std::array<double, 3> Pcw{};
  // VIO-updated IMU-from-world pose, retained for auditing.
  std::array<double, 9> Rwi{};
  std::array<double, 3> Pwi{};
  uint32_t source = 0;  // 0 = LIO/fallback, 1 = VIO
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t flags = 0;
  // Transient: legacy maps may lack raw stamps for borrowed LIO images.
  bool raw_inferred = false;
  uint64_t original_id = 0;
  std::vector<ColorPoint> points;

  void setIdentityPoses();
};

class ColorMapWriter
{
public:
  ~ColorMapWriter();
  bool open(const std::string &path, std::string &error);
  bool writeTask(const ColorTask &task, std::string &error);
  bool close();
  uint64_t taskCount() const { return task_count_; }
  uint64_t pointCount() const { return point_count_; }

private:
  std::ofstream stream_;
  uint64_t task_count_ = 0;
  uint64_t point_count_ = 0;
  bool failed_ = false;
};

class ColorMapReader
{
public:
  static bool read(const std::string &path, std::vector<ColorTask> &tasks,
                   std::string &error);
};

}  // namespace fl2_offline

#endif
