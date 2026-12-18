#include "offline_color_map.h"

#include <cstring>
#include <limits>
#include <numeric>

namespace fl2_offline
{
namespace
{

constexpr char kMagic[8] = {'F', 'L', '2', 'C', 'O', 'L', 'R', '1'};

template <typename T>
void put(void *dst, const T &value)
{
  std::memcpy(dst, &value, sizeof(T));
}

template <typename T>
bool get(const uint8_t *data, size_t capacity, size_t &offset, T &value)
{
  if (offset > capacity || sizeof(T) > capacity - offset) return false;
  std::memcpy(&value, data + offset, sizeof(T));
  offset += sizeof(T);
  return true;
}

void writePad(std::ostream &out, size_t used, size_t total)
{
  static const char zeros[64] = {};
  if (used < total) out.write(zeros, static_cast<std::streamsize>(total - used));
}

}  // namespace

void ColorTask::setIdentityPoses()
{
  Rcw = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  Rwi = Rcw;
  Pcw.fill(0.0);
  Pwi.fill(0.0);
}

ColorMapWriter::~ColorMapWriter()
{
  // An explicit successful close has already closed the stream. If unwinding
  // before finalization (including an exception), never publish complete=1.
  if (stream_.is_open())
  {
    failed_ = true;
    close();
  }
}

bool ColorMapWriter::open(const std::string &path, std::string &error)
{
  close();
  stream_.open(path, std::ios::binary | std::ios::trunc);
  if (!stream_)
  {
    error = "cannot open color map for writing: " + path;
    return false;
  }
  uint8_t header[kColorMapHeaderBytes] = {};
  std::memcpy(header, kMagic, sizeof(kMagic));
  size_t off = 8;
  put(header + off, kColorMapVersion); off += 4;
  const uint32_t header_bytes = static_cast<uint32_t>(kColorMapHeaderBytes);
  put(header + off, header_bytes); off += 4;
  const uint32_t task_bytes = static_cast<uint32_t>(kColorTaskHeaderBytes);
  put(header + off, task_bytes); off += 4;
  // Task and point counts are patched by finalize in a later revision. Until
  // then the reader trusts per-record lengths and validates file structure.
  stream_.write(reinterpret_cast<const char *>(header), sizeof(header));
  if (!stream_)
  {
    error = "cannot write color map header: " + path;
    return false;
  }
  task_count_ = 0;
  point_count_ = 0;
  failed_ = false;
  return true;
}

bool ColorMapWriter::writeTask(const ColorTask &task, std::string &error)
{
  if (failed_ || !stream_)
  {
    error = "color map writer is not writable";
    failed_ = true;
    return false;
  }
  if (task.points.size() > std::numeric_limits<uint32_t>::max())
  {
    error = "color task contains too many points";
    return false;
  }

  uint8_t header[kColorTaskHeaderBytes] = {};
  size_t off = 0;
  put(header + off, task.id); off += 8;
  put(header + off, task.image_raw_time); off += 8;
  put(header + off, task.image_time); off += 8;
  put(header + off, task.seg_time); off += 8;
  put(header + off, task.inv_expo_time); off += 8;
  for (double v : task.Rcw) { put(header + off, v); off += 8; }
  for (double v : task.Pcw) { put(header + off, v); off += 8; }
  for (double v : task.Rwi) { put(header + off, v); off += 8; }
  for (double v : task.Pwi) { put(header + off, v); off += 8; }
  put(header + off, task.source); off += 4;
  put(header + off, task.width); off += 4;
  put(header + off, task.height); off += 4;
  put(header + off, task.flags); off += 4;
  const uint64_t point_count = task.points.size();
  put(header + off, point_count); off += 8;
  const uint64_t payload_bytes = point_count * sizeof(ColorPoint);
  put(header + off, payload_bytes); off += 8;
  if (off > kColorTaskHeaderBytes)
  {
    error = "color task header overflow";
    return false;
  }
  stream_.write(reinterpret_cast<const char *>(header), static_cast<std::streamsize>(off));
  writePad(stream_, off, kColorTaskHeaderBytes);
  stream_.write(reinterpret_cast<const char *>(task.points.data()),
                static_cast<std::streamsize>(payload_bytes));
  if (!stream_)
  {
    error = "failed writing color task " + std::to_string(task.id);
    failed_ = true;
    return false;
  }
  ++task_count_;
  point_count_ += point_count;
  return true;
}

bool ColorMapWriter::close()
{
  if (!stream_.is_open()) return !failed_;
  const bool can_finalize = !failed_ && stream_.good();
  const uint64_t tasks = task_count_;
  const uint64_t points = point_count_;
  const uint32_t complete = can_finalize ? 1u : 0u;
  stream_.seekp(20, std::ios::beg);
  stream_.write(reinterpret_cast<const char *>(&tasks), sizeof(tasks));
  stream_.write(reinterpret_cast<const char *>(&points), sizeof(points));
  stream_.write(reinterpret_cast<const char *>(&complete), sizeof(complete));
  stream_.flush();
  stream_.close();
  const bool ok = can_finalize && static_cast<bool>(stream_);
  failed_ = failed_ || !ok;
  return ok;
}

bool ColorMapReader::read(const std::string &path, std::vector<ColorTask> &tasks,
                          std::string &error)
{
  tasks.clear();
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
  {
    error = "cannot open color map: " + path;
    return false;
  }
  const std::streamoff file_size = in.tellg();
  if (file_size < static_cast<std::streamoff>(kColorMapHeaderBytes))
  {
    error = "color map is truncated: " + path;
    return false;
  }
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(file_size));
  if (!in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
  {
    error = "cannot read color map: " + path;
    return false;
  }

  size_t off = 0;
  if (std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0)
  {
    error = "bad color map magic";
    return false;
  }
  off = 8;
  uint32_t version = 0, header_bytes = 0, task_bytes = 0;
  uint64_t expected_tasks = 0, expected_points = 0;
  uint32_t complete = 0;
  if (!get(bytes.data(), bytes.size(), off, version) ||
      !get(bytes.data(), bytes.size(), off, header_bytes) ||
      !get(bytes.data(), bytes.size(), off, task_bytes) ||
      !get(bytes.data(), bytes.size(), off, expected_tasks) ||
      !get(bytes.data(), bytes.size(), off, expected_points) ||
      !get(bytes.data(), bytes.size(), off, complete) ||
      version != kColorMapVersion || header_bytes != kColorMapHeaderBytes ||
      task_bytes != kColorTaskHeaderBytes || complete != 1)
  {
    error = "unsupported, incomplete, or unclosed color map";
    return false;
  }
  off = header_bytes;
  uint64_t expected_id = 0;
  while (off < bytes.size())
  {
    if (bytes.size() - off < kColorTaskHeaderBytes)
    {
      error = "truncated color task header at byte " + std::to_string(off);
      return false;
    }
    const size_t task_off = off;
    size_t p = off;
    ColorTask task;
    uint64_t point_count = 0, payload_bytes = 0;
    if (!get(bytes.data(), bytes.size(), p, task.id) ||
        !get(bytes.data(), bytes.size(), p, task.image_raw_time) ||
        !get(bytes.data(), bytes.size(), p, task.image_time) ||
        !get(bytes.data(), bytes.size(), p, task.seg_time) ||
        !get(bytes.data(), bytes.size(), p, task.inv_expo_time))
    {
      error = "invalid color task fields";
      return false;
    }
    for (double &v : task.Rcw) { if (!get(bytes.data(), bytes.size(), p, v)) { error = "bad Rcw"; return false; } }
    for (double &v : task.Pcw) { if (!get(bytes.data(), bytes.size(), p, v)) { error = "bad Pcw"; return false; } }
    for (double &v : task.Rwi) { if (!get(bytes.data(), bytes.size(), p, v)) { error = "bad Rwi"; return false; } }
    for (double &v : task.Pwi) { if (!get(bytes.data(), bytes.size(), p, v)) { error = "bad Pwi"; return false; } }
    if (!get(bytes.data(), bytes.size(), p, task.source) ||
        !get(bytes.data(), bytes.size(), p, task.width) ||
        !get(bytes.data(), bytes.size(), p, task.height) ||
        !get(bytes.data(), bytes.size(), p, task.flags) ||
        !get(bytes.data(), bytes.size(), p, point_count) ||
        !get(bytes.data(), bytes.size(), p, payload_bytes))
    {
      error = "invalid color task metadata";
      return false;
    }
    if (task.id != expected_id++)
    {
      error = "non-sequential color task id: " + std::to_string(task.id);
      return false;
    }
    if (payload_bytes != point_count * sizeof(ColorPoint) ||
        point_count > (bytes.size() - task_off - kColorTaskHeaderBytes) / sizeof(ColorPoint))
    {
      error = "invalid/truncated color point payload for task " + std::to_string(task.id);
      return false;
    }
    off = task_off + kColorTaskHeaderBytes;
    task.points.resize(static_cast<size_t>(point_count));
    if (point_count > 0)
      std::memcpy(task.points.data(), bytes.data() + off, static_cast<size_t>(payload_bytes));
    off += static_cast<size_t>(payload_bytes);
    tasks.push_back(std::move(task));
  }
  const uint64_t actual_points = std::accumulate(
      tasks.begin(), tasks.end(), uint64_t(0),
      [](uint64_t n, const ColorTask &t) { return n + t.points.size(); });
  if (tasks.size() != expected_tasks || actual_points != expected_points)
  {
    error = "color map task/point counts do not match header";
    return false;
  }
  return true;
}

}  // namespace fl2_offline
