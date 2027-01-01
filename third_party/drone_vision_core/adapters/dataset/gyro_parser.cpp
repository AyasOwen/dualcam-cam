#include "adapters/dataset/gyro_parser.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace dvc::dataset {
namespace {

std::string Trim(const std::string& s) {
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

std::vector<std::string> SplitCsv(const std::string& line) {
  std::vector<std::string> parts;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) {
    parts.push_back(Trim(item));
  }
  return parts;
}

std::vector<std::string> SplitWhitespaceOrCsv(const std::string& line) {
  std::string normalized = line;
  for (char& ch : normalized) {
    if (ch == ',' || ch == ';') {
      ch = ' ';
    }
  }
  std::vector<std::string> parts;
  std::stringstream ss(normalized);
  std::string item;
  while (ss >> item) {
    parts.push_back(item);
  }
  return parts;
}

bool ParseDoubleStrict(const std::string& s, double& out) noexcept {
  if (s.empty()) {
    return false;
  }
  try {
    size_t idx = 0;
    const double v = std::stod(s, &idx);
    if (idx != s.size() || !std::isfinite(v)) {
      return false;
    }
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

Result ReadFileToString(const std::string& path, std::string& out) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return Result::kErrIoFailed;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (!ifs.good() && !ifs.eof()) {
    return Result::kErrIoFailed;
  }
  out = oss.str();
  return Result::kOk;
}

}  // namespace

Result ParseGcsvString(const std::string& content,
                       GcsvMetadata& out_meta,
                       std::vector<ImuSample>& out_samples) {
  out_meta = GcsvMetadata{};
  out_samples.clear();

  std::istringstream iss(content);
  std::string raw_line;
  bool in_data = false;

  while (std::getline(iss, raw_line)) {
    const std::string line = Trim(raw_line);
    if (line.empty() || line[0] == '#') {
      continue;
    }

    const auto cols = SplitCsv(line);
    if (cols.empty()) {
      continue;
    }

    if (!in_data) {
      if (cols[0] == "t" && cols.size() >= 4 &&
          cols[1] == "gx" && cols[2] == "gy" && cols[3] == "gz") {
        in_data = true;
        continue;
      }

      if (cols.size() >= 2) {
        const std::string& key = cols[0];
        const std::string& val = cols[1];
        double num = 0.0;
        if (key == "tscale") {
          if (!ParseDoubleStrict(val, num) || num <= 0.0) {
            return Result::kErrParseFailed;
          }
          out_meta.tscale_s = num;
        } else if (key == "gscale") {
          if (!ParseDoubleStrict(val, num) || num <= 0.0) {
            return Result::kErrParseFailed;
          }
          out_meta.gscale_rad_s = num;
        } else if (key == "ascale") {
          if (!ParseDoubleStrict(val, num) || num <= 0.0) {
            return Result::kErrParseFailed;
          }
          out_meta.ascale_m_s2 = num;
        } else if (key == "frame_readout_time") {
          if (!ParseDoubleStrict(val, num) || num < 0.0) {
            return Result::kErrParseFailed;
          }
          out_meta.frame_readout_time_ns =
              static_cast<uint64_t>(std::llround(num * 1e6));
        } else if (key == "frame_readout_direction") {
          if (!ParseDoubleStrict(val, num) || (num != 0.0 && num != 1.0)) {
            return Result::kErrParseFailed;
          }
          out_meta.frame_readout_direction = static_cast<uint8_t>(num);
        } else if (key == "orientation") {
          out_meta.orientation = val;
        }
      }
      continue;
    }

    // Data row: t,gx,gy,gz[,ax,ay,az]
    if (cols.size() < 4) {
      out_samples.clear();
      return Result::kErrParseFailed;
    }
    double t_raw = 0.0;
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
    if (!ParseDoubleStrict(cols[0], t_raw) ||
        !ParseDoubleStrict(cols[1], gx) ||
        !ParseDoubleStrict(cols[2], gy) ||
        !ParseDoubleStrict(cols[3], gz)) {
      out_samples.clear();
      return Result::kErrParseFailed;
    }

    ImuSample sample{};
    sample.timestamp_ns =
        static_cast<int64_t>(std::llround(t_raw * out_meta.tscale_s * 1e9));
    sample.gyro_rad_s = Vec3{
        gx * out_meta.gscale_rad_s,
        gy * out_meta.gscale_rad_s,
        gz * out_meta.gscale_rad_s,
    };

    if (cols.size() >= 7) {
      double ax = 0.0;
      double ay = 0.0;
      double az = 0.0;
      if (!ParseDoubleStrict(cols[4], ax) ||
          !ParseDoubleStrict(cols[5], ay) ||
          !ParseDoubleStrict(cols[6], az)) {
        out_samples.clear();
        return Result::kErrParseFailed;
      }
      sample.accel_m_s2 = Vec3{
          ax * out_meta.ascale_m_s2,
          ay * out_meta.ascale_m_s2,
          az * out_meta.ascale_m_s2,
      };
      sample.has_accel = true;
    }

    if (!out_samples.empty() &&
        sample.timestamp_ns <= out_samples.back().timestamp_ns) {
      out_samples.clear();
      return Result::kErrNonMonotonicTime;
    }
    out_samples.push_back(sample);
  }

  if (!in_data || out_samples.empty()) {
    out_samples.clear();
    return Result::kErrParseFailed;
  }
  return Result::kOk;
}

Result ParseGcsvFile(const std::string& path,
                     GcsvMetadata& out_meta,
                     std::vector<ImuSample>& out_samples) {
  std::string content;
  const Result rc = ReadFileToString(path, content);
  if (FAILED(rc)) {
    return rc;
  }
  return ParseGcsvString(content, out_meta, out_samples);
}

Result ParseDeepImuVsGyroString(const std::string& content,
                                 std::vector<ImuSample>& out_samples,
                                 double timestamp_to_ns_scale,
                                 double gyro_to_rad_s_scale,
                                 double assumed_fps) {
  out_samples.clear();
  if (!std::isfinite(timestamp_to_ns_scale) || timestamp_to_ns_scale <= 0.0 ||
      !std::isfinite(gyro_to_rad_s_scale) || gyro_to_rad_s_scale <= 0.0 ||
      !std::isfinite(assumed_fps) || assumed_fps <= 0.0) {
    return Result::kErrInvalidArg;
  }

  std::istringstream iss(content);
  std::string raw_line;
  size_t expected_mode = 0;  // 0 = undecided, 3 = (gx gy gz), 4 = (t gx gy gz)
  size_t frame_idx = 0;
  const double frame_dt_ns = 1e9 / assumed_fps;

  while (std::getline(iss, raw_line)) {
    const std::string line = Trim(raw_line);
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const auto cols = SplitWhitespaceOrCsv(line);
    if (cols.size() != 3 && cols.size() < 4) {
      out_samples.clear();
      return Result::kErrParseFailed;
    }
    const size_t mode = (cols.size() == 3) ? 3 : 4;
    if (expected_mode == 0) {
      expected_mode = mode;
    } else if (expected_mode != mode) {
      out_samples.clear();
      return Result::kErrParseFailed;
    }

    ImuSample sample{};
    double gx = 0.0;
    double gy = 0.0;
    double gz = 0.0;
    if (mode == 3) {
      if (!ParseDoubleStrict(cols[0], gx) ||
          !ParseDoubleStrict(cols[1], gy) ||
          !ParseDoubleStrict(cols[2], gz)) {
        out_samples.clear();
        return Result::kErrParseFailed;
      }
      sample.timestamp_ns =
          static_cast<int64_t>(std::llround(static_cast<double>(frame_idx) * frame_dt_ns));
      ++frame_idx;
    } else {
      double ts = 0.0;
      if (!ParseDoubleStrict(cols[0], ts) ||
          !ParseDoubleStrict(cols[1], gx) ||
          !ParseDoubleStrict(cols[2], gy) ||
          !ParseDoubleStrict(cols[3], gz)) {
        out_samples.clear();
        return Result::kErrParseFailed;
      }
      sample.timestamp_ns =
          static_cast<int64_t>(std::llround(ts * timestamp_to_ns_scale));
    }

    sample.gyro_rad_s = Vec3{
        gx * gyro_to_rad_s_scale,
        gy * gyro_to_rad_s_scale,
        gz * gyro_to_rad_s_scale,
    };

    if (!out_samples.empty() &&
        sample.timestamp_ns <= out_samples.back().timestamp_ns) {
      out_samples.clear();
      return Result::kErrNonMonotonicTime;
    }
    out_samples.push_back(sample);
  }

  if (out_samples.empty()) {
    return Result::kErrParseFailed;
  }
  return Result::kOk;
}

Result ParseDeepImuVsGyroFile(const std::string& path,
                               std::vector<ImuSample>& out_samples,
                               double timestamp_to_ns_scale,
                               double gyro_to_rad_s_scale,
                               double assumed_fps) {
  std::string content;
  const Result rc = ReadFileToString(path, content);
  if (FAILED(rc)) {
    return rc;
  }
  return ParseDeepImuVsGyroString(content, out_samples, timestamp_to_ns_scale,
                                  gyro_to_rad_s_scale, assumed_fps);
}

}  // namespace dvc::dataset
