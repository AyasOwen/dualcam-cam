#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc::dataset {

struct GcsvMetadata {
  double tscale_s = 0.001;             // Raw timestamp -> seconds
  double gscale_rad_s = 1.0;           // Raw gyro -> rad/s
  double ascale_m_s2 = 1.0;            // Raw accel -> m/s^2
  uint64_t frame_readout_time_ns = 0;  // Derived from frame_readout_time (ms)
  uint8_t frame_readout_direction = 0; // 0 = normal, 1 = inverted
  std::string orientation;             // Optional orientation tag (e.g., XYZ)
};

// Parse standard Gyroflow .gcsv text content.
// Supports header key,value lines followed by t,gx,gy,gz[,ax,ay,az].
Result ParseGcsvString(const std::string& content,
                       GcsvMetadata& out_meta,
                       std::vector<ImuSample>& out_samples);

Result ParseGcsvFile(const std::string& path,
                     GcsvMetadata& out_meta,
                     std::vector<ImuSample>& out_samples);

// Parse sjtu-medialab/deep_imu_vs gyro_frame.txt text content.
// Supports both:
//   - 4 columns: timestamp gx gy gz (uses timestamp_to_ns_scale, default 1e6 for ms -> ns)
//   - 3 columns: gx gy gz (real deep_imu_vs ori_data format, frame-aligned at assumed_fps)
// Rejects mixed 3/4-column files, NaN/Inf, and < 3 columns.
Result ParseDeepImuVsGyroString(const std::string& content,
                                 std::vector<ImuSample>& out_samples,
                                 double timestamp_to_ns_scale = 1e6,
                                 double gyro_to_rad_s_scale = 1.0,
                                 double assumed_fps = 30.0);

Result ParseDeepImuVsGyroFile(const std::string& path,
                               std::vector<ImuSample>& out_samples,
                               double timestamp_to_ns_scale = 1e6,
                               double gyro_to_rad_s_scale = 1.0,
                               double assumed_fps = 30.0);

}  // namespace dvc::dataset
