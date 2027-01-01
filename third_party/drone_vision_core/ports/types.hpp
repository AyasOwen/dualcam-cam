#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace dvc {

struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct Quat {
  // Hamilton convention, scalar-first: (w, x, y, z)
  double w = 1.0;
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

// Row-major 3x3 matrix
using Mat3 = std::array<double, 9>;

struct ImuSample {
  int64_t timestamp_ns = 0;  // Monotonic clock (ns)
  Vec3 gyro_rad_s{};         // Angular velocity in sensor frame (rad/s)
  Vec3 accel_m_s2{};         // Optional linear acceleration (m/s^2)
  bool has_accel = false;
};

struct AttitudeSample {
  int64_t timestamp_ns = 0;
  Quat q_world_to_cam{};
};

enum class DistortionModel : uint8_t {
  kPinhole = 0,
  kOpenCvFisheye = 1,         // Standard OpenCV Kannala-Brandt equidistant (k1, k2, k3, k4)
  kFovDevernayFaugeras = 2,   // Devernay-Faugeras FOV model (dist_coeffs: [omega, wc_x, wc_y, 0])
};

struct CameraIntrinsics {
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  uint32_t width = 0;
  uint32_t height = 0;
  DistortionModel dist_model = DistortionModel::kPinhole;
  std::array<double, 4> dist_coeffs{};  // k1, k2, k3, k4 for kOpenCvFisheye
};

struct ImuCameraExtrinsics {
  // Rotation transforming vectors from IMU/gyro frame into camera frame
  Quat q_imu_to_cam{};
  // Time offset such that t_cam = t_imu + time_offset_ns
  int64_t time_offset_ns = 0;
};

enum class RsTimestampAnchor : uint8_t {
  kTop = 0,     // timestamp_ns marks first read-out row
  kCenter = 1,  // t_ref = tsc_sof_ns - 0.5 * readout_time_ns (59-seq baseline default)
};

// Baseline EIS defaults verified across 59 real sequences.
inline constexpr RsTimestampAnchor kDefaultRsTimestampAnchor = RsTimestampAnchor::kCenter;
inline constexpr double kDefaultSceneRateThresholdRadS = 0.51;
inline constexpr double kDefaultLowDynamicCutoffHz = 1.5;
inline constexpr double kDefaultHighDynamicCutoffHz = 2.0;
inline constexpr double kDefaultBaselineZoom = 1.05;
inline constexpr double kDefaultMinCropRatio = 0.75;

enum class SceneState : uint8_t {
  kUnknown = 0,
  kHover = 1,
  kSmoothCruise = 2,
  kAggressiveManeuver = 3,
  kHighVibration = 4,
  kLowLight = 5,
};

struct FrameMeta {
  uint64_t frame_id = 0;
  int64_t timestamp_ns = 0;       // Frame exposure start or center (explicitly documented per source)
  uint64_t readout_time_ns = 0;   // Rolling shutter readout duration (ns); 0 = global shutter
  uint8_t readout_direction = 0;  // 0 = top-to-bottom, 1 = bottom-to-top
  uint32_t width = 0;
  uint32_t height = 0;
  SceneState scene_state = SceneState::kUnknown;
  int32_t dmabuf_fd = -1;         // Zero-copy DMA-BUF handle (< 0 if not provided)
};

struct EisControlParams {
  double zoom_factor = 1.0;        // >= 1.0; higher zoom triggers stronger stabilization
  double blend_alpha = 1.0;        // [0.0, 1.0]; 0 = raw, 1 = fully stabilized
  double wide_cutoff_hz = 2.5;     // Cutoff frequency at wide angle (zoom == 1.0)
  double tele_cutoff_hz = 0.4;     // Lower cutoff frequency at telephoto (max zoom)
  double zoom_ref_for_tele = 4.0;  // Zoom factor where cutoff reaches tele_cutoff_hz
  double min_crop_ratio = kDefaultMinCropRatio;  // (0.0, 1.0]; adaptive clamp lower bound on valid FOV
};

struct WarpPoint {
  float src_x = 0.0F;
  float src_y = 0.0F;
};

// Inverse warp grid (output pixel -> source pixel) suitable for VPIWarpMap export.
struct WarpGrid {
  uint32_t grid_cols = 0;
  uint32_t grid_rows = 0;
  uint32_t image_width = 0;
  uint32_t image_height = 0;
  std::array<float, 9> center_warp_matrix{};  // Center-row inverse homography (row-major)
  std::vector<WarpPoint> points;              // Size == grid_cols * grid_rows
};

}  // namespace dvc
