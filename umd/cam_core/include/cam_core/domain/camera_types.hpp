#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cam_logmask.h"
#include "cam_result.h"

namespace cam::domain {

enum class CameraId : int {
    WIDE = 0,  // CAM0: IMX219 120deg Wide (CSI-A)
    TELE = 1,  // CAM1: IMX219 77deg + 12mm M12 F1.4 Tele (CSI-C)
};

enum class PreviewMode : int {
    DUAL_SIDE_BY_SIDE = 0,
    WIDE_ONLY         = 1,
    TELE_ONLY         = 2,
};

/**
 * @brief Multi-Camera Power & Early Warm-Up State Machine (SAT / CHI style).
 * Single-sensor modes keep the unused sensor stopped to save power & bandwidth.
 */
enum class SensorPowerMode : int {
    SINGLE_WIDE = 0,  // Only CAM0 active; CAM1 stopped
    WARMUP_TELE = 1,  // CAM0 active + CAM1 warming up (3A convergence before zoom handoff)
    DUAL_SYNC   = 2,  // Both CAM0 & CAM1 active and FrameSync-paired (Fusion / Dual preview)
    WARMUP_WIDE = 3,  // CAM1 active + CAM0 warming up
    SINGLE_TELE = 4,  // Only CAM1 active; CAM0 stopped
};

static inline const char* SensorPowerModeToStr(SensorPowerMode m) {
    switch (m) {
    case SensorPowerMode::SINGLE_WIDE: return "SINGLE_WIDE";
    case SensorPowerMode::WARMUP_TELE: return "WARMUP_TELE";
    case SensorPowerMode::DUAL_SYNC:   return "DUAL_SYNC";
    case SensorPowerMode::WARMUP_WIDE: return "WARMUP_WIDE";
    case SensorPowerMode::SINGLE_TELE: return "SINGLE_TELE";
    default:                           return "UNKNOWN";
    }
}

struct CameraProfile {
    CameraId id{CameraId::WIDE};
    int sensor_id{0};
    int width{1280};
    int height{720};
    int fps{30};
    std::string label;
};

struct OverrideSettings {
    uint32_t kmd_log_mask{KMD_LOG_DEFAULT};
    uint32_t umd_log_mask{UMD_LOG_DEFAULT};
    uint32_t trace_mask{TRACE_MASK_DEFAULT};
};

struct FrameBuffer {
    CameraId camera_id{CameraId::WIDE};
    int width{0};
    int height{0};
    int channels{3};
    uint64_t seq{0};
    uint64_t hw_pts_us{0};     // Hardware/Argus GstBuffer PTS (us)
    uint64_t capture_ts_us{0}; // Host steady_clock arrival timestamp (us)
    bool valid{false};
    std::vector<uint8_t> bgr_data;
};

struct SyncStats {
    int64_t last_phase_delta_us{0};  // tele.hw_pts_us - wide.hw_pts_us
    uint64_t matched_pairs{0};
    uint64_t wide_queue_drops{0};    // Dropped by BufferQueue because UMD consumer was slow
    uint64_t tele_queue_drops{0};
    uint64_t sync_timeouts{0};
    double wide_fps{0.0};
    double tele_fps{0.0};
    bool sync_locked{false};
};

struct SyncedDualFrame {
    uint64_t request_id{0};
    FrameBuffer wide;
    FrameBuffer tele;
    int64_t phase_delta_us{0};
    SensorPowerMode power_mode{SensorPowerMode::DUAL_SYNC};
    bool degraded{false};
    SyncStats stats{};
};

struct CaptureRequest {
    uint64_t request_id{0};
    SensorPowerMode desired_mode{SensorPowerMode::DUAL_SYNC};
    float zoom_ratio{1.0f};
    uint32_t timeout_ms{50};
};

struct CaptureResult {
    uint64_t request_id{0};
    CamResult status{CAM_RESULT_SUCCESS};
    SyncedDualFrame frame{};
    uint64_t process_latency_us{0};
};

struct EncodedImage {
    std::vector<uint8_t> jpeg_bytes;
    uint64_t timestamp_us{0};
    bool degraded{false};
};

}  // namespace cam::domain
