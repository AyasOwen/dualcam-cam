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

enum class PixelFormat : int {
    NV12  = 0,  // YUV420 semi-planar (Y plane W*H + interleaved UV plane W*H/2 = 1.5 Bpp)
    RAW10 = 1,  // Bayer RAW10 (reserved for future RAW ISP / MFNR)
    BGR   = 2,  // Packed 3-channel BGR (legacy OpenCV adapter)
    BGRX  = 3,  // Packed 4-channel BGRx
};

static inline const char* PixelFormatToStr(PixelFormat fmt) {
    switch (fmt) {
    case PixelFormat::NV12:  return "NV12";
    case PixelFormat::RAW10: return "RAW10";
    case PixelFormat::BGR:   return "BGR";
    case PixelFormat::BGRX:  return "BGRX";
    default:                 return "UNKNOWN";
    }
}

enum class StreamType : int {
    PREVIEW  = 0,  // Always-on lightweight preview stream
    SNAPSHOT = 1,  // On-demand still capture stream (saves raw NV12 + JPEG)
    VIDEO    = 2,  // Dynamically toggled recording stream (continuous NV12 / future NVENC)
    ANALYSIS = 3,  // Reserved for Zoom / IMU EIS / TensorRT AI algorithms (reads Y/NV12)
};

static inline const char* StreamTypeToStr(StreamType st) {
    switch (st) {
    case StreamType::PREVIEW:  return "PREVIEW";
    case StreamType::SNAPSHOT: return "SNAPSHOT";
    case StreamType::VIDEO:    return "VIDEO";
    case StreamType::ANALYSIS: return "ANALYSIS";
    default:                   return "UNKNOWN";
    }
}

struct StreamConfig {
    uint32_t stream_id{0};
    StreamType type{StreamType::PREVIEW};
    PixelFormat format{PixelFormat::NV12};
    int width{1280};
    int height{720};
    int fps{60};
    std::string name;
};

struct FrameMetadata {
    uint64_t exposure_ns{0};      // Sensor exposure time (ns)
    uint64_t readout_time_ns{0};  // Rolling shutter readout time (ns, for Phase 3 RSC/EIS)
    uint64_t frame_duration_ns{0};
    float analog_gain{1.0f};
    float isp_digital_gain{1.0f};
    float scene_lux{0.0f};        // Scene illuminance estimate (for Night Scene gating)
    float awb_gains[4]{1.0f, 1.0f, 1.0f, 1.0f};  // Bayer R, Ge, Go, B white balance gains
    uint32_t awb_cct{0};          // Correlated Color Temperature (Kelvin)
    bool awb_valid{false};
};

enum class ThreeASyncMode : int {
    OFF               = 0,  // Independent 3A on Wide & Tele
    MASTER_SLAVE_AE   = 1,  // Wide Master drives Tele exposure & gain
    MASTER_SLAVE_ALL  = 2,  // Wide Master drives Tele exposure, gain & AWB gains
};

static inline const char* ThreeASyncModeToStr(ThreeASyncMode m) {
    switch (m) {
    case ThreeASyncMode::OFF:              return "OFF";
    case ThreeASyncMode::MASTER_SLAVE_AE:  return "MASTER_SLAVE_AE";
    case ThreeASyncMode::MASTER_SLAVE_ALL: return "MASTER_SLAVE_ALL";
    default:                               return "UNKNOWN";
    }
}

struct Sensor3AControl {
    bool manual_ae{false};
    bool manual_awb{false};
    uint64_t exposure_ns{10000000ULL};
    float analog_gain{1.0f};
    float isp_digital_gain{1.0f};
    float awb_gains[4]{1.0f, 1.0f, 1.0f, 1.0f};
    uint64_t seq_id{0};
};

struct ThreeASyncStats {
    ThreeASyncMode mode{ThreeASyncMode::MASTER_SLAVE_ALL};
    bool hw_control_supported{false};
    bool converged{false};
    uint64_t sync_updates{0};
    uint64_t skipped_deadband{0};
    int64_t exp_delta_us{0};      // tele_exp - wide_exp (us)
    float gain_delta{0.0f};       // tele_gain - wide_gain
    int32_t cct_delta{0};         // tele_cct - wide_cct (K)
    uint64_t last_apply_us{0};    // Last LibArgus repeat() IPC latency (us)
    uint64_t target_exp_ns{0};
    float target_gain{1.0f};
};

struct FrameBuffer {
    CameraId camera_id{CameraId::WIDE};
    PixelFormat format{PixelFormat::NV12};
    int width{0};
    int height{0};
    int stride{0};             // Row pitch in bytes (defaults to width for NV12, width*3 for BGR)
    int channels{3};
    uint64_t seq{0};
    uint64_t sof_ts_us{0};     // Start-of-Frame true hardware sensor timestamp (us)
    uint64_t eof_ts_us{0};     // End-of-Frame / host delivery timestamp (us)
    FrameMetadata meta{};      // Per-frame 3A & rolling shutter metadata
    bool valid{false};
    std::vector<uint8_t> data; // Contiguous raw buffer (NV12: Y then UV; or BGR/RAW10)

    // Zero-copy plane helpers for downstream YUV algorithms (3A, EIS, Optical Flow, AI)
    const uint8_t* YPlane() const noexcept {
        return data.empty() ? nullptr : data.data();
    }
    const uint8_t* UvPlane() const noexcept {
        if (format != PixelFormat::NV12 || data.empty() || width <= 0 || height <= 0) {
            return nullptr;
        }
        const size_t y_bytes = static_cast<size_t>(stride > 0 ? stride : width) *
                               static_cast<size_t>(height);
        return data.size() > y_bytes ? (data.data() + y_bytes) : nullptr;
    }
    size_t ExpectedBytes() const noexcept {
        if (width <= 0 || height <= 0) return 0;
        const size_t row = static_cast<size_t>(stride > 0 ? stride : width);
        switch (format) {
        case PixelFormat::NV12:  return row * static_cast<size_t>(height) * 3U / 2U;
        case PixelFormat::BGR:   return static_cast<size_t>(width) * static_cast<size_t>(height) * 3U;
        case PixelFormat::BGRX:  return static_cast<size_t>(width) * static_cast<size_t>(height) * 4U;
        case PixelFormat::RAW10: return row * static_cast<size_t>(height);
        default:                 return 0;
        }
    }
};

struct SyncStats {
    int64_t last_phase_delta_us{0};  // tele.hw_pts_us - wide.hw_pts_us
    uint64_t matched_pairs{0};
    uint64_t wide_queue_drops{0};    // Dropped by BufferQueue because UMD consumer was slow
    uint64_t tele_queue_drops{0};
    uint64_t sync_timeouts{0};
    uint64_t crm_bubbles{0};         // Hardware frames dropped when InFlightQueue was empty
    double wide_fps{0.0};
    double tele_fps{0.0};
    FrameMetadata wide_meta{};
    FrameMetadata tele_meta{};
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
