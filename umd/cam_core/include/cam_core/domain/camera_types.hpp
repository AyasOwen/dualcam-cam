#pragma once

#include <cstdint>
#include <memory>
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
    ZOOM_SAT          = 3,  // Continuous SAT Zoom (Wide -> Aligned Cross-Fade -> Tele)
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

enum class PixelFormat : int {
    NV12  = 0,  // YUV420 semi-planar (Y plane W*H + interleaved UV plane W*H/2 = 1.5 Bpp)
    RAW10 = 1,  // Bayer RAW10 (reserved for future RAW ISP / MFNR)
    BGR   = 2,  // Packed 3-channel BGR (legacy OpenCV adapter)
    BGRX  = 3,  // Packed 4-channel BGRx
    NV21  = 4,  // YUV420 semi-planar (Y plane W*H + interleaved VU plane W*H/2 = 1.5 Bpp)
    I420  = 5,  // YUV420 3-plane planar (Y W*H + U W*H/4 + V W*H/4 = 1.5 Bpp)
    RGBA  = 6,  // Packed 4-channel RGBA (hardware VIC zero-copy compatible)
};

static inline const char* PixelFormatToStr(PixelFormat fmt) {
    switch (fmt) {
    case PixelFormat::NV12:  return "NV12";
    case PixelFormat::RAW10: return "RAW10";
    case PixelFormat::BGR:   return "BGR";
    case PixelFormat::BGRX:  return "BGRX";
    case PixelFormat::NV21:  return "NV21";
    case PixelFormat::I420:  return "I420";
    case PixelFormat::RGBA:  return "RGBA";
    default:                 return "UNKNOWN";
    }
}

static inline bool ParsePixelFormatStr(const std::string& raw, PixelFormat& out_fmt) {
    std::string up;
    up.reserve(raw.size());
    for (unsigned char c : raw) {
        if (c >= 'a' && c <= 'z') up.push_back(static_cast<char>(c - 'a' + 'A'));
        else up.push_back(static_cast<char>(c));
    }
    if (up == "NV12")  { out_fmt = PixelFormat::NV12;  return true; }
    if (up == "NV21")  { out_fmt = PixelFormat::NV21;  return true; }
    if (up == "I420" || up == "YUV420") { out_fmt = PixelFormat::I420; return true; }
    if (up == "BGRX" || up == "BGRA")   { out_fmt = PixelFormat::BGRX; return true; }
    if (up == "RGBA" || up == "RGBX")   { out_fmt = PixelFormat::RGBA; return true; }
    if (up == "BGR")   { out_fmt = PixelFormat::BGR;   return true; }
    if (up == "RAW10") { out_fmt = PixelFormat::RAW10; return true; }
    return false;
}

struct SensorModeInfo {
    int mode_index{0};
    uint32_t width{0};
    uint32_t height{0};
    double min_fps{0.0};
    double max_fps{0.0};
    uint32_t raw_bit_depth{10};
};

struct CameraProfile {
    CameraId id{CameraId::WIDE};
    int sensor_id{0};
    int width{1280};
    int height{720};
    int fps{30};
    std::string label;
    int still_width{0};   // Optional dedicated StillStream width (0 = sensor mode native)
    int still_height{0};  // Optional dedicated StillStream height (0 = sensor mode native)
    bool enable_still_stream{true};  // Set false on Tele to save idle EGL/ISP StillStream RAM
    bool lazy_still_stream{true};    // Create StillStream on-demand during AEB HDR & tear down after
    PixelFormat pixel_format{PixelFormat::NV12};  // Output pixel format (default NV12)
};

enum class SceneDecision : int {
    NORMAL         = 0,
    HIGHLIGHT_HDR  = 1,
    SPECULAR_GLARE = 2,
    LOW_LIGHT      = 3,
    BACKLIGHT      = 4,
    NIGHT          = 5,
};

static inline const char* SceneDecisionToStr(SceneDecision d) {
    switch (d) {
    case SceneDecision::NORMAL:         return "NORMAL";
    case SceneDecision::HIGHLIGHT_HDR:  return "HIGHLIGHT_HDR";
    case SceneDecision::SPECULAR_GLARE: return "SPECULAR_GLARE";
    case SceneDecision::LOW_LIGHT:      return "LOW_LIGHT";
    case SceneDecision::BACKLIGHT:      return "BACKLIGHT";
    case SceneDecision::NIGHT:          return "NIGHT";
    default:                            return "UNKNOWN";
    }
}

enum class GlareMode : int {
    OFF   = 0,
    AUTO  = 1,
    FORCE = 2,
};

static inline const char* GlareModeToStr(GlareMode m) {
    switch (m) {
    case GlareMode::OFF:   return "OFF";
    case GlareMode::AUTO:  return "AUTO";
    case GlareMode::FORCE: return "FORCE";
    default:               return "UNKNOWN";
    }
}

enum class PhotoMode : int {
    AUTO = 0,
    ZSL  = 1,
    HDR  = 2,
};

static inline const char* PhotoModeToStr(PhotoMode m) {
    switch (m) {
    case PhotoMode::AUTO: return "AUTO";
    case PhotoMode::ZSL:  return "ZSL";
    case PhotoMode::HDR:  return "HDR";
    default:              return "UNKNOWN";
    }
}

struct AeRegionConfig {
    bool active{false};
    float norm_x{0.5f};
    float norm_y{0.5f};
    float box_size{0.20f};
    float weight{1.0f};
};

enum class EnvironmentType : int {
    UNKNOWN = 0,
    INDOOR  = 1,
    OUTDOOR = 2,
};

static inline const char* EnvironmentTypeToStr(EnvironmentType env) {
    switch (env) {
    case EnvironmentType::INDOOR:  return "INDOOR";
    case EnvironmentType::OUTDOOR: return "OUTDOOR";
    default:                       return "UNKNOWN";
    }
}

enum class HighlightKind : int {
    SURFACE_SPECULAR = 0,  // Glossy object / desk / poster specular highlight (restore diffuse chroma)
    GLASS_REFLECTION = 1,  // Semi-transparent veil over glass/window (gentle contrast lift)
    DIRECT_LIGHT     = 2,  // Direct emitter: ceiling light, desk lamp, sun, headlight (PROTECT core!)
};

static inline const char* HighlightKindToStr(HighlightKind k) {
    switch (k) {
    case HighlightKind::SURFACE_SPECULAR: return "SPEC";
    case HighlightKind::GLASS_REFLECTION: return "GLASS";
    case HighlightKind::DIRECT_LIGHT:     return "LIGHT";
    default:                              return "SPEC";
    }
}

struct GlareRoi {
    float norm_x{0.0f};      // Top-left X in [0, 1]
    float norm_y{0.0f};      // Top-left Y in [0, 1]
    float norm_w{0.0f};      // Width in [0, 1]
    float norm_h{0.0f};      // Height in [0, 1]
    float area_ratio{0.0f};  // Fraction of frame area
    float confidence{0.0f};  // Specularity score [0, 1]
    HighlightKind kind{HighlightKind::SURFACE_SPECULAR};
    float clipped_ratio{0.0f};    // Fraction of saturated cells in cluster
    float surround_chroma{0.0f};  // Mean |Cb-128|+|Cr-128| of surrounding diffuse ring
};

struct SceneMetrics {
    float highlight_overflow_ratio{0.0f};  // Fraction of pixels with Y > 240
    float shadow_underexp_ratio{0.0f};     // Fraction of pixels with Y < 35
    float p05_y{0.0f};
    float p98_y{0.0f};
    float dynamic_range_span{0.0f};        // P98 - P05
    float mean_y{0.0f};
    float specular_candidate_ratio{0.0f};  // Non-emitter specular glare grid ratio
    float ev100{0.0f};                     // Hardware-estimated scene EV100 (indoor ~4-8, outdoor >= 10.5)
    EnvironmentType environment{EnvironmentType::UNKNOWN};
    uint32_t rejected_light_sources{0};    // Direct light sources (ceiling/desk lamps, sun) excluded
    float fg_mean_y{0.0f};                 // Center foreground ROI mean Y (zero-copy 160x90 L1 grid)
    float bg_mean_y{0.0f};                 // Surround / upper background region mean Y
    float backlight_contrast{0.0f};        // bg_mean_y - fg_mean_y (positive when subject is backlit)
    float fg_shadow_ratio{0.0f};           // Fraction of center foreground cells with Y < 55
    float bg_highlight_ratio{0.0f};        // Fraction of background region cells with Y > 215
    uint64_t eval_us{0};
};

struct SceneState {
    bool enabled{true};
    bool highlight_ae_enabled{true};
    SceneDecision decision{SceneDecision::NORMAL};
    SceneDecision candidate{SceneDecision::NORMAL};
    uint32_t candidate_streak{0};
    SceneMetrics metrics{};
    float target_ev_offset{0.0f};
    float active_ev_offset{0.0f};
    AeRegionConfig ae_region{};
    GlareMode glare_mode{GlareMode::AUTO};
    bool glare_overlay{false};
    std::vector<GlareRoi> glare_rois;
    std::vector<GlareRoi> light_rois;      // Protected direct light sources (overlay-only diagnostics)
    float total_glare_area_ratio{0.0f};
    uint64_t eval_count{0};
    uint64_t transition_count{0};
};

enum class IspDenoiseMode : int {
    OFF          = 0,  // Hardware ISP denoise disabled
    FAST         = 1,  // Lightweight 2D spatial denoise (lowest ISP latency)
    HIGH_QUALITY = 2,  // Silicon RAW Bayer NR (BNR) + multi-frame 3D TNR
    AUTO         = 3,  // Prefer HIGH_QUALITY when supported, auto-fallback to FAST on FPS drop
};

static inline const char* IspDenoiseModeToStr(IspDenoiseMode m) {
    switch (m) {
    case IspDenoiseMode::OFF:          return "OFF";
    case IspDenoiseMode::FAST:         return "FAST";
    case IspDenoiseMode::HIGH_QUALITY: return "HIGH_QUALITY";
    case IspDenoiseMode::AUTO:         return "AUTO";
    default:                           return "FAST";
    }
}

struct SensorIspTuning {
    IspDenoiseMode denoise_mode{IspDenoiseMode::FAST};
    float denoise_strength{0.65f};
    float edge_enhance_strength{0.20f};
    bool optical_black_enable{false};
    float optical_black_delta{0.0f};  // Additive normalized RAW OB offset [0.0..0.04] above native OB
    bool defog_enable{false};
    float defog_amount{0.0f};         // Optional HW DeFog strength [0.0..0.5]
};

struct OverrideSettings {
    uint32_t kmd_log_mask{KMD_LOG_DEFAULT};
    uint32_t umd_log_mask{UMD_LOG_DEFAULT};
    uint32_t umd_verbose_mask{UMD_VERBOSE_DEFAULT};
    uint32_t trace_mask{TRACE_MASK_DEFAULT};
    uint32_t hal3_summary_every_n{60};
    bool scene_enable{true};
    bool scene_highlight_ae_enable{true};
    uint32_t scene_eval_hz{10};
    float three_a_slew_ev_per_step{0.20f};
    GlareMode glare_mode{GlareMode::AUTO};
    bool glare_overlay{false};
    PhotoMode photo_mode{PhotoMode::AUTO};
    uint32_t zoom_smooth_ms{180};
    bool zoom_anti_ghost{true};
    bool zoom_denoise_enable{true};
    float zoom_denoise_start{1.40f};
    float zoom_denoise_strength{0.40f};
    bool sat_center_fusion{true};
    bool zoom_tnr_enable{true};
    float zoom_tnr_strength{0.65f};
    bool shadow_toe_enable{true};
    float shadow_toe_strength{0.55f};
    float tele_hw_ccm_sat_gain{1.00f};
    bool tele_lsc_enable{true};
    bool tele_lsc_chroma_smooth{true};
    bool isp_auto_denoise{true};
    IspDenoiseMode isp_denoise_mode{IspDenoiseMode::AUTO};
    float isp_denoise_strength{0.65f};
    float isp_edge_enhance_strength{0.20f};
    bool three_a_prefer_exp_over_isp_gain{true};
    float three_a_initial_sens_ratio{0.0f};  // Optional optical sensitivity prior (>0 seeds sens_ratio_)
    bool isp_raw_ob_auto{true};
    float isp_raw_ob_max_delta{0.015f};
    float isp_defog_amount{0.0f};
    float sat_default_scale{2.45f};
    float sat_max_zoom{12.0f};
    bool sat_color_match{true};
    float tele_standalone_ev_comp{0.00f};
    bool sat_power_save{true};
    uint32_t sat_cooldown_ms{2500};
    bool lazy_still_stream{true};
    bool eis_enable{false};
    std::string tele_lens_profile;
    std::string tele_lsc_lut_path{"/home/aa/Camera/config/cam1_tele_lsc_lut.txt"};
    float tele_lsc_black_floor{-1.0f};
    float tele_lsc_sat_gain{-1.0f};
    std::string tele_calib_path;
    std::string stereo_calib_path;
    // Optional startup capture format overrides (0 = keep CLI/default)
    int capture_width{0};
    int capture_height{0};
    int capture_fps{0};
    bool has_pixel_format{false};
    PixelFormat pixel_format{PixelFormat::NV12};
};

struct StereoCalibration {
    bool intrinsics_valid{false};
    bool extrinsics_valid{false};
    int width{1280};
    int height{720};
    double wide_K[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double wide_D[5]{0, 0, 0, 0, 0};
    double tele_K[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double tele_D[5]{0, 0, 0, 0, 0};
    double R_w2t[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double T_w2t[3]{0, 0, 0};
};

struct LscStatus {
    bool enabled{true};
    bool calibrated{false};
    int grid_w{32};
    int grid_h{18};
    float center_rg{1.0f};
    float center_bg{1.0f};
    float edge_rg_before{1.0f};
    float min_gain_r{1.0f};
    float max_gain_r{1.0f};
    float min_gain_b{1.0f};
    float max_gain_b{1.0f};
    float black_floor{0.0f};
    float sat_gain{1.0f};
    uint64_t last_exec_us{0};
    std::string lut_path;
};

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
    float ccm[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};  // 3x3 Color Correction Matrix
    bool ccm_valid{false};
};

struct Sensor3ACapability {
    bool supports_hw_ae{false};
    bool supports_hw_awb{false};
    bool supports_hw_ccm{false};
    bool supports_hw_hq_denoise{false};
    bool supports_hw_optical_black{false};
    bool supports_hw_defog{false};
    bool has_native_optical_black{false};
    float native_optical_black[4]{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t raw_bit_depth{10};
    uint64_t min_exp_ns{100000ULL};
    uint64_t max_exp_ns{16000000ULL};
    float min_gain{1.0f};
    float max_gain{16.0f};
    float min_isp_gain{1.0f};
    float max_isp_gain{8.0f};
};

enum class ThreeASyncMode : int {
    OFF               = 0,  // Independent 3A on Wide & Tele
    MASTER_SLAVE_AE   = 1,  // Wide Master drives Tele exposure & gain (closed-loop luma)
    MASTER_SLAVE_ALL  = 2,  // Wide Master drives Tele AE + CCM + closed-loop AWB chroma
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
    bool apply_ccm{false};
    uint64_t exposure_ns{10000000ULL};
    float analog_gain{1.0f};
    float isp_digital_gain{1.0f};
    float awb_gains[4]{1.0f, 1.0f, 1.0f, 1.0f};
    float ccm[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    uint64_t seq_id{0};
};

// Sticky previous-frame 3A state for Frame(N-1)->Frame(N) temporal & Wide<->Tele camera-switch handoff
struct Frame3ASnapshot {
    bool valid{false};
    CameraId source_cam{CameraId::WIDE};
    uint64_t seq{0};
    uint64_t exposure_ns{10000000ULL};
    float analog_gain{1.0f};
    float isp_digital_gain{1.0f};
    float awb_gains[4]{1.0f, 1.0f, 1.0f, 1.0f};
    bool awb_valid{false};
    float ccm[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    bool ccm_valid{false};
    float mean_y{120.0f};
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
    float y_delta{0.0f};          // tele_Y_mean - wide_Y_mean (image-space luma delta)
    float cb_delta{0.0f};         // tele_Cb_mean - wide_Cb_mean (blue-yellow tint delta)
    float cr_delta{0.0f};         // tele_Cr_mean - wide_Cr_mean (red-green tint delta)
    float sens_ratio{1.0f};       // Adaptive cross-sensor/lens sensitivity ratio
    float wb_trim_r{1.0f};        // Adaptive cross-sensor R-channel WB trim
    float wb_trim_b{1.0f};        // Adaptive cross-sensor B-channel WB trim
    uint64_t last_apply_us{0};    // Last hardware repeat() IPC latency (us)
    uint64_t target_exp_ns{0};
    float target_gain{1.0f};
    float max_slew_ev_per_step{0.20f};
    bool slew_clamped{false};
    bool sens_ratio_frozen{false};
};

/**
 * @brief Online Dynamic Spatial Alignment (4-DoF Similarity Transform Wide -> Tele).
 * Enables seamless continuous zoom on unfixed dual cameras and self-heals upon bump/displacement!
 */
struct SpatialAlignment {
    bool valid{false};
    bool locked{false};
    float scale{1.60f};       // Estimated optical Tele/Wide magnification ratio
    float dx{0.0f};           // Normalized translation X (in Tele full-frame pixels)
    float dy{0.0f};           // Normalized translation Y (in Tele full-frame pixels)
    float rot_deg{0.0f};      // Relative roll angle (degrees)
    int inliers{0};
    float inlier_ratio{0.0f};
    uint64_t updates{0};
    uint64_t recal_count{0};  // Incremented whenever camera displacement triggers auto re-calibration
    uint64_t last_align_us{0};
    // 2x3 row-major affine matrix mapping Wide full-res pixel (xw, yw) -> Tele full-res pixel (xt, yt)
    float affine_w2t[6]{1.60f, 0.0f, 0.0f, 0.0f, 1.60f, 0.0f};
};

enum class MainCameraSource : int {
    AUTO_SAT   = 0,  // Logical SAT Main Camera (Wide 1.0x -> seamless handoff -> Tele up to 8.0x)
    FORCE_WIDE = 1,  // Pin Main Camera to CAM0 Wide (digital zoom only)
    FORCE_TELE = 2,  // Pin Main Camera to CAM1 Tele (optical Tele + digital zoom)
};

inline const char* MainCameraSourceToStr(MainCameraSource src) noexcept {
    switch (src) {
    case MainCameraSource::AUTO_SAT:   return "AUTO_SAT";
    case MainCameraSource::FORCE_WIDE: return "WIDE";
    case MainCameraSource::FORCE_TELE: return "TELE";
    default:                           return "AUTO_SAT";
    }
}

struct ZoomSatStats {
    float zoom_ratio{1.0f};
    float target_zoom{1.0f};
    float max_zoom{12.0f};
    float handoff_zoom{2.45f};
    float blend_alpha{0.0f};  // 0.0 = pure Wide, 0..1 = cross-fade transition, 1.0 = pure Tele
    uint32_t smooth_ms{180};
    bool anti_ghost_enabled{true};
    bool color_match_enabled{true};
    bool zoom_denoise_enabled{true};
    float last_ghost_ratio{0.0f};
    std::string lens_profile;
    MainCameraSource main_source{MainCameraSource::AUTO_SAT};
    CameraId active_camera{CameraId::WIDE};
    SensorPowerMode power_mode{SensorPowerMode::SINGLE_WIDE};
    bool sat_power_save{true};
    SpatialAlignment alignment{};
};

struct FrameBuffer {
    CameraId camera_id{CameraId::WIDE};
    PixelFormat format{PixelFormat::NV12};
    int width{0};
    int height{0};
    int stride{0};             // Row pitch in bytes (Y plane pitch for YUV420; row bytes for packed)
    int uv_stride{0};          // UV (NV12/NV21) or U (I420) plane pitch in bytes
    int v_stride{0};           // V plane pitch in bytes (I420 only; defaults to UvStride)
    int channels{3};
    uint64_t seq{0};
    uint64_t sof_ts_us{0};     // Start-of-Frame true hardware sensor timestamp (us)
    uint64_t eof_ts_us{0};     // End-of-Frame / host delivery timestamp (us)
    FrameMetadata meta{};      // Per-frame 3A, CCM & rolling shutter metadata
    bool valid{false};

    // TRUE ZERO-COPY hardware driver DMA-BUF view (populated by LibArgus NvBufSurface ring pool).
    // When native_owner != nullptr, YPlane()/UvPlane()/VPlane() point directly into DMA-BUF memory
    // with ZERO memcpy and ZERO CPU vector allocation! Released automatically via ref-counting.
    const uint8_t* ext_y_ptr{nullptr};
    const uint8_t* ext_uv_ptr{nullptr};  // Interleaved UV/VU (NV12/NV21) or U plane (I420)
    const uint8_t* ext_v_ptr{nullptr};   // V plane (I420 only)
    int dmabuf_fd{-1};
    std::shared_ptr<void> native_owner;

    // Fallback contiguous CPU buffer (used by GStreamer/V4L2/Mock adapters when zero-copy is unavailable)
    std::vector<uint8_t> data;

    bool IsZeroCopy() const noexcept { return ext_y_ptr != nullptr && native_owner != nullptr; }

    int YStride() const noexcept {
        if (stride > 0) return stride;
        switch (format) {
        case PixelFormat::BGR:  return width * 3;
        case PixelFormat::BGRX:
        case PixelFormat::RGBA: return width * 4;
        default:                return width;
        }
    }
    int UvStride() const noexcept {
        if (uv_stride > 0) return uv_stride;
        return (format == PixelFormat::I420) ? (YStride() / 2) : YStride();
    }
    int VStride() const noexcept { return v_stride > 0 ? v_stride : UvStride(); }

    // Zero-copy plane helpers for downstream algorithms (3A, Preview, VideoRec, Zoom, EIS, AI)
    const uint8_t* YPlane() const noexcept {
        if (ext_y_ptr) return ext_y_ptr;
        return data.empty() ? nullptr : data.data();
    }
    const uint8_t* UvPlane() const noexcept {
        if (ext_uv_ptr) return ext_uv_ptr;
        if ((format != PixelFormat::NV12 && format != PixelFormat::NV21 && format != PixelFormat::I420) ||
            data.empty() || width <= 0 || height <= 0) {
            return nullptr;
        }
        const size_t y_bytes = static_cast<size_t>(YStride()) * static_cast<size_t>(height);
        return data.size() > y_bytes ? (data.data() + y_bytes) : nullptr;
    }
    const uint8_t* UPlane() const noexcept { return UvPlane(); }
    const uint8_t* VPlane() const noexcept {
        if (ext_v_ptr) return ext_v_ptr;
        if (format != PixelFormat::I420 || data.empty() || width <= 0 || height <= 0) {
            return nullptr;
        }
        const size_t y_bytes = static_cast<size_t>(YStride()) * static_cast<size_t>(height);
        const size_t u_bytes = static_cast<size_t>(UvStride()) * static_cast<size_t>(height / 2);
        return data.size() > (y_bytes + u_bytes) ? (data.data() + y_bytes + u_bytes) : nullptr;
    }
    bool HasValidPixels() const noexcept {
        if (!valid || width <= 0 || height <= 0) return false;
        if (ext_y_ptr) {
            if (format == PixelFormat::NV12 || format == PixelFormat::NV21) {
                return ext_uv_ptr != nullptr;
            }
            if (format == PixelFormat::I420) {
                return ext_uv_ptr != nullptr && ext_v_ptr != nullptr;
            }
            return true;
        }
        const size_t exp = ExpectedBytes();
        return exp > 0 && data.size() >= exp;
    }
    size_t ExpectedBytes() const noexcept {
        if (width <= 0 || height <= 0) return 0;
        const size_t row = static_cast<size_t>(YStride());
        switch (format) {
        case PixelFormat::NV12:
        case PixelFormat::NV21:
            return row * static_cast<size_t>(height) +
                   static_cast<size_t>(UvStride()) * static_cast<size_t>(height / 2);
        case PixelFormat::I420:
            return row * static_cast<size_t>(height) +
                   static_cast<size_t>(UvStride()) * static_cast<size_t>(height / 2) +
                   static_cast<size_t>(VStride()) * static_cast<size_t>(height / 2);
        case PixelFormat::BGR:
            return std::max(row, static_cast<size_t>(width) * 3U) * static_cast<size_t>(height);
        case PixelFormat::BGRX:
        case PixelFormat::RGBA:
            return std::max(row, static_cast<size_t>(width) * 4U) * static_cast<size_t>(height);
        case PixelFormat::RAW10:
            return row * static_cast<size_t>(height);
        default:
            return 0;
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
    uint64_t umd_frame_drops{0};     // UMD deadline-exceeded frame drops signaled to KMD (frame=-1)
    uint64_t burst_flushed_frames{0};// Stale post-gap burst frames flushed to prevent avalanche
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
    // Fence-synchronized per-frame SceneAnalysis output (written before SceneAnalysis_Fence signals)
    SceneDecision scene_decision{SceneDecision::NORMAL};
    bool glare_overlay{false};
    std::vector<GlareRoi> glare_rois;
    std::vector<GlareRoi> light_rois;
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

struct PhotoCaptureStatus {
    bool busy{false};
    bool has_result{false};
    CamResult status{CAM_RESULT_SUCCESS};
    uint64_t capture_id{0};
    PhotoMode requested_mode{PhotoMode::AUTO};
    std::string executed_mode{"NONE"};  // "ZSL", "HDR_AEB", "HDR_AEB_DEGRADED"
    std::string jpeg_path;
    std::string nv12_path;
    int width{0};
    int height{0};
    uint64_t selected_seq{0};
    int64_t sync_delta_us{0};
    double sharpness_score{0.0};
    int aeb_frames_used{0};
    int glare_rois_applied{0};
    double total_ms{0.0};
    std::string detail;
};

struct EncodedImage {
    std::vector<uint8_t> jpeg_bytes;
    uint64_t timestamp_us{0};
    bool degraded{false};
};

}  // namespace cam::domain
