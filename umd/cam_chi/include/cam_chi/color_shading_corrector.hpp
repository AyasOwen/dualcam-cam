#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cam_core/domain/camera_types.hpp"
#include "cam_result.h"

namespace cam::application {

/**
 * @brief Flat-Field Color Shading / Inverse LSC Corrector (CHI Node, libcam_chi.so).
 *
 * Eliminates radial pink/magenta edge shading caused by CRA/LSC mismatch when swapping
 * stock IMX219 short-focal lenses for low-CRA telephoto M12 lenses (e.g., 12mm).
 *
 * Performance architecture:
 *  - Immutable shared LutData published on calibration/parameter update -> 1 lock per frame
 *    (0 per-pixel locks or 4.6KB copies in 3ASyncMaster!).
 *  - Fixed-point Q8 grid interpolation + 256-entry L1-resident LUTs for dehaze, clipped-highlight
 *    reconstruction guard, and shadow-tapered saturation -> zero float ops and zero integer
 *    divisions in the pixel loop (<1ms on 640x360 preview, <3ms on 1280x720 native capture).
 *  - Zero-cost skip returning CAM_RESULT_SCENE_NOT_MATCHED when disabled or uncalibrated.
 *  - Never mutates read-only zero-copy DMA-BUF ring buffers.
 */
class ColorShadingCorrector {
public:
    static constexpr int kGridW = 32;
    static constexpr int kGridH = 18;
    static constexpr size_t kGridSize = static_cast<size_t>(kGridW * kGridH);

    // Immutable, lock-free-readable LUT snapshot acquired ONCE per frame by callers
    struct LutData {
        float gain_r[kGridSize];
        float gain_b[kGridSize];
        uint16_t gain_r_q8[kGridSize];
        uint16_t gain_b_q8[kGridSize];
        uint8_t dehaze_lut[256];
        int16_t sat_extra_q8_lut[256];
        uint16_t clip_t_q8_lut[256];
        bool do_dehaze{false};
        bool do_sat{false};
        float black_floor{6.0f};
        float sat_gain{1.12f};
        uint64_t version{0};
        bool valid{false};
    };

    explicit ColorShadingCorrector(
        std::string lut_path = "/home/aa/Camera/config/cam1_tele_lsc_lut.txt");

    void SetEnabled(bool enable) noexcept;
    bool IsEnabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }
    void SetChromaSmoothEnabled(bool enable) noexcept {
        chroma_smooth_.store(enable, std::memory_order_relaxed);
    }
    bool IsChromaSmoothEnabled() const noexcept {
        return chroma_smooth_.load(std::memory_order_relaxed);
    }
    bool IsCalibrated() const noexcept { return calibrated_.load(std::memory_order_relaxed); }
    bool IsActive() const noexcept {
        return enabled_.load(std::memory_order_relaxed) &&
               calibrated_.load(std::memory_order_relaxed);
    }

    // Acquire immutable active LUT snapshot ONCE per frame (returns nullptr if inactive)
    std::shared_ptr<const LutData> AcquireActiveLut() const;

    // Calibrate 32x18 inverse (gain_R, gain_B) LUT from 1..N raw uncorrected NV12 white-wall frames
    CamResult CalibrateFromNv12Frames(const std::vector<domain::FrameBuffer>& raw_frames,
                                      std::string* out_detail = nullptr);

    // Auto-fit saturating radial inverse LSC LUT from unclipped white/neutral wall patches in any scene
    CamResult CalibrateRadialFromSceneNv12(const std::vector<domain::FrameBuffer>& raw_frames,
                                           std::string* out_detail = nullptr);

    // Optional lens stray-light black-floor dehaze [0..35] and shadow-tapered saturation [0.5..1.8].
    // Set persist=false for dynamic runtime adaptation (avoids flash wear / dirtying calibrated LUT files).
    void SetToneParams(float black_floor, float sat_gain, bool persist = true) noexcept;

    CamResult SetLutPathAndReload(const std::string& path);
    CamResult LoadFromFile(const std::string& path = "");
    CamResult SaveToFile(const std::string& path = "") const;
    CamResult Reset();

    // Fast bilinear gain lookup at normalized sensor coordinate (nx, ny) in [0, 1]
    void LookupGains(float nx, float ny, float& out_gain_r, float& out_gain_b) const;

    // High-ISO / extreme digital-gain LSC chroma rolloff: at normal ISP gains (<=4x) returns 1.0
    // (full flat-field inverse LSC); smoothly tapers to 0.40 at >=128x where Tegra ISP's built-in
    // high-ISO chroma suppression attenuates raw lens CRA and full static gainR would turn corners green.
    static float ComputeIspLscStrength(float isp_digital_gain) noexcept;

    // Zero-lock sparse YUV sample correction using a frame-acquired LutData (~1us over 24x14 grid)
    static void CorrectYuvSampleFast(const LutData& lut, float nx, float ny,
                                     int& yv, int& cbv, int& crv,
                                     float lsc_strength = 1.0f) noexcept;

    // Apply inverse LSC in-place on a BGR output canvas covering normalized ROI [u0..u0+uw, v0..v0+vh]
    CamResult ApplyBgr(uint8_t* bgr, int width, int height, int stride,
                       float u0 = 0.0f, float v0 = 0.0f,
                       float uw = 1.0f, float vh = 1.0f,
                       float lsc_strength = 1.0f) const;

    // Apply inverse LSC in-place on planar NV12/NV21 buffers (operates on 2x2 UV block grid = 1/4 pixels;
    // ideal for 1280x720 YUV-domain SAT Cross-Fade without extra BGR conversion).
    CamResult ApplyNv12PlanesInPlace(uint8_t* y_data, int y_stride,
                                     uint8_t* uv_data, int uv_stride,
                                     int width, int height,
                                     bool is_nv21 = false,
                                     float u0 = 0.0f, float v0 = 0.0f,
                                     float uw = 1.0f, float vh = 1.0f,
                                     bool apply_chroma_smooth = false,
                                     float lsc_strength = 1.0f) const;

    // Produce an inverse-LSC corrected native NV12 copy (for /capture-yuv & video without mutating ring buffer;
    // preserves dst.data capacity across calls for zero per-frame heap churn!)
    CamResult ApplyNv12ToCopy(const domain::FrameBuffer& src, domain::FrameBuffer& dst) const;

    // Produce an inverse-LSC corrected native NV12 view into caller-owned tight planar storage
    // (e.g. TransientPageSlab with MADV_DONTNEED reclamation, avoiding munmap write-lock stalls on stop).
    CamResult ApplyNv12ToBuffer(const domain::FrameBuffer& src,
                                uint8_t* dst_y,
                                uint8_t* dst_uv,
                                domain::FrameBuffer& dst_view) const;

    // Midtone-preserving shadow-toe LUT (256 bytes, <0.12ms on 640x360, 0MB RAM):
    // Deepens washed-out shadows (v < 128) while keeping v >= 128 EXACTLY unchanged
    // so 3A-Sync midtone exposure loop never fights shadow contrast restoration!
    static void BuildShadowToeLut(uint8_t out_lut[256], float eff_strength) noexcept;
    static void ApplyShadowToeBgr(uint8_t* bgr, int width, int height, int stride,
                                  const uint8_t lut[256]) noexcept;

    domain::LscStatus GetStatus() const;
    void ReleaseExpandedCache() noexcept;
    size_t GetExpandedCacheBytes() const noexcept;
    uint64_t GetGainCacheHits() const noexcept { return gain_cache_hits_.load(std::memory_order_relaxed); }
    uint64_t GetGainCacheMisses() const noexcept { return gain_cache_misses_.load(std::memory_order_relaxed); }

private:
    struct ExpandedGainMap {
        int width{0};
        int height{0};
        float u0{0.0f};
        float v0{0.0f};
        float uw{0.0f};
        float vh{0.0f};
        uint64_t lut_ver{0};
        uint16_t strength_q8{256U};
        std::vector<uint16_t> gr_q8;
        std::vector<uint16_t> gb_q8;
    };

    static void BuildDerivedTables(LutData& d) noexcept;
    static void SmoothGrid(float* grid, int w, int h, int iterations);
    CamResult ApplyNv12PlanesInternal(const uint8_t* src_y, int src_y_stride,
                                      const uint8_t* src_uv, int src_uv_stride,
                                      uint8_t* dst_y, int dst_y_stride,
                                      uint8_t* dst_uv, int dst_uv_stride,
                                      int width, int height,
                                      bool is_nv21,
                                      float u0, float v0,
                                      float uw, float vh,
                                      bool apply_chroma_smooth,
                                      float lsc_strength) const;

    std::string lut_path_;
    std::atomic<bool> enabled_{true};
    std::atomic<bool> chroma_smooth_{true};
    std::atomic<bool> calibrated_{false};
    mutable std::atomic<uint64_t> last_exec_us_{0};
    mutable std::atomic<uint64_t> gain_cache_hits_{0};
    mutable std::atomic<uint64_t> gain_cache_misses_{0};

    mutable std::mutex gain_cache_mtx_;
    mutable std::shared_ptr<ExpandedGainMap> expanded_gain_cache_;

    mutable std::mutex mtx_;
    std::shared_ptr<const LutData> active_lut_;
    float center_rg_{1.0f};
    float center_bg_{1.0f};
    float edge_rg_before_{1.0f};
    float min_gain_r_{1.0f};
    float max_gain_r_{1.0f};
    float min_gain_b_{1.0f};
    float max_gain_b_{1.0f};
    float black_floor_{6.0f};
    float sat_gain_{1.12f};
};

}  // namespace cam::application
