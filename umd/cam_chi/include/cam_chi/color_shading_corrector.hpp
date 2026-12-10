#pragma once

#include <atomic>
#include <cstdint>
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
 * Design principles:
 *  - Pure multiplicative spatial R/G and B/G ratio equalization relative to the central
 *    4x4 cells: immune to uneven room lighting brightness gradients across a white wall,
 *    and preserves global scene white-balance invariance across color temperatures!
 *  - Zero mutation of read-only zero-copy DMA-BUF ring buffers.
 *  - Zero-cost skip returning CAM_RESULT_SCENE_NOT_MATCHED when disabled or uncalibrated.
 *  - Thread-safe snapshot lookup & fixed-point Q8 row-interpolated BGR/NV12 application (<0.5ms on 640x360).
 */
class ColorShadingCorrector {
public:
    static constexpr int kGridW = 32;
    static constexpr int kGridH = 18;
    static constexpr size_t kGridSize = static_cast<size_t>(kGridW * kGridH);

    explicit ColorShadingCorrector(
        std::string lut_path = "/home/aa/Camera/config/cam1_tele_lsc_lut.txt");

    void SetEnabled(bool enable) noexcept;
    bool IsEnabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }
    bool IsCalibrated() const noexcept { return calibrated_.load(std::memory_order_relaxed); }
    bool IsActive() const noexcept {
        return enabled_.load(std::memory_order_relaxed) &&
               calibrated_.load(std::memory_order_relaxed);
    }

    // Calibrate 32x18 inverse (gain_R, gain_B) LUT from 1..N raw uncorrected NV12 white-wall frames
    CamResult CalibrateFromNv12Frames(const std::vector<domain::FrameBuffer>& raw_frames,
                                      std::string* out_detail = nullptr);

    CamResult LoadFromFile(const std::string& path = "");
    CamResult SaveToFile(const std::string& path = "") const;
    CamResult Reset();

    // Fast bilinear gain lookup at normalized sensor coordinate (nx, ny) in [0, 1]
    void LookupGains(float nx, float ny, float& out_gain_r, float& out_gain_b) const;

    // Sparse YUV sample correction for ThreeASyncController (~1us over 24x14 grid)
    void CorrectYuvSample(float nx, float ny, int& yv, int& cbv, int& crv) const;

    // Apply inverse LSC in-place on a BGR output canvas covering normalized ROI [u0..u0+uw, v0..v0+vh]
    CamResult ApplyBgr(uint8_t* bgr, int width, int height, int stride,
                       float u0 = 0.0f, float v0 = 0.0f,
                       float uw = 1.0f, float vh = 1.0f) const;

    // Produce an inverse-LSC corrected native NV12 copy (for /capture-yuv without mutating ring buffer)
    CamResult ApplyNv12ToCopy(const domain::FrameBuffer& src, domain::FrameBuffer& dst) const;

    domain::LscStatus GetStatus() const;

private:
    struct LutSnapshot {
        float gain_r[kGridSize];
        float gain_b[kGridSize];
        bool valid{false};
    };

    void CopyActiveLut(LutSnapshot& out) const;
    static void SmoothGrid(float* grid, int w, int h, int iterations);

    std::string lut_path_;
    std::atomic<bool> enabled_{true};
    std::atomic<bool> calibrated_{false};
    mutable std::atomic<uint64_t> last_exec_us_{0};

    mutable std::mutex mtx_;
    LutSnapshot lut_{};
    float center_rg_{1.0f};
    float center_bg_{1.0f};
    float edge_rg_before_{1.0f};
    float min_gain_r_{1.0f};
    float max_gain_r_{1.0f};
    float min_gain_b_{1.0f};
    float max_gain_b_{1.0f};
};

}  // namespace cam::application
