#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include <opencv2/core.hpp>

#include "cam_chi/color_shading_corrector.hpp"
#include "cam_chi/online_spatial_aligner.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_result.h"

namespace cam::application {

/**
 * @brief Qualcomm SAT-style Continuous Zoom & Early Warm-Up State Machine.
 *
 * Manages:
 *  1. Continuous zoom ratio [1.0x .. 4.0x] with automatic optical handoff point
 *     refined from OnlineSpatialAligner's estimated Tele/Wide scale.
 *  2. Early Warm-Up + Hysteresis power-mode decisions (SINGLE_WIDE -> DUAL_SYNC -> SINGLE_TELE).
 *  3. Geometrically aligned cross-fade JPEG rendering (Wide <-> Tele with ZERO handoff jump).
 */
class ZoomSatController {
public:
    ZoomSatController();

    CamResult SetZoomRatio(float ratio);
    float GetZoomRatio() const noexcept;
    float GetTargetZoomRatio() const noexcept { return target_zoom_.load(std::memory_order_relaxed); }

    CamResult SetSmoothDurationMs(uint32_t smooth_ms);
    uint32_t GetSmoothDurationMs() const noexcept { return smooth_ms_.load(std::memory_order_relaxed); }

    CamResult SetAntiGhostEnabled(bool enable);
    bool IsAntiGhostEnabled() const noexcept { return anti_ghost_.load(std::memory_order_relaxed); }

    CamResult SetColorMatchEnabled(bool enable);
    bool IsColorMatchEnabled() const noexcept { return color_match_.load(std::memory_order_relaxed); }

    CamResult SetZoomDenoiseEnabled(bool enable);
    bool IsZoomDenoiseEnabled() const noexcept { return zoom_denoise_.load(std::memory_order_relaxed); }
    void SetZoomDenoiseParams(float start_dz, float strength) noexcept;
    void SetNoiseStress(float stress) noexcept {
        noise_stress_.store(std::max(0.0f, std::min(1.0f, stress)), std::memory_order_relaxed);
    }
    float GetNoiseStress() const noexcept { return noise_stress_.load(std::memory_order_relaxed); }

    // Layer 3: Noise-stress-gated pre-upscale small-ROI chroma smoothing + mild 3x3 edge-preserving
    // luma cleanup (zero oil-painting smear; skips luma filter on low-noise sensors / daylight).
    static CamResult ApplyZoomDenoiseAndRefine(cv::Mat& roi_bgr,
                                               float digital_zoom,
                                               float start_dz = 1.40f,
                                               float strength = 0.45f,
                                               float noise_stress = 0.80f);

    void SetMaxZoom(float max_zoom);
    float GetMaxZoom() const noexcept { return max_zoom_.load(std::memory_order_relaxed); }

    void SetLensProfileName(std::string name);

    // Bi-directional boundary-continuous luma/chroma alignment across transition (unit-testable):
    // alpha=0 -> Wide untouched (exact raw Wide); alpha=1 -> Tele untouched (exact raw Tele);
    // 0<alpha<1 -> both smoothly converge toward (1-alpha)*Wide + alpha*Tele mean (<0.25ms).
    static CamResult MatchTransitionTone(cv::Mat& wide_view,
                                         cv::Mat& tele_view,
                                         const cv::Mat& tele_valid_small,
                                         float alpha);

    // Pure algorithmic anti-ghosting transition blend (exposed for unit testing)
    static CamResult BlendTransitionAntiGhost(const cv::Mat& wide_view,
                                              const cv::Mat& tele_view,
                                              const cv::Mat& tele_valid_small,
                                              float global_alpha,
                                              cv::Mat& out_canvas,
                                              float* out_ghost_ratio = nullptr);

    CamResult SetPowerSaveEnabled(bool enable);
    bool IsPowerSaveEnabled() const noexcept { return power_save_.load(std::memory_order_relaxed); }
    void SetCooldownMs(uint32_t cooldown_ms) noexcept {
        cooldown_ms_.store(cooldown_ms, std::memory_order_relaxed);
    }
    uint32_t GetCooldownMs() const noexcept { return cooldown_ms_.load(std::memory_order_relaxed); }

    // True while user is actively dragging zoom (within hold_ms of last SetZoomRatio call).
    // Prevents Open->Cancel->Close thrashing during rapid 1x<->8x slider sweeps.
    bool IsZoomActivelyChanging(uint32_t hold_ms = 1200U) const noexcept;

    CamResult SetMainCameraSource(domain::MainCameraSource src);
    domain::MainCameraSource GetMainCameraSource() const noexcept {
        return main_source_.load(std::memory_order_relaxed);
    }
    void SetDefaultOpticalScale(float scale);

    // Trigger explicit re-calibration (e.g. from /zoom?recal=1)
    void ResetAlignment();

    // Compute desired SensorPowerMode given current zoom_ratio + hysteresis (when power_save=true)
    domain::SensorPowerMode ComputeDesiredPowerMode(domain::SensorPowerMode current_mode) const;

    // Called inside DRQ Node: ZoomSatAlign (runs async ORB+RANSAC when both sensors active)
    CamResult OnSyncedFrame(const domain::SyncedDualFrame& frame, bool force_align = false);

    // Render continuous aligned Zoom frame (Wide -> aligned cross-fade -> Tele) as JPEG
    CamResult RenderZoomJpeg(const domain::SyncedDualFrame& frame,
                             int out_width,
                             int out_height,
                             int jpeg_quality,
                             std::vector<uint8_t>& out_jpeg,
                             const ports::IFrameComposer::BgrTileHook& post_hook = nullptr,
                             const ColorShadingCorrector* tele_lsc = nullptr) const;

    domain::ZoomSatStats GetStats(domain::SensorPowerMode current_power_mode) const;
    domain::SpatialAlignment GetAlignment() const { return aligner_.GetAlignment(); }

private:
    static uint64_t SteadyNowUs();
    float ClampZoom(float z) const noexcept;
    void ComputeHandoffParams(const domain::SpatialAlignment& al,
                              float& out_start,
                              float& out_end,
                              float& out_scale) const;

    OnlineSpatialAligner aligner_;
    std::atomic<float> target_zoom_{1.0f};
    std::atomic<float> max_zoom_{12.0f};
    std::atomic<uint32_t> smooth_ms_{180};
    std::atomic<bool> anti_ghost_{true};
    std::atomic<bool> color_match_{true};
    std::atomic<bool> zoom_denoise_{true};
    std::atomic<float> zoom_denoise_start_{1.40f};
    std::atomic<float> zoom_denoise_strength_{0.45f};
    std::atomic<float> noise_stress_{0.50f};
    std::atomic<bool> power_save_{true};
    std::atomic<uint32_t> cooldown_ms_{2500};
    std::atomic<uint64_t> last_zoom_change_us_{0};
    std::atomic<domain::MainCameraSource> main_source_{domain::MainCameraSource::AUTO_SAT};
    mutable std::atomic<float> last_ghost_ratio_{0.0f};
    mutable std::mutex state_mtx_;
    std::string lens_profile_;
    float ramp_start_zoom_{1.0f};
    uint64_t ramp_start_us_{0};
    float default_scale_{2.45f};
    float learned_scale_{2.45f};
    mutable domain::SensorPowerMode pending_downgrade_mode_{domain::SensorPowerMode::DUAL_SYNC};
    mutable uint64_t pending_downgrade_since_us_{0};
};

}  // namespace cam::application
