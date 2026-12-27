#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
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

    // Logarithmic/geometric Smoothstep S-curve interpolation (constant perceptual FOV velocity;
    // eliminates linear 8x->1x low-zoom tail whip-snap).
    static float ComputeSmoothZoomRatio(float start_z, float target_z, double t) noexcept;

    // Total reserved capacity of reusable SAT scratch buffers (unit-testable zero-churn & cooldown audit)
    size_t GetScratchCapacityBytes() const noexcept;
    // Reclaim idle dual-cam/cross-fade scratch buffers on SINGLE_* standby cooldown (release_all=true at 1.0x)
    void ReleaseTransientScratch(bool release_all) noexcept;

    // Hot-standby zoom cooldown (5.5s, no 800ms extreme clamp; preserves SetCooldownMs(0) for tests)
    static constexpr uint32_t kZoomHotStandbyCooldownMs = 5500U;
    static constexpr uint32_t kForcedFusionFrames = 4U;
    static uint32_t ComputeEffectiveCooldownMs(uint32_t configured_ms,
                                               bool recent_zoom_trigger) noexcept;

    // Configure minimum forced FUSION frames across SAT handoff (default 4 when smooth_ms > 0).
    void SetMinFusionFrames(uint32_t frames) noexcept;
    uint32_t GetMinFusionFrames() const noexcept;

    struct TransitionStep {
        bool forced_fusion{false};
        float alpha{0.0f};
        float render_zoom{1.0f};
    };
    // Idempotent per-frame (wide.seq, tele.seq) forced-fusion & boundary-hold stepper
    // (invoked in StreamDispatchNode for Perfetto MasterCam_Source=1 and in RenderZoomFrame).
    TransitionStep StepFrameTransition(const domain::SyncedDualFrame& frame) const noexcept;

    CamResult SetSmoothDurationMs(uint32_t smooth_ms);
    uint32_t GetSmoothDurationMs() const noexcept { return smooth_ms_.load(std::memory_order_relaxed); }

    CamResult SetAntiGhostEnabled(bool enable);
    bool IsAntiGhostEnabled() const noexcept { return anti_ghost_.load(std::memory_order_relaxed); }

    CamResult SetColorMatchEnabled(bool enable);
    bool IsColorMatchEnabled() const noexcept { return color_match_.load(std::memory_order_relaxed); }

    CamResult SetZoomDenoiseEnabled(bool enable);
    bool IsZoomDenoiseEnabled() const noexcept { return zoom_denoise_.load(std::memory_order_relaxed); }
    void SetZoomDenoiseParams(float start_dz, float strength) noexcept;
    void SetCenterFusionEnabled(bool enable) noexcept {
        center_fusion_.store(enable, std::memory_order_relaxed);
    }
    bool IsCenterFusionEnabled() const noexcept { return center_fusion_.load(std::memory_order_relaxed); }
    void SetZoomTnrEnabled(bool enable) noexcept {
        zoom_tnr_enable_.store(enable, std::memory_order_relaxed);
    }
    bool IsZoomTnrEnabled() const noexcept { return zoom_tnr_enable_.load(std::memory_order_relaxed); }
    void SetZoomTnrStrength(float strength) noexcept {
        zoom_tnr_strength_.store(std::max(0.0f, std::min(0.85f, strength)), std::memory_order_relaxed);
    }
    void SetShadowToeParams(bool enable, float wide_eff_strength, float tele_eff_strength = -1.0f) noexcept;
    // Analytically solve Wide/Tele Shadow-Toe strengths so Tele's post-LUT p05 aligns to Wide's p05
    static void ComputeAlignedShadowToeStrengths(float wide_p05,
                                                 float tele_p05,
                                                 float max_strength,
                                                 float& out_wide_eff,
                                                 float& out_tele_eff) noexcept;
    // Solve additional midtone-preserving shadow gamma (>=1.0, anchored at v=128) aligning
    // post-LSC/post-base-toe Tele BGR p05 onto aligned Wide BGR p05 (unit-testable).
    static float SolveShadowToeGamma(float wide_p05_bgr,
                                     float tele_p05_bgr,
                                     float max_gamma = 2.60f) noexcept;
    // Slew-rate-limited shadow-toe gamma smoothing (unit-testable): prevents 1-frame luma cliffs
    // across rapid 8.0x <-> 2.8x <-> 1.0x SAT transitions while converging within ~10 frames.
    static float StepSmoothedP05Gamma(float prev_gamma,
                                      float target_gamma,
                                      float max_step = 0.14f) noexcept;
    void SetNoiseStress(float stress) noexcept {
        noise_stress_.store(std::max(0.0f, std::min(1.0f, stress)), std::memory_order_relaxed);
    }
    float GetNoiseStress() const noexcept { return noise_stress_.load(std::memory_order_relaxed); }

    // Pre-handoff feathered Tele center optical detail fusion (0.65*s .. h_start, unit-testable):
    // Softly injects aligned Tele high-res center into Wide with wide outer feathering + anti-ghosting.
    static CamResult BlendCenterFeatheredFusion(const cv::Mat& wide_view,
                                                const cv::Mat& tele_view,
                                                const cv::Mat& tele_valid_small,
                                                float peak_weight,
                                                cv::Mat& out_canvas);

    // Motion-adaptive temporal noise reduction (unit-testable, <0.35ms @ 640x360, zero motion ghosting):
    // Recursively averages static pixels (|cur - prev| <= t_lo) while snapping moving/panning pixels to 100% cur.
    static CamResult ApplyMotionAdaptiveTnrStep(cv::Mat& cur_bgr,
                                                cv::Mat& prev_bgr,
                                                float tnr_strength,
                                                float noise_stress);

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
    // Reset learned Tele->Wide tone bridge, shadow p05 gamma & TNR history (called on 3A-Sync mode toggle)
    void ResetToneMatch() noexcept;
    void GetToneMatchState(float out_gain[3], float& out_p05_gamma) const noexcept;
    bool IsPureTeleLatched() const noexcept {
        return pure_tele_latched_.load(std::memory_order_relaxed);
    }
    static constexpr float kEnterPureTeleLinAlpha = 1.00f;
    static constexpr float kExitPureTeleLinAlpha = 0.90f;
    CamResult LoadStereoCalibration(const std::string& path) {
        return aligner_.LoadStereoCalibration(path);
    }
    bool HasStereoCalibration() const noexcept { return aligner_.HasStereoCalibration(); }

    // Compute desired SensorPowerMode given current zoom_ratio + hysteresis (when power_save=true)
    domain::SensorPowerMode ComputeDesiredPowerMode(domain::SensorPowerMode current_mode) const;

    // Fast lock-free check before submitting DRQ ZoomSatAlignNode (avoids 60Hz churn & DMA-BUF pinning)
    bool NeedsSpatialAlignNow() const noexcept;

    // Called inside DRQ Node: ZoomSatAlign (runs async ORB+RANSAC when both sensors active)
    CamResult OnSyncedFrame(const domain::SyncedDualFrame& frame,
                            bool force_align = false,
                            const std::function<void()>& on_frames_consumed = nullptr);

    // Multi-stage CamX DRQ split for ZoomSatAlignNode:
    //   Seq1 (NORMAL)    : Lock current alignment/fusion matrix + copy 36KB gray ROI (<0.25ms)
    //   Seq2 (BACKGROUND): Heavy ORB/KNN/RANSAC similarity fit + learned_scale_ update
    CamResult PrepareSpatialAlignSeq1(const domain::SyncedDualFrame& frame,
                                      OnlineSpatialAligner::PreparedAlignJob& out_job,
                                      bool force_align = false);
    CamResult RunSpatialAlignSeq2(const OnlineSpatialAligner::PreparedAlignJob& job);

    // Render continuous aligned Zoom frame (Wide -> aligned cross-fade -> Tele) into BGR canvas
    CamResult RenderZoomFrame(const domain::SyncedDualFrame& frame,
                              int out_width,
                              int out_height,
                              cv::Mat& out_bgr,
                              const ports::IFrameComposer::BgrTileHook& post_hook = nullptr,
                              const ColorShadingCorrector* tele_lsc = nullptr,
                              bool draw_hud = false) const;

    // Draw compact SAT Zoom HUD bar onto an existing BGR canvas (e.g. HTTP MJPEG egress)
    void DrawZoomHud(cv::Mat& canvas,
                     bool has_wide,
                     bool has_tele,
                     float blend_alpha = -1.0f,
                     bool center_fusion_active = false) const;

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
    bool IsSpatialAlignZoomActive() const noexcept;
    bool ResolveRenderAlpha(float z,
                            float h_start,
                            float h_end,
                            bool has_wide,
                            bool has_tele,
                            domain::MainCameraSource msrc,
                            bool update_hysteresis,
                            float& out_alpha,
                            float* out_lin_alpha = nullptr) const noexcept;

    OnlineSpatialAligner aligner_;
    std::atomic<float> target_zoom_{1.0f};
    std::atomic<float> max_zoom_{12.0f};
    std::atomic<uint32_t> smooth_ms_{180};
    std::atomic<bool> anti_ghost_{true};
    std::atomic<bool> color_match_{true};
    std::atomic<bool> zoom_denoise_{true};
    std::atomic<float> zoom_denoise_start_{1.40f};
    std::atomic<float> zoom_denoise_strength_{0.45f};
    std::atomic<bool> center_fusion_{true};
    std::atomic<bool> zoom_tnr_enable_{true};
    std::atomic<float> zoom_tnr_strength_{0.65f};
    std::atomic<bool> shadow_toe_enable_{true};
    std::atomic<float> shadow_toe_eff_{0.0f};
    std::atomic<float> shadow_toe_tele_eff_{0.0f};
    std::atomic<float> noise_stress_{0.50f};
    mutable std::mutex tnr_mtx_;
    mutable cv::Mat tnr_prev_bgr_;
    mutable cv::Mat scratch_blur_;
    mutable cv::Mat scratch_wide_view_;
    mutable cv::Mat scratch_tele_bgr_;
    mutable cv::Mat scratch_tele_view_;
    mutable cv::Mat scratch_cf_half_;
    mutable cv::Mat scratch_cf_half_blur_;
    mutable cv::Mat scratch_cf_lp_;
    // Grow-only variable-size Y/UV & 1-ch scratch slabs (zero mmap/munmap churn as zoom crop dims
    // vary per frame; backing vectors are NEVER overwritten by non-owning PROT_READ DMA-BUF views!)
    mutable std::vector<uint8_t> scratch_y_up_buf_;
    mutable std::vector<uint8_t> scratch_uv_up_buf_;
    mutable std::vector<uint8_t> scratch_tele_uv_buf_;
    mutable std::vector<uint8_t> scratch_roi_sharp_buf_;
    mutable std::vector<uint8_t> scratch_blur_buf_;
    mutable std::vector<uint8_t> scratch_blur_tmp_buf_;
    mutable std::vector<uint8_t> scratch_tele_y_buf_;
    mutable std::vector<uint8_t> scratch_cf_half_buf_;
    mutable std::vector<uint8_t> scratch_cf_lp_buf_;
    mutable float tnr_prev_z_{1.0f};
    mutable int tnr_prev_cam_{-1};
    mutable uint64_t tnr_prev_seq_{0};
    mutable std::mutex toe_mtx_;
    uint8_t shadow_toe_lut_[256]{};
    uint8_t shadow_toe_tele_lut_[256]{};
    bool shadow_toe_lut_ready_{false};
    mutable std::mutex tone_mtx_;
    mutable float tele_tone_gain_[3]{1.0f, 1.0f, 1.0f};
    mutable float tele_p05_gamma_{1.0f};
    mutable uint64_t tele_tone_ts_us_{0};
    mutable float wide_ref_p05_{-1.0f};
    mutable uint64_t wide_ref_p05_ts_us_{0};
    std::atomic<bool> power_save_{true};
    std::atomic<uint32_t> cooldown_ms_{kZoomHotStandbyCooldownMs};
    std::atomic<uint32_t> min_fusion_frames_{kForcedFusionFrames};
    std::atomic<bool> min_fusion_explicit_{false};
    std::atomic<uint64_t> last_zoom_change_us_{0};
    std::atomic<domain::MainCameraSource> main_source_{domain::MainCameraSource::AUTO_SAT};
    mutable std::atomic<bool> pure_tele_latched_{false};
    mutable std::atomic<float> last_ghost_ratio_{0.0f};
    struct ForcedFusionState {
        bool has_prev{false};
        int prev_dom_cam{0};       // 0=WIDE, 1=TELE
        bool prev_in_fusion{false};
        int natural_fusion_frames{0};
        float last_natural_alpha{0.0f};
        bool active{false};
        int direction{0};          // +1 = WIDE->TELE, -1 = TELE->WIDE
        int total_frames{4};
        int step_index{0};
        float start_alpha{0.0f};
        float end_alpha{1.0f};
        uint64_t last_w_seq{0};
        uint64_t last_t_seq{0};
        uint64_t waiting_partner_since_us{0};
        float active_alpha{0.0f};
        float active_zoom{1.0f};
        struct StepMemo {
            bool valid{false};
            bool has_wide{false};
            bool has_tele{false};
            uint64_t w_seq{0};
            uint64_t t_seq{0};
            domain::MainCameraSource msrc{domain::MainCameraSource::AUTO_SAT};
            uint64_t zoom_change_us{0};
            TransitionStep step{};
        };
        static constexpr size_t kStepMemoCap = 8U;
        std::array<StepMemo, kStepMemoCap> memo{};
        size_t memo_head{0};
    };
    mutable std::atomic<bool> fusion_hold_active_{false};
    mutable std::atomic<float> last_rendered_zoom_{1.0f};
    mutable std::mutex fusion_mtx_;
    mutable ForcedFusionState fusion_{};
    mutable std::mutex state_mtx_;
    std::string lens_profile_;
    mutable float ramp_start_zoom_{1.0f};
    mutable uint64_t ramp_start_us_{0};
    mutable uint32_t ramp_dur_ms_{0};
    float default_scale_{2.45f};
    float learned_scale_{2.45f};
    mutable domain::SensorPowerMode pending_downgrade_mode_{domain::SensorPowerMode::DUAL_SYNC};
    mutable uint64_t pending_downgrade_since_us_{0};
};

}  // namespace cam::application
