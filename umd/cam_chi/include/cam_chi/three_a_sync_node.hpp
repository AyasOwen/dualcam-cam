#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

#include "cam_chi/color_shading_corrector.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_result.h"

namespace cam::application {

struct ThreeASyncDecision {
    bool should_apply_hw{false};
    bool converged{false};
    domain::Sensor3AControl target_ctrl{};
    int64_t exp_delta_us{0};
    float gain_delta{0.0f};
    int32_t cct_delta{0};
    float y_delta{0.0f};
    float cb_delta{0.0f};
    float cr_delta{0.0f};
};

/**
 * @brief Intermediate per-frame handoff state between AeSyncNode::Seq1 (fast AE decision)
 * and AeSyncNode::Seq2 (AWB/CCM coupling & damping smoothing).
 */
struct ThreeAAeStageState {
    bool valid{false};
    bool early_done{false};
    bool throttled{false};
    bool yuv_valid{false};
    bool aligned_overlap{false};
    bool has_lsc_lut{false};
    bool feedback_settled{false};
    bool ae_trim_adjusted{false};
    bool converged{false};
    domain::ThreeASyncMode mode{domain::ThreeASyncMode::OFF};
    domain::FrameMetadata wm{};
    domain::FrameMetadata tm{};
    domain::Sensor3ACapability cap{};
    uint64_t now_us{0};
    uint64_t tgt_exp{10000000ULL};
    float tgt_gain{1.0f};
    float tgt_isp{1.0f};
    float y_delta{0.0f};
    float cb_delta{0.0f};
    float cr_delta{0.0f};
};

/**
 * @brief Dual-Cam Master-Slave 3A Synchronization Controller (CHI 3A Sync Node).
 *
 * Designed as two decoupled DRQ stages:
 *   1. ComputeMasterDecision() [DRQ Node: 3ASyncMaster]:
 *      Reads Master (Wide) 3A metadata, computes EMA-smoothed target & deadband/hysteresis
 *      against Slave (Tele), emits Perfetto 3A delta counters.
 *   2. ApplySlaveControl() [DRQ Node: 3ASyncSlave]:
 *      Waits on Master3A_Fence, applies hardware exposure/gain/AWB to Slave via
 *      ICameraSource::Apply3AControl() (degrading gracefully to E_NOT_SUPPORTED on
 *      backends without hardware 3A control).
 */
class ThreeASyncController {
public:
    explicit ThreeASyncController(std::shared_ptr<ports::ICameraSource> slave_source,
                                  domain::ThreeASyncMode initial_mode = domain::ThreeASyncMode::MASTER_SLAVE_ALL);

    // Attach Master (Wide) source to enable bidirectional TELE -> WIDE first-frame 3A seeding
    void SetMasterSource(std::shared_ptr<ports::ICameraSource> master_source);

    CamResult SetMode(domain::ThreeASyncMode mode);
    domain::ThreeASyncMode GetMode() const noexcept;
    void SetMaxSlewEvPerStep(float max_ev);
    void SetInitialSensRatio(float ratio);
    void SetExpectedFovScale(float scale) noexcept;
    float GetExpectedFovScale() const noexcept {
        return expected_fov_scale_.load(std::memory_order_relaxed);
    }
    void SetInitialWbTrim(float r_trim, float b_trim);
    void SetPreferExposureOverIspGain(bool enable);
    bool IsPreferExposureOverIspGain() const noexcept {
        return prefer_exp_over_isp_gain_.load(std::memory_order_relaxed);
    }
    // Bake Tele saturation boost directly into 14-bit HW ISP 3x3 CCM (0% CPU, 0MB RAM, neutral-gray invariant)
    void SetSlaveSaturationGain(float sat_gain);
    float GetSlaveSaturationGain() const noexcept {
        return slave_sat_gain_.load(std::memory_order_relaxed);
    }
    // Optional Tele-specific calibrated 3x3 CCM override for spectrally different sensors.
    // When disabled (default), 3A-Sync applies Master (Wide)'s clean scene-illuminant CCM
    // (same-CFA IMX219 pairing) so LibArgus AWB_MODE_MANUAL never leaves Tele on a CRA-skewed
    // or uncoupled native CCM, falling back to Tele's own captured CCM only if Wide has none.
    void SetTeleCalibratedCcm(const float ccm[9], bool enable = true);
    bool HasTeleCalibratedCcm() const noexcept;
    // Legacy query kept for API compatibility (OFF -> MASTER_SLAVE_ALL now commits calibrated
    // AWB + CCM atomically on Frame 0 with zero multi-step purple ramp).
    bool IsAwbRampActive() const noexcept;
    static void ApplySaturationToCcm(const float in_ccm[9], float sat_gain, float out_ccm[9]) noexcept;

    // Sensor-agnostic photon-first exposure/gain allocation (unit-testable across arbitrary sensors):
    // When analog gain hits cap.max_gain, extends exposure up to cap.max_exp_ns (within FPS budget)
    // BEFORE spilling into noisy isp_digital_gain (if prefer_exp_over_isp == true).
    static void AllocateExposureAndGain(double target_et,
                                        uint64_t preferred_exp_ns,
                                        const domain::Sensor3ACapability& cap,
                                        bool prefer_exp_over_isp,
                                        uint64_t& out_exp_ns,
                                        float& out_gain,
                                        float& out_isp_gain) noexcept;

    // Compute smooth ISP digital gain compensation when Slave hits 60fps exposure/analog-gain
    // ceiling while still darker than Master (unit-testable).
    static float ComputeCeilingIspGainComp(float current_isp_gain,
                                           float wide_mean_y,
                                           float tele_mean_y,
                                           const domain::Sensor3ACapability& cap,
                                           float max_step_ev = 0.25f) noexcept;

    // Frame(N-1)->Frame(N) temporal 3A state tracking (skipped automatically on cold-start Frame #0)
    void RecordFrame3A(domain::CameraId cam,
                       uint64_t seq,
                       const domain::FrameMetadata& meta,
                       float mean_y = -1.0f);
    domain::Frame3ASnapshot GetLastValid3A() const;

    // Build first-frame cross-camera 3A handoff seed (WIDE->TELE or TELE->WIDE; returns false on cold boot)
    bool BuildCrossCameraSeed(domain::CameraId target_cam,
                              domain::Sensor3AControl& out_seed) const;

    // Continuous 3A relay in SINGLE_TELE: inherits previous synced AE+AWB+CCM (no dark-red raw unlock)
    // and smoothly tracks lighting/WB changes on LSC-corrected pixels frame-by-frame.
    CamResult UpdateStandaloneTele3A(const domain::FrameBuffer& tele_frame,
                                     const ColorShadingCorrector* tele_lsc = nullptr);

    // Prepare 3A state & pre-seed waking sensor BEFORE power transition (zero flash!)
    void PreparePowerModeTransition(domain::SensorPowerMode target_mode);

    // Finalize 3A state after power transition completes
    void OnPowerModeChanged(domain::SensorPowerMode new_mode);

    // Pause Slave 3A tracking & EMA across AEB burst + sensor I2C settle window (zero Tele flash!)
    void SetAebSuspended(bool suspended);

    // Reset closed-loop WB trims back to 1.0 (e.g. immediately after CAM1 LSC calibration)
    void ResetWbTrims();

    // Stage 1 (DRQ Node: AeSync::Seq1 + Seq2 unified helper). Optional SpatialAlignment enables
    // exact matched-object overlap sampling; optional ColorShadingCorrector applies inverse LSC
    // to sparse Tele YUV samples (~1us) so 3A Sync AWB sees color-corrected Tele!
    CamResult ComputeMasterDecision(const domain::SyncedDualFrame& frame,
                                    ThreeASyncDecision& out_decision,
                                    const domain::SpatialAlignment* alignment = nullptr,
                                    const ColorShadingCorrector* tele_lsc = nullptr);

    // Multi-stage CamX DRQ split for AeSyncNode:
    //   Seq1 (NORMAL): Fast overlap YUV + AE exposure/gain/slew decision -> publishes kPropAeDecision
    //   Seq2 (LOW)   : AWB/CCM closed-loop coupling, damping smoothing & final deadband commit
    CamResult ComputeMasterAeFast(const domain::SyncedDualFrame& frame,
                                  ThreeASyncDecision& out_decision,
                                  ThreeAAeStageState& out_stage,
                                  const domain::SpatialAlignment* alignment = nullptr,
                                  const ColorShadingCorrector* tele_lsc = nullptr);
    CamResult ComputeMasterAwbCcmCoupling(const ThreeAAeStageState& stage,
                                          ThreeASyncDecision& inout_decision);

    // Stage 2 (DRQ Node: 3ASyncSlave)
    CamResult ApplySlaveControl(const ThreeASyncDecision& decision);

    domain::ThreeASyncStats GetStats() const;
    bool IsHwLocked() const noexcept {
        std::lock_guard<std::mutex> lock(mtx_);
        return hw_locked_;
    }

private:
    static uint64_t SteadyNowUs();
    void RecordFrame3ALocked(domain::CameraId cam,
                             uint64_t seq,
                             const domain::FrameMetadata& meta,
                             float mean_y);

    std::shared_ptr<ports::ICameraSource> master_source_;
    std::shared_ptr<ports::ICameraSource> slave_source_;
    std::atomic<domain::ThreeASyncMode> mode_;
    std::atomic<bool> prefer_exp_over_isp_gain_{true};
    std::atomic<float> slave_sat_gain_{1.00f};
    std::atomic<float> expected_fov_scale_{1.00f};

    mutable std::mutex mtx_;
    bool hw_locked_{false};
    bool master_seeded_locked_{false};
    bool slave_seeded_pending_{false};
    domain::Sensor3AControl pending_slave_seed_{};
    domain::Sensor3AControl pending_master_seed_{};
    uint64_t wake_fast_converge_until_us_{0};
    bool standalone_tele_relay_{false};
    float standalone_target_y_{122.0f};
    float standalone_base_awb_[4]{1.0f, 1.0f, 1.0f, 1.0f};
    uint64_t last_standalone_ts_us_{0};
    domain::Frame3ASnapshot last_valid_3a_{};
    bool ema_initialized_{false};
    uint64_t ema_exp_ns_{10000000ULL};
    float ema_gain_{1.0f};
    float ema_isp_gain_{1.0f};
    float ema_awb_[4]{1.0f, 1.0f, 1.0f, 1.0f};
    float ema_ccm_[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    bool ccm_initialized_{false};
    float tele_self_ccm_[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    bool tele_self_ccm_initialized_{false};
    float tele_cal_ccm_[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    bool has_tele_cal_ccm_{false};

    // Live Tele/Wide Auto-AWB neutral-center calibration ratio (tracked whenever Tele runs Auto-AWB,
    // used to seed cold-start OFF/AE -> MASTER_SLAVE_ALL before closed-loop wb_trim has been learned)
    bool auto_wb_ratio_valid_{false};
    float auto_wb_ratio_r_{1.0f};
    float auto_wb_ratio_b_{1.0f};
    uint64_t last_unlock_ts_us_{0};

    // Optional calibrated initial WB trim prior (0 = auto-seed from live center-neutral ratio)
    bool has_initial_wb_trim_{false};
    float initial_wb_trim_r_{1.0f};
    float initial_wb_trim_b_{1.0f};

    // Sensor-agnostic closed-loop adaptation factors (handle lens F-stop / IR-cut / sensor swap)
    float sens_ratio_{1.0f};
    bool sens_ratio_learned_{false};
    float wb_trim_r_{1.0f};
    float wb_trim_b_{1.0f};
    bool wb_trim_learned_{false};
    float max_slew_ev_per_step_{0.20f};
    bool last_slew_clamped_{false};
    int last_y_delta_sign_{0};
    uint64_t last_feedback_ts_us_{0};
    bool aeb_suspended_{false};
    uint64_t aeb_resume_ts_us_{0};

    domain::Sensor3AControl last_applied_{};
    bool apply_in_flight_{false};
    uint64_t last_apply_ts_us_{0};
    uint64_t unconverged_frames_{0};
    uint64_t ctrl_seq_{0};
    domain::ThreeASyncStats stats_{};
};

}  // namespace cam::application
