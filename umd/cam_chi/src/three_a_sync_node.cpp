#include "cam_chi/three_a_sync_node.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>

#include "cam_logger.hpp"

namespace cam::application {

namespace {

constexpr uint64_t kMinApplyIntervalUs = 50000ULL;    // Max 20 Hz Argus repeat() rate
constexpr uint64_t kExpDeadbandNs = 150000ULL;        // 0.15 ms exposure deadband
constexpr double kExpDeadbandRel = 0.025;             // 2.5% relative exposure deadband
constexpr float kGainDeadband = 0.15f;                // Analog gain deadband
constexpr float kAwbDeadband = 0.06f;                 // Bayer WB gain deadband
constexpr int64_t kConvergedExpUs = 400;              // <= 0.4 ms considered converged
constexpr float kConvergedGain = 0.25f;               // <= 0.25x gain considered converged

}  // namespace

uint64_t ThreeASyncController::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

ThreeASyncController::ThreeASyncController(std::shared_ptr<ports::ICameraSource> slave_source,
                                           domain::ThreeASyncMode initial_mode)
    : slave_source_(std::move(slave_source)), mode_(initial_mode) {
    stats_.mode = initial_mode;
    stats_.hw_control_supported = (slave_source_ && slave_source_->Supports3AControl());
}

CamResult ThreeASyncController::SetMode(domain::ThreeASyncMode mode) {
    const auto prev = mode_.exchange(mode, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(mtx_);
        stats_.mode = mode;
        if (prev != mode) {
            // Force immediate re-evaluation on next synced pair
            last_apply_ts_us_ = 0;
            unconverged_frames_ = 0;
        }
    }
    UMD_LOG(UMD_LOG_3A_SYNC, "3A Sync mode changed: %s -> %s (hw_supported=%d)",
            domain::ThreeASyncModeToStr(prev), domain::ThreeASyncModeToStr(mode),
            (slave_source_ && slave_source_->Supports3AControl()) ? 1 : 0);
    return CAM_RESULT_SUCCESS;
}

domain::ThreeASyncMode ThreeASyncController::GetMode() const noexcept {
    return mode_.load(std::memory_order_relaxed);
}

void ThreeASyncController::OnPowerModeChanged(domain::SensorPowerMode new_mode) {
    if (new_mode == domain::SensorPowerMode::SINGLE_WIDE) {
        std::lock_guard<std::mutex> lock(mtx_);
        hw_locked_ = false;
        last_apply_ts_us_ = 0;
        unconverged_frames_ = 0;
    }
}

CamResult ThreeASyncController::ComputeMasterDecision(const domain::SyncedDualFrame& frame,
                                                      ThreeASyncDecision& out_decision) {
    CAM_TRACE_SCOPE(TRACE_MASK_3A, "3ASyncMaster::Compute");
    out_decision = ThreeASyncDecision{};

    const auto mode = mode_.load(std::memory_order_relaxed);
    const auto& wm = frame.wide.meta;
    const auto& tm = frame.tele.meta;

    // Live delta calculation whenever both sensors are active
    const bool dual_meta_valid =
        frame.wide.valid && frame.tele.valid && wm.exposure_ns > 0 && tm.exposure_ns > 0;

    int64_t exp_delta_us = 0;
    float gain_delta = 0.0f;
    int32_t cct_delta = 0;
    if (dual_meta_valid) {
        exp_delta_us = (static_cast<int64_t>(tm.exposure_ns) - static_cast<int64_t>(wm.exposure_ns)) / 1000LL;
        gain_delta = tm.analog_gain - wm.analog_gain;
        if (wm.awb_cct > 0 && tm.awb_cct > 0) {
            cct_delta = static_cast<int32_t>(tm.awb_cct) - static_cast<int32_t>(wm.awb_cct);
        }
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Exp_us", exp_delta_us);
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Gain_x100", static_cast<int64_t>(gain_delta * 100.0f));
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Cct", cct_delta);
    }

    const bool converged = dual_meta_valid &&
                           (std::llabs(exp_delta_us) <= kConvergedExpUs) &&
                           (std::fabs(gain_delta) <= kConvergedGain);

    out_decision.exp_delta_us = exp_delta_us;
    out_decision.gain_delta = gain_delta;
    out_decision.cct_delta = cct_delta;
    out_decision.converged = converged;

    std::lock_guard<std::mutex> lock(mtx_);
    stats_.mode = mode;
    stats_.hw_control_supported = (slave_source_ && slave_source_->Supports3AControl());
    stats_.exp_delta_us = exp_delta_us;
    stats_.gain_delta = gain_delta;
    stats_.cct_delta = cct_delta;
    stats_.converged = converged;

    if (!dual_meta_valid) {
        return CAM_RESULT_SUCCESS;
    }

    // Mode OFF: if Slave is still hardware-locked, unlock it back to AUTO once
    if (mode == domain::ThreeASyncMode::OFF) {
        if (hw_locked_) {
            out_decision.should_apply_hw = true;
            out_decision.target_ctrl.manual_ae = false;
            out_decision.target_ctrl.manual_awb = false;
            out_decision.target_ctrl.seq_id = ++ctrl_seq_;
        }
        return CAM_RESULT_SUCCESS;
    }

    // Smooth Master 3A with EMA (alpha = 0.5) to prevent single-frame micro-oscillation
    if (!ema_initialized_) {
        ema_exp_ns_ = wm.exposure_ns;
        ema_gain_ = wm.analog_gain;
        ema_isp_gain_ = wm.isp_digital_gain;
        for (int i = 0; i < 4; ++i) ema_awb_[i] = wm.awb_gains[i];
        ema_initialized_ = true;
    } else {
        ema_exp_ns_ = (ema_exp_ns_ + wm.exposure_ns) / 2ULL;
        ema_gain_ = 0.5f * (ema_gain_ + wm.analog_gain);
        ema_isp_gain_ = 0.5f * (ema_isp_gain_ + wm.isp_digital_gain);
        if (wm.awb_valid) {
            for (int i = 0; i < 4; ++i) {
                ema_awb_[i] = 0.5f * (ema_awb_[i] + wm.awb_gains[i]);
            }
        }
    }

    stats_.target_exp_ns = ema_exp_ns_;
    stats_.target_gain = ema_gain_;

    const bool want_awb = (mode == domain::ThreeASyncMode::MASTER_SLAVE_ALL) && wm.awb_valid;
    const uint64_t now_us = SteadyNowUs();
    if (hw_locked_ && last_apply_ts_us_ > 0 && (now_us - last_apply_ts_us_) < kMinApplyIntervalUs) {
        ++stats_.skipped_deadband;
        return CAM_RESULT_SUCCESS;
    }

    bool need_update = !hw_locked_ || (last_applied_.manual_awb != want_awb);

    if (!need_update) {
        const uint64_t exp_diff = (ema_exp_ns_ > last_applied_.exposure_ns)
                                      ? (ema_exp_ns_ - last_applied_.exposure_ns)
                                      : (last_applied_.exposure_ns - ema_exp_ns_);
        const double exp_rel = (last_applied_.exposure_ns > 0)
                                   ? (static_cast<double>(exp_diff) /
                                      static_cast<double>(last_applied_.exposure_ns))
                                   : 1.0;
        if (exp_diff > kExpDeadbandNs && exp_rel > kExpDeadbandRel) {
            need_update = true;
        }
        if (std::fabs(ema_gain_ - last_applied_.analog_gain) > kGainDeadband) {
            need_update = true;
        }
        if (want_awb) {
            for (int i = 0; i < 4; ++i) {
                if (std::fabs(ema_awb_[i] - last_applied_.awb_gains[i]) > kAwbDeadband) {
                    need_update = true;
                    break;
                }
            }
        }
    }

    // Re-assert if Slave has drifted out of convergence (e.g. after sensor reopen)
    if (!converged) {
        ++unconverged_frames_;
        if (unconverged_frames_ >= 15) {
            need_update = true;
            unconverged_frames_ = 0;
        }
    } else {
        unconverged_frames_ = 0;
    }

    if (!need_update) {
        ++stats_.skipped_deadband;
        return CAM_RESULT_SUCCESS;
    }

    out_decision.should_apply_hw = true;
    out_decision.target_ctrl.manual_ae = true;
    out_decision.target_ctrl.manual_awb = want_awb;
    out_decision.target_ctrl.exposure_ns = ema_exp_ns_;
    out_decision.target_ctrl.analog_gain = ema_gain_;
    out_decision.target_ctrl.isp_digital_gain = ema_isp_gain_;
    for (int i = 0; i < 4; ++i) {
        out_decision.target_ctrl.awb_gains[i] = ema_awb_[i];
    }
    out_decision.target_ctrl.seq_id = ++ctrl_seq_;
    return CAM_RESULT_SUCCESS;
}

CamResult ThreeASyncController::ApplySlaveControl(const ThreeASyncDecision& decision) {
    if (!decision.should_apply_hw) {
        return CAM_RESULT_SUCCESS;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_3A, "3ASyncSlave::ApplyHW");
    if (!slave_source_ || !slave_source_->Supports3AControl()) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }

    const uint64_t t0 = SteadyNowUs();
    CamResult res = slave_source_->Apply3AControl(decision.target_ctrl);
    const uint64_t apply_us = SteadyNowUs() - t0;

    if (CAM_SUCCEEDED(res)) {
        std::lock_guard<std::mutex> lock(mtx_);
        hw_locked_ = decision.target_ctrl.manual_ae;
        last_applied_ = decision.target_ctrl;
        last_apply_ts_us_ = SteadyNowUs();
        ++stats_.sync_updates;
        stats_.last_apply_us = apply_us;

        UMD_LOG(UMD_LOG_3A_SYNC,
                "Applied Slave 3A #%llu (%s): exp=%.2fms gain=%.2fx isp=%.2fx awb=(%.2f,%.2f,%.2f,%.2f) | pre_delta=(exp=%lldus gain=%.2f) apply=%.2fms",
                static_cast<unsigned long long>(decision.target_ctrl.seq_id),
                decision.target_ctrl.manual_ae ? (decision.target_ctrl.manual_awb ? "LOCK_AE+AWB" : "LOCK_AE") : "UNLOCK_AUTO",
                static_cast<double>(decision.target_ctrl.exposure_ns) / 1e6,
                decision.target_ctrl.analog_gain,
                decision.target_ctrl.isp_digital_gain,
                decision.target_ctrl.awb_gains[0], decision.target_ctrl.awb_gains[1],
                decision.target_ctrl.awb_gains[2], decision.target_ctrl.awb_gains[3],
                static_cast<long long>(decision.exp_delta_us),
                decision.gain_delta,
                static_cast<double>(apply_us) / 1000.0);
    }
    return res;
}

domain::ThreeASyncStats ThreeASyncController::GetStats() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return stats_;
}

}  // namespace cam::application
