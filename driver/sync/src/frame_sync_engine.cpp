#include "cam_kmd_sync/frame_sync_engine.hpp"
#include "cam_core/thread_affinity.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>

#include "cam_logger.hpp"

namespace cam::kmd_sync {

namespace {
uint64_t ComputeWarmupStallThresholdUs(uint32_t override_ms) noexcept {
    if (override_ms > 0U) {
        return std::max<uint64_t>(15000ULL, static_cast<uint64_t>(override_ms) * 400ULL);
    }
    // Production (60fps, 200ms acquireFrame timeout for seq>=1): requires >=2 consecutive
    // timeouts AND >=380ms (>=400ms wall silence, ~24 missed frames) before reopening.
    return 380000ULL;
}
}  // namespace

FrameSyncEngine::FrameSyncEngine(
    std::shared_ptr<ports::ICameraSource> wide_source,
    std::shared_ptr<ports::ICameraSource> tele_source,
    FrameSyncConfig cfg)
    : wide_source_(std::move(wide_source)),
      tele_source_(std::move(tele_source)),
      cfg_(cfg),
      buf_pool_(std::make_shared<core::ByteBufferPool>(12)),
      wide_q_diag_("FrameSync_WideQ", (cfg.queue_depth > 0 ? (cfg.queue_depth > 8 ? 8 : cfg.queue_depth) : 4), false),
      tele_q_diag_("FrameSync_TeleQ", (cfg.queue_depth > 0 ? (cfg.queue_depth > 8 ? 8 : cfg.queue_depth) : 4), false),
      ready_q_diag_("FrameSync_ReadyQ", (cfg.queue_depth > 0 ? (cfg.queue_depth > 8 ? 8 : cfg.queue_depth) : 4), false),
      obj_pool_(std::make_shared<ObjectPool>()) {
    if (cfg_.queue_depth == 0U) cfg_.queue_depth = 4U;
    if (cfg_.queue_depth > 8U) cfg_.queue_depth = 8U;
}

FrameSyncEngine::~FrameSyncEngine() {
    (void)Stop();
}

uint64_t FrameSyncEngine::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

CamResult FrameSyncEngine::Configure(const domain::CameraProfile& wide_profile,
                                     const domain::CameraProfile& tele_profile) {
    if (!wide_source_ || !tele_source_) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    wide_profile_ = wide_profile;
    tele_profile_ = tele_profile;
    const int base_fps = (wide_profile_.fps > 0) ? wide_profile_.fps : 60;
    effective_period_us_.store(1000000ULL / static_cast<uint64_t>(base_fps),
                               std::memory_order_relaxed);
    const bool need_cpu_pool =
        (wide_source_ && !wide_source_->SupportsZeroCopy()) ||
        (tele_source_ && !tele_source_->SupportsZeroCopy());
    if (need_cpu_pool && buf_pool_ && wide_profile_.width > 0 && wide_profile_.height > 0) {
        const size_t nv12_bytes = static_cast<size_t>(wide_profile_.width) *
                                  static_cast<size_t>(wide_profile_.height) * 3U / 2U;
        buf_pool_->Prewarm(6, nv12_bytes);
    }
    return CAM_RESULT_SUCCESS;
}

FrameSyncEngine::FramePtr FrameSyncEngine::AcquirePooledFrameBuffer(bool use_cpu_pool) {
    auto pool = buf_pool_;
    auto opool = obj_pool_;
    const size_t expected = (use_cpu_pool && wide_profile_.width > 0 && wide_profile_.height > 0)
                                ? (static_cast<size_t>(wide_profile_.width) *
                                   static_cast<size_t>(wide_profile_.height) * 3U / 2U)
                                : 0U;
    domain::FrameBuffer* raw = nullptr;
    if (opool) {
        std::lock_guard<std::mutex> lock(opool->mtx);
        if (!opool->fb_free.empty()) {
            raw = opool->fb_free.back();
            opool->fb_free.pop_back();
            ++opool->hits;
        } else {
            ++opool->misses;
        }
    }
    if (!raw) {
        raw = new domain::FrameBuffer();
    } else {
        raw->valid = false;
        raw->ext_y_ptr = nullptr;
        raw->ext_uv_ptr = nullptr;
        raw->ext_v_ptr = nullptr;
        raw->v_stride = 0;
        raw->dmabuf_fd = -1;
        raw->native_owner.reset();
        raw->data.clear();
    }
    if (pool && expected > 0) {
        raw->data = pool->Acquire(expected);
    }
    return std::shared_ptr<domain::FrameBuffer>(
        raw, [pool, opool](domain::FrameBuffer* fb) {
            if (!fb) return;
            fb->native_owner.reset();  // NEVER retain DMA-BUF ring slot inside object pool!
            fb->ext_y_ptr = nullptr;
            fb->ext_uv_ptr = nullptr;
            fb->ext_v_ptr = nullptr;
            fb->dmabuf_fd = -1;
            fb->valid = false;
            if (pool && fb->data.capacity() > 0) {
                pool->Release(std::move(fb->data));
            }
            if (opool) {
                std::lock_guard<std::mutex> lock(opool->mtx);
                if (opool->fb_free.size() < ObjectPool::kMaxPooled) {
                    opool->fb_free.push_back(fb);
                    ++opool->returns;
                    return;
                }
            }
            delete fb;
        });
}

std::shared_ptr<domain::SyncedDualFrame> FrameSyncEngine::AllocatePooledSyncedFrame() {
    auto pool = buf_pool_;
    auto opool = obj_pool_;
    domain::SyncedDualFrame* raw = nullptr;
    if (opool) {
        std::lock_guard<std::mutex> lock(opool->mtx);
        if (!opool->sf_free.empty()) {
            raw = opool->sf_free.back();
            opool->sf_free.pop_back();
            ++opool->hits;
        } else {
            ++opool->misses;
        }
    }
    if (!raw) {
        raw = new domain::SyncedDualFrame();
    } else {
        raw->request_id = 0;
        raw->wide = domain::FrameBuffer{};
        raw->tele = domain::FrameBuffer{};
        raw->phase_delta_us = 0;
        raw->degraded = false;
        raw->scene_decision = domain::SceneDecision::NORMAL;
        raw->glare_overlay = false;
        raw->glare_rois.clear();
        raw->light_rois.clear();
    }
    return std::shared_ptr<domain::SyncedDualFrame>(
        raw, [pool, opool](domain::SyncedDualFrame* sf) {
            if (!sf) return;
            sf->wide.native_owner.reset();
            sf->tele.native_owner.reset();
            sf->wide.ext_y_ptr = nullptr;
            sf->wide.ext_uv_ptr = nullptr;
            sf->wide.ext_v_ptr = nullptr;
            sf->tele.ext_y_ptr = nullptr;
            sf->tele.ext_uv_ptr = nullptr;
            sf->tele.ext_v_ptr = nullptr;
            sf->wide.valid = false;
            sf->tele.valid = false;
            sf->glare_rois.clear();
            sf->light_rois.clear();
            if (pool) {
                if (sf->wide.data.capacity() > 0) pool->Release(std::move(sf->wide.data));
                if (sf->tele.data.capacity() > 0) pool->Release(std::move(sf->tele.data));
            }
            if (opool) {
                std::lock_guard<std::mutex> lock(opool->mtx);
                if (opool->sf_free.size() < ObjectPool::kMaxPooled) {
                    opool->sf_free.push_back(sf);
                    ++opool->returns;
                    return;
                }
            }
            delete sf;
        });
}

core::ByteBufferPool::Stats FrameSyncEngine::GetBufferPoolStats() const {
    auto st = buf_pool_ ? buf_pool_->GetStats() : core::ByteBufferPool::Stats{};
    if (obj_pool_) {
        std::lock_guard<std::mutex> lock(obj_pool_->mtx);
        st.pooled_now += obj_pool_->fb_free.size() + obj_pool_->sf_free.size();
        st.max_buffers += ObjectPool::kMaxPooled * 2U;
        st.hits += obj_pool_->hits;
        st.misses += obj_pool_->misses;
        st.returns += obj_pool_->returns;
    }
    return st;
}

FrameSyncEngine::WarmupPolicy FrameSyncEngine::ComputeWarmupPolicy(bool is_wide,
                                                                   bool from_standby) noexcept {
    if (from_standby) {
        // Warm stopRepeat Standby resume + Shadow 3A pre-seed: CaptureSession & ISP stay warm,
        // so IMX219 I2C N+2 exposure/gain lands within 2..3 frames (~33-50ms @ 60fps).
        return is_wide ? WarmupPolicy{3ULL, 2, 10ULL} : WarmupPolicy{2ULL, 1, 8ULL};
    }
    // Cold first-time CaptureSession Open with Shadow 3A pre-seed: flush initial boot frames
    // while keeping >=4 frames on TELE so 2-frame mid-warmup wedges are still detected reliably.
    return is_wide ? WarmupPolicy{6ULL, 3, 30ULL} : WarmupPolicy{4ULL, 2, 18ULL};
}

bool FrameSyncEngine::IsSensorInStandby(bool is_wide) const noexcept {
    const auto& src = is_wide ? wide_source_ : tele_source_;
    if (!src) return false;
    const auto* sc = dynamic_cast<const core::IStandbyControl*>(src.get());
    return sc != nullptr && sc->IsStandby();
}

void FrameSyncEngine::StartSensorThread(bool is_wide, bool wait_warmup) {
    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& woke_from_standby = is_wide ? wide_woke_from_standby_ : tele_woke_from_standby_;
    auto& warmed = is_wide ? wide_warmed_ : tele_warmed_;
    auto& warmup_timed_out = is_wide ? wide_warmup_timed_out_ : tele_warmup_timed_out_;
    auto& warmup_stalled = is_wide ? wide_warmup_stalled_ : tele_warmup_stalled_;
    auto& rx_frames = is_wide ? wide_rx_frames_ : tele_rx_frames_;
    auto& last_rx_us = is_wide ? wide_last_rx_us_ : tele_last_rx_us_;
    auto& consec_timeouts = is_wide ? wide_consec_timeouts_ : tele_consec_timeouts_;
    auto& io_failed = is_wide ? wide_io_failed_ : tele_io_failed_;
    auto& th = is_wide ? wide_thread_ : tele_thread_;
    auto& src = is_wide ? wide_source_ : tele_source_;
    auto& prof = is_wide ? wide_profile_ : tele_profile_;

    if (running.load()) return;

    const int max_attempts = wait_warmup ? 2 : 1;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        {
            std::lock_guard<std::mutex> lock(sync_mtx_);
            if (is_wide) {
                wide_q_.clear();
                last_wide_eof_us_ = 0ULL;
            } else {
                tele_q_.clear();
                last_tele_eof_us_ = 0ULL;
            }
            sub_period_jitter_streak_ = 0U;
            mild_jitter_streak_ = 0U;
        }

        warmup_timed_out.store(false, std::memory_order_relaxed);
        warmup_stalled.store(false, std::memory_order_relaxed);
        rx_frames.store(0ULL, std::memory_order_relaxed);
        last_rx_us.store(0ULL, std::memory_order_relaxed);
        consec_timeouts.store(0U, std::memory_order_relaxed);
        io_failed.store(false, std::memory_order_relaxed);
        const auto* standby_ctrl = dynamic_cast<const core::IStandbyControl*>(src.get());
        const bool from_standby = (standby_ctrl != nullptr && standby_ctrl->IsStandby());
        woke_from_standby.store(from_standby, std::memory_order_relaxed);
        CamResult open_res = src->Open(prof);
        if (CAM_FAILED(open_res)) {
            woke_from_standby.store(false, std::memory_order_relaxed);
            UMD_LOG_ERR(UMD_LOG_POWER, open_res, "failed to power on %s (sensor-id=%d, attempt=%d/%d)",
                        is_wide ? "WIDE" : "TELE", prof.sensor_id, attempt + 1, max_attempts);
            if (attempt + 1 < max_attempts && !cancel_warmup_.load(std::memory_order_relaxed)) {
                const uint32_t ov = warmup_timeout_override_ms_.load(std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::milliseconds(ov > 0U ? 5U : 80U));
                continue;
            }
            return;
        }
        const auto active_prof = src->GetActiveProfile();
        const int eff_fps = (active_prof.fps > 0) ? active_prof.fps : prof.fps;
        if (eff_fps > 0) {
            effective_period_us_.store(1000000ULL / static_cast<uint64_t>(eff_fps),
                                       std::memory_order_relaxed);
        }
        UMD_LOG(UMD_LOG_POWER, "sensor %s POWER ON (%dx%d@%dfps eff=%dfps fmt=%s, warmup_gate=%d, standby_resume=%d)",
                is_wide ? "WIDE" : "TELE", prof.width, prof.height, prof.fps, eff_fps,
                domain::PixelFormatToStr(active_prof.width > 0 ? active_prof.pixel_format : prof.pixel_format),
                wait_warmup ? 1 : 0, from_standby ? 1 : 0);

        warmed.store(!wait_warmup, std::memory_order_relaxed);
        running.store(true);
        th = std::thread(&FrameSyncEngine::ProducerLoop, this, is_wide);

        if (!wait_warmup) {
            return;
        }

        // Wait for newly woken sensor to flush cold dark boot frames & settle AE in background
        // BEFORE exposing it to DUAL_SYNC preview (eliminates single->dual flicker!)
        std::unique_lock<std::mutex> wl(warmup_mtx_);
        const uint64_t period_us = effective_period_us_.load(std::memory_order_relaxed);
        const uint32_t override_ms = warmup_timeout_override_ms_.load(std::memory_order_relaxed);
        const uint32_t warmup_timeout_ms =
            (override_ms > 0U)
                ? override_ms
                : std::max<uint32_t>(1300U, static_cast<uint32_t>((period_us * 60ULL) / 1000ULL));
        const bool can_reopen = (attempt + 1 < max_attempts);
        const bool woke = warmup_cv_.wait_for(
            wl, std::chrono::milliseconds(warmup_timeout_ms),
            [&]() {
                return warmed.load(std::memory_order_relaxed) ||
                       io_failed.load(std::memory_order_relaxed) ||
                       (can_reopen && warmup_stalled.load(std::memory_order_relaxed)) ||
                       cancel_warmup_.load(std::memory_order_relaxed) ||
                       !running.load();
            });
        const bool canceled = cancel_warmup_.load(std::memory_order_relaxed);
        const bool converged = woke && warmed.load(std::memory_order_relaxed);
        const bool stream_io_err = io_failed.load(std::memory_order_relaxed);
        const uint64_t got_frames = rx_frames.load(std::memory_order_relaxed);
        const uint64_t last_rx = last_rx_us.load(std::memory_order_relaxed);
        const uint32_t timeouts = consec_timeouts.load(std::memory_order_relaxed);
        const bool stalled_flag = warmup_stalled.load(std::memory_order_relaxed);
        wl.unlock();

        if (converged || canceled) {
            UMD_LOG(UMD_LOG_POWER, "sensor %s warm-up %s",
                    is_wide ? "WIDE" : "TELE",
                    canceled ? "CANCELED" : "CONVERGED");
            return;
        }

        // Bounded 1-shot CaptureSession reopen when nvargus-daemon wedges a newly woken stream
        // with 0 frames, mid-warmup stall (e.g. rx_frames=2 then STATUS_TIMEOUT), or stream IO error.
        const uint64_t now_us = SteadyNowUs();
        const uint64_t stall_threshold_us = ComputeWarmupStallThresholdUs(override_ms);
        const bool stalled_mid_warmup =
            stalled_flag ||
            (got_frames > 0ULL && timeouts >= 2U &&
             (last_rx == 0ULL || (now_us >= last_rx && (now_us - last_rx) >= stall_threshold_us)));
        if (can_reopen && running.load() &&
            (got_frames == 0ULL || stream_io_err || stalled_mid_warmup)) {
            UMD_LOG_WARN(UMD_LOG_POWER,
                         "sensor %s warm-up %s with %llu frames (attempt %d/%d) -> reopening CaptureSession",
                         is_wide ? "WIDE" : "TELE",
                         stream_io_err ? "STREAM_IO_ERROR"
                                       : (stalled_mid_warmup ? "MID_WARMUP_STALL" : "TIMEOUT"),
                         static_cast<unsigned long long>(got_frames),
                         attempt + 1, max_attempts);
            StopSensorThread(is_wide, true);
            if (!cancel_warmup_.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> rl(warmup_mtx_);
                warmup_cv_.wait_for(
                    rl, std::chrono::milliseconds(override_ms > 0U ? 5U : 80U),
                    [&]() { return cancel_warmup_.load(std::memory_order_relaxed); });
            }
            if (cancel_warmup_.load(std::memory_order_relaxed)) {
                UMD_LOG(UMD_LOG_POWER, "sensor %s warm-up CANCELED", is_wide ? "WIDE" : "TELE");
                return;
            }
            continue;
        }

        if (running.load()) {
            // Arm single-cam passthrough fallback so active primary keeps 60fps flowing
            // with ZERO DEADLINE_EXCEEDED drops until this sensor's first frame arrives!
            warmup_timed_out.store(true, std::memory_order_relaxed);
        }
        UMD_LOG(UMD_LOG_POWER, "sensor %s warm-up TIMEOUT_CONTINUE (rx_frames=%llu)",
                is_wide ? "WIDE" : "TELE",
                static_cast<unsigned long long>(got_frames));
        return;
    }
}

void FrameSyncEngine::StopSensorThread(bool is_wide, bool hard_close) {
    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& woke_from_standby = is_wide ? wide_woke_from_standby_ : tele_woke_from_standby_;
    auto& warmed = is_wide ? wide_warmed_ : tele_warmed_;
    auto& warmup_timed_out = is_wide ? wide_warmup_timed_out_ : tele_warmup_timed_out_;
    auto& warmup_stalled = is_wide ? wide_warmup_stalled_ : tele_warmup_stalled_;
    auto& rx_frames = is_wide ? wide_rx_frames_ : tele_rx_frames_;
    auto& last_rx_us = is_wide ? wide_last_rx_us_ : tele_last_rx_us_;
    auto& consec_timeouts = is_wide ? wide_consec_timeouts_ : tele_consec_timeouts_;
    auto& io_failed = is_wide ? wide_io_failed_ : tele_io_failed_;
    auto& th = is_wide ? wide_thread_ : tele_thread_;
    auto& src = is_wide ? wide_source_ : tele_source_;

    const bool was_running = running.exchange(false);
    if (!was_running) {
        if (hard_close && src) {
            if (auto* standby = dynamic_cast<core::IStandbyControl*>(src.get());
                standby && standby->IsStandby()) {
                (void)src->Close();
                woke_from_standby.store(false, std::memory_order_relaxed);
                UMD_LOG(UMD_LOG_POWER, "sensor %s HARD CLOSE from standby", is_wide ? "WIDE" : "TELE");
            }
        }
        return;
    }
    warmup_cv_.notify_all();
    if (th.joinable()) {
        th.join();
    }
    warmed.store(false, std::memory_order_relaxed);
    woke_from_standby.store(false, std::memory_order_relaxed);
    warmup_timed_out.store(false, std::memory_order_relaxed);
    warmup_stalled.store(false, std::memory_order_relaxed);
    rx_frames.store(0ULL, std::memory_order_relaxed);
    last_rx_us.store(0ULL, std::memory_order_relaxed);
    consec_timeouts.store(0U, std::memory_order_relaxed);
    io_failed.store(false, std::memory_order_relaxed);

    bool entered_standby = false;
    if (!hard_close && src) {
        if (auto* standby = dynamic_cast<core::IStandbyControl*>(src.get())) {
            if (CAM_SUCCEEDED(standby->EnterStandby())) {
                entered_standby = true;
            }
        }
    }
    if (!entered_standby && src) {
        (void)src->Close();
    }
    {
        std::lock_guard<std::mutex> lock(sync_mtx_);
        if (is_wide) {
            wide_q_.clear();
            last_wide_eof_us_ = 0ULL;
            stats_.wide_fps = 0.0;
        } else {
            tele_q_.clear();
            last_tele_eof_us_ = 0ULL;
            stats_.tele_fps = 0.0;
        }
    }
    UMD_LOG(UMD_LOG_POWER, "sensor %s %s",
            is_wide ? "WIDE" : "TELE",
            entered_standby ? "STANDBY (stopRepeat 0fps, session warm)" : "POWER OFF (closed)");
}

void FrameSyncEngine::SetWarmupTimeoutMs(uint32_t timeout_ms) noexcept {
    warmup_timeout_override_ms_.store(timeout_ms, std::memory_order_relaxed);
}

void FrameSyncEngine::CancelWarmup() noexcept {
    cancel_warmup_.store(true, std::memory_order_relaxed);
    warmup_cv_.notify_all();
}

bool FrameSyncEngine::IsPowerTransitionActive() const noexcept {
    if (power_transition_active_.load(std::memory_order_relaxed)) {
        return true;
    }
    const uint64_t now_us = SteadyNowUs();
    const uint64_t until = power_transition_until_us_.load(std::memory_order_relaxed);
    if (until > 0ULL && now_us < until) {
        return true;
    }
    const uint64_t grace_until = dual_grace_until_us_.load(std::memory_order_relaxed);
    return (grace_until > 0ULL) && (now_us < grace_until);
}

CamResult FrameSyncEngine::SetPowerMode(domain::SensorPowerMode mode) {
    CAM_TRACE_SCOPE(TRACE_MASK_SYNC, "FrameSyncEngine::SetPowerMode");
    std::lock_guard<std::mutex> lock(lifecycle_mtx_);
    cancel_warmup_.store(false, std::memory_order_relaxed);
    const auto prev = power_mode_.load();
    const bool wide_wedged_now =
        wide_running_.load() && wide_warmup_timed_out_.load(std::memory_order_relaxed) &&
        !wide_warmed_.load(std::memory_order_relaxed);
    const bool tele_wedged_now =
        tele_running_.load() && tele_warmup_timed_out_.load(std::memory_order_relaxed) &&
        !tele_warmed_.load(std::memory_order_relaxed);
    const bool need_wedge_recovery =
        (mode != domain::SensorPowerMode::SINGLE_TELE && wide_wedged_now) ||
        (mode != domain::SensorPowerMode::SINGLE_WIDE && tele_wedged_now);
    if (prev == mode && started_.load() && !need_wedge_recovery) {
        return CAM_RESULT_SUCCESS;
    }
    UMD_LOG(UMD_LOG_POWER, "power mode transition: %s -> %s",
            domain::SensorPowerModeToStr(prev), domain::SensorPowerModeToStr(mode));

    if (!started_.load()) {
        power_mode_.store(mode);
        return CAM_RESULT_SUCCESS;
    }

    struct PowerTransitionGuard {
        std::atomic<bool>& active;
        std::atomic<uint64_t>& until_us;
        PowerTransitionGuard(std::atomic<bool>& a, std::atomic<uint64_t>& u)
            : active(a), until_us(u) {
            active.store(true, std::memory_order_relaxed);
            CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "PowerTransition_Active", 1);
        }
        ~PowerTransitionGuard() {
            // Keep 300ms post-switch settle guard (>150ms dual_grace_until_us_) so VI/Argus
            // phase alignment during rapid SAT zoom switches never hits a 55ms false drop!
            until_us.store(SteadyNowUs() + 300000ULL, std::memory_order_relaxed);
            active.store(false, std::memory_order_relaxed);
            CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "PowerTransition_Active", 0);
        }
    } trans_guard(power_transition_active_, power_transition_until_us_);

    bool need_wide = (mode != domain::SensorPowerMode::SINGLE_TELE);
    bool need_tele = (mode != domain::SensorPowerMode::SINGLE_WIDE);
    // Tear down any previously warm-up-wedged (unconverged) target sensor so StartSensorThread
    // performs a fresh CaptureSession Open + warm-up instead of trusting a zombie thread!
    if (need_wide && wide_wedged_now) {
        UMD_LOG_WARN(UMD_LOG_POWER,
                     "sensor WIDE is warm-up wedged (rx=%llu) on %s -> %s; forcing clean reopen",
                     static_cast<unsigned long long>(wide_rx_frames_.load(std::memory_order_relaxed)),
                     domain::SensorPowerModeToStr(prev), domain::SensorPowerModeToStr(mode));
        StopSensorThread(true, true);
    }
    if (need_tele && tele_wedged_now) {
        UMD_LOG_WARN(UMD_LOG_POWER,
                     "sensor TELE is warm-up wedged (rx=%llu) on %s -> %s; forcing clean reopen",
                     static_cast<unsigned long long>(tele_rx_frames_.load(std::memory_order_relaxed)),
                     domain::SensorPowerModeToStr(prev), domain::SensorPowerModeToStr(mode));
        StopSensorThread(false, true);
    }
    const bool waking_wide = need_wide && !wide_running_.load();
    const bool waking_tele = need_tele && !tele_running_.load();
    // Gate warm-up when waking a cold sensor on hardware supporting real AE/exposure metadata
    const bool hw_warmup_wide = waking_wide && wide_source_ && wide_source_->SupportsZeroCopy();
    const bool hw_warmup_tele = waking_tele && tele_source_ && tele_source_->SupportsZeroCopy();

    // 1. Expose WARMUP_* state while waking standby sensor so active camera keeps 60fps
    //    pass-through with ZERO queue flush and ZERO frame drops!
    if (waking_tele && wide_running_.load() && !waking_wide) {
        power_mode_.store(domain::SensorPowerMode::WARMUP_TELE);
    } else if (waking_wide && tele_running_.load() && !waking_tele) {
        power_mode_.store(domain::SensorPowerMode::WARMUP_WIDE);
    }

    if (waking_wide) StartSensorThread(true, hw_warmup_wide);
    if (waking_tele) StartSensorThread(false, hw_warmup_tele);

    // If caller canceled warm-up mid-flight, cleanly tear down waking sensor & preserve prev mode
    if (cancel_warmup_.load(std::memory_order_relaxed)) {
        if (waking_wide) StopSensorThread(true);
        if (waking_tele) StopSensorThread(false);
        power_mode_.store(prev);
        ready_cv_.notify_all();
        return CAM_RESULT_E_NOT_READY;
    }

    // Graceful single-sensor fault tolerance: NEVER power off the only healthy active sensor
    // when the target sensor failed to power on OR timed out in warm-up without converging!
    const bool wide_healthy =
        wide_running_.load() &&
        !(wide_warmup_timed_out_.load(std::memory_order_relaxed) &&
          !wide_warmed_.load(std::memory_order_relaxed));
    const bool tele_healthy =
        tele_running_.load() &&
        !(tele_warmup_timed_out_.load(std::memory_order_relaxed) &&
          !tele_warmed_.load(std::memory_order_relaxed));

    domain::SensorPowerMode effective_mode = mode;
    bool degraded_fallback = false;
    if (effective_mode == domain::SensorPowerMode::SINGLE_TELE &&
        !tele_healthy && wide_healthy) {
        UMD_LOG_WARN(UMD_LOG_POWER,
                     "TELE unavailable/0-frame on SINGLE_TELE request (running=%d timedOut=%d rx=%llu); keeping WIDE active (graceful fallback)",
                     tele_running_.load() ? 1 : 0,
                     tele_warmup_timed_out_.load(std::memory_order_relaxed) ? 1 : 0,
                     static_cast<unsigned long long>(tele_rx_frames_.load(std::memory_order_relaxed)));
        effective_mode = domain::SensorPowerMode::SINGLE_WIDE;
        need_wide = true;
        need_tele = false;
        degraded_fallback = true;
    } else if (effective_mode == domain::SensorPowerMode::SINGLE_WIDE &&
               !wide_healthy && tele_healthy) {
        UMD_LOG_WARN(UMD_LOG_POWER,
                     "WIDE unavailable/0-frame on SINGLE_WIDE request (running=%d timedOut=%d rx=%llu); keeping TELE active (graceful fallback)",
                     wide_running_.load() ? 1 : 0,
                     wide_warmup_timed_out_.load(std::memory_order_relaxed) ? 1 : 0,
                     static_cast<unsigned long long>(wide_rx_frames_.load(std::memory_order_relaxed)));
        effective_mode = domain::SensorPowerMode::SINGLE_TELE;
        need_tele = true;
        need_wide = false;
        degraded_fallback = true;
    }

    // 2. Atomically switch active power_mode_ WITHOUT dropping active frames!
    //    When upgrading SINGLE -> DUAL_SYNC, flush any pre-warmup active frame straight to ready_q_
    //    so a 16ms-older pre-warmup Wide/Tele frame never collides with the newly woken partner.
    std::vector<std::pair<CamResult, std::shared_ptr<domain::SyncedDualFrame>>> pre_handoff;
    {
        std::lock_guard<std::mutex> ql(sync_mtx_);
        if (effective_mode == domain::SensorPowerMode::DUAL_SYNC && (waking_wide || waking_tele)) {
            if (waking_tele) {
                while (!wide_q_.empty()) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = domain::SensorPowerMode::WARMUP_TELE;
                    out->wide = std::move(*wide_q_.front());
                    wide_q_.pop_front();
                    stats_.wide_meta = out->wide.meta;
                    out->stats = stats_;
                    pre_handoff.emplace_back(CAM_RESULT_SUCCESS, std::move(out));
                }
            }
            if (waking_wide) {
                while (!tele_q_.empty()) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = domain::SensorPowerMode::WARMUP_WIDE;
                    out->tele = std::move(*tele_q_.front());
                    tele_q_.pop_front();
                    stats_.tele_meta = out->tele.meta;
                    out->stats = stats_;
                    pre_handoff.emplace_back(CAM_RESULT_SUCCESS, std::move(out));
                }
            }
            const uint64_t grace_us = std::max<uint64_t>(
                150000ULL, effective_period_us_.load(std::memory_order_relaxed) * 9ULL);
            dual_grace_until_us_.store(SteadyNowUs() + grace_us, std::memory_order_relaxed);
        } else {
            dual_grace_until_us_.store(0ULL, std::memory_order_relaxed);
        }
        if (!need_wide) wide_q_.clear();
        if (!need_tele) tele_q_.clear();
        power_mode_.store(effective_mode);
    }
    if (!pre_handoff.empty()) {
        std::lock_guard<std::mutex> rl(ready_mtx_);
        for (auto& item : pre_handoff) {
            if (ready_q_.size() >= cfg_.queue_depth) ready_q_.pop_front();
            ready_q_.push_back(std::move(item));
        }
        ready_cv_.notify_one();
    }

    // 3. Stop unneeded sensor(s) AFTER mode switched so preview never hits NO SIGNAL!
    if (!need_wide) StopSensorThread(true);
    if (!need_tele) StopSensorThread(false);

    ready_cv_.notify_all();

    if (need_wide && !wide_running_.load() && need_tele && !tele_running_.load()) {
        return CAM_RESULT_E_FAILED;
    }
    if (degraded_fallback || (need_wide && !wide_running_.load()) || (need_tele && !tele_running_.load())) {
        return CAM_RESULT_E_DEGRADED;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult FrameSyncEngine::Start() {
    std::lock_guard<std::mutex> lock(lifecycle_mtx_);
    if (started_.exchange(true)) {
        return CAM_RESULT_SUCCESS;
    }
    {
        std::lock_guard<std::mutex> rl(ready_mtx_);
        ready_q_.clear();
    }
    const auto mode = power_mode_.load();
    const bool need_wide = (mode != domain::SensorPowerMode::SINGLE_TELE);
    const bool need_tele = (mode != domain::SensorPowerMode::SINGLE_WIDE);

    if (need_wide) StartSensorThread(true);
    if (need_tele) StartSensorThread(false);

    // Hardware cold-boot grace window (~350ms for Argus first frame delivery) so boot-up
    // never triggers false CRM frame-drop alerts before Frame #1 arrives.
    if ((need_wide && wide_source_ && wide_source_->SupportsZeroCopy()) ||
        (need_tele && tele_source_ && tele_source_->SupportsZeroCopy())) {
        power_transition_until_us_.store(SteadyNowUs() + 450000ULL, std::memory_order_relaxed);
    }

    if (need_wide && !wide_running_.load() && need_tele && !tele_running_.load()) {
        started_.store(false);
        return CAM_RESULT_E_FAILED;
    }
    if ((need_wide && !wide_running_.load()) || (need_tele && !tele_running_.load())) {
        return CAM_RESULT_E_DEGRADED;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult FrameSyncEngine::Stop() {
    std::lock_guard<std::mutex> lock(lifecycle_mtx_);
    if (!started_.exchange(false)) {
        return CAM_RESULT_SUCCESS;
    }
    ready_cv_.notify_all();
    StopSensorThread(true, true);
    StopSensorThread(false, true);
    return CAM_RESULT_SUCCESS;
}

void FrameSyncEngine::ProducerLoop(bool is_wide) {
    (void)::pthread_setname_np(::pthread_self(),
                               is_wide ? "CAM0_Wide_KMD" : "CAM1_Tele_KMD");
    // Isolate CAM0 & CAM1 capture threads on distinct CPU cores (core 2 vs core 3)
    // to prevent dual-camera scheduler collisions when 60fps streams run concurrently.
    const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu >= 4) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(is_wide ? 2 : 3, &cpuset);
        (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
    }
    // Elevate 60fps KMD sensor capture threads above SCHED_OTHER CPU stress (graceful nice fallback)
    (void)core::ElevateCurrentThreadPriority(is_wide ? "CAM0_Wide_KMD" : "CAM1_Tele_KMD", core::kKmdCaptureFifoPrio, -20);

    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& woke_from_standby = is_wide ? wide_woke_from_standby_ : tele_woke_from_standby_;
    auto& warmed = is_wide ? wide_warmed_ : tele_warmed_;
    auto& warmup_timed_out = is_wide ? wide_warmup_timed_out_ : tele_warmup_timed_out_;
    auto& warmup_stalled = is_wide ? wide_warmup_stalled_ : tele_warmup_stalled_;
    auto& rx_frames = is_wide ? wide_rx_frames_ : tele_rx_frames_;
    auto& last_rx_us = is_wide ? wide_last_rx_us_ : tele_last_rx_us_;
    auto& consec_timeouts = is_wide ? wide_consec_timeouts_ : tele_consec_timeouts_;
    auto& io_failed = is_wide ? wide_io_failed_ : tele_io_failed_;
    auto& src = is_wide ? wide_source_ : tele_source_;

    uint64_t log_frames = 0;
    uint64_t boot_frames = 0;
    uint64_t prev_exp_ns = 0;
    float prev_gain = 0.0f;
    int stable_ae_streak = 0;
    uint64_t win_start = SteadyNowUs();
    constexpr size_t kFpsRingCap = 64U;
    std::array<uint64_t, kFpsRingCap> ts_ring{};
    size_t ts_head = 0U;
    size_t ts_count = 0U;
    uint64_t last_fps_publish_us = 0ULL;

    const bool use_cpu_pool = !(src && src->SupportsZeroCopy());
    while (running.load(std::memory_order_relaxed)) {
        auto fb = AcquirePooledFrameBuffer(use_cpu_pool);
        CamResult res = src->ReadFrame(*fb);
        if (CAM_FAILED(res)) {
            if (res == CAM_RESULT_E_IO) {
                {
                    std::lock_guard<std::mutex> wl(warmup_mtx_);
                    io_failed.store(true, std::memory_order_relaxed);
                }
                warmup_cv_.notify_all();
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            } else if (res == CAM_RESULT_E_TIMEOUT && !warmed.load(std::memory_order_relaxed)) {
                const uint32_t n_to = consec_timeouts.fetch_add(1U, std::memory_order_relaxed) + 1U;
                const uint64_t got = rx_frames.load(std::memory_order_relaxed);
                const uint64_t last_rx = last_rx_us.load(std::memory_order_relaxed);
                const uint64_t now = SteadyNowUs();
                const uint32_t ov = warmup_timeout_override_ms_.load(std::memory_order_relaxed);
                const uint64_t stall_us = ComputeWarmupStallThresholdUs(ov);
                if (got > 0ULL && n_to >= 2U && last_rx > 0ULL &&
                    now >= last_rx && (now - last_rx) >= stall_us) {
                    bool notify = false;
                    {
                        std::lock_guard<std::mutex> wl(warmup_mtx_);
                        if (!warmup_stalled.exchange(true, std::memory_order_relaxed)) {
                            notify = true;
                        }
                    }
                    if (notify) {
                        warmup_cv_.notify_all();
                    }
                    // Yield briefly so StartSensorThread can tear down this stalled attempt
                    // before entering another blocking 200ms acquireFrame() call.
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            continue;
        }
        rx_frames.fetch_add(1ULL, std::memory_order_relaxed);
        last_rx_us.store(SteadyNowUs(), std::memory_order_relaxed);
        consec_timeouts.store(0U, std::memory_order_relaxed);
        warmup_stalled.store(false, std::memory_order_relaxed);
        io_failed.store(false, std::memory_order_relaxed);

        // Background warm-up gate: discard minimal boot/resume frames until sensor AE settles
        if (!warmed.load(std::memory_order_relaxed)) {
            ++boot_frames;
            const bool from_standby = woke_from_standby.load(std::memory_order_relaxed);
            const uint64_t cur_exp = fb->meta.exposure_ns;
            const float cur_gain = fb->meta.analog_gain;
            bool ae_steady = false;
            if (prev_exp_ns > 0 && cur_exp > 0) {
                const double exp_rel = std::fabs(static_cast<double>(cur_exp) - static_cast<double>(prev_exp_ns)) /
                                       static_cast<double>(prev_exp_ns);
                const float gain_diff = std::fabs(cur_gain - prev_gain);
                const double rel_thresh = from_standby ? 0.02 : 0.01;
                const float gain_thresh = from_standby ? 0.10f : 0.05f;
                ae_steady = (exp_rel < rel_thresh) && (gain_diff < gain_thresh);
            }
            prev_exp_ns = cur_exp;
            prev_gain = cur_gain;
            stable_ae_streak = ae_steady ? (stable_ae_streak + 1) : 0;

            const WarmupPolicy wp = ComputeWarmupPolicy(is_wide, from_standby);
            if ((boot_frames >= wp.min_frames && stable_ae_streak >= wp.need_streak) ||
                boot_frames >= wp.max_frames) {
                UMD_LOG(UMD_LOG_POWER,
                        "sensor %s warm-up done after %llu frames (standby=%d exp=%.2fms gain=%.2fx streak=%d)",
                        is_wide ? "WIDE" : "TELE",
                        static_cast<unsigned long long>(boot_frames),
                        from_standby ? 1 : 0,
                        static_cast<double>(cur_exp) / 1e6, cur_gain, stable_ae_streak);
                // Reset FPS window on warm-up exit so discarded boot frames never pollute FPS denominator!
                win_start = SteadyNowUs();
                log_frames = 0ULL;
                ts_head = 0U;
                ts_count = 0U;
                last_fps_publish_us = 0ULL;
                {
                    std::lock_guard<std::mutex> wl(warmup_mtx_);
                    warmed.store(true, std::memory_order_relaxed);
                    warmup_timed_out.store(false, std::memory_order_relaxed);
                }
                warmup_cv_.notify_all();
            }
            continue;  // Do NOT push cold unconverged boot frames to FrameSync/Preview!
        }

        // Crisp vertical frame arrival pulse (0 -> seq -> 0) + instant event-driven sync check
        {
            CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE,
                                  is_wide ? "CAM0_Wide_Frame" : "CAM1_Tele_Frame",
                                  fb->seq);
            OnSensorFrame(is_wide, std::move(fb));
        }

        ++log_frames;
        const uint64_t now = SteadyNowUs();
        ts_ring[ts_head] = now;
        ts_head = (ts_head + 1U) % kFpsRingCap;
        if (ts_count < kFpsRingCap) ++ts_count;
        if (ts_count >= 3U && (last_fps_publish_us == 0ULL || (now - last_fps_publish_us) >= 50000ULL)) {
            const double sliding_fps =
                ComputeSlidingProducerFps(ts_ring.data(), kFpsRingCap, ts_head, ts_count, now);
            if (sliding_fps > 0.0) {
                std::lock_guard<std::mutex> lock(sync_mtx_);
                if (is_wide) stats_.wide_fps = sliding_fps;
                else stats_.tele_fps = sliding_fps;
                last_fps_publish_us = now;
            }
        }
        const double sec = static_cast<double>(now - win_start) / 1e6;
        if (sec >= 1.0) {
            const double fps = static_cast<double>(log_frames) / sec;
            UMD_LOG(UMD_LOG_PERF, "%s producer FPS=%.1f",
                    is_wide ? "WIDE" : "TELE", fps);
            log_frames = 0;
            win_start = now;
        }
    }
}

double FrameSyncEngine::ComputeSlidingProducerFps(const uint64_t* ring,
                                                  size_t cap,
                                                  size_t head,
                                                  size_t count,
                                                  uint64_t now_us) noexcept {
    if (!ring || cap < 2U || count < 2U) {
        return 0.0;
    }
    const size_t eff_count = std::min(count, cap);
    const size_t newest_idx = (head + cap - 1U) % cap;
    const uint64_t newest_ts = ring[newest_idx];
    if (now_us > newest_ts && (now_us - newest_ts) > 2000000ULL) {
        return 0.0;
    }

    size_t best_intervals = 0U;
    uint64_t best_span = 0ULL;
    for (size_t k = 1U; k < eff_count; ++k) {
        const size_t idx = (newest_idx + cap - k) % cap;
        const uint64_t ts = ring[idx];
        if (ts > newest_ts) {
            break;
        }
        const uint64_t span = newest_ts - ts;
        if (span > 650000ULL && best_intervals >= 2U) {
            break;
        }
        best_intervals = k;
        best_span = span;
        if (span >= 480000ULL) {
            break;
        }
    }
    if (best_intervals < 2U) {
        return 0.0;
    }

    uint64_t eff_span = best_span;
    if (now_us > newest_ts && (now_us - newest_ts) > 250000ULL) {
        eff_span = best_span + (now_us - newest_ts);
    }
    if (eff_span < 80000ULL) {
        return 0.0;
    }
    return static_cast<double>(best_intervals) * 1e6 / static_cast<double>(eff_span);
}

void FrameSyncEngine::OnSensorFrame(bool is_wide, std::shared_ptr<domain::FrameBuffer> frame) {
    if (!frame) return;
    if (frame->meta.frame_duration_ns >= 8000000ULL &&
        frame->meta.frame_duration_ns <= 500000000ULL) {
        effective_period_us_.store(frame->meta.frame_duration_ns / 1000ULL,
                                   std::memory_order_relaxed);
    }
    auto& warmup_timed_out = is_wide ? wide_warmup_timed_out_ : tele_warmup_timed_out_;
    if (warmup_timed_out.exchange(false, std::memory_order_relaxed)) {
        const uint64_t grace_us = std::max<uint64_t>(
            150000ULL, effective_period_us_.load(std::memory_order_relaxed) * 9ULL);
        dual_grace_until_us_.store(SteadyNowUs() + grace_us, std::memory_order_relaxed);
        UMD_LOG(UMD_LOG_POWER,
                "sensor %s first post-warmup frame arrived after timeout -> entering paired DUAL_SYNC",
                is_wide ? "WIDE" : "TELE");
    }
    size_t q_depth = 0;
    bool q_dropped = false;
    uint64_t q_total_drops = 0ULL;
    const uint64_t frame_eof_us = (frame->eof_ts_us > 0ULL) ? frame->eof_ts_us : SteadyNowUs();
    {
        std::lock_guard<std::mutex> lock(sync_mtx_);
        if (is_wide) last_wide_eof_us_ = frame_eof_us;
        else last_tele_eof_us_ = frame_eof_us;
        auto& q = is_wide ? wide_q_ : tele_q_;
        if (q.size() >= cfg_.queue_depth) {
            q.pop_front();
            q_dropped = true;
            if (is_wide) q_total_drops = ++stats_.wide_queue_drops;
            else q_total_drops = ++stats_.tele_queue_drops;
        }
        q.push_back(std::move(frame));
        q_depth = q.size();
    }
    if (q_dropped && core::IsBufqDiagEnabled()) {
        auto& qd = is_wide ? wide_q_diag_ : tele_q_diag_;
        qd.LogNoBufferDrop(
            is_wide ? "CAM0_Wide_KMD" : "CAM1_Tele_KMD",
            "NO_AVAILABLE_BUFFER",
            (cfg_.queue_depth > q_depth) ? (cfg_.queue_depth - q_depth) : 0U,
            q_depth, q_total_drops);
    }
    CAM_TRACE_COUNTER(TRACE_MASK_SYNC,
                      is_wide ? "Wide_BufQ_Depth" : "Tele_BufQ_Depth",
                      q_depth);

    // Instant non-blocking SOF/EOF sync decision (<20us)!
    EvaluateSyncInstant();
}

void FrameSyncEngine::EvaluateSyncInstant() {
    CAM_TRACE_SCOPE(TRACE_MASK_SYNC, "FrameSync::Evaluate");
    const auto mode = power_mode_.load(std::memory_order_relaxed);
    // Cap pairing window to half frame period (+3.5ms hysteresis, preserving sync_window_ms=12ms
    // at 60fps while expanding automatically for <=40fps modes such as 30/28/21fps) so two
    // free-running sensors always lock onto their nearest neighbor without anti-phase drops.
    const int64_t period_us = static_cast<int64_t>(
        std::max<uint64_t>(8333ULL, effective_period_us_.load(std::memory_order_relaxed)));
    const int64_t half_period_us = period_us / 2LL;
    const int64_t cfg_win_us = static_cast<int64_t>(cfg_.sync_window_ms) * 1000LL;
    const int64_t min_lock_cap_us = std::min<int64_t>(period_us - 1500LL, half_period_us + 3500LL);
    const int64_t eff_cap_us = std::max<int64_t>(cfg_win_us, min_lock_cap_us);
    const int64_t window_us = std::min<int64_t>(eff_cap_us, half_period_us + 3500LL);

    std::vector<std::pair<CamResult, std::shared_ptr<domain::SyncedDualFrame>>> emitted;

    {
        std::lock_guard<std::mutex> lock(sync_mtx_);

        // 1. Single-sensor & WARMUP modes: emit active sensor immediately (ZERO blocking/drops)
        if (mode == domain::SensorPowerMode::SINGLE_WIDE ||
            mode == domain::SensorPowerMode::WARMUP_TELE) {
            if (mode == domain::SensorPowerMode::WARMUP_TELE && tele_q_.size() > 1) {
                // Keep only freshest converged Tele frame ready for instant handoff
                while (tele_q_.size() > 1) tele_q_.pop_front();
            }
            while (!wide_q_.empty()) {
                auto out = AllocatePooledSyncedFrame();
                out->power_mode = mode;
                out->wide = std::move(*wide_q_.front());
                wide_q_.pop_front();
                stats_.wide_meta = out->wide.meta;
                out->stats = stats_;
                emitted.emplace_back(CAM_RESULT_SUCCESS, std::move(out));
            }
        } else if (mode == domain::SensorPowerMode::SINGLE_TELE ||
                   mode == domain::SensorPowerMode::WARMUP_WIDE) {
            if (mode == domain::SensorPowerMode::WARMUP_WIDE && wide_q_.size() > 1) {
                while (wide_q_.size() > 1) wide_q_.pop_front();
            }
            while (!tele_q_.empty()) {
                auto out = AllocatePooledSyncedFrame();
                out->power_mode = mode;
                out->tele = std::move(*tele_q_.front());
                tele_q_.pop_front();
                stats_.tele_meta = out->tele.meta;
                out->stats = stats_;
                emitted.emplace_back(CAM_RESULT_SUCCESS, std::move(out));
            }
        } else if (!wide_running_.load() || !tele_running_.load()) {
            // Degraded fallback when one sensor failed to open
            while (!wide_q_.empty() || !tele_q_.empty()) {
                auto out = AllocatePooledSyncedFrame();
                out->power_mode = mode;
                out->degraded = true;
                if (!wide_q_.empty()) { out->wide = std::move(*wide_q_.front()); wide_q_.pop_front(); }
                if (!tele_q_.empty()) { out->tele = std::move(*tele_q_.front()); tele_q_.pop_front(); }
                out->stats = stats_;
                emitted.emplace_back(CAM_RESULT_E_DEGRADED, std::move(out));
            }
        } else {
            // 2. Dual-sensor instant SOF/EOF evaluation (ZERO blocking!)
            // 2a. If counterpart hit warm-up TIMEOUT_CONTINUE and has not delivered its first
            //     post-warmup frame yet, emit the active primary immediately as single-cam
            //     degraded fallback so WIDE NEVER stalls for 1.2s of DEADLINE_EXCEEDED drops!
            const bool tele_waiting_first = tele_warmup_timed_out_.load(std::memory_order_relaxed);
            const bool wide_waiting_first = wide_warmup_timed_out_.load(std::memory_order_relaxed);
            if (tele_waiting_first && tele_q_.empty() && !wide_q_.empty()) {
                while (!wide_q_.empty()) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = mode;
                    out->degraded = true;
                    out->wide = std::move(*wide_q_.front());
                    wide_q_.pop_front();
                    stats_.wide_meta = out->wide.meta;
                    out->stats = stats_;
                    emitted.emplace_back(CAM_RESULT_E_DEGRADED, std::move(out));
                }
            } else if (wide_waiting_first && wide_q_.empty() && !tele_q_.empty()) {
                while (!tele_q_.empty()) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = mode;
                    out->degraded = true;
                    out->tele = std::move(*tele_q_.front());
                    tele_q_.pop_front();
                    stats_.tele_meta = out->tele.meta;
                    out->stats = stats_;
                    emitted.emplace_back(CAM_RESULT_E_DEGRADED, std::move(out));
                }
            }

            // During the brief 150ms post-warmup grace window, if the newly woken sensor has not
            // pushed a matching frame yet, pass through the active frame promptly as soon as its
            // age exceeds half_period+2ms (~10ms) OR queue reaches 2 (never wait 33ms & blow CRM!).
            const uint64_t grace_until = dual_grace_until_us_.load(std::memory_order_relaxed);
            const uint64_t now_us = SteadyNowUs();
            const uint64_t grace_wait_us = static_cast<uint64_t>(half_period_us + 2000LL);
            if (grace_until > 0 && now_us < grace_until) {
                if (tele_q_.empty() && !wide_q_.empty() &&
                    (wide_q_.size() >= 2 ||
                     (now_us >= wide_q_.front()->eof_ts_us &&
                      (now_us - wide_q_.front()->eof_ts_us) >= grace_wait_us))) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = mode;
                    out->degraded = true;
                    out->wide = std::move(*wide_q_.front());
                    wide_q_.pop_front();
                    stats_.wide_meta = out->wide.meta;
                    out->stats = stats_;
                    emitted.emplace_back(CAM_RESULT_E_DEGRADED, std::move(out));
                } else if (wide_q_.empty() && !tele_q_.empty() &&
                           (tele_q_.size() >= 2 ||
                            (now_us >= tele_q_.front()->eof_ts_us &&
                             (now_us - tele_q_.front()->eof_ts_us) >= grace_wait_us))) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = mode;
                    out->degraded = true;
                    out->tele = std::move(*tele_q_.front());
                    tele_q_.pop_front();
                    stats_.tele_meta = out->tele.meta;
                    out->stats = stats_;
                    emitted.emplace_back(CAM_RESULT_E_DEGRADED, std::move(out));
                }
            }
            const bool in_grace = (grace_until > 0 && now_us < grace_until);
            // Acquisition vs locked PLL tracking:
            //  - During initial post-warmup acquisition (in_grace), lock tightly within
            //    half_period+0.5ms (8.83ms @ 60fps) so we ALWAYS latch onto the true nearest
            //    neighbor (|dt|<=half_period) instead of an unstable far neighbor.
            //  - Once locked (!in_grace && sync_locked), distinguish:
            //      1) Clean steady match: |delta| <= eff_window_us (12.0ms @ 60fps) -> anchor PLL.
            //      2) Sub-period jitter (12..15.67ms @ 60fps, <1 frame period, q==1 on older side,
            //         no better queued candidate): absorb up to 2 consecutive frames (covers S5 3A
            //         exposure-step SOF shifts like +12.56ms / -13.90ms with ZERO drops!).
            //      3) Single-shot mild arrival/SOF jitter (15.67..22.17ms @ 60fps, <=1.35*period,
            //         q==1/1, streak==0): absorb at most 1 transient frame without shifting PLL
            //         anchor; if a 2nd consecutive frame slips or a newer candidate exists or
            //         |delta| > 22.17ms (true cross-frame >23-25ms), evict stale immediately!
            const int64_t eff_window_us =
                in_grace ? std::min<int64_t>(window_us, half_period_us + 500LL)
                         : std::min<int64_t>(eff_cap_us, half_period_us + 4500LL);
            const int64_t sub_period_cap_us = std::max<int64_t>(eff_window_us, period_us - 1000LL);
            const int64_t mild_jitter_cap_us = std::max<int64_t>(
                sub_period_cap_us,
                std::min<int64_t>((period_us * 135LL) / 100LL, period_us + 5500LL));
            while (!wide_q_.empty() && !tele_q_.empty()) {
                const int64_t w_sof = static_cast<int64_t>(wide_q_.front()->sof_ts_us);
                const int64_t t_sof = static_cast<int64_t>(tele_q_.front()->sof_ts_us);
                const int64_t delta_us = t_sof - w_sof;
                const int64_t abs_delta_us = std::llabs(delta_us);
                const bool wide_is_older = (w_sof < t_sof);
                const auto& older_q = wide_is_older ? wide_q_ : tele_q_;
                const auto& newer_q = wide_is_older ? tele_q_ : wide_q_;

                bool has_better_candidate = false;
                if (older_q.size() >= 2U) {
                    const int64_t next_older_sof = static_cast<int64_t>(older_q[1]->sof_ts_us);
                    const int64_t newer_sof = static_cast<int64_t>(newer_q.front()->sof_ts_us);
                    has_better_candidate = (std::llabs(newer_sof - next_older_sof) < abs_delta_us);
                }

                const bool within_abs = (abs_delta_us <= eff_window_us);
                const bool sub_period_jitter =
                    !in_grace && stats_.sync_locked && !has_better_candidate &&
                    (older_q.size() == 1U) && (abs_delta_us <= sub_period_cap_us) &&
                    (sub_period_jitter_streak_ < 2U);
                const bool mild_single_shot_jitter =
                    !in_grace && stats_.sync_locked && !has_better_candidate &&
                    (older_q.size() == 1U) && (newer_q.size() == 1U) &&
                    (abs_delta_us > sub_period_cap_us) &&
                    (abs_delta_us <= mild_jitter_cap_us) &&
                    (mild_jitter_streak_ == 0U) &&
                    (std::llabs(stats_.last_phase_delta_us) <= eff_window_us);

                if (within_abs || sub_period_jitter || mild_single_shot_jitter) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = mode;
                    out->wide = std::move(*wide_q_.front());
                    out->tele = std::move(*tele_q_.front());
                    wide_q_.pop_front();
                    tele_q_.pop_front();
                    out->phase_delta_us = delta_us;
                    out->degraded = false;
                    // Keep PLL anchor pinned to clean steady-state phase during transient jitter spikes
                    if (within_abs) {
                        stats_.last_phase_delta_us = delta_us;
                        sub_period_jitter_streak_ = 0U;
                        mild_jitter_streak_ = 0U;
                    } else {
                        if (sub_period_jitter) {
                            ++sub_period_jitter_streak_;
                        } else {
                            ++mild_jitter_streak_;
                        }
                        UMD_LOG(UMD_LOG_SYNC,
                                "transient jitter absorb (sof_delta=%+.2fms, prev_dt=%+.2fms, sub=%u mild=%u, cap=%.2fms)",
                                static_cast<double>(delta_us) / 1000.0,
                                static_cast<double>(stats_.last_phase_delta_us) / 1000.0,
                                sub_period_jitter_streak_,
                                mild_jitter_streak_,
                                static_cast<double>(mild_jitter_cap_us) / 1000.0);
                    }
                    stats_.sync_locked = true;
                    stats_.wide_meta = out->wide.meta;
                    stats_.tele_meta = out->tele.meta;
                    ++stats_.matched_pairs;
                    out->stats = stats_;
                    emitted.emplace_back(CAM_RESULT_SUCCESS, std::move(out));
                } else if (wide_is_older) {
                    // Stale WIDE frame -> discard & realign on next; during initial 150ms post-warmup
                    // phase-lock window this is expected 1-frame phase alignment, not a consumer drop!
                    const uint64_t seq = wide_q_.front()->seq;
                    wide_q_.pop_front();
                    sub_period_jitter_streak_ = 0U;
                    mild_jitter_streak_ = 0U;
                    if (!in_grace) ++stats_.wide_queue_drops;
                    UMD_LOG(UMD_LOG_SYNC,
                            "%s WIDE #%llu (sof_delta=+%.2fms > %.2fms, prev_dt=%+.2fms, q=%zu/%zu)",
                            in_grace ? "phase-align discard" : "drop stale",
                            static_cast<unsigned long long>(seq),
                            static_cast<double>(delta_us) / 1000.0,
                            static_cast<double>(eff_window_us) / 1000.0,
                            static_cast<double>(stats_.last_phase_delta_us) / 1000.0,
                            wide_q_.size(), tele_q_.size());
                } else {
                    // Stale TELE frame -> discard & realign on next
                    const uint64_t seq = tele_q_.front()->seq;
                    tele_q_.pop_front();
                    sub_period_jitter_streak_ = 0U;
                    mild_jitter_streak_ = 0U;
                    if (!in_grace) ++stats_.tele_queue_drops;
                    UMD_LOG(UMD_LOG_SYNC,
                            "%s TELE #%llu (sof_delta=%.2fms < -%.2fms, prev_dt=%+.2fms, q=%zu/%zu)",
                            in_grace ? "phase-align discard" : "drop stale",
                            static_cast<unsigned long long>(seq),
                            static_cast<double>(delta_us) / 1000.0,
                            static_cast<double>(eff_window_us) / 1000.0,
                            static_cast<double>(stats_.last_phase_delta_us) / 1000.0,
                            wide_q_.size(), tele_q_.size());
                }
            }
        }
    }

    if (emitted.empty()) return;

    bool ready_dropped = false;
    size_t ready_sz = 0U;
    {
        std::lock_guard<std::mutex> rl(ready_mtx_);
        for (auto& item : emitted) {
            CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "Sync_Delta_us", item.second->phase_delta_us);
            if (ready_q_.size() >= cfg_.queue_depth) {
                ready_q_.pop_front();
                ready_dropped = true;
            }
            ready_q_.push_back(std::move(item));
        }
        ready_sz = ready_q_.size();
    }
    if (ready_dropped && core::IsBufqDiagEnabled()) {
        ready_q_diag_.LogNoBufferDrop(
            "FrameSync::Evaluate", "NO_AVAILABLE_BUFFER",
            (cfg_.queue_depth > ready_sz) ? (cfg_.queue_depth - ready_sz) : 0U,
            ready_sz);
    }
    ready_cv_.notify_one();
}

CamResult FrameSyncEngine::PopReadySyncedFrame(
    uint32_t timeout_ms,
    std::shared_ptr<domain::SyncedDualFrame>& out_frame) {
    // Sleeps cleanly with NO long FrameSync trace slice!
    const bool diag_on = core::IsBufqDiagLogEnabled();
    const uint64_t wait_t0 = diag_on ? SteadyNowUs() : 0ULL;
    std::unique_lock<std::mutex> lock(ready_mtx_);
    const bool ok = ready_cv_.wait_for(
        lock, std::chrono::milliseconds(timeout_ms),
        [this]() { return !ready_q_.empty() || !started_.load(); });
    if (!ok || ready_q_.empty()) {
        const size_t rq_sz = ready_q_.size();
        lock.unlock();
        size_t wq_sz = 0U;
        size_t tq_sz = 0U;
        {
            std::lock_guard<std::mutex> sl(sync_mtx_);
            ++stats_.sync_timeouts;
            wq_sz = wide_q_.size();
            tq_sz = tele_q_.size();
        }
        if (diag_on) {
            const uint64_t waited_us = SteadyNowUs() - wait_t0;
            ready_q_diag_.LogLockTimeout(
                "CHI_ResultPipe", "FrameSync::ready_cv", timeout_ms, waited_us,
                (wq_sz == 0U && tq_sz == 0U) ? "upstream_sensor" : "FrameSync_pairing",
                "CV_WAIT_TIMEOUT",
                (cfg_.queue_depth > rq_sz) ? (cfg_.queue_depth - rq_sz) : 0U,
                rq_sz);
        }
        return CAM_RESULT_E_TIMEOUT;
    }
    // Burst suppression: if >1 frames accumulated during a kernel VI/ISP stall, discard stale
    // backlog frames and deliver ONLY the freshest frame (prevents post-gap burst avalanche!)
    size_t flushed = 0;
    while (ready_q_.size() > 1) {
        ready_q_.pop_front();
        ++flushed;
    }
    auto item = std::move(ready_q_.front());
    ready_q_.pop_front();
    lock.unlock();

    if (flushed > 0) {
        {
            std::lock_guard<std::mutex> sl(sync_mtx_);
            stats_.burst_flushed_frames += flushed;
        }
        CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "Burst_Flushed", flushed);
        UMD_LOG_WARN(UMD_LOG_SYNC, "burst suppress: flushed %zu stale queued frame(s), keeping freshest",
                     flushed);
    }
    out_frame = std::move(item.second);
    return item.first;
}

uint64_t FrameSyncEngine::NotifyUmdFrameDrop(uint64_t req_id, const char* reason) {
    const uint64_t now_us = SteadyNowUs();
    const uint64_t period_us =
        std::max<uint64_t>(8333ULL, effective_period_us_.load(std::memory_order_relaxed));
    // Flush ONLY frames older than 1.8x frame period (~30ms @ 60fps) so a single 2-frame
    // Argus/VIC jitter never discards a fresh waiting partner frame and triggers a 3-frame ripple!
    const uint64_t stale_age_us = (period_us * 9ULL) / 5ULL;
    auto is_stale_fb = [&](const FramePtr& fb) {
        return !fb || (fb->eof_ts_us > 0 && now_us > fb->eof_ts_us &&
                       (now_us - fb->eof_ts_us) > stale_age_us);
    };

    uint64_t flushed = 0;
    FrameDropDiag diag{};
    {
        std::lock_guard<std::mutex> sl(sync_mtx_);
        diag.wide_q_size = wide_q_.size();
        diag.tele_q_size = tele_q_.size();
        diag.last_wide_age_ms =
            (last_wide_eof_us_ > 0ULL && now_us >= last_wide_eof_us_)
                ? (static_cast<double>(now_us - last_wide_eof_us_) / 1000.0)
                : -1.0;
        diag.last_tele_age_ms =
            (last_tele_eof_us_ > 0ULL && now_us >= last_tele_eof_us_)
                ? (static_cast<double>(now_us - last_tele_eof_us_) / 1000.0)
                : -1.0;
        if (!wide_q_.empty() && !tele_q_.empty() && wide_q_.front() && tele_q_.front()) {
            const uint64_t w_ts =
                (wide_q_.front()->sof_ts_us > 0ULL) ? wide_q_.front()->sof_ts_us : wide_q_.front()->eof_ts_us;
            const uint64_t t_ts =
                (tele_q_.front()->sof_ts_us > 0ULL) ? tele_q_.front()->sof_ts_us : tele_q_.front()->eof_ts_us;
            diag.skew_ms = static_cast<double>(static_cast<int64_t>(t_ts) - static_cast<int64_t>(w_ts)) / 1000.0;
        } else {
            diag.skew_ms = static_cast<double>(stats_.last_phase_delta_us) / 1000.0;
        }
        while (!wide_q_.empty() && is_stale_fb(wide_q_.front())) {
            wide_q_.pop_front();
            ++flushed;
        }
        while (!tele_q_.empty() && is_stale_fb(tele_q_.front())) {
            tele_q_.pop_front();
            ++flushed;
        }
        ++stats_.umd_frame_drops;
        stats_.burst_flushed_frames += flushed;
        diag.flushed_stale = flushed;
        last_drop_diag_ = diag;
    }
    {
        std::lock_guard<std::mutex> rl(ready_mtx_);
        size_t r_flushed = 0;
        // Flush ONLY truly stale queued frames; preserve a brand-new frame that arrived right at timeout!
        while (!ready_q_.empty()) {
            const auto& sf = ready_q_.front().second;
            const uint64_t f_eof = sf ? std::max(sf->wide.eof_ts_us, sf->tele.eof_ts_us) : 0ULL;
            const bool stale = !sf || (f_eof > 0 && now_us > f_eof && (now_us - f_eof) > stale_age_us);
            if (!stale) break;
            ready_q_.pop_front();
            ++r_flushed;
        }
        if (r_flushed > 0) {
            flushed += r_flushed;
            std::lock_guard<std::mutex> sl(sync_mtx_);
            stats_.burst_flushed_frames += r_flushed;
            last_drop_diag_.flushed_stale = flushed;
        }
    }
    if (flushed > 0) {
        CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "Burst_Flushed", flushed);
    }
    UMD_LOG_WARN(UMD_LOG_SYNC,
                 "KMD-Sync drop_ack req=#%llu frame=-1 reason=%s flushed_stale=%llu "
                 "wide_q=%zu tele_q=%zu last_wide_age_ms=%.1f last_tele_age_ms=%.1f skew_ms=%+.2f",
                 static_cast<unsigned long long>(req_id),
                 reason ? reason : "UNKNOWN",
                 static_cast<unsigned long long>(flushed),
                 diag.wide_q_size,
                 diag.tele_q_size,
                 diag.last_wide_age_ms,
                 diag.last_tele_age_ms,
                 diag.skew_ms);
    return flushed;
}

CamResult FrameSyncEngine::AcquireSyncedFrame(uint32_t timeout_ms,
                                              domain::SyncedDualFrame& out_frame) {
    std::shared_ptr<domain::SyncedDualFrame> ptr;
    CamResult r = PopReadySyncedFrame(timeout_ms, ptr);
    if (ptr) out_frame = std::move(*ptr);
    return r;
}

domain::SyncStats FrameSyncEngine::GetStats() const {
    std::lock_guard<std::mutex> lock(sync_mtx_);
    return stats_;
}

FrameDropDiag FrameSyncEngine::GetLastDropDiag() const {
    std::lock_guard<std::mutex> lock(sync_mtx_);
    return last_drop_diag_;
}

}  // namespace cam::kmd_sync
