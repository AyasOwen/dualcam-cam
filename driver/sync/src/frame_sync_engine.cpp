#include "cam_kmd_sync/frame_sync_engine.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>

#include "cam_logger.hpp"

namespace cam::kmd_sync {

FrameSyncEngine::FrameSyncEngine(
    std::shared_ptr<ports::ICameraSource> wide_source,
    std::shared_ptr<ports::ICameraSource> tele_source,
    FrameSyncConfig cfg)
    : wide_source_(std::move(wide_source)),
      tele_source_(std::move(tele_source)),
      cfg_(cfg),
      buf_pool_(std::make_shared<core::ByteBufferPool>(24)) {}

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
    const bool need_cpu_pool =
        (wide_source_ && !wide_source_->SupportsZeroCopy()) ||
        (tele_source_ && !tele_source_->SupportsZeroCopy());
    if (need_cpu_pool && buf_pool_ && wide_profile_.width > 0 && wide_profile_.height > 0) {
        const size_t nv12_bytes = static_cast<size_t>(wide_profile_.width) *
                                  static_cast<size_t>(wide_profile_.height) * 3U / 2U;
        buf_pool_->Prewarm(12, nv12_bytes);
    }
    return CAM_RESULT_SUCCESS;
}

FrameSyncEngine::FramePtr FrameSyncEngine::AcquirePooledFrameBuffer(bool use_cpu_pool) {
    auto pool = buf_pool_;
    const size_t expected = (use_cpu_pool && wide_profile_.width > 0 && wide_profile_.height > 0)
                                ? (static_cast<size_t>(wide_profile_.width) *
                                   static_cast<size_t>(wide_profile_.height) * 3U / 2U)
                                : 0U;
    auto* raw = new domain::FrameBuffer();
    if (pool && expected > 0) {
        raw->data = pool->Acquire(expected);
    }
    return std::shared_ptr<domain::FrameBuffer>(
        raw, [pool](domain::FrameBuffer* fb) {
            if (fb) {
                if (pool && fb->data.capacity() > 0) {
                    pool->Release(std::move(fb->data));
                }
                delete fb;
            }
        });
}

std::shared_ptr<domain::SyncedDualFrame> FrameSyncEngine::AllocatePooledSyncedFrame() {
    auto pool = buf_pool_;
    return std::shared_ptr<domain::SyncedDualFrame>(
        new domain::SyncedDualFrame(), [pool](domain::SyncedDualFrame* sf) {
            if (sf) {
                if (pool) {
                    if (sf->wide.data.capacity() > 0) pool->Release(std::move(sf->wide.data));
                    if (sf->tele.data.capacity() > 0) pool->Release(std::move(sf->tele.data));
                }
                delete sf;
            }
        });
}

core::ByteBufferPool::Stats FrameSyncEngine::GetBufferPoolStats() const {
    return buf_pool_ ? buf_pool_->GetStats() : core::ByteBufferPool::Stats{};
}

void FrameSyncEngine::StartSensorThread(bool is_wide, bool wait_warmup) {
    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& warmed = is_wide ? wide_warmed_ : tele_warmed_;
    auto& th = is_wide ? wide_thread_ : tele_thread_;
    auto& src = is_wide ? wide_source_ : tele_source_;
    auto& prof = is_wide ? wide_profile_ : tele_profile_;

    if (running.load()) return;

    {
        std::lock_guard<std::mutex> lock(sync_mtx_);
        if (is_wide) wide_q_.clear();
        else tele_q_.clear();
    }

    CamResult open_res = src->Open(prof);
    if (CAM_FAILED(open_res)) {
        UMD_LOG_ERR(UMD_LOG_POWER, open_res, "failed to power on %s (sensor-id=%d)",
                    is_wide ? "WIDE" : "TELE", prof.sensor_id);
        return;
    }
    UMD_LOG(UMD_LOG_POWER, "sensor %s POWER ON (%dx%d@%dfps, warmup_gate=%d)",
            is_wide ? "WIDE" : "TELE", prof.width, prof.height, prof.fps, wait_warmup ? 1 : 0);

    warmed.store(!wait_warmup, std::memory_order_relaxed);
    running.store(true);
    th = std::thread(&FrameSyncEngine::ProducerLoop, this, is_wide);

    if (wait_warmup) {
        // Wait for newly woken sensor to flush cold dark boot frames & settle AE in background
        // BEFORE exposing it to DUAL_SYNC preview (eliminates single->dual flicker!)
        std::unique_lock<std::mutex> wl(warmup_mtx_);
        const bool ok = warmup_cv_.wait_for(
            wl, std::chrono::milliseconds(1300),
            [&]() {
                return warmed.load(std::memory_order_relaxed) ||
                       cancel_warmup_.load(std::memory_order_relaxed) ||
                       !running.load();
            });
        UMD_LOG(UMD_LOG_POWER, "sensor %s warm-up %s",
                is_wide ? "WIDE" : "TELE",
                cancel_warmup_.load(std::memory_order_relaxed)
                    ? "CANCELED"
                    : (ok ? "CONVERGED" : "TIMEOUT_CONTINUE"));
    }
}

void FrameSyncEngine::StopSensorThread(bool is_wide) {
    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& warmed = is_wide ? wide_warmed_ : tele_warmed_;
    auto& th = is_wide ? wide_thread_ : tele_thread_;
    auto& src = is_wide ? wide_source_ : tele_source_;

    if (!running.exchange(false)) {
        return;
    }
    warmed.store(false, std::memory_order_relaxed);
    warmup_cv_.notify_all();
    if (th.joinable()) {
        th.join();
    }
    (void)src->Close();
    {
        std::lock_guard<std::mutex> lock(sync_mtx_);
        if (is_wide) {
            wide_q_.clear();
            stats_.wide_fps = 0.0;
        } else {
            tele_q_.clear();
            stats_.tele_fps = 0.0;
        }
    }
    UMD_LOG(UMD_LOG_POWER, "sensor %s POWER OFF (standby)", is_wide ? "WIDE" : "TELE");
}

void FrameSyncEngine::CancelWarmup() noexcept {
    cancel_warmup_.store(true, std::memory_order_relaxed);
    warmup_cv_.notify_all();
}

CamResult FrameSyncEngine::SetPowerMode(domain::SensorPowerMode mode) {
    CAM_TRACE_SCOPE(TRACE_MASK_SYNC, "FrameSyncEngine::SetPowerMode");
    std::lock_guard<std::mutex> lock(lifecycle_mtx_);
    cancel_warmup_.store(false, std::memory_order_relaxed);
    const auto prev = power_mode_.load();
    if (prev == mode && started_.load()) {
        return CAM_RESULT_SUCCESS;
    }
    UMD_LOG(UMD_LOG_POWER, "power mode transition: %s -> %s",
            domain::SensorPowerModeToStr(prev), domain::SensorPowerModeToStr(mode));

    if (!started_.load()) {
        power_mode_.store(mode);
        return CAM_RESULT_SUCCESS;
    }

    const bool need_wide = (mode != domain::SensorPowerMode::SINGLE_TELE);
    const bool need_tele = (mode != domain::SensorPowerMode::SINGLE_WIDE);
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

    // 2. Atomically switch active power_mode_ WITHOUT flushing the currently active sensor's
    //    queue (eliminates switch-boundary frame drops!). Set a brief 150ms dual grace window
    //    so primary frames pass through smoothly while the newly woken sensor phase-locks.
    {
        std::lock_guard<std::mutex> ql(sync_mtx_);
        if (mode == domain::SensorPowerMode::DUAL_SYNC && (waking_wide || waking_tele)) {
            dual_grace_until_us_.store(SteadyNowUs() + 150000ULL, std::memory_order_relaxed);
        } else {
            dual_grace_until_us_.store(0ULL, std::memory_order_relaxed);
        }
        if (!need_wide) wide_q_.clear();
        if (!need_tele) tele_q_.clear();
        power_mode_.store(mode);
    }

    // 3. Stop unneeded sensor(s) AFTER mode switched so preview never hits NO SIGNAL!
    if (!need_wide) StopSensorThread(true);
    if (!need_tele) StopSensorThread(false);

    ready_cv_.notify_all();

    if (need_wide && !wide_running_.load() && need_tele && !tele_running_.load()) {
        return CAM_RESULT_E_FAILED;
    }
    if ((need_wide && !wide_running_.load()) || (need_tele && !tele_running_.load())) {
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
    StopSensorThread(true);
    StopSensorThread(false);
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

    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& warmed = is_wide ? wide_warmed_ : tele_warmed_;
    auto& src = is_wide ? wide_source_ : tele_source_;

    uint64_t frames = 0;
    uint64_t boot_frames = 0;
    uint64_t prev_exp_ns = 0;
    float prev_gain = 0.0f;
    int stable_ae_streak = 0;
    uint64_t win_start = SteadyNowUs();

    const bool use_cpu_pool = !(src && src->SupportsZeroCopy());
    while (running.load(std::memory_order_relaxed)) {
        auto fb = AcquirePooledFrameBuffer(use_cpu_pool);
        CamResult res = src->ReadFrame(*fb);
        if (CAM_FAILED(res)) {
            continue;
        }

        // Background warm-up gate: discard cold dark boot frames until sensor AE stabilizes
        if (!warmed.load(std::memory_order_relaxed)) {
            ++boot_frames;
            const uint64_t cur_exp = fb->meta.exposure_ns;
            const float cur_gain = fb->meta.analog_gain;
            bool ae_steady = false;
            if (prev_exp_ns > 0 && cur_exp > 0) {
                const double exp_rel = std::fabs(static_cast<double>(cur_exp) - static_cast<double>(prev_exp_ns)) /
                                       static_cast<double>(prev_exp_ns);
                const float gain_diff = std::fabs(cur_gain - prev_gain);
                ae_steady = (exp_rel < 0.01) && (gain_diff < 0.05f);
            }
            prev_exp_ns = cur_exp;
            prev_gain = cur_gain;
            stable_ae_streak = ae_steady ? (stable_ae_streak + 1) : 0;

            // Pre-seeded Tele settles in ~8 frames; cold auto-AE Wide needs antibanding settle (~35-50 frames)
            const uint64_t min_frames = is_wide ? 12ULL : 8ULL;
            const int need_streak = is_wide ? 6 : 4;
            const uint64_t max_frames = is_wide ? 55ULL : 30ULL;
            if ((boot_frames >= min_frames && stable_ae_streak >= need_streak) ||
                boot_frames >= max_frames) {
                UMD_LOG(UMD_LOG_POWER,
                        "sensor %s warm-up done after %llu frames (exp=%.2fms gain=%.2fx streak=%d)",
                        is_wide ? "WIDE" : "TELE",
                        static_cast<unsigned long long>(boot_frames),
                        static_cast<double>(cur_exp) / 1e6, cur_gain, stable_ae_streak);
                warmed.store(true, std::memory_order_relaxed);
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

        ++frames;
        const uint64_t now = SteadyNowUs();
        const double sec = static_cast<double>(now - win_start) / 1e6;
        if (sec >= 1.0) {
            const double fps = static_cast<double>(frames) / sec;
            {
                std::lock_guard<std::mutex> lock(sync_mtx_);
                if (is_wide) stats_.wide_fps = fps;
                else stats_.tele_fps = fps;
            }
            UMD_LOG(UMD_LOG_PERF, "%s producer FPS=%.1f",
                    is_wide ? "WIDE" : "TELE", fps);
            frames = 0;
            win_start = now;
        }
    }
}

void FrameSyncEngine::OnSensorFrame(bool is_wide, std::shared_ptr<domain::FrameBuffer> frame) {
    if (!frame) return;
    size_t q_depth = 0;
    {
        std::lock_guard<std::mutex> lock(sync_mtx_);
        auto& q = is_wide ? wide_q_ : tele_q_;
        if (q.size() >= cfg_.queue_depth) {
            q.pop_front();
            if (is_wide) ++stats_.wide_queue_drops;
            else ++stats_.tele_queue_drops;
        }
        q.push_back(std::move(frame));
        q_depth = q.size();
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
    // Cap pairing window to half frame period (+0.5ms hysteresis) so two free-running
    // sensors always lock onto the nearest physical neighbor (<= 8.33ms @ 60fps)
    // instead of an off-by-one neighbor (e.g. +11.6ms when -5.1ms is available).
    const int64_t half_period_us =
        (wide_profile_.fps > 0) ? (500000LL / static_cast<int64_t>(wide_profile_.fps)) : 8333LL;
    const int64_t window_us = std::min<int64_t>(
        static_cast<int64_t>(cfg_.sync_window_ms) * 1000LL,
        half_period_us + 500LL);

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
            // During the brief 150ms post-warmup grace window, if the newly woken sensor has not
            // pushed a matching frame yet and the active queue is building up, pass through the
            // active frame cleanly instead of overflowing/dropping!
            const uint64_t grace_until = dual_grace_until_us_.load(std::memory_order_relaxed);
            if (grace_until > 0 && SteadyNowUs() < grace_until) {
                if (tele_q_.empty() && wide_q_.size() >= 2) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = mode;
                    out->degraded = true;
                    out->wide = std::move(*wide_q_.front());
                    wide_q_.pop_front();
                    stats_.wide_meta = out->wide.meta;
                    out->stats = stats_;
                    emitted.emplace_back(CAM_RESULT_E_DEGRADED, std::move(out));
                } else if (wide_q_.empty() && tele_q_.size() >= 2) {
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
            while (!wide_q_.empty() && !tele_q_.empty()) {
                const int64_t w_sof = static_cast<int64_t>(wide_q_.front()->sof_ts_us);
                const int64_t t_sof = static_cast<int64_t>(tele_q_.front()->sof_ts_us);
                const int64_t delta_us = t_sof - w_sof;

                if (std::llabs(delta_us) <= window_us) {
                    auto out = AllocatePooledSyncedFrame();
                    out->power_mode = mode;
                    out->wide = std::move(*wide_q_.front());
                    out->tele = std::move(*tele_q_.front());
                    wide_q_.pop_front();
                    tele_q_.pop_front();
                    out->phase_delta_us = delta_us;
                    out->degraded = false;
                    stats_.last_phase_delta_us = delta_us;
                    stats_.sync_locked = true;
                    stats_.wide_meta = out->wide.meta;
                    stats_.tele_meta = out->tele.meta;
                    ++stats_.matched_pairs;
                    out->stats = stats_;
                    emitted.emplace_back(CAM_RESULT_SUCCESS, std::move(out));
                } else if (w_sof < t_sof) {
                    // Stale WIDE frame -> drop immediately & realign on next
                    const uint64_t seq = wide_q_.front()->seq;
                    wide_q_.pop_front();
                    ++stats_.wide_queue_drops;
                    UMD_LOG(UMD_LOG_SYNC,
                            "drop stale WIDE #%llu (sof_delta=+%.2fms > %.2fms)",
                            static_cast<unsigned long long>(seq),
                            static_cast<double>(delta_us) / 1000.0,
                            static_cast<double>(window_us) / 1000.0);
                } else {
                    // Stale TELE frame -> drop immediately & realign on next
                    const uint64_t seq = tele_q_.front()->seq;
                    tele_q_.pop_front();
                    ++stats_.tele_queue_drops;
                    UMD_LOG(UMD_LOG_SYNC,
                            "drop stale TELE #%llu (sof_delta=%.2fms < -%.2fms)",
                            static_cast<unsigned long long>(seq),
                            static_cast<double>(delta_us) / 1000.0,
                            static_cast<double>(window_us) / 1000.0);
                }
            }
        }
    }

    if (emitted.empty()) return;

    {
        std::lock_guard<std::mutex> rl(ready_mtx_);
        for (auto& item : emitted) {
            CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "Sync_Delta_us", item.second->phase_delta_us);
            if (ready_q_.size() >= cfg_.queue_depth) {
                ready_q_.pop_front();
            }
            ready_q_.push_back(std::move(item));
        }
    }
    ready_cv_.notify_one();
}

CamResult FrameSyncEngine::PopReadySyncedFrame(
    uint32_t timeout_ms,
    std::shared_ptr<domain::SyncedDualFrame>& out_frame) {
    // Sleeps cleanly with NO long FrameSync trace slice!
    std::unique_lock<std::mutex> lock(ready_mtx_);
    const bool ok = ready_cv_.wait_for(
        lock, std::chrono::milliseconds(timeout_ms),
        [this]() { return !ready_q_.empty() || !started_.load(); });
    if (!ok || ready_q_.empty()) {
        std::lock_guard<std::mutex> sl(sync_mtx_);
        ++stats_.sync_timeouts;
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
        UMD_LOG(UMD_LOG_SYNC, "burst suppress: flushed %zu stale queued frame(s), keeping freshest",
                flushed);
    }
    out_frame = std::move(item.second);
    return item.first;
}

uint64_t FrameSyncEngine::NotifyUmdFrameDrop(uint64_t req_id, const char* reason) {
    uint64_t flushed = 0;
    {
        std::lock_guard<std::mutex> sl(sync_mtx_);
        flushed += wide_q_.size() + tele_q_.size();
        wide_q_.clear();
        tele_q_.clear();
        ++stats_.umd_frame_drops;
        stats_.burst_flushed_frames += flushed;
    }
    {
        std::lock_guard<std::mutex> rl(ready_mtx_);
        if (!ready_q_.empty()) {
            const size_t r_flushed = ready_q_.size();
            ready_q_.clear();
            flushed += r_flushed;
            std::lock_guard<std::mutex> sl(sync_mtx_);
            stats_.burst_flushed_frames += r_flushed;
        }
    }
    if (flushed > 0) {
        CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "Burst_Flushed", flushed);
    }
    UMD_LOG(UMD_LOG_SYNC,
            "KMD-Sync drop_ack req=#%llu frame=-1 reason=%s flushed_stale=%llu",
            static_cast<unsigned long long>(req_id),
            reason ? reason : "UNKNOWN",
            static_cast<unsigned long long>(flushed));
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

}  // namespace cam::kmd_sync
