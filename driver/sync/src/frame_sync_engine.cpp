#include "cam_kmd_sync/frame_sync_engine.hpp"

#include <pthread.h>

#include <chrono>
#include <cstdlib>

#include "cam_logger.hpp"

namespace cam::kmd_sync {

FrameSyncEngine::FrameSyncEngine(
    std::shared_ptr<ports::ICameraSource> wide_source,
    std::shared_ptr<ports::ICameraSource> tele_source,
    FrameSyncConfig cfg)
    : wide_source_(std::move(wide_source)),
      tele_source_(std::move(tele_source)),
      cfg_(cfg) {}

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
    return CAM_RESULT_SUCCESS;
}

void FrameSyncEngine::StartSensorThread(bool is_wide) {
    auto& running = is_wide ? wide_running_ : tele_running_;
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
    UMD_LOG(UMD_LOG_POWER, "sensor %s POWER ON (%dx%d@%dfps)",
            is_wide ? "WIDE" : "TELE", prof.width, prof.height, prof.fps);

    running.store(true);
    th = std::thread(&FrameSyncEngine::ProducerLoop, this, is_wide);
}

void FrameSyncEngine::StopSensorThread(bool is_wide) {
    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& th = is_wide ? wide_thread_ : tele_thread_;
    auto& src = is_wide ? wide_source_ : tele_source_;

    if (!running.exchange(false)) {
        return;
    }
    sync_cv_.notify_all();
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

CamResult FrameSyncEngine::SetPowerMode(domain::SensorPowerMode mode) {
    CAM_TRACE_SCOPE(TRACE_MASK_SYNC, "FrameSyncEngine::SetPowerMode");
    std::lock_guard<std::mutex> lock(lifecycle_mtx_);
    const auto prev = power_mode_.exchange(mode);
    UMD_LOG(UMD_LOG_POWER, "power mode transition: %s -> %s",
            domain::SensorPowerModeToStr(prev), domain::SensorPowerModeToStr(mode));

    if (!started_.load()) {
        return CAM_RESULT_SUCCESS;
    }

    const bool need_wide = (mode != domain::SensorPowerMode::SINGLE_TELE);
    const bool need_tele = (mode != domain::SensorPowerMode::SINGLE_WIDE);

    if (need_wide) StartSensorThread(true);
    else StopSensorThread(true);

    if (need_tele) StartSensorThread(false);
    else StopSensorThread(false);

    sync_cv_.notify_all();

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
    StopSensorThread(true);
    StopSensorThread(false);
    return CAM_RESULT_SUCCESS;
}

void FrameSyncEngine::ProducerLoop(bool is_wide) {
    (void)::pthread_setname_np(::pthread_self(),
                               is_wide ? "CAM0_Wide_KMD" : "CAM1_Tele_KMD");

    auto& running = is_wide ? wide_running_ : tele_running_;
    auto& src = is_wide ? wide_source_ : tele_source_;

    uint64_t frames = 0;
    uint64_t win_start = SteadyNowUs();

    while (running.load(std::memory_order_relaxed)) {
        auto fb = std::make_shared<domain::FrameBuffer>();
        CamResult res = src->ReadFrame(*fb);
        if (CAM_FAILED(res)) {
            continue;
        }

        // Zero-copy pointer enqueue (<1us lock) -> razor-sharp 16.67ms pulse needle!
        {
            CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE,
                                  is_wide ? "CAM0_Wide_Frame" : "CAM1_Tele_Frame",
                                  fb->seq);
            size_t q_depth = 0;
            bool dropped_oldest = false;
            uint64_t total_drops = 0;
            {
                std::lock_guard<std::mutex> lock(sync_mtx_);
                auto& q = is_wide ? wide_q_ : tele_q_;
                if (q.size() >= cfg_.queue_depth) {
                    q.pop_front();
                    dropped_oldest = true;
                    if (is_wide) total_drops = ++stats_.wide_queue_drops;
                    else total_drops = ++stats_.tele_queue_drops;
                }
                q.push_back(std::move(fb));
                q_depth = q.size();
            }
            sync_cv_.notify_one();

            if (dropped_oldest) {
                UMD_LOG(UMD_LOG_BUFQ, "[%s] consumer slow -> dropped oldest frame (drops=%llu)",
                        is_wide ? "WideBufQ" : "TeleBufQ",
                        static_cast<unsigned long long>(total_drops));
            }
            CAM_TRACE_COUNTER(TRACE_MASK_SYNC,
                              is_wide ? "Wide_BufQ_Depth" : "Tele_BufQ_Depth",
                              q_depth);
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

CamResult FrameSyncEngine::AcquireSyncedFrame(uint32_t timeout_ms,
                                              domain::SyncedDualFrame& out_frame) {
    CAM_TRACE_SCOPE(TRACE_MASK_SYNC, "FrameSyncEngine::AcquireSyncedFrame");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    const auto mode = power_mode_.load(std::memory_order_relaxed);
    const int64_t window_us = static_cast<int64_t>(cfg_.sync_window_ms) * 1000LL;

    out_frame = domain::SyncedDualFrame{};
    out_frame.power_mode = mode;

    FramePtr wide_ptr;
    FramePtr tele_ptr;
    int64_t delta_us = 0;
    bool matched = false;
    bool degraded = false;

    {
        std::unique_lock<std::mutex> lock(sync_mtx_);

        // 1. Single-sensor modes: pop immediately when active sensor delivers a frame
        if (mode == domain::SensorPowerMode::SINGLE_WIDE) {
            const bool ok = sync_cv_.wait_until(
                lock, deadline, [this]() { return !wide_q_.empty() || !started_.load(); });
            if (!ok || wide_q_.empty()) {
                ++stats_.sync_timeouts;
                out_frame.stats = stats_;
                return CAM_RESULT_E_TIMEOUT;
            }
            wide_ptr = std::move(wide_q_.front());
            wide_q_.pop_front();
            out_frame.stats = stats_;
            lock.unlock();
            out_frame.wide = *wide_ptr;
            return CAM_RESULT_SUCCESS;
        }

        if (mode == domain::SensorPowerMode::SINGLE_TELE) {
            const bool ok = sync_cv_.wait_until(
                lock, deadline, [this]() { return !tele_q_.empty() || !started_.load(); });
            if (!ok || tele_q_.empty()) {
                ++stats_.sync_timeouts;
                out_frame.stats = stats_;
                return CAM_RESULT_E_TIMEOUT;
            }
            tele_ptr = std::move(tele_q_.front());
            tele_q_.pop_front();
            out_frame.stats = stats_;
            lock.unlock();
            out_frame.tele = *tele_ptr;
            return CAM_RESULT_SUCCESS;
        }

        // 2. Dual-sensor modes: Qualcomm-style drop-stale alignment!
        //    Never copy pixels under lock; if |delta| > sync_window, drop the older frame
        //    immediately and realign on the next frame!
        const bool both_running = wide_running_.load() && tele_running_.load();
        if (!both_running) {
            // Single-camera degraded fallback when one sensor failed to open
            const bool ok = sync_cv_.wait_until(lock, deadline, [this]() {
                return !wide_q_.empty() || !tele_q_.empty() || !started_.load();
            });
            if (!ok || (wide_q_.empty() && tele_q_.empty())) {
                ++stats_.sync_timeouts;
                out_frame.stats = stats_;
                return CAM_RESULT_E_TIMEOUT;
            }
            if (!wide_q_.empty()) {
                wide_ptr = std::move(wide_q_.front());
                wide_q_.pop_front();
            }
            if (!tele_q_.empty()) {
                tele_ptr = std::move(tele_q_.front());
                tele_q_.pop_front();
            }
            degraded = true;
            out_frame.stats = stats_;
        } else {
            while (started_.load()) {
                const bool ready = sync_cv_.wait_until(lock, deadline, [this]() {
                    return (!wide_q_.empty() && !tele_q_.empty()) || !started_.load() ||
                           power_mode_.load() != domain::SensorPowerMode::DUAL_SYNC;
                });
                if (!ready || wide_q_.empty() || tele_q_.empty()) {
                    ++stats_.sync_timeouts;
                    stats_.sync_locked = false;
                    out_frame.stats = stats_;
                    return CAM_RESULT_E_TIMEOUT;
                }

                // Compare head hardware PTS of both queues (zero-copy pointer dereference)
                const int64_t w_pts = static_cast<int64_t>(wide_q_.front()->hw_pts_us);
                const int64_t t_pts = static_cast<int64_t>(tele_q_.front()->hw_pts_us);
                delta_us = t_pts - w_pts;

                if (std::llabs(delta_us) <= window_us) {
                    // Within sync window -> pop both pointers atomically!
                    wide_ptr = std::move(wide_q_.front());
                    wide_q_.pop_front();
                    tele_ptr = std::move(tele_q_.front());
                    tele_q_.pop_front();
                    matched = true;
                    stats_.last_phase_delta_us = delta_us;
                    stats_.sync_locked = true;
                    ++stats_.matched_pairs;
                    out_frame.stats = stats_;
                    break;
                }

                // Out of sync window -> DROP the stale frame immediately & realign on next!
                if (w_pts < t_pts) {
                    const uint64_t drop_seq = wide_q_.front()->seq;
                    wide_q_.pop_front();
                    ++stats_.wide_queue_drops;
                    UMD_LOG(UMD_LOG_SYNC,
                            "drop stale WIDE #%llu to realign (delta=+%.2fms > %ums)",
                            static_cast<unsigned long long>(drop_seq),
                            static_cast<double>(delta_us) / 1000.0,
                            cfg_.sync_window_ms);
                } else {
                    const uint64_t drop_seq = tele_q_.front()->seq;
                    tele_q_.pop_front();
                    ++stats_.tele_queue_drops;
                    UMD_LOG(UMD_LOG_SYNC,
                            "drop stale TELE #%llu to realign (delta=%.2fms < -%ums)",
                            static_cast<unsigned long long>(drop_seq),
                            static_cast<double>(delta_us) / 1000.0,
                            cfg_.sync_window_ms);
                }
            }
        }
    }  // <-- sync_mtx_ released BEFORE any pixel copy!

    if (wide_ptr) out_frame.wide = *wide_ptr;
    if (tele_ptr) out_frame.tele = *tele_ptr;
    out_frame.phase_delta_us = delta_us;
    out_frame.degraded = degraded || !matched;

    if (matched) {
        CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "Sync_Delta_us", delta_us);
        // Hot-path log restraint (CODING_STANDARDS 4.3): log normal pairs every 120 frames (~2s @ 60fps)
        if ((out_frame.stats.matched_pairs % 120U) == 1U) {
            UMD_LOG(UMD_LOG_SYNC, "synced pair W#%llu T#%llu delta=%.2fms (pairs=%llu drops W=%llu T=%llu)",
                    static_cast<unsigned long long>(out_frame.wide.seq),
                    static_cast<unsigned long long>(out_frame.tele.seq),
                    static_cast<double>(delta_us) / 1000.0,
                    static_cast<unsigned long long>(out_frame.stats.matched_pairs),
                    static_cast<unsigned long long>(out_frame.stats.wide_queue_drops),
                    static_cast<unsigned long long>(out_frame.stats.tele_queue_drops));
        }
        return CAM_RESULT_SUCCESS;
    }

    return degraded ? CAM_RESULT_E_DEGRADED : CAM_RESULT_E_TIMEOUT;
}

domain::SyncStats FrameSyncEngine::GetStats() const {
    std::lock_guard<std::mutex> lock(sync_mtx_);
    return stats_;
}

}  // namespace cam::kmd_sync
