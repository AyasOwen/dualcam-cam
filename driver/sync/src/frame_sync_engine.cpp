#include "cam_kmd_sync/frame_sync_engine.hpp"

#include <pthread.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "cam_logger.hpp"

namespace cam::kmd_sync {

FrameSyncEngine::FrameSyncEngine(
    std::shared_ptr<ports::ICameraSource> wide_source,
    std::shared_ptr<ports::ICameraSource> tele_source,
    FrameSyncConfig cfg)
    : wide_source_(std::move(wide_source)),
      tele_source_(std::move(tele_source)),
      cfg_(cfg),
      wide_queue_(cfg.queue_depth, "WideBufQ"),
      tele_queue_(cfg.queue_depth, "TeleBufQ") {}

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
    auto& q = is_wide ? wide_queue_ : tele_queue_;

    if (running.load()) return;

    q.Reset();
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
    auto& q = is_wide ? wide_queue_ : tele_queue_;

    if (!running.exchange(false)) {
        return;
    }
    q.Close();
    if (th.joinable()) {
        th.join();
    }
    (void)src->Close();
    {
        std::lock_guard<std::mutex> lock(stats_mtx_);
        if (is_wide) stats_.wide_fps = 0.0;
        else stats_.tele_fps = 0.0;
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
    auto& q = is_wide ? wide_queue_ : tele_queue_;

    uint64_t frames = 0;
    uint64_t win_start = SteadyNowUs();

    while (running.load(std::memory_order_relaxed)) {
        domain::FrameBuffer fb{};
        // Do NOT wrap the blocking MIPI/Argus wait in a slice so Perfetto shows
        // clear 16.6ms gaps + thread Sleeping/IO state between frame needles!
        CamResult res = src->ReadFrame(fb);
        if (CAM_FAILED(res)) {
            continue;
        }

        // Qualcomm-style vertical pulse needle on dedicated Counter Track (0 -> seq -> 0)
        // plus thread slice for fine-grained microsecond inspection
        {
            CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE,
                                  is_wide ? "CAM0_Wide_Frame" : "CAM1_Tele_Frame",
                                  fb.seq);
            CAM_TRACE_SCOPE_FMT(TRACE_MASK_FRAME_PIPE,
                                is_wide ? "CAM0_Wide_Frame #%llu" : "CAM1_Tele_Frame #%llu",
                                static_cast<unsigned long long>(fb.seq));
            (void)q.PushDropOldest(std::move(fb));
            CAM_TRACE_COUNTER(TRACE_MASK_SYNC,
                              is_wide ? "Wide_BufQ_Depth" : "Tele_BufQ_Depth",
                              q.Size());
        }
        ++frames;

        const uint64_t now = SteadyNowUs();
        const double sec = static_cast<double>(now - win_start) / 1e6;
        if (sec >= 1.0) {
            const double fps = static_cast<double>(frames) / sec;
            {
                std::lock_guard<std::mutex> lock(stats_mtx_);
                if (is_wide) {
                    stats_.wide_fps = fps;
                    stats_.wide_queue_drops = q.DropCount();
                } else {
                    stats_.tele_fps = fps;
                    stats_.tele_queue_drops = q.DropCount();
                }
            }
            UMD_LOG(UMD_LOG_PERF, "%s producer FPS=%.1f (bufq_drops=%llu)",
                    is_wide ? "WIDE" : "TELE", fps,
                    static_cast<unsigned long long>(q.DropCount()));
            frames = 0;
            win_start = now;
        }
    }
}

CamResult FrameSyncEngine::AcquireSyncedFrame(uint32_t timeout_ms,
                                              domain::SyncedDualFrame& out_frame) {
    CAM_TRACE_SCOPE(TRACE_MASK_SYNC, "FrameSyncEngine::AcquireSyncedFrame");
    const auto mode = power_mode_.load(std::memory_order_relaxed);
    out_frame = domain::SyncedDualFrame{};
    out_frame.power_mode = mode;

    // 1. Single-sensor modes: only pull from active sensor (zero overhead on standby sensor)
    if (mode == domain::SensorPowerMode::SINGLE_WIDE) {
        CamResult r = wide_queue_.PopWait(out_frame.wide, timeout_ms);
        out_frame.stats = GetStats();
        return r;
    }
    if (mode == domain::SensorPowerMode::SINGLE_TELE) {
        CamResult r = tele_queue_.PopWait(out_frame.tele, timeout_ms);
        out_frame.stats = GetStats();
        return r;
    }

    // 2. Dual-sensor modes (DUAL_SYNC / WARMUP_*): pull master (Wide) and match nearest Tele PTS
    CamResult w_res = wide_running_.load() ? wide_queue_.PopWait(out_frame.wide, timeout_ms)
                                           : CAM_RESULT_E_NOT_READY;

    std::vector<domain::FrameBuffer> tele_candidates;
    CamResult t_snap = tele_running_.load() ? tele_queue_.SnapshotAll(tele_candidates)
                                            : CAM_RESULT_E_NOT_READY;

    if (CAM_FAILED(w_res) && CAM_FAILED(t_snap)) {
        std::lock_guard<std::mutex> lock(stats_mtx_);
        ++stats_.sync_timeouts;
        stats_.sync_locked = false;
        out_frame.stats = stats_;
        return CAM_RESULT_E_TIMEOUT;
    }

    if (CAM_FAILED(w_res)) {
        // Wide missing, degrade gracefully with latest Tele
        out_frame.tele = std::move(tele_candidates.back());
        out_frame.degraded = true;
        out_frame.stats = GetStats();
        return CAM_RESULT_E_DEGRADED;
    }

    if (CAM_FAILED(t_snap) || tele_candidates.empty()) {
        // Tele not ready yet, try brief wait
        CamResult t_wait = tele_running_.load() ? tele_queue_.PopWait(out_frame.tele, 10)
                                                : CAM_RESULT_E_NOT_READY;
        if (CAM_FAILED(t_wait)) {
            out_frame.degraded = true;
            out_frame.stats = GetStats();
            return CAM_RESULT_E_DEGRADED;
        }
    } else {
        // Nearest-neighbor hardware PTS matching
        int64_t best_delta_us = std::numeric_limits<int64_t>::max();
        size_t best_idx = 0;
        for (size_t i = 0; i < tele_candidates.size(); ++i) {
            const int64_t delta = static_cast<int64_t>(tele_candidates[i].hw_pts_us) -
                                  static_cast<int64_t>(out_frame.wide.hw_pts_us);
            if (std::llabs(delta) < std::llabs(best_delta_us)) {
                best_delta_us = delta;
                best_idx = i;
            }
        }
        out_frame.tele = std::move(tele_candidates[best_idx]);
    }

    const int64_t delta_us = static_cast<int64_t>(out_frame.tele.hw_pts_us) -
                             static_cast<int64_t>(out_frame.wide.hw_pts_us);
    const int64_t window_us = static_cast<int64_t>(cfg_.sync_window_ms) * 1000LL;
    const bool locked = (std::llabs(delta_us) <= window_us);

    out_frame.phase_delta_us = delta_us;
    out_frame.degraded = !locked;

    {
        std::lock_guard<std::mutex> lock(stats_mtx_);
        stats_.last_phase_delta_us = delta_us;
        stats_.wide_queue_drops = wide_queue_.DropCount();
        stats_.tele_queue_drops = tele_queue_.DropCount();
        stats_.sync_locked = locked;
        if (locked) ++stats_.matched_pairs;
        out_frame.stats = stats_;
    }

    UMD_LOG(UMD_LOG_SYNC, "PTS pair: wide=%llu tele=%llu delta=%.2fms locked=%d (drops W=%llu T=%llu)",
            static_cast<unsigned long long>(out_frame.wide.hw_pts_us),
            static_cast<unsigned long long>(out_frame.tele.hw_pts_us),
            static_cast<double>(delta_us) / 1000.0,
            locked ? 1 : 0,
            static_cast<unsigned long long>(wide_queue_.DropCount()),
            static_cast<unsigned long long>(tele_queue_.DropCount()));

    CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "Sync_Delta_us", delta_us);
    return locked ? CAM_RESULT_SUCCESS : CAM_RESULT_E_DEGRADED;
}

domain::SyncStats FrameSyncEngine::GetStats() const {
    std::lock_guard<std::mutex> lock(stats_mtx_);
    return stats_;
}

}  // namespace cam::kmd_sync
