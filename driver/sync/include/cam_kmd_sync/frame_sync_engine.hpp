#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"

namespace cam::kmd_sync {

struct FrameSyncConfig {
    uint32_t sync_window_ms{12};   // Max |tele_pts - wide_pts| (<16.67ms @ 60fps, tolerates Gst IPC jitter)
    size_t queue_depth{4};         // Bounded pointer queue depth per sensor
};

/**
 * @brief KMD-domain user-space Frame Sync Engine (libcam_kmd_sync.so).
 *
 * Qualcomm-style decoupled zero-copy design:
 *  1. Wide & Tele free-running producer threads push `shared_ptr<FrameBuffer>`
 *     under a <1us lock (ZERO pixel memcpy under lock -> razor-sharp 16.67ms needles).
 *  2. Event-driven non-stalling PTS alignment: compares head PTS of Wide & Tele;
 *     if |delta| <= sync_window_ms -> pops & outputs pair immediately;
 *     if either side is stale -> DROPS the stale frame immediately and aligns on next frame!
 */
class FrameSyncEngine {
public:
    FrameSyncEngine(std::shared_ptr<ports::ICameraSource> wide_source,
                    std::shared_ptr<ports::ICameraSource> tele_source,
                    FrameSyncConfig cfg = {});
    ~FrameSyncEngine();

    CamResult Configure(const domain::CameraProfile& wide_profile,
                        const domain::CameraProfile& tele_profile);

    CamResult SetPowerMode(domain::SensorPowerMode mode);
    domain::SensorPowerMode GetPowerMode() const noexcept {
        return power_mode_.load(std::memory_order_relaxed);
    }

    CamResult Start();
    CamResult Stop();

    CamResult AcquireSyncedFrame(uint32_t timeout_ms, domain::SyncedDualFrame& out_frame);

    domain::SyncStats GetStats() const;

private:
    using FramePtr = std::shared_ptr<domain::FrameBuffer>;

    void StartSensorThread(bool is_wide);
    void StopSensorThread(bool is_wide);
    void ProducerLoop(bool is_wide);
    static uint64_t SteadyNowUs();

    std::shared_ptr<ports::ICameraSource> wide_source_;
    std::shared_ptr<ports::ICameraSource> tele_source_;
    FrameSyncConfig cfg_;

    domain::CameraProfile wide_profile_{};
    domain::CameraProfile tele_profile_{};

    // Single lightweight mutex protecting ONLY pointer queues (<1us hold time)
    mutable std::mutex sync_mtx_;
    std::condition_variable sync_cv_;
    std::deque<FramePtr> wide_q_;
    std::deque<FramePtr> tele_q_;

    mutable std::mutex lifecycle_mtx_;
    std::atomic<bool> started_{false};
    std::atomic<domain::SensorPowerMode> power_mode_{domain::SensorPowerMode::DUAL_SYNC};

    std::atomic<bool> wide_running_{false};
    std::atomic<bool> tele_running_{false};
    std::thread wide_thread_;
    std::thread tele_thread_;

    domain::SyncStats stats_{};
};

}  // namespace cam::kmd_sync
