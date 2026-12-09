#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_core/sync_primitives.hpp"

namespace cam::kmd_sync {

struct FrameSyncConfig {
    uint32_t sync_window_ms{20};   // Max |tele_pts - wide_pts| for locked pair
    size_t queue_depth{4};         // Bounded BufferQueue depth per sensor
};

/**
 * @brief KMD-domain user-space Frame Sync Engine (libcam_kmd_sync.so).
 *
 * Key guarantees:
 *  1. Decoupled free-running producer threads for Wide & Tele: sensor streaming
 *     NEVER blocks on slow UMD algorithms. Slow consumers drop oldest frames in BufferQueue.
 *  2. Hardware PTS nearest-neighbor frame matching with CamResult status & stats.
 *  3. Dynamic SensorPowerMode (SINGLE_WIDE / SINGLE_TELE / DUAL_SYNC / WARMUP_*):
 *     unused sensors are physically stopped to save power & bandwidth.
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

    /**
     * @brief Acquire a synchronized dual frame (or single frame in SINGLE_* mode).
     * Returns:
     *   CAM_RESULT_SUCCESS    : Paired within sync_window_ms (or single-cam OK in SINGLE_*)
     *   CAM_RESULT_E_DEGRADED : Only one sensor produced a frame or phase exceeded window
     *   CAM_RESULT_E_TIMEOUT  : Neither sensor delivered a frame within timeout_ms
     */
    CamResult AcquireSyncedFrame(uint32_t timeout_ms, domain::SyncedDualFrame& out_frame);

    domain::SyncStats GetStats() const;

private:
    void StartSensorThread(bool is_wide);
    void StopSensorThread(bool is_wide);
    void ProducerLoop(bool is_wide);
    static uint64_t SteadyNowUs();

    std::shared_ptr<ports::ICameraSource> wide_source_;
    std::shared_ptr<ports::ICameraSource> tele_source_;
    FrameSyncConfig cfg_;

    domain::CameraProfile wide_profile_{};
    domain::CameraProfile tele_profile_{};

    core::BufferQueue<domain::FrameBuffer> wide_queue_;
    core::BufferQueue<domain::FrameBuffer> tele_queue_;

    mutable std::mutex lifecycle_mtx_;
    std::atomic<bool> started_{false};
    std::atomic<domain::SensorPowerMode> power_mode_{domain::SensorPowerMode::DUAL_SYNC};

    std::atomic<bool> wide_running_{false};
    std::atomic<bool> tele_running_{false};
    std::thread wide_thread_;
    std::thread tele_thread_;

    mutable std::mutex stats_mtx_;
    domain::SyncStats stats_{};
};

}  // namespace cam::kmd_sync
