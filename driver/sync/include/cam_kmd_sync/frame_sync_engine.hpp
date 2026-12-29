#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_core/standby_control.hpp"
#include "cam_core/sync_primitives.hpp"

namespace cam::kmd_sync {

struct FrameSyncConfig {
    uint32_t sync_window_ms{12};   // Max |tele_sof - wide_sof| to accept pair
    size_t queue_depth{4};         // Bounded pointer queue depth per sensor
};

struct FrameDropDiag {
    size_t wide_q_size{0};
    size_t tele_q_size{0};
    double last_wide_age_ms{-1.0};
    double last_tele_age_ms{-1.0};
    double skew_ms{0.0};
    uint64_t flushed_stale{0};
};

/**
 * @brief Event-Driven Non-Blocking Frame Sync Engine (libcam_kmd_sync.so).
 *
 * Qualcomm CRM/CamSync architecture:
 *  1. Each sensor thread records SOF & EOF timestamps and invokes non-blocking
 *     OnSensorFrame(is_wide, frame_ptr).
 *  2. EvaluateSyncLocked() is an INSTANT (<20us) non-blocking decision:
 *     - If counterpart not arrived yet -> returns immediately (ZERO wait!).
 *     - If |tele_sof - wide_sof| <= sync_window -> pairs & pushes to ready_q_!
 *     - If one frame is stale -> drops stale frame immediately to realign on next!
 *  3. Downstream CHI_ResultPipe sleeps cleanly (no blocking slice inside FrameSync)
 *     and pops ready synced frames as soon as notified.
 */
class FrameSyncEngine {
public:
    using SyncedCallback = std::function<void(CamResult, std::shared_ptr<domain::SyncedDualFrame>)>;

    FrameSyncEngine(std::shared_ptr<ports::ICameraSource> wide_source,
                    std::shared_ptr<ports::ICameraSource> tele_source,
                    FrameSyncConfig cfg = {});
    ~FrameSyncEngine();

    CamResult Configure(const domain::CameraProfile& wide_profile,
                        const domain::CameraProfile& tele_profile);

    CamResult SetPowerMode(domain::SensorPowerMode mode);
    void SetWarmupTimeoutMs(uint32_t timeout_ms) noexcept;
    void CancelWarmup() noexcept;
    bool IsPowerTransitionActive() const noexcept;
    domain::SensorPowerMode GetPowerMode() const noexcept {
        return power_mode_.load(std::memory_order_relaxed);
    }

    CamResult Start();
    CamResult Stop();

    // Non-blocking event-driven entry point: evaluates SOF/EOF sync in <20us
    void OnSensorFrame(bool is_wide, std::shared_ptr<domain::FrameBuffer> frame);

    // Pop an already-matched frame from ready queue (sleeps cleanly with NO FrameSync trace bar;
    // flushes stale burst backlog when ready_q_.size() > 1 so only the freshest frame is returned)
    CamResult PopReadySyncedFrame(uint32_t timeout_ms,
                                  std::shared_ptr<domain::SyncedDualFrame>& out_frame);

    // Qualcomm CRM UMD -> KMD-Sync drop signal: flushes stale queued frames to prevent post-gap burst
    uint64_t NotifyUmdFrameDrop(uint64_t req_id, const char* reason);

    // Backward-compatible wrapper for unit tests
    CamResult AcquireSyncedFrame(uint32_t timeout_ms, domain::SyncedDualFrame& out_frame);

    domain::SyncStats GetStats() const;
    FrameDropDiag GetLastDropDiag() const;
    core::ByteBufferPool::Stats GetBufferPoolStats() const;
    uint64_t GetEffectivePeriodUs() const noexcept {
        return effective_period_us_.load(std::memory_order_relaxed);
    }

    // Zero-heap sliding ~500ms producer FPS estimator (unit-testable; avoids 1s tumbling lag
    // and warm-up denominator pollution across mode switches).
    static double ComputeSlidingProducerFps(const uint64_t* ring,
                                            size_t cap,
                                            size_t head,
                                            size_t count,
                                            uint64_t now_us) noexcept;

    // Warm-up blind-discard frame policy (unit-testable): warm stopRepeat Standby resume with
    // Shadow 3A pre-seed only needs 2..3 frames (~33-50ms) vs 4..6 frames on cold open.
    struct WarmupPolicy {
        uint64_t min_frames{4};
        int need_streak{2};
        uint64_t max_frames{18};
    };
    static WarmupPolicy ComputeWarmupPolicy(bool is_wide, bool from_standby) noexcept;

    bool IsSensorInStandby(bool is_wide) const noexcept;

private:
    using FramePtr = std::shared_ptr<domain::FrameBuffer>;

    FramePtr AcquirePooledFrameBuffer(bool use_cpu_pool);
    std::shared_ptr<domain::SyncedDualFrame> AllocatePooledSyncedFrame();

    void StartSensorThread(bool is_wide, bool wait_warmup = false);
    void StopSensorThread(bool is_wide, bool hard_close = false);
    void ProducerLoop(bool is_wide);
    void EvaluateSyncInstant();
    static uint64_t SteadyNowUs();

    std::shared_ptr<ports::ICameraSource> wide_source_;
    std::shared_ptr<ports::ICameraSource> tele_source_;
    FrameSyncConfig cfg_;

    domain::CameraProfile wide_profile_{};
    domain::CameraProfile tele_profile_{};

    mutable std::mutex sync_mtx_;
    std::deque<FramePtr> wide_q_;
    std::deque<FramePtr> tele_q_;

    mutable std::mutex ready_mtx_;
    std::condition_variable ready_cv_;
    std::deque<std::pair<CamResult, std::shared_ptr<domain::SyncedDualFrame>>> ready_q_;

    mutable std::mutex lifecycle_mtx_;
    std::atomic<bool> started_{false};
    std::atomic<domain::SensorPowerMode> power_mode_{domain::SensorPowerMode::DUAL_SYNC};

    std::atomic<bool> wide_running_{false};
    std::atomic<bool> tele_running_{false};
    std::atomic<bool> wide_woke_from_standby_{false};
    std::atomic<bool> tele_woke_from_standby_{false};
    std::atomic<bool> wide_warmed_{false};
    std::atomic<bool> tele_warmed_{false};
    std::atomic<bool> wide_warmup_timed_out_{false};
    std::atomic<bool> tele_warmup_timed_out_{false};
    std::atomic<bool> wide_warmup_stalled_{false};
    std::atomic<bool> tele_warmup_stalled_{false};
    std::atomic<uint64_t> wide_rx_frames_{0};
    std::atomic<uint64_t> tele_rx_frames_{0};
    std::atomic<uint64_t> wide_last_rx_us_{0};
    std::atomic<uint64_t> tele_last_rx_us_{0};
    std::atomic<uint32_t> wide_consec_timeouts_{0};
    std::atomic<uint32_t> tele_consec_timeouts_{0};
    std::atomic<bool> wide_io_failed_{false};
    std::atomic<bool> tele_io_failed_{false};
    std::atomic<uint32_t> warmup_timeout_override_ms_{0};
    std::atomic<bool> cancel_warmup_{false};
    std::atomic<bool> power_transition_active_{false};
    std::atomic<uint64_t> power_transition_until_us_{0};
    std::atomic<uint64_t> dual_grace_until_us_{0};
    std::atomic<uint64_t> effective_period_us_{16667ULL};
    mutable std::mutex warmup_mtx_;
    std::condition_variable warmup_cv_;
    std::thread wide_thread_;
    std::thread tele_thread_;

    domain::SyncStats stats_{};
    uint64_t last_wide_eof_us_{0};
    uint64_t last_tele_eof_us_{0};
    uint32_t sub_period_jitter_streak_{0};
    uint32_t mild_jitter_streak_{0};
    FrameDropDiag last_drop_diag_{};
    std::shared_ptr<core::ByteBufferPool> buf_pool_;
    core::BufferPoolDiagTracker wide_q_diag_;
    core::BufferPoolDiagTracker tele_q_diag_;
    core::BufferPoolDiagTracker ready_q_diag_;

    struct ObjectPool {
        static constexpr size_t kMaxPooled = 16;
        mutable std::mutex mtx;
        std::vector<domain::FrameBuffer*> fb_free;
        std::vector<domain::SyncedDualFrame*> sf_free;
        uint64_t hits{0};
        uint64_t misses{0};
        uint64_t returns{0};

        ~ObjectPool() {
            for (auto* p : fb_free) delete p;
            for (auto* p : sf_free) delete p;
            fb_free.clear();
            sf_free.clear();
        }
    };
    std::shared_ptr<ObjectPool> obj_pool_;
};

}  // namespace cam::kmd_sync
