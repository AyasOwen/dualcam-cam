#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cam_core/domain/camera_types.hpp"
#include "cam_core/thread_affinity.hpp"

namespace cam::adapters::outbound {

/**
 * @brief Raw YUV (NV12) persistence adapter for Snapshot & Video streams,
 *        preserving raw Y/UV data + metadata for offline Zoom / EIS / AI / ISP tuning.
 */
class YuvFileStorage {
public:
    static CamResult SaveFrameNv12(const domain::FrameBuffer& frame,
                                   const std::string& file_path);

    static CamResult SaveBytes(const std::vector<uint8_t>& bytes,
                               const std::string& file_path);

    // Rolling writeback chunk size (8 MB ~= 6 frames @ 1280x720 NV12) and per-stream initial
    // phase staggers so 3 concurrent streams (wide, tele, preview) never fire synchronized
    // writeback bursts (eliminating 72 MB thundering-herd kworker/kswapd0 stalls).
    static constexpr int64_t kDefaultRollingChunkBytes = 8LL * 1024LL * 1024LL;
    static constexpr int64_t kTeleRollingPhaseBytes = 3LL * 1024LL * 1024LL;
    static constexpr int64_t kPreviewRollingPhaseBytes = 5LL * 1024LL * 1024LL + 512LL * 1024LL;

    /**
     * @brief Flush stdio buffer and advise Linux page cache to drop written pages from
     *        start_off to EOF so large raw NV12 recordings do not pressure 4GB RAM or
     *        re-scan hundreds of MB of already-evicted page-cache slots on Stop().
     */
    static void DropPageCache(std::FILE* fp, int64_t start_off = 0) noexcept;

    /**
     * @brief Non-blocking two-stage rolling page-cache eviction for continuous raw NV12
     *        recording streams: every chunk_bytes (default 8MB, optional initial_phase_bytes
     *        stagger on first kick), re-sweeps the trailing 2-chunk window via
     *        POSIX_FADV_DONTNEED and initiates async NVMe writeback for the new chunk via
     *        sync_file_range(SYNC_FILE_RANGE_WRITE), capping resident page cache and
     *        preventing kswapd0/kworker storms on 4GB RAM.
     */
    static void AdviseRollingPageCache(std::FILE* fp,
                                       int64_t& last_synced_off,
                                       int64_t& last_dropped_off,
                                       int64_t chunk_bytes = kDefaultRollingChunkBytes,
                                       int64_t initial_phase_bytes = 0) noexcept;
};

/**
 * @brief Lightweight continuous NV12 raw video recorder bound to VIDEO_STREAM.
 *        Opens cleanly at runtime and finalizes DropPageCache/fclose asynchronously off the
 *        caller thread (RECORDING -> FINALIZING -> IDLE), reusing pre-allocated stdio I/O
 *        buffers to avoid runtime mmap/kcompactd0 churn.
 *        Note: Debug dual-sensor raw recording shares the same non-blocking async disk-write
 *        and finalization contract as the finished 1280x720 NV12 stream.
 */
class Nv12VideoRecorder {
public:
    enum class State : uint8_t {
        IDLE       = 0,
        RECORDING  = 1,
        FINALIZING = 2,
    };

    Nv12VideoRecorder() = default;
    ~Nv12VideoRecorder();

    CamResult Start(const std::string& output_dir, int width, int height, int fps);
    CamResult WriteDualFrame(const domain::SyncedDualFrame& frame);
    CamResult WriteFrames(const domain::FrameBuffer& wide, const domain::FrameBuffer& tele);
    // Split wide/tele write helpers allowing callers to release Wide/Tele DMA-BUF ring slots
    // before Tele disk I/O and rolling page-cache writeback run.
    CamResult WriteWideFrame(const domain::FrameBuffer& wide, bool advise_cache = true);
    CamResult WriteTeleFrame(const domain::FrameBuffer& tele,
                             bool advance_frame_count = true,
                             bool advise_cache = true);
    // Run staggered non-blocking rolling page-cache writeback/eviction for both streams
    // (intended to be called after releasing DMA-BUF frame references).
    void AdviseRollingCache();
    // NON-BLOCKING: transitions RECORDING -> FINALIZING and runs DropPageCache + fclose
    // on a dedicated low-priority non-sensor-core background thread.
    CamResult Stop();
    // Wait for any in-flight asynchronous finalization to reach IDLE and join the thread.
    CamResult WaitFinalized(uint32_t timeout_ms = 5000);

    State GetState() const;
    bool IsRecording() const;
    bool IsFinalizing() const;
    // Lock-free atomic snapshot read (never blocks on mtx_ held during disk I/O).
    std::string GetOutputPrefix() const;
    uint64_t GetRecordedFrames() const;

private:
    friend struct Nv12VideoRecorderTestPeer;

    mutable std::mutex mtx_;
    std::condition_variable idle_cv_;
    std::thread finalize_thread_;
    std::atomic<State> state_{State::IDLE};
    std::FILE* wide_fp_{nullptr};
    std::FILE* tele_fp_{nullptr};
    int64_t wide_synced_off_{0};
    int64_t wide_dropped_off_{0};
    int64_t tele_synced_off_{0};
    int64_t tele_dropped_off_{0};
    core::TransientPageSlab wide_io_buf_;
    core::TransientPageSlab tele_io_buf_;
    std::shared_ptr<const std::string> prefix_snapshot_;
    std::atomic<uint64_t> frames_{0};
};

}  // namespace cam::adapters::outbound
