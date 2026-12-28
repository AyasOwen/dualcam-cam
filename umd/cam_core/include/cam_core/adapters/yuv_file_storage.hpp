#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cam_core/domain/camera_types.hpp"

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

    /**
     * @brief Flush stdio buffer and advise Linux page cache to drop written pages
     *        so large raw NV12 recordings do not pressure 4GB RAM or wake kcompactd0.
     */
    static void DropPageCache(std::FILE* fp) noexcept;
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
    // NON-BLOCKING: transitions RECORDING -> FINALIZING and runs DropPageCache + fclose
    // on a dedicated low-priority non-sensor-core background thread.
    CamResult Stop();
    // Wait for any in-flight asynchronous finalization to reach IDLE and join the thread.
    CamResult WaitFinalized(uint32_t timeout_ms = 5000);

    State GetState() const;
    bool IsRecording() const;
    bool IsFinalizing() const;
    std::string GetOutputPrefix() const;
    uint64_t GetRecordedFrames() const;

private:
    mutable std::mutex mtx_;
    std::condition_variable idle_cv_;
    std::thread finalize_thread_;
    State state_{State::IDLE};
    std::FILE* wide_fp_{nullptr};
    std::FILE* tele_fp_{nullptr};
    std::vector<char> wide_io_buf_;
    std::vector<char> tele_io_buf_;
    std::string prefix_;
    uint64_t frames_{0};
};

}  // namespace cam::adapters::outbound
