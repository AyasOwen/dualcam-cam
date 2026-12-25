#pragma once

#include <cstdio>
#include <mutex>
#include <string>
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
 *        Opens/closes cleanly at runtime when user enables/disables video recording,
 *        reusing pre-allocated stdio I/O buffers to avoid runtime mmap/kcompactd0 churn.
 */
class Nv12VideoRecorder {
public:
    Nv12VideoRecorder() = default;
    ~Nv12VideoRecorder();

    CamResult Start(const std::string& output_dir, int width, int height, int fps);
    CamResult WriteDualFrame(const domain::SyncedDualFrame& frame);
    CamResult WriteFrames(const domain::FrameBuffer& wide, const domain::FrameBuffer& tele);
    CamResult Stop();

    bool IsRecording() const;
    std::string GetOutputPrefix() const;
    uint64_t GetRecordedFrames() const;

private:
    mutable std::mutex mtx_;
    std::FILE* wide_fp_{nullptr};
    std::FILE* tele_fp_{nullptr};
    std::vector<char> wide_io_buf_;
    std::vector<char> tele_io_buf_;
    std::string prefix_;
    uint64_t frames_{0};
};

}  // namespace cam::adapters::outbound
