#pragma once

#include <cstdio>
#include <mutex>
#include <string>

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
};

/**
 * @brief Lightweight continuous NV12 raw video recorder bound to VIDEO_STREAM.
 *        Opens/closes cleanly at runtime when user enables/disables video recording.
 */
class Nv12VideoRecorder {
public:
    Nv12VideoRecorder() = default;
    ~Nv12VideoRecorder();

    CamResult Start(const std::string& output_dir, int width, int height, int fps);
    CamResult WriteDualFrame(const domain::SyncedDualFrame& frame);
    CamResult Stop();

    bool IsRecording() const;
    std::string GetOutputPrefix() const;
    uint64_t GetRecordedFrames() const;

private:
    mutable std::mutex mtx_;
    std::FILE* wide_fp_{nullptr};
    std::FILE* tele_fp_{nullptr};
    std::string prefix_;
    uint64_t frames_{0};
};

}  // namespace cam::adapters::outbound
