#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "cam_core/domain/camera_types.hpp"
#include "cam_result.h"

namespace cam::application {

/**
 * @brief Online Dynamic Spatial Alignment Engine for Unfixed Dual Cameras (SAT).
 *
 * Operates directly on zero-copy NV12 Y-planes (ZERO RGB conversion) at 320x180
 * using ORB + Hamming Ratio Test + RANSAC 4-DoF Similarity Transform (scale, rot, dx, dy).
 * Automatically detects manual camera displacement / bump and re-locks online without
 * requiring a rigid mechanical mount or offline checkerboard extrinsic calibration.
 */
class OnlineSpatialAligner {
public:
    struct PreparedAlignJob {
        bool ready{false};
        bool use_fast_track{false};
        uint64_t now_us{0};
        uint64_t start_us{0};
        int wide_w{0};
        int wide_h{0};
        int tele_w{0};
        int tele_h{0};
        int crop_tier{0};
        int roi_x{0};
        int roi_y{0};
        int roi_w{0};
        int roi_h{0};
        int work_w{256};
        int work_h{144};
    };

    OnlineSpatialAligner();
    ~OnlineSpatialAligner();

    // Lock-free fast check: true only when rate-limit interval has elapsed (avoids 60Hz DRQ churn)
    bool ShouldRunNow(bool zoom_active) const noexcept;

    // Multi-stage CamX DRQ split for ZoomSatAlignNode:
    //   Seq1 (NORMAL)    : Throttle check + 36KB gray ROI copy (<0.25ms) -> caller releases DMA-BUF!
    //   Seq2 (BACKGROUND): Heavy ORB + KNN + Undistort/RANSAC + matrix commit (zero DMA-BUF held!)
    CamResult PrepareGrayRois(const domain::FrameBuffer& wide,
                              const domain::FrameBuffer& tele,
                              PreparedAlignJob& out_job,
                              bool force_now = false,
                              bool zoom_active = false);
    CamResult RunPreparedMatch(const PreparedAlignJob& job);

    // Run one alignment step on a synced Wide+Tele NV12 pair (adaptive rate-limit:
    // 0.5Hz when locked & zoom=1.0x, 2Hz when locked & zooming, ~6.7Hz when searching).
    // Optional on_frames_consumed fires right after tiny 256x144 ROI gray copy (<0.25ms) so
    // callers can drop shared_ptr<SyncedDualFrame> and release DMA-BUF ring slots before ORB runs.
    CamResult Update(const domain::FrameBuffer& wide,
                     const domain::FrameBuffer& tele,
                     bool force_now = false,
                     bool zoom_active = false,
                     const std::function<void()>& on_frames_consumed = nullptr);

    void SetExpectedScale(float scale);
    void Reset();
    // Reclaim ORB/KNN scratch buffers during single-camera standby while preserving locked alignment
    void ReleaseScratch() noexcept;
    // Optional OpenCV YAML/XML stereo intrinsics (K0,D0,K1,D1) + extrinsics (R,T) loader.
    // Returns CAM_RESULT_SCENE_NOT_MATCHED when path is empty/missing -> seamless online ORB fallback.
    CamResult LoadStereoCalibration(const std::string& path);
    bool HasStereoCalibration() const noexcept;
    domain::SpatialAlignment GetAlignment() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cam::application
