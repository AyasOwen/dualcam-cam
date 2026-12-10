#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "cam_chi/online_spatial_aligner.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_result.h"

namespace cam::application {

/**
 * @brief Qualcomm SAT-style Continuous Zoom & Early Warm-Up State Machine.
 *
 * Manages:
 *  1. Continuous zoom ratio [1.0x .. 4.0x] with automatic optical handoff point
 *     refined from OnlineSpatialAligner's estimated Tele/Wide scale.
 *  2. Early Warm-Up + Hysteresis power-mode decisions (SINGLE_WIDE -> DUAL_SYNC -> SINGLE_TELE).
 *  3. Geometrically aligned cross-fade JPEG rendering (Wide <-> Tele with ZERO handoff jump).
 */
class ZoomSatController {
public:
    ZoomSatController();

    CamResult SetZoomRatio(float ratio);
    float GetZoomRatio() const noexcept { return zoom_ratio_.load(std::memory_order_relaxed); }

    CamResult SetPowerSaveEnabled(bool enable);
    bool IsPowerSaveEnabled() const noexcept { return power_save_.load(std::memory_order_relaxed); }

    // Trigger explicit re-calibration (e.g. from /zoom?recal=1)
    void ResetAlignment();

    // Compute desired SensorPowerMode given current zoom_ratio + hysteresis (when power_save=true)
    domain::SensorPowerMode ComputeDesiredPowerMode(domain::SensorPowerMode current_mode) const;

    // Called inside DRQ Node: ZoomSatAlign (runs async ORB+RANSAC when both sensors active)
    CamResult OnSyncedFrame(const domain::SyncedDualFrame& frame, bool force_align = false);

    // Render continuous aligned Zoom frame (Wide -> aligned cross-fade -> Tele) as JPEG
    CamResult RenderZoomJpeg(const domain::SyncedDualFrame& frame,
                             int out_width,
                             int out_height,
                             int jpeg_quality,
                             std::vector<uint8_t>& out_jpeg,
                             const ports::IFrameComposer::BgrTileHook& post_hook = nullptr) const;

    domain::ZoomSatStats GetStats(domain::SensorPowerMode current_power_mode) const;

private:
    static float ClampZoom(float z);
    void ComputeHandoffParams(const domain::SpatialAlignment& al,
                              float& out_start,
                              float& out_end,
                              float& out_scale) const;

    OnlineSpatialAligner aligner_;
    std::atomic<float> zoom_ratio_{1.0f};
    std::atomic<bool> power_save_{false};
    mutable std::mutex state_mtx_;
    float learned_scale_{1.65f};
};

}  // namespace cam::application
