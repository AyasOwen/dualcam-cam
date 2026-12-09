#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_core/sync_primitives.hpp"
#include "cam_kmd_sync/frame_sync_engine.hpp"

namespace cam::application {

/**
 * @brief CHI-layer Multi-Camera Service (libcam_chi.so).
 *
 * Orchestrates CamX-style ProcessRequest -> ProcessResult over the decoupled
 * KMD-domain FrameSyncEngine (libcam_kmd_sync.so), ensuring slow algorithms/encoding
 * never backpressure KMD sensor streaming.
 */
class DualCameraService {
public:
    DualCameraService(std::shared_ptr<ports::ICameraSource> wide_source,
                      std::shared_ptr<ports::ICameraSource> tele_source,
                      std::shared_ptr<ports::IConfigProvider> config_provider,
                      std::shared_ptr<ports::IKmdControl> kmd_control,
                      std::shared_ptr<ports::IFrameComposer> frame_composer);

    ~DualCameraService();

    CamResult Initialize(const domain::CameraProfile& wide_profile,
                         const domain::CameraProfile& tele_profile);
    CamResult Start();
    CamResult Stop();

    // CamX/HAL3-style request/result entry point
    CamResult ProcessRequest(const domain::CaptureRequest& req,
                             domain::CaptureResult& out_result);

    CamResult SetPowerMode(domain::SensorPowerMode mode);
    domain::SensorPowerMode GetPowerMode() const;

    CamResult ReloadConfig(domain::OverrideSettings* out_applied = nullptr);
    CamResult GetLatestJpeg(domain::PreviewMode mode,
                            std::vector<uint8_t>& out_jpeg) const;

    domain::OverrideSettings GetCurrentSettings() const;
    domain::SyncStats GetSyncStats() const;
    bool IsDegraded() const noexcept { return degraded_.load(std::memory_order_relaxed); }

private:
    void RequestLoop();
    static uint64_t NowUs();

    std::shared_ptr<kmd_sync::FrameSyncEngine> sync_engine_;
    std::shared_ptr<ports::IConfigProvider> config_provider_;
    std::shared_ptr<ports::IKmdControl> kmd_control_;
    std::shared_ptr<ports::IFrameComposer> frame_composer_;

    domain::CameraProfile wide_profile_;
    domain::CameraProfile tele_profile_;

    mutable std::mutex settings_mutex_;
    domain::OverrideSettings settings_;

    mutable std::mutex jpeg_mutex_;
    std::vector<uint8_t> dual_jpeg_;
    std::vector<uint8_t> wide_jpeg_;
    std::vector<uint8_t> tele_jpeg_;

    std::atomic<uint64_t> next_request_id_{1};
    std::atomic<bool> running_{false};
    std::atomic<bool> degraded_{false};
    std::thread request_thread_;
};

}  // namespace cam::application
