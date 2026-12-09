#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cam_core/adapters/yuv_file_storage.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/pipeline.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_core/sync_primitives.hpp"
#include "cam_kmd_sync/frame_sync_engine.hpp"

namespace cam::application {

struct SnapshotReport {
    std::string wide_nv12_path;
    std::string tele_nv12_path;
    std::string dual_jpg_path;
    uint64_t wide_seq{0};
    uint64_t tele_seq{0};
    int64_t phase_delta_us{0};
};

/**
 * @brief CHI-layer Multi-Camera Usecase Service (libcam_chi.so).
 *
 * Manages a CamX-style Multi-Stream CamPipeline (pure NV12 backbone):
 *   - PREVIEW_STREAM  (always on, zero-copy latest frame for on-demand preview)
 *   - SNAPSHOT_STREAM (on-demand still capture: saves raw NV12 + JPEG without stopping preview)
 *   - VIDEO_STREAM    (dynamically toggled recording stream via async writer queue)
 *   - ANALYSIS_STREAM (reserved for Phase 2~4 Zoom / IMU EIS / TensorRT AI)
 */
class DualCameraService {
public:
    DualCameraService(std::shared_ptr<ports::ICameraSource> wide_source,
                      std::shared_ptr<ports::ICameraSource> tele_source,
                      std::shared_ptr<ports::IConfigProvider> config_provider,
                      std::shared_ptr<ports::IKmdControl> kmd_control,
                      std::shared_ptr<ports::IFrameComposer> frame_composer,
                      std::string capture_root_dir = "/home/aa/Camera/captures");

    ~DualCameraService();

    CamResult Initialize(const domain::CameraProfile& wide_profile,
                         const domain::CameraProfile& tele_profile);
    CamResult Start();
    CamResult Stop();

    // CamX/HAL3-style request/result entry point
    CamResult ProcessRequest(const domain::CaptureRequest& req,
                             domain::CaptureResult& out_result);

    // Multi-Stream control (Preview stays uninterrupted!)
    CamResult TriggerSnapshot(SnapshotReport& out_report);
    CamResult SetVideoStreamEnabled(bool enable, std::string* out_prefix = nullptr);
    std::vector<core::StreamStatus> GetStreamStatuses() const;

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
    void VideoWriterLoop();
    static uint64_t NowUs();
    static std::string NowTimestamp();

    std::shared_ptr<kmd_sync::FrameSyncEngine> sync_engine_;
    std::shared_ptr<ports::IConfigProvider> config_provider_;
    std::shared_ptr<ports::IKmdControl> kmd_control_;
    std::shared_ptr<ports::IFrameComposer> frame_composer_;
    std::string capture_root_dir_;

    core::CamPipeline pipeline_{"DualCamNv12Pipeline"};
    adapters::outbound::Nv12VideoRecorder video_recorder_;
    core::BufferQueue<std::shared_ptr<domain::SyncedDualFrame>> video_queue_{8, "VideoRecBufQ"};
    std::atomic<bool> video_writer_running_{false};
    std::thread video_writer_thread_;

    domain::CameraProfile wide_profile_;
    domain::CameraProfile tele_profile_;

    mutable std::mutex settings_mutex_;
    domain::OverrideSettings settings_;

    mutable std::mutex frame_mutex_;
    std::shared_ptr<domain::SyncedDualFrame> latest_frame_;

    std::atomic<uint64_t> next_request_id_{1};
    std::atomic<bool> running_{false};
    std::atomic<bool> degraded_{false};
    std::thread request_thread_;
};

}  // namespace cam::application
