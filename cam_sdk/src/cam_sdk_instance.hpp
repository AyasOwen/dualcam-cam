#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

#include <opencv2/core.hpp>

#include "cam_chi/dual_camera_service.hpp"
#include "cam_core/adapters/nvbuf_preview_ring.hpp"
#include "cam_sdk.h"
#include "eis_runtime_adapter.hpp"
#include "sdk_frame_pool.hpp"

namespace cam::sdk {

struct ResolvedSdkConfig {
    uint32_t width{1280u};
    uint32_t height{720u};
    uint32_t fps{60u};
    uint32_t max_in_flight{2u};
    std::string config_path;
    std::string capture_dir;
    std::string log_dir;
};

/**
 * @brief Internal pimpl backing cam_sdk_handle_t.
 *
 * Owns DualCameraService + SdkNv12FramePool and hides all C++/STL/OpenCV/Argus types
 * behind the pure-C11 ABI in common/include/cam_sdk.h.
 */
class CamSdkInstance {
public:
    static cam_sdk_status_t ValidateConfig(const cam_sdk_config_t* cfg,
                                           ResolvedSdkConfig& out_resolved) noexcept;

    static cam_sdk_status_t MapCamResult(CamResult res) noexcept;

    static const char* StatusToStr(cam_sdk_status_t status) noexcept;

    // Pure helper for headless/SSH DISPLAY hygiene (unit-testable).
    static bool ShouldUnsetDisplay(const char* display_env) noexcept;

    // One-time process runtime premise (mallopt, CUDA lazy loading, DISPLAY hygiene, non-sensor
    // core affinity, opportunistic nvargus-daemon nice -10, UMD file logging).
    static void EnsureProcessRuntimePremise(const std::string& log_dir);

    // Production factory: wires LibArgusSource + KmdSysfsAdapter + TxtConfigProvider +
    // OpenCvFrameComposer into DualCameraService and calls Initialize().
    static std::unique_ptr<CamSdkInstance> CreateHardwareInstance(
        const ResolvedSdkConfig& cfg,
        cam_sdk_status_t& out_status);

    // Hexagonal DI factory (used by unit/integration tests with mock ICameraSource ports).
    static std::unique_ptr<CamSdkInstance> CreateWithService(
        const ResolvedSdkConfig& cfg,
        std::shared_ptr<cam::application::DualCameraService> service,
        bool initialize_service,
        cam_sdk_status_t& out_status);

    CamSdkInstance(const ResolvedSdkConfig& cfg,
                   std::shared_ptr<cam::application::DualCameraService> service);
    ~CamSdkInstance();

    CamSdkInstance(const CamSdkInstance&) = delete;
    CamSdkInstance& operator=(const CamSdkInstance&) = delete;

    // Lifecycle
    cam_sdk_status_t Start();
    cam_sdk_status_t Stop();

    // Zero-copy stream delivery
    cam_sdk_status_t SetFrameNotifyCallback(cam_sdk_frame_notify_cb cb, void* user_data);
    cam_sdk_status_t BorrowFrame(uint32_t timeout_ms, cam_sdk_frame_t* out_frame);
    cam_sdk_status_t ReleaseFrame(cam_sdk_frame_t* frame);

    // Controls
    cam_sdk_status_t SetZoom(float ratio, uint32_t flags);
    cam_sdk_status_t SetAeRoi(float norm_x, float norm_y, float box_size, float weight);
    cam_sdk_status_t SetAeLock(uint8_t locked);
    cam_sdk_status_t SetEisEnabled(uint8_t enabled);
    cam_sdk_status_t GetEisEnabled(uint8_t* out_enabled) const;
    cam_sdk_status_t SetEv(float ev_offset);
    cam_sdk_status_t CapturePhoto(cam_sdk_photo_mode_t mode,
                                  char* out_path,
                                  size_t out_path_cap);
    cam_sdk_status_t StartRecording(const char* output_dir,
                                    char* out_path,
                                    size_t out_path_cap);
    cam_sdk_status_t StopRecording();

    // Observability
    cam_sdk_status_t GetStats(cam_sdk_stats_t* out_stats) const;

    // Direct access for white-box unit tests (never exported from libcam_sdk.so)
    SdkNv12FramePool& Pool() noexcept { return pool_; }
    EisRuntimeAdapter& EisAdapter() noexcept { return eis_adapter_; }
    const EisRuntimeAdapter& EisAdapter() const noexcept { return eis_adapter_; }
    void SubmitPreviewFrameForTest(
        const std::shared_ptr<const cam::application::LocalPreviewFrame>& pf) {
        OnFinishedPreviewFrame(pf);
    }

private:
    void OnFinishedPreviewFrame(
        const std::shared_ptr<const cam::application::LocalPreviewFrame>& pf);

    static int32_t ClassifyActiveSensor(float blend_alpha,
                                        bool has_wide,
                                        bool has_tele,
                                        cam::domain::CameraId active_cam) noexcept;
    static void CopyStringOut(const std::string& src, char* dst, size_t cap) noexcept;

    ResolvedSdkConfig cfg_;
    std::shared_ptr<cam::application::DualCameraService> service_;
    std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing> nvbuf_preview_ring_;
    EisRuntimeAdapter eis_adapter_;
    SdkNv12FramePool pool_;

    std::mutex lifecycle_mtx_;
    std::atomic<bool> started_{false};

    mutable std::mutex notify_mtx_;
    cam_sdk_frame_notify_cb notify_cb_{nullptr};
    void* notify_user_data_{nullptr};

    // Producer-only pre-allocated BGR->I420 scratch (accessed exclusively under producer_mtx_
    // on CHI_PrevRender so steady-state 60fps performs zero heap allocations).
    std::mutex producer_mtx_;
    cv::Mat scratch_i420_;
};

}  // namespace cam::sdk
