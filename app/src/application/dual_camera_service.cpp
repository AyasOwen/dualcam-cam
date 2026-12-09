#include "application/dual_camera_service.hpp"

#include <chrono>

#include "cam_logger.hpp"

namespace cam::application {

DualCameraService::DualCameraService(
    std::shared_ptr<ports::ICameraSource> wide_source,
    std::shared_ptr<ports::ICameraSource> tele_source,
    std::shared_ptr<ports::IConfigProvider> config_provider,
    std::shared_ptr<ports::IKmdControl> kmd_control,
    std::shared_ptr<ports::IFrameComposer> frame_composer)
    : wide_source_(std::move(wide_source)),
      tele_source_(std::move(tele_source)),
      config_provider_(std::move(config_provider)),
      kmd_control_(std::move(kmd_control)),
      frame_composer_(std::move(frame_composer)) {}

DualCameraService::~DualCameraService() {
    (void)Stop();
}

uint64_t DualCameraService::NowUs() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

CamResult DualCameraService::ReloadConfig(domain::OverrideSettings* out_applied) {
    CAM_TRACE(TRACE_MASK_UMD_ENTRY, "enter");
    if (!config_provider_) {
        UMD_LOG_ERR(UMD_LOG_CONFIG, CAM_RESULT_E_INVALID_PARAM, "config_provider is null");
        return CAM_RESULT_E_INVALID_PARAM;
    }

    domain::OverrideSettings loaded{};
    CamResult res = config_provider_->Load(loaded);
    if (CAM_FAILED(res)) {
        UMD_LOG_ERR(UMD_LOG_CONFIG, res, "failed to load config from %s",
                    config_provider_->GetSourcePath().c_str());
        return res;
    }

    {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        settings_ = loaded;
    }

    cam::LogManager::Instance().SetUmdMask(loaded.umd_log_mask);
    cam::LogManager::Instance().SetTraceMask(loaded.trace_mask);

    UMD_LOG(UMD_LOG_CONFIG, "applied masks: kmd=0x%04x umd=0x%04x trace=0x%04x",
            loaded.kmd_log_mask, loaded.umd_log_mask, loaded.trace_mask);

    if (kmd_control_) {
        CamResult kmd_res = kmd_control_->ApplyMasks(loaded.kmd_log_mask, loaded.trace_mask);
        if (CAM_FAILED(kmd_res)) {
            UMD_LOG(UMD_LOG_CONFIG,
                    "KMD sysfs sync skipped/degraded (%s) - module may not be loaded or no root",
                    CamResultToStr(kmd_res));
        }
    }

    if (out_applied) {
        *out_applied = loaded;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::Initialize(const domain::CameraProfile& wide_profile,
                                        const domain::CameraProfile& tele_profile) {
    CAM_TRACE(TRACE_MASK_UMD_ENTRY, "enter");
    wide_profile_ = wide_profile;
    tele_profile_ = tele_profile;

    // Step 1: Load runtime override settings (non-fatal if missing; falls back to defaults)
    CamResult cfg_res = ReloadConfig();
    if (CAM_FAILED(cfg_res)) {
        UMD_LOG(UMD_LOG_STATUS, "using default LogMask settings due to config load error (%s)",
                CamResultToStr(cfg_res));
    }

    if (!wide_source_ || !tele_source_ || !frame_composer_) {
        UMD_LOG_ERR(UMD_LOG_STATUS, CAM_RESULT_E_INVALID_PARAM, "missing required port");
        return CAM_RESULT_E_INVALID_PARAM;
    }

    // Step 2: Open Wide (CAM0) & Tele (CAM1) with graceful degradation if one camera fails
    CamResult wide_res = wide_source_->Open(wide_profile_);
    if (CAM_FAILED(wide_res)) {
        UMD_LOG_ERR(UMD_LOG_STREAM, wide_res, "failed to open WIDE camera (sensor-id=%d)",
                    wide_profile_.sensor_id);
    } else {
        UMD_LOG(UMD_LOG_STATUS, "opened WIDE camera (sensor-id=%d, %dx%d@%dfps)",
                wide_profile_.sensor_id, wide_profile_.width,
                wide_profile_.height, wide_profile_.fps);
    }

    CamResult tele_res = tele_source_->Open(tele_profile_);
    if (CAM_FAILED(tele_res)) {
        UMD_LOG_ERR(UMD_LOG_STREAM, tele_res, "failed to open TELE camera (sensor-id=%d)",
                    tele_profile_.sensor_id);
    } else {
        UMD_LOG(UMD_LOG_STATUS, "opened TELE camera (sensor-id=%d, %dx%d@%dfps)",
                tele_profile_.sensor_id, tele_profile_.width,
                tele_profile_.height, tele_profile_.fps);
    }

    if (CAM_FAILED(wide_res) && CAM_FAILED(tele_res)) {
        UMD_LOG_ERR(UMD_LOG_STATUS, CAM_RESULT_E_FAILED,
                    "both WIDE and TELE cameras failed to open");
        return CAM_RESULT_E_FAILED;
    }

    if (CAM_FAILED(wide_res) || CAM_FAILED(tele_res)) {
        degraded_.store(true, std::memory_order_relaxed);
        UMD_LOG(UMD_LOG_STATUS, "running in DEGRADED single-camera mode");
        return CAM_RESULT_E_DEGRADED;
    }

    degraded_.store(false, std::memory_order_relaxed);
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::Start() {
    CAM_TRACE(TRACE_MASK_UMD_ENTRY, "enter");
    if (running_.exchange(true)) {
        return CAM_RESULT_SUCCESS;
    }
    capture_thread_ = std::thread(&DualCameraService::CaptureLoop, this);
    UMD_LOG(UMD_LOG_STATUS, "DualCameraService capture thread started");
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::Stop() {
    if (!running_.exchange(false)) {
        return CAM_RESULT_SUCCESS;
    }
    if (capture_thread_.joinable()) {
        capture_thread_.join();
    }
    if (wide_source_) (void)wide_source_->Close();
    if (tele_source_) (void)tele_source_->Close();
    UMD_LOG(UMD_LOG_STATUS, "DualCameraService stopped");
    return CAM_RESULT_SUCCESS;
}

domain::OverrideSettings DualCameraService::GetCurrentSettings() const {
    std::lock_guard<std::mutex> lock(settings_mutex_);
    return settings_;
}

CamResult DualCameraService::GetLatestJpeg(domain::PreviewMode mode,
                                           std::vector<uint8_t>& out_jpeg) const {
    std::lock_guard<std::mutex> lock(jpeg_mutex_);
    const std::vector<uint8_t>* src = &dual_jpeg_;
    if (mode == domain::PreviewMode::WIDE_ONLY) {
        src = &wide_jpeg_;
    } else if (mode == domain::PreviewMode::TELE_ONLY) {
        src = &tele_jpeg_;
    }
    if (src->empty()) {
        return CAM_RESULT_E_NOT_READY;
    }
    out_jpeg = *src;
    return CAM_RESULT_SUCCESS;
}

void DualCameraService::CaptureLoop() {
    domain::FrameBuffer wide_frame{};
    domain::FrameBuffer tele_frame{};
    wide_frame.camera_id = domain::CameraId::WIDE;
    tele_frame.camera_id = domain::CameraId::TELE;

    uint64_t wide_count = 0;
    uint64_t tele_count = 0;
    uint64_t window_start_us = NowUs();
    double wide_fps = 0.0;
    double tele_fps = 0.0;

    while (running_.load(std::memory_order_relaxed)) {
        CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "DualFrameCycle");
        const uint64_t t0 = NowUs();

        if (wide_source_->IsOpen()) {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "ReadWide");
            CamResult r = wide_source_->ReadFrame(wide_frame);
            if (CAM_SUCCEEDED(r)) {
                ++wide_count;
            } else {
                wide_frame.valid = false;
            }
        } else {
            wide_frame.valid = false;
        }

        if (tele_source_->IsOpen()) {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "ReadTele");
            CamResult r = tele_source_->ReadFrame(tele_frame);
            if (CAM_SUCCEEDED(r)) {
                ++tele_count;
            } else {
                tele_frame.valid = false;
            }
        } else {
            tele_frame.valid = false;
        }

        const uint64_t now = NowUs();
        const double elapsed_sec = static_cast<double>(now - window_start_us) / 1e6;
        if (elapsed_sec >= 1.0) {
            wide_fps = static_cast<double>(wide_count) / elapsed_sec;
            tele_fps = static_cast<double>(tele_count) / elapsed_sec;
            wide_count = 0;
            tele_count = 0;
            window_start_us = now;
            UMD_LOG(UMD_LOG_PERF, "FPS: wide=%.1f, tele=%.1f", wide_fps, tele_fps);
        }

        std::vector<uint8_t> dual_buf;
        std::vector<uint8_t> wide_buf;
        std::vector<uint8_t> tele_buf;

        const int tile_w = 640;
        const int tile_h = 360;

        CamResult c_res = CAM_RESULT_E_FAILED;
        {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "ComposeAndEncodeJpeg");
            c_res = frame_composer_->ComposeDualJpeg(
                wide_frame, tele_frame, wide_fps, tele_fps, tile_w, tile_h, dual_buf);
            (void)frame_composer_->EncodeSingleJpeg(
                wide_frame, wide_profile_.label, wide_fps, tile_w, tile_h, wide_buf);
            (void)frame_composer_->EncodeSingleJpeg(
                tele_frame, tele_profile_.label, tele_fps, tile_w, tile_h, tele_buf);
        }

        if (CAM_SUCCEEDED(c_res)) {
            std::lock_guard<std::mutex> lock(jpeg_mutex_);
            dual_jpeg_ = std::move(dual_buf);
            if (!wide_buf.empty()) wide_jpeg_ = std::move(wide_buf);
            if (!tele_buf.empty()) tele_jpeg_ = std::move(tele_buf);
        }

        const uint64_t pipe_us = NowUs() - t0;
        CAM_TRACE(TRACE_MASK_FRAME_PIPE, "frame pipe took %llu us",
                  static_cast<unsigned long long>(pipe_us));

        if (!wide_frame.valid && !tele_frame.valid) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
    }
}

}  // namespace cam::application
