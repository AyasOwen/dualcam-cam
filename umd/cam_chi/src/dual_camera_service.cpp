#include "cam_chi/dual_camera_service.hpp"

#include <pthread.h>

#include <chrono>

#include "cam_logger.hpp"

namespace cam::application {

DualCameraService::DualCameraService(
    std::shared_ptr<ports::ICameraSource> wide_source,
    std::shared_ptr<ports::ICameraSource> tele_source,
    std::shared_ptr<ports::IConfigProvider> config_provider,
    std::shared_ptr<ports::IKmdControl> kmd_control,
    std::shared_ptr<ports::IFrameComposer> frame_composer)
    : sync_engine_(std::make_shared<kmd_sync::FrameSyncEngine>(
          std::move(wide_source), std::move(tele_source))),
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
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "DualCameraService::ReloadConfig");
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
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "DualCameraService::Initialize");
    wide_profile_ = wide_profile;
    tele_profile_ = tele_profile;

    CamResult cfg_res = ReloadConfig();
    if (CAM_FAILED(cfg_res)) {
        UMD_LOG(UMD_LOG_STATUS, "using default LogMask settings due to config load error (%s)",
                CamResultToStr(cfg_res));
    }

    if (!sync_engine_ || !frame_composer_) {
        UMD_LOG_ERR(UMD_LOG_STATUS, CAM_RESULT_E_INVALID_PARAM, "missing required port");
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CamResult conf_res = sync_engine_->Configure(wide_profile_, tele_profile_);
    if (CAM_FAILED(conf_res)) {
        return conf_res;
    }

    CamResult start_res = sync_engine_->Start();
    if (CAM_FAILED(start_res)) {
        UMD_LOG_ERR(UMD_LOG_STATUS, start_res, "FrameSyncEngine failed to start both sensors");
        return start_res;
    }

    if (CAM_IS_DEGRADED(start_res)) {
        degraded_.store(true, std::memory_order_relaxed);
        UMD_LOG(UMD_LOG_STATUS, "running in DEGRADED single-camera mode");
        return CAM_RESULT_E_DEGRADED;
    }

    degraded_.store(false, std::memory_order_relaxed);
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetPowerMode(domain::SensorPowerMode mode) {
    if (!sync_engine_) return CAM_RESULT_E_NOT_READY;
    CamResult res = sync_engine_->SetPowerMode(mode);
    degraded_.store(CAM_IS_DEGRADED(res), std::memory_order_relaxed);
    return res;
}

domain::SensorPowerMode DualCameraService::GetPowerMode() const {
    return sync_engine_ ? sync_engine_->GetPowerMode() : domain::SensorPowerMode::DUAL_SYNC;
}

CamResult DualCameraService::Start() {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "DualCameraService::Start");
    if (running_.exchange(true)) {
        return CAM_RESULT_SUCCESS;
    }
    request_thread_ = std::thread(&DualCameraService::RequestLoop, this);
    UMD_LOG(UMD_LOG_STATUS, "DualCameraService CHI request thread started");
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::Stop() {
    if (!running_.exchange(false)) {
        if (sync_engine_) (void)sync_engine_->Stop();
        return CAM_RESULT_SUCCESS;
    }
    if (request_thread_.joinable()) {
        request_thread_.join();
    }
    if (sync_engine_) {
        (void)sync_engine_->Stop();
    }
    UMD_LOG(UMD_LOG_STATUS, "DualCameraService stopped");
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::ProcessRequest(const domain::CaptureRequest& req,
                                            domain::CaptureResult& out_result) {
    CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "CHI::ProcessRequest");
    const uint64_t t0 = NowUs();
    out_result = domain::CaptureResult{};
    out_result.request_id = req.request_id;

    // Reserve CamX-style fence/dependency handshake for downstream algo nodes
    auto acquire_fence = std::make_shared<core::CamFence>(req.request_id, "acquire_sync");
    core::NodeDependency compose_dep{"ComposeNode", {acquire_fence}, nullptr};

    CamResult sync_res = sync_engine_->AcquireSyncedFrame(req.timeout_ms, out_result.frame);
    out_result.frame.request_id = req.request_id;
    (void)acquire_fence->Signal(sync_res);

    CamResult dep_res = compose_dep.WaitAll(req.timeout_ms);
    if (CAM_FAILED(dep_res)) {
        out_result.status = dep_res;
        out_result.process_latency_us = NowUs() - t0;
        return dep_res;
    }

    out_result.status = sync_res;
    out_result.process_latency_us = NowUs() - t0;
    return sync_res;
}

domain::OverrideSettings DualCameraService::GetCurrentSettings() const {
    std::lock_guard<std::mutex> lock(settings_mutex_);
    return settings_;
}

domain::SyncStats DualCameraService::GetSyncStats() const {
    return sync_engine_ ? sync_engine_->GetStats() : domain::SyncStats{};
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

void DualCameraService::RequestLoop() {
    (void)::pthread_setname_np(::pthread_self(), "CHI_ReqPipe");

    while (running_.load(std::memory_order_relaxed)) {
        domain::CaptureRequest req{};
        req.request_id = next_request_id_.fetch_add(1, std::memory_order_relaxed);
        req.desired_mode = GetPowerMode();
        req.timeout_ms = 60;

        domain::CaptureResult res{};
        CamResult proc_res = ProcessRequest(req, res);
        if (CAM_FAILED(proc_res)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        // Qualcomm-style UMD output frame pulse needle (0 -> request_id -> 0)
        {
            CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE, "UMD_FrameOut", req.request_id);
            CAM_TRACE_SCOPE_FMT(TRACE_MASK_FRAME_PIPE,
                                "UMD_FrameOut #%llu (W#%llu T#%llu dt=%.1fms)",
                                static_cast<unsigned long long>(req.request_id),
                                static_cast<unsigned long long>(res.frame.wide.seq),
                                static_cast<unsigned long long>(res.frame.tele.seq),
                                static_cast<double>(res.frame.phase_delta_us) / 1000.0);
        }

        const auto& st = res.frame.stats;
        std::vector<uint8_t> dual_buf;
        std::vector<uint8_t> wide_buf;
        std::vector<uint8_t> tele_buf;

        const int tile_w = 640;
        const int tile_h = 360;

        CamResult c_res = CAM_RESULT_E_FAILED;
        {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "CHI::ProcessResult_Encode");
            c_res = frame_composer_->ComposeDualJpeg(
                res.frame.wide, res.frame.tele, st.wide_fps, st.tele_fps,
                tile_w, tile_h, dual_buf);
            if (res.frame.wide.valid) {
                (void)frame_composer_->EncodeSingleJpeg(
                    res.frame.wide, wide_profile_.label, st.wide_fps, tile_w, tile_h, wide_buf);
            }
            if (res.frame.tele.valid) {
                (void)frame_composer_->EncodeSingleJpeg(
                    res.frame.tele, tele_profile_.label, st.tele_fps, tile_w, tile_h, tele_buf);
            }
        }

        if (CAM_SUCCEEDED(c_res)) {
            std::lock_guard<std::mutex> lock(jpeg_mutex_);
            dual_jpeg_ = std::move(dual_buf);
            if (!wide_buf.empty()) wide_jpeg_ = std::move(wide_buf);
            if (!tele_buf.empty()) tele_jpeg_ = std::move(tele_buf);
        }
    }
}

}  // namespace cam::application
