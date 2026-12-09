#include "cam_chi/dual_camera_service.hpp"

#include <pthread.h>

#include <chrono>
#include <cstdio>
#include <ctime>

#include "cam_logger.hpp"

namespace cam::application {

DualCameraService::DualCameraService(
    std::shared_ptr<ports::ICameraSource> wide_source,
    std::shared_ptr<ports::ICameraSource> tele_source,
    std::shared_ptr<ports::IConfigProvider> config_provider,
    std::shared_ptr<ports::IKmdControl> kmd_control,
    std::shared_ptr<ports::IFrameComposer> frame_composer,
    std::string capture_root_dir)
    : sync_engine_(std::make_shared<kmd_sync::FrameSyncEngine>(
          std::move(wide_source), std::move(tele_source))),
      config_provider_(std::move(config_provider)),
      kmd_control_(std::move(kmd_control)),
      frame_composer_(std::move(frame_composer)),
      capture_root_dir_(std::move(capture_root_dir)) {}

DualCameraService::~DualCameraService() {
    (void)Stop();
}

uint64_t DualCameraService::NowUs() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

std::string DualCameraService::NowTimestamp() {
    const std::time_t tt = std::chrono::system_clock::to_time_t(
        std::chrono::system_clock::now());
    std::tm tm_now{};
    localtime_r(&tt, &tm_now);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d",
                  tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
                  tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);
    return std::string(buf);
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

    // Register Qualcomm CamX-style Multi-Stream topology on the pure NV12 Pipeline
    auto preview_stream = pipeline_.AddStream(
        domain::StreamConfig{0, domain::StreamType::PREVIEW, domain::PixelFormat::NV12,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "PreviewStream"},
        true);
    preview_stream->SetConsumer([this](const std::shared_ptr<domain::SyncedDualFrame>& f) -> CamResult {
        // Zero-copy pointer swap (<1us)
        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_frame_ = f;
        return CAM_RESULT_SUCCESS;
    });

    (void)pipeline_.AddStream(
        domain::StreamConfig{1, domain::StreamType::SNAPSHOT, domain::PixelFormat::NV12,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "SnapshotStream"},
        false);

    auto video_stream = pipeline_.AddStream(
        domain::StreamConfig{2, domain::StreamType::VIDEO, domain::PixelFormat::NV12,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "VideoStream"},
        false);
    video_stream->SetConsumer([this](const std::shared_ptr<domain::SyncedDualFrame>& f) -> CamResult {
        // Zero-copy shared_ptr push to dedicated disk writer thread
        auto ptr = f;
        return video_queue_.PushDropOldest(std::move(ptr));
    });

    (void)pipeline_.AddStream(
        domain::StreamConfig{3, domain::StreamType::ANALYSIS, domain::PixelFormat::NV12,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "AnalysisStream(Zoom/EIS/AI)"},
        false);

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

CamResult DualCameraService::TriggerSnapshot(SnapshotReport& out_report) {
    CAM_TRACE_SCOPE(TRACE_MASK_PIPELINE, "CHI::SnapshotStream_Capture");
    out_report = SnapshotReport{};

    // Arm snapshot stream momentarily for status/accounting without touching PreviewStream
    (void)pipeline_.SetStreamEnabled(domain::StreamType::SNAPSHOT, true);

    std::shared_ptr<domain::SyncedDualFrame> snap;
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        snap = latest_frame_;
    }

    if (!snap || (!snap->wide.valid && !snap->tele.valid)) {
        (void)pipeline_.SetStreamEnabled(domain::StreamType::SNAPSHOT, false);
        return CAM_RESULT_E_NOT_READY;
    }

    const std::string dir = capture_root_dir_ + "/snapshot";
    const std::string ts = NowTimestamp();

    if (snap->wide.valid) {
        out_report.wide_nv12_path = dir + "/snap_" + ts + "_cam0_wide.nv12";
        out_report.wide_seq = snap->wide.seq;
        CamResult r = adapters::outbound::YuvFileStorage::SaveFrameNv12(
            snap->wide, out_report.wide_nv12_path);
        if (CAM_FAILED(r)) {
            UMD_LOG_ERR(UMD_LOG_PIPELINE, r, "failed to save Wide NV12 snapshot");
        }
    }

    if (snap->tele.valid) {
        out_report.tele_nv12_path = dir + "/snap_" + ts + "_cam1_tele.nv12";
        out_report.tele_seq = snap->tele.seq;
        CamResult r = adapters::outbound::YuvFileStorage::SaveFrameNv12(
            snap->tele, out_report.tele_nv12_path);
        if (CAM_FAILED(r)) {
            UMD_LOG_ERR(UMD_LOG_PIPELINE, r, "failed to save Tele NV12 snapshot");
        }
    }

    std::vector<uint8_t> jpg;
    if (frame_composer_ &&
        CAM_SUCCEEDED(frame_composer_->ComposeDualJpeg(
            snap->wide, snap->tele, snap->stats.wide_fps, snap->stats.tele_fps,
            640, 360, jpg))) {
        out_report.dual_jpg_path = dir + "/snap_" + ts + "_dual.jpg";
        (void)adapters::outbound::YuvFileStorage::SaveBytes(jpg, out_report.dual_jpg_path);
    }

    out_report.phase_delta_us = snap->phase_delta_us;
    (void)pipeline_.SetStreamEnabled(domain::StreamType::SNAPSHOT, false);

    UMD_LOG(UMD_LOG_PIPELINE, "Snapshot captured: W#%llu (%s) T#%llu (%s) dt=%.2fms",
            static_cast<unsigned long long>(out_report.wide_seq),
            out_report.wide_nv12_path.c_str(),
            static_cast<unsigned long long>(out_report.tele_seq),
            out_report.tele_nv12_path.c_str(),
            static_cast<double>(out_report.phase_delta_us) / 1000.0);
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetVideoStreamEnabled(bool enable, std::string* out_prefix) {
    CAM_TRACE_SCOPE(TRACE_MASK_PIPELINE, "CHI::SetVideoStreamEnabled");
    if (enable) {
        if (video_recorder_.IsRecording()) {
            if (out_prefix) *out_prefix = video_recorder_.GetOutputPrefix();
            return CAM_RESULT_SUCCESS;
        }
        CamResult r = video_recorder_.Start(
            capture_root_dir_ + "/video",
            wide_profile_.width, wide_profile_.height, wide_profile_.fps);
        if (CAM_FAILED(r)) {
            UMD_LOG_ERR(UMD_LOG_PIPELINE, r, "failed to start VIDEO_STREAM recorder");
            return r;
        }
        video_queue_.Reset();
        video_writer_running_.store(true);
        video_writer_thread_ = std::thread(&DualCameraService::VideoWriterLoop, this);
        (void)pipeline_.SetStreamEnabled(domain::StreamType::VIDEO, true);
        if (out_prefix) *out_prefix = video_recorder_.GetOutputPrefix();
        return CAM_RESULT_SUCCESS;
    }

    // Disable video stream cleanly while PreviewStream keeps running!
    (void)pipeline_.SetStreamEnabled(domain::StreamType::VIDEO, false);
    if (video_writer_running_.exchange(false)) {
        video_queue_.Close();
        if (video_writer_thread_.joinable()) {
            video_writer_thread_.join();
        }
    }
    if (out_prefix) *out_prefix = video_recorder_.GetOutputPrefix();
    return video_recorder_.Stop();
}

void DualCameraService::VideoWriterLoop() {
    (void)::pthread_setname_np(::pthread_self(), "CHI_VideoRec");
    while (video_writer_running_.load(std::memory_order_relaxed)) {
        std::shared_ptr<domain::SyncedDualFrame> f;
        CamResult r = video_queue_.PopWait(f, 50);
        if (CAM_SUCCEEDED(r) && f) {
            CAM_TRACE_SCOPE(TRACE_MASK_PIPELINE, "VideoStream::WriteNV12");
            (void)video_recorder_.WriteDualFrame(*f);
        }
    }
}

std::vector<core::StreamStatus> DualCameraService::GetStreamStatuses() const {
    return pipeline_.GetStreamStatuses();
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
    UMD_LOG(UMD_LOG_STATUS, "DualCameraService CHI request thread started (pure NV12 pipeline)");
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::Stop() {
    (void)SetVideoStreamEnabled(false);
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

    auto acquire_fence = std::make_shared<core::CamFence>(req.request_id, "acquire_sync");
    core::NodeDependency dispatch_dep{"PipelineDispatchNode", {acquire_fence}, nullptr};

    CamResult sync_res = sync_engine_->AcquireSyncedFrame(req.timeout_ms, out_result.frame);
    out_result.frame.request_id = req.request_id;
    (void)acquire_fence->Signal(sync_res);

    CamResult dep_res = dispatch_dep.WaitAll(req.timeout_ms);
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
    std::shared_ptr<domain::SyncedDualFrame> frame;
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        frame = latest_frame_;
    }
    if (!frame || !frame_composer_) {
        return CAM_RESULT_E_NOT_READY;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Preview::EncodeJpegOnDemand");
    const int tile_w = 640;
    const int tile_h = 360;
    const auto& st = frame->stats;

    if (mode == domain::PreviewMode::WIDE_ONLY) {
        return frame_composer_->EncodeSingleJpeg(
            frame->wide, wide_profile_.label, st.wide_fps, tile_w, tile_h, out_jpeg);
    }
    if (mode == domain::PreviewMode::TELE_ONLY) {
        return frame_composer_->EncodeSingleJpeg(
            frame->tele, tele_profile_.label, st.tele_fps, tile_w, tile_h, out_jpeg);
    }
    return frame_composer_->ComposeDualJpeg(
        frame->wide, frame->tele, st.wide_fps, st.tele_fps, tile_w, tile_h, out_jpeg);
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
            continue;
        }

        // Wrap once (move, zero pixel copy) and dispatch zero-copy shared_ptr through CamPipeline
        auto frame_ptr = std::make_shared<domain::SyncedDualFrame>(std::move(res.frame));
        {
            CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE, "UMD_FrameOut", req.request_id);
            CAM_TRACE_SCOPE_FMT(TRACE_MASK_FRAME_PIPE,
                                "UMD_FrameOut #%llu (NV12 W#%llu T#%llu dt=%.1fms)",
                                static_cast<unsigned long long>(req.request_id),
                                static_cast<unsigned long long>(frame_ptr->wide.seq),
                                static_cast<unsigned long long>(frame_ptr->tele.seq),
                                static_cast<double>(frame_ptr->phase_delta_us) / 1000.0);
            (void)pipeline_.Dispatch(frame_ptr);
        }
    }
}

}  // namespace cam::application
