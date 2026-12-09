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
    std::string capture_root_dir,
    size_t pipeline_depth)
    : sync_engine_(std::make_shared<kmd_sync::FrameSyncEngine>(
          std::move(wide_source), std::move(tele_source))),
      config_provider_(std::move(config_provider)),
      kmd_control_(std::move(kmd_control)),
      frame_composer_(std::move(frame_composer)),
      capture_root_dir_(std::move(capture_root_dir)),
      pipeline_depth_(pipeline_depth > 0 ? pipeline_depth : kDefaultPipelineDepth) {}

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

CamResult DualCameraService::ProcessRequest(
    const domain::CaptureRequest& req,
    std::shared_ptr<core::CamFence>* out_complete_fence) {
    // True CamX non-blocking submission (<50us): NEVER blocks waiting for hardware!
    CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "CHI::ProcessRequest");

    InFlightRequest entry{};
    entry.req = req;
    entry.submit_ts_us = NowUs();
    entry.acquire_fence = std::make_shared<core::CamFence>(req.request_id, "acquire_sync");
    entry.complete_fence = std::make_shared<core::CamFence>(req.request_id, "result_done");

    size_t depth_now = 0;
    {
        std::lock_guard<std::mutex> lock(inflight_mtx_);
        if (inflight_q_.size() >= pipeline_depth_) {
            return CAM_RESULT_E_BUSY;
        }
        inflight_q_.push_back(entry);
        depth_now = inflight_q_.size();
    }
    inflight_has_req_cv_.notify_one();

    CAM_TRACE_COUNTER(TRACE_MASK_PIPELINE, "InFlight_Req_Depth", depth_now);
    if (out_complete_fence) {
        *out_complete_fence = entry.complete_fence;
    }
    return CAM_RESULT_SUCCESS;
}

void DualCameraService::SetResultCallback(ResultCallback cb) {
    std::lock_guard<std::mutex> lock(cb_mtx_);
    result_cb_ = std::move(cb);
}

size_t DualCameraService::InFlightCount() const {
    std::lock_guard<std::mutex> lock(inflight_mtx_);
    return inflight_q_.size();
}

CamResult DualCameraService::Start() {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "DualCameraService::Start");
    if (running_.exchange(true)) {
        return CAM_RESULT_SUCCESS;
    }
    result_thread_ = std::thread(&DualCameraService::ResultDispatchLoop, this);
    submit_thread_ = std::thread(&DualCameraService::SubmitFeederLoop, this);
    UMD_LOG(UMD_LOG_STATUS,
            "DualCameraService started (CamX async pipeline depth=%zu, pure NV12)",
            pipeline_depth_);
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::Stop() {
    (void)SetVideoStreamEnabled(false);
    if (!running_.exchange(false)) {
        if (sync_engine_) (void)sync_engine_->Stop();
        return CAM_RESULT_SUCCESS;
    }
    inflight_has_req_cv_.notify_all();
    inflight_has_slot_cv_.notify_all();
    if (submit_thread_.joinable()) {
        submit_thread_.join();
    }
    if (result_thread_.joinable()) {
        result_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(inflight_mtx_);
        while (!inflight_q_.empty()) {
            inflight_q_.front().complete_fence->Signal(CAM_RESULT_E_NOT_READY);
            inflight_q_.pop_front();
        }
    }
    if (sync_engine_) {
        (void)sync_engine_->Stop();
    }
    UMD_LOG(UMD_LOG_STATUS, "DualCameraService stopped");
    return CAM_RESULT_SUCCESS;
}

void DualCameraService::SubmitFeederLoop() {
    (void)::pthread_setname_np(::pthread_self(), "CHI_ReqSubmit");

    while (running_.load(std::memory_order_relaxed)) {
        {
            std::unique_lock<std::mutex> lock(inflight_mtx_);
            inflight_has_slot_cv_.wait(lock, [this]() {
                return inflight_q_.size() < pipeline_depth_ || !running_.load();
            });
            if (!running_.load()) break;
        }

        domain::CaptureRequest req{};
        req.request_id = next_request_id_.fetch_add(1, std::memory_order_relaxed);
        req.desired_mode = GetPowerMode();
        req.timeout_ms = 60;

        (void)ProcessRequest(req);
    }
}

void DualCameraService::ProcessResult(const InFlightRequest& inflight,
                                      CamResult sync_status,
                                      std::shared_ptr<domain::SyncedDualFrame> frame_ptr) {
    // Non-blocking async result completion callback (<50us)!
    CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "CHI::ProcessResult");

    (void)inflight.acquire_fence->Signal(sync_status);

    core::NodeDependency result_dep{"ResultDispatchNode", {inflight.acquire_fence}, inflight.complete_fence};
    CamResult dep_res = result_dep.WaitAll(5);
    CamResult final_status = CAM_FAILED(dep_res) ? dep_res : sync_status;

    if (!CAM_FAILED(final_status) && frame_ptr) {
        frame_ptr->request_id = inflight.req.request_id;
        CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE, "UMD_FrameOut", inflight.req.request_id);
        (void)pipeline_.Dispatch(frame_ptr);
    }

    result_dep.SignalOut(final_status);

    ResultCallback cb;
    {
        std::lock_guard<std::mutex> lock(cb_mtx_);
        cb = result_cb_;
    }
    if (cb) {
        domain::CaptureResult res{};
        res.request_id = inflight.req.request_id;
        res.status = final_status;
        if (frame_ptr) res.frame = *frame_ptr;
        res.process_latency_us = NowUs() - inflight.submit_ts_us;
        cb(res);
    }
}

void DualCameraService::ResultDispatchLoop() {
    (void)::pthread_setname_np(::pthread_self(), "CHI_ResultPipe");

    while (running_.load(std::memory_order_relaxed)) {
        // 1. Wait until at least one InFlightRequest exists
        InFlightRequest inflight{};
        {
            std::unique_lock<std::mutex> lock(inflight_mtx_);
            inflight_has_req_cv_.wait(lock, [this]() {
                return !inflight_q_.empty() || !running_.load();
            });
            if (!running_.load()) break;
            inflight = inflight_q_.front();
        }

        // 2. Sleep cleanly until event-driven FrameSync::Evaluate pushes a matched pair
        std::shared_ptr<domain::SyncedDualFrame> frame_ptr;
        CamResult sync_res = sync_engine_->PopReadySyncedFrame(
            inflight.req.timeout_ms, frame_ptr);

        // 3. Pop completed InFlightRequest & wake submitter immediately to keep depth=4
        size_t depth_after = 0;
        {
            std::lock_guard<std::mutex> lock(inflight_mtx_);
            if (!inflight_q_.empty()) {
                inflight_q_.pop_front();
            }
            depth_after = inflight_q_.size();
        }
        inflight_has_slot_cv_.notify_one();
        CAM_TRACE_COUNTER(TRACE_MASK_PIPELINE, "InFlight_Req_Depth", depth_after);

        // 4. Fire non-blocking ProcessResult (<50us)
        ProcessResult(inflight, sync_res, CAM_FAILED(sync_res) ? nullptr : std::move(frame_ptr));
    }
}

CamResult DualCameraService::TriggerSnapshot(SnapshotReport& out_report) {
    CAM_TRACE_SCOPE(TRACE_MASK_PIPELINE, "CHI::SnapshotStream_Capture");
    out_report = SnapshotReport{};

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

}  // namespace cam::application
