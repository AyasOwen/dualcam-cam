#include "cam_chi/dual_camera_service.hpp"
#include "cam_core/thread_affinity.hpp"

#include <malloc.h>
#include <pthread.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "chi_pixel_utils.hpp"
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
          wide_source, tele_source)),
      wide_source_(std::move(wide_source)),
      tele_source_(tele_source),
      three_a_sync_(std::make_unique<ThreeASyncController>(std::move(tele_source))),
      scene_analyzer_(std::make_unique<SceneAnalyzer>()),
      photo_capture_(std::make_unique<PhotoCaptureService>(capture_root_dir)),
      zoom_sat_(std::make_unique<ZoomSatController>()),
      tele_lsc_(std::make_unique<ColorShadingCorrector>()),
      config_provider_(std::move(config_provider)),
      kmd_control_(std::move(kmd_control)),
      frame_composer_(std::move(frame_composer)),
      capture_root_dir_(std::move(capture_root_dir)),
      pipeline_depth_(pipeline_depth == 0U ? kDefaultPipelineDepth : (pipeline_depth > 8U ? 8U : pipeline_depth)),
      inflight_q_diag_("InFlightReqQ", pipeline_depth_, false),
      preview_frame_pool_(std::make_shared<PreviewFrameBufferPool>(5U)) {
    if (three_a_sync_) {
        three_a_sync_->SetMasterSource(wide_source_);
    }
    if (photo_capture_) {
        photo_capture_->SetFrameHolderDiag(&frame_holder_diag_);
    }
}

DualCameraService::~DualCameraService() {
    (void)Stop();
    {
        std::lock_guard<std::mutex> plock(preview_frame_mtx_);
        latest_preview_frame_.reset();
    }
    if (preview_frame_pool_) {
        preview_frame_pool_->Shutdown();
    }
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
    cam::LogManager::Instance().SetUmdVerboseMask(loaded.umd_verbose_mask);
    cam::LogManager::Instance().SetTraceMask(loaded.trace_mask);
    hal3_summary_every_n_.store(loaded.hal3_summary_every_n, std::memory_order_relaxed);

    if (scene_analyzer_) {
        scene_analyzer_->SetEnabled(loaded.scene_enable);
        scene_analyzer_->SetHighlightAeEnabled(loaded.scene_highlight_ae_enable);
        scene_analyzer_->SetEvalHz(loaded.scene_eval_hz);
        scene_analyzer_->SetGlareMode(loaded.glare_mode);
        scene_analyzer_->SetGlareOverlay(loaded.glare_overlay);
    }
    if (three_a_sync_) {
        three_a_sync_->SetMaxSlewEvPerStep(loaded.three_a_slew_ev_per_step);
        three_a_sync_->SetPreferExposureOverIspGain(loaded.three_a_prefer_exp_over_isp_gain);
        three_a_sync_->SetSlaveSaturationGain(loaded.tele_hw_ccm_sat_gain);
        three_a_sync_->SetExpectedFovScale(loaded.sat_default_scale);
        if (loaded.three_a_initial_sens_ratio >= 0.25f) {
            three_a_sync_->SetInitialSensRatio(loaded.three_a_initial_sens_ratio);
        }
    }
    if (photo_capture_) {
        photo_capture_->SetDefaultMode(loaded.photo_mode);
    }
    shadow_toe_enable_.store(loaded.shadow_toe_enable, std::memory_order_relaxed);
    shadow_toe_strength_.store(loaded.shadow_toe_strength, std::memory_order_relaxed);
    if (zoom_sat_) {
        (void)zoom_sat_->SetSmoothDurationMs(loaded.zoom_smooth_ms);
        (void)zoom_sat_->SetAntiGhostEnabled(loaded.zoom_anti_ghost);
        (void)zoom_sat_->SetColorMatchEnabled(loaded.sat_color_match);
        (void)zoom_sat_->SetZoomDenoiseEnabled(loaded.zoom_denoise_enable);
        zoom_sat_->SetZoomDenoiseParams(loaded.zoom_denoise_start, loaded.zoom_denoise_strength);
        zoom_sat_->SetCenterFusionEnabled(loaded.sat_center_fusion);
        zoom_sat_->SetZoomTnrEnabled(loaded.zoom_tnr_enable);
        zoom_sat_->SetZoomTnrStrength(loaded.zoom_tnr_strength);
        zoom_sat_->SetShadowToeParams(loaded.shadow_toe_enable, loaded.shadow_toe_strength * 0.6f);
        zoom_sat_->SetMaxZoom(loaded.sat_max_zoom);
        zoom_sat_->SetDefaultOpticalScale(loaded.sat_default_scale);
        zoom_sat_->SetLensProfileName(loaded.tele_lens_profile);
        (void)zoom_sat_->LoadStereoCalibration(loaded.stereo_calib_path);
        (void)zoom_sat_->SetPowerSaveEnabled(loaded.sat_power_save);
        zoom_sat_->SetCooldownMs(loaded.sat_cooldown_ms);
    }
    if (tele_lsc_) {
        tele_lsc_->SetEnabled(loaded.tele_lsc_enable);
        tele_lsc_->SetChromaSmoothEnabled(loaded.tele_lsc_chroma_smooth);
        if (!loaded.tele_lsc_lut_path.empty()) {
            (void)tele_lsc_->SetLutPathAndReload(loaded.tele_lsc_lut_path);
        }
        if (loaded.tele_lsc_black_floor >= 0.0f && loaded.tele_lsc_sat_gain > 0.0f) {
            tele_base_black_floor_ = loaded.tele_lsc_black_floor;
            tele_base_sat_gain_ = loaded.tele_lsc_sat_gain;
            last_applied_tele_bf_ = loaded.tele_lsc_black_floor;
            tele_lsc_->SetToneParams(loaded.tele_lsc_black_floor, loaded.tele_lsc_sat_gain, false);
        }
    }
    isp_auto_denoise_.store(loaded.isp_auto_denoise, std::memory_order_relaxed);
    isp_denoise_mode_.store(loaded.isp_denoise_mode, std::memory_order_relaxed);
    isp_base_denoise_.store(loaded.isp_denoise_strength, std::memory_order_relaxed);
    isp_base_edge_enhance_.store(loaded.isp_edge_enhance_strength, std::memory_order_relaxed);
    isp_raw_ob_auto_.store(loaded.isp_raw_ob_auto, std::memory_order_relaxed);
    isp_raw_ob_max_delta_.store(loaded.isp_raw_ob_max_delta, std::memory_order_relaxed);
    isp_defog_amount_.store(loaded.isp_defog_amount, std::memory_order_relaxed);
    last_isp_adapt_us_.store(0, std::memory_order_relaxed);
    has_wide_isp_tuning_ = false;
    has_tele_isp_tuning_ = false;
    hq_fps_degraded_ = false;
    hq_low_fps_streak_ = 0;

    domain::SensorIspTuning init_isp{};
    init_isp.denoise_mode = (loaded.isp_denoise_mode == domain::IspDenoiseMode::AUTO)
                                ? domain::IspDenoiseMode::HIGH_QUALITY
                                : loaded.isp_denoise_mode;
    init_isp.denoise_strength = loaded.isp_denoise_strength;
    init_isp.edge_enhance_strength = loaded.isp_edge_enhance_strength;
    init_isp.defog_enable = (loaded.isp_defog_amount > 0.005f);
    init_isp.defog_amount = loaded.isp_defog_amount;
    if (wide_source_) {
        wide_source_->SetLazyStillStream(loaded.lazy_still_stream);
        (void)wide_source_->SetIspTuning(init_isp);
        last_wide_isp_tuning_ = init_isp;
        has_wide_isp_tuning_ = true;
    }
    if (tele_source_) {
        tele_source_->SetLazyStillStream(loaded.lazy_still_stream);
        (void)tele_source_->SetIspTuning(init_isp);
        last_tele_isp_tuning_ = init_isp;
        has_tele_isp_tuning_ = true;
        if (tele_source_->IsOpen() && three_a_sync_ &&
            three_a_sync_->GetMode() == domain::ThreeASyncMode::OFF) {
            (void)tele_source_->SetExposureCompensation(loaded.tele_standalone_ev_comp);
        }
    }
    const bool prev_eis_effective = IsEisEnabled();
    eis_override_enabled_.store(loaded.eis_enable, std::memory_order_release);
    if (!loaded.eis_enable) {
        // Hard master gate OFF: force runtime EIS state off (zero VPI context initialized).
        eis_runtime_enabled_.store(false, std::memory_order_release);
    }
    const bool new_eis_effective = IsEisEnabled();
    if (new_eis_effective != prev_eis_effective) {
        EisStateChangeFn cb;
        {
            std::lock_guard<std::mutex> lk(eis_hook_mtx_);
            cb = eis_state_cb_;
        }
        if (cb) {
            cb(new_eis_effective);
        }
    }

    UMD_LOG(UMD_LOG_CONFIG,
            "applied overrides: kmd=0x%04x umd=0x%05x verb=0x%05x trace=0x%04x hal3EveryN=%u scene=%d hiAE=%d evalHz=%u slewEV=%.2f | lens=%s scale=%.2fx maxZ=%.1fx colorMatch=%d ispMode=%s expFirst=%d rawObAuto=%d defog=%.2f",
            loaded.kmd_log_mask, loaded.umd_log_mask, loaded.umd_verbose_mask,
            loaded.trace_mask, loaded.hal3_summary_every_n,
            loaded.scene_enable ? 1 : 0, loaded.scene_highlight_ae_enable ? 1 : 0,
            loaded.scene_eval_hz, static_cast<double>(loaded.three_a_slew_ev_per_step),
            loaded.tele_lens_profile.empty() ? "custom" : loaded.tele_lens_profile.c_str(),
            static_cast<double>(loaded.sat_default_scale),
            static_cast<double>(loaded.sat_max_zoom),
            loaded.sat_color_match ? 1 : 0,
            domain::IspDenoiseModeToStr(loaded.isp_denoise_mode),
            loaded.three_a_prefer_exp_over_isp_gain ? 1 : 0,
            loaded.isp_raw_ob_auto ? 1 : 0,
            static_cast<double>(loaded.isp_defog_amount));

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
    {
        std::lock_guard<std::mutex> flock(format_mtx_);
        wide_profile_ = wide_profile;
        tele_profile_ = tele_profile;
    }

    CamResult cfg_res = ReloadConfig();
    if (CAM_FAILED(cfg_res)) {
        UMD_LOG(UMD_LOG_STATUS, "using default LogMask settings due to config load error (%s)",
                CamResultToStr(cfg_res));
    }
    if (tele_lsc_ && !tele_lsc_->IsCalibrated()) {
        (void)tele_lsc_->LoadFromFile();
    }

    if (!sync_engine_ || !frame_composer_) {
        UMD_LOG_ERR(UMD_LOG_STATUS, CAM_RESULT_E_INVALID_PARAM, "missing required port");
        return CAM_RESULT_E_INVALID_PARAM;
    }

    // Register Qualcomm CamX-style Multi-Stream topology with configured pixel format
    const domain::PixelFormat stream_fmt = wide_profile_.pixel_format;
    auto preview_stream = pipeline_.AddStream(
        domain::StreamConfig{0, domain::StreamType::PREVIEW, stream_fmt,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "PreviewStream"},
        true);
    preview_stream->SetConsumer([this](const std::shared_ptr<domain::SyncedDualFrame>& f) -> CamResult {
        // Hold clean pre-burst 0EV frame in latest_frame_ across the ~50ms AEB burst + 180ms
        // IMX219 I2C pipeline flush so preview never flashes dark/bright (while 60fps pipeline keeps running!)
        const bool hold_preview =
            aeb_active_.load(std::memory_order_relaxed) ||
            (NowUs() < aeb_preview_hold_until_us_.load(std::memory_order_relaxed));
        if (!hold_preview) {
            {
                std::lock_guard<std::mutex> lock(frame_mutex_);
                latest_frame_ = f;
            }
            if (HasPreviewDemand()) {
                const bool handoff_dropped = preview_handoff_q_.PushDropOldest(f);
                if (handoff_dropped && core::IsBufqDiagEnabled()) {
                    frame_holder_diag_.LogNoBufferDrop(
                        "StreamDispatch->PreviewHandoffQ", "PREVIEW_HANDOFF_DROP_OLDEST",
                        0U, frame_holder_diag_.InFlight(), preview_handoff_q_.DroppedCount());
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (preview_render_sleeping_.load(std::memory_order_relaxed)) {
                    std::lock_guard<std::mutex> lk(preview_render_cv_mtx_);
                    preview_render_cv_.notify_one();
                }
            }
            if (photo_capture_) {
                photo_capture_->PushZslFrame(f);
            }
        }
        return CAM_RESULT_SUCCESS;
    });

    (void)pipeline_.AddStream(
        domain::StreamConfig{1, domain::StreamType::SNAPSHOT, stream_fmt,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "SnapshotStream"},
        false);

    auto video_stream = pipeline_.AddStream(
        domain::StreamConfig{2, domain::StreamType::VIDEO, stream_fmt,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "VideoStream"},
        false);
    video_stream->SetConsumer([this](const std::shared_ptr<domain::SyncedDualFrame>& f) -> CamResult {
        auto ptr = f;
        return video_queue_.PushDropOldest(std::move(ptr), nullptr, "VideoStream");
    });

    (void)pipeline_.AddStream(
        domain::StreamConfig{3, domain::StreamType::ANALYSIS, stream_fmt,
                             wide_profile_.width, wide_profile_.height, wide_profile_.fps,
                             "AnalysisStream(Zoom/EIS/AI)"},
        false);

    InitNodeFactoryAndTopology();

    CamResult conf_res = sync_engine_->Configure(wide_profile_, tele_profile_);
    if (CAM_FAILED(conf_res)) {
        return conf_res;
    }

    // Boot directly into SINGLE_WIDE when satPowerSave is enabled (saves ~50% CPU & ~150MB nvargus RAM)
    {
        bool power_save = true;
        {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            power_save = settings_.sat_power_save;
        }
        if (power_save) {
            (void)sync_engine_->SetPowerMode(domain::SensorPowerMode::SINGLE_WIDE);
        }
    }

    CamResult start_res = sync_engine_->Start();
    if (CAM_FAILED(start_res)) {
        UMD_LOG_ERR(UMD_LOG_STATUS, start_res, "FrameSyncEngine failed to start both sensors");
        return start_res;
    }

    if (CAM_IS_DEGRADED(start_res)) {
        degraded_.store(true, std::memory_order_relaxed);
        UMD_LOG_WARN(UMD_LOG_STATUS, "running in DEGRADED single-camera mode");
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
    bool busy = false;
    {
        std::lock_guard<std::mutex> lock(inflight_mtx_);
        if (inflight_q_.size() >= pipeline_depth_) {
            depth_now = inflight_q_.size();
            busy = true;
        } else {
            inflight_q_.push_back(entry);
            depth_now = inflight_q_.size();
        }
    }
    if (busy) {
        if (core::IsBufqDiagEnabled()) {
            inflight_q_diag_.LogNoBufferDrop(
                "ProcessRequest", "INFLIGHT_QUEUE_FULL_BUSY", 0U, depth_now);
        }
        return CAM_RESULT_E_BUSY;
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

void DualCameraService::SetPreviewFrameCallback(PreviewFrameCallback cb) {
    std::lock_guard<std::mutex> lock(preview_cb_mtx_);
    has_preview_frame_cb_.store(static_cast<bool>(cb), std::memory_order_release);
    preview_frame_cb_ = std::move(cb);
}

void DualCameraService::SetNativePreviewSlotAcquirer(NativePreviewSlotAcquirer acquirer) {
    std::lock_guard<std::mutex> lock(preview_cb_mtx_);
    native_preview_acquirer_ = std::move(acquirer);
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
    first_frame_seen_.store(false, std::memory_order_relaxed);
    (void)drq_.Start();
    if (photo_capture_) {
        (void)photo_capture_->Start();
    }
    result_thread_ = std::thread(&DualCameraService::ResultDispatchLoop, this);
    submit_thread_ = std::thread(&DualCameraService::SubmitFeederLoop, this);
    power_thread_ = std::thread(&DualCameraService::PowerTransitionLoop, this);
    preview_render_thread_ = std::thread(&DualCameraService::PreviewRenderLoop, this);
    (void)core::EnforceProcessNonKmdAffinity();
    UMD_LOG(UMD_LOG_STATUS,
            "DualCameraService started (CamX async pipeline depth=%zu, DRQ 6-node DAG, pure NV12, mode=%s)",
            pipeline_depth_, domain::SensorPowerModeToStr(GetPowerMode()));
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::Stop() {
    (void)SetVideoStreamEnabled(false);
    (void)SetLocalPreviewRecording(false);
    if (!running_.exchange(false)) {
        JoinAllRecordingWorkers();
        (void)drq_.Stop();
        if (sync_engine_) (void)sync_engine_->Stop();
        return CAM_RESULT_SUCCESS;
    }
    if (sync_engine_) {
        sync_engine_->CancelWarmup();
    }
    power_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(preview_render_cv_mtx_);
        preview_render_cv_.notify_all();
    }
    inflight_has_req_cv_.notify_all();
    inflight_has_slot_cv_.notify_all();
    if (preview_render_thread_.joinable()) {
        preview_render_thread_.join();
    }
    preview_handoff_q_.Clear();
    if (power_thread_.joinable()) {
        power_thread_.join();
    }
    {
        std::lock_guard<std::mutex> pl(power_mtx_);
        if (pending_standby_fence_) {
            (void)pending_standby_fence_->Signal(CAM_RESULT_E_NOT_READY);
            pending_standby_fence_.reset();
        }
        has_pending_power_req_ = false;
    }
    if (submit_thread_.joinable()) {
        submit_thread_.join();
    }
    if (result_thread_.joinable()) {
        result_thread_.join();
    }
    (void)drq_.Stop();
    if (photo_capture_) {
        (void)photo_capture_->Stop();
    }
    // Join all async recording/finalization threads BEFORE releasing sensors/DMA-BUF rings
    // so no queued SyncedDualFrame or member pointer can outlive Stop()/destruction.
    JoinAllRecordingWorkers();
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

void DualCameraService::JoinAllRecordingWorkers() {
    {
        std::lock_guard<std::mutex> lk(video_rec_ctrl_mtx_);
        if (video_writer_thread_.joinable()) {
            video_writer_thread_.join();
        }
    }
    (void)video_recorder_.WaitFinalized(10000);
    {
        std::lock_guard<std::mutex> lk(preview_rec_ctrl_mtx_);
        if (preview_rec_thread_.joinable()) {
            preview_rec_thread_.join();
        }
    }
}

void DualCameraService::SubmitFeederLoop() {
    // Pin off dedicated 60fps sensor cores (Core 2=CAM0, Core 3=CAM1); moderate RT tier below ResultPipe
    (void)core::PinCurrentThreadToNonSensorCores("CHI_ReqSubmit");
    (void)core::ElevateCurrentThreadPriority("CHI_ReqSubmit", core::kReqSubmitFifoPrio, -14);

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
        // Adaptive CRM frame-drop deadline:
        //  - Steady-state: 3.3x frame period (55ms @ 60fps, 110ms @ 30fps) -> catches genuine stalls
        //    cleanly without false-dropping on OS/Argus jitter under CPU storm.
        //  - Transition-aware: relaxed to 120ms during StillStream AEB bursts, the 180ms post-AEB
        //    preview hold window, or sensor Open/Close power transitions.
        const uint64_t aeb_hold_until =
            aeb_preview_hold_until_us_.load(std::memory_order_relaxed);
        const bool in_transition =
            aeb_active_.load(std::memory_order_relaxed) ||
            (aeb_hold_until > 0ULL && NowUs() < aeb_hold_until) ||
            (sync_engine_ && sync_engine_->IsPowerTransitionActive());
        const uint64_t eff_period_us =
            sync_engine_
                ? std::max<uint64_t>(8333ULL, sync_engine_->GetEffectivePeriodUs())
                : ((wide_profile_.fps > 0) ? (1000000ULL / static_cast<uint64_t>(wide_profile_.fps)) : 16667ULL);
        req.timeout_ms = ComputeEffectiveDeadlineMs(
            eff_period_us, first_frame_seen_.load(std::memory_order_relaxed),
            in_transition, false);

        (void)ProcessRequest(req);
    }
}

namespace {

struct DualCamFrameBuildData {
    std::shared_ptr<domain::SyncedDualFrame> frame;
    domain::SensorPowerMode power_mode{domain::SensorPowerMode::SINGLE_WIDE};
    Slave3AIpcNode::MasterEvFn master_ev_cb;
    Slave3AIpcNode::PostIpcFn post_ipc_cb;
    Slave3AIpcNode::SceneActionFn scene_action_cb;
};

}  // namespace

void DualCameraService::InitNodeFactoryAndTopology() {
    if (topology_initialized_) return;

    // Register all 7 CamX ICamNodes ONCE in NodeFactory (including Hal3ResultJoin!)
    node_factory_.Register("SceneAnalysis", [this](const core::NodeBuildContext& bc) {
        auto* d = static_cast<const DualCamFrameBuildData*>(bc.user_data);
        return std::make_shared<SceneAnalysisNode>(
            scene_analyzer_.get(), d ? d->frame : nullptr, &frame_holder_diag_);
    });
    node_factory_.Register("StreamDispatch", [this](const core::NodeBuildContext& bc) {
        auto* d = static_cast<const DualCamFrameBuildData*>(bc.user_data);
        return std::make_shared<StreamDispatchNode>(
            &pipeline_, zoom_sat_.get(), &master_frame_seq_,
            d ? d->power_mode : domain::SensorPowerMode::SINGLE_WIDE,
            bc.sync_status, d ? d->frame : nullptr, &frame_holder_diag_);
    });
    node_factory_.Register("AeSync", [this](const core::NodeBuildContext& bc) {
        auto* d = static_cast<const DualCamFrameBuildData*>(bc.user_data);
        return std::make_shared<AeSyncNode>(
            three_a_sync_.get(), tele_lsc_.get(), d ? d->frame : nullptr, &frame_holder_diag_);
    });
    node_factory_.Register("AwbSync", [this](const core::NodeBuildContext&) {
        return std::make_shared<AwbSyncNode>(three_a_sync_.get());
    });
    node_factory_.Register("ZoomSatAlign", [this](const core::NodeBuildContext& bc) {
        auto* d = static_cast<const DualCamFrameBuildData*>(bc.user_data);
        return std::make_shared<ZoomSatAlignNode>(
            zoom_sat_.get(), d ? d->frame : nullptr, &frame_holder_diag_);
    });
    node_factory_.Register("Slave3AIpc", [this](const core::NodeBuildContext& bc) {
        auto* d = static_cast<const DualCamFrameBuildData*>(bc.user_data);
        return std::make_shared<Slave3AIpcNode>(
            bc.dual_topology ? three_a_sync_.get() : nullptr,
            d ? d->master_ev_cb : Slave3AIpcNode::MasterEvFn{},
            bc.dual_topology,
            bc.sync_status,
            d ? d->post_ipc_cb : Slave3AIpcNode::PostIpcFn{},
            d ? d->scene_action_cb : Slave3AIpcNode::SceneActionFn{});
    });
    node_factory_.Register("EisNode", [this](const core::NodeBuildContext& bc) {
        EisNodeCreatorFn creator;
        {
            std::lock_guard<std::mutex> lk(eis_hook_mtx_);
            creator = eis_node_creator_;
        }
        return creator ? creator(bc) : std::shared_ptr<core::ICamNode>{};
    });
    node_factory_.Register("Hal3ResultJoin", [](const core::NodeBuildContext& bc) {
        return std::make_shared<Hal3ResultJoinNode>(bc.sync_status);
    });

    // Build declarative CamX PipelineTopology ONCE (dynamic predicates prune single-cam / throttled nodes)
    pipeline_topology_.Clear();
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "SceneAnalysis",
        {"SyncFrame_Fence"},
        {},
        "SceneAnalysis::Seq1",
        "SceneAnalysis::Seq2",
        false,
        false,
        nullptr,
    });
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "StreamDispatch",
        {"SceneAnalysis::Seq1"},
        {},
        "",
        "StreamDispatch::Seq1",
        true,
        false,
        nullptr,
    });
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "AeSync",
        {"SyncFrame_Fence"},
        {},
        "AeSync::Seq1",
        "AeSync::Seq2",
        false,
        false,
        [](const core::NodeBuildContext& bc) { return bc.dual_topology; },
    });
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "AwbSync",
        {"AeSync::Seq2"},
        {core::PropertyId::kPropAeDecision},
        "",
        "AwbSync::Seq1",
        true,
        false,
        [](const core::NodeBuildContext& bc) { return bc.dual_topology; },
    });
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "ZoomSatAlign",
        {"SyncFrame_Fence"},
        {},
        "ZoomSatAlign::Seq1",
        "ZoomSatAlign::Seq2",
        false,
        false,
        [](const core::NodeBuildContext& bc) { return bc.dual_topology && bc.run_zoom_align; },
    });
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "Slave3AIpc",
        {"AwbSync::Seq1", "AeSync::Seq2", "SceneAnalysis::Seq2"},
        {},
        "",
        "Slave3AIpc::Seq1",
        true,
        false,
        nullptr,
    });
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "EisNode",
        {"SyncFrame_Fence"},
        {},
        "",
        "EisNode::Seq1",
        true,
        false,
        [](const core::NodeBuildContext& bc) { return bc.eis_enabled; },
    });
    pipeline_topology_.AddNode(core::TopologyNodeSpec{
        "Hal3ResultJoin",
        {"Slave3AIpc::Seq1", "StreamDispatch::Seq1"},
        {},
        "",
        "HAL3_ResultDone_Fence",
        true,
        true,
        nullptr,
    });

    topology_initialized_ = true;
}

void DualCameraService::ProcessResult(const InFlightRequest& inflight,
                                      CamResult sync_status,
                                      std::shared_ptr<domain::SyncedDualFrame> frame_ptr) {
    // Non-blocking CamX DRQ 3.0 DAG submission (<40us) via pre-built NodeFactory + PipelineTopology:
    //   - SceneAnalysis (Seq1 CRITICAL fast screen -> Seq2 NORMAL histogram/glare)
    //   - StreamDispatch (CRITICAL, depends ONLY on SceneAnalysis::Seq1!)
    //   - Dual-cam 3A (AeSync Seq1->Seq2 || AwbSync -> Slave3AIpc) + detached ZoomSatAlign Seq1->Seq2
    //   - Hal3ResultJoin (standard ICamNode converging active in-frame branches)
    CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "CHI::ProcessResult");
    if (!topology_initialized_) {
        InitNodeFactoryAndTopology();
    }

    const uint64_t req_id = inflight.req.request_id;
    const uint64_t pipe_start_us = NowUs();
    CAM_TRACE_ASYNC_BEGIN(TRACE_MASK_HAL3, "HAL3::RequestPipeline", req_id);

    if (frame_ptr) {
        frame_ptr->request_id = req_id;
    }

    struct ReqDagCtx {
        InFlightRequest inflight;
        CamResult sync_status{CAM_RESULT_SUCCESS};
        std::shared_ptr<domain::SyncedDualFrame> frame;
        core::PropertyBus req_props;
        std::mutex prof_mtx;
        core::Hal3RequestProfile hal3_profile{};

        void AddNodeProfile(const core::DrqNodeProfile& p) {
            std::lock_guard<std::mutex> lock(prof_mtx);
            hal3_profile.nodes.push_back(p);
        }
    };

    auto ctx = std::make_shared<ReqDagCtx>();
    ctx->inflight = inflight;
    ctx->sync_status = sync_status;
    ctx->frame = std::move(frame_ptr);
    ctx->hal3_profile.request_id = req_id;
    ctx->hal3_profile.submit_ts_us = pipe_start_us;
    ctx->req_props.RegisterPublishListener([this](core::PropertyId id) {
        drq_.NotifyPropertyPublished(id);
    });

    const auto pmode = GetPowerMode();
    const bool dual_topology =
        ctx->frame && ctx->frame->wide.HasValidPixels() && ctx->frame->tele.HasValidPixels();
    const bool run_zoom_align =
        dual_topology && zoom_sat_ && drq_.ActiveBackgroundCount() == 0 &&
        zoom_sat_->NeedsSpatialAlignNow() &&
        !(InFlightCount() >= pipeline_depth_ && zoom_sat_->GetTargetZoomRatio() <= 1.05f);

    const bool need_isp_adapt =
        isp_auto_denoise_.load(std::memory_order_relaxed) &&
        (last_isp_adapt_us_.load(std::memory_order_relaxed) == 0ULL ||
         (NowUs() - last_isp_adapt_us_.load(std::memory_order_relaxed)) >= 1500000ULL);
    const bool single_tele_frame =
        (!dual_topology && ctx->frame && !ctx->frame->wide.HasValidPixels() &&
         ctx->frame->tele.HasValidPixels());
    const bool single_wide_frame =
        (!dual_topology && ctx->frame && ctx->frame->wide.HasValidPixels() &&
         !ctx->frame->tele.HasValidPixels());

    DualCamFrameBuildData build_data{};
    build_data.frame = ctx->frame;
    build_data.power_mode = pmode;
    build_data.master_ev_cb = [this](float ev) -> CamResult { return ApplyMasterExposureComp(ev); };
    build_data.scene_action_cb = [this](const SceneEvalAction& action) {
        HandleSceneActionHooks(action);
    };
    if (need_isp_adapt || single_tele_frame || single_wide_frame || dual_topology) {
        build_data.post_ipc_cb = [this, f = ctx->frame, need_isp_adapt, single_tele_frame, single_wide_frame]() {
            if (!f) return;
            if (three_a_sync_) {
                if (single_tele_frame) {
                    CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "Slave3AIpc::StandaloneTele3A");
                    (void)three_a_sync_->UpdateStandaloneTele3A(f->tele, tele_lsc_.get());
                } else if (single_wide_frame) {
                    CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "Slave3AIpc::RecordFrame3A");
                    const float mean_y =
                        scene_analyzer_ ? scene_analyzer_->GetState().metrics.mean_y : -1.0f;
                    three_a_sync_->RecordFrame3A(domain::CameraId::WIDE, f->wide.seq,
                                                 f->wide.meta, mean_y);
                }
                const auto snap3a = three_a_sync_->GetLastValid3A();
                if (snap3a.valid) {
                    sticky_props_.Publish(core::PropertyId::kPropLastValid3A, snap3a);
                }
            }
            if (need_isp_adapt) {
                CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "Slave3AIpc::AdaptIspDenoise");
                MaybeAdaptIspDenoise(*f);
            }
        };
    }

    bool has_eis_creator = false;
    {
        std::lock_guard<std::mutex> lk(eis_hook_mtx_);
        has_eis_creator = static_cast<bool>(eis_node_creator_);
    }

    core::NodeBuildContext build_ctx{};
    build_ctx.request_id = req_id;
    build_ctx.dual_topology = dual_topology;
    build_ctx.run_zoom_align = run_zoom_align;
    build_ctx.eis_enabled = IsEisEnabled() && has_eis_creator;
    build_ctx.sync_status = sync_status;
    build_ctx.user_data = &build_data;

    auto on_stage_complete = [ctx](const core::DrqNodeProfile& p) {
        ctx->AddNodeProfile(p);
    };
    auto on_node_done = [this, ctx, req_id](const std::string& node_type,
                                            const core::DrqNodeProfile& /*p*/) {
        if (node_type != "Hal3ResultJoin") return;
        {
            std::lock_guard<std::mutex> lock(ctx->prof_mtx);
            ctx->hal3_profile.Finalize(NowUs());
        }
        const uint32_t every_n = hal3_summary_every_n_.load(std::memory_order_relaxed);
        drq_.RecordHal3Profile(ctx->hal3_profile, every_n > 0 ? every_n : 60U);
        if (every_n > 0U && (req_id % every_n == 0U) &&
            cam::LogManager::Instance().IsUmdEnabled(UMD_LOG_HAL3)) {
            const auto sc = scene_analyzer_ ? scene_analyzer_->GetState() : domain::SceneState{};
            const auto zs = zoom_sat_ ? zoom_sat_->GetStats(GetPowerMode()) : domain::ZoomSatStats{};
            AeSyncProperty ae_p{};
            (void)ctx->req_props.Get(core::PropertyId::kPropAeDecision, ae_p);
            const double w_exp_ms = ctx->frame ? static_cast<double>(ctx->frame->wide.meta.exposure_ns) / 1e6 : 0.0;
            const double w_gain = ctx->frame ? static_cast<double>(ctx->frame->wide.meta.analog_gain) : 0.0;
            const double t_exp_ms = ctx->frame ? static_cast<double>(ctx->frame->tele.meta.exposure_ns) / 1e6 : 0.0;
            const double t_gain = ctx->frame ? static_cast<double>(ctx->frame->tele.meta.analog_gain) : 0.0;
            const double dt_ms = ctx->frame ? static_cast<double>(ctx->frame->phase_delta_us) / 1000.0 : 0.0;
            UMD_LOG(UMD_LOG_HAL3,
                    "req#%llu mode=%s dt=%+.2fms | W:exp=%.2fms g=%.2f ev=%+.2f | T:exp=%.2fms g=%.2f yDt=%+.1f | scene=%s hl=%.1f%% sh=%.1f%% dr=%.0f | glare=%s rois=%zu(%.1f%%) | zoom=%.2fx(a=%.2f) | pipe=%.2fms btl=%s(%s)",
                    static_cast<unsigned long long>(req_id),
                    domain::SensorPowerModeToStr(GetPowerMode()),
                    dt_ms,
                    w_exp_ms, w_gain, static_cast<double>(sc.active_ev_offset),
                    t_exp_ms, t_gain, static_cast<double>(ae_p.full_decision.y_delta),
                    domain::SceneDecisionToStr(sc.decision),
                    static_cast<double>(sc.metrics.highlight_overflow_ratio * 100.0f),
                    static_cast<double>(sc.metrics.shadow_underexp_ratio * 100.0f),
                    static_cast<double>(sc.metrics.dynamic_range_span),
                    domain::GlareModeToStr(sc.glare_mode),
                    sc.glare_rois.size(),
                    static_cast<double>(sc.total_glare_area_ratio * 100.0f),
                    static_cast<double>(zs.zoom_ratio), static_cast<double>(zs.blend_alpha),
                    static_cast<double>(ctx->hal3_profile.total_latency_us) / 1000.0,
                    ctx->hal3_profile.bottleneck_node.c_str(),
                    ctx->hal3_profile.bottleneck_phase.c_str());
        }
        CAM_TRACE_ASYNC_END(TRACE_MASK_HAL3, "HAL3::RequestPipeline", req_id);

        ResultCallback cb;
        {
            std::lock_guard<std::mutex> lock(cb_mtx_);
            cb = result_cb_;
        }
        if (cb) {
            domain::CaptureResult res{};
            res.request_id = req_id;
            res.status = ctx->sync_status;
            if (ctx->frame) res.frame = *ctx->frame;
            res.process_latency_us = NowUs() - ctx->inflight.submit_ts_us;
            cb(res);
        }
    };

    (void)pipeline_topology_.SubmitRequest(
        drq_, node_factory_, build_ctx,
        &ctx->req_props, &sticky_props_,
        inflight.acquire_fence, "SyncFrame_Fence",
        inflight.complete_fence,
        std::move(on_stage_complete), std::move(on_node_done));
}

void DualCameraService::ResultDispatchLoop() {
    // Pin off dedicated 60fps sensor cores (Core 2=CAM0, Core 3=CAM1); moderate RT tier (below KMD=10)
    (void)core::PinCurrentThreadToNonSensorCores("CHI_ResultPipe");
    (void)core::ElevateCurrentThreadPriority("CHI_ResultPipe", core::kResultDispatchFifoPrio, -16);
    uint64_t loop_cnt = 0;
    uint64_t last_valid_frame_us = NowUs();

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

        // 2. Sleep cleanly until event-driven FrameSync::Evaluate pushes a matched pair.
        //    Re-evaluate transition state dynamically so pre-queued depth=4 requests do not remain
        //    frozen at steady-state 55ms when AEB, its 180ms hold window, or power transition starts.
        const uint64_t aeb_hold_until =
            aeb_preview_hold_until_us_.load(std::memory_order_relaxed);
        const bool in_transition_now =
            aeb_active_.load(std::memory_order_relaxed) ||
            (aeb_hold_until > 0ULL && NowUs() < aeb_hold_until) ||
            (sync_engine_ && sync_engine_->IsPowerTransitionActive());
        const uint32_t eff_timeout_ms =
            in_transition_now ? std::max<uint32_t>(120U, inflight.req.timeout_ms)
                              : inflight.req.timeout_ms;
        std::shared_ptr<domain::SyncedDualFrame> frame_ptr;
        CamResult sync_res = sync_engine_->PopReadySyncedFrame(
            eff_timeout_ms, frame_ptr);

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

        // 4. Qualcomm CRM Frame-Drop Short-Circuit:
        //    When a frame exceeds the 1.5x-period deadline, do NOT submit wasted DRQ nodes!
        //    Instead: notify KMD-Sync & KMD driver, log frame=-1, emit UMD_FrameDrop pulse,
        //    signal fences with E_FRAME_DROP, and advance cleanly to next req_id!
        if (CAM_FAILED(sync_res) || !frame_ptr) {
            const uint64_t req_id = inflight.req.request_id;
            const CamResult drop_res = (sync_res == CAM_RESULT_E_TIMEOUT)
                                           ? CAM_RESULT_E_FRAME_DROP
                                           : sync_res;
            if (sync_engine_) {
                (void)sync_engine_->NotifyUmdFrameDrop(req_id, "UMD_DEADLINE_EXCEEDED");
            }
            if (kmd_control_) {
                (void)kmd_control_->NotifyFrameDrop(req_id, -1, "UMD_DEADLINE_EXCEEDED");
            }
            const double last_age_ms =
                static_cast<double>(NowUs() - last_valid_frame_us) / 1000.0;
            const int ptrans = (sync_engine_ && sync_engine_->IsPowerTransitionActive()) ? 1 : 0;
            CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE, "UMD_FrameDrop", req_id);
            UMD_LOG_WARN(UMD_LOG_HAL3,
                         "req#%llu frame=-1 [DROP] reason=DEADLINE_EXCEEDED(%ums, last_frame_age=%.1fms, ptrans=%d) -> skip DRQ, next_req=#%llu",
                    static_cast<unsigned long long>(req_id),
                    eff_timeout_ms,
                    last_age_ms,
                    ptrans,
                    static_cast<unsigned long long>(req_id + 1));
            if (inflight.acquire_fence && !inflight.acquire_fence->IsSignaled()) {
                (void)inflight.acquire_fence->Signal(drop_res);
            }
            if (inflight.complete_fence && !inflight.complete_fence->IsSignaled()) {
                (void)inflight.complete_fence->Signal(drop_res);
            }
            ResultCallback cb;
            {
                std::lock_guard<std::mutex> lock(cb_mtx_);
                cb = result_cb_;
            }
            if (cb) {
                domain::CaptureResult res{};
                res.request_id = req_id;
                res.status = drop_res;
                res.process_latency_us = NowUs() - inflight.submit_ts_us;
                cb(res);
            }
            continue;
        }

        // Normal path: fire non-blocking DRQ 3.0 DAG submission (<40us)
        first_frame_seen_.store(true, std::memory_order_relaxed);
        last_valid_frame_us = NowUs();
        ProcessResult(inflight, sync_res, std::move(frame_ptr));

        // 5. Periodic DRQ stall watchdog (~1 Hz): dump any node stuck > 15ms on a fence
        if ((++loop_cnt % 60ULL) == 0ULL) {
            (void)drq_.DumpPendingStalls(15000ULL, true);
            if (cam::LogManager::Instance().IsTraceEnabled(TRACE_MASK_MEM)) {
                const auto pstats = GetBufferPoolStats();
                CAM_TRACE_COUNTER(TRACE_MASK_MEM, "FramePool_Hits", pstats.hits);
                CAM_TRACE_COUNTER(TRACE_MASK_MEM, "FramePool_PooledNow", pstats.pooled_now);
            }
            if (core::IsBufqDiagEnabled()) {
                frame_holder_diag_.LogHolderState("CHI_ResultPipe");
                inflight_q_diag_.LogHolderState(
                    "CHI_ResultPipe",
                    (pipeline_depth_ > depth_after) ? (pipeline_depth_ - depth_after) : 0U,
                    depth_after);
                if (preview_frame_pool_) {
                    preview_frame_pool_->DiagTracker().LogHolderState(
                        "CHI_ResultPipe", preview_frame_pool_->PooledCount());
                }
                const size_t vq_sz = video_queue_.Size();
                video_queue_.DiagTracker().LogHolderState(
                    "CHI_ResultPipe",
                    (video_queue_.Capacity() > vq_sz) ? (video_queue_.Capacity() - vq_sz) : 0U,
                    vq_sz + video_queue_.DiagTracker().InFlight());
                const size_t pq_sz = preview_rec_queue_.Size();
                preview_rec_queue_.DiagTracker().LogHolderState(
                    "CHI_ResultPipe",
                    (preview_rec_queue_.Capacity() > pq_sz) ? (preview_rec_queue_.Capacity() - pq_sz) : 0U,
                    pq_sz + preview_rec_queue_.DiagTracker().InFlight());
            }
        }
    }
}

CamResult DualCameraService::TriggerSnapshot(SnapshotReport& out_report) {
    CAM_TRACE_SCOPE(TRACE_MASK_PIPELINE, "CHI::SnapshotStream_Capture");
    out_report = SnapshotReport{};

    // Auto-wake both sensors temporarily for native dual NV12 + dual.jpg capture if in single-cam mode
    const bool woke_for_snap = (GetPowerMode() != domain::SensorPowerMode::DUAL_SYNC);
    const uint64_t prev_3a_updates = three_a_sync_ ? three_a_sync_->GetStats().sync_updates : 0ULL;
    struct ScopedDualLease {
        DualCameraService* svc{nullptr};
        ~ScopedDualLease() { if (svc) svc->ReleaseDualLease(); }
    } lease{this};
    auto ready_fence = AcquireDualLease();
    std::shared_ptr<domain::SyncedDualFrame> dual_snap;
    if (ready_fence) {
        (void)ready_fence->Wait(3000);
        // Wait for first synced dual frame to arrive in latest_frame_ (absorbs cold TELE
        // warm-up TIMEOUT_CONTINUE where FrameSyncEngine temporarily passes WIDE-only frames
        // until TELE delivers its first post-warmup frame, without stalling single-cam faults).
        const uint64_t dual_wait_us = woke_for_snap ? 2000000ULL : 800000ULL;
        const uint64_t deadline = NowUs() + dual_wait_us;
        while (NowUs() < deadline) {
            {
                std::lock_guard<std::mutex> lock(frame_mutex_);
                if (latest_frame_ && latest_frame_->wide.HasValidPixels() &&
                    latest_frame_->tele.HasValidPixels() &&
                    latest_frame_->wide.seq > 0ULL && latest_frame_->tele.seq > 0ULL) {
                    dual_snap = latest_frame_;
                    break;
                }
            }
            const bool transition_done =
                ready_fence->IsSignaled() &&
                (!sync_engine_ || !sync_engine_->IsPowerTransitionActive()) &&
                (GetPowerMode() == domain::SensorPowerMode::DUAL_SYNC);
            if (transition_done &&
                ((wide_source_ && !wide_source_->IsOpen()) ||
                 (tele_source_ && !tele_source_->IsOpen()))) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        // When waking Tele from single-cam cold start with HW 3A Sync active, allow closed-loop
        // 3A-Sync to lock & converge (typically 150-350ms, bounded at 800ms) before snapping!
        if (dual_snap && woke_for_snap && three_a_sync_ &&
            three_a_sync_->GetMode() != domain::ThreeASyncMode::OFF) {
            const auto st0 = three_a_sync_->GetStats();
            if (st0.hw_control_supported && !st0.converged) {
                const uint64_t settle_min = NowUs() + 120000ULL;
                const uint64_t conv_deadline = NowUs() + 800000ULL;
                while (NowUs() < conv_deadline) {
                    {
                        std::lock_guard<std::mutex> lock(frame_mutex_);
                        if (latest_frame_ && latest_frame_->wide.HasValidPixels() &&
                            latest_frame_->tele.HasValidPixels()) {
                            dual_snap = latest_frame_;
                        }
                    }
                    const auto st = three_a_sync_->GetStats();
                    if (NowUs() >= settle_min && st.sync_updates > prev_3a_updates && st.converged) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
        }
    }

    (void)pipeline_.SetStreamEnabled(domain::StreamType::SNAPSHOT, true);

    std::shared_ptr<domain::SyncedDualFrame> snap;
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        if (latest_frame_ && latest_frame_->wide.HasValidPixels() &&
            latest_frame_->tele.HasValidPixels()) {
            snap = latest_frame_;
        } else if (dual_snap) {
            snap = dual_snap;
        } else {
            snap = latest_frame_;
        }
    }

    const bool both_sensors_open =
        (wide_source_ && wide_source_->IsOpen() && tele_source_ && tele_source_->IsOpen());
    if (both_sensors_open &&
        (!snap || !snap->wide.HasValidPixels() || !snap->tele.HasValidPixels() ||
         snap->tele.seq == 0ULL)) {
        // Final short sync window (up to 300ms) when both sensors are open right at handoff
        // boundary so a just-opened Tele stream delivering T#>0 is not rejected prematurely.
        const uint64_t pair_grace_deadline = NowUs() + 300000ULL;
        while (NowUs() < pair_grace_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            std::lock_guard<std::mutex> lock(frame_mutex_);
            if (latest_frame_ && latest_frame_->wide.HasValidPixels() &&
                latest_frame_->tele.HasValidPixels() && latest_frame_->tele.seq > 0ULL) {
                snap = latest_frame_;
                break;
            }
        }
    }
    if (!snap || (!snap->wide.HasValidPixels() && !snap->tele.HasValidPixels())) {
        (void)pipeline_.SetStreamEnabled(domain::StreamType::SNAPSHOT, false);
        return CAM_RESULT_E_NOT_READY;
    }
    if (both_sensors_open &&
        (!snap->wide.HasValidPixels() || !snap->tele.HasValidPixels() || snap->tele.seq == 0ULL)) {
        UMD_LOG_WARN(UMD_LOG_PIPELINE,
                     "TriggerSnapshot aborted: dual sensors open but incomplete pair (W#%llu valid=%d, T#%llu valid=%d)",
                     static_cast<unsigned long long>(snap->wide.seq),
                     snap->wide.HasValidPixels() ? 1 : 0,
                     static_cast<unsigned long long>(snap->tele.seq),
                     snap->tele.HasValidPixels() ? 1 : 0);
        (void)pipeline_.SetStreamEnabled(domain::StreamType::SNAPSHOT, false);
        return CAM_RESULT_E_NOT_READY;
    }

    const std::string dir = capture_root_dir_ + "/snapshot";
    const std::string ts = NowTimestamp();

    if (snap->wide.valid) {
        out_report.wide_nv12_path = dir + "/snap_" + ts + "_cam0_wide" +
                                    detail::PixelFormatFileExt(snap->wide.format);
        out_report.wide_seq = snap->wide.seq;
        CamResult r = adapters::outbound::YuvFileStorage::SaveFrameNv12(
            snap->wide, out_report.wide_nv12_path);
        if (CAM_FAILED(r)) {
            UMD_LOG_ERR(UMD_LOG_PIPELINE, r, "failed to save Wide raw snapshot");
        }
    }

    if (snap->tele.valid) {
        out_report.tele_nv12_path = dir + "/snap_" + ts + "_cam1_tele" +
                                    detail::PixelFormatFileExt(snap->tele.format);
        out_report.tele_seq = snap->tele.seq;
        domain::FrameBuffer tele_corrected;
        const domain::FrameBuffer* tele_to_save = &snap->tele;
        if (snap->tele.format == domain::PixelFormat::NV12 &&
            tele_lsc_ && tele_lsc_->IsActive() &&
            CAM_SUCCEEDED(tele_lsc_->ApplyNv12ToCopy(snap->tele, tele_corrected))) {
            tele_to_save = &tele_corrected;
        }
        CamResult r = adapters::outbound::YuvFileStorage::SaveFrameNv12(
            *tele_to_save, out_report.tele_nv12_path);
        if (CAM_FAILED(r)) {
            UMD_LOG_ERR(UMD_LOG_PIPELINE, r, "failed to save Tele raw snapshot");
        }
    }

    ports::IFrameComposer::BgrTileHook tele_lsc_hook = nullptr;
    if (tele_lsc_ && tele_lsc_->IsActive()) {
        const float tele_lsc_strength =
            ColorShadingCorrector::ComputeIspLscStrength(snap->tele.meta.isp_digital_gain);
        tele_lsc_hook = [lsc = tele_lsc_.get(), tele_lsc_strength](uint8_t* bgr, int w, int h, int stride) {
            (void)lsc->ApplyBgr(bgr, w, h, stride, 0.0f, 0.0f, 1.0f, 1.0f, tele_lsc_strength);
        };
    }

    std::vector<uint8_t> jpg;
    if (frame_composer_ &&
        CAM_SUCCEEDED(frame_composer_->ComposeNativeDualJpeg(
            snap->wide, snap->tele, 95, jpg, tele_lsc_hook))) {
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
    std::lock_guard<std::mutex> ctrl_lk(video_rec_ctrl_mtx_);
    if (enable) {
        const RecordingState cur = video_rec_state_.load(std::memory_order_acquire);
        if (cur == RecordingState::RECORDING) {
            if (out_prefix) *out_prefix = video_recorder_.GetOutputPrefix();
            return CAM_RESULT_SUCCESS;
        }
        if (cur == RecordingState::FINALIZING || video_recorder_.IsFinalizing()) {
            if (out_prefix) *out_prefix = video_recorder_.GetOutputPrefix();
            return CAM_RESULT_E_BUSY;
        }
        if (video_writer_thread_.joinable()) {
            video_writer_thread_.join();
        }
        CamResult r = video_recorder_.Start(
            capture_root_dir_ + "/video",
            wide_profile_.width, wide_profile_.height, wide_profile_.fps);
        if (CAM_FAILED(r)) {
            if (r != CAM_RESULT_E_BUSY) {
                UMD_LOG_ERR(UMD_LOG_PIPELINE, r, "failed to start VIDEO_STREAM recorder");
            }
            return r;
        }
        const size_t tele_pre_bytes =
            (static_cast<size_t>(std::max(16, wide_profile_.width)) *
             static_cast<size_t>(std::max(16, wide_profile_.height)) * 3U) / 2U;
        (void)video_rec_tele_lsc_slab_.Reserve(tele_pre_bytes);
        video_queue_.Reset();
        video_rec_state_.store(RecordingState::RECORDING, std::memory_order_release);
        video_writer_thread_ = std::thread(&DualCameraService::VideoWriterLoop, this);
        (void)pipeline_.SetStreamEnabled(domain::StreamType::VIDEO, true);
        if (out_prefix) *out_prefix = video_recorder_.GetOutputPrefix();
        return CAM_RESULT_SUCCESS;
    }

    (void)pipeline_.SetStreamEnabled(domain::StreamType::VIDEO, false);
    if (out_prefix) *out_prefix = video_recorder_.GetOutputPrefix();
    const RecordingState cur = video_rec_state_.load(std::memory_order_acquire);
    if (cur == RecordingState::RECORDING) {
        // NON-BLOCKING: signal CHI_VideoRec to drain queue and finalize DropPageCache/fclose off caller thread.
        video_rec_state_.store(RecordingState::FINALIZING, std::memory_order_release);
        video_queue_.Close();
        return CAM_RESULT_SUCCESS;
    }
    if (cur == RecordingState::IDLE) {
        if (video_writer_thread_.joinable()) {
            video_writer_thread_.join();
        }
        return video_recorder_.Stop();
    }
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::WaitVideoStreamFinalized(uint32_t timeout_ms) {
    {
        std::unique_lock<std::mutex> lk(video_rec_state_mtx_);
        const bool ok = video_rec_idle_cv_.wait_for(
            lk, std::chrono::milliseconds(timeout_ms), [this]() {
                return video_rec_state_.load(std::memory_order_acquire) != RecordingState::FINALIZING;
            });
        if (!ok) return CAM_RESULT_E_TIMEOUT;
    }
    {
        std::lock_guard<std::mutex> ctrl_lk(video_rec_ctrl_mtx_);
        if (video_rec_state_.load(std::memory_order_acquire) == RecordingState::IDLE &&
            video_writer_thread_.joinable()) {
            video_writer_thread_.join();
        }
    }
    return video_recorder_.WaitFinalized(timeout_ms);
}

void DualCameraService::VideoWriterLoop() {
    // Isolate heavy disk I/O + Tele LSC onto background cores {4, 5} so Cores 2/3 stay
    // exclusive to CAM0/CAM1 and Cores 0/1 stay clear for nvmap-bz / nvargus-daemon / DRQ!
    // Use moderate SCHED_OTHER nice +5 (below SCHED_FIFO 4..10, nvargus-daemon -5, and
    // CHI_PrevRec 0) to avoid SCHED_BATCH +12 runnable starvation under 3-core stress.
    constexpr int kRecBgCores[2] = {4, 5};
    (void)core::PinCurrentThreadToCores(kRecBgCores, 2U, "CHI_VideoRec");
    (void)core::DemoteCurrentThreadPriority("CHI_VideoRec", 5, false);
    domain::FrameBuffer tele_lsc_view;
    for (;;) {
        std::shared_ptr<domain::SyncedDualFrame> f;
        CamResult r = video_queue_.PopWait(f, 50, "CHI_VideoRec");
        if (r == CAM_RESULT_E_NOT_READY) {
            break;  // Queue closed and completely drained
        }
        if (!CAM_SUCCEEDED(r) || !f) {
            if (video_rec_state_.load(std::memory_order_acquire) != RecordingState::RECORDING &&
                video_queue_.Size() == 0U) {
                break;
            }
            continue;
        }
        core::BufferPoolDiagTracker::ScopedHold frame_hold(&frame_holder_diag_, "CHI_VideoRec");
        core::BufferPoolDiagTracker::ScopedHold vq_hold(&video_queue_.DiagTracker(), "CHI_VideoRec");
        CAM_TRACE_SCOPE(TRACE_MASK_PIPELINE, "VideoStream::WriteNV12");
        bool tele_in_lsc_buf = false;
        if (tele_lsc_ && tele_lsc_->IsActive() &&
            f->tele.HasValidPixels() &&
            f->tele.format == domain::PixelFormat::NV12 &&
            f->tele.width > 0 && f->tele.height > 0) {
            // Single-pass fused NEON inverse LSC into reusable TransientPageSlab (0 memcpy,
            // 0 runtime mmap/munmap, MADV_DONTNEED reclamation under mmap_lock READ lock!).
            const size_t y_bytes =
                static_cast<size_t>(f->tele.width) * static_cast<size_t>(f->tele.height);
            const size_t total_bytes = y_bytes + (y_bytes / 2U);
            if (video_rec_tele_lsc_slab_.resize(total_bytes) && video_rec_tele_lsc_slab_.data()) {
                uint8_t* dst_y = video_rec_tele_lsc_slab_.data();
                uint8_t* dst_uv = dst_y + y_bytes;
                if (CAM_SUCCEEDED(tele_lsc_->ApplyNv12ToBuffer(f->tele, dst_y, dst_uv, tele_lsc_view))) {
                    tele_in_lsc_buf = true;
                }
            }
        }
        // Write Wide first without triggering rolling writeback while DMA-BUF slots are held;
        // release SyncedDualFrame (Wide + Tele DMA-BUF ring slots) BEFORE Tele disk I/O and
        // BEFORE staggered sync_file_range/posix_fadvise so ring slots never pin during disk I/O!
        (void)video_recorder_.WriteWideFrame(f->wide, false);
        if (tele_in_lsc_buf) {
            f.reset();
            frame_hold.Reset();
            vq_hold.Reset();
            (void)video_recorder_.WriteTeleFrame(tele_lsc_view, true, false);
        } else {
            (void)video_recorder_.WriteTeleFrame(f->tele, true, false);
            f.reset();
            frame_hold.Reset();
            vq_hold.Reset();
        }
        video_recorder_.AdviseRollingCache();
    }
    // Reclaim Tele LSC scratch physical pages under mmap_lock READ lock (0 munmap stall, 0 PSS)
    (void)video_rec_tele_lsc_slab_.DontNeed();
    // Offload DropPageCache/fclose cleanly off the caller thread and await recorder idle
    (void)video_recorder_.Stop();
    (void)video_recorder_.WaitFinalized(10000);
    {
        std::lock_guard<std::mutex> lk(video_rec_state_mtx_);
        video_rec_state_.store(RecordingState::IDLE, std::memory_order_release);
    }
    video_rec_idle_cv_.notify_all();
}

std::vector<core::StreamStatus> DualCameraService::GetStreamStatuses() const {
    return pipeline_.GetStreamStatuses();
}

CamResult DualCameraService::ExecutePowerModeLocked(domain::SensorPowerMode mode) {
    if (!sync_engine_) return CAM_RESULT_E_NOT_READY;
    const auto prev_mode = sync_engine_->GetPowerMode();
    if (three_a_sync_) {
        three_a_sync_->PreparePowerModeTransition(mode);
    }
    CamResult res = sync_engine_->SetPowerMode(mode);
    if (three_a_sync_) {
        three_a_sync_->OnPowerModeChanged(mode);
        if (tele_source_ && tele_source_->IsOpen() &&
            three_a_sync_->GetMode() == domain::ThreeASyncMode::OFF) {
            float tele_ev = 0.0f;
            {
                std::lock_guard<std::mutex> lock(settings_mutex_);
                tele_ev = settings_.tele_standalone_ev_comp;
            }
            (void)tele_source_->SetExposureCompensation(tele_ev);
        }
    }
    if (scene_analyzer_ && prev_mode != mode) {
        scene_analyzer_->ResetGlareTracks();
    }
    if (mode == domain::SensorPowerMode::DUAL_SYNC && prev_mode != mode) {
        // Trigger immediate Wide/Tele Shadow-Toe p05 alignment on DUAL_SYNC entry (no 1.5s wait!)
        last_isp_adapt_us_.store(0ULL, std::memory_order_relaxed);
    }
    if (prev_mode == domain::SensorPowerMode::DUAL_SYNC &&
        (mode == domain::SensorPowerMode::SINGLE_WIDE ||
         mode == domain::SensorPowerMode::SINGLE_TELE)) {
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
            cached_jpeg_.clear();
            cached_jpeg_.shrink_to_fit();
        }
        if (zoom_sat_) {
            const bool idle_1x =
                (mode == domain::SensorPowerMode::SINGLE_WIDE &&
                 zoom_sat_->GetTargetZoomRatio() <= 1.05f);
            zoom_sat_->ReleaseTransientScratch(idle_1x);
        }
        if (tele_lsc_ && mode == domain::SensorPowerMode::SINGLE_WIDE) {
            tele_lsc_->ReleaseExpandedCache();
        }
        if (photo_capture_) {
            photo_capture_->ReleaseIdleScratch();
        }
        if (preview_frame_pool_ &&
            local_preview_rec_state_.load(std::memory_order_acquire) == RecordingState::IDLE) {
            const size_t keep_idle =
                !HasPreviewDemand() ? 0U
                                    : (preview_subscribers_.load(std::memory_order_acquire) > 0 ? 2U : 1U);
            preview_frame_pool_->TrimIdleBuffers(keep_idle);
        }
        (void)::malloc_trim(0);
    }
    degraded_.store(CAM_IS_DEGRADED(res), std::memory_order_relaxed);
    return res;
}

CamResult DualCameraService::SetPowerMode(domain::SensorPowerMode mode) {
    if (!sync_engine_) return CAM_RESULT_E_NOT_READY;
    // Supersede any queued/in-flight async SAT power transition so an explicit /mode switch
    // (e.g. /mode?m=dual) can NEVER be overwritten moments later by a stale CHI_PowerCtrl downgrade!
    {
        std::lock_guard<std::mutex> lock(power_mtx_);
        power_epoch_.fetch_add(1, std::memory_order_acq_rel);
        if (pending_standby_fence_ && !pending_standby_fence_->IsSignaled()) {
            (void)pending_standby_fence_->Signal(CAM_RESULT_E_NOT_READY);
        }
        pending_standby_fence_.reset();
        has_pending_power_req_ = false;
        pending_power_from_sat_ = false;
        const auto cur_now = GetPowerMode();
        const bool cancel_tele_warmup =
            (cur_now == domain::SensorPowerMode::WARMUP_TELE &&
             mode == domain::SensorPowerMode::SINGLE_WIDE);
        const bool cancel_wide_warmup =
            (cur_now == domain::SensorPowerMode::WARMUP_WIDE &&
             mode == domain::SensorPowerMode::SINGLE_TELE);
        if (cancel_tele_warmup || cancel_wide_warmup) {
            sync_engine_->CancelWarmup();
        }
    }
    std::lock_guard<std::mutex> exec_lock(power_exec_mtx_);
    return ExecutePowerModeLocked(mode);
}

std::shared_ptr<core::CamFence> DualCameraService::RequestPowerModeAsync(
    domain::SensorPowerMode mode) {
    return RequestPowerModeAsyncImpl(mode, false);
}

std::shared_ptr<core::CamFence> DualCameraService::RequestPowerModeAsyncImpl(
    domain::SensorPowerMode mode,
    bool from_sat) {
    const uint64_t fid = next_power_fence_id_.fetch_add(1, std::memory_order_relaxed);
    auto fence = std::make_shared<core::CamFence>(fid, "StandbyReady_Fence");

    if (!running_.load(std::memory_order_relaxed)) {
        CamResult r = SetPowerMode(mode);
        (void)fence->Signal(r);
        return fence;
    }

    {
        std::lock_guard<std::mutex> lock(power_mtx_);
        const bool transition_active = sync_engine_ && sync_engine_->IsPowerTransitionActive();
        if (GetPowerMode() == mode && !has_pending_power_req_ && !transition_active) {
            (void)fence->Signal(CAM_RESULT_SUCCESS);
            return fence;
        }
        if (pending_standby_fence_ && !pending_standby_fence_->IsSignaled()) {
            (void)pending_standby_fence_->Signal(CAM_RESULT_E_NOT_READY);
        }
        // Only cancel an in-flight warmup when user is NOT actively dragging zoom AND the new
        // target no longer needs the waking sensor (prevents Open->Cancel->Close thrashing!).
        const bool active_drag = zoom_sat_ && zoom_sat_->IsZoomActivelyChanging(1200U);
        const auto cur_now = GetPowerMode();
        const bool cancel_tele_warmup =
            !active_drag &&
            (cur_now == domain::SensorPowerMode::WARMUP_TELE &&
             mode == domain::SensorPowerMode::SINGLE_WIDE);
        const bool cancel_wide_warmup =
            !active_drag &&
            (cur_now == domain::SensorPowerMode::WARMUP_WIDE &&
             mode == domain::SensorPowerMode::SINGLE_TELE);
        if (sync_engine_ && (cancel_tele_warmup || cancel_wide_warmup)) {
            sync_engine_->CancelWarmup();
        }
        const uint64_t ep = power_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
        pending_power_target_ = mode;
        pending_power_from_sat_ = from_sat;
        pending_power_epoch_ = ep;
        pending_standby_fence_ = fence;
        has_pending_power_req_ = true;
    }
    power_cv_.notify_one();
    return fence;
}

std::shared_ptr<core::CamFence> DualCameraService::AcquireDualLease() {
    dual_lease_count_.fetch_add(1, std::memory_order_acq_rel);
    bool need_sync_req = false;
    {
        std::lock_guard<std::mutex> lock(power_mtx_);
        const bool transition_active = sync_engine_ && sync_engine_->IsPowerTransitionActive();
        if (GetPowerMode() != domain::SensorPowerMode::DUAL_SYNC ||
            has_pending_power_req_ || transition_active) {
            need_sync_req = true;
        }
    }
    if (need_sync_req) {
        return RequestPowerModeAsyncImpl(domain::SensorPowerMode::DUAL_SYNC, false);
    }
    auto fence = std::make_shared<core::CamFence>(
        next_power_fence_id_.fetch_add(1, std::memory_order_relaxed), "StandbyReady_Fence");
    (void)fence->Signal(CAM_RESULT_SUCCESS);
    return fence;
}

void DualCameraService::ReleaseDualLease() {
    int prev = dual_lease_count_.fetch_sub(1, std::memory_order_relaxed);
    if (prev <= 1) {
        if (prev <= 0) dual_lease_count_.store(0, std::memory_order_relaxed);
        power_cv_.notify_one();
    }
}

void DualCameraService::PowerTransitionLoop() {
    // Pin off sensor cores (Core 2=CAM0, Core 3=CAM1)
    (void)core::PinCurrentThreadToNonSensorCores("CHI_PowerCtrl");

    while (running_.load(std::memory_order_relaxed)) {
        bool has_req = false;
        bool req_from_sat = false;
        uint64_t req_epoch = 0ULL;
        domain::SensorPowerMode target = domain::SensorPowerMode::SINGLE_WIDE;
        std::shared_ptr<core::CamFence> fence;

        {
            std::unique_lock<std::mutex> lock(power_mtx_);
            power_cv_.wait_for(lock, std::chrono::milliseconds(150), [this]() {
                return has_pending_power_req_ || !running_.load(std::memory_order_relaxed);
            });
            if (!running_.load(std::memory_order_relaxed)) break;
            if (has_pending_power_req_) {
                has_req = true;
                target = pending_power_target_;
                req_from_sat = pending_power_from_sat_;
                req_epoch = pending_power_epoch_;
                fence = std::move(pending_standby_fence_);
                has_pending_power_req_ = false;
                pending_power_from_sat_ = false;
            }
        }

        if (has_req) {
            CamResult res = CAM_RESULT_E_NOT_READY;
            {
                std::lock_guard<std::mutex> exec_lock(power_exec_mtx_);
                const bool superseded =
                    (power_epoch_.load(std::memory_order_acquire) != req_epoch) ||
                    (req_from_sat && zoom_sat_ && !zoom_sat_->IsPowerSaveEnabled()) ||
                    (req_from_sat && target != domain::SensorPowerMode::DUAL_SYNC &&
                     (dual_lease_count_.load(std::memory_order_acquire) > 0 ||
                      aeb_active_.load(std::memory_order_relaxed)));
                if (!superseded) {
                    res = ExecutePowerModeLocked(target);
                }
            }
            if (fence && !fence->IsSignaled()) {
                (void)fence->Signal(res);
            }
            // Fall through to immediately evaluate next SAT desired state (e.g. DUAL_SYNC -> SINGLE_TELE)
        }

        // Periodic ~6Hz cooldown & state-machine evaluation when no explicit transition is pending
        // (paused while AEB StillStream burst is active so active camera cannot power off mid-photo)
        const uint64_t eval_epoch = power_epoch_.load(std::memory_order_acquire);
        if (zoom_sat_ && zoom_sat_->IsPowerSaveEnabled() &&
            !aeb_active_.load(std::memory_order_relaxed) &&
            dual_lease_count_.load(std::memory_order_relaxed) <= 0) {
            const auto cur = GetPowerMode();
            const auto desired = zoom_sat_->ComputeDesiredPowerMode(cur);
            if (desired != cur) {
                std::lock_guard<std::mutex> exec_lock(power_exec_mtx_);
                if (power_epoch_.load(std::memory_order_acquire) == eval_epoch &&
                    zoom_sat_->IsPowerSaveEnabled() &&
                    !aeb_active_.load(std::memory_order_relaxed) &&
                    dual_lease_count_.load(std::memory_order_relaxed) <= 0) {
                    (void)ExecutePowerModeLocked(desired);
                }
            }
        }
    }
}

CamResult DualCameraService::SetThreeASyncMode(domain::ThreeASyncMode mode) {
    if (!three_a_sync_) return CAM_RESULT_E_NOT_READY;
    const auto prev = three_a_sync_->GetMode();
    CamResult res = three_a_sync_->SetMode(mode);
    if (prev != mode && zoom_sat_) {
        zoom_sat_->ResetToneMatch();
    }
    // When unlocking Tele to standalone AUTO AE (3A OFF), apply configurable EV compensation
    // so optically darker narrow-FOV Tele matches Wide brightness; reset to 0 when synced.
    if (tele_source_ && tele_source_->IsOpen()) {
        float tele_ev = 0.0f;
        if (mode == domain::ThreeASyncMode::OFF) {
            std::lock_guard<std::mutex> lock(settings_mutex_);
            tele_ev = settings_.tele_standalone_ev_comp;
        }
        (void)tele_source_->SetExposureCompensation(tele_ev);
    }
    return res;
}

domain::ThreeASyncStats DualCameraService::GetThreeASyncStats() const {
    return three_a_sync_ ? three_a_sync_->GetStats() : domain::ThreeASyncStats{};
}

core::DrqSnapshotStats DualCameraService::GetDrqStats() const {
    return drq_.GetSnapshotStats();
}

core::ByteBufferPool::Stats DualCameraService::GetBufferPoolStats() const {
    return sync_engine_ ? sync_engine_->GetBufferPoolStats() : core::ByteBufferPool::Stats{};
}

CamResult DualCameraService::SetZoomRatio(float ratio) {
    if (!zoom_sat_) return CAM_RESULT_E_NOT_READY;
    CamResult r = zoom_sat_->SetZoomRatio(ratio);
    preview_wake_gen_.fetch_add(1, std::memory_order_release);
    if (HasPreviewDemand()) {
        preview_render_cv_.notify_one();
    }
    if (zoom_sat_->IsPowerSaveEnabled() &&
        dual_lease_count_.load(std::memory_order_relaxed) <= 0) {
        const auto cur = GetPowerMode();
        const auto desired = zoom_sat_->ComputeDesiredPowerMode(cur);
        if (desired != cur) {
            (void)RequestPowerModeAsyncImpl(desired, true);
        }
    }
    return r;
}

CamResult DualCameraService::SetZoomSmoothMs(uint32_t smooth_ms) {
    if (!zoom_sat_) return CAM_RESULT_E_NOT_READY;
    return zoom_sat_->SetSmoothDurationMs(smooth_ms);
}

CamResult DualCameraService::SetZoomAntiGhost(bool enable) {
    if (!zoom_sat_) return CAM_RESULT_E_NOT_READY;
    return zoom_sat_->SetAntiGhostEnabled(enable);
}

CamResult DualCameraService::SetZoomColorMatch(bool enable) {
    if (!zoom_sat_) return CAM_RESULT_E_NOT_READY;
    return zoom_sat_->SetColorMatchEnabled(enable);
}

CamResult DualCameraService::SetZoomDenoise(bool enable) {
    if (!zoom_sat_) return CAM_RESULT_E_NOT_READY;
    return zoom_sat_->SetZoomDenoiseEnabled(enable);
}

uint32_t DualCameraService::ComputeEffectiveDeadlineMs(uint64_t eff_period_us,
                                                       bool first_frame_seen,
                                                       bool in_transition,
                                                       bool zoom_changing) noexcept {
    // Strict guardrail: NEVER relax steady-state 55ms deadline during zoom/CPU load.
    // Load tests must expose real drops so scheduler & hot-path fixes are genuinely verified.
    (void)zoom_changing;
    const uint64_t safe_p = std::max<uint64_t>(8333ULL, eff_period_us);
    const uint32_t steady = std::max<uint32_t>(
        55U, static_cast<uint32_t>((33ULL * safe_p + 5000ULL) / 10000ULL));
    if (!first_frame_seen && in_transition) {
        return std::max<uint32_t>(450U, steady * 4U);
    }
    if (in_transition) {
        return std::max<uint32_t>(120U, steady);
    }
    return steady;
}

float DualCameraService::ComputeNormalizedNoiseStress(
    const domain::FrameMetadata& meta,
    const domain::Sensor3ACapability& cap) noexcept {
    const float min_g = std::max(0.1f, cap.min_gain);
    const float max_g = std::max(min_g * 1.1f, cap.max_gain);
    const float cur_g = std::max(min_g, meta.analog_gain);
    const float log_a = std::log2(cur_g / min_g);
    const float log_a_max = std::max(0.5f, std::log2(max_g / min_g));
    const float analog_norm = std::max(0.0f, std::min(1.0f, log_a / log_a_max));

    const float isp_g = std::max(1.0f, meta.isp_digital_gain);
    const float digital_ev = std::max(0.0f, std::log2(isp_g));
    const float digital_norm = std::max(0.0f, std::min(1.0f, digital_ev / 1.5f));
    return std::max(0.0f, std::min(1.0f, 0.65f * analog_norm + 0.35f * digital_norm));
}

void DualCameraService::MaybeAdaptIspDenoise(const domain::SyncedDualFrame& frame) {
    if (!isp_auto_denoise_.load(std::memory_order_relaxed)) return;
    if (aeb_active_.load(std::memory_order_relaxed)) return;

    const uint64_t now_us = NowUs();
    uint64_t prev_us = last_isp_adapt_us_.load(std::memory_order_relaxed);
    // Rate-limit HW ISP tuning updates to <= 0.67 Hz (1.5s) off the preview critical path
    if (prev_us > 0ULL && (now_us - prev_us) < 1500000ULL) return;
    if (!last_isp_adapt_us_.compare_exchange_strong(prev_us, now_us, std::memory_order_relaxed)) {
        return;
    }

    const domain::IspDenoiseMode cfg_mode = isp_denoise_mode_.load(std::memory_order_relaxed);
    const float base_dn = isp_base_denoise_.load(std::memory_order_relaxed);
    const float base_ee = isp_base_edge_enhance_.load(std::memory_order_relaxed);
    const bool raw_ob_auto = isp_raw_ob_auto_.load(std::memory_order_relaxed);
    const float raw_ob_max = isp_raw_ob_max_delta_.load(std::memory_order_relaxed);
    const float defog_amt = isp_defog_amount_.load(std::memory_order_relaxed);

    // 60fps safety guard for AUTO mode: if a future higher-res sensor cannot sustain >=92% target FPS
    // under HIGH_QUALITY RAW BNR+3D TNR, gracefully downgrade to FAST (zero hardcoded sensor logic!).
    if (cfg_mode == domain::IspDenoiseMode::AUTO && !hq_fps_degraded_ &&
        frame.power_mode != domain::SensorPowerMode::WARMUP_WIDE &&
        frame.power_mode != domain::SensorPowerMode::WARMUP_TELE) {
        double target_fps = static_cast<double>(std::max(15, wide_profile_.fps));
        if (sync_engine_) {
            const uint64_t eff_p = sync_engine_->GetEffectivePeriodUs();
            if (eff_p >= 8333ULL) {
                target_fps = std::min(target_fps, 1e6 / static_cast<double>(eff_p));
            }
        }
        target_fps = std::max(15.0, target_fps);
        const double min_ok_fps = target_fps * 0.92;
        bool fps_low = false;
        if (frame.wide.valid && frame.stats.wide_fps > 5.0 && frame.stats.wide_fps < min_ok_fps) {
            fps_low = true;
        }
        if (frame.tele.valid && frame.stats.tele_fps > 5.0 && frame.stats.tele_fps < min_ok_fps) {
            fps_low = true;
        }
        if (fps_low) {
            if (++hq_low_fps_streak_ >= 3) {
                hq_fps_degraded_ = true;
                UMD_LOG_WARN(UMD_LOG_CONFIG,
                             "ISP AUTO denoise FPS guard triggered (W=%.1f T=%.1f < %.1f fps) -> degrading HIGH_QUALITY to FAST",
                        frame.stats.wide_fps, frame.stats.tele_fps, min_ok_fps);
            }
        } else {
            hq_low_fps_streak_ = 0;
        }
    }

    const float scene_p05_y = scene_analyzer_ ? scene_analyzer_->GetState().metrics.p05_y : 0.0f;

    auto build_tuning = [&](const domain::FrameMetadata& meta,
                            const domain::Sensor3ACapability& cap,
                            bool is_tele,
                            float& out_stress) -> domain::SensorIspTuning {
        const float stress = ComputeNormalizedNoiseStress(meta, cap);
        out_stress = stress;

        domain::SensorIspTuning t{};
        if (cfg_mode == domain::IspDenoiseMode::OFF) {
            t.denoise_mode = domain::IspDenoiseMode::OFF;
        } else if (cfg_mode == domain::IspDenoiseMode::FAST) {
            t.denoise_mode = domain::IspDenoiseMode::FAST;
        } else if (cfg_mode == domain::IspDenoiseMode::HIGH_QUALITY) {
            t.denoise_mode = cap.supports_hw_hq_denoise ? domain::IspDenoiseMode::HIGH_QUALITY
                                                        : domain::IspDenoiseMode::FAST;
        } else {
            t.denoise_mode = (cap.supports_hw_hq_denoise && !hq_fps_degraded_)
                                 ? domain::IspDenoiseMode::HIGH_QUALITY
                                 : domain::IspDenoiseMode::FAST;
        }

        if (t.denoise_mode == domain::IspDenoiseMode::HIGH_QUALITY) {
            // Silicon RAW BNR + 3D TNR achieves cleaner, smear-free denoising at moderate strength
            // (verified in Stage 0 probe: 16.17ms + HQ dn~0.52 gives sig_y~0.90 with crisp detail!).
            t.denoise_strength = std::max(0.18f, std::min(0.62f, 0.18f + 0.42f * stress));
            t.edge_enhance_strength =
                std::max(0.10f, std::min(0.24f, base_ee * (1.05f - 0.45f * stress)));
        } else if (t.denoise_mode == domain::IspDenoiseMode::FAST) {
            t.denoise_strength = std::max(base_dn, std::min(0.88f, base_dn + 0.25f * stress));
            t.edge_enhance_strength =
                std::max(0.05f, std::min(0.22f, base_ee * (1.0f - 0.65f * stress)));
        } else {
            t.denoise_strength = 0.0f;
            t.edge_enhance_strength = base_ee;
        }

        // Closed-loop RAW-domain Optical Black subtraction when high digital gain lifts dark pedestal
        // (100% sensor-agnostic: strictly requires runtime-discovered native OB & lifted p05_y!).
        const float isp_g = std::max(1.0f, meta.isp_digital_gain);
        if (raw_ob_auto && cap.supports_hw_optical_black && isp_g > 1.20f && scene_p05_y > 24.0f) {
            const float haze_excess = std::max(0.0f, std::min(1.0f, (scene_p05_y - 22.0f) / 38.0f));
            const float gain_factor = std::max(0.0f, std::min(1.0f, (isp_g - 1.15f) / 1.40f));
            t.optical_black_delta = raw_ob_max * haze_excess * gain_factor;
            t.optical_black_enable = (t.optical_black_delta > 0.0005f);
        }

        if (cap.supports_hw_defog && defog_amt > 0.005f && (is_tele || isp_g > 1.30f)) {
            t.defog_enable = true;
            t.defog_amount = defog_amt;
        }
        return t;
    };

    auto tuning_changed = [](bool has_prev,
                             const domain::SensorIspTuning& prev,
                             const domain::SensorIspTuning& cur) -> bool {
        if (!has_prev) return true;
        return (prev.denoise_mode != cur.denoise_mode) ||
               (std::fabs(prev.denoise_strength - cur.denoise_strength) >= 0.05f) ||
               (std::fabs(prev.edge_enhance_strength - cur.edge_enhance_strength) >= 0.03f) ||
               (prev.optical_black_enable != cur.optical_black_enable) ||
               (std::fabs(prev.optical_black_delta - cur.optical_black_delta) >= 0.0015f) ||
               (prev.defog_enable != cur.defog_enable) ||
               (std::fabs(prev.defog_amount - cur.defog_amount) >= 0.02f);
    };

    float wide_stress = -1.0f;
    float tele_stress = -1.0f;

    if (wide_source_ && wide_source_->IsOpen() && frame.wide.valid && frame.wide.meta.analog_gain > 0.5f) {
        const auto cap = wide_source_->Get3ACapability();
        const auto next_t = build_tuning(frame.wide.meta, cap, false, wide_stress);
        if (tuning_changed(has_wide_isp_tuning_, last_wide_isp_tuning_, next_t)) {
            if (CAM_SUCCEEDED(wide_source_->SetIspTuning(next_t))) {
                last_wide_isp_tuning_ = next_t;
                has_wide_isp_tuning_ = true;
            }
        }
    }
    if (tele_source_ && tele_source_->IsOpen() && frame.tele.valid && frame.tele.meta.analog_gain > 0.5f) {
        const auto cap = tele_source_->Get3ACapability();
        const auto next_t = build_tuning(frame.tele.meta, cap, true, tele_stress);
        if (tuning_changed(has_tele_isp_tuning_, last_tele_isp_tuning_, next_t)) {
            if (CAM_SUCCEEDED(tele_source_->SetIspTuning(next_t))) {
                last_tele_isp_tuning_ = next_t;
                has_tele_isp_tuning_ = true;
            }
        }
        // Closed-loop residual LSC black-floor dehaze: skipped when Midtone-Preserving Shadow-Toe
        // LUT is active (prevents double-crushing shadows & linear midtone drift on dark scenes).
        if (tele_lsc_ && tele_lsc_->IsActive()) {
            const float isp_g = std::max(1.0f, frame.tele.meta.isp_digital_gain);
            const float p05_factor = (scene_p05_y > 1.0f)
                                         ? std::max(0.0f, std::min(1.0f, (scene_p05_y - 20.0f) / 32.0f))
                                         : 1.0f;
            const bool toe_active = shadow_toe_enable_.load(std::memory_order_relaxed);
            const float max_extra = toe_active ? 0.0f : (next_t.optical_black_enable ? 2.0f : 4.0f);
            const float extra_bf =
                std::max(0.0f, std::min(max_extra, (isp_g - 1.25f) * 3.0f)) * p05_factor;
            const float dyn_bf = std::max(0.0f, std::min(10.5f, tele_base_black_floor_ + extra_bf));
            if (last_applied_tele_bf_ < 0.0f || std::fabs(dyn_bf - last_applied_tele_bf_) >= 0.8f) {
                tele_lsc_->SetToneParams(dyn_bf, tele_base_sat_gain_, false);
                last_applied_tele_bf_ = dyn_bf;
            }
        }
    }

    // Feed active sensor's normalized noise stress into ZoomSatController so clean sensors / daylight
    // automatically back off software zoom filtering to zero!
    if (zoom_sat_) {
        float active_stress = 0.5f;
        if (frame.power_mode == domain::SensorPowerMode::SINGLE_TELE && tele_stress >= 0.0f) {
            active_stress = tele_stress;
        } else if (frame.power_mode == domain::SensorPowerMode::SINGLE_WIDE && wide_stress >= 0.0f) {
            active_stress = wide_stress;
        } else if (tele_stress >= 0.0f && wide_stress >= 0.0f) {
            active_stress = std::max(wide_stress, tele_stress);
        } else if (tele_stress >= 0.0f) {
            active_stress = tele_stress;
        } else if (wide_stress >= 0.0f) {
            active_stress = wide_stress;
        }
        zoom_sat_->SetNoiseStress(active_stress);
        // Closed-loop midtone-preserving shadow-toe LUT calibrated between Wide (1.80x center ROI)
        // and Tele (2.85x center ROI) so Tele's post-LUT p05 matches Wide's p05 across handoff!
        auto sample_roi_p05 = [](const domain::FrameBuffer& fb, int pct_lo, int pct_hi,
                                 float fallback) -> float {
            if (!fb.HasValidPixels() || !detail::IsSupportedColorFormat(fb.format) ||
                fb.YPlane() == nullptr || fb.width < 32 || fb.height < 32) {
                return fallback;
            }
            const int w = fb.width;
            const int h = fb.height;
            const int x0 = (w * pct_lo) / 100;
            const int x1 = (w * pct_hi) / 100;
            const int y0 = (h * pct_lo) / 100;
            const int y1 = (h * pct_hi) / 100;
            const int sx = std::max(2, (x1 - x0) / 24);
            const int sy = std::max(2, (y1 - y0) / 14);
            uint32_t hist[256] = {0};
            uint32_t cnt = 0;
            for (int y = y0; y < y1; y += sy) {
                for (int x = x0; x < x1; x += sx) {
                    ++hist[detail::SamplePixelLuma(fb, x, y)];
                    ++cnt;
                }
            }
            if (cnt == 0U) return fallback;
            const uint32_t target = std::max<uint32_t>(1U, (cnt * 5U) / 100U);
            uint32_t acc = 0;
            for (int v = 0; v < 256; ++v) {
                acc += hist[v];
                if (acc >= target) return static_cast<float>(v);
            }
            return fallback;
        };
        const bool toe_en = shadow_toe_enable_.load(std::memory_order_relaxed);
        const float toe_max = shadow_toe_strength_.load(std::memory_order_relaxed);
        // Convert studio-range NV12 Y [16..235] to full-range BGR luma [0..255] so Shadow-Toe
        // analytical gamma matches the exact BGR domain where ApplyShadowToeBgr operates!
        auto to_bgr_luma = [](const domain::FrameBuffer& fb, float y_val) -> float {
            if (fb.format == domain::PixelFormat::NV12 ||
                fb.format == domain::PixelFormat::NV21 ||
                fb.format == domain::PixelFormat::I420) {
                return std::max(0.0f, std::min(255.0f, (y_val - 16.0f) * 1.16438356f));
            }
            return y_val;
        };
        const float wide_p05_raw = sample_roi_p05(frame.wide, 22, 78, scene_p05_y);
        const float tele_p05_raw = sample_roi_p05(frame.tele, 15, 85, wide_p05_raw);
        const float wide_p05_bgr = to_bgr_luma(frame.wide, wide_p05_raw);
        const float tele_p05_bgr = to_bgr_luma(frame.tele, tele_p05_raw);
        float wide_eff = 0.0f;
        float tele_eff = 0.0f;
        ZoomSatController::ComputeAlignedShadowToeStrengths(
            wide_p05_bgr, tele_p05_bgr, toe_max, wide_eff, tele_eff);
        // Only update Tele's differential shadow-toe strength when BOTH cameras are live;
        // in SINGLE_TELE/SINGLE_WIDE preserve previously calibrated Tele strength!
        if (frame.wide.HasValidPixels() && frame.tele.HasValidPixels()) {
            zoom_sat_->SetShadowToeParams(toe_en, wide_eff, tele_eff);
        } else if (frame.wide.HasValidPixels()) {
            zoom_sat_->SetShadowToeParams(toe_en, wide_eff, -1.0f);
        }
    }
}

void DualCameraService::HandleSceneActionHooks(const SceneEvalAction& action) {
    if (action.decision == domain::SceneDecision::BACKLIGHT) {
        OnBacklightSceneHook(action);
    } else if (action.decision == domain::SceneDecision::NIGHT) {
        OnNightSceneHook(action);
    }
}

void DualCameraService::OnBacklightSceneHook(const SceneEvalAction& action) {
    // Reserved BACKLIGHT hook (off preview critical path): strictly yields to user Tap-to-AE
    // and preserves manual mode behavior by default while exposing trace/log observability.
    const auto sc = GetSceneState();
    if (!sc.enabled || sc.ae_region.active) {
        return;
    }
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_BacklightEvHint_x100",
                      static_cast<int64_t>(action.ev_compensation * 100.0f));
    UMD_LOG_VERBOSE(UMD_LOG_SCENE,
                    "BACKLIGHT hook ready: evComp=%+.2f roiHint=%d(%.2f,%.2f sz=%.2f) hdrHint=%d contrast=%.1f",
                    static_cast<double>(action.ev_compensation),
                    action.ae_region_hint.active ? 1 : 0,
                    static_cast<double>(action.ae_region_hint.norm_x),
                    static_cast<double>(action.ae_region_hint.norm_y),
                    static_cast<double>(action.ae_region_hint.box_size),
                    action.hdr_trigger_hint ? 1 : 0,
                    static_cast<double>(sc.metrics.backlight_contrast));
}

void DualCameraService::OnNightSceneHook(const SceneEvalAction& action) {
    // Reserved NIGHT hook (off preview critical path): preserves manual ISP/AE settings by default
    // and signals night denoise readiness for future multi-frame / strong ISP denoise policies.
    const auto sc = GetSceneState();
    if (!sc.enabled) {
        return;
    }
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_NightDenoiseHint", action.night_denoise_hint ? 1 : 0);
    UMD_LOG_VERBOSE(UMD_LOG_SCENE,
                    "NIGHT hook ready: denoiseHint=%d ev100=%.1f meanY=%.1f p05=%.1f sh=%.1f%%",
                    action.night_denoise_hint ? 1 : 0,
                    static_cast<double>(sc.metrics.ev100),
                    static_cast<double>(sc.metrics.mean_y),
                    static_cast<double>(sc.metrics.p05_y),
                    static_cast<double>(sc.metrics.shadow_underexp_ratio * 100.0f));
}

CamResult DualCameraService::SetSatPowerSave(bool enable) {
    if (!zoom_sat_) return CAM_RESULT_E_NOT_READY;
    CamResult r = zoom_sat_->SetPowerSaveEnabled(enable);
    if (!enable) {
        // Disabling SAT power-save immediately invalidates any queued or pending SAT downgrade!
        std::lock_guard<std::mutex> lock(power_mtx_);
        power_epoch_.fetch_add(1, std::memory_order_acq_rel);
        if (has_pending_power_req_ && pending_power_from_sat_) {
            if (pending_standby_fence_ && !pending_standby_fence_->IsSignaled()) {
                (void)pending_standby_fence_->Signal(CAM_RESULT_E_NOT_READY);
            }
            pending_standby_fence_.reset();
            has_pending_power_req_ = false;
            pending_power_from_sat_ = false;
        }
    } else if (dual_lease_count_.load(std::memory_order_relaxed) <= 0) {
        const auto cur = GetPowerMode();
        const auto desired = zoom_sat_->ComputeDesiredPowerMode(cur);
        if (desired != cur) {
            (void)RequestPowerModeAsyncImpl(desired, true);
        }
    }
    return r;
}

CamResult DualCameraService::SetMainCameraSource(domain::MainCameraSource src) {
    if (!zoom_sat_) return CAM_RESULT_E_NOT_READY;
    CamResult r = zoom_sat_->SetMainCameraSource(src);
    if (zoom_sat_->IsPowerSaveEnabled() &&
        dual_lease_count_.load(std::memory_order_relaxed) <= 0) {
        const auto cur = GetPowerMode();
        const auto desired = zoom_sat_->ComputeDesiredPowerMode(cur);
        if (desired != cur) {
            (void)RequestPowerModeAsyncImpl(desired, true);
        }
    }
    return r;
}

domain::MainCameraSource DualCameraService::GetMainCameraSource() const {
    return zoom_sat_ ? zoom_sat_->GetMainCameraSource() : domain::MainCameraSource::AUTO_SAT;
}

void DualCameraService::ResetZoomAlignment() {
    if (zoom_sat_) zoom_sat_->ResetAlignment();
}

domain::ZoomSatStats DualCameraService::GetZoomStats() const {
    return zoom_sat_ ? zoom_sat_->GetStats(GetPowerMode()) : domain::ZoomSatStats{};
}

CamResult DualCameraService::ApplyMasterExposureComp(float ev) {
    const auto pmode = GetPowerMode();
    const bool sync_off = (three_a_sync_ && three_a_sync_->GetMode() == domain::ThreeASyncMode::OFF);
    CamResult res = CAM_RESULT_E_NOT_SUPPORTED;
    if (pmode == domain::SensorPowerMode::SINGLE_TELE) {
        if (tele_source_ && tele_source_->IsOpen()) {
            res = tele_source_->SetExposureCompensation(ev);
        }
    } else {
        if (wide_source_ && wide_source_->IsOpen()) {
            res = wide_source_->SetExposureCompensation(ev);
        }
        if (sync_off && tele_source_ && tele_source_->IsOpen()) {
            (void)tele_source_->SetExposureCompensation(ev);
        }
    }
    return res;
}

CamResult DualCameraService::SetSceneEnabled(bool enable) {
    if (!scene_analyzer_) return CAM_RESULT_E_NOT_READY;
    scene_analyzer_->SetEnabled(enable);
    if (!enable) {
        (void)ApplyMasterExposureComp(0.0f);
    }
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetHighlightAeEnabled(bool enable) {
    if (!scene_analyzer_) return CAM_RESULT_E_NOT_READY;
    scene_analyzer_->SetHighlightAeEnabled(enable);
    if (!enable) {
        (void)ApplyMasterExposureComp(0.0f);
    }
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetGlareMode(domain::GlareMode mode) {
    if (!scene_analyzer_) return CAM_RESULT_E_NOT_READY;
    scene_analyzer_->SetGlareMode(mode);
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetGlareOverlay(bool enable) {
    if (!scene_analyzer_) return CAM_RESULT_E_NOT_READY;
    scene_analyzer_->SetGlareOverlay(enable);
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetAeRegion(float norm_x, float norm_y, float box_size, float weight,
                                         int target_cam) {
    auto clamp01 = [](float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); };
    domain::AeRegionConfig cfg{};
    cfg.active = true;
    cfg.norm_x = clamp01(norm_x);
    cfg.norm_y = clamp01(norm_y);
    cfg.box_size = (box_size < 0.05f) ? 0.05f : ((box_size > 0.80f) ? 0.80f : box_size);
    cfg.weight = (weight < 0.1f) ? 0.1f : ((weight > 10.0f) ? 10.0f : weight);

    const auto pmode = GetPowerMode();
    const bool sync_off = (three_a_sync_ && three_a_sync_->GetMode() == domain::ThreeASyncMode::OFF);

    // Helper: map Tele normalized (tx, ty) -> Wide normalized (wx, wy) via inverse A_w2t
    auto map_tele_to_wide = [&](float tx, float ty, float& out_wx, float& out_wy) {
        const auto zs = GetZoomStats();
        const auto& al = zs.alignment;
        if (al.valid && wide_profile_.width > 0 && wide_profile_.height > 0 &&
            tele_profile_.width > 0 && tele_profile_.height > 0) {
            const double a = static_cast<double>(al.affine_w2t[0]);
            const double b = static_cast<double>(al.affine_w2t[1]);
            const double c = static_cast<double>(al.affine_w2t[2]);
            const double d = static_cast<double>(al.affine_w2t[3]);
            const double e = static_cast<double>(al.affine_w2t[4]);
            const double f = static_cast<double>(al.affine_w2t[5]);
            const double det = a * e - b * d;
            if (std::fabs(det) > 1e-6) {
                const double px_t = static_cast<double>(tx) * static_cast<double>(tele_profile_.width) - c;
                const double py_t = static_cast<double>(ty) * static_cast<double>(tele_profile_.height) - f;
                const double px_w = (e * px_t - b * py_t) / det;
                const double py_w = (-d * px_t + a * py_t) / det;
                out_wx = clamp01(static_cast<float>(px_w / static_cast<double>(wide_profile_.width)));
                out_wy = clamp01(static_cast<float>(py_w / static_cast<double>(wide_profile_.height)));
                return;
            }
        }
        // Fallback centered optical scale mapping (uses configured sat_default_scale, e.g. 7.75x)
        float fallback_s = 7.75f;
        {
            std::lock_guard<std::mutex> slock(settings_mutex_);
            fallback_s = settings_.sat_default_scale;
        }
        const float s = (al.scale >= 1.15f && al.scale <= 9.5f) ? al.scale : fallback_s;
        out_wx = clamp01(0.5f + (tx - 0.5f) / s);
        out_wy = clamp01(0.5f + (ty - 0.5f) / s);
    };

    if (scene_analyzer_) {
        scene_analyzer_->SetAeRegionState(cfg);
    }
    // User Tap-to-AE overrides Highlight-Weighted AE: reset EV offset cleanly to 0
    (void)ApplyMasterExposureComp(0.0f);

    CamResult res = CAM_RESULT_E_NOT_SUPPORTED;
    if (pmode == domain::SensorPowerMode::SINGLE_TELE) {
        if (tele_source_ && tele_source_->IsOpen()) {
            res = tele_source_->SetAeRegion(cfg.norm_x, cfg.norm_y, cfg.box_size, cfg.weight);
        }
    } else if (sync_off) {
        // 3A Sync OFF (independent cameras): ONLY meter the camera the user actually clicked!
        // Never send unmapped Wide coords to Tele (different FOVs cause one camera to blow out!)
        if (target_cam == 1) {
            if (tele_source_ && tele_source_->IsOpen()) {
                res = tele_source_->SetAeRegion(cfg.norm_x, cfg.norm_y, cfg.box_size, cfg.weight);
            }
        } else {
            if (wide_source_ && wide_source_->IsOpen()) {
                res = wide_source_->SetAeRegion(cfg.norm_x, cfg.norm_y, cfg.box_size, cfg.weight);
            }
        }
    } else {
        // 3A Sync ON (Master-Slave): meter Wide Master so Tele follows smoothly in lockstep!
        // If user clicked on Tele (right half), inverse-project Tele coords -> Wide so BOTH
        // cameras meter on that exact same physical object!
        float wx = cfg.norm_x;
        float wy = cfg.norm_y;
        float wbox = cfg.box_size;
        if (target_cam == 1) {
            map_tele_to_wide(cfg.norm_x, cfg.norm_y, wx, wy);
            wbox = std::max(0.10f, cfg.box_size / 1.5f);
            UMD_LOG(UMD_LOG_AE,
                    "Tap-to-AE on TELE (%.2f,%.2f) -> inverse-mapped to WIDE Master (%.2f,%.2f)",
                    static_cast<double>(cfg.norm_x), static_cast<double>(cfg.norm_y),
                    static_cast<double>(wx), static_cast<double>(wy));
        }
        if (wide_source_ && wide_source_->IsOpen()) {
            res = wide_source_->SetAeRegion(wx, wy, wbox, cfg.weight);
        }
    }
    return res;
}

CamResult DualCameraService::ResetAeRegion() {
    domain::AeRegionConfig cfg{};
    cfg.active = false;
    if (scene_analyzer_) {
        scene_analyzer_->SetAeRegionState(cfg);
    }
    CamResult res = CAM_RESULT_SUCCESS;
    if (wide_source_ && wide_source_->IsOpen()) {
        CamResult r = wide_source_->ResetAeRegion();
        if (r != CAM_RESULT_E_NOT_SUPPORTED) res = r;
    }
    if (tele_source_ && tele_source_->IsOpen()) {
        CamResult r = tele_source_->ResetAeRegion();
        if (res == CAM_RESULT_E_NOT_SUPPORTED) res = r;
    }
    return res;
}

void DualCameraService::SetEisNodeCreator(EisNodeCreatorFn creator) {
    std::lock_guard<std::mutex> lk(eis_hook_mtx_);
    eis_node_creator_ = std::move(creator);
}

void DualCameraService::SetEisStateChangeCallback(EisStateChangeFn cb) {
    std::lock_guard<std::mutex> lk(eis_hook_mtx_);
    eis_state_cb_ = std::move(cb);
}

CamResult DualCameraService::SetEisEnabled(bool enable) {
    const bool prev_effective = IsEisEnabled();
    CamResult rc = CAM_RESULT_SUCCESS;
    if (!enable) {
        eis_runtime_enabled_.store(false, std::memory_order_release);
    } else if (!eis_override_enabled_.load(std::memory_order_acquire)) {
        // Hard master gate from cam_override_settings.txt (eisEnable=0): fail-closed, keep off.
        eis_runtime_enabled_.store(false, std::memory_order_release);
        rc = CAM_RESULT_E_NOT_SUPPORTED;
    } else {
        eis_runtime_enabled_.store(true, std::memory_order_release);
    }
    const bool new_effective = IsEisEnabled();
    if (new_effective != prev_effective) {
        EisStateChangeFn cb;
        {
            std::lock_guard<std::mutex> lk(eis_hook_mtx_);
            cb = eis_state_cb_;
        }
        if (cb) {
            cb(new_effective);
        }
    }
    return rc;
}

CamResult DualCameraService::SetAeLock(bool locked) {
    ae_locked_.store(locked, std::memory_order_release);
    const auto pmode = GetPowerMode();
    const bool sync_off = (three_a_sync_ && three_a_sync_->GetMode() == domain::ThreeASyncMode::OFF);
    CamResult res = CAM_RESULT_E_NOT_SUPPORTED;
    if (pmode == domain::SensorPowerMode::SINGLE_TELE) {
        if (tele_source_ && tele_source_->IsOpen()) {
            res = tele_source_->SetAeLock(locked);
        }
    } else {
        if (wide_source_ && wide_source_->IsOpen()) {
            res = wide_source_->SetAeLock(locked);
        }
        if (sync_off && tele_source_ && tele_source_->IsOpen()) {
            CamResult tr = tele_source_->SetAeLock(locked);
            if (res == CAM_RESULT_E_NOT_SUPPORTED) res = tr;
        }
    }
    return res;
}

CamResult DualCameraService::SetExposureCompensation(float ev) {
    const float clamped = (ev < -2.0f) ? -2.0f : ((ev > 2.0f) ? 2.0f : ev);
    manual_ev_offset_.store(clamped, std::memory_order_release);
    has_manual_ev_.store(true, std::memory_order_release);
    return ApplyMasterExposureComp(clamped);
}

domain::SceneState DualCameraService::GetSceneState() const {
    return scene_analyzer_ ? scene_analyzer_->GetState() : domain::SceneState{};
}

CamResult DualCameraService::SetPhotoMode(domain::PhotoMode mode) {
    if (!photo_capture_) return CAM_RESULT_E_NOT_READY;
    photo_capture_->SetDefaultMode(mode);
    return CAM_RESULT_SUCCESS;
}

domain::PhotoMode DualCameraService::GetPhotoMode() const {
    return photo_capture_ ? photo_capture_->GetDefaultMode() : domain::PhotoMode::AUTO;
}

CamResult DualCameraService::TriggerPhotoCapture(domain::PhotoMode mode_override,
                                                 bool use_default_mode,
                                                 bool save_nv12,
                                                 bool wait_complete,
                                                 domain::PhotoCaptureStatus& out_status) {
    if (!photo_capture_) return CAM_RESULT_E_NOT_READY;
    const domain::PhotoMode mode = use_default_mode ? photo_capture_->GetDefaultMode() : mode_override;
    const domain::SceneState sc = GetSceneState();

    std::vector<domain::GlareRoi> glare_rois;
    if (scene_analyzer_) {
        (void)scene_analyzer_->GetActiveGlareRois(glare_rois, nullptr);
    }

    const auto pmode = GetPowerMode();
    domain::CameraId active_cam =
        (pmode == domain::SensorPowerMode::SINGLE_TELE) ? domain::CameraId::TELE : domain::CameraId::WIDE;
    if (zoom_sat_ && pmode == domain::SensorPowerMode::DUAL_SYNC) {
        active_cam = zoom_sat_->GetStats(pmode).active_camera;
    }
    std::shared_ptr<ports::ICameraSource> primary =
        (active_cam == domain::CameraId::TELE) ? tele_source_ : wide_source_;

    auto aeb_gate = [this](bool active) {
        aeb_active_.store(active, std::memory_order_relaxed);
        if (!active) {
            aeb_preview_hold_until_us_.store(NowUs() + 180000ULL, std::memory_order_relaxed);
        }
        if (scene_analyzer_) scene_analyzer_->SetAebSuspended(active);
        if (three_a_sync_) three_a_sync_->SetAebSuspended(active);
    };

    return photo_capture_->TriggerCapture(
        mode, save_nv12, sc.decision, std::move(glare_rois),
        std::move(primary), std::move(aeb_gate), wait_complete, out_status,
        active_cam, tele_lsc_.get());
}

domain::PhotoCaptureStatus DualCameraService::GetLastPhotoStatus() const {
    return photo_capture_ ? photo_capture_->GetLastStatus() : domain::PhotoCaptureStatus{};
}

CamResult DualCameraService::CalibrateTeleLsc(domain::LscStatus& out_status,
                                              std::string* out_detail,
                                              bool radial_scene_fit) {
    if (!tele_lsc_) return CAM_RESULT_E_NOT_READY;

    // Auto-wake Tele via DualLease if currently in SINGLE_WIDE power-save mode
    struct ScopedDualLease {
        DualCameraService* svc{nullptr};
        ~ScopedDualLease() { if (svc) svc->ReleaseDualLease(); }
    } lease{this};
    auto ready_fence = AcquireDualLease();
    if (ready_fence) {
        (void)ready_fence->Wait(1600);
        const uint64_t deadline = NowUs() + 350000ULL;
        while (NowUs() < deadline) {
            {
                std::lock_guard<std::mutex> lock(frame_mutex_);
                if (latest_frame_ && latest_frame_->tele.HasValidPixels()) {
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    }

    // Reset closed-loop 3A WB trims back to 1.0 BEFORE capturing raw calibration frames so
    // stale pre-LSC trims (e.g. wbTrimB=0.87) never contaminate the calibrated LUT!
    if (three_a_sync_) {
        three_a_sync_->ResetWbTrims();
        std::this_thread::sleep_for(std::chrono::milliseconds(220));
    }

    // Collect up to 5 distinct raw uncorrected zero-copy Tele NV12 frames (~85ms at 60fps)
    std::vector<std::shared_ptr<domain::SyncedDualFrame>> held_refs;
    std::vector<domain::FrameBuffer> raw_frames;
    held_refs.reserve(5);
    raw_frames.reserve(5);
    uint64_t last_seq = 0;

    const int poll_sleep_ms =
        sync_engine_ ? std::max(18, static_cast<int>(sync_engine_->GetEffectivePeriodUs() / 1000ULL) + 2)
                     : 18;
    for (int attempt = 0; attempt < 25 && raw_frames.size() < 5U; ++attempt) {
        std::shared_ptr<domain::SyncedDualFrame> f;
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            f = latest_frame_;
        }
        if (f && f->tele.HasValidPixels() && detail::IsSupportedColorFormat(f->tele.format) &&
            (raw_frames.empty() || f->tele.seq != last_seq)) {
            last_seq = f->tele.seq;
            held_refs.push_back(f);
            raw_frames.push_back(f->tele);
        }
        if (raw_frames.size() < 5U) {
            std::this_thread::sleep_for(std::chrono::milliseconds(poll_sleep_ms));
        }
    }

    CamResult res = radial_scene_fit
                        ? tele_lsc_->CalibrateRadialFromSceneNv12(raw_frames, out_detail)
                        : tele_lsc_->CalibrateFromNv12Frames(raw_frames, out_detail);
    out_status = tele_lsc_->GetStatus();
    if (CAM_SUCCEEDED(res)) {
        if (three_a_sync_) {
            three_a_sync_->ResetWbTrims();
        }
        std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
        cached_jpeg_.clear();
    }
    return res;
}

CamResult DualCameraService::SetTeleLscToneParams(float black_floor, float sat_gain) {
    if (!tele_lsc_) return CAM_RESULT_E_NOT_READY;
    tele_base_black_floor_ = black_floor;
    tele_base_sat_gain_ = sat_gain;
    last_applied_tele_bf_ = black_floor;
    tele_lsc_->SetToneParams(black_floor, sat_gain, true);
    {
        std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
        cached_jpeg_.clear();
    }
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetTeleLscEnabled(bool enable) {
    if (!tele_lsc_) return CAM_RESULT_E_NOT_READY;
    tele_lsc_->SetEnabled(enable);
    {
        std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
        cached_jpeg_.clear();
    }
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::ResetTeleLsc() {
    if (!tele_lsc_) return CAM_RESULT_E_NOT_READY;
    CamResult res = tele_lsc_->Reset();
    {
        std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
        cached_jpeg_.clear();
    }
    return res;
}

domain::LscStatus DualCameraService::GetTeleLscStatus() const {
    return tele_lsc_ ? tele_lsc_->GetStatus() : domain::LscStatus{};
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

void DualCameraService::ComputePreviewTileSize(int src_w, int src_h, int max_w, int max_h,
                                               int& out_w, int& out_h) noexcept {
    detail::ComputeAspectFitSize(src_w, src_h, max_w, max_h, out_w, out_h);
}

ActiveFormatStatus DualCameraService::GetFormatStatus() const {
    ActiveFormatStatus st{};
    {
        std::lock_guard<std::mutex> lock(format_mtx_);
        st.wide_requested = wide_profile_;
        st.tele_requested = tele_profile_;
        st.wide_active = wide_profile_;
        st.tele_active = tele_profile_;
    }
    if (wide_source_) {
        if (wide_source_->IsOpen()) {
            const auto ap = wide_source_->GetActiveProfile();
            if (ap.width > 0 && ap.height > 0) st.wide_active = ap;
        }
        st.wide_ring_capacity = wide_source_->GetActiveRingCapacity();
        st.supported_modes = wide_source_->GetSupportedModes();
        st.supported_pixel_formats = wide_source_->GetSupportedPixelFormats();
    }
    if (tele_source_) {
        if (tele_source_->IsOpen()) {
            const auto ap = tele_source_->GetActiveProfile();
            if (ap.width > 0 && ap.height > 0) st.tele_active = ap;
        }
        st.tele_ring_capacity = tele_source_->GetActiveRingCapacity();
        if (st.supported_modes.empty()) st.supported_modes = tele_source_->GetSupportedModes();
        if (st.supported_pixel_formats.empty()) {
            st.supported_pixel_formats = tele_source_->GetSupportedPixelFormats();
        }
    }
    if (st.supported_pixel_formats.empty()) {
        st.supported_pixel_formats = {domain::PixelFormat::NV12};
    }
    if (sync_engine_) {
        st.effective_period_us = sync_engine_->GetEffectivePeriodUs();
    } else if (st.wide_requested.fps > 0) {
        st.effective_period_us = 1000000ULL / static_cast<uint64_t>(st.wide_requested.fps);
    }
    return st;
}

CamResult DualCameraService::ReconfigureFormat(int width, int height, int fps,
                                               domain::PixelFormat pixel_format,
                                               ActiveFormatStatus* out_status,
                                               std::string* out_detail) {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "DualCameraService::ReconfigureFormat");
    auto finish = [this, out_status](CamResult r) -> CamResult {
        if (out_status) {
            *out_status = GetFormatStatus();
        }
        return r;
    };
    if (width < 64 || width > 8192 || (width & 1) != 0 ||
        height < 64 || height > 8192 || (height & 1) != 0 ||
        fps < 1 || fps > 240) {
        if (out_detail) {
            *out_detail = "invalid format parameters (width/height must be even in [64..8192], fps in [1..240])";
        }
        return finish(CAM_RESULT_E_INVALID_PARAM);
    }

    if (!detail::IsSupportedColorFormat(pixel_format)) {
        if (out_detail) {
            *out_detail = std::string("unsupported pixel format: ") + domain::PixelFormatToStr(pixel_format);
        }
        return finish(CAM_RESULT_E_NOT_SUPPORTED);
    }

    std::lock_guard<std::mutex> rlock(reconfig_mtx_);
    if (!sync_engine_) {
        if (out_detail) *out_detail = "sync_engine not initialized";
        return finish(CAM_RESULT_E_NOT_READY);
    }

    std::vector<domain::PixelFormat> supported_fmts;
    if (wide_source_) supported_fmts = wide_source_->GetSupportedPixelFormats();
    if (supported_fmts.empty() && tele_source_) supported_fmts = tele_source_->GetSupportedPixelFormats();
    if (supported_fmts.empty()) supported_fmts = {domain::PixelFormat::NV12};
    bool fmt_ok = false;
    for (auto f : supported_fmts) {
        if (f == pixel_format) {
            fmt_ok = true;
            break;
        }
    }
    if (!fmt_ok) {
        if (out_detail) {
            *out_detail = std::string("backend does not support pixel format: ") +
                          domain::PixelFormatToStr(pixel_format);
        }
        return finish(CAM_RESULT_E_NOT_SUPPORTED);
    }

    domain::CameraProfile prev_wide{};
    domain::CameraProfile prev_tele{};
    {
        std::lock_guard<std::mutex> flock(format_mtx_);
        prev_wide = wide_profile_;
        prev_tele = tele_profile_;
    }

    if (prev_wide.width == width && prev_wide.height == height &&
        prev_wide.fps == fps && prev_wide.pixel_format == pixel_format) {
        if (out_detail) *out_detail = "format unchanged";
        return finish(CAM_RESULT_SUCCESS);
    }

    const bool was_running = running_.load(std::memory_order_relaxed);
    domain::SensorPowerMode prev_mode = GetPowerMode();
    if (prev_mode == domain::SensorPowerMode::WARMUP_TELE ||
        prev_mode == domain::SensorPowerMode::WARMUP_WIDE) {
        prev_mode = domain::SensorPowerMode::DUAL_SYNC;
    }

    domain::CameraProfile new_wide = prev_wide;
    domain::CameraProfile new_tele = prev_tele;
    new_wide.width = width;
    new_wide.height = height;
    new_wide.fps = fps;
    new_wide.pixel_format = pixel_format;
    new_tele.width = width;
    new_tele.height = height;
    new_tele.fps = fps;
    new_tele.pixel_format = pixel_format;

    (void)Stop();

    if (photo_capture_) {
        photo_capture_->ClearZsl();
    }
    {
        std::lock_guard<std::mutex> fl(frame_mutex_);
        latest_frame_.reset();
    }
    preview_handoff_q_.Clear();
    {
        std::lock_guard<std::mutex> cl(jpeg_cache_mtx_);
        cached_wide_seq_ = 0;
        cached_tele_seq_ = 0;
        std::vector<uint8_t>().swap(cached_jpeg_);
    }
    // Reclaim freed BGR / high-resolution CPU buffers back to OS immediately on format switch.
    (void)::malloc_trim(0);
    if (zoom_sat_ && (prev_wide.width != width || prev_wide.height != height)) {
        zoom_sat_->ResetAlignment();
    }

    {
        std::lock_guard<std::mutex> flock(format_mtx_);
        wide_profile_ = new_wide;
        tele_profile_ = new_tele;
    }
    pipeline_.UpdateStreamFormats(width, height, fps, pixel_format);

    CamResult res = sync_engine_->Configure(new_wide, new_tele);
    if (CAM_SUCCEEDED(res)) {
        (void)sync_engine_->SetPowerMode(prev_mode);
        res = sync_engine_->Start();
        const bool wide_open = (wide_source_ && wide_source_->IsOpen());
        const bool tele_open = (tele_source_ && tele_source_->IsOpen());
        if (!CAM_FAILED(res) && !wide_open && !tele_open) {
            res = CAM_RESULT_E_IO;
        }
    }

    if (CAM_FAILED(res)) {
        UMD_LOG_ERR(UMD_LOG_CONFIG, res,
                    "ReconfigureFormat(%dx%d@%dfps %s) failed; rolling back to %dx%d@%dfps %s",
                    width, height, fps, domain::PixelFormatToStr(pixel_format),
                    prev_wide.width, prev_wide.height, prev_wide.fps,
                    domain::PixelFormatToStr(prev_wide.pixel_format));
        {
            std::lock_guard<std::mutex> flock(format_mtx_);
            wide_profile_ = prev_wide;
            tele_profile_ = prev_tele;
        }
        pipeline_.UpdateStreamFormats(prev_wide.width, prev_wide.height, prev_wide.fps,
                                      prev_wide.pixel_format);
        (void)sync_engine_->Stop();
        (void)sync_engine_->Configure(prev_wide, prev_tele);
        (void)sync_engine_->SetPowerMode(prev_mode);
        CamResult rb_res = sync_engine_->Start();
        degraded_.store(CAM_IS_DEGRADED(rb_res), std::memory_order_relaxed);
        if (was_running && !CAM_FAILED(rb_res)) {
            (void)Start();
        }
        if (out_detail) *out_detail = "reconfigure failed; rolled back to previous format";
        return finish(res);
    }

    degraded_.store(CAM_IS_DEGRADED(res), std::memory_order_relaxed);
    last_isp_adapt_us_.store(0, std::memory_order_relaxed);
    hq_fps_degraded_ = false;
    hq_low_fps_streak_ = 0;
    if (wide_source_ && has_wide_isp_tuning_) {
        (void)wide_source_->SetIspTuning(last_wide_isp_tuning_);
    }
    if (tele_source_ && has_tele_isp_tuning_) {
        (void)tele_source_->SetIspTuning(last_tele_isp_tuning_);
    }

    if (was_running) {
        (void)Start();
    }

    UMD_LOG(UMD_LOG_CONFIG, "reconfigured capture format -> %dx%d@%dfps fmt=%s (%s)",
            width, height, fps, domain::PixelFormatToStr(pixel_format), CamResultToStr(res));
    if (out_detail) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "applied %dx%d@%dfps %s",
                      width, height, fps, domain::PixelFormatToStr(pixel_format));
        *out_detail = buf;
    }
    return finish(res);
}

void DualCameraService::SetOnDemandPreviewEnabled(bool enable) noexcept {
    on_demand_preview_enabled_.store(enable, std::memory_order_relaxed);
}

bool DualCameraService::IsOnDemandPreviewEnabled() const noexcept {
    return on_demand_preview_enabled_.load(std::memory_order_relaxed);
}

void DualCameraService::RegisterPreviewSubscriber() noexcept {
    preview_subscribers_.fetch_add(1, std::memory_order_acq_rel);
    preview_wake_gen_.fetch_add(1, std::memory_order_seq_cst);
    std::lock_guard<std::mutex> lk(preview_render_cv_mtx_);
    preview_render_cv_.notify_one();
}

void DualCameraService::UnregisterPreviewSubscriber() noexcept {
    int cur = preview_subscribers_.load(std::memory_order_acquire);
    while (cur > 0 && !preview_subscribers_.compare_exchange_weak(
                          cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
    }
    if (cur <= 1 && !HasPreviewDemand()) {
        preview_handoff_q_.Clear();
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
            cached_wide_seq_ = 0;
            cached_tele_seq_ = 0;
            std::vector<uint8_t>().swap(cached_jpeg_);
        }
        {
            std::lock_guard<std::mutex> plock(preview_frame_mtx_);
            latest_preview_frame_.reset();
            local_preview_ts_head_ = 0U;
            local_preview_ts_count_ = 0U;
            local_preview_fps_ = 0.0;
        }
        if (preview_frame_pool_) {
            preview_frame_pool_->ReleaseIdleBuffers();
        }
        std::lock_guard<std::mutex> lk(preview_render_cv_mtx_);
        preview_render_cv_.notify_one();
    }
}

int DualCameraService::GetPreviewSubscriberCount() const noexcept {
    return preview_subscribers_.load(std::memory_order_acquire);
}

bool DualCameraService::HasPreviewDemand() const noexcept {
    if (!on_demand_preview_enabled_.load(std::memory_order_relaxed)) {
        return true;
    }
    return preview_subscribers_.load(std::memory_order_acquire) > 0 ||
           pending_preview_snapshots_.load(std::memory_order_acquire) > 0U ||
           local_preview_demand_.load(std::memory_order_acquire) ||
           local_preview_rec_state_.load(std::memory_order_acquire) == RecordingState::RECORDING;
}

uint64_t DualCameraService::GetPreviewSkippedCount() const noexcept {
    return preview_skipped_count_.load(std::memory_order_relaxed);
}

void DualCameraService::SetLocalPreviewDemand(bool enable) noexcept {
    local_preview_demand_.store(enable, std::memory_order_release);
    if (enable) {
        preview_wake_gen_.fetch_add(1, std::memory_order_seq_cst);
        std::lock_guard<std::mutex> lk(preview_render_cv_mtx_);
        preview_render_cv_.notify_one();
    } else if (!HasPreviewDemand()) {
        preview_handoff_q_.Clear();
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
            cached_wide_seq_ = 0;
            cached_tele_seq_ = 0;
            std::vector<uint8_t>().swap(cached_jpeg_);
        }
        {
            std::lock_guard<std::mutex> plock(preview_frame_mtx_);
            latest_preview_frame_.reset();
            local_preview_ts_head_ = 0U;
            local_preview_ts_count_ = 0U;
            local_preview_fps_ = 0.0;
        }
        if (preview_frame_pool_) {
            preview_frame_pool_->ReleaseIdleBuffers();
        }
        std::lock_guard<std::mutex> lk(preview_render_cv_mtx_);
        preview_render_cv_.notify_one();
    }
}

bool DualCameraService::IsLocalPreviewDemand() const noexcept {
    return local_preview_demand_.load(std::memory_order_acquire);
}

uint64_t DualCameraService::ComputeGlareSignature(const domain::SyncedDualFrame& frame,
                                                  bool streaming) const noexcept {
    const auto sc_state = scene_analyzer_ ? scene_analyzer_->GetState() : domain::SceneState{};
    const bool glare_enabled = (sc_state.glare_mode != domain::GlareMode::OFF);
    const bool glare_overlay = sc_state.glare_overlay;
    const std::vector<domain::GlareRoi>& glare_rois = frame.glare_rois;
    const std::vector<domain::GlareRoi>& light_rois = frame.light_rois;
    const bool glare_active =
        glare_enabled && (!glare_rois.empty() || (glare_overlay && !light_rois.empty()));

    uint64_t roi_hash = 0ULL;
    for (const auto& r : glare_rois) {
        roi_hash = (roi_hash * 131ULL) ^
                   (static_cast<uint64_t>(r.norm_x * 200.0f) << 16) ^
                   (static_cast<uint64_t>(r.norm_y * 200.0f) << 8) ^
                   static_cast<uint64_t>(r.norm_w * 200.0f);
    }
    if (glare_overlay) {
        for (const auto& lr : light_rois) {
            roi_hash = (roi_hash * 137ULL) ^
                       (static_cast<uint64_t>(lr.norm_x * 200.0f) << 16) ^
                       (static_cast<uint64_t>(lr.norm_y * 200.0f) << 8) ^ 0x5AU;
        }
    }
    const bool tele_lsc_active = (tele_lsc_ && tele_lsc_->IsActive());
    const uint64_t main_src_bits =
        zoom_sat_ ? static_cast<uint64_t>(zoom_sat_->GetMainCameraSource()) : 0ULL;
    return (roi_hash << 7) |
           ((main_src_bits & 3ULL) << 5) |
           (tele_lsc_active ? 16ULL : 0ULL) |
           (streaming ? 8ULL : 0ULL) |
           ((zoom_sat_ && zoom_sat_->IsAntiGhostEnabled()) ? 4ULL : 0ULL) |
           (glare_overlay ? 2ULL : 0ULL) |
           (glare_active ? 1ULL : 0ULL);
}

double DualCameraService::ComputeSlidingLocalPreviewFpsLocked(uint64_t now_us) const noexcept {
    if (local_preview_ts_count_ < 2U) {
        return 0.0;
    }
    const size_t newest_idx =
        (local_preview_ts_head_ + kLocalPreviewFpsRingCap - 1U) % kLocalPreviewFpsRingCap;
    const uint64_t newest_ts = local_preview_ts_ring_[newest_idx];
    if (now_us > newest_ts && (now_us - newest_ts) > 2000000ULL) {
        return 0.0;
    }

    size_t best_intervals = 0U;
    uint64_t best_span = 0ULL;
    for (size_t k = 1U; k < local_preview_ts_count_; ++k) {
        const size_t idx =
            (newest_idx + kLocalPreviewFpsRingCap - k) % kLocalPreviewFpsRingCap;
        const uint64_t ts = local_preview_ts_ring_[idx];
        if (ts > newest_ts) {
            break;
        }
        const uint64_t span = newest_ts - ts;
        if (span > 650000ULL && best_intervals >= 2U) {
            break;
        }
        best_intervals = k;
        best_span = span;
        if (span >= 480000ULL) {
            break;
        }
    }
    if (best_intervals < 2U) {
        return local_preview_fps_;
    }

    uint64_t eff_span = best_span;
    if (now_us > newest_ts && (now_us - newest_ts) > 250000ULL) {
        // Honest fail-closed decay if rendering stalls between stats queries
        eff_span = best_span + (now_us - newest_ts);
    }
    if (eff_span < 100000ULL) {
        return local_preview_fps_;
    }
    return static_cast<double>(best_intervals) * 1e6 / static_cast<double>(eff_span);
}

CamResult DualCameraService::RenderFullResPreviewForFrame(
    std::shared_ptr<domain::SyncedDualFrame> frame,
    float cur_zoom,
    uint64_t glare_sig,
    std::shared_ptr<const LocalPreviewFrame>* out_frame) const {
    if (!frame || !zoom_sat_) {
        return CAM_RESULT_E_NOT_READY;
    }

    const uint64_t base_sig = glare_sig & ~8ULL;
    const uint64_t w_seq = frame->wide.seq;
    const uint64_t t_seq = frame->tele.seq;
    const bool has_wide = frame->wide.HasValidPixels();
    const bool has_tele = frame->tele.HasValidPixels();

    std::lock_guard<std::mutex> exec_lock(preview_render_exec_mtx_);
    {
        std::lock_guard<std::mutex> plock(preview_frame_mtx_);
        if (latest_preview_frame_ &&
            latest_preview_frame_->wide_seq == w_seq &&
            latest_preview_frame_->tele_seq == t_seq &&
            preview_glare_sig_ == base_sig &&
            std::fabs(latest_preview_frame_->zoom_ratio - cur_zoom) < 0.005f) {
            if (out_frame) *out_frame = latest_preview_frame_;
            return CAM_RESULT_SUCCESS;
        }
    }

    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "Preview::Render1280x720");
    const int src_w = has_wide
                          ? frame->wide.width
                          : (has_tele ? frame->tele.width : wide_profile_.width);
    const int src_h = has_wide
                          ? frame->wide.height
                          : (has_tele ? frame->tele.height : wide_profile_.height);
    int out_w = 1280;
    int out_h = 720;
    ComputePreviewTileSize(src_w, src_h, 1280, 720, out_w, out_h);

    const auto sc_state = scene_analyzer_ ? scene_analyzer_->GetState() : domain::SceneState{};
    const bool glare_enabled = (sc_state.glare_mode != domain::GlareMode::OFF);
    const bool glare_overlay = sc_state.glare_overlay;
    const std::vector<domain::GlareRoi>& glare_rois = frame->glare_rois;
    const std::vector<domain::GlareRoi>& light_rois = frame->light_rois;
    const bool glare_active =
        glare_enabled && (!glare_rois.empty() || (glare_overlay && !light_rois.empty()));

    ports::IFrameComposer::BgrTileHook glare_hook = nullptr;
    if (glare_active) {
        auto map_zoom_rois = [cur_zoom](const std::vector<domain::GlareRoi>& src) {
            const float crop_min = 0.5f - 0.5f / cur_zoom;
            std::vector<domain::GlareRoi> dst;
            dst.reserve(src.size());
            for (const auto& r : src) {
                const float x0 = std::max(0.0f, std::min(1.0f, (r.norm_x - crop_min) * cur_zoom));
                const float y0 = std::max(0.0f, std::min(1.0f, (r.norm_y - crop_min) * cur_zoom));
                const float x1 = std::max(0.0f, std::min(1.0f, (r.norm_x + r.norm_w - crop_min) * cur_zoom));
                const float y1 = std::max(0.0f, std::min(1.0f, (r.norm_y + r.norm_h - crop_min) * cur_zoom));
                if ((x1 - x0) > 0.01f && (y1 - y0) > 0.01f) {
                    domain::GlareRoi zr = r;
                    zr.norm_x = x0;
                    zr.norm_y = y0;
                    zr.norm_w = x1 - x0;
                    zr.norm_h = y1 - y0;
                    zr.area_ratio = zr.norm_w * zr.norm_h;
                    dst.push_back(zr);
                }
            }
            return dst;
        };

        if (cur_zoom > 1.01f) {
            auto z_rois = map_zoom_rois(glare_rois);
            auto z_lights = glare_overlay ? map_zoom_rois(light_rois) : std::vector<domain::GlareRoi>{};
            if (!z_rois.empty() || !z_lights.empty()) {
                glare_hook = [z_rois = std::move(z_rois), z_lights = std::move(z_lights), glare_overlay](
                                 uint8_t* bgr, int w, int h, int stride) {
                    (void)SpecularGlareRemover::ProcessPreviewBgr(
                        bgr, w, h, stride, z_rois, glare_overlay,
                        z_lights.empty() ? nullptr : &z_lights);
                };
            }
        } else {
            glare_hook = [glare_rois, light_rois, glare_overlay](uint8_t* bgr, int w, int h, int stride) {
                (void)SpecularGlareRemover::ProcessPreviewBgr(
                    bgr, w, h, stride, glare_rois, glare_overlay,
                    (glare_overlay && !light_rois.empty()) ? &light_rois : nullptr);
            };
        }
    }

    // Acquire a pre-faulted, mlock-ed 2.76MB LocalPreviewFrame from the recyclable pool and render
    // directly into its buffer (eliminates 2.76MB scratch canvas RAM + 2.76MB per-frame memcpy!).
    std::shared_ptr<LocalPreviewFrame> pf =
        preview_frame_pool_ ? preview_frame_pool_->Acquire() : std::make_shared<LocalPreviewFrame>();
    if (!pf) {
        return CAM_RESULT_E_BUSY;
    }
    const size_t row_bytes = static_cast<size_t>(out_w) * 3U;
    const size_t total_bytes = row_bytes * static_cast<size_t>(out_h);
    if (preview_frame_pool_) {
        preview_frame_pool_->PrepareBuffer(*pf, total_bytes);
    } else {
        pf->bgr_data.resize(total_bytes);
    }
    cv::Mat pf_canvas(out_h, out_w, CV_8UC3, pf->bgr_data.data());

    const auto pre_zstats = zoom_sat_->GetStats(GetPowerMode());
    const bool use_tele_meta =
        (!has_wide && has_tele) ||
        (has_tele && pre_zstats.blend_alpha >= 0.5f);
    const domain::FrameBuffer& meta_src = use_tele_meta ? frame->tele : frame->wide;
    const uint64_t primary_sof_us = meta_src.sof_ts_us;
    const domain::FrameMetadata primary_meta = meta_src.meta;

    const uint64_t t0_us = NowUs();
    CamResult r = zoom_sat_->RenderZoomFrame(
        *frame, out_w, out_h, pf_canvas, glare_hook, tele_lsc_.get(), false);
    // Release input SyncedDualFrame (and its zero-copy NvBufSurface DMA-BUF ring slots) IMMEDIATELY
    // before stats and recording queue push so KMD capture ring NEVER overflows!
    frame.reset();
    const uint64_t t1_us = NowUs();
    if (CAM_FAILED(r) || pf_canvas.empty()) {
        return CAM_FAILED(r) ? r : CAM_RESULT_E_FAILED;
    }

    const uint64_t render_us = (t1_us >= t0_us) ? (t1_us - t0_us) : 0ULL;
    const auto zstats = zoom_sat_->GetStats(GetPowerMode());

    pf->width = pf_canvas.cols;
    pf->height = pf_canvas.rows;
    pf->wide_seq = w_seq;
    pf->tele_seq = t_seq;
    pf->render_ts_us = t1_us;
    pf->render_duration_us = render_us;
    pf->zoom_ratio = cur_zoom;
    pf->blend_alpha = zstats.blend_alpha;
    pf->has_wide = has_wide;
    pf->has_tele = has_tele;
    pf->center_fusion = zoom_sat_->IsCenterFusionEnabled();
    pf->sof_ts_us = primary_sof_us;
    pf->active_camera = use_tele_meta ? domain::CameraId::TELE : domain::CameraId::WIDE;
    pf->primary_meta = primary_meta;
    pf->active_ev_offset = has_manual_ev_.load(std::memory_order_acquire)
                               ? manual_ev_offset_.load(std::memory_order_acquire)
                               : sc_state.active_ev_offset;
    pf->ae_locked = ae_locked_.load(std::memory_order_acquire);
    pf->native_dmabuf_fd = -1;
    pf->native_y_stride = 0;
    pf->native_uv_stride = 0;
    pf->native_y_plane = nullptr;
    pf->native_uv_plane = nullptr;
    pf->native_nv12_owner.reset();
    // Safety fallback only if a non-NV12 path reallocated pf_canvas away from pf->bgr_data
    if (pf_canvas.data != pf->bgr_data.data()) {
        const size_t out_row_bytes = static_cast<size_t>(pf_canvas.cols) * 3U;
        const size_t out_total_bytes = out_row_bytes * static_cast<size_t>(pf_canvas.rows);
        if (preview_frame_pool_) {
            preview_frame_pool_->PrepareBuffer(*pf, out_total_bytes);
        } else {
            pf->bgr_data.resize(out_total_bytes);
        }
        if (pf_canvas.isContinuous()) {
            std::memcpy(pf->bgr_data.data(), pf_canvas.data, out_total_bytes);
        } else {
            for (int y = 0; y < pf_canvas.rows; ++y) {
                std::memcpy(pf->bgr_data.data() + static_cast<size_t>(y) * out_row_bytes,
                            pf_canvas.ptr<uint8_t>(y), out_row_bytes);
            }
        }
    }

    // Optional bounded DMA-BUF finished-preview pass-through (wired by libcam_sdk only).
    // Converts BGR->NV12 directly into the Pitch-Linear NvBufSurface slot once and hands
    // ownership through LocalPreviewFrame::native_* so downstream SDK consumers stay zero-copy.
    NativePreviewSlotAcquirer slot_acq;
    {
        std::lock_guard<std::mutex> cblk(preview_cb_mtx_);
        slot_acq = native_preview_acquirer_;
    }
    if (slot_acq && pf->width >= 2 && pf->height >= 2) {
        const uint32_t ew = static_cast<uint32_t>(pf->width & ~1);
        const uint32_t eh = static_cast<uint32_t>(pf->height & ~1);
        NativeNv12FrameSlot nslot{};
        if (ew > 0u && eh > 0u && slot_acq(ew, eh, nslot) &&
            nslot.dmabuf_fd >= 0 && nslot.owner &&
            nslot.y_plane && nslot.uv_plane &&
            nslot.y_stride >= ew && nslot.uv_stride >= ew) {
            thread_local cv::Mat tl_i420;
            cv::Mat bgr_even(static_cast<int>(eh), static_cast<int>(ew), CV_8UC3, pf->bgr_data.data(),
                             static_cast<size_t>(pf->width) * 3U);
            cv::cvtColor(bgr_even, tl_i420, cv::COLOR_BGR2YUV_I420);
            const uint8_t* y_src = tl_i420.data;
            const uint8_t* u_src = y_src + static_cast<size_t>(ew) * static_cast<size_t>(eh);
            const uint8_t* v_src = u_src + (static_cast<size_t>(ew) * static_cast<size_t>(eh)) / 4U;
            for (uint32_t r = 0; r < eh; ++r) {
                std::memcpy(nslot.y_plane + static_cast<size_t>(r) * nslot.y_stride,
                            y_src + static_cast<size_t>(r) * ew, ew);
            }
            const uint32_t uv_h = eh / 2U;
            const uint32_t uv_w = ew / 2U;
            for (uint32_t r = 0; r < uv_h; ++r) {
                const uint8_t* ur = u_src + static_cast<size_t>(r) * uv_w;
                const uint8_t* vr = v_src + static_cast<size_t>(r) * uv_w;
                uint8_t* dst_uv = nslot.uv_plane + static_cast<size_t>(r) * nslot.uv_stride;
                for (uint32_t c = 0; c < uv_w; ++c) {
                    dst_uv[c * 2U + 0U] = ur[c];
                    dst_uv[c * 2U + 1U] = vr[c];
                }
            }
            if (nslot.sync_for_device) {
                nslot.sync_for_device();
            }
            pf->native_dmabuf_fd = nslot.dmabuf_fd;
            pf->native_y_stride = nslot.y_stride;
            pf->native_uv_stride = nslot.uv_stride;
            pf->native_y_plane = nslot.y_plane;
            pf->native_uv_plane = nslot.uv_plane;
            pf->native_nv12_owner = std::move(nslot.owner);
        }
    }

    {
        std::lock_guard<std::mutex> plock(preview_frame_mtx_);
        latest_preview_frame_ = pf;
        preview_glare_sig_ = base_sig;
        local_preview_rendered_frames_.fetch_add(1, std::memory_order_relaxed);
        local_preview_last_render_us_.store(render_us, std::memory_order_relaxed);
        local_preview_total_render_us_.fetch_add(render_us, std::memory_order_relaxed);
        uint64_t cur_max = local_preview_max_render_us_.load(std::memory_order_relaxed);
        while (render_us > cur_max &&
               !local_preview_max_render_us_.compare_exchange_weak(
                   cur_max, render_us, std::memory_order_relaxed)) {
        }
        local_preview_ts_ring_[local_preview_ts_head_] = t1_us;
        local_preview_ts_head_ = (local_preview_ts_head_ + 1U) % kLocalPreviewFpsRingCap;
        if (local_preview_ts_count_ < kLocalPreviewFpsRingCap) {
            ++local_preview_ts_count_;
        }
        local_preview_fps_ = ComputeSlidingLocalPreviewFpsLocked(t1_us);
    }

    if (out_frame) *out_frame = pf;
    return CAM_RESULT_SUCCESS;
}

void DualCameraService::PreviewRenderLoop() {
    // Isolate CHI_PrevRender onto dedicated Core 1 (lowest nvmap-bz/SCF/kworker load on 6-core
    // Orin Nano) at moderate low-RT tier (SCHED_FIFO=4, fallback nice -10): avoids preempting
    // Core 0 (nvmap-bz ~51% wakeups / Argus PS handleReques), Cores 2/3 (CAM0/1_KMD=10), and
    // Cores 4/5 (CHI_VideoRec/CHI_PrevRec/CHI_VidFin/NVMe IRQ), while strictly below EglStrm(9)
    // / ResultPipe(8) / DRQ(6) and above SCHED_OTHER stress (0).
    constexpr int kPrevRenderCores[1] = {core::kPreviewRenderCore};
    (void)core::PinCurrentThreadToCores(kPrevRenderCores, 1U, "CHI_PrevRender");
    (void)core::ElevateCurrentThreadPriority("CHI_PrevRender", core::kPreviewRenderFifoPrio, -10);
    uint64_t last_wake_gen = 0;
    uint64_t last_w_seq = 0;
    uint64_t last_t_seq = 0;
    float last_zoom = -1.0f;
    uint64_t last_sig = 0;
    uint64_t lp_pulse_seq = 0;

    while (running_.load(std::memory_order_relaxed)) {
        if (!HasPreviewDemand()) {
            preview_handoff_q_.Clear();
        }

        const bool demand_now = HasPreviewDemand();
        const uint64_t cur_wake_gen = preview_wake_gen_.load(std::memory_order_acquire);
        if (!demand_now || (!preview_handoff_q_.HasReady() && cur_wake_gen == last_wake_gen)) {
            std::unique_lock<std::mutex> lk(preview_render_cv_mtx_);
            preview_render_sleeping_.store(true, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            preview_render_cv_.wait_for(lk, std::chrono::milliseconds(50),
                [this, last_wake_gen]() {
                    if (!running_.load(std::memory_order_relaxed)) return true;
                    if (!HasPreviewDemand()) return false;
                    return preview_handoff_q_.HasReady() ||
                           preview_wake_gen_.load(std::memory_order_acquire) != last_wake_gen;
                });
            preview_render_sleeping_.store(false, std::memory_order_release);
            if (!running_.load(std::memory_order_relaxed)) break;
        }

        if (!HasPreviewDemand()) continue;
        const bool woke_explicit =
            (preview_wake_gen_.load(std::memory_order_acquire) != last_wake_gen);
        last_wake_gen = preview_wake_gen_.load(std::memory_order_acquire);

        // Drain bounded lock-free double-buffer handoff queue without touching frame_mutex_;
        // fall back to latest_frame_ only on explicit demand-on/recording wake when queue is empty.
        std::shared_ptr<domain::SyncedDualFrame> frame;
        bool popped = preview_handoff_q_.TryPop(frame);
        if (!popped && woke_explicit) {
            std::lock_guard<std::mutex> flock(frame_mutex_);
            frame = latest_frame_;
        }
        if (!frame) continue;

        const float cur_zoom = zoom_sat_ ? zoom_sat_->GetZoomRatio() : 1.0f;
        const uint64_t glare_sig = ComputeGlareSignature(*frame, false);
        if (frame->wide.seq == last_w_seq &&
            frame->tele.seq == last_t_seq &&
            std::fabs(cur_zoom - last_zoom) < 0.005f &&
            glare_sig == last_sig) {
            frame.reset();
            continue;
        }

        std::shared_ptr<const LocalPreviewFrame> pf;
        // Move frame in so RenderFullResPreviewForFrame releases the DMA-BUF slot right after render!
        CamResult render_res = CAM_RESULT_E_NOT_READY;
        {
            core::BufferPoolDiagTracker::ScopedHold render_hold(&frame_holder_diag_, "CHI_PrevRender");
            render_res = RenderFullResPreviewForFrame(std::move(frame), cur_zoom, glare_sig, &pf);
        }
        if (CAM_SUCCEEDED(render_res) && pf) {
            const uint64_t pulse_seq = ++lp_pulse_seq;
            {
                CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE, "LocalPreview_Frame", pulse_seq);
            }
            last_w_seq = pf->wide_seq;
            last_t_seq = pf->tele_seq;
            last_zoom = pf->zoom_ratio;
            last_sig = glare_sig;
            if (has_preview_frame_cb_.load(std::memory_order_acquire)) {
                PreviewFrameCallback pcb;
                {
                    std::lock_guard<std::mutex> cblk(preview_cb_mtx_);
                    pcb = preview_frame_cb_;
                }
                if (pcb) {
                    pcb(pf);
                }
            }
            if (local_preview_rec_state_.load(std::memory_order_acquire) == RecordingState::RECORDING) {
                (void)preview_rec_queue_.PushDropOldest(std::move(pf), nullptr, "CHI_PrevRender");
            }
        }
    }
}

void DualCameraService::PreviewRecWriterLoop() {
    // Isolate BGR->NV12 conversion & disk writes onto background cores {4, 5} so Cores 0/1
    // stay clear for nvargus-daemon / nvmap-bz / DRQ and Cores 2/3 stay exclusive to CAM0/CAM1.
    constexpr int kRecBgCores[2] = {4, 5};
    (void)core::PinCurrentThreadToCores(kRecBgCores, 2U, "CHI_PrevRec");
    // Stay strictly below SCHED_FIFO camera threads (4..10) & nvargus-daemon (nice -5),
    // while running at neutral SCHED_OTHER nice 0 (no +1 CFS weight penalty vs nice 0 CPU stress)
    // so 3-core S3 rapid-zoom recording never drops mid-ramp frames.
    (void)core::DemoteCurrentThreadPriority("CHI_PrevRec", 0, false);

    std::FILE* fp = nullptr;
    int64_t synced_off = 0;
    int64_t dropped_off = 0;
    {
        std::lock_guard<std::mutex> lk(preview_rec_mtx_);
        fp = preview_rec_fp_;
    }

    for (;;) {
        std::shared_ptr<const LocalPreviewFrame> pf;
        CamResult r = preview_rec_queue_.PopWait(pf, 50, "CHI_PrevRec");
        if (r == CAM_RESULT_E_NOT_READY) {
            break;  // Queue closed and completely drained
        }
        if (!CAM_SUCCEEDED(r) || !pf || pf->bgr_data.empty() || pf->width <= 0 || pf->height <= 0) {
            if (local_preview_rec_state_.load(std::memory_order_acquire) != RecordingState::RECORDING &&
                preview_rec_queue_.Size() == 0U) {
                break;
            }
            continue;
        }
        core::BufferPoolDiagTracker::ScopedHold pr_hold(&preview_rec_queue_.DiagTracker(), "CHI_PrevRec");
        const int w = (pf->width + 1) & ~1;
        const int h = (pf->height + 1) & ~1;
        cv::Mat bgr(pf->height, pf->width, CV_8UC3, const_cast<uint8_t*>(pf->bgr_data.data()));
        cv::Mat bgr_even = (w == pf->width && h == pf->height)
                               ? bgr
                               : bgr(cv::Rect(0, 0, pf->width & ~1, pf->height & ~1));
        const int ew = bgr_even.cols;
        const int eh = bgr_even.rows;
        const size_t y_bytes = static_cast<size_t>(ew) * static_cast<size_t>(eh);
        const size_t uv_plane_bytes = y_bytes / 4U;
        const size_t uv_total = uv_plane_bytes * 2U;
        const size_t i420_total = y_bytes + uv_total;
        // Reuse pre-mapped TransientPageSlabs (0 runtime mmap/munmap, MADV_DONTNEED at stop!)
        if (!preview_rec_i420_slab_.resize(i420_total) || !preview_rec_i420_slab_.data() ||
            !preview_rec_uv_slab_.resize(uv_total) || !preview_rec_uv_slab_.data()) {
            pf.reset();
            continue;
        }
        cv::Mat i420_mat((eh * 3) / 2, ew, CV_8UC1, preview_rec_i420_slab_.data());
        cv::cvtColor(bgr_even, i420_mat, cv::COLOR_BGR2YUV_I420);
        // Release pooled preview frame slot immediately after BGR->I420 conversion!
        pf.reset();
        pr_hold.Reset();

        const uint8_t* __restrict__ u_ptr = i420_mat.data + y_bytes;
        const uint8_t* __restrict__ v_ptr = u_ptr + uv_plane_bytes;
        uint8_t* __restrict__ uv_dst = preview_rec_uv_slab_.data();
        size_t i = 0;
#if defined(__aarch64__)
        for (; i + 16U <= uv_plane_bytes; i += 16U) {
            uint8x16x2_t uv16;
            uv16.val[0] = vld1q_u8(u_ptr + i);
            uv16.val[1] = vld1q_u8(v_ptr + i);
            vst2q_u8(uv_dst + i * 2U, uv16);
        }
#endif
        for (; i < uv_plane_bytes; ++i) {
            uv_dst[i * 2U + 0U] = u_ptr[i];
            uv_dst[i * 2U + 1U] = v_ptr[i];
        }

        if (fp) {
            (void)std::fwrite(i420_mat.data, 1, y_bytes, fp);
            (void)std::fwrite(preview_rec_uv_slab_.data(), 1, uv_total, fp);
            adapters::outbound::YuvFileStorage::AdviseRollingPageCache(
                fp, synced_off, dropped_off,
                adapters::outbound::YuvFileStorage::kDefaultRollingChunkBytes,
                adapters::outbound::YuvFileStorage::kPreviewRollingPhaseBytes);
            std::lock_guard<std::mutex> lk(preview_rec_mtx_);
            ++preview_rec_frames_;
            preview_rec_w_ = ew;
            preview_rec_h_ = eh;
        }
    }

    FinalizePreviewRecording(dropped_off);
}

void DualCameraService::FinalizePreviewRecording(int64_t dropped_off) {
    // Demote during disk page-cache drop & close so finalization never perturbs 60fps pipeline.
    (void)core::DemoteCurrentThreadPriority("CHI_PrevRec", 10, true);

    std::FILE* fp = nullptr;
    std::string closed_path;
    uint64_t rec_frames = 0;
    int rec_w = 1280;
    int rec_h = 720;
    {
        std::lock_guard<std::mutex> lk(preview_rec_mtx_);
        fp = preview_rec_fp_;
        preview_rec_fp_ = nullptr;
        closed_path = preview_rec_path_;
        rec_frames = preview_rec_frames_;
        rec_w = preview_rec_w_;
        rec_h = preview_rec_h_;
    }

    // Execute tail-scoped DropPageCache + fclose + .meta.txt + MADV_DONTNEED OUTSIDE
    // preview_rec_mtx_ so HTTP polling never stalls and stop-window never acquires mmap_lock WRITE!
    if (fp) {
        const int64_t kChunk = adapters::outbound::YuvFileStorage::kDefaultRollingChunkBytes;
        const int64_t tail_off = (dropped_off > kChunk) ? (dropped_off - kChunk) : 0;
        adapters::outbound::YuvFileStorage::DropPageCache(fp, tail_off);
        std::fclose(fp);
        fp = nullptr;
    }
    // Reclaim ~2.4MB recording scratch physical pages AFTER fclose under mmap_lock READ lock
    // (0 munmap write-lock contention against 60fps KMD/Argus threads, 0 KB residual PSS!)
    (void)preview_rec_io_buf_.DontNeed();
    (void)preview_rec_i420_slab_.DontNeed();
    (void)preview_rec_uv_slab_.DontNeed();

    if (!closed_path.empty() && rec_frames > 0) {
        std::ofstream meta(closed_path + ".meta.txt");
        if (meta.is_open()) {
            meta << "format=NV12\n"
                 << "width=" << rec_w << "\n"
                 << "height=" << rec_h << "\n"
                 << "frames=" << rec_frames << "\n"
                 << "source=SAT_LOCAL_PREVIEW\n";
        }
    }
    if (!HasPreviewDemand()) {
        preview_handoff_q_.Clear();
        {
            std::lock_guard<std::mutex> plock(preview_frame_mtx_);
            if (!HasPreviewDemand()) {
                latest_preview_frame_.reset();
                local_preview_ts_head_ = 0U;
                local_preview_ts_count_ = 0U;
                local_preview_fps_ = 0.0;
            }
        }
        if (!HasPreviewDemand() && preview_frame_pool_) {
            preview_frame_pool_->ReleaseIdleBuffers();
        }
    } else if (preview_frame_pool_) {
        const size_t keep_idle =
            (preview_subscribers_.load(std::memory_order_acquire) > 0) ? 2U : 1U;
        preview_frame_pool_->TrimIdleBuffers(keep_idle);
    }
    if (!closed_path.empty()) {
        UMD_LOG(UMD_LOG_PIPELINE, "Local 1280x720 preview NV12 recording STOPPED: %s (frames=%llu)",
                closed_path.c_str(), static_cast<unsigned long long>(rec_frames));
    }

    {
        std::lock_guard<std::mutex> lk(preview_rec_mtx_);
        local_preview_rec_state_.store(RecordingState::IDLE, std::memory_order_release);
    }
    preview_rec_idle_cv_.notify_all();
}

CamResult DualCameraService::GetLatestPreviewFrame(LocalPreviewFrame& out_frame) const {
    if (!HasPreviewDemand()) {
        // Still allow explicit one-shot local readout if frames are available
    }
    std::shared_ptr<domain::SyncedDualFrame> frame;
    {
        std::lock_guard<std::mutex> flock(frame_mutex_);
        frame = latest_frame_;
    }
    if (!frame) {
        return CAM_RESULT_E_NOT_READY;
    }

    const float cur_zoom = zoom_sat_ ? zoom_sat_->GetZoomRatio() : 1.0f;
    const uint64_t glare_sig = ComputeGlareSignature(*frame, false);

    std::shared_ptr<const LocalPreviewFrame> pf;
    {
        std::lock_guard<std::mutex> plock(preview_frame_mtx_);
        pf = latest_preview_frame_;
    }
    if (!pf || pf->wide_seq != frame->wide.seq || pf->tele_seq != frame->tele.seq ||
        std::fabs(pf->zoom_ratio - cur_zoom) >= 0.005f) {
        CamResult r = RenderFullResPreviewForFrame(std::move(frame), cur_zoom, glare_sig, &pf);
        if (CAM_FAILED(r) || !pf) {
            return CAM_FAILED(r) ? r : CAM_RESULT_E_NOT_READY;
        }
    } else {
        frame.reset();
    }
    out_frame = *pf;
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::SetLocalPreviewRecording(bool enable, std::string* out_path) {
    return SetLocalPreviewRecording(enable, out_path, std::string{});
}

CamResult DualCameraService::SetLocalPreviewRecording(bool enable, std::string* out_path,
                                                      const std::string& output_dir_override) {
    std::lock_guard<std::mutex> ctrl_lk(preview_rec_ctrl_mtx_);
    if (enable) {
        const RecordingState cur = local_preview_rec_state_.load(std::memory_order_acquire);
        if (cur == RecordingState::RECORDING) {
            std::lock_guard<std::mutex> lk(preview_rec_mtx_);
            if (out_path) *out_path = preview_rec_path_;
            return CAM_RESULT_SUCCESS;
        }
        if (cur == RecordingState::FINALIZING) {
            std::lock_guard<std::mutex> lk(preview_rec_mtx_);
            if (out_path) *out_path = preview_rec_path_;
            return CAM_RESULT_E_BUSY;
        }
        // State is IDLE: reap previous finished CHI_PrevRec thread cleanly before spawning a new one.
        if (preview_rec_thread_.joinable()) {
            preview_rec_thread_.join();
        }

        const std::string dir =
            output_dir_override.empty() ? (capture_root_dir_ + "/video") : output_dir_override;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec) return CAM_RESULT_E_IO;

        const std::string path =
            dir + "/preview_" + NowTimestamp() + "_1280x720_" +
            std::to_string(std::max(1, wide_profile_.fps)) + "fps.nv12";
        std::FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) return CAM_RESULT_E_IO;

        {
            std::lock_guard<std::mutex> lk(preview_rec_mtx_);
            // Pre-map & reuse TransientPageSlab stdio + I420 + UV buffers so 60fps recording
            // incurs zero mmap/munmap write-lock churn and returns 100% RAM via MADV_DONTNEED!
            constexpr size_t kRecIoBytes = 512U * 1024U;
            const int pre_w = (wide_profile_.width >= 16) ? (wide_profile_.width & ~1) : 1280;
            const int pre_h = (wide_profile_.height >= 16) ? (wide_profile_.height & ~1) : 720;
            const size_t y_pre = static_cast<size_t>(pre_w) * static_cast<size_t>(pre_h);
            const size_t uv_pre = y_pre / 2U;
            if (preview_rec_io_buf_.resize(kRecIoBytes) && preview_rec_io_buf_.data()) {
                (void)std::setvbuf(fp, reinterpret_cast<char*>(preview_rec_io_buf_.data()),
                                   _IOFBF, preview_rec_io_buf_.size());
            }
            (void)preview_rec_i420_slab_.Reserve(y_pre + uv_pre);
            (void)preview_rec_uv_slab_.Reserve(uv_pre);
            preview_rec_fp_ = fp;
            preview_rec_path_ = path;
            preview_rec_frames_ = 0;
            preview_rec_w_ = pre_w;
            preview_rec_h_ = pre_h;
        }
        preview_rec_queue_.Reset();
        local_preview_rec_state_.store(RecordingState::RECORDING, std::memory_order_release);
        preview_rec_thread_ = std::thread(&DualCameraService::PreviewRecWriterLoop, this);
        preview_wake_gen_.fetch_add(1, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(preview_render_cv_mtx_);
            preview_render_cv_.notify_one();
        }
        if (out_path) *out_path = path;
        UMD_LOG(UMD_LOG_PIPELINE, "Local 1280x720 preview NV12 recording STARTED: %s", path.c_str());
        return CAM_RESULT_SUCCESS;
    }

    std::string last_path;
    {
        std::lock_guard<std::mutex> lk(preview_rec_mtx_);
        last_path = preview_rec_path_;
    }
    const RecordingState cur = local_preview_rec_state_.load(std::memory_order_acquire);
    if (cur == RecordingState::RECORDING) {
        // NON-BLOCKING: transition RECORDING -> FINALIZING and wake CHI_PrevRec to drain queue,
        // DropPageCache, fclose, write .meta.txt, and reclaim buffers asynchronously off caller thread.
        local_preview_rec_state_.store(RecordingState::FINALIZING, std::memory_order_release);
        preview_rec_queue_.Close();
    } else if (cur == RecordingState::IDLE) {
        if (preview_rec_thread_.joinable()) {
            preview_rec_thread_.join();
        }
    }
    if (out_path) *out_path = last_path;
    return CAM_RESULT_SUCCESS;
}

CamResult DualCameraService::WaitLocalPreviewRecordingFinalized(uint32_t timeout_ms) {
    {
        std::unique_lock<std::mutex> lk(preview_rec_mtx_);
        const bool ok = preview_rec_idle_cv_.wait_for(
            lk, std::chrono::milliseconds(timeout_ms), [this]() {
                return local_preview_rec_state_.load(std::memory_order_acquire) !=
                       RecordingState::FINALIZING;
            });
        if (!ok) return CAM_RESULT_E_TIMEOUT;
    }
    std::lock_guard<std::mutex> ctrl_lk(preview_rec_ctrl_mtx_);
    if (local_preview_rec_state_.load(std::memory_order_acquire) == RecordingState::IDLE &&
        preview_rec_thread_.joinable()) {
        preview_rec_thread_.join();
    }
    return CAM_RESULT_SUCCESS;
}

LocalPreviewStats DualCameraService::GetLocalPreviewStats() const {
    LocalPreviewStats st{};
    st.demand_active = HasPreviewDemand();
    st.local_demand_enabled = local_preview_demand_.load(std::memory_order_acquire);
    st.recording_state = local_preview_rec_state_.load(std::memory_order_acquire);
    st.recording_active = (st.recording_state == RecordingState::RECORDING);
    st.recording_finalizing = (st.recording_state == RecordingState::FINALIZING);
    st.http_subscribers = preview_subscribers_.load(std::memory_order_acquire);
    st.rendered_frames = local_preview_rendered_frames_.load(std::memory_order_relaxed);
    st.skipped_frames = preview_skipped_count_.load(std::memory_order_relaxed);
    const uint64_t last_us = local_preview_last_render_us_.load(std::memory_order_relaxed);
    const uint64_t total_us = local_preview_total_render_us_.load(std::memory_order_relaxed);
    const uint64_t max_us = local_preview_max_render_us_.load(std::memory_order_relaxed);
    st.last_render_ms = static_cast<double>(last_us) / 1000.0;
    st.avg_render_ms = (st.rendered_frames > 0)
                           ? (static_cast<double>(total_us) / static_cast<double>(st.rendered_frames) / 1000.0)
                           : 0.0;
    st.max_render_ms = static_cast<double>(max_us) / 1000.0;
    {
        std::lock_guard<std::mutex> plock(preview_frame_mtx_);
        st.preview_fps = ComputeSlidingLocalPreviewFpsLocked(NowUs());
        if (latest_preview_frame_) {
            st.width = latest_preview_frame_->width;
            st.height = latest_preview_frame_->height;
        }
    }
    {
        std::lock_guard<std::mutex> rlock(preview_rec_mtx_);
        st.recording_path = preview_rec_path_;
    }
    return st;
}

CamResult DualCameraService::GetLatestJpeg(domain::PreviewMode mode,
                                           std::vector<uint8_t>& out_jpeg,
                                           bool streaming) const {
    if (streaming && !HasPreviewDemand()) {
        out_jpeg.clear();
        preview_skipped_count_.fetch_add(1, std::memory_order_relaxed);
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    struct ScopedSnapshotDemand {
        std::atomic<uint32_t>* cnt{nullptr};
        explicit ScopedSnapshotDemand(std::atomic<uint32_t>* c) noexcept : cnt(c) {
            if (cnt) cnt->fetch_add(1U, std::memory_order_acq_rel);
        }
        ~ScopedSnapshotDemand() {
            if (cnt) cnt->fetch_sub(1U, std::memory_order_acq_rel);
        }
    } snap_demand{streaming ? nullptr : &pending_preview_snapshots_};

    std::shared_ptr<domain::SyncedDualFrame> frame;
    {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        frame = latest_frame_;
    }
    if (!frame || !frame_composer_) {
        return CAM_RESULT_E_NOT_READY;
    }

    const uint64_t w_seq = frame->wide.seq;
    const uint64_t t_seq = frame->tele.seq;
    const float cur_zoom = zoom_sat_ ? zoom_sat_->GetZoomRatio() : 1.0f;
    const uint64_t glare_sig = ComputeGlareSignature(*frame, streaming);

    {
        std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
        if (!cached_jpeg_.empty() && cached_mode_ == mode &&
            cached_wide_seq_ == w_seq && cached_tele_seq_ == t_seq &&
            cached_glare_sig_ == glare_sig &&
            (mode != domain::PreviewMode::ZOOM_SAT || std::fabs(cached_zoom_ - cur_zoom) < 0.005f)) {
            out_jpeg = cached_jpeg_;
            jpeg_cache_hits_.fetch_add(1, std::memory_order_relaxed);
            return CAM_RESULT_SUCCESS;
        }
    }

    CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Preview::EncodeJpegOnDemand");
    if (mode == domain::PreviewMode::ZOOM_SAT && zoom_sat_) {
        // Decoupled HTTP egress: read cached 1280x720 full-res preview frame (or render on-demand
        // if stale/empty), release input SyncedDualFrame immediately, then downscale + encode JPEG.
        std::shared_ptr<const LocalPreviewFrame> pf;
        uint64_t pf_sig = 0;
        {
            std::lock_guard<std::mutex> plock(preview_frame_mtx_);
            pf = latest_preview_frame_;
            pf_sig = preview_glare_sig_;
        }
        const uint64_t base_sig = glare_sig & ~8ULL;
        const uint64_t now_us = NowUs();
        const bool pf_usable_stream =
            streaming && running_.load(std::memory_order_relaxed) &&
            pf && !pf->bgr_data.empty() && pf->width > 0 && pf->height > 0 &&
            pf_sig == base_sig &&
            std::fabs(pf->zoom_ratio - cur_zoom) < 0.02f &&
            (now_us >= pf->render_ts_us && (now_us - pf->render_ts_us) <= 150000ULL);
        const bool need_render =
            !pf_usable_stream &&
            (!pf || pf->bgr_data.empty() || pf->width <= 0 || pf->height <= 0 ||
             pf->wide_seq != w_seq || pf->tele_seq != t_seq ||
             pf_sig != base_sig ||
             std::fabs(pf->zoom_ratio - cur_zoom) >= 0.005f);
        if (need_render) {
            CamResult rr = RenderFullResPreviewForFrame(std::move(frame), cur_zoom, glare_sig, &pf);
            if (CAM_FAILED(rr) || !pf || pf->bgr_data.empty()) {
                return CAM_FAILED(rr) ? rr : CAM_RESULT_E_FAILED;
            }
        } else {
            frame.reset();
        }

        cv::Mat src_bgr(pf->height, pf->width, CV_8UC3,
                        const_cast<uint8_t*>(pf->bgr_data.data()));
        int zw = streaming ? 640 : 960;
        int zh = streaming ? 360 : 540;
        ComputePreviewTileSize(pf->width, pf->height, zw, zh, zw, zh);
        cv::Mat http_bgr;
        if (zw == pf->width && zh == pf->height) {
            src_bgr.copyTo(http_bgr);
        } else {
            cv::resize(src_bgr, http_bgr, cv::Size(zw, zh), 0, 0, cv::INTER_AREA);
        }
        zoom_sat_->DrawZoomHud(http_bgr, pf->has_wide, pf->has_tele,
                               pf->blend_alpha, pf->center_fusion);
        const int zq = streaming ? 72 : 80;
        const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, zq};
        if (!cv::imencode(".jpg", http_bgr, out_jpeg, params)) {
            return CAM_RESULT_E_FAILED;
        }
        if (!out_jpeg.empty() &&
            (preview_subscribers_.load(std::memory_order_relaxed) > 0 ||
             local_preview_demand_.load(std::memory_order_relaxed) ||
             (local_preview_rec_state_.load(std::memory_order_relaxed) == RecordingState::RECORDING) ||
             !on_demand_preview_enabled_.load(std::memory_order_relaxed))) {
            std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
            cached_mode_ = mode;
            cached_wide_seq_ = w_seq;
            cached_tele_seq_ = t_seq;
            cached_zoom_ = cur_zoom;
            cached_glare_sig_ = glare_sig;
            cached_jpeg_ = out_jpeg;
        }
        return CAM_RESULT_SUCCESS;
    }

    const int src_w = frame->wide.HasValidPixels()
                          ? frame->wide.width
                          : (frame->tele.HasValidPixels() ? frame->tele.width : wide_profile_.width);
    const int src_h = frame->wide.HasValidPixels()
                          ? frame->wide.height
                          : (frame->tele.HasValidPixels() ? frame->tele.height : wide_profile_.height);
    int tile_w = 640;
    int tile_h = 360;
    ComputePreviewTileSize(src_w, src_h, 640, 360, tile_w, tile_h);
    const auto& st = frame->stats;

    const auto sc_state = scene_analyzer_ ? scene_analyzer_->GetState() : domain::SceneState{};
    const bool glare_enabled = (sc_state.glare_mode != domain::GlareMode::OFF);
    const bool glare_overlay = sc_state.glare_overlay;
    const std::vector<domain::GlareRoi>& glare_rois = frame->glare_rois;
    const std::vector<domain::GlareRoi>& light_rois = frame->light_rois;
    const bool glare_active =
        glare_enabled && (!glare_rois.empty() || (glare_overlay && !light_rois.empty()));
    const bool tele_lsc_active = (tele_lsc_ && tele_lsc_->IsActive());

    ports::IFrameComposer::BgrTileHook glare_hook = nullptr;
    if (glare_active) {
        glare_hook = [glare_rois, light_rois, glare_overlay](uint8_t* bgr, int w, int h, int stride) {
            (void)SpecularGlareRemover::ProcessPreviewBgr(
                bgr, w, h, stride, glare_rois, glare_overlay,
                (glare_overlay && !light_rois.empty()) ? &light_rois : nullptr);
        };
    }

    ports::IFrameComposer::BgrTileHook tele_lsc_hook = nullptr;
    if (tele_lsc_active) {
        const float tele_lsc_strength =
            ColorShadingCorrector::ComputeIspLscStrength(frame->tele.meta.isp_digital_gain);
        tele_lsc_hook = [lsc = tele_lsc_.get(), tele_lsc_strength](uint8_t* bgr, int w, int h, int stride) {
            (void)lsc->ApplyBgr(bgr, w, h, stride, 0.0f, 0.0f, 1.0f, 1.0f, tele_lsc_strength);
        };
    }

    CamResult enc_res = CAM_RESULT_SUCCESS;
    if (mode == domain::PreviewMode::WIDE_ONLY) {
        enc_res = frame_composer_->EncodeSingleJpegWithHook(
            frame->wide, wide_profile_.label, st.wide_fps, tile_w, tile_h, glare_hook, out_jpeg);
    } else if (mode == domain::PreviewMode::TELE_ONLY) {
        ports::IFrameComposer::BgrTileHook combined_tele_hook = nullptr;
        if (!frame->wide.HasValidPixels() && glare_hook && tele_lsc_hook) {
            combined_tele_hook = [tele_lsc_hook, glare_hook](uint8_t* bgr, int w, int h, int stride) {
                tele_lsc_hook(bgr, w, h, stride);
                glare_hook(bgr, w, h, stride);
            };
        } else if (!frame->wide.HasValidPixels() && glare_hook) {
            combined_tele_hook = glare_hook;
        } else if (tele_lsc_hook) {
            combined_tele_hook = tele_lsc_hook;
        }
        if (combined_tele_hook) {
            enc_res = frame_composer_->EncodeSingleJpegWithHook(
                frame->tele, tele_profile_.label, st.tele_fps, tile_w, tile_h, combined_tele_hook, out_jpeg);
        } else {
            enc_res = frame_composer_->EncodeSingleJpeg(
                frame->tele, tele_profile_.label, st.tele_fps, tile_w, tile_h, out_jpeg);
        }
    } else {
        enc_res = frame_composer_->ComposeDualJpegWithHook(
            frame->wide, frame->tele, st.wide_fps, st.tele_fps, tile_w, tile_h,
            glare_hook, out_jpeg, tele_lsc_hook);
    }

    if (CAM_SUCCEEDED(enc_res) && !out_jpeg.empty() &&
        (preview_subscribers_.load(std::memory_order_relaxed) > 0 ||
         !on_demand_preview_enabled_.load(std::memory_order_relaxed))) {
        std::lock_guard<std::mutex> lock(jpeg_cache_mtx_);
        cached_mode_ = mode;
        cached_wide_seq_ = w_seq;
        cached_tele_seq_ = t_seq;
        cached_zoom_ = cur_zoom;
        cached_glare_sig_ = glare_sig;
        cached_jpeg_ = out_jpeg;
    }
    return enc_res;
}

}  // namespace cam::application
