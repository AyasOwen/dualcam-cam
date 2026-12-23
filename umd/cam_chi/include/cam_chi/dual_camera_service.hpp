#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cam_chi/chi_nodes.hpp"
#include "cam_chi/color_shading_corrector.hpp"
#include "cam_chi/photo_capture_service.hpp"
#include "cam_chi/scene_analyzer.hpp"
#include "cam_chi/specular_glare_remover.hpp"
#include "cam_chi/three_a_sync_node.hpp"
#include "cam_chi/zoom_sat_controller.hpp"
#include "cam_core/adapters/yuv_file_storage.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/drq.hpp"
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

struct ActiveFormatStatus {
    domain::CameraProfile wide_requested{};
    domain::CameraProfile tele_requested{};
    domain::CameraProfile wide_active{};
    domain::CameraProfile tele_active{};
    uint64_t effective_period_us{16667ULL};
    size_t wide_ring_capacity{0};
    size_t tele_ring_capacity{0};
    std::vector<domain::SensorModeInfo> supported_modes;
    std::vector<domain::PixelFormat> supported_pixel_formats;
};

struct LocalPreviewFrame {
    int width{0};
    int height{0};
    uint64_t wide_seq{0};
    uint64_t tele_seq{0};
    uint64_t render_ts_us{0};
    uint64_t render_duration_us{0};
    float zoom_ratio{1.0f};
    float blend_alpha{0.0f};
    bool has_wide{false};
    bool has_tele{false};
    bool center_fusion{false};
    std::vector<uint8_t> bgr_data;
};

struct LocalPreviewStats {
    bool demand_active{false};
    bool local_demand_enabled{false};
    bool recording_active{false};
    int http_subscribers{0};
    uint64_t rendered_frames{0};
    uint64_t skipped_frames{0};
    double preview_fps{0.0};
    double last_render_ms{0.0};
    double avg_render_ms{0.0};
    double max_render_ms{0.0};
    int width{0};
    int height{0};
    std::string recording_path;
};

struct InFlightRequest {
    domain::CaptureRequest req;
    uint64_t submit_ts_us{0};
    std::shared_ptr<core::CamFence> acquire_fence;
    std::shared_ptr<core::CamFence> complete_fence;
};

/**
 * @brief Qualcomm CamX-style Asynchronous CHI Service (libcam_chi.so).
 *
 * Strictly decouples submission from hardware wait and result delivery:
 *   1. ProcessRequest(req): NON-BLOCKING (<50us). Validates, allocates fences,
 *      enqueues into InFlightRequestQueue (depth=4), returns immediately.
 *      Returns CAM_RESULT_E_BUSY if in-flight queue is full.
 *   2. CHI_ResultPipe thread: awaits FrameSync hardware completion, pops head
 *      InFlightRequest, signals acquire_fence, and invokes ProcessResult(res).
 *   3. ProcessResult(res): NON-BLOCKING (<50us). Dispatches zero-copy NV12
 *      through CamPipeline to enabled CamStreams, emits UMD_FrameOut needle,
 *      signals complete_fence, and fires optional ResultCallback.
 */
class DualCameraService {
public:
    static constexpr size_t kDefaultPipelineDepth = 4;
    using ResultCallback = std::function<void(const domain::CaptureResult&)>;

    DualCameraService(std::shared_ptr<ports::ICameraSource> wide_source,
                      std::shared_ptr<ports::ICameraSource> tele_source,
                      std::shared_ptr<ports::IConfigProvider> config_provider,
                      std::shared_ptr<ports::IKmdControl> kmd_control,
                      std::shared_ptr<ports::IFrameComposer> frame_composer,
                      std::string capture_root_dir = "/home/aa/Camera/captures",
                      size_t pipeline_depth = kDefaultPipelineDepth);

    ~DualCameraService();

    CamResult Initialize(const domain::CameraProfile& wide_profile,
                         const domain::CameraProfile& tele_profile);
    CamResult Start();
    CamResult Stop();

    // CamX/HAL3 asynchronous request submission (non-blocking, <50us)
    CamResult ProcessRequest(const domain::CaptureRequest& req,
                             std::shared_ptr<core::CamFence>* out_complete_fence = nullptr);

    // Optional external result observer (called asynchronously on CHI_ResultPipe)
    void SetResultCallback(ResultCallback cb);

    size_t InFlightCount() const;

    // Multi-Stream control (Preview stays uninterrupted)
    CamResult TriggerSnapshot(SnapshotReport& out_report);
    CamResult SetVideoStreamEnabled(bool enable, std::string* out_prefix = nullptr);
    std::vector<core::StreamStatus> GetStreamStatuses() const;

    CamResult SetPowerMode(domain::SensorPowerMode mode);
    std::shared_ptr<core::CamFence> RequestPowerModeAsync(domain::SensorPowerMode mode);
    std::shared_ptr<core::CamFence> AcquireDualLease();
    void ReleaseDualLease();
    domain::SensorPowerMode GetPowerMode() const;

    // Sub-Plan 4B: Dual-Cam 3A Sync & CamX DRQ / HAL3 KPI observability
    CamResult SetThreeASyncMode(domain::ThreeASyncMode mode);
    domain::ThreeASyncStats GetThreeASyncStats() const;
    core::DrqSnapshotStats GetDrqStats() const;
    core::ByteBufferPool::Stats GetBufferPoolStats() const;
    uint64_t GetJpegCacheHits() const noexcept { return jpeg_cache_hits_.load(std::memory_order_relaxed); }

    // Phase 5 + Sub-Plan D: Continuous SAT Zoom + Online Spatial Alignment + Anti-Ghost & S-Curve
    CamResult SetZoomRatio(float ratio);
    CamResult SetZoomSmoothMs(uint32_t smooth_ms);
    CamResult SetZoomAntiGhost(bool enable);
    CamResult SetZoomColorMatch(bool enable);
    CamResult SetZoomDenoise(bool enable);
    CamResult SetSatPowerSave(bool enable);
    CamResult SetMainCameraSource(domain::MainCameraSource src);
    domain::MainCameraSource GetMainCameraSource() const;
    void ResetZoomAlignment();
    domain::ZoomSatStats GetZoomStats() const;

    // Sub-Plan A & B: Adaptive SceneAnalyzer, Highlight-Weighted AE, Tap-to-AE & ROI Glare Removal
    CamResult SetSceneEnabled(bool enable);
    CamResult SetHighlightAeEnabled(bool enable);
    CamResult SetGlareMode(domain::GlareMode mode);
    CamResult SetGlareOverlay(bool enable);
    CamResult SetAeRegion(float norm_x, float norm_y, float box_size = 0.20f, float weight = 1.0f,
                          int target_cam = -1);  // -1=auto(master), 0=WIDE, 1=TELE
    CamResult ResetAeRegion();
    domain::SceneState GetSceneState() const;

    // Sub-Plan C: Zero-Copy ZSL + Adaptive AEB 3-Frame Mertens HDR Capture
    CamResult SetPhotoMode(domain::PhotoMode mode);
    domain::PhotoMode GetPhotoMode() const;
    CamResult TriggerPhotoCapture(domain::PhotoMode mode_override,
                                  bool use_default_mode,
                                  bool save_nv12,
                                  bool wait_complete,
                                  domain::PhotoCaptureStatus& out_status);
    domain::PhotoCaptureStatus GetLastPhotoStatus() const;

    // CAM1 Tele Flat-Field Inverse LSC Calibration & Control
    CamResult CalibrateTeleLsc(domain::LscStatus& out_status,
                               std::string* out_detail = nullptr,
                               bool radial_scene_fit = false);
    CamResult SetTeleLscEnabled(bool enable);
    CamResult SetTeleLscToneParams(float black_floor, float sat_gain);
    CamResult ResetTeleLsc();
    domain::LscStatus GetTeleLscStatus() const;

    CamResult ReloadConfig(domain::OverrideSettings* out_applied = nullptr);
    CamResult GetLatestJpeg(domain::PreviewMode mode,
                            std::vector<uint8_t>& out_jpeg,
                            bool streaming = false) const;

    // On-demand MJPEG preview gating: skip 640x360 preview conversion/ShadowToe/JPEG encode when
    // no /stream client is subscribed (while /snapshot requests trigger single-frame on-demand render).
    void SetOnDemandPreviewEnabled(bool enable) noexcept;
    bool IsOnDemandPreviewEnabled() const noexcept;
    void RegisterPreviewSubscriber() noexcept;
    void UnregisterPreviewSubscriber() noexcept;
    int GetPreviewSubscriberCount() const noexcept;
    bool HasPreviewDemand() const noexcept;
    uint64_t GetPreviewSkippedCount() const noexcept;

    // Decoupled local 1280x720 full-resolution preview demand, direct readout & lossless NV12 recording
    void SetLocalPreviewDemand(bool enable) noexcept;
    bool IsLocalPreviewDemand() const noexcept;
    CamResult GetLatestPreviewFrame(LocalPreviewFrame& out_frame) const;
    CamResult SetLocalPreviewRecording(bool enable, std::string* out_path = nullptr);
    LocalPreviewStats GetLocalPreviewStats() const;

    domain::OverrideSettings GetCurrentSettings() const;
    domain::SyncStats GetSyncStats() const;
    ActiveFormatStatus GetFormatStatus() const;
    CamResult ReconfigureFormat(int width, int height, int fps,
                                domain::PixelFormat pixel_format,
                                ActiveFormatStatus* out_status = nullptr,
                                std::string* out_detail = nullptr);
    bool IsDegraded() const noexcept { return degraded_.load(std::memory_order_relaxed); }

    // Aspect-preserving preview tile sizing bounded strictly inside (max_w x max_h) (unit-testable)
    static void ComputePreviewTileSize(int src_w, int src_h, int max_w, int max_h,
                                       int& out_w, int& out_h) noexcept;

    // Sensor-agnostic normalized noise stress in [0.0, 1.0] computed from each sensor's
    // OWN runtime-discovered analog & ISP digital gain capabilities (unit-testable).
    static float ComputeNormalizedNoiseStress(const domain::FrameMetadata& meta,
                                              const domain::Sensor3ACapability& cap) noexcept;

    // Adaptive CRM frame-drop deadline (steady-state strictly 55ms @ 60fps even during active zoom;
    // relaxed only during genuine sensor power-mode / AEB transitions)
    static uint32_t ComputeEffectiveDeadlineMs(uint64_t eff_period_us,
                                               bool first_frame_seen,
                                               bool in_transition,
                                               bool zoom_changing = false) noexcept;

private:
    void SubmitFeederLoop();
    void ResultDispatchLoop();
    void PowerTransitionLoop();
    void ProcessResult(const InFlightRequest& inflight,
                       CamResult sync_status,
                       std::shared_ptr<domain::SyncedDualFrame> frame_ptr);
    void VideoWriterLoop();
    void PreviewRenderLoop();
    void PreviewRecWriterLoop();
    CamResult RenderFullResPreviewForFrame(std::shared_ptr<domain::SyncedDualFrame> frame,
                                           float cur_zoom,
                                           uint64_t glare_sig,
                                           std::shared_ptr<const LocalPreviewFrame>* out_frame = nullptr) const;
    uint64_t ComputeGlareSignature(const domain::SyncedDualFrame& frame, bool streaming) const noexcept;
    CamResult ApplyMasterExposureComp(float ev);
    void HandleSceneActionHooks(const SceneEvalAction& action);
    void OnBacklightSceneHook(const SceneEvalAction& action);
    void OnNightSceneHook(const SceneEvalAction& action);
    static uint64_t NowUs();
    static std::string NowTimestamp();

    std::shared_ptr<kmd_sync::FrameSyncEngine> sync_engine_;
    std::shared_ptr<ports::ICameraSource> wide_source_;
    std::shared_ptr<ports::ICameraSource> tele_source_;
    std::unique_ptr<ThreeASyncController> three_a_sync_;
    std::unique_ptr<SceneAnalyzer> scene_analyzer_;
    std::unique_ptr<PhotoCaptureService> photo_capture_;
    std::unique_ptr<ZoomSatController> zoom_sat_;
    std::unique_ptr<ColorShadingCorrector> tele_lsc_;
    std::shared_ptr<ports::IConfigProvider> config_provider_;
    std::shared_ptr<ports::IKmdControl> kmd_control_;
    std::shared_ptr<ports::IFrameComposer> frame_composer_;
    std::string capture_root_dir_;
    size_t pipeline_depth_;

    core::DeferredRequestQueue drq_{"CamX_DRQ", 4, 1};
    core::PropertyBus sticky_props_;
    std::atomic<uint64_t> master_frame_seq_{1};
    core::CamPipeline pipeline_{"DualCamNv12Pipeline"};
    adapters::outbound::Nv12VideoRecorder video_recorder_;
    core::BufferQueue<std::shared_ptr<domain::SyncedDualFrame>> video_queue_{2, "VideoRecBufQ"};
    std::atomic<bool> video_writer_running_{false};
    std::thread video_writer_thread_;

    // CamX In-Flight Request Queue (Pipeline Depth = 4)
    mutable std::mutex inflight_mtx_;
    std::condition_variable inflight_has_req_cv_;
    std::condition_variable inflight_has_slot_cv_;
    std::deque<InFlightRequest> inflight_q_;

    mutable std::mutex cb_mtx_;
    ResultCallback result_cb_;

    mutable std::mutex format_mtx_;
    std::mutex reconfig_mtx_;
    domain::CameraProfile wide_profile_;
    domain::CameraProfile tele_profile_;

    void MaybeAdaptIspDenoise(const domain::SyncedDualFrame& frame);

    mutable std::mutex settings_mutex_;
    domain::OverrideSettings settings_;
    std::atomic<uint32_t> hal3_summary_every_n_{60};
    std::atomic<bool> isp_auto_denoise_{true};
    std::atomic<domain::IspDenoiseMode> isp_denoise_mode_{domain::IspDenoiseMode::AUTO};
    std::atomic<float> isp_base_denoise_{0.65f};
    std::atomic<float> isp_base_edge_enhance_{0.20f};
    std::atomic<bool> isp_raw_ob_auto_{true};
    std::atomic<float> isp_raw_ob_max_delta_{0.015f};
    std::atomic<float> isp_defog_amount_{0.0f};
    std::atomic<bool> shadow_toe_enable_{true};
    std::atomic<float> shadow_toe_strength_{0.55f};
    std::atomic<uint64_t> last_isp_adapt_us_{0};
    domain::SensorIspTuning last_wide_isp_tuning_{};
    domain::SensorIspTuning last_tele_isp_tuning_{};
    bool has_wide_isp_tuning_{false};
    bool has_tele_isp_tuning_{false};
    bool hq_fps_degraded_{false};
    int hq_low_fps_streak_{0};
    float tele_base_black_floor_{4.5f};
    float tele_base_sat_gain_{1.14f};
    float last_applied_tele_bf_{-1.0f};

    mutable std::mutex frame_mutex_;
    std::shared_ptr<domain::SyncedDualFrame> latest_frame_;

    // Coalesced JPEG cache keyed by (wide_seq, tele_seq, preview_mode)
    mutable std::mutex jpeg_cache_mtx_;
    mutable uint64_t cached_wide_seq_{0};
    mutable uint64_t cached_tele_seq_{0};
    mutable domain::PreviewMode cached_mode_{domain::PreviewMode::DUAL_SIDE_BY_SIDE};
    mutable float cached_zoom_{1.0f};
    mutable uint64_t cached_glare_sig_{0};
    mutable std::vector<uint8_t> cached_jpeg_;
    mutable std::atomic<uint64_t> jpeg_cache_hits_{0};

    // On-demand MJPEG preview state machine
    std::atomic<bool> on_demand_preview_enabled_{true};
    std::atomic<int> preview_subscribers_{0};
    mutable std::atomic<uint32_t> pending_preview_snapshots_{0};
    mutable std::atomic<uint64_t> preview_skipped_count_{0};

    // Local 1280x720 full-resolution preview renderer & lossless NV12 recording
    std::atomic<bool> local_preview_demand_{false};
    std::atomic<uint64_t> latest_frame_gen_{0};
    std::atomic<uint64_t> preview_wake_gen_{0};
    mutable std::mutex preview_render_cv_mtx_;
    mutable std::condition_variable preview_render_cv_;
    std::thread preview_render_thread_;
    mutable std::mutex preview_render_exec_mtx_;
    mutable cv::Mat preview_render_canvas_;

    mutable std::mutex preview_frame_mtx_;
    mutable std::shared_ptr<const LocalPreviewFrame> latest_preview_frame_;
    mutable std::vector<std::shared_ptr<LocalPreviewFrame>> preview_frame_pool_;
    mutable uint64_t preview_glare_sig_{0};
    mutable std::atomic<uint64_t> local_preview_rendered_frames_{0};
    mutable std::atomic<uint64_t> local_preview_last_render_us_{0};
    mutable std::atomic<uint64_t> local_preview_total_render_us_{0};
    mutable std::atomic<uint64_t> local_preview_max_render_us_{0};
    mutable uint64_t local_preview_fps_win_start_us_{0};
    mutable uint64_t local_preview_fps_win_frames_{0};
    mutable double local_preview_fps_{0.0};

    std::atomic<bool> local_preview_rec_active_{false};
    core::BufferQueue<std::shared_ptr<const LocalPreviewFrame>> preview_rec_queue_{4, "PrevRecBufQ"};
    std::thread preview_rec_thread_;
    mutable std::mutex preview_rec_mtx_;
    std::FILE* preview_rec_fp_{nullptr};
    std::string preview_rec_path_;
    uint64_t preview_rec_frames_{0};
    int preview_rec_w_{0};
    int preview_rec_h_{0};

    std::atomic<uint64_t> next_request_id_{1};
    std::atomic<bool> first_frame_seen_{false};
    std::atomic<bool> aeb_active_{false};
    std::atomic<uint64_t> aeb_preview_hold_until_us_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> degraded_{false};
    std::thread submit_thread_;
    std::thread result_thread_;

    // Async Sensor Power-Transition Worker + StandbyReady_Fence (off HTTP & DRQ critical paths)
    mutable std::mutex power_mtx_;
    std::condition_variable power_cv_;
    bool has_pending_power_req_{false};
    domain::SensorPowerMode pending_power_target_{domain::SensorPowerMode::SINGLE_WIDE};
    std::shared_ptr<core::CamFence> pending_standby_fence_;
    std::atomic<int> dual_lease_count_{0};
    std::atomic<uint64_t> next_power_fence_id_{1};
    std::thread power_thread_;
};

}  // namespace cam::application
