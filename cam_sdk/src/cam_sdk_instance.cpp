#include "cam_sdk_instance.hpp"

#include <malloc.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <opencv2/imgproc.hpp>

#include "cam_core/adapters/kmd_sysfs_adapter.hpp"
#include "cam_core/adapters/libargus_source.hpp"
#include "cam_core/adapters/opencv_frame_composer.hpp"
#include "cam_core/adapters/txt_config_provider.hpp"
#include "cam_core/thread_affinity.hpp"
#include "cam_logger.hpp"

namespace cam::sdk {

namespace {

constexpr uint32_t kDefaultWidth = 1280u;
constexpr uint32_t kDefaultHeight = 720u;
constexpr uint32_t kDefaultFps = 60u;
constexpr uint32_t kDefaultMaxInFlight = 2u;
constexpr uint32_t kMaxAllowedInFlight = 4u;

std::string ResolveDefaultConfigPath(const char* raw_path) {
    if (raw_path != nullptr && raw_path[0] != '\0') {
        return std::string(raw_path);
    }
    if (std::filesystem::exists("config/cam_override_settings.txt")) {
        return "config/cam_override_settings.txt";
    }
    if (std::filesystem::exists("/home/aa/Camera/config/cam_override_settings.txt")) {
        return "/home/aa/Camera/config/cam_override_settings.txt";
    }
    return "config/cam_override_settings.txt";
}

}  // namespace

cam_sdk_status_t CamSdkInstance::ValidateConfig(const cam_sdk_config_t* cfg,
                                                ResolvedSdkConfig& out_resolved) noexcept {
    if (!cfg) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    if (cfg->struct_size != static_cast<uint32_t>(sizeof(cam_sdk_config_t))) {
        return CAM_SDK_E_ABI_MISMATCH;
    }
    if (cfg->abi_version == 0u) {
        return CAM_SDK_E_ABI_MISMATCH;
    }
    const uint32_t req_major = (cfg->abi_version >> 16) & 0xFFFFu;
    const uint32_t req_minor = cfg->abi_version & 0xFFFFu;
    if (req_major != CAM_SDK_ABI_MAJOR || req_minor == 0u || req_minor > CAM_SDK_ABI_MINOR) {
        return CAM_SDK_E_ABI_MISMATCH;
    }

    if ((cfg->width == 0u) != (cfg->height == 0u)) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    const uint32_t w = (cfg->width == 0u) ? kDefaultWidth : cfg->width;
    const uint32_t h = (cfg->height == 0u) ? kDefaultHeight : cfg->height;
    if (w < 64u || h < 64u || (w & 1u) != 0u || (h & 1u) != 0u) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    if (w != kDefaultWidth || h != kDefaultHeight) {
        return CAM_SDK_E_NOT_SUPPORTED;
    }

    const uint32_t fps = (cfg->fps == 0u) ? kDefaultFps : cfg->fps;
    if (fps == 0u || fps > 120u) {
        return CAM_SDK_E_INVALID_PARAM;
    }

    const uint32_t max_in_flight =
        (cfg->max_in_flight == 0u) ? kDefaultMaxInFlight : cfg->max_in_flight;
    if (max_in_flight > kMaxAllowedInFlight) {
        return CAM_SDK_E_INVALID_PARAM;
    }

    try {
        out_resolved.width = w;
        out_resolved.height = h;
        out_resolved.fps = fps;
        out_resolved.max_in_flight = max_in_flight;
        out_resolved.config_path = ResolveDefaultConfigPath(cfg->config_path);
        out_resolved.capture_dir =
            (cfg->capture_dir != nullptr && cfg->capture_dir[0] != '\0')
                ? std::string(cfg->capture_dir)
                : std::string("captures");
        out_resolved.log_dir =
            (cfg->log_dir != nullptr && cfg->log_dir[0] != '\0')
                ? std::string(cfg->log_dir)
                : std::string("logs/umd");
    } catch (...) {
        return CAM_SDK_E_NO_MEMORY;
    }
    return CAM_SDK_OK;
}

cam_sdk_status_t CamSdkInstance::MapCamResult(CamResult res) noexcept {
    switch (res) {
    case CAM_RESULT_SUCCESS:           return CAM_SDK_OK;
    case CAM_RESULT_E_FAILED:          return CAM_SDK_E_FAILED;
    case CAM_RESULT_E_INVALID_PARAM:   return CAM_SDK_E_INVALID_PARAM;
    case CAM_RESULT_E_TIMEOUT:         return CAM_SDK_E_TIMEOUT;
    case CAM_RESULT_E_NOT_READY:       return CAM_SDK_E_NOT_READY;
    case CAM_RESULT_E_NOT_SUPPORTED:   return CAM_SDK_E_NOT_SUPPORTED;
    case CAM_RESULT_E_IO:              return CAM_SDK_E_IO;
    case CAM_RESULT_E_NO_MEMORY:       return CAM_SDK_E_NO_MEMORY;
    case CAM_RESULT_E_BUSY:            return CAM_SDK_E_BUSY;
    case CAM_RESULT_E_FRAME_DROP:      return CAM_SDK_E_FRAME_DROP;
    case CAM_RESULT_E_DEGRADED:        return CAM_SDK_E_DEGRADED;
    case CAM_RESULT_SCENE_NOT_MATCHED: return CAM_SDK_SCENE_NOT_MATCHED;
    default:                           return CAM_SDK_E_FAILED;
    }
}

const char* CamSdkInstance::StatusToStr(cam_sdk_status_t status) noexcept {
    switch (status) {
    case CAM_SDK_OK:                return "OK";
    case CAM_SDK_E_FAILED:          return "E_FAILED";
    case CAM_SDK_E_INVALID_PARAM:   return "E_INVALID_PARAM";
    case CAM_SDK_E_TIMEOUT:         return "E_TIMEOUT";
    case CAM_SDK_E_NOT_READY:       return "E_NOT_READY";
    case CAM_SDK_E_NOT_SUPPORTED:   return "E_NOT_SUPPORTED";
    case CAM_SDK_E_IO:              return "E_IO";
    case CAM_SDK_E_NO_MEMORY:       return "E_NO_MEMORY";
    case CAM_SDK_E_BUSY:            return "E_BUSY";
    case CAM_SDK_E_FRAME_DROP:      return "E_FRAME_DROP";
    case CAM_SDK_E_ABI_MISMATCH:    return "E_ABI_MISMATCH";
    case CAM_SDK_E_DEGRADED:        return "E_DEGRADED";
    case CAM_SDK_SCENE_NOT_MATCHED: return "SCENE_NOT_MATCHED";
    default:                        return "UNKNOWN_STATUS";
    }
}

bool CamSdkInstance::ShouldUnsetDisplay(const char* display_env) noexcept {
    if (display_env == nullptr || display_env[0] == '\0') {
        return false;
    }
    // Remote / SSH X11 forwarding (e.g. "localhost:10.0") breaks Tegra headless EGLStream.
    if (display_env[0] != ':') {
        return true;
    }
    // Local ":N[.S]" syntax: keep only if the local UNIX domain socket actually exists.
    const char* p = display_env + 1;
    if (*p < '0' || *p > '9') {
        return true;
    }
    char sock_path[64];
    size_t idx = 0;
    const char prefix[] = "/tmp/.X11-unix/X";
    std::memcpy(sock_path, prefix, sizeof(prefix) - 1U);
    idx = sizeof(prefix) - 1U;
    while (*p >= '0' && *p <= '9' && idx + 1U < sizeof(sock_path)) {
        sock_path[idx++] = *p++;
    }
    sock_path[idx] = '\0';
    struct stat st{};
    return (::stat(sock_path, &st) != 0);
}

void CamSdkInstance::EnsureProcessRuntimePremise(const std::string& log_dir) {
    static std::once_flag g_process_init_once;
    std::call_once(g_process_init_once, [&log_dir]() {
        // 4GB Jetson Orin Nano allocator & CUDA lazy-loading hygiene.
        // External host processes loading libcam_sdk.so via dlopen should ideally set
        // MALLOC_ARENA_MAX=1 and CUDA_MODULE_LOADING=LAZY before CUDA/Argus init; these
        // calls provide safe fallback defaults when unset.
        (void)::mallopt(M_ARENA_MAX, 1);
        (void)::mallopt(M_TRIM_THRESHOLD, 64 * 1024);
        (void)::mallopt(M_MMAP_THRESHOLD, 64 * 1024);
        (void)::setenv("CUDA_MODULE_LOADING", "LAZY", 0);
        (void)::setenv("CUDA_ENABLE_MODULE_LAZY_LOADING", "1", 0);

        if (ShouldUnsetDisplay(std::getenv("DISPLAY"))) {
            (void)::unsetenv("DISPLAY");
        }

        // Pin calling thread & existing non-KMD helper threads away from Cores 2/3 (CAM0/CAM1).
        (void)cam::core::PinCurrentThreadToNonSensorCores();
        (void)cam::core::EnforceProcessNonKmdAffinity();
        (void)cam::core::BoostProcessNiceByName("nvargus-daemon", -10);

        if (cam::LogManager::Instance().GetUmdLogPath().empty()) {
            (void)cam::LogManager::Instance().InitFileLogging(log_dir, false);
        }
    });
}

std::unique_ptr<CamSdkInstance> CamSdkInstance::CreateHardwareInstance(
    const ResolvedSdkConfig& cfg,
    cam_sdk_status_t& out_status) {
    EnsureProcessRuntimePremise(cfg.log_dir);

    auto cfg_provider = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg.config_path);
    auto wide_src = std::make_shared<cam::adapters::outbound::LibArgusSource>();
    auto tele_src = std::make_shared<cam::adapters::outbound::LibArgusSource>();
    auto kmd_ctrl = std::make_shared<cam::adapters::outbound::KmdSysfsAdapter>();
    auto composer = std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72);

    auto service = std::make_shared<cam::application::DualCameraService>(
        std::move(wide_src), std::move(tele_src), std::move(cfg_provider),
        std::move(kmd_ctrl), std::move(composer), cfg.capture_dir);

    return CreateWithService(cfg, std::move(service), true, out_status);
}

std::unique_ptr<CamSdkInstance> CamSdkInstance::CreateWithService(
    const ResolvedSdkConfig& cfg,
    std::shared_ptr<cam::application::DualCameraService> service,
    bool initialize_service,
    cam_sdk_status_t& out_status) {
    if (!service) {
        out_status = CAM_SDK_E_INVALID_PARAM;
        return nullptr;
    }

    cam_sdk_status_t init_status = CAM_SDK_OK;
    if (initialize_service) {
        cam::domain::CameraProfile wide_prof{};
        wide_prof.id = cam::domain::CameraId::WIDE;
        wide_prof.sensor_id = 0;
        wide_prof.width = static_cast<int>(cfg.width);
        wide_prof.height = static_cast<int>(cfg.height);
        wide_prof.fps = static_cast<int>(cfg.fps);
        wide_prof.label = "CAM0: WIDE (120deg)";
        wide_prof.enable_still_stream = true;
        wide_prof.lazy_still_stream = true;
        wide_prof.pixel_format = cam::domain::PixelFormat::NV12;

        cam::domain::CameraProfile tele_prof{};
        tele_prof.id = cam::domain::CameraId::TELE;
        tele_prof.sensor_id = 1;
        tele_prof.width = static_cast<int>(cfg.width);
        tele_prof.height = static_cast<int>(cfg.height);
        tele_prof.fps = static_cast<int>(cfg.fps);
        tele_prof.label = "CAM1: TELE";
        tele_prof.enable_still_stream = false;
        tele_prof.lazy_still_stream = true;
        tele_prof.pixel_format = cam::domain::PixelFormat::NV12;

        const CamResult r = service->Initialize(wide_prof, tele_prof);
        init_status = MapCamResult(r);
        if (CAM_FAILED(r)) {
            out_status = init_status;
            return nullptr;
        }
    }

    auto inst = std::make_unique<CamSdkInstance>(cfg, std::move(service));
    out_status = init_status;
    return inst;
}

CamSdkInstance::CamSdkInstance(const ResolvedSdkConfig& cfg,
                               std::shared_ptr<cam::application::DualCameraService> service)
    : cfg_(cfg),
      service_(std::move(service)),
      nvbuf_preview_ring_(std::make_shared<cam::adapters::outbound::NvBufPreviewRing>(4U)),
      pool_(cfg.width, cfg.height, cfg.max_in_flight) {
    eis_adapter_.SetFrameGeometry(cfg_.width, cfg_.height);
    if (service_) {
        eis_adapter_.SetSharedGyroService(service_->GetSharedGyroService());
    }
    // Production default never hardcodes /tmp replay CSVs. Explicit opt-in QA replay only:
    if (const char* replay_csv = std::getenv("CAM_EIS_REPLAY_GYRO_CSV");
        replay_csv != nullptr && replay_csv[0] != '\0') {
        (void)eis_adapter_.EnableReplayGyroFromCsv(replay_csv);
    }
}

CamSdkInstance::~CamSdkInstance() {
    (void)Stop();
}

cam_sdk_status_t CamSdkInstance::Start() {
    std::lock_guard<std::mutex> lk(lifecycle_mtx_);
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    if (started_.load(std::memory_order_acquire)) {
        return CAM_SDK_OK;
    }

    pool_.Arm();
    if (nvbuf_preview_ring_) {
        std::weak_ptr<cam::adapters::outbound::NvBufPreviewRing> weak_ring = nvbuf_preview_ring_;
        service_->SetNativePreviewSlotAcquirer(
            [weak_ring](uint32_t w, uint32_t h, cam::application::NativeNv12FrameSlot& out) -> bool {
                auto ring = weak_ring.lock();
                if (!ring) return false;
                cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot s{};
                if (!ring->Acquire(w, h, s)) return false;
                out.dmabuf_fd = s.dmabuf_fd;
                out.width = s.width;
                out.height = s.height;
                out.y_stride = s.y_stride;
                out.uv_stride = s.uv_stride;
                out.y_plane = s.y_plane;
                out.uv_plane = s.uv_plane;
                out.owner = std::move(s.owner);
                out.sync_for_device = std::move(s.sync_for_device);
                return true;
            });
    }
    service_->SetPreviewFrameCallback(
        [this](const std::shared_ptr<const cam::application::LocalPreviewFrame>& pf) {
            OnFinishedPreviewFrame(pf);
        });
    service_->SetEisNodeCreator([this](const cam::core::NodeBuildContext& bc) {
        return eis_adapter_.CreateTopologyNode(bc);
    });
    service_->SetEisStateChangeCallback([this](bool effective_enabled) {
        eis_adapter_.SetActive(effective_enabled);
    });
    eis_adapter_.SetActive(service_->IsEisEnabled());
    service_->SetLocalPreviewDemand(true);

    const CamResult r = service_->Start();
    if (CAM_FAILED(r)) {
        service_->SetLocalPreviewDemand(false);
        service_->SetPreviewFrameCallback(nullptr);
        service_->SetEisNodeCreator(nullptr);
        service_->SetEisStateChangeCallback(nullptr);
        eis_adapter_.SetActive(false);
        service_->SetNativePreviewSlotAcquirer(nullptr);
        if (nvbuf_preview_ring_) {
            nvbuf_preview_ring_->Shutdown();
        }
        pool_.StopAndWake();
        return MapCamResult(r);
    }

    (void)cam::core::EnforceProcessNonKmdAffinity();
    started_.store(true, std::memory_order_release);
    return MapCamResult(r);
}

cam_sdk_status_t CamSdkInstance::Stop() {
    std::lock_guard<std::mutex> lk(lifecycle_mtx_);
    if (!service_) {
        pool_.StopAndWake();
        return CAM_SDK_OK;
    }

    service_->SetLocalPreviewDemand(false);
    service_->SetPreviewFrameCallback(nullptr);
    service_->SetEisNodeCreator(nullptr);
    service_->SetEisStateChangeCallback(nullptr);
    eis_adapter_.SetActive(false);
    service_->SetNativePreviewSlotAcquirer(nullptr);
    pool_.StopAndWake();

    const bool was_started = started_.exchange(false, std::memory_order_acq_rel);
    // Always invoke Stop() so any in-flight async recording finalization is joined cleanly.
    const CamResult r = service_->Stop();
    if (nvbuf_preview_ring_) {
        nvbuf_preview_ring_->ReleaseIdle();
    }
    {
        std::lock_guard<std::mutex> plk(producer_mtx_);
        scratch_i420_.release();
    }
    return was_started ? MapCamResult(r) : CAM_SDK_OK;
}

cam_sdk_status_t CamSdkInstance::SetFrameNotifyCallback(cam_sdk_frame_notify_cb cb,
                                                        void* user_data) {
    std::lock_guard<std::mutex> lk(notify_mtx_);
    notify_cb_ = cb;
    notify_user_data_ = cb ? user_data : nullptr;
    return CAM_SDK_OK;
}

cam_sdk_status_t CamSdkInstance::BorrowFrame(uint32_t timeout_ms, cam_sdk_frame_t* out_frame) {
    if (!out_frame) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    return pool_.Borrow(timeout_ms, out_frame);
}

cam_sdk_status_t CamSdkInstance::ReleaseFrame(cam_sdk_frame_t* frame) {
    if (!frame) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    return pool_.Release(frame);
}

cam_sdk_status_t CamSdkInstance::SetZoom(float ratio, uint32_t flags) {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    if (!std::isfinite(ratio) || ratio < 1.0f) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    if ((flags & ~static_cast<uint32_t>(CAM_SDK_ZOOM_FLAG_LOCK_1X)) != 0u) {
        return CAM_SDK_E_INVALID_PARAM;
    }

    if ((flags & static_cast<uint32_t>(CAM_SDK_ZOOM_FLAG_LOCK_1X)) != 0u) {
        CamResult r_src = service_->SetMainCameraSource(cam::domain::MainCameraSource::FORCE_WIDE);
        if (CAM_FAILED(r_src)) {
            return MapCamResult(r_src);
        }
        return MapCamResult(service_->SetZoomRatio(1.0f));
    }

    if (service_->GetMainCameraSource() != cam::domain::MainCameraSource::AUTO_SAT) {
        CamResult r_src = service_->SetMainCameraSource(cam::domain::MainCameraSource::AUTO_SAT);
        if (CAM_FAILED(r_src)) {
            return MapCamResult(r_src);
        }
    }
    return MapCamResult(service_->SetZoomRatio(ratio));
}

cam_sdk_status_t CamSdkInstance::SetAeRoi(float norm_x,
                                          float norm_y,
                                          float box_size,
                                          float weight) {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    if (!std::isfinite(norm_x) || !std::isfinite(norm_y) ||
        !std::isfinite(box_size) || !std::isfinite(weight)) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    if (box_size <= 0.0f) {
        return MapCamResult(service_->ResetAeRegion());
    }
    if (norm_x < 0.0f || norm_x > 1.0f || norm_y < 0.0f || norm_y > 1.0f || weight < 0.0f) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    return MapCamResult(service_->SetAeRegion(norm_x, norm_y, box_size, weight, -1));
}

cam_sdk_status_t CamSdkInstance::SetAeLock(uint8_t locked) {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    return MapCamResult(service_->SetAeLock(locked != 0u));
}

cam_sdk_status_t CamSdkInstance::SetEisEnabled(uint8_t enabled) {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    const CamResult r = service_->SetEisEnabled(enabled != 0u);
    eis_adapter_.SetActive(service_->IsEisEnabled());
    return MapCamResult(r);
}

cam_sdk_status_t CamSdkInstance::GetEisEnabled(uint8_t* out_enabled) const {
    if (!out_enabled) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    if (!service_) {
        *out_enabled = 0u;
        return CAM_SDK_E_NOT_READY;
    }
    *out_enabled = service_->IsEisEnabled() ? 1u : 0u;
    return CAM_SDK_OK;
}

cam_sdk_status_t CamSdkInstance::SetEv(float ev_offset) {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    if (!std::isfinite(ev_offset) || ev_offset < -4.0f || ev_offset > 4.0f) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    return MapCamResult(service_->SetExposureCompensation(ev_offset));
}

cam_sdk_status_t CamSdkInstance::CapturePhoto(cam_sdk_photo_mode_t mode,
                                              char* out_path,
                                              size_t out_path_cap) {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    if ((out_path != nullptr && out_path_cap == 0u) ||
        (out_path == nullptr && out_path_cap > 0u)) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    cam::domain::PhotoMode pmode = cam::domain::PhotoMode::AUTO;
    switch (mode) {
    case CAM_SDK_PHOTO_AUTO: pmode = cam::domain::PhotoMode::AUTO; break;
    case CAM_SDK_PHOTO_ZSL:  pmode = cam::domain::PhotoMode::ZSL;  break;
    case CAM_SDK_PHOTO_HDR:  pmode = cam::domain::PhotoMode::HDR;  break;
    default:                 return CAM_SDK_E_INVALID_PARAM;
    }

    if (out_path != nullptr) {
        out_path[0] = '\0';
    }
    cam::domain::PhotoCaptureStatus st{};
    const bool wait_complete = (out_path != nullptr);
    const CamResult r = service_->TriggerPhotoCapture(
        pmode, /*use_default_mode=*/false, /*save_nv12=*/false, wait_complete, st);
    if (out_path != nullptr && !st.jpeg_path.empty()) {
        CopyStringOut(st.jpeg_path, out_path, out_path_cap);
    }
    return MapCamResult(r);
}

cam_sdk_status_t CamSdkInstance::StartRecording(const char* output_dir,
                                                char* out_path,
                                                size_t out_path_cap) {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    if ((out_path != nullptr && out_path_cap == 0u) ||
        (out_path == nullptr && out_path_cap > 0u)) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    if (out_path != nullptr) {
        out_path[0] = '\0';
    }

    const std::string dir_override =
        (output_dir != nullptr && output_dir[0] != '\0') ? std::string(output_dir) : std::string{};
    std::string active_path;
    const CamResult r = service_->SetLocalPreviewRecording(true, &active_path, dir_override);
    if (out_path != nullptr && !active_path.empty()) {
        CopyStringOut(active_path, out_path, out_path_cap);
    }
    return MapCamResult(r);
}

cam_sdk_status_t CamSdkInstance::StopRecording() {
    if (!service_) {
        return CAM_SDK_E_NOT_READY;
    }
    // Strictly non-blocking: triggers RECORDING -> FINALIZING -> IDLE off caller thread.
    return MapCamResult(service_->SetLocalPreviewRecording(false));
}

cam_sdk_status_t CamSdkInstance::GetStats(cam_sdk_stats_t* out_stats) const {
    if (!out_stats) {
        return CAM_SDK_E_INVALID_PARAM;
    }
    if (out_stats->struct_size != 0u &&
        out_stats->struct_size != static_cast<uint32_t>(sizeof(cam_sdk_stats_t))) {
        return CAM_SDK_E_ABI_MISMATCH;
    }

    cam_sdk_stats_t s{};
    s.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_stats_t));
    pool_.SnapshotStats(s.delivered_frames, s.dropped_frames, s.in_flight, s.max_in_flight);

    if (service_) {
        const auto sync_st = service_->GetSyncStats();
        const auto lp_st = service_->GetLocalPreviewStats();
        const auto z_st = service_->GetZoomStats();
        s.dropped_frames += sync_st.umd_frame_drops + service_->GetPreviewHandoffDroppedCount();
        s.active_sensor = ClassifyActiveSensor(
            z_st.blend_alpha,
            z_st.active_camera == cam::domain::CameraId::WIDE,
            z_st.active_camera == cam::domain::CameraId::TELE,
            z_st.active_camera);
        s.rec_state = static_cast<int32_t>(lp_st.recording_state);
        s.degraded = service_->IsDegraded() ? 1 : 0;
    }
    *out_stats = s;
    return CAM_SDK_OK;
}

void CamSdkInstance::OnFinishedPreviewFrame(
    const std::shared_ptr<const cam::application::LocalPreviewFrame>& pf) {
    if (!pf || pf->width < 2 || pf->height < 2) {
        return;
    }

    const bool has_native_dmabuf = (pf->native_dmabuf_fd >= 0 && pf->native_nv12_owner != nullptr);
    if (!has_native_dmabuf && pf->bgr_data.empty()) {
        return;
    }

    const uint32_t ew = static_cast<uint32_t>(pf->width & ~1);
    const uint32_t eh = static_cast<uint32_t>(pf->height & ~1);
    if (ew == 0u || eh == 0u) {
        return;
    }

    SdkNv12FramePool::Slot* slot = pool_.AcquireProducerSlot();
    if (!slot) {
        return;
    }

    uint64_t published_seq = 0ULL;
    uint64_t tsc_sof_ns = 0ULL;
    {
        std::lock_guard<std::mutex> plk(producer_mtx_);
        bool attached_native = false;
        if (has_native_dmabuf) {
            // Optional zero-copy VPI 3.2.4 VIC EIS warp stage (strictly bypassed when eisEnable=0
            // or runtime EIS is off, so zero VPI context and zero extra PSS are incurred).
            EisWarpedSlot warped{};
            const int64_t tsc_sof_ns =
                (pf->sof_ts_us > 0ULL)
                    ? static_cast<int64_t>(pf->sof_ts_us) * 1000LL
                    : static_cast<int64_t>(pf->render_ts_us) * 1000LL;
            const bool did_warp =
                service_ && service_->IsEisEnabled() &&
                eis_adapter_.ApplyWarpIfEnabled(
                    pf->native_dmabuf_fd, ew, eh,
                    pf->wide_seq,
                    tsc_sof_ns,
                    pf->zoom_ratio > 0.0f ? pf->zoom_ratio : 1.0f,
                    warped);
            if (did_warp) {
                attached_native = SdkNv12FramePool::AttachNativeNv12Buffer(
                    *slot, ew, eh, warped.y_stride, warped.uv_stride,
                    warped.dmabuf_fd, warped.y_plane, warped.uv_plane,
                    warped.owner);
            } else {
                // Zero-copy DMA-BUF pass-through: no BGR->I420 conversion, no NEON interleave,
                // no nv12_buf allocation/memcpy. Owner's deleter manages fd lifetime.
                attached_native = SdkNv12FramePool::AttachNativeNv12Buffer(
                    *slot, ew, eh, pf->native_y_stride, pf->native_uv_stride,
                    pf->native_dmabuf_fd, pf->native_y_plane, pf->native_uv_plane,
                    pf->native_nv12_owner);
            }
        }
        if (!attached_native) {
            if (pf->bgr_data.empty() || !SdkNv12FramePool::EnsureCpuNv12Buffer(*slot, ew, eh)) {
                pool_.AbortProducerSlot(slot);
                return;
            }

            cv::Mat bgr(pf->height, pf->width, CV_8UC3, const_cast<uint8_t*>(pf->bgr_data.data()));
            cv::Mat bgr_even = (static_cast<int>(ew) == pf->width && static_cast<int>(eh) == pf->height)
                                   ? bgr
                                   : bgr(cv::Rect(0, 0, static_cast<int>(ew), static_cast<int>(eh)));
            cv::cvtColor(bgr_even, scratch_i420_, cv::COLOR_BGR2YUV_I420);

            const size_t y_bytes = static_cast<size_t>(ew) * static_cast<size_t>(eh);
            const size_t uv_plane_bytes = y_bytes / 4U;

            std::memcpy(slot->nv12_buf.data(), scratch_i420_.data, y_bytes);
            const uint8_t* __restrict__ u_ptr = scratch_i420_.data + y_bytes;
            const uint8_t* __restrict__ v_ptr = u_ptr + uv_plane_bytes;
            uint8_t* __restrict__ uv_dst = slot->nv12_buf.data() + y_bytes;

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
        }

        tsc_sof_ns = (pf->sof_ts_us > 0ULL ? pf->sof_ts_us : pf->render_ts_us) * 1000ULL;
        slot->desc.tsc_sof_ns = tsc_sof_ns;
        slot->desc.zoom = pf->zoom_ratio;
        slot->desc.blend_alpha = pf->blend_alpha;
        slot->desc.active_sensor =
            ClassifyActiveSensor(pf->blend_alpha, pf->has_wide, pf->has_tele, pf->active_camera);

        slot->desc.ae.exposure_ns = pf->primary_meta.exposure_ns;
        slot->desc.ae.analog_gain = pf->primary_meta.analog_gain;
        slot->desc.ae.isp_digital_gain = pf->primary_meta.isp_digital_gain;
        slot->desc.ae.ev_offset = pf->active_ev_offset;
        slot->desc.ae.scene_lux = pf->primary_meta.scene_lux;
        slot->desc.ae.ae_locked = pf->ae_locked ? 1u : 0u;
        slot->desc.ae.reserved[0] = 0u;
        slot->desc.ae.reserved[1] = 0u;
        slot->desc.ae.reserved[2] = 0u;

        for (int k = 0; k < 4; ++k) {
            slot->desc.wb.gains[k] = pf->primary_meta.awb_gains[k];
        }
        slot->desc.wb.cct_kelvin = pf->primary_meta.awb_cct;
        slot->desc.wb.valid = pf->primary_meta.awb_valid ? 1u : 0u;
        slot->desc.wb.reserved[0] = 0u;
        slot->desc.wb.reserved[1] = 0u;
        slot->desc.wb.reserved[2] = 0u;

        published_seq = pool_.PublishProducerSlot(slot);
    }

    if (published_seq > 0ULL) {
        cam_sdk_frame_notify_cb cb = nullptr;
        void* ud = nullptr;
        {
            std::lock_guard<std::mutex> nlk(notify_mtx_);
            cb = notify_cb_;
            ud = notify_user_data_;
        }
        if (cb != nullptr) {
            cb(published_seq, tsc_sof_ns, ud);
        }
    }
}

int32_t CamSdkInstance::ClassifyActiveSensor(float blend_alpha,
                                             bool has_wide,
                                             bool has_tele,
                                             cam::domain::CameraId active_cam) noexcept {
    if (blend_alpha > 0.01f && blend_alpha < 0.99f) {
        return static_cast<int32_t>(CAM_SDK_SENSOR_FUSION);
    }
    if (blend_alpha >= 0.99f || (!has_wide && has_tele) ||
        active_cam == cam::domain::CameraId::TELE) {
        return static_cast<int32_t>(CAM_SDK_SENSOR_TELE);
    }
    return static_cast<int32_t>(CAM_SDK_SENSOR_WIDE);
}

void CamSdkInstance::CopyStringOut(const std::string& src, char* dst, size_t cap) noexcept {
    if (!dst || cap == 0u) return;
    const size_t n = std::min(src.size(), cap - 1u);
    if (n > 0u) {
        std::memcpy(dst, src.data(), n);
    }
    dst[n] = '\0';
}

}  // namespace cam::sdk
