#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cam_chi/chi_nodes.hpp"
#include "cam_chi/color_shading_corrector.hpp"
#include "cam_chi/photo_capture_service.hpp"
#include "cam_chi/scene_analyzer.hpp"
#include "cam_chi/specular_glare_remover.hpp"
#include "cam_chi/three_a_sync_node.hpp"
#include "cam_chi/zoom_sat_controller.hpp"
#include "cam_core/adapters/yuv_file_storage.hpp"
#include "cam_core/bufq_diag.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/domain/gyro_ring_service.hpp"
#include "cam_core/drq.hpp"
#include "cam_core/pipeline.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_core/sync_primitives.hpp"
#include "cam_core/thread_affinity.hpp"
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
    uint64_t sof_ts_us{0};
    domain::CameraId active_camera{domain::CameraId::WIDE};
    domain::FrameMetadata primary_meta{};
    float active_ev_offset{0.0f};
    bool ae_locked{false};
    std::vector<uint8_t> bgr_data;

    // Optional zero-copy native NV12 DMA-BUF pass-through for libcam_sdk consumers.
    // When native_dmabuf_fd >= 0 and native_nv12_owner is non-null, CamSdkInstance forwards
    // the read-only DMA-BUF descriptor directly without CPU BGR->NV12 conversion or memcpy.
    // Owner's deleter manages fd lifetime (consumers MUST NOT close(native_dmabuf_fd)).
    int32_t native_dmabuf_fd{-1};
    uint32_t native_y_stride{0};
    uint32_t native_uv_stride{0};
    const uint8_t* native_y_plane{nullptr};
    const uint8_t* native_uv_plane{nullptr};
    std::shared_ptr<void> native_nv12_owner;
};

// OS/driver-free descriptor for a bounded zero-copy finished NV12 DMA-BUF output slot.
// Concrete NvBufSurface implementation lives in cam_core/adapters/nvbuf_preview_ring.hpp.
struct NativeNv12FrameSlot {
    int32_t dmabuf_fd{-1};
    uint32_t width{0};
    uint32_t height{0};
    uint32_t y_stride{0};
    uint32_t uv_stride{0};
    uint8_t* y_plane{nullptr};
    uint8_t* uv_plane{nullptr};
    std::shared_ptr<void> owner;
    std::function<void()> sync_for_device;
};

/**
 * @brief Bounded lock-free double-buffer/short-queue frame handoff (Vyukov MPMC ring).
 *
 * Decouples DRQ_Worker (SCHED_FIFO=6) from CHI_PrevRender (SCHED_FIFO=4) with zero mutex
 * contention, zero spinlocks (no RT priority inversion), and zero heap allocation so a single
 * micro-jitter frame on PreviewRenderLoop never overwrites and swallows the next incoming frame.
 */
template <typename T, size_t kCapacity = 2>
class PreviewFrameHandoffQueue {
    static_assert((kCapacity >= 2U) && ((kCapacity & (kCapacity - 1U)) == 0U),
                  "kCapacity must be a power of two >= 2");

public:
    PreviewFrameHandoffQueue() noexcept {
        for (size_t i = 0; i < kCapacity; ++i) {
            cells_[i].seq.store(i, std::memory_order_relaxed);
        }
    }

    static constexpr size_t Capacity() noexcept { return kCapacity; }

    bool TryPush(T& item) noexcept {
        Cell* cell = nullptr;
        size_t pos = enqueue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & kMask];
            const size_t seq = cell->seq.load(std::memory_order_acquire);
            const intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);
            if (diff == 0) {
                if (enqueue_pos_.compare_exchange_weak(
                        pos, pos + 1U, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;
            } else {
                pos = enqueue_pos_.load(std::memory_order_relaxed);
            }
        }
        cell->data = std::move(item);
        cell->seq.store(pos + 1U, std::memory_order_release);
        return true;
    }

    bool TryPop(T& out) noexcept {
        Cell* cell = nullptr;
        size_t pos = dequeue_pos_.load(std::memory_order_relaxed);
        for (;;) {
            cell = &cells_[pos & kMask];
            const size_t seq = cell->seq.load(std::memory_order_acquire);
            const intptr_t diff = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1U);
            if (diff == 0) {
                if (dequeue_pos_.compare_exchange_weak(
                        pos, pos + 1U, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    break;
                }
            } else if (diff < 0) {
                return false;
            } else {
                pos = dequeue_pos_.load(std::memory_order_relaxed);
            }
        }
        out = std::move(cell->data);
        cell->data = T{};  // Release ownership immediately so DMA-BUF slots are never pinned
        cell->seq.store(pos + kCapacity, std::memory_order_release);
        return true;
    }

    // Non-blocking push: if full, evicts oldest queued frame lock-free so preview stays fresh.
    // Returns true if an older queued frame had to be evicted.
    bool PushDropOldest(T item) noexcept {
        if (TryPush(item)) {
            return false;
        }
        bool dropped = false;
        for (int attempt = 0; attempt < 2; ++attempt) {
            T stale{};
            if (TryPop(stale)) {
                dropped = true;
                dropped_count_.fetch_add(1U, std::memory_order_relaxed);
            }
            if (TryPush(item)) {
                return dropped;
            }
        }
        dropped_count_.fetch_add(1U, std::memory_order_relaxed);
        return true;
    }

    bool HasReady() const noexcept {
        const size_t pos = dequeue_pos_.load(std::memory_order_acquire);
        const size_t seq = cells_[pos & kMask].seq.load(std::memory_order_acquire);
        return (static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1U)) == 0;
    }

    void Clear() noexcept {
        T tmp{};
        while (TryPop(tmp)) {
            tmp = T{};
        }
    }

    uint64_t DroppedCount() const noexcept {
        return dropped_count_.load(std::memory_order_relaxed);
    }

private:
    static constexpr size_t kMask = kCapacity - 1U;
    struct Cell {
        std::atomic<size_t> seq{0};
        T data{};
    };

    std::array<Cell, kCapacity> cells_{};
    alignas(64) std::atomic<size_t> enqueue_pos_{0};
    alignas(64) std::atomic<size_t> dequeue_pos_{0};
    std::atomic<uint64_t> dropped_count_{0};
};

// Recyclable pre-faulted, moderately mlock-ed pool for 1280x720 LocalPreviewFrame buffers.
// Custom shared_ptr deleter returns frames directly to the pool when all readers finish so
// steady-state 60fps LocalPreview + NV12 recording performs zero 2.76MB alloc/free per frame.
class PreviewFrameBufferPool : public std::enable_shared_from_this<PreviewFrameBufferPool> {
public:
    explicit PreviewFrameBufferPool(size_t max_buffers = 4U, size_t hard_cap = 0U) noexcept
        : max_buffers_(max_buffers > 0U ? (max_buffers > 8U ? 8U : max_buffers) : 2U),
          hard_cap_(hard_cap > 0U ? (hard_cap < max_buffers_ ? max_buffers_ : hard_cap) : (max_buffers_ + 2U)),
          diag_("PreviewFramePool", max_buffers_, true) {}

    ~PreviewFrameBufferPool() {
        Shutdown();
    }

    std::shared_ptr<LocalPreviewFrame> Acquire(const char* holder_tag = "CHI_PrevRender") {
        LocalPreviewFrame* raw = nullptr;
        bool missed = false;
        size_t pooled_after = 0U;
        uint64_t total_misses = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!free_list_.empty()) {
                raw = free_list_.back().release();
                free_list_.pop_back();
                ++hits_;
            } else if (live_count_ < hard_cap_) {
                ++misses_;
                ++live_count_;
                missed = true;
                total_misses = misses_;
            } else {
                ++hard_cap_rejects_;
                return nullptr;
            }
            pooled_after = free_list_.size();
        }
        if (!raw) {
            raw = new LocalPreviewFrame();
        }
        const int diag_slot = diag_.Acquire(holder_tag);
        if (missed && core::IsBufqDiagEnabled()) {
            diag_.LogNoBufferDrop(
                holder_tag, "POOL_MISS_OVERFLOW_ALLOC",
                pooled_after, diag_.InFlight(), total_misses);
        }
        std::weak_ptr<PreviewFrameBufferPool> weak_self = weak_from_this();
        return std::shared_ptr<LocalPreviewFrame>(raw, [weak_self, diag_slot](LocalPreviewFrame* p) {
            if (!p) return;
            if (auto self = weak_self.lock()) {
                if (diag_slot >= 0) {
                    self->diag_.Release(diag_slot);
                }
                self->RecycleOrDestroy(p);
                return;
            }
            delete p;
        });
    }

    void PrepareBuffer(LocalPreviewFrame& pf, size_t bytes) noexcept {
        if (bytes == 0U) {
            pf.bgr_data.clear();
            return;
        }
        if (pf.bgr_data.capacity() < bytes) {
            UnpinAddress(pf.bgr_data.data());
            pf.bgr_data.reserve(bytes);
            pf.bgr_data.resize(bytes);
            PinAddress(pf.bgr_data.data(), pf.bgr_data.capacity());
        } else {
            pf.bgr_data.resize(bytes);
            EnsurePinned(pf.bgr_data.data(), pf.bgr_data.capacity());
        }
    }

    void ReleaseIdleBuffers() noexcept {
        TrimIdleBuffers(0U);
    }

    void TrimIdleBuffers(size_t max_keep) noexcept {
        std::vector<std::unique_ptr<LocalPreviewFrame>> to_free;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            while (free_list_.size() > max_keep) {
                auto up = std::move(free_list_.back());
                free_list_.pop_back();
                if (up) {
                    up->native_nv12_owner.reset();
                    up->native_dmabuf_fd = -1;
                    up->native_y_stride = 0;
                    up->native_uv_stride = 0;
                    up->native_y_plane = nullptr;
                    up->native_uv_plane = nullptr;
                    if (up->bgr_data.capacity() > 0U) {
                        UnpinAddressLocked(up->bgr_data.data());
                    }
                }
                to_free.push_back(std::move(up));
                if (live_count_ > 0U) {
                    --live_count_;
                }
            }
        }
        to_free.clear();
    }

    size_t PooledCount() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return free_list_.size();
    }

    size_t LiveCount() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return live_count_;
    }

    size_t HardCap() const noexcept { return hard_cap_; }

    uint64_t HardCapRejects() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return hard_cap_rejects_;
    }

    void Shutdown() noexcept {
        std::vector<std::unique_ptr<LocalPreviewFrame>> to_free;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            accepting_ = false;
            const size_t freed = free_list_.size();
            live_count_ = (live_count_ >= freed) ? (live_count_ - freed) : 0U;
            to_free.swap(free_list_);
            for (const auto& reg : locked_regions_) {
                core::UnpinWorkingSetPages(reg.first, reg.second);
            }
            locked_regions_.clear();
        }
        to_free.clear();
    }

    uint64_t Hits() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return hits_;
    }

    uint64_t Misses() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return misses_;
    }

    size_t MaxBuffers() const noexcept { return max_buffers_; }
    core::BufferPoolDiagTracker& DiagTracker() noexcept { return diag_; }
    const core::BufferPoolDiagTracker& DiagTracker() const noexcept { return diag_; }

private:
    void RecycleOrDestroy(LocalPreviewFrame* p) noexcept {
        // Release any attached DMA-BUF slot immediately on return to pool so the bounded
        // NvBufPreviewRing is never pinned by idle CPU preview frames.
        p->native_nv12_owner.reset();
        p->native_dmabuf_fd = -1;
        p->native_y_stride = 0;
        p->native_uv_stride = 0;
        p->native_y_plane = nullptr;
        p->native_uv_plane = nullptr;
        std::lock_guard<std::mutex> lk(mtx_);
        if (accepting_ && free_list_.size() < max_buffers_) {
            free_list_.emplace_back(p);
            return;
        }
        if (p->bgr_data.capacity() > 0U) {
            UnpinAddressLocked(p->bgr_data.data());
        }
        if (live_count_ > 0U) {
            --live_count_;
        }
        delete p;
    }

    void EnsurePinned(void* addr, size_t cap) noexcept {
        if (!addr || cap == 0U) return;
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto& reg : locked_regions_) {
            if (reg.first == addr) return;
        }
        size_t locked = 0U;
        if (core::PinWorkingSetPages(addr, cap, &locked) == core::MemoryPinResult::kMlockApplied &&
            locked > 0U) {
            locked_regions_.emplace_back(addr, locked);
        }
    }

    void PinAddress(void* addr, size_t cap) noexcept {
        EnsurePinned(addr, cap);
    }

    void UnpinAddress(void* addr) noexcept {
        if (!addr) return;
        std::lock_guard<std::mutex> lk(mtx_);
        UnpinAddressLocked(addr);
    }

    void UnpinAddressLocked(void* addr) noexcept {
        if (!addr) return;
        for (size_t i = 0; i < locked_regions_.size(); ++i) {
            if (locked_regions_[i].first == addr) {
                core::UnpinWorkingSetPages(locked_regions_[i].first, locked_regions_[i].second);
                locked_regions_[i] = locked_regions_.back();
                locked_regions_.pop_back();
                return;
            }
        }
    }

    size_t max_buffers_;
    size_t hard_cap_;
    mutable std::mutex mtx_;
    bool accepting_{true};
    size_t live_count_{0};
    std::vector<std::unique_ptr<LocalPreviewFrame>> free_list_;
    std::vector<std::pair<void*, size_t>> locked_regions_;
    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t hard_cap_rejects_{0};
    core::BufferPoolDiagTracker diag_;
};

enum class RecordingState : uint8_t {
    IDLE       = 0,
    RECORDING  = 1,
    FINALIZING = 2,
};

inline const char* RecordingStateToStr(RecordingState st) noexcept {
    switch (st) {
    case RecordingState::RECORDING:  return "RECORDING";
    case RecordingState::FINALIZING: return "FINALIZING";
    default:                         return "IDLE";
    }
}

struct LocalPreviewStats {
    bool demand_active{false};
    bool local_demand_enabled{false};
    bool recording_active{false};
    bool recording_finalizing{false};
    RecordingState recording_state{RecordingState::IDLE};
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
    using PreviewFrameCallback = std::function<void(const std::shared_ptr<const LocalPreviewFrame>&)>;
    using NativePreviewSlotAcquirer =
        std::function<bool(uint32_t width, uint32_t height, NativeNv12FrameSlot& out_slot)>;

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
    // Optional finished 1280x720 preview observer (called asynchronously on CHI_PrevRender)
    void SetPreviewFrameCallback(PreviewFrameCallback cb);
    // Optional bounded DMA-BUF finished-preview slot acquirer (keeps cam_chi OS/NvBuf-free)
    void SetNativePreviewSlotAcquirer(NativePreviewSlotAcquirer acquirer);

    size_t InFlightCount() const;

    // Multi-Stream control (Preview stays uninterrupted)
    // Debug dual-sensor raw NV12 recording shares the same async stop/finalization contract
    // (RECORDING -> FINALIZING -> IDLE off caller thread) as the finished 1280x720 NV12 stream.
    CamResult TriggerSnapshot(SnapshotReport& out_report);
    CamResult SetVideoStreamEnabled(bool enable, std::string* out_prefix = nullptr);
    RecordingState GetVideoStreamRecordingState() const noexcept {
        return video_rec_state_.load(std::memory_order_acquire);
    }
    CamResult WaitVideoStreamFinalized(uint32_t timeout_ms = 5000);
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
    const core::BufferPoolDiagTracker& GetFrameHolderDiag() const noexcept {
        return frame_holder_diag_;
    }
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
    CamResult SetAeLock(bool locked);
    bool IsAeLocked() const noexcept { return ae_locked_.load(std::memory_order_acquire); }
    // Shared lightweight read-only gyroscope ring service (owned independently of VPI/EIS so
    // AE/SceneAnalysis/dual-cam alignment/future SDK can consume IMU windows when eisEnable=0).
    std::shared_ptr<domain::SharedGyroRingService> GetSharedGyroService() const noexcept {
        return gyro_service_;
    }

    // Dual-layer EIS switch: override eisEnable=0 is the hard master gate (bypasses EIS & VPI init).
    using EisNodeCreatorFn =
        std::function<std::shared_ptr<core::ICamNode>(const core::NodeBuildContext&)>;
    using EisStateChangeFn = std::function<void(bool effective_enabled)>;
    void SetEisNodeCreator(EisNodeCreatorFn creator);
    void SetEisStateChangeCallback(EisStateChangeFn cb);
    CamResult SetEisEnabled(bool enable);
    bool IsEisEnabled() const noexcept {
        return eis_override_enabled_.load(std::memory_order_acquire) &&
               eis_runtime_enabled_.load(std::memory_order_acquire);
    }
    bool IsEisOverrideEnabled() const noexcept {
        return eis_override_enabled_.load(std::memory_order_acquire);
    }
    CamResult SetExposureCompensation(float ev);
    float GetExposureCompensation() const noexcept {
        return manual_ev_offset_.load(std::memory_order_acquire);
    }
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
    // SetLocalPreviewRecording(false) is NON-BLOCKING (transitions RECORDING -> FINALIZING and runs
    // DropPageCache/fclose/.meta.txt/scratch reclamation asynchronously on CHI_PrevRec).
    void SetLocalPreviewDemand(bool enable) noexcept;
    bool IsLocalPreviewDemand() const noexcept;
    CamResult GetLatestPreviewFrame(LocalPreviewFrame& out_frame) const;
    CamResult SetLocalPreviewRecording(bool enable, std::string* out_path = nullptr);
    CamResult SetLocalPreviewRecording(bool enable, std::string* out_path,
                                       const std::string& output_dir_override);
    CamResult WaitLocalPreviewRecordingFinalized(uint32_t timeout_ms = 5000);
    LocalPreviewStats GetLocalPreviewStats() const;
    uint64_t GetPreviewHandoffDroppedCount() const noexcept {
        return preview_handoff_q_.DroppedCount();
    }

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
    CamResult ExecutePowerModeLocked(domain::SensorPowerMode mode);
    std::shared_ptr<core::CamFence> RequestPowerModeAsyncImpl(domain::SensorPowerMode mode,
                                                              bool from_sat);
    void InitNodeFactoryAndTopology();
    void SubmitFeederLoop();
    void ResultDispatchLoop();
    void PowerTransitionLoop();
    void ProcessResult(const InFlightRequest& inflight,
                       CamResult sync_status,
                       std::shared_ptr<domain::SyncedDualFrame> frame_ptr);
    void VideoWriterLoop();
    void PreviewRenderLoop();
    void PreviewRecWriterLoop();
    void FinalizePreviewRecording(int64_t dropped_off);
    void JoinAllRecordingWorkers();
    CamResult RenderFullResPreviewForFrame(std::shared_ptr<domain::SyncedDualFrame> frame,
                                           float cur_zoom,
                                           uint64_t glare_sig,
                                           std::shared_ptr<const LocalPreviewFrame>* out_frame = nullptr) const;
    double ComputeSlidingLocalPreviewFpsLocked(uint64_t now_us) const noexcept;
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
    core::BufferPoolDiagTracker frame_holder_diag_{"PipelineFrame", 8U, true};
    core::BufferPoolDiagTracker inflight_q_diag_;

    core::DeferredRequestQueue drq_{"CamX_DRQ", 4, 1};
    core::NodeFactory node_factory_;
    core::PipelineTopology pipeline_topology_{"DualCam_CamX_Topology"};
    bool topology_initialized_{false};
    core::PropertyBus sticky_props_;
    std::atomic<uint64_t> master_frame_seq_{1};
    core::CamPipeline pipeline_{"DualCamNv12Pipeline"};
    adapters::outbound::Nv12VideoRecorder video_recorder_;
    core::BufferQueue<std::shared_ptr<domain::SyncedDualFrame>> video_queue_{2, "VideoRecBufQ"};
    std::atomic<RecordingState> video_rec_state_{RecordingState::IDLE};
    std::mutex video_rec_ctrl_mtx_;
    mutable std::mutex video_rec_state_mtx_;
    std::condition_variable video_rec_idle_cv_;
    std::thread video_writer_thread_;
    core::TransientPageSlab video_rec_tele_lsc_slab_;

    // CamX In-Flight Request Queue (Pipeline Depth = 4)
    mutable std::mutex inflight_mtx_;
    std::condition_variable inflight_has_req_cv_;
    std::condition_variable inflight_has_slot_cv_;
    std::deque<InFlightRequest> inflight_q_;

    mutable std::mutex cb_mtx_;
    ResultCallback result_cb_;
    std::atomic<bool> has_preview_frame_cb_{false};
    mutable std::mutex preview_cb_mtx_;
    PreviewFrameCallback preview_frame_cb_;
    NativePreviewSlotAcquirer native_preview_acquirer_;
    std::atomic<bool> ae_locked_{false};
    std::shared_ptr<domain::SharedGyroRingService> gyro_service_{
        std::make_shared<domain::SharedGyroRingService>()};
    mutable std::mutex eis_hook_mtx_;
    EisNodeCreatorFn eis_node_creator_;
    EisStateChangeFn eis_state_cb_;
    std::atomic<bool> eis_override_enabled_{false};
    std::atomic<bool> eis_runtime_enabled_{false};
    std::atomic<bool> has_manual_ev_{false};
    std::atomic<float> manual_ev_offset_{0.0f};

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
    std::atomic<uint64_t> preview_wake_gen_{0};
    PreviewFrameHandoffQueue<std::shared_ptr<domain::SyncedDualFrame>, 2> preview_handoff_q_;
    std::atomic<bool> preview_render_sleeping_{false};
    mutable std::mutex preview_render_cv_mtx_;
    mutable std::condition_variable preview_render_cv_;
    std::thread preview_render_thread_;
    mutable std::mutex preview_render_exec_mtx_;

    mutable std::mutex preview_frame_mtx_;
    mutable std::shared_ptr<const LocalPreviewFrame> latest_preview_frame_;
    std::shared_ptr<PreviewFrameBufferPool> preview_frame_pool_;
    mutable uint64_t preview_glare_sig_{0};
    mutable std::atomic<uint64_t> local_preview_rendered_frames_{0};
    mutable std::atomic<uint64_t> local_preview_last_render_us_{0};
    mutable std::atomic<uint64_t> local_preview_total_render_us_{0};
    mutable std::atomic<uint64_t> local_preview_max_render_us_{0};
    static constexpr size_t kLocalPreviewFpsRingCap = 64U;
    mutable std::array<uint64_t, kLocalPreviewFpsRingCap> local_preview_ts_ring_{};
    mutable size_t local_preview_ts_head_{0};
    mutable size_t local_preview_ts_count_{0};
    mutable double local_preview_fps_{0.0};

    std::atomic<RecordingState> local_preview_rec_state_{RecordingState::IDLE};
    // Bounded depth=3 absorbs transient CFS jitter during 60fps recording while keeping
    // preview_frame_pool_(5) zero-miss (1 latest_preview_frame_ + <=3 queued + 1 active render).
    core::BufferQueue<std::shared_ptr<const LocalPreviewFrame>> preview_rec_queue_{3, "PrevRecBufQ"};
    // Lock order: preview_rec_ctrl_mtx_ -> preview_rec_mtx_. CHI_PrevRec NEVER acquires preview_rec_ctrl_mtx_.
    std::mutex preview_rec_ctrl_mtx_;
    std::condition_variable preview_rec_idle_cv_;
    std::thread preview_rec_thread_;
    mutable std::mutex preview_rec_mtx_;
    std::FILE* preview_rec_fp_{nullptr};
    core::TransientPageSlab preview_rec_io_buf_;
    core::TransientPageSlab preview_rec_i420_slab_;
    core::TransientPageSlab preview_rec_uv_slab_;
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
    // Lock order: power_exec_mtx_ -> power_mtx_ (never inverted).
    mutable std::mutex power_exec_mtx_;
    mutable std::mutex power_mtx_;
    std::condition_variable power_cv_;
    std::atomic<uint64_t> power_epoch_{0};
    bool has_pending_power_req_{false};
    bool pending_power_from_sat_{false};
    uint64_t pending_power_epoch_{0};
    domain::SensorPowerMode pending_power_target_{domain::SensorPowerMode::SINGLE_WIDE};
    std::shared_ptr<core::CamFence> pending_standby_fence_;
    std::atomic<int> dual_lease_count_{0};
    std::atomic<uint64_t> next_power_fence_id_{1};
    std::thread power_thread_;
};

}  // namespace cam::application
