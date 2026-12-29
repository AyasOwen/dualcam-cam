#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "cam_chi/color_shading_corrector.hpp"
#include "cam_core/bufq_diag.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_core/thread_affinity.hpp"
#include "cam_result.h"

namespace cam::application {

/**
 * @brief Zero-Copy ZSL + Adaptive AEB 3-Frame Mertens HDR Capture Engine (libcam_chi.so).
 *
 * - Maintains a 4-frame zero-copy ZSL history ring (pure shared_ptr refcount on NvBufSurface ring).
 * - Selects best ZSL frame by minimal sync delta + highest center-ROI Laplacian sharpness (<2ms).
 * - Runs AEB 3-frame bracketing (-1.5 / 0 / +1.5 EV) + cv::createMergeMertens() + optional
 *   high-quality ROI glare removal on an isolated background worker thread (CHI_PhotoWorker,
 *   pinned away from CAM0/CAM1 Cores 2 & 3) so 60fps preview NEVER stalls.
 * - Automatically falls back to filling missing AEB frames from the ZSL preview ring on timeout.
 */
class PhotoCaptureService {
public:
    static constexpr size_t kZslHistoryDepth = 2;

    explicit PhotoCaptureService(std::string capture_root_dir = "/home/aa/Camera/captures");
    ~PhotoCaptureService();

    CamResult Start();
    CamResult Stop();

    void SetDefaultMode(domain::PhotoMode mode);
    domain::PhotoMode GetDefaultMode() const noexcept;

    // Called from PreviewStream consumer (<3us, pure shared_ptr push, zero pixel copy)
    void PushZslFrame(const std::shared_ptr<domain::SyncedDualFrame>& frame);
    void ClearZsl();
    void SetFrameHolderDiag(core::BufferPoolDiagTracker* diag) noexcept {
        frame_holder_diag_ = diag;
    }
    // Reclaim physical pages of idle HDR/encode scratch buffers via MADV_DONTNEED when no capture
    // job is active, preserving VA mappings until Stop() to prevent runtime mmap_lock write contention
    void ReleaseIdleScratch() noexcept;
    size_t GetScratchCapacityBytes() const noexcept;
    size_t GetResidentScratchBytes() const noexcept;
    size_t GetResidentSlabBytes() const noexcept;

    // Pure algorithmic ZSL best-frame selector (exposed for unit testing)
    static CamResult SelectBestZslFrame(
        const std::vector<std::shared_ptr<domain::SyncedDualFrame>>& history,
        std::shared_ptr<domain::SyncedDualFrame>& out_best,
        double* out_sharpness = nullptr);

    // Compute fast center-ROI Laplacian variance directly on zero-copy NV12 YPlane
    static double ComputeCenterLaplacianVariance(const domain::FrameBuffer& fb);

    // Fast half-res weight-map + full-res detail-preserving Mertens exposure fusion (unit-testable)
    static CamResult FuseMertensFast(const std::vector<cv::Mat>& bgr_list, cv::Mat& out_bgr);

    // Reusable single-slab anonymous-mmap workspace for zero-heap-churn Mertens HDR fusion:
    // DontNeed() returns 100% of physical RAM via madvise(MADV_DONTNEED) under mmap_read_lock
    // immediately after fusion without unmapping the VA range or causing mmap_write_lock stalls.
    struct MertensScratch {
        core::TransientPageSlab slab;
        void DontNeed() noexcept {
            (void)slab.DontNeed();
        }
        void Release() noexcept {
            slab.Release();
        }
    };
    static CamResult FuseMertensFastWithScratch(const std::vector<cv::Mat>& bgr_list,
                                                cv::Mat& out_bgr,
                                                MertensScratch& scratch);

    CamResult TriggerCapture(domain::PhotoMode requested_mode,
                             bool save_nv12,
                             domain::SceneDecision scene_decision,
                             std::vector<domain::GlareRoi> glare_rois,
                             std::shared_ptr<ports::ICameraSource> primary_source,
                             std::function<void(bool)> aeb_gate_cb,
                             bool wait_complete,
                             domain::PhotoCaptureStatus& out_status,
                             domain::CameraId primary_camera = domain::CameraId::WIDE,
                             const ColorShadingCorrector* tele_lsc = nullptr);

    domain::PhotoCaptureStatus GetLastStatus() const;

private:
    struct CaptureJob {
        uint64_t capture_id{0};
        domain::PhotoMode requested_mode{domain::PhotoMode::AUTO};
        bool save_nv12{false};
        domain::SceneDecision scene_decision{domain::SceneDecision::NORMAL};
        std::vector<domain::GlareRoi> glare_rois;
        std::shared_ptr<ports::ICameraSource> primary_source;
        domain::CameraId primary_camera{domain::CameraId::WIDE};
        const ColorShadingCorrector* tele_lsc{nullptr};
        std::function<void(bool)> aeb_gate_cb;
        std::vector<std::shared_ptr<domain::SyncedDualFrame>> zsl_snapshot;
    };

    void WorkerLoop();
    domain::PhotoCaptureStatus ExecuteJob(CaptureJob&& job);
    void ReclaimTransientPagesAfterJob() noexcept;
    static uint64_t SteadyNowUs();
    static std::string NowTimestamp();

    std::string capture_root_dir_;
    std::atomic<domain::PhotoMode> default_mode_{domain::PhotoMode::AUTO};
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_capture_id_{1};

    mutable std::mutex zsl_mtx_;
    std::deque<std::shared_ptr<domain::SyncedDualFrame>> zsl_ring_;
    core::BufferPoolDiagTracker* frame_holder_diag_{nullptr};

    mutable std::mutex job_mtx_;
    std::condition_variable job_cv_;
    std::condition_variable done_cv_;
    bool has_pending_job_{false};
    bool job_in_progress_{false};
    CaptureJob pending_job_{};
    domain::PhotoCaptureStatus last_status_{};

    // Worker-owned page-aligned anonymous-mmap scratch slabs:
    // - Pre-reserved in Start() (demand-paged VA, 0 physical RAM until touched) so nice +5
    //   CHI_PhotoWorker never invokes hot-path mmap()/munmap() under mm->mmap_lock write lock.
    // - Reclaim physical pages immediately via MADV_DONTNEED (mmap_read_lock only, 0 drop risk)
    //   at the end of each stage/job and on idle/standby; unmap VA cleanly only in Stop().
    core::TransientPageSlab work_bgr_slab_;
    core::TransientPageSlab work_aeb_slab_;
    std::vector<uint8_t> work_jpg_;
    MertensScratch work_mertens_;

    std::thread worker_thread_;
};

}  // namespace cam::application
