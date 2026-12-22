#include "cam_chi/photo_capture_service.hpp"

#include <malloc.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include "cam_chi/specular_glare_remover.hpp"
#include "cam_core/adapters/yuv_file_storage.hpp"
#include "chi_pixel_utils.hpp"
#include "cam_logger.hpp"

namespace cam::application {

namespace {

bool Nv12ToBgrZeroCopy(const domain::FrameBuffer& fb, cv::Mat& out_bgr) {
    return detail::FrameToBgrZeroCopy(fb, out_bgr);
}

}  // namespace

PhotoCaptureService::PhotoCaptureService(std::string capture_root_dir)
    : capture_root_dir_(std::move(capture_root_dir)) {}

PhotoCaptureService::~PhotoCaptureService() {
    (void)Stop();
}

uint64_t PhotoCaptureService::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::string PhotoCaptureService::NowTimestamp() {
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

CamResult PhotoCaptureService::Start() {
    if (running_.exchange(true)) {
        return CAM_RESULT_SUCCESS;
    }
    worker_thread_ = std::thread(&PhotoCaptureService::WorkerLoop, this);
    return CAM_RESULT_SUCCESS;
}

CamResult PhotoCaptureService::Stop() {
    if (!running_.exchange(false)) {
        return CAM_RESULT_SUCCESS;
    }
    job_cv_.notify_all();
    done_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(zsl_mtx_);
        zsl_ring_.clear();
    }
    return CAM_RESULT_SUCCESS;
}

void PhotoCaptureService::SetDefaultMode(domain::PhotoMode mode) {
    default_mode_.store(mode, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_CAPTURE, "Photo capture default mode set to %s", domain::PhotoModeToStr(mode));
}

domain::PhotoMode PhotoCaptureService::GetDefaultMode() const noexcept {
    return default_mode_.load(std::memory_order_relaxed);
}

void PhotoCaptureService::PushZslFrame(const std::shared_ptr<domain::SyncedDualFrame>& frame) {
    if (!frame) return;
    std::lock_guard<std::mutex> lock(zsl_mtx_);
    zsl_ring_.push_back(frame);
    while (zsl_ring_.size() > kZslHistoryDepth) {
        zsl_ring_.pop_front();
    }
}

void PhotoCaptureService::ClearZsl() {
    std::lock_guard<std::mutex> lock(zsl_mtx_);
    zsl_ring_.clear();
}

double PhotoCaptureService::ComputeCenterLaplacianVariance(const domain::FrameBuffer& fb) {
    if (!fb.HasValidPixels() || !detail::IsSupportedColorFormat(fb.format)) {
        return 0.0;
    }
    const uint8_t* y_ptr = fb.YPlane();
    if (!y_ptr || fb.width < 32 || fb.height < 32) return 0.0;

    // Sample central 50% ROI with stride-2 step (e.g. 320x180 on 1280x720) -> <0.4ms
    const int x0 = fb.width / 4;
    const int y0 = fb.height / 4;
    const int rw = fb.width / 2;
    const int rh = fb.height / 2;
    const int ys = fb.YStride();
    const int step = (rw >= 480) ? 2 : 1;

    double sum = 0.0;
    double sum_sq = 0.0;
    int count = 0;

    if (fb.format == domain::PixelFormat::NV12 ||
        fb.format == domain::PixelFormat::NV21 ||
        fb.format == domain::PixelFormat::I420) {
        for (int y = y0 + step; y < y0 + rh - step; y += step) {
            const uint8_t* prev_row = y_ptr + static_cast<size_t>(y - step) * static_cast<size_t>(ys);
            const uint8_t* cur_row = y_ptr + static_cast<size_t>(y) * static_cast<size_t>(ys);
            const uint8_t* next_row = y_ptr + static_cast<size_t>(y + step) * static_cast<size_t>(ys);
            for (int x = x0 + step; x < x0 + rw - step; x += step) {
                const int lap = static_cast<int>(prev_row[x]) +
                                static_cast<int>(next_row[x]) +
                                static_cast<int>(cur_row[x - step]) +
                                static_cast<int>(cur_row[x + step]) -
                                4 * static_cast<int>(cur_row[x]);
                const double lv = static_cast<double>(lap);
                sum += lv;
                sum_sq += lv * lv;
                ++count;
            }
        }
    } else {
        for (int y = y0 + step; y < y0 + rh - step; y += step) {
            for (int x = x0 + step; x < x0 + rw - step; x += step) {
                const int lap = detail::SamplePixelLuma(fb, x, y - step) +
                                detail::SamplePixelLuma(fb, x, y + step) +
                                detail::SamplePixelLuma(fb, x - step, y) +
                                detail::SamplePixelLuma(fb, x + step, y) -
                                4 * detail::SamplePixelLuma(fb, x, y);
                const double lv = static_cast<double>(lap);
                sum += lv;
                sum_sq += lv * lv;
                ++count;
            }
        }
    }
    if (count <= 1) return 0.0;
    const double mean = sum / static_cast<double>(count);
    return std::max(0.0, (sum_sq / static_cast<double>(count)) - (mean * mean));
}

CamResult PhotoCaptureService::SelectBestZslFrame(
    const std::vector<std::shared_ptr<domain::SyncedDualFrame>>& history,
    std::shared_ptr<domain::SyncedDualFrame>& out_best,
    double* out_sharpness) {
    CAM_TRACE_SCOPE(TRACE_MASK_CAPTURE, "Photo::ZslSelect");
    out_best.reset();
    if (out_sharpness) *out_sharpness = 0.0;
    if (history.empty()) {
        return CAM_RESULT_E_NOT_READY;
    }

    double best_score = -1e18;
    double best_sharp = 0.0;
    size_t best_idx = 0;

    for (size_t i = 0; i < history.size(); ++i) {
        const auto& f = history[i];
        if (!f) continue;
        const domain::FrameBuffer& primary = f->wide.HasValidPixels() ? f->wide : f->tele;
        if (!primary.HasValidPixels()) continue;

        const double sharp = ComputeCenterLaplacianVariance(primary);
        const double sync_penalty = 0.05 * static_cast<double>(std::llabs(f->phase_delta_us));
        const double score = sharp - sync_penalty;

        UMD_LOG_VERBOSE(UMD_LOG_CAPTURE,
                        "ZSL cand[%zu]: seq=%llu syncDt=%lldus lapVar=%.1f score=%.1f",
                        i, static_cast<unsigned long long>(primary.seq),
                        static_cast<long long>(f->phase_delta_us), sharp, score);

        if (!out_best || score > best_score) {
            best_score = score;
            best_sharp = sharp;
            best_idx = i;
            out_best = f;
        }
    }

    if (!out_best) {
        return CAM_RESULT_E_NOT_READY;
    }
    if (out_sharpness) *out_sharpness = best_sharp;
    CAM_TRACE_COUNTER(TRACE_MASK_CAPTURE, "Photo_ZslScore", static_cast<int64_t>(best_score));
    UMD_LOG(UMD_LOG_CAPTURE,
            "ZSL selected cand[%zu/%zu]: W#%llu syncDt=%.2fms sharp=%.1f score=%.1f",
            best_idx, history.size(),
            static_cast<unsigned long long>(out_best->wide.seq),
            static_cast<double>(out_best->phase_delta_us) / 1000.0,
            best_sharp, best_score);
    return CAM_RESULT_SUCCESS;
}

CamResult PhotoCaptureService::TriggerCapture(domain::PhotoMode requested_mode,
                                              bool save_nv12,
                                              domain::SceneDecision scene_decision,
                                              std::vector<domain::GlareRoi> glare_rois,
                                              std::shared_ptr<ports::ICameraSource> primary_source,
                                              std::function<void(bool)> aeb_gate_cb,
                                              bool wait_complete,
                                              domain::PhotoCaptureStatus& out_status,
                                              domain::CameraId primary_camera,
                                              const ColorShadingCorrector* tele_lsc) {
    if (!running_.load(std::memory_order_relaxed)) {
        (void)Start();
    }

    // Grab an atomic snapshot of the zero-copy ZSL ring (pure refcount copies!)
    std::vector<std::shared_ptr<domain::SyncedDualFrame>> zsl_snap;
    {
        std::lock_guard<std::mutex> lock(zsl_mtx_);
        zsl_snap.assign(zsl_ring_.begin(), zsl_ring_.end());
    }

    uint64_t cap_id = 0;
    {
        std::lock_guard<std::mutex> lock(job_mtx_);
        if (has_pending_job_ || job_in_progress_) {
            out_status = last_status_;
            out_status.busy = true;
            return CAM_RESULT_E_BUSY;
        }
        cap_id = next_capture_id_.fetch_add(1, std::memory_order_relaxed);
        pending_job_ = CaptureJob{
            cap_id, requested_mode, save_nv12, scene_decision,
            std::move(glare_rois), std::move(primary_source),
            primary_camera, tele_lsc,
            std::move(aeb_gate_cb), std::move(zsl_snap)};
        has_pending_job_ = true;
        last_status_.busy = true;
        last_status_.capture_id = cap_id;
        last_status_.requested_mode = requested_mode;
    }
    job_cv_.notify_one();

    if (!wait_complete) {
        std::lock_guard<std::mutex> lock(job_mtx_);
        out_status = last_status_;
        return CAM_RESULT_SUCCESS;
    }

    std::unique_lock<std::mutex> lock(job_mtx_);
    const bool finished = done_cv_.wait_for(lock, std::chrono::milliseconds(3000), [this, cap_id]() {
        return (!has_pending_job_ && !job_in_progress_ && last_status_.capture_id == cap_id) ||
               !running_.load(std::memory_order_relaxed);
    });
    out_status = last_status_;
    if (!finished) {
        return CAM_RESULT_E_TIMEOUT;
    }
    return out_status.status;
}

domain::PhotoCaptureStatus PhotoCaptureService::GetLastStatus() const {
    std::lock_guard<std::mutex> lock(job_mtx_);
    return last_status_;
}

void PhotoCaptureService::WorkerLoop() {
    (void)::pthread_setname_np(::pthread_self(), "CHI_PhotoWorker");
    // Pin async photo/HDR thread away from Core 2 (CAM0) & Core 3 (CAM1) to protect 60fps SLA!
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(0, &cpuset);
    CPU_SET(1, &cpuset);
    CPU_SET(4, &cpuset);
    CPU_SET(5, &cpuset);
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpuset), &cpuset);

    while (running_.load(std::memory_order_relaxed)) {
        CaptureJob job{};
        {
            std::unique_lock<std::mutex> lock(job_mtx_);
            job_cv_.wait(lock, [this]() {
                return has_pending_job_ || !running_.load(std::memory_order_relaxed);
            });
            if (!running_.load(std::memory_order_relaxed)) break;
            job = std::move(pending_job_);
            has_pending_job_ = false;
            job_in_progress_ = true;
        }

        domain::PhotoCaptureStatus result = ExecuteJob(job);
        // Gently reclaim temporary Mertens HDR / AEB scratch buffers (2MB pad) ONLY after HDR/AEB
        // captures; skipping ZSL avoids frequent mmap_lock contention stalling CAM0_Wide_KMD!
        const bool is_hdr_capture =
            (result.aeb_frames_used > 0) ||
            (result.executed_mode.rfind("HDR", 0) == 0);
        if (is_hdr_capture) {
            (void)::malloc_trim(2 * 1024 * 1024);
        }

        {
            std::lock_guard<std::mutex> lock(job_mtx_);
            last_status_ = result;
            last_status_.busy = false;
            last_status_.has_result = true;
            job_in_progress_ = false;
        }
        done_cv_.notify_all();
    }
}

domain::PhotoCaptureStatus PhotoCaptureService::ExecuteJob(const CaptureJob& job) {
    CAM_TRACE_SCOPE(TRACE_MASK_CAPTURE, "Photo::ExecuteJob");
    const uint64_t t0 = SteadyNowUs();

    domain::PhotoCaptureStatus st{};
    st.capture_id = job.capture_id;
    st.requested_mode = job.requested_mode;

    const bool want_hdr =
        (job.requested_mode == domain::PhotoMode::HDR) ||
        (job.requested_mode == domain::PhotoMode::AUTO &&
         job.scene_decision == domain::SceneDecision::HIGHLIGHT_HDR);

    const std::string dir = capture_root_dir_ + "/photo";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string ts = NowTimestamp();

    cv::Mat final_bgr;
    const domain::FrameBuffer* nv12_to_save = nullptr;
    std::shared_ptr<domain::SyncedDualFrame> zsl_best;
    double zsl_sharp = 0.0;
    (void)SelectBestZslFrame(job.zsl_snapshot, zsl_best, &zsl_sharp);

    std::vector<domain::FrameBuffer> aeb_frames;
    bool hdr_used = false;
    bool hdr_degraded = false;

    if (want_hdr && job.primary_source && job.primary_source->SupportsStillStream()) {
        CAM_TRACE_SCOPE(TRACE_MASK_CAPTURE, "Photo::AebMertens");
        if (job.aeb_gate_cb) job.aeb_gate_cb(true);
        // Order {-1.5, +1.5, 0.0}: Mertens fusion is order-independent, and ending strictly on 0.0EV
        // restores IMX219 exposure/gain/ISP registers to exact baseline before preview resumes!
        const std::vector<float> evs = {-1.5f, +1.5f, 0.0f};
        CamResult aeb_res = job.primary_source->CaptureAebBurst(evs, aeb_frames, 1800);
        if (job.aeb_gate_cb) job.aeb_gate_cb(false);

        std::vector<cv::Mat> bgr_list;
        bgr_list.reserve(3);
        for (const auto& fb : aeb_frames) {
            cv::Mat bgr;
            if (Nv12ToBgrZeroCopy(fb, bgr)) {
                bgr_list.push_back(std::move(bgr));
            }
        }

        // Graceful fallback: if StillStream missed a frame, fill from ZSL preview ring!
        if (bgr_list.size() > 0 && bgr_list.size() < 3 && zsl_best) {
            const domain::FrameBuffer& zp =
                zsl_best->wide.HasValidPixels() ? zsl_best->wide : zsl_best->tele;
            cv::Mat z_bgr;
            if (Nv12ToBgrZeroCopy(zp, z_bgr)) {
                if (z_bgr.size() != bgr_list[0].size()) {
                    cv::resize(z_bgr, z_bgr, bgr_list[0].size(), 0, 0, cv::INTER_CUBIC);
                }
                bgr_list.push_back(std::move(z_bgr));
                hdr_degraded = true;
                UMD_LOG(UMD_LOG_CAPTURE,
                        "AEB partial (%zu/3, %s): supplemented with ZSL preview frame for Mertens HDR",
                        aeb_frames.size(), CamResultToStr(aeb_res));
            }
        }

        if (bgr_list.size() >= 2) {
            cv::Ptr<cv::MergeMertens> merge = cv::createMergeMertens(1.0f, 1.0f, 1.0f);
            cv::Mat fusion_32f;
            merge->process(bgr_list, fusion_32f);
            // Clamp [0, 1] -> [0, 255] preserving Mertens exposure-fusion contrast cleanly
            cv::Mat clipped;
            cv::min(fusion_32f, 1.0f, clipped);
            cv::max(clipped, 0.0f, clipped);
            clipped.convertTo(final_bgr, CV_8UC3, 255.0);

            hdr_used = true;
            st.aeb_frames_used = static_cast<int>(bgr_list.size());
            st.executed_mode = hdr_degraded ? "HDR_AEB_DEGRADED" : "HDR_AEB";
            st.status = hdr_degraded ? CAM_RESULT_E_DEGRADED : CAM_RESULT_SUCCESS;
            if (!aeb_frames.empty()) {
                // Frame at index 2 (last) is the 0.0EV baseline frame
                nv12_to_save = &aeb_frames.back();
            }
            st.detail = hdr_degraded ? "AEB supplemented with ZSL frame" : "3-frame AEB Mertens HDR";
        } else {
            UMD_LOG(UMD_LOG_CAPTURE, "AEB burst unavailable (%s), degrading cleanly to ZSL",
                    CamResultToStr(aeb_res));
            hdr_degraded = true;
        }
    }

    // ZSL path (normal AUTO / explicit ZSL / fallback from HDR)
    if (!hdr_used) {
        if (!zsl_best) {
            st.status = CAM_RESULT_E_NOT_READY;
            st.executed_mode = "FAILED";
            st.detail = "No valid ZSL frame available";
            st.total_ms = static_cast<double>(SteadyNowUs() - t0) / 1000.0;
            return st;
        }
        const bool prefer_tele = (job.primary_camera == domain::CameraId::TELE) &&
                                 zsl_best->tele.HasValidPixels();
        const domain::FrameBuffer& primary =
            prefer_tele ? zsl_best->tele
                        : (zsl_best->wide.HasValidPixels() ? zsl_best->wide : zsl_best->tele);
        if (!Nv12ToBgrZeroCopy(primary, final_bgr)) {
            st.status = CAM_RESULT_E_FAILED;
            st.executed_mode = "FAILED";
            st.detail = "NV12->BGR conversion failed";
            st.total_ms = static_cast<double>(SteadyNowUs() - t0) / 1000.0;
            return st;
        }
        nv12_to_save = &primary;
        st.selected_seq = primary.seq;
        st.sync_delta_us = zsl_best->phase_delta_us;
        st.sharpness_score = zsl_sharp;
        st.executed_mode = hdr_degraded ? "ZSL_FALLBACK" : "ZSL";
        st.status = hdr_degraded ? CAM_RESULT_E_DEGRADED : CAM_RESULT_SUCCESS;
        st.detail = hdr_degraded ? "HDR unavailable; captured best ZSL frame" : "Zero-copy ZSL best frame";
    }

    // Apply CAM1 Tele inverse LSC when capturing from Tele Main Camera
    if (job.primary_camera == domain::CameraId::TELE &&
        job.tele_lsc && job.tele_lsc->IsActive() && !final_bgr.empty()) {
        (void)job.tele_lsc->ApplyBgr(final_bgr.data, final_bgr.cols, final_bgr.rows,
                                     static_cast<int>(final_bgr.step));
    }

    // Synergy with Sub-Plan B: high-quality ROI glare removal (Dichromatic + Telea inpaint)
    if (!job.glare_rois.empty() && !final_bgr.empty()) {
        if (CAM_SUCCEEDED(SpecularGlareRemover::ProcessPhotoBgr(final_bgr, job.glare_rois))) {
            st.glare_rois_applied = static_cast<int>(job.glare_rois.size());
        }
    }

    st.width = final_bgr.cols;
    st.height = final_bgr.rows;

    const std::string tag = hdr_used ? "hdr" : "zsl";
    st.jpeg_path = dir + "/photo_" + ts + "_" + tag + "_" + std::to_string(job.capture_id) + ".jpg";
    std::vector<uint8_t> jpg_bytes;
    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 92};
    if (!cv::imencode(".jpg", final_bgr, jpg_bytes, params) ||
        CAM_FAILED(adapters::outbound::YuvFileStorage::SaveBytes(jpg_bytes, st.jpeg_path))) {
        st.status = CAM_RESULT_E_IO;
        st.detail = "Failed to encode/save photo JPEG";
    }

    if (job.save_nv12 && nv12_to_save && nv12_to_save->HasValidPixels()) {
        st.nv12_path = dir + "/photo_" + ts + "_" + tag + "_" + std::to_string(job.capture_id) +
                       detail::PixelFormatFileExt(nv12_to_save->format);
        (void)adapters::outbound::YuvFileStorage::SaveFrameNv12(*nv12_to_save, st.nv12_path);
    }

    st.total_ms = static_cast<double>(SteadyNowUs() - t0) / 1000.0;
    UMD_LOG(UMD_LOG_CAPTURE,
            "Photo #%llu [%s -> %s] %dx%d status=%s aeb=%d glareRois=%d time=%.1fms -> %s",
            static_cast<unsigned long long>(st.capture_id),
            domain::PhotoModeToStr(st.requested_mode), st.executed_mode.c_str(),
            st.width, st.height, CamResultToStr(st.status),
            st.aeb_frames_used, st.glare_rois_applied, st.total_ms, st.jpeg_path.c_str());
    return st;
}

}  // namespace cam::application
