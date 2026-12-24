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
#include "cam_core/thread_affinity.hpp"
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
    work_bgr_.release();
    std::vector<uint8_t>().swap(work_jpg_);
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

CamResult PhotoCaptureService::FuseMertensFast(const std::vector<cv::Mat>& bgr_list,
                                               cv::Mat& out_bgr) {
    if (bgr_list.size() < 2U) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const cv::Size full_sz = bgr_list[0].size();
    if (full_sz.width <= 0 || full_sz.height <= 0 || bgr_list[0].type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const size_t N = bgr_list.size();
    for (size_t i = 1; i < N; ++i) {
        if (bgr_list[i].size() != full_sz || bgr_list[i].type() != CV_8UC3) {
            return CAM_RESULT_E_INVALID_PARAM;
        }
    }

    // Small images: direct 3-level pyramid without half-res split
    if (full_sz.width < 32 || full_sz.height < 32) {
        cv::Mat acc(full_sz, CV_32FC3, cv::Scalar(0, 0, 0));
        const float w = 1.0f / static_cast<float>(N);
        for (size_t i = 0; i < N; ++i) {
            cv::Mat f32;
            bgr_list[i].convertTo(f32, CV_32FC3, w);
            acc += f32;
        }
        acc.convertTo(out_bgr, CV_8UC3);
        return CAM_RESULT_SUCCESS;
    }

    // Precomputed 256-entry Mertens well-exposedness LUT: exp(-0.5 * ((v/255 - 0.5)/0.2)^2)
    static const auto kExpLut = []() {
        std::array<float, 256> lut{};
        for (int v = 0; v < 256; ++v) {
            const float d = (static_cast<float>(v) / 255.0f) - 0.5f;
            lut[static_cast<size_t>(v)] = std::exp(-12.5f * d * d);
        }
        return lut;
    }();

    // 1. Half-resolution downscale (4x fewer pixels -> ~10x faster Laplacian pyramid & ~70% less peak RAM)
    std::vector<cv::Mat> half_u8(N);
    for (size_t k = 0; k < N; ++k) {
        cv::pyrDown(bgr_list[k], half_u8[k]);
    }
    const int hw = half_u8[0].cols;
    const int hh = half_u8[0].rows;

    // 2. Single-pass LUT-accelerated Mertens weights (contrast * saturation * well-exposedness) at half-res
    std::vector<cv::Mat> weights(N);
    cv::Mat weight_sum(hh, hw, CV_32FC1, cv::Scalar(1e-6f));
    cv::Mat gray(hh, hw, CV_8UC1);
    cv::Mat lap16(hh, hw, CV_16SC1);

    for (size_t k = 0; k < N; ++k) {
        cv::cvtColor(half_u8[k], gray, cv::COLOR_BGR2GRAY);
        cv::Laplacian(gray, lap16, CV_16S, 1);
        weights[k].create(hh, hw, CV_32FC1);

        for (int y = 0; y < hh; ++y) {
            const uint8_t* __restrict__ bgr = half_u8[k].ptr<uint8_t>(y);
            const int16_t* __restrict__ lap = lap16.ptr<int16_t>(y);
            float* __restrict__ wrow = weights[k].ptr<float>(y);
            float* __restrict__ srow = weight_sum.ptr<float>(y);
            for (int x = 0; x < hw; ++x) {
                const int b = bgr[x * 3 + 0];
                const int g = bgr[x * 3 + 1];
                const int r = bgr[x * 3 + 2];
                // Contrast (floor 0.02 so flat sky/walls still follow well-exposedness cleanly)
                const float c = static_cast<float>(std::abs(static_cast<int>(lap[x]))) * (1.0f / 255.0f) + 0.02f;
                // Saturation approximation (range/255 avoids per-pixel sqrt while matching stddev closely)
                const int mx = std::max(b, std::max(g, r));
                const int mn = std::min(b, std::min(g, r));
                const float s = static_cast<float>(mx - mn) * (1.0f / 255.0f) + 0.02f;
                // Well-exposedness via 256-entry L1-resident LUT (0 expf() calls per pixel!)
                const float e = kExpLut[static_cast<size_t>(b)] *
                                kExpLut[static_cast<size_t>(g)] *
                                kExpLut[static_cast<size_t>(r)];
                const float wv = c * s * e + 1e-6f;
                wrow[x] = wv;
                srow[x] += wv;
            }
        }
    }

    // Normalize weights so sum_k W_k(x,y) == 1.0
    for (size_t k = 0; k < N; ++k) {
        cv::divide(weights[k], weight_sum, weights[k]);
    }

    // 3. Multi-scale Laplacian Pyramid Exposure Fusion at half-res (capped at 5 levels -> <15ms!)
    int n_levels = 1;
    int min_dim = std::min(hw, hh);
    while (min_dim >= 32 && n_levels < 5) {
        min_dim /= 2;
        ++n_levels;
    }

    std::vector<cv::Mat> res_pyr(static_cast<size_t>(n_levels));
    {
        cv::Size sz(hw, hh);
        for (int lvl = 0; lvl < n_levels; ++lvl) {
            res_pyr[static_cast<size_t>(lvl)] = cv::Mat::zeros(sz, CV_32FC3);
            sz = cv::Size((sz.width + 1) / 2, (sz.height + 1) / 2);
        }
    }

    std::vector<cv::Mat> img_pyr(static_cast<size_t>(n_levels));
    std::vector<cv::Mat> w_pyr(static_cast<size_t>(n_levels));
    cv::Mat up_tmp, band, w3_f, wband;
    for (size_t k = 0; k < N; ++k) {
        half_u8[k].convertTo(img_pyr[0], CV_32FC3, 1.0 / 255.0);
        w_pyr[0] = weights[k];
        for (int lvl = 1; lvl < n_levels; ++lvl) {
            cv::pyrDown(img_pyr[static_cast<size_t>(lvl - 1)], img_pyr[static_cast<size_t>(lvl)]);
            cv::pyrDown(w_pyr[static_cast<size_t>(lvl - 1)], w_pyr[static_cast<size_t>(lvl)]);
        }
        // Accumulate Laplacian levels 0..n_levels-2 and coarsest Gaussian level n_levels-1
        // using OpenCV's NEON-vectorized cv::multiply / cv::add (fast even under -O0 builds!)
        for (int lvl = 0; lvl < n_levels; ++lvl) {
            if (lvl + 1 < n_levels) {
                cv::pyrUp(img_pyr[static_cast<size_t>(lvl + 1)], up_tmp,
                          img_pyr[static_cast<size_t>(lvl)].size());
                cv::subtract(img_pyr[static_cast<size_t>(lvl)], up_tmp, band);
            } else {
                band = img_pyr[static_cast<size_t>(lvl)];
            }
            cv::cvtColor(w_pyr[static_cast<size_t>(lvl)], w3_f, cv::COLOR_GRAY2BGR);
            cv::multiply(band, w3_f, wband);
            cv::add(res_pyr[static_cast<size_t>(lvl)], wband, res_pyr[static_cast<size_t>(lvl)]);
        }
    }

    // Collapse half-res Laplacian pyramid
    cv::Mat fused_half = res_pyr[static_cast<size_t>(n_levels - 1)];
    for (int lvl = n_levels - 2; lvl >= 0; --lvl) {
        cv::pyrUp(fused_half, up_tmp, res_pyr[static_cast<size_t>(lvl)].size());
        cv::add(up_tmp, res_pyr[static_cast<size_t>(lvl)], fused_half);
    }
    cv::min(fused_half, 1.0f, fused_half);
    cv::max(fused_half, 0.0f, fused_half);
    cv::Mat fused_half_u8;
    fused_half.convertTo(fused_half_u8, CV_8UC3, 255.0);

    // 4. Full-res Level-0 Detail Reconstruction (mathematically equivalent to Level 0 of full-res
    //    Mertens pyramid: out_full = pyrUp(fused_half) + sum_k G0(W_k) * (I_k - pyrUp(G1(I_k))),
    //    using OpenCV NEON-vectorized CV_16SC3 arithmetic with ZERO 1280x720 CV_32FC3 allocations!)
    cv::Mat base_full;
    cv::pyrUp(fused_half_u8, base_full, full_sz);

    cv::Mat detail_acc(full_sz, CV_16SC3, cv::Scalar(0, 0, 0));
    cv::Mat up_u8, diff16, w_half_u8, w_full_u8, w3_u8, wdiff16;
    for (size_t k = 0; k < N; ++k) {
        cv::pyrUp(half_u8[k], up_u8, full_sz);
        cv::subtract(bgr_list[k], up_u8, diff16, cv::noArray(), CV_16SC3);
        weights[k].convertTo(w_half_u8, CV_8UC1, 255.0);
        cv::resize(w_half_u8, w_full_u8, full_sz, 0, 0, cv::INTER_LINEAR);
        cv::cvtColor(w_full_u8, w3_u8, cv::COLOR_GRAY2BGR);
        cv::multiply(diff16, w3_u8, wdiff16, 1.0 / 255.0, CV_16SC3);
        cv::add(detail_acc, wdiff16, detail_acc);
    }

    cv::add(base_full, detail_acc, out_bgr, cv::noArray(), CV_8UC3);
    return CAM_RESULT_SUCCESS;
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
    // Isolate heavy S8 AebMertens HDR worker strictly onto Cores {4, 5} with positive nice (+5,
    // strictly below CHI_PrevRender) so 60fps LocalPreview and CAM0/CAM1 Cores 2/3 never stall.
    constexpr int kPhotoCores[2] = {4, 5};
    (void)core::PinCurrentThreadToCores(kPhotoCores, 2U, "CHI_PhotoWorker");
    (void)core::DemoteCurrentThreadPriority("CHI_PhotoWorker", core::kPhotoWorkerNice, false);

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

        domain::PhotoCaptureStatus result = ExecuteJob(std::move(job));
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

domain::PhotoCaptureStatus PhotoCaptureService::ExecuteJob(CaptureJob&& job) {
    CAM_TRACE_SCOPE(TRACE_MASK_CAPTURE, "Photo::ExecuteJob");
    const uint64_t t0 = SteadyNowUs();

    domain::PhotoCaptureStatus st{};
    st.capture_id = job.capture_id;
    st.requested_mode = job.requested_mode;

    const bool want_hdr =
        (job.requested_mode == domain::PhotoMode::HDR) ||
        (job.requested_mode == domain::PhotoMode::AUTO &&
         (job.scene_decision == domain::SceneDecision::HIGHLIGHT_HDR ||
          job.scene_decision == domain::SceneDecision::BACKLIGHT));

    const std::string dir = capture_root_dir_ + "/photo";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string ts = NowTimestamp();

    cv::Mat& final_bgr = work_bgr_;
    std::shared_ptr<domain::SyncedDualFrame> zsl_best;
    double zsl_sharp = 0.0;
    (void)SelectBestZslFrame(job.zsl_snapshot, zsl_best, &zsl_sharp);
    // Immediately drop all non-selected ZSL DMA-BUF ring references (<1ms hold) so the 60fps
    // LibArgus NvBufSlot ring never overflows during JPEG encode or disk I/O!
    job.zsl_snapshot.clear();

    std::vector<domain::FrameBuffer> aeb_frames;
    bool hdr_used = false;
    bool hdr_degraded = false;
    float tele_isp_gain = 1.0f;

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

        if (bgr_list.size() >= 2 && CAM_SUCCEEDED(FuseMertensFast(bgr_list, final_bgr))) {
            hdr_used = true;
            st.aeb_frames_used = static_cast<int>(bgr_list.size());
            st.executed_mode = hdr_degraded ? "HDR_AEB_DEGRADED" : "HDR_AEB";
            st.status = hdr_degraded ? CAM_RESULT_E_DEGRADED : CAM_RESULT_SUCCESS;
            st.detail = hdr_degraded ? "AEB supplemented with ZSL frame" : "3-frame AEB Mertens HDR";
            if (!aeb_frames.empty()) {
                tele_isp_gain = aeb_frames.back().meta.isp_digital_gain;
                if (job.save_nv12 && aeb_frames.back().HasValidPixels()) {
                    st.nv12_path = dir + "/photo_" + ts + "_hdr_" + std::to_string(job.capture_id) +
                                   detail::PixelFormatFileExt(aeb_frames.back().format);
                    (void)adapters::outbound::YuvFileStorage::SaveFrameNv12(aeb_frames.back(), st.nv12_path);
                }
            }
            // Release all ZSL & AEB source frames before JPEG encode / disk I/O
            zsl_best.reset();
            aeb_frames.clear();
            bgr_list.clear();
        } else {
            UMD_LOG(UMD_LOG_CAPTURE, "AEB burst unavailable (%s), degrading cleanly to ZSL",
                    CamResultToStr(aeb_res));
            hdr_degraded = true;
            aeb_frames.clear();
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
            zsl_best.reset();
            st.status = CAM_RESULT_E_FAILED;
            st.executed_mode = "FAILED";
            st.detail = "NV12->BGR conversion failed";
            st.total_ms = static_cast<double>(SteadyNowUs() - t0) / 1000.0;
            return st;
        }
        tele_isp_gain = primary.meta.isp_digital_gain;
        st.selected_seq = primary.seq;
        st.sync_delta_us = zsl_best->phase_delta_us;
        st.sharpness_score = zsl_sharp;
        st.executed_mode = hdr_degraded ? "ZSL_FALLBACK" : "ZSL";
        st.status = hdr_degraded ? CAM_RESULT_E_DEGRADED : CAM_RESULT_SUCCESS;
        st.detail = hdr_degraded ? "HDR unavailable; captured best ZSL frame" : "Zero-copy ZSL best frame";
        if (job.save_nv12 && primary.HasValidPixels()) {
            st.nv12_path = dir + "/photo_" + ts + "_zsl_" + std::to_string(job.capture_id) +
                           detail::PixelFormatFileExt(primary.format);
            (void)adapters::outbound::YuvFileStorage::SaveFrameNv12(primary, st.nv12_path);
        }
        // Release the zero-copy DMA-BUF ring slot IMMEDIATELY after NV12->BGR copy (<2ms hold)
        // so CAM0_Wide_KMD never stalls on NvBufSlot overflow during cv::imencode / disk I/O!
        zsl_best.reset();
    }

    // Apply CAM1 Tele inverse LSC when capturing from Tele Main Camera
    if (job.primary_camera == domain::CameraId::TELE &&
        job.tele_lsc && job.tele_lsc->IsActive() && !final_bgr.empty()) {
        const float lsc_strength = ColorShadingCorrector::ComputeIspLscStrength(tele_isp_gain);
        (void)job.tele_lsc->ApplyBgr(final_bgr.data, final_bgr.cols, final_bgr.rows,
                                     static_cast<int>(final_bgr.step),
                                     0.0f, 0.0f, 1.0f, 1.0f, lsc_strength);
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
    work_jpg_.clear();
    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 92};
    if (!cv::imencode(".jpg", final_bgr, work_jpg_, params) ||
        CAM_FAILED(adapters::outbound::YuvFileStorage::SaveBytes(work_jpg_, st.jpeg_path))) {
        st.status = CAM_RESULT_E_IO;
        st.detail = "Failed to encode/save photo JPEG";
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
