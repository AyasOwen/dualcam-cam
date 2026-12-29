#include "cam_chi/photo_capture_service.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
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
    // Pre-reserve demand-paged VA ranges for 720p ZSL/AEB/Mertens scratch BEFORE spawning the
    // nice +5 CHI_PhotoWorker thread (0 physical RAM / 0 PSS until touched). Keeping VA mapped
    // across captures and reclaiming physical pages exclusively via MADV_DONTNEED (mmap_read_lock)
    // eliminates mm->mmap_lock write-lock priority inversion against 60fps CAM0_Wide_KMD.
    {
        std::lock_guard<std::mutex> lock(job_mtx_);
        constexpr size_t kReserveBgrBytes = ((1280U * 720U * 3U) + 63U) & ~static_cast<size_t>(63U);
        constexpr size_t kReserveAebBytes = 3U * kReserveBgrBytes;
        constexpr size_t kReserveMertensBytes = 15U * 1024U * 1024U;
        constexpr size_t kReserveJpgBytes = 768U * 1024U;
        (void)work_bgr_slab_.Reserve(kReserveBgrBytes);
        (void)work_aeb_slab_.Reserve(kReserveAebBytes);
        (void)work_mertens_.slab.Reserve(kReserveMertensBytes);
        if (work_jpg_.capacity() < kReserveJpgBytes) {
            work_jpg_.reserve(kReserveJpgBytes);
        }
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
    work_bgr_slab_.Release();
    work_aeb_slab_.Release();
    std::vector<uint8_t>().swap(work_jpg_);
    work_mertens_.Release();
    {
        std::lock_guard<std::mutex> lock(zsl_mtx_);
        while (!zsl_ring_.empty()) {
            zsl_ring_.pop_front();
            if (frame_holder_diag_) {
                frame_holder_diag_->ReleaseByTag("ZslRing");
            }
        }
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
    if (frame_holder_diag_) {
        frame_holder_diag_->AcquireByTag("ZslRing");
    }
    while (zsl_ring_.size() > kZslHistoryDepth) {
        zsl_ring_.pop_front();
        if (frame_holder_diag_) {
            frame_holder_diag_->ReleaseByTag("ZslRing");
        }
    }
}

void PhotoCaptureService::ClearZsl() {
    std::lock_guard<std::mutex> lock(zsl_mtx_);
    while (!zsl_ring_.empty()) {
        zsl_ring_.pop_front();
        if (frame_holder_diag_) {
            frame_holder_diag_->ReleaseByTag("ZslRing");
        }
    }
}

void PhotoCaptureService::ReleaseIdleScratch() noexcept {
    std::lock_guard<std::mutex> lock(job_mtx_);
    if (job_in_progress_ || has_pending_job_) {
        return;
    }
    // Keep pre-reserved VA ranges mapped and evict only physical pages via MADV_DONTNEED
    // (mmap_read_lock only); unmapping VA here forces nice +5 CHI_PhotoWorker to re-mmap on the
    // next capture, causing mm->mmap_lock write-lock priority inversion against CAM0_Wide_KMD!
    ReclaimTransientPagesAfterJob();
}

void PhotoCaptureService::ReclaimTransientPagesAfterJob() noexcept {
    (void)work_aeb_slab_.DontNeed();
    work_mertens_.DontNeed();
    (void)work_bgr_slab_.DontNeed();
    work_jpg_.clear();
}

size_t PhotoCaptureService::GetScratchCapacityBytes() const noexcept {
    std::lock_guard<std::mutex> lock(job_mtx_);
    return work_jpg_.capacity() +
           work_bgr_slab_.capacity() +
           work_aeb_slab_.capacity() +
           work_mertens_.slab.capacity();
}

size_t PhotoCaptureService::GetResidentScratchBytes() const noexcept {
    std::lock_guard<std::mutex> lock(job_mtx_);
    return work_jpg_.capacity() +
           work_bgr_slab_.resident_bytes() +
           work_aeb_slab_.resident_bytes() +
           work_mertens_.slab.resident_bytes();
}

size_t PhotoCaptureService::GetResidentSlabBytes() const noexcept {
    std::lock_guard<std::mutex> lock(job_mtx_);
    return work_bgr_slab_.resident_bytes() +
           work_aeb_slab_.resident_bytes() +
           work_mertens_.slab.resident_bytes();
}

CamResult PhotoCaptureService::FuseMertensFast(const std::vector<cv::Mat>& bgr_list,
                                               cv::Mat& out_bgr) {
    MertensScratch local_scratch;
    return FuseMertensFastWithScratch(bgr_list, out_bgr, local_scratch);
}

CamResult PhotoCaptureService::FuseMertensFastWithScratch(const std::vector<cv::Mat>& bgr_list,
                                                          cv::Mat& out_bgr,
                                                          MertensScratch& scratch) {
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

    // Small images: direct average without half-res split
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

    const int hw = std::max(1, (full_sz.width + 1) / 2);
    const int hh = std::max(1, (full_sz.height + 1) / 2);
    const cv::Size half_sz(hw, hh);

    int n_levels = 1;
    int min_dim = std::min(hw, hh);
    while (min_dim >= 32 && n_levels < 5) {
        min_dim /= 2;
        ++n_levels;
    }
    std::array<cv::Size, 5> lvl_sz{};
    {
        cv::Size sz = half_sz;
        for (int lvl = 0; lvl < n_levels; ++lvl) {
            lvl_sz[static_cast<size_t>(lvl)] = sz;
            sz = cv::Size((sz.width + 1) / 2, (sz.height + 1) / 2);
        }
    }

    // Single contiguous 64B-aligned anonymous-mmap slab with disjoint Stage 2 / Stage 3 overlay:
    // - Persistent across Stage 1..4: half_u8[N] + w_half_u8[N] (~2.64 MiB @ 1280x720x3)
    // - Overlay region: Stage 2 (weights[N], weight_sum, gray, lap16: ~4.17 MiB) shares backing
    //   storage with Stage 3 (res_pyr, img_buf_a/b, up_buf, cur_w_buf, w_buf_a/b: ~10.76 MiB),
    //   and fused_half_u8 aliases img_buf_a after pyramid collapse (~13.4 MiB vs 17.2 MiB!).
    auto align64 = [](size_t n) noexcept -> size_t { return (n + 63U) & ~static_cast<size_t>(63U); };
    const size_t px_half = static_cast<size_t>(hw) * static_cast<size_t>(hh);
    const size_t px_lvl1 = (n_levels > 1)
                               ? (static_cast<size_t>(lvl_sz[1].width) * static_cast<size_t>(lvl_sz[1].height))
                               : 0U;
    const size_t persist_bytes =
        N * align64(px_half * 3U) +  // half_u8[N]
        N * align64(px_half);        // w_half_u8[N]
    const size_t stage2_bytes =
        N * align64(px_half * sizeof(float)) +  // weights[N]
        align64(px_half * sizeof(float)) +      // weight_sum
        align64(px_half) +                      // gray
        align64(px_half * sizeof(int16_t));     // lap16
    size_t stage3_bytes = 0U;
    for (int lvl = 0; lvl < n_levels; ++lvl) {
        const size_t px = static_cast<size_t>(lvl_sz[static_cast<size_t>(lvl)].width) *
                          static_cast<size_t>(lvl_sz[static_cast<size_t>(lvl)].height);
        stage3_bytes += align64(px * 3U * sizeof(float));        // res_pyr[lvl]
    }
    stage3_bytes += align64(px_half * 3U * sizeof(float));       // img_buf_a (aliases fused_half_u8)
    stage3_bytes += align64(px_lvl1 * 3U * sizeof(float));       // img_buf_b
    stage3_bytes += align64(px_half * 3U * sizeof(float));       // up_buf
    stage3_bytes += align64(px_half * sizeof(float));            // cur_w_buf
    stage3_bytes += align64(px_lvl1 * sizeof(float));            // w_buf_a
    stage3_bytes += align64(px_lvl1 * sizeof(float));            // w_buf_b

    const size_t slab_bytes = 64U + persist_bytes + std::max(stage2_bytes, stage3_bytes);
    const size_t req_bytes = std::max(scratch.slab.size(), slab_bytes);
    if (!scratch.slab.resize(req_bytes) || scratch.slab.data() == nullptr) {
        return CAM_RESULT_E_FAILED;
    }
    uintptr_t raw_base = reinterpret_cast<uintptr_t>(scratch.slab.data());
    uint8_t* cursor = reinterpret_cast<uint8_t*>((raw_base + 63U) & ~static_cast<uintptr_t>(63U));
    auto alloc_from = [&](uint8_t*& cur, size_t bytes) noexcept -> uint8_t* {
        uint8_t* p = cur;
        cur += align64(bytes);
        return p;
    };

    std::vector<cv::Mat> half_u8(N);
    std::vector<cv::Mat> w_half_u8(N);
    for (size_t k = 0; k < N; ++k) {
        half_u8[k] = cv::Mat(half_sz, CV_8UC3, alloc_from(cursor, px_half * 3U));
    }
    for (size_t k = 0; k < N; ++k) {
        w_half_u8[k] = cv::Mat(half_sz, CV_8UC1, alloc_from(cursor, px_half));
    }
    uint8_t* const overlay_base = cursor;

    // 1. Half-resolution box downscale (INTER_AREA: exact 2x2 average, ~3x faster than 5x5 pyrDown)
    for (size_t k = 0; k < N; ++k) {
        cv::resize(bgr_list[k], half_u8[k], half_sz, 0.0, 0.0, cv::INTER_AREA);
    }

    // 2. Single-pass LUT-accelerated Mertens weights (Stage 2 overlay region)
    {
        uint8_t* s2_cur = overlay_base;
        std::vector<cv::Mat> weights(N);
        for (size_t k = 0; k < N; ++k) {
            weights[k] = cv::Mat(half_sz, CV_32FC1, alloc_from(s2_cur, px_half * sizeof(float)));
        }
        cv::Mat weight_sum(half_sz, CV_32FC1, alloc_from(s2_cur, px_half * sizeof(float)));
        cv::Mat gray(half_sz, CV_8UC1, alloc_from(s2_cur, px_half));
        cv::Mat lap16(half_sz, CV_16SC1, alloc_from(s2_cur, px_half * sizeof(int16_t)));

        weight_sum.setTo(cv::Scalar(1e-6f));
        for (size_t k = 0; k < N; ++k) {
            cv::cvtColor(half_u8[k], gray, cv::COLOR_BGR2GRAY);
            cv::Laplacian(gray, lap16, CV_16S, 1);

            for (int y = 0; y < hh; ++y) {
                const uint8_t* __restrict__ bgr = half_u8[k].ptr<uint8_t>(y);
                const int16_t* __restrict__ lap = lap16.ptr<int16_t>(y);
                float* __restrict__ wrow = weights[k].ptr<float>(y);
                float* __restrict__ srow = weight_sum.ptr<float>(y);
                for (int x = 0; x < hw; ++x) {
                    const int b = bgr[x * 3 + 0];
                    const int g = bgr[x * 3 + 1];
                    const int r = bgr[x * 3 + 2];
                    const float c = static_cast<float>(std::abs(static_cast<int>(lap[x]))) * (1.0f / 255.0f) + 0.02f;
                    const int mx = std::max(b, std::max(g, r));
                    const int mn = std::min(b, std::min(g, r));
                    const float s = static_cast<float>(mx - mn) * (1.0f / 255.0f) + 0.02f;
                    const float e = kExpLut[static_cast<size_t>(b)] *
                                    kExpLut[static_cast<size_t>(g)] *
                                    kExpLut[static_cast<size_t>(r)];
                    const float wv = c * s * e + 1e-6f;
                    wrow[x] = wv;
                    srow[x] += wv;
                }
            }
        }

        // Normalize weights into compact 8-bit w_half_u8[k] (shared by Stage 3 & Stage 4)
        for (int y = 0; y < hh; ++y) {
            const float* __restrict__ srow = weight_sum.ptr<float>(y);
            for (size_t k = 0; k < N; ++k) {
                const float* __restrict__ wrow = weights[k].ptr<float>(y);
                uint8_t* __restrict__ w8row = w_half_u8[k].ptr<uint8_t>(y);
                for (int x = 0; x < hw; ++x) {
                    const float wn = wrow[x] / srow[x];
                    const int wi = static_cast<int>(wn * 255.0f + 0.5f);
                    w8row[x] = static_cast<uint8_t>(wi < 0 ? 0 : (wi > 255 ? 255 : wi));
                }
            }
        }
    }

    // 3. Multi-scale Laplacian Pyramid Exposure Fusion at half-res (Stage 3 overlay, 0 heap allocs!)
    uint8_t* s3_cur = overlay_base;
    std::array<cv::Mat, 5> res_pyr{};
    for (int lvl = 0; lvl < n_levels; ++lvl) {
        const cv::Size sz = lvl_sz[static_cast<size_t>(lvl)];
        const size_t px = static_cast<size_t>(sz.width) * static_cast<size_t>(sz.height);
        res_pyr[static_cast<size_t>(lvl)] = cv::Mat(sz, CV_32FC3, alloc_from(s3_cur, px * 3U * sizeof(float)));
        res_pyr[static_cast<size_t>(lvl)].setTo(cv::Scalar(0.0f, 0.0f, 0.0f));
    }
    uint8_t* const img_buf_a = alloc_from(s3_cur, px_half * 3U * sizeof(float));
    uint8_t* const img_buf_b = alloc_from(s3_cur, px_lvl1 * 3U * sizeof(float));
    uint8_t* const up_buf = alloc_from(s3_cur, px_half * 3U * sizeof(float));
    uint8_t* const cur_w_buf = alloc_from(s3_cur, px_half * sizeof(float));
    uint8_t* const w_buf_a = alloc_from(s3_cur, px_lvl1 * sizeof(float));
    uint8_t* const w_buf_b = alloc_from(s3_cur, px_lvl1 * sizeof(float));

    for (size_t k = 0; k < N; ++k) {
        cv::Mat cur_img(lvl_sz[0], CV_32FC3, img_buf_a);
        half_u8[k].convertTo(cur_img, CV_32FC3, 1.0 / 255.0);
        cv::Mat cur_w(lvl_sz[0], CV_32FC1, cur_w_buf);
        w_half_u8[k].convertTo(cur_w, CV_32FC1, 1.0 / 255.0);
        uint8_t* nxt_img_ptr = img_buf_b;
        uint8_t* alt_img_ptr = img_buf_a;
        uint8_t* nxt_w_ptr = w_buf_a;
        uint8_t* alt_w_ptr = w_buf_b;

        for (int lvl = 0; lvl < n_levels; ++lvl) {
            const cv::Size csz = lvl_sz[static_cast<size_t>(lvl)];
            cv::Mat& dst_res = res_pyr[static_cast<size_t>(lvl)];
            if (lvl + 1 < n_levels) {
                const cv::Size nsz = lvl_sz[static_cast<size_t>(lvl + 1)];
                cv::Mat nxt_img(nsz, CV_32FC3, nxt_img_ptr);
                cv::pyrDown(cur_img, nxt_img, nsz);
                cv::Mat up_img(csz, CV_32FC3, up_buf);
                cv::pyrUp(nxt_img, up_img, csz);

                for (int y = 0; y < csz.height; ++y) {
                    const float* __restrict__ cp = cur_img.ptr<float>(y);
                    const float* __restrict__ up = up_img.ptr<float>(y);
                    const float* __restrict__ wp = cur_w.ptr<float>(y);
                    float* __restrict__ rp = dst_res.ptr<float>(y);
                    for (int x = 0; x < csz.width; ++x) {
                        const float wv = wp[x];
                        const int x3 = x * 3;
                        rp[x3 + 0] += (cp[x3 + 0] - up[x3 + 0]) * wv;
                        rp[x3 + 1] += (cp[x3 + 1] - up[x3 + 1]) * wv;
                        rp[x3 + 2] += (cp[x3 + 2] - up[x3 + 2]) * wv;
                    }
                }

                cv::Mat nxt_w(nsz, CV_32FC1, nxt_w_ptr);
                cv::pyrDown(cur_w, nxt_w, nsz);
                cur_img = nxt_img;
                cur_w = nxt_w;
                std::swap(nxt_img_ptr, alt_img_ptr);
                std::swap(nxt_w_ptr, alt_w_ptr);
            } else {
                for (int y = 0; y < csz.height; ++y) {
                    const float* __restrict__ cp = cur_img.ptr<float>(y);
                    const float* __restrict__ wp = cur_w.ptr<float>(y);
                    float* __restrict__ rp = dst_res.ptr<float>(y);
                    for (int x = 0; x < csz.width; ++x) {
                        const float wv = wp[x];
                        const int x3 = x * 3;
                        rp[x3 + 0] += cp[x3 + 0] * wv;
                        rp[x3 + 1] += cp[x3 + 1] * wv;
                        rp[x3 + 2] += cp[x3 + 2] * wv;
                    }
                }
            }
        }
    }

    // Collapse half-res Laplacian pyramid in-place into res_pyr[0], then write fused_half_u8 into dead img_buf_a
    for (int lvl = n_levels - 2; lvl >= 0; --lvl) {
        const cv::Size csz = lvl_sz[static_cast<size_t>(lvl)];
        cv::Mat up_img(csz, CV_32FC3, up_buf);
        cv::pyrUp(res_pyr[static_cast<size_t>(lvl + 1)], up_img, csz);
        cv::add(up_img, res_pyr[static_cast<size_t>(lvl)], res_pyr[static_cast<size_t>(lvl)]);
    }
    cv::Mat fused_half_u8(half_sz, CV_8UC3, img_buf_a);
    for (int y = 0; y < hh; ++y) {
        const float* __restrict__ src = res_pyr[0].ptr<float>(y);
        uint8_t* __restrict__ dst = fused_half_u8.ptr<uint8_t>(y);
        const int n3 = hw * 3;
        for (int i = 0; i < n3; ++i) {
            const float v = src[i];
            const int iv = (v <= 0.0f) ? 0 : ((v >= 1.0f) ? 255 : static_cast<int>(v * 255.0f + 0.5f));
            dst[i] = static_cast<uint8_t>(iv);
        }
    }

    // 4. Zero-Allocation Full-Res Level-0 Detail Reconstruction:
    //    out = INTER_LINEAR(fused_half) + sum_k W_k * (I_k - INTER_LINEAR(half_u8[k]))
    //    Replaces 25.8MB of full-res CV_16SC3/CV_8UC3 intermediates with a single cache-hot pass!
    out_bgr.create(full_sz, CV_8UC3);
    cv::resize(fused_half_u8, out_bgr, full_sz, 0.0, 0.0, cv::INTER_LINEAR);

    std::vector<const uint8_t*> bgr_r(N);
    std::vector<const uint8_t*> h0_r(N);
    std::vector<const uint8_t*> h1_r(N);
    std::vector<const uint8_t*> w_r(N);

    for (int y = 0; y < full_sz.height; ++y) {
        const int hy0 = std::min(hh - 1, y >> 1);
        const int hy1 = (y & 1) ? std::min(hh - 1, hy0 + 1) : std::max(0, hy0 - 1);
        uint8_t* __restrict__ out_row = out_bgr.ptr<uint8_t>(y);
        for (size_t k = 0; k < N; ++k) {
            bgr_r[k] = bgr_list[k].ptr<uint8_t>(y);
            h0_r[k] = half_u8[k].ptr<uint8_t>(hy0);
            h1_r[k] = half_u8[k].ptr<uint8_t>(hy1);
            w_r[k] = w_half_u8[k].ptr<uint8_t>(hy0);
        }
        for (int x = 0; x < full_sz.width; ++x) {
            const int hx0 = std::min(hw - 1, x >> 1);
            const int hx1 = (x & 1) ? std::min(hw - 1, hx0 + 1) : std::max(0, hx0 - 1);
            const int i0 = hx0 * 3;
            const int i1 = hx1 * 3;
            const int x3 = x * 3;
            int acc0 = 0;
            int acc1 = 0;
            int acc2 = 0;
            for (size_t k = 0; k < N; ++k) {
                const int wk = static_cast<int>(w_r[k][hx0]);
                const uint8_t* __restrict__ r0 = h0_r[k];
                const uint8_t* __restrict__ r1 = h1_r[k];
                const uint8_t* __restrict__ br = bgr_r[k];
                const int lp0 = (9 * r0[i0 + 0] + 3 * r0[i1 + 0] + 3 * r1[i0 + 0] + r1[i1 + 0] + 8) >> 4;
                const int lp1 = (9 * r0[i0 + 1] + 3 * r0[i1 + 1] + 3 * r1[i0 + 1] + r1[i1 + 1] + 8) >> 4;
                const int lp2 = (9 * r0[i0 + 2] + 3 * r0[i1 + 2] + 3 * r1[i0 + 2] + r1[i1 + 2] + 8) >> 4;
                acc0 += wk * (static_cast<int>(br[x3 + 0]) - lp0);
                acc1 += wk * (static_cast<int>(br[x3 + 1]) - lp1);
                acc2 += wk * (static_cast<int>(br[x3 + 2]) - lp2);
            }
            out_row[x3 + 0] = static_cast<uint8_t>(detail::ClampByte(static_cast<int>(out_row[x3 + 0]) + ((acc0 + 128) >> 8)));
            out_row[x3 + 1] = static_cast<uint8_t>(detail::ClampByte(static_cast<int>(out_row[x3 + 1]) + ((acc1 + 128) >> 8)));
            out_row[x3 + 2] = static_cast<uint8_t>(detail::ClampByte(static_cast<int>(out_row[x3 + 2]) + ((acc2 + 128) >> 8)));
        }
    }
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

    const bool diag_on = core::IsBufqDiagLogEnabled();
    const uint64_t wait_t0 = diag_on ? SteadyNowUs() : 0ULL;
    std::unique_lock<std::mutex> lock(job_mtx_);
    const bool finished = done_cv_.wait_for(lock, std::chrono::milliseconds(3000), [this, cap_id]() {
        return (!has_pending_job_ && !job_in_progress_ && last_status_.capture_id == cap_id) ||
               !running_.load(std::memory_order_relaxed);
    });
    out_status = last_status_;
    if (!finished) {
        lock.unlock();
        if (diag_on) {
            const uint64_t waited_us = SteadyNowUs() - wait_t0;
            if (frame_holder_diag_) {
                frame_holder_diag_->LogLockTimeout(
                    "PhotoCapture", "PhotoCapture::done_cv", 3000U, waited_us,
                    "CHI_PhotoWorker", "CV_WAIT_TIMEOUT");
            } else {
                UMD_LOG(UMD_LOG_BUFQ_DIAG,
                        "[BUFQ_LOCK_TIMEOUT] pool=ZslRing node=PhotoCapture lock=PhotoCapture::done_cv owner=CHI_PhotoWorker timeout_ms=3000 waited_us=%llu reason=CV_WAIT_TIMEOUT",
                        static_cast<unsigned long long>(waited_us));
            }
        }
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
            const bool woke = job_cv_.wait_for(lock, std::chrono::milliseconds(3000), [this]() {
                return has_pending_job_ || !running_.load(std::memory_order_relaxed);
            });
            if (!running_.load(std::memory_order_relaxed)) break;
            if (!woke && !has_pending_job_ && !job_in_progress_) {
                // Re-assert physical page eviction via MADV_DONTNEED (mmap_read_lock only) while
                // keeping VA mappings warm until Stop() so next capture never re-mmaps on nice +5.
                ReclaimTransientPagesAfterJob();
                continue;
            }
            if (!has_pending_job_) continue;
            job = std::move(pending_job_);
            has_pending_job_ = false;
            job_in_progress_ = true;
        }

        domain::PhotoCaptureStatus result = ExecuteJob(std::move(job));
        // Scratch buffers (work_bgr_, work_jpg_, work_aeb_bgr_, work_mertens_) are reused across
        // captures and released cleanly in Stop(); avoiding runtime malloc_trim() eliminates
        // mm->mmap_lock write-lock priority inversion against 60fps CAM0_Wide_KMD under CPU storm.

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

    // Guaranteed RAII physical-page reclaim after final_bgr is destroyed (reverse decl order):
    // drops 100% of AEB/Mertens/BGR physical pages via MADV_DONTNEED (mmap_read_lock only)
    // immediately after photo completion so S8 transient PSS drops by ~30MB without waiting 3s!
    struct ScratchReclaimGuard {
        PhotoCaptureService* self;
        ~ScratchReclaimGuard() {
            self->ReclaimTransientPagesAfterJob();
        }
    } reclaim_guard{this};

    auto align64 = [](size_t n) noexcept -> size_t { return (n + 63U) & ~static_cast<size_t>(63U); };
    cv::Mat final_bgr;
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

        int aeb_w = 0;
        int aeb_h = 0;
        for (const auto& fb : aeb_frames) {
            if (fb.HasValidPixels() && fb.width > 0 && fb.height > 0) {
                aeb_w = fb.width;
                aeb_h = fb.height;
                break;
            }
        }
        const size_t max_slots = std::max<size_t>(3U, aeb_frames.size());
        const size_t slot_stride = (aeb_w > 0 && aeb_h > 0)
                                       ? align64(static_cast<size_t>(aeb_w) * static_cast<size_t>(aeb_h) * 3U)
                                       : 0U;
        const bool slab_ready =
            (slot_stride > 0U) &&
            work_aeb_slab_.resize(max_slots * slot_stride) &&
            (work_aeb_slab_.data() != nullptr);

        std::vector<cv::Mat> bgr_slots;
        bgr_slots.reserve(max_slots);
        for (const auto& fb : aeb_frames) {
            cv::Mat slot_mat;
            if (slab_ready && fb.width == aeb_w && fb.height == aeb_h && bgr_slots.size() < max_slots) {
                slot_mat = cv::Mat(aeb_h, aeb_w, CV_8UC3,
                                   work_aeb_slab_.data() + bgr_slots.size() * slot_stride);
            }
            if (Nv12ToBgrZeroCopy(fb, slot_mat)) {
                bgr_slots.push_back(std::move(slot_mat));
            }
        }
        if (!aeb_frames.empty()) {
            tele_isp_gain = aeb_frames.back().meta.isp_digital_gain;
            if (job.save_nv12 && aeb_frames.back().HasValidPixels()) {
                st.nv12_path = dir + "/photo_" + ts + "_hdr_" + std::to_string(job.capture_id) +
                               detail::PixelFormatFileExt(aeb_frames.back().format);
                (void)adapters::outbound::YuvFileStorage::SaveFrameNv12(aeb_frames.back(), st.nv12_path);
            }
        }
        // Return all StillStream DMA-BUF ring slots BEFORE Mertens fusion (<2ms hold!)
        aeb_frames.clear();

        // Graceful fallback: if StillStream missed a frame, fill from ZSL preview ring!
        if (!bgr_slots.empty() && bgr_slots.size() < 3U && zsl_best) {
            const domain::FrameBuffer& zp =
                zsl_best->wide.HasValidPixels() ? zsl_best->wide : zsl_best->tele;
            cv::Mat dst_slot;
            if (slab_ready && zp.width == aeb_w && zp.height == aeb_h && bgr_slots.size() < max_slots) {
                dst_slot = cv::Mat(aeb_h, aeb_w, CV_8UC3,
                                   work_aeb_slab_.data() + bgr_slots.size() * slot_stride);
            }
            if (Nv12ToBgrZeroCopy(zp, dst_slot)) {
                if (dst_slot.size() != bgr_slots[0].size()) {
                    cv::Mat resized;
                    cv::resize(dst_slot, resized, bgr_slots[0].size(), 0, 0, cv::INTER_CUBIC);
                    dst_slot = std::move(resized);
                }
                bgr_slots.push_back(std::move(dst_slot));
                hdr_degraded = true;
                UMD_LOG(UMD_LOG_CAPTURE,
                        "AEB partial (%zu/3, %s): supplemented with ZSL preview frame for Mertens HDR",
                        bgr_slots.size() - 1U, CamResultToStr(aeb_res));
            }
        }

        if (bgr_slots.size() >= 2U) {
            // Drop ZSL preview DMA-BUF reference BEFORE heavy Mertens fusion & JPEG encode!
            zsl_best.reset();
            const size_t out_bytes = align64(static_cast<size_t>(bgr_slots[0].cols) *
                                             static_cast<size_t>(bgr_slots[0].rows) * 3U);
            if (work_bgr_slab_.resize(out_bytes) && work_bgr_slab_.data() != nullptr) {
                final_bgr = cv::Mat(bgr_slots[0].rows, bgr_slots[0].cols, CV_8UC3, work_bgr_slab_.data());
            }
            if (CAM_SUCCEEDED(FuseMertensFastWithScratch(bgr_slots, final_bgr, work_mertens_))) {
                hdr_used = true;
                st.aeb_frames_used = static_cast<int>(bgr_slots.size());
                st.executed_mode = hdr_degraded ? "HDR_AEB_DEGRADED" : "HDR_AEB";
                st.status = hdr_degraded ? CAM_RESULT_E_DEGRADED : CAM_RESULT_SUCCESS;
                st.detail = hdr_degraded ? "AEB supplemented with ZSL frame" : "3-frame AEB Mertens HDR";
            } else {
                // Fallback to the 0EV AEB frame already converted in bgr_slots without holding zsl_best
                bgr_slots.back().copyTo(final_bgr);
                hdr_used = true;
                hdr_degraded = true;
                st.executed_mode = "ZSL_FALLBACK";
                st.status = CAM_RESULT_E_DEGRADED;
                st.detail = "Mertens HDR fusion failed; saved 0EV AEB frame";
                UMD_LOG(UMD_LOG_CAPTURE, "Mertens HDR fusion failed, degrading cleanly to 0EV frame");
            }
        } else {
            UMD_LOG(UMD_LOG_CAPTURE, "AEB burst unavailable (%s), degrading cleanly to ZSL",
                    CamResultToStr(aeb_res));
            hdr_degraded = true;
        }
        // Release ~21.7MB AEB + Mertens physical pages IMMEDIATELY before JPEG encode/disk I/O
        bgr_slots.clear();
        (void)work_aeb_slab_.DontNeed();
        work_mertens_.DontNeed();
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
        if (primary.width > 0 && primary.height > 0) {
            const size_t out_bytes = align64(static_cast<size_t>(primary.width) *
                                             static_cast<size_t>(primary.height) * 3U);
            if (work_bgr_slab_.resize(out_bytes) && work_bgr_slab_.data() != nullptr) {
                final_bgr = cv::Mat(primary.height, primary.width, CV_8UC3, work_bgr_slab_.data());
            }
        }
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
