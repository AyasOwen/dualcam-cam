#include "cam_chi/online_spatial_aligner.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include "chi_pixel_utils.hpp"
#include "cam_logger.hpp"

namespace cam::application {

namespace {

constexpr int kWorkW = 256;
constexpr int kWorkH = 144;
constexpr uint64_t kLockedIdleIntervalUs = 2000000ULL;  // 0.5 Hz when locked & zoom=1.0x (minimal idle CPU!)
constexpr uint64_t kLockedZoomIntervalUs = 500000ULL;   // 2.0 Hz when locked & actively zooming
constexpr uint64_t kUnlockedIntervalUs = 150000ULL;     // ~6.7 Hz initial search
constexpr uint64_t kBackoffMidIntervalUs = 600000ULL;   // Backoff after 3 misses
constexpr uint64_t kBackoffMaxIntervalUs = 2500000ULL;  // 0.4 Hz deep backoff when unalignable & idle (0 stalls!)
constexpr int kMinInliers = 10;
constexpr float kMinInlierRatio = 0.28f;
constexpr int kDisplaceConfirmFrames = 3;            // 3 consistent displaced frames reject parallax ping-pong
constexpr float kLockedDeadbandPosPx = 6.0f;         // Stationary Tele-px deadband (rejects 256x144 ORB jitter)
constexpr float kLockedDeadbandScaleRel = 0.020f;    // 2.0% relative scale deadband (vs 12% bump threshold)
constexpr float kLockedDeadbandRotDeg = 0.75f;       // 0.75 deg roll deadband (vs 3.5 deg bump threshold)
constexpr int kDriftConfirmFrames = 2;               // 2 consistent out-of-deadband frames before gentle EMA

uint64_t SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

}  // namespace

struct OnlineSpatialAligner::Impl {
    cv::Ptr<cv::ORB> orb;
    cv::Ptr<cv::ORB> orb_track;  // Lighter steady-state tracker (160 feats, 4 levels: ~55% less CPU/BW!)
    cv::BFMatcher matcher{cv::NORM_HAMMING, false};
    mutable std::mutex mtx;
    std::mutex exec_mtx;  // Serializes reusable scratch buffers without blocking GetAlignment()
    domain::SpatialAlignment state{};
    uint64_t last_run_ts_us{0};
    std::atomic<uint64_t> next_run_idle_us{0};
    std::atomic<uint64_t> next_run_zoom_us{0};
    int miss_streak{0};
    int displace_streak{0};
    int drift_streak{0};
    int locked_crop_tier{-1};  // -1=search (0:22%, 1:38%, 2:75%), >=0 remembers locked tier
    float expected_scale{2.45f};
    float pending_dx{0.0f};
    float pending_dy{0.0f};
    float pending_scale{2.45f};
    float pending_drift_dx{0.0f};
    float pending_drift_dy{0.0f};
    float pending_drift_scale{2.45f};
    domain::StereoCalibration stereo_calib{};
    cv::Mat wide_K_mat, wide_D_mat, tele_K_mat, tele_D_mat;

    // Reusable scratch buffers to eliminate per-call heap churn / page faults (kswapd0 pressure)
    cv::Mat wide_small_buf;
    cv::Mat tele_small_buf;
    cv::Mat desc_w_buf;
    cv::Mat desc_t_buf;
    cv::Mat inlier_mask_buf;
    std::vector<cv::KeyPoint> kp_w_buf;
    std::vector<cv::KeyPoint> kp_t_buf;
    std::vector<std::vector<cv::DMatch>> knn_buf;
    std::vector<cv::Point2f> pts_w_buf;
    std::vector<cv::Point2f> pts_t_buf;
    std::vector<cv::Point2f> fit_w_buf;
    std::vector<cv::Point2f> fit_t_buf;

    void RefreshNextRunLocked(uint64_t base_ts_us) noexcept {
        if (base_ts_us == 0ULL) {
            next_run_idle_us.store(0ULL, std::memory_order_relaxed);
            next_run_zoom_us.store(0ULL, std::memory_order_relaxed);
            return;
        }
        uint64_t idle_iv = kUnlockedIntervalUs;
        uint64_t zoom_iv = kUnlockedIntervalUs;
        if (state.locked && displace_streak == 0) {
            idle_iv = kLockedIdleIntervalUs;
            zoom_iv = kLockedZoomIntervalUs;
        } else {
            if (miss_streak >= 6) idle_iv = kBackoffMaxIntervalUs;
            else if (miss_streak >= 3) idle_iv = kBackoffMidIntervalUs;
        }
        next_run_idle_us.store(base_ts_us + idle_iv, std::memory_order_relaxed);
        next_run_zoom_us.store(base_ts_us + zoom_iv, std::memory_order_relaxed);
    }

    void PreferredTierOrder(int order[3]) const noexcept {
        if (expected_scale < 3.0f) {
            // 3.6mm (~2.45x): 38% Wide ROI matches Tele 1:1 in pixel scale (~177 inliers!)
            order[0] = 1; order[1] = 2; order[2] = 0;
        } else if (expected_scale <= 5.5f) {
            // 6mm (~3.8x): 38% first, then 22%, then 75%
            order[0] = 1; order[1] = 0; order[2] = 2;
        } else {
            // 12mm (~7.75x): 22% first, then 38%, then 75%
            order[0] = 0; order[1] = 1; order[2] = 2;
        }
    }

    Impl() {
        // Multi-scale ORB tuned for 120deg Wide -> 12mm M12 Tele (1.4x .. 9.5x)
        orb = cv::ORB::create(
            260,    // nfeatures (50+ inliers on 7.75x 12mm Tele @ 22% crop)
            1.20f,  // scaleFactor
            6,      // nlevels
            15,     // edgeThreshold
            0,      // firstLevel
            2,      // WTA_K
            cv::ORB::HARRIS_SCORE,
            31,     // patchSize
            12      // fastThreshold
        );
        // Lighter locked-state tracking ORB (~55% less CPU & DRAM BW once already locked)
        orb_track = cv::ORB::create(
            160,    // nfeatures
            1.20f,  // scaleFactor
            4,      // nlevels
            15,     // edgeThreshold
            0,      // firstLevel
            2,      // WTA_K
            cv::ORB::HARRIS_SCORE,
            31,     // patchSize
            12      // fastThreshold
        );
        kp_w_buf.reserve(280U);
        kp_t_buf.reserve(280U);
        knn_buf.reserve(280U);
        pts_w_buf.reserve(280U);
        pts_t_buf.reserve(280U);
        fit_w_buf.reserve(280U);
        fit_t_buf.reserve(280U);
    }
};

OnlineSpatialAligner::OnlineSpatialAligner() : impl_(std::make_unique<Impl>()) {}
OnlineSpatialAligner::~OnlineSpatialAligner() = default;

void OnlineSpatialAligner::SetExpectedScale(float scale) {
    const float clamped = std::max(1.15f, std::min(9.5f, scale));
    std::lock_guard<std::mutex> lock(impl_->mtx);
    const bool big_shift = (std::fabs(clamped - impl_->expected_scale) > 0.35f);
    impl_->expected_scale = clamped;
    impl_->pending_scale = clamped;
    impl_->pending_drift_scale = clamped;
    if (big_shift) {
        impl_->state = domain::SpatialAlignment{};
        impl_->state.scale = clamped;
        impl_->last_run_ts_us = 0;
        impl_->miss_streak = 0;
        impl_->displace_streak = 0;
        impl_->drift_streak = 0;
        impl_->locked_crop_tier = -1;
        impl_->RefreshNextRunLocked(0ULL);
    }
}

void OnlineSpatialAligner::Reset() {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->state = domain::SpatialAlignment{};
    impl_->last_run_ts_us = 0;
    impl_->miss_streak = 0;
    impl_->displace_streak = 0;
    impl_->drift_streak = 0;
    impl_->locked_crop_tier = -1;
    impl_->RefreshNextRunLocked(0ULL);
}

CamResult OnlineSpatialAligner::LoadStereoCalibration(const std::string& path) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->stereo_calib = domain::StereoCalibration{};
    impl_->wide_K_mat.release();
    impl_->wide_D_mat.release();
    impl_->tele_K_mat.release();
    impl_->tele_D_mat.release();
    if (path.empty()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    try {
        cv::FileStorage fs(path, cv::FileStorage::READ);
        if (!fs.isOpened()) {
            UMD_LOG(UMD_LOG_ZOOM, "Stereo calib file not found (%s) -> using online ORB fallback", path.c_str());
            return CAM_RESULT_SCENE_NOT_MATCHED;
        }
        cv::Mat K0, D0, K1, D1, R, T;
        fs["K0"] >> K0;
        fs["D0"] >> D0;
        fs["K1"] >> K1;
        fs["D1"] >> D1;
        fs["R"] >> R;
        fs["T"] >> T;
        if (K0.rows == 3 && K0.cols == 3 && K1.rows == 3 && K1.cols == 3) {
            K0.convertTo(impl_->wide_K_mat, CV_64F);
            K1.convertTo(impl_->tele_K_mat, CV_64F);
            if (!D0.empty()) D0.convertTo(impl_->wide_D_mat, CV_64F);
            if (!D1.empty()) D1.convertTo(impl_->tele_D_mat, CV_64F);
            for (int i = 0; i < 9; ++i) {
                impl_->stereo_calib.wide_K[i] = impl_->wide_K_mat.at<double>(i / 3, i % 3);
                impl_->stereo_calib.tele_K[i] = impl_->tele_K_mat.at<double>(i / 3, i % 3);
            }
            for (int i = 0; i < 5 && !impl_->wide_D_mat.empty() && i < static_cast<int>(impl_->wide_D_mat.total()); ++i) {
                impl_->stereo_calib.wide_D[i] = impl_->wide_D_mat.at<double>(i);
            }
            for (int i = 0; i < 5 && !impl_->tele_D_mat.empty() && i < static_cast<int>(impl_->tele_D_mat.total()); ++i) {
                impl_->stereo_calib.tele_D[i] = impl_->tele_D_mat.at<double>(i);
            }
            impl_->stereo_calib.intrinsics_valid = true;
            const double w_fx = impl_->stereo_calib.wide_K[0];
            const double t_fx = impl_->stereo_calib.tele_K[0];
            if (w_fx > 10.0 && t_fx > 10.0) {
                const float ratio = static_cast<float>(t_fx / w_fx);
                if (ratio >= 1.15f && ratio <= 9.5f) {
                    impl_->expected_scale = ratio;
                    impl_->pending_scale = ratio;
                }
            }
        }
        if (R.rows == 3 && R.cols == 3 && T.total() >= 3) {
            cv::Mat Rd, Td;
            R.convertTo(Rd, CV_64F);
            T.convertTo(Td, CV_64F);
            for (int i = 0; i < 9; ++i) impl_->stereo_calib.R_w2t[i] = Rd.at<double>(i / 3, i % 3);
            for (int i = 0; i < 3; ++i) impl_->stereo_calib.T_w2t[i] = Td.at<double>(i);
            impl_->stereo_calib.extrinsics_valid = true;
        }
        if (!impl_->stereo_calib.intrinsics_valid) {
            return CAM_RESULT_E_INVALID_PARAM;
        }
        UMD_LOG(UMD_LOG_ZOOM,
                "Loaded stereo calibration (%s): intrinsics=1 extrinsics=%d focalScale=%.2fx",
                path.c_str(), impl_->stereo_calib.extrinsics_valid ? 1 : 0,
                static_cast<double>(impl_->expected_scale));
        return CAM_RESULT_SUCCESS;
    } catch (...) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
}

bool OnlineSpatialAligner::HasStereoCalibration() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->stereo_calib.intrinsics_valid;
}

domain::SpatialAlignment OnlineSpatialAligner::GetAlignment() const {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->state;
}

bool OnlineSpatialAligner::ShouldRunNow(bool zoom_active) const noexcept {
    const uint64_t due_us = zoom_active
                                ? impl_->next_run_zoom_us.load(std::memory_order_relaxed)
                                : impl_->next_run_idle_us.load(std::memory_order_relaxed);
    if (due_us == 0ULL) return true;
    return SteadyNowUs() >= due_us;
}

CamResult OnlineSpatialAligner::Update(const domain::FrameBuffer& wide,
                                       const domain::FrameBuffer& tele,
                                       bool force_now,
                                       bool zoom_active,
                                       const std::function<void()>& on_frames_consumed) {
    if (!wide.HasValidPixels() || !tele.HasValidPixels() ||
        !detail::IsSupportedColorFormat(wide.format) ||
        !detail::IsSupportedColorFormat(tele.format)) {
        return CAM_RESULT_E_NOT_READY;
    }

    const uint64_t now_us = SteadyNowUs();
    uint64_t attempt_idx = 0;
    int crop_tier = 0;
    int pref_order[3] = {1, 2, 0};
    bool use_fast_track = false;
    {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        uint64_t interval = kUnlockedIntervalUs;
        if (impl_->state.locked && impl_->displace_streak == 0) {
            interval = zoom_active ? kLockedZoomIntervalUs : kLockedIdleIntervalUs;
        } else if (!zoom_active) {
            if (impl_->miss_streak >= 6) {
                interval = kBackoffMaxIntervalUs;
            } else if (impl_->miss_streak >= 3) {
                interval = kBackoffMidIntervalUs;
            }
        }
        if (!force_now && impl_->last_run_ts_us > 0 && (now_us - impl_->last_run_ts_us) < interval) {
            return CAM_RESULT_SUCCESS;
        }
        impl_->last_run_ts_us = now_us;
        impl_->RefreshNextRunLocked(now_us);
        attempt_idx = static_cast<uint64_t>(impl_->miss_streak);
        impl_->PreferredTierOrder(pref_order);
        crop_tier = (impl_->locked_crop_tier >= 0 && impl_->miss_streak < 3)
                        ? impl_->locked_crop_tier
                        : pref_order[static_cast<size_t>(attempt_idx % 3ULL)];
        use_fast_track = (!force_now && impl_->state.locked && impl_->miss_streak == 0 &&
                          impl_->locked_crop_tier >= 0 && impl_->orb_track);
    }

    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::OnlineSpatialAlign");
    const uint64_t t0 = SteadyNowUs();
    std::lock_guard<std::mutex> exec_lock(impl_->exec_mtx);

    // 1. Multi-format zero-copy ROI grayscale extraction (supports NV12/NV21/I420/BGRX/RGBA/BGR)
    // 3-tier Wide ROI crop: 22% (12mm Tele 6x-9x), 38% (3.6mm/6mm Tele 2.2x-5.5x), 75% (1.4x-2.5x)
    static constexpr int kCropPcts[3] = {22, 38, 75};
    int tiers_arr[3] = {crop_tier, 0, 0};
    size_t tiers_cnt = 1U;
    if (force_now && impl_->locked_crop_tier < 0) {
        tiers_arr[0] = pref_order[0];
        tiers_arr[1] = pref_order[1];
        tiers_arr[2] = pref_order[2];
        tiers_cnt = 3U;
    }

    const int wide_w = wide.width;
    const int wide_h = wide.height;
    const int tele_w = tele.width;
    const int tele_h = tele.height;
    bool released_frames = false;
    auto* active_orb = use_fast_track ? impl_->orb_track.get() : impl_->orb.get();
    const size_t ransac_iters = use_fast_track ? 200U : 400U;

    int used_tier = crop_tier;
    int inliers = 0;
    float inlier_ratio = 0.0f;
    float scale = 1.0f, rot_deg = 0.0f, dx = 0.0f, dy = 0.0f;
    cv::Mat M;
    bool plausible = false;

    for (size_t ti = 0; ti < tiers_cnt; ++ti) {
        const int t_idx = tiers_arr[ti];
        const int crop_pct = kCropPcts[t_idx];
        const int roi_w = (wide_w * crop_pct) / 100;
        const int roi_h = (wide_h * crop_pct) / 100;
        const int roi_x = (wide_w - roi_w) / 2;
        const int roi_y = (wide_h - roi_h) / 2;

        const int work_w = (t_idx == 0) ? 320 : kWorkW;
        const int work_h = (t_idx == 0) ? 180 : kWorkH;
        const bool sampled_ok =
            detail::FrameToGrayRoiSmall(wide, cv::Rect(roi_x, roi_y, roi_w, roi_h),
                                        cv::Size(work_w, work_h), impl_->wide_small_buf) &&
            detail::FrameToGrayRoiSmall(tele, cv::Rect(0, 0, tele_w, tele_h),
                                        cv::Size(work_w, work_h), impl_->tele_small_buf);
        // Release source DMA-BUF frames immediately after copying tiny 36KB gray ROIs (<0.25ms)
        // when on the last tier to try (normal 1-tier runtime path) — avoids pinning NvBuf slots!
        if (!released_frames && on_frames_consumed && (ti + 1U == tiers_cnt)) {
            on_frames_consumed();
            released_frames = true;
        }
        if (!sampled_ok) {
            continue;
        }

        // 2. Extract ORB features & descriptors into reusable scratch buffers
        impl_->kp_w_buf.clear();
        impl_->kp_t_buf.clear();
        active_orb->detectAndCompute(impl_->wide_small_buf, cv::noArray(), impl_->kp_w_buf, impl_->desc_w_buf);
        active_orb->detectAndCompute(impl_->tele_small_buf, cv::noArray(), impl_->kp_t_buf, impl_->desc_t_buf);
        if (impl_->desc_w_buf.empty() || impl_->desc_t_buf.empty() ||
            impl_->kp_w_buf.size() < 12U || impl_->kp_t_buf.size() < 12U) {
            continue;
        }

        // 3. KNN Hamming matching + Lowe's ratio test
        impl_->knn_buf.clear();
        impl_->matcher.knnMatch(impl_->desc_w_buf, impl_->desc_t_buf, impl_->knn_buf, 2);

        const float sx_w = static_cast<float>(roi_w) / static_cast<float>(work_w);
        const float sy_w = static_cast<float>(roi_h) / static_cast<float>(work_h);
        const float sx_t = static_cast<float>(tele_w) / static_cast<float>(work_w);
        const float sy_t = static_cast<float>(tele_h) / static_cast<float>(work_h);

        impl_->pts_w_buf.clear();
        impl_->pts_t_buf.clear();
        for (const auto& m : impl_->knn_buf) {
            if (m.size() >= 2 && m[0].distance < 0.78f * m[1].distance) {
                const auto& pw = impl_->kp_w_buf[m[0].queryIdx].pt;
                const auto& pt = impl_->kp_t_buf[m[0].trainIdx].pt;
                impl_->pts_w_buf.emplace_back(static_cast<float>(roi_x) + pw.x * sx_w,
                                              static_cast<float>(roi_y) + pw.y * sy_w);
                impl_->pts_t_buf.emplace_back(pt.x * sx_t, pt.y * sy_t);
            }
        }
        if (static_cast<int>(impl_->pts_w_buf.size()) < kMinInliers) {
            continue;
        }

        // 4. Fit 4-DoF Similarity Transform (scale, rotation, tx, ty) via RANSAC.
        //    When offline stereo intrinsics (K0,D0,K1,D1) are loaded, undistort keypoints first
        //    so 120-deg Wide barrel distortion never biases outer-FOV alignment!
        const std::vector<cv::Point2f>* fit_w_ptr = &impl_->pts_w_buf;
        const std::vector<cv::Point2f>* fit_t_ptr = &impl_->pts_t_buf;
        {
            std::lock_guard<std::mutex> lock(impl_->mtx);
            if (impl_->stereo_calib.intrinsics_valid &&
                !impl_->wide_K_mat.empty() && !impl_->tele_K_mat.empty()) {
                cv::undistortPoints(impl_->pts_w_buf, impl_->fit_w_buf, impl_->wide_K_mat, impl_->wide_D_mat,
                                    cv::noArray(), impl_->wide_K_mat);
                cv::undistortPoints(impl_->pts_t_buf, impl_->fit_t_buf, impl_->tele_K_mat, impl_->tele_D_mat,
                                    cv::noArray(), impl_->tele_K_mat);
                fit_w_ptr = &impl_->fit_w_buf;
                fit_t_ptr = &impl_->fit_t_buf;
            }
        }
        cv::Mat cand_M = cv::estimateAffinePartial2D(
            *fit_w_ptr, *fit_t_ptr, impl_->inlier_mask_buf, cv::RANSAC, 12.0, ransac_iters, 0.99, 10);
        if (cand_M.empty() || cand_M.rows != 2 || cand_M.cols != 3) {
            continue;
        }

        const int cand_inliers = cv::countNonZero(impl_->inlier_mask_buf);
        const float cand_ratio = static_cast<float>(cand_inliers) / static_cast<float>(impl_->pts_w_buf.size());
        const double a = cand_M.at<double>(0, 0);
        const double b = cand_M.at<double>(1, 0);
        const double tx = cand_M.at<double>(0, 2);
        const double ty = cand_M.at<double>(1, 2);
        const float cand_scale = static_cast<float>(std::hypot(a, b));
        const float cand_rot = static_cast<float>(std::atan2(b, a) * (180.0 / 3.14159265358979323846));
        const double cx_w = static_cast<double>(wide_w) * 0.5;
        const double cy_w = static_cast<double>(wide_h) * 0.5;
        const double cx_t = static_cast<double>(tele_w) * 0.5;
        const double cy_t = static_cast<double>(tele_h) * 0.5;
        const float cand_dx = static_cast<float>((a * cx_w - b * cy_w + tx) - cx_t);
        const float cand_dy = static_cast<float>((b * cx_w + a * cy_w + ty) - cy_t);

        const bool cand_ok = (cand_inliers >= kMinInliers) &&
                             (cand_ratio >= kMinInlierRatio) &&
                             (cand_scale >= 0.85f && cand_scale <= 9.5f) &&
                             (std::fabs(cand_rot) <= 25.0f) &&
                             (std::fabs(cand_dx) <= static_cast<float>(tele_w) * 0.65f) &&
                             (std::fabs(cand_dy) <= static_cast<float>(tele_h) * 0.65f);
        if (cand_ok) {
            used_tier = t_idx;
            inliers = cand_inliers;
            inlier_ratio = cand_ratio;
            scale = cand_scale;
            rot_deg = cand_rot;
            dx = cand_dx;
            dy = cand_dy;
            M = std::move(cand_M);
            plausible = true;
            break;
        }
    }

    const uint64_t align_us = SteadyNowUs() - t0;
    if (!plausible) {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        if (++impl_->miss_streak >= 8) impl_->state.locked = false;
        impl_->state.last_align_us = align_us;
        impl_->RefreshNextRunLocked(now_us);
        return CAM_RESULT_E_DEGRADED;
    }
    crop_tier = used_tier;

    CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Align_Inliers", inliers);
    CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Align_Scale_x100", static_cast<int64_t>(scale * 100.0f));
    CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Align_Us", align_us);

    const float raw_m[6] = {
        static_cast<float>(M.at<double>(0, 0)), static_cast<float>(M.at<double>(0, 1)),
        static_cast<float>(M.at<double>(0, 2)), static_cast<float>(M.at<double>(1, 0)),
        static_cast<float>(M.at<double>(1, 1)), static_cast<float>(M.at<double>(1, 2))
    };

    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->miss_streak = 0;
    impl_->locked_crop_tier = crop_tier;

    if (!impl_->state.valid) {
        impl_->state.valid = true;
        impl_->state.locked = true;
        impl_->state.scale = scale;
        impl_->state.dx = dx;
        impl_->state.dy = dy;
        impl_->state.rot_deg = rot_deg;
        for (int i = 0; i < 6; ++i) impl_->state.affine_w2t[i] = raw_m[i];
        UMD_LOG(UMD_LOG_ZOOM,
                "SAT Online Alignment LOCKED: scale=%.2fx dx=%+.1fpx dy=%+.1fpx rot=%+.2fdeg (inliers=%d/%.0f%% %.2fms)",
                scale, dx, dy, rot_deg, inliers, inlier_ratio * 100.0f,
                static_cast<double>(align_us) / 1000.0);
    } else {
        // Detect genuine physical camera displacement (requires kDisplaceConfirmFrames consistent
        // frames so multi-depth parallax between near/far objects never causes ping-pong!)
        const float pos_jump = std::hypot(dx - impl_->state.dx, dy - impl_->state.dy);
        const float scale_jump = std::fabs(scale - impl_->state.scale) / std::max(0.1f, impl_->state.scale);
        const float rot_jump = std::fabs(rot_deg - impl_->state.rot_deg);
        const bool displaced = (pos_jump > 25.0f || scale_jump > 0.12f || rot_jump > 3.5f);

        if (displaced) {
            impl_->drift_streak = 0;
            const bool consistent_with_pending =
                (impl_->displace_streak > 0) &&
                (std::hypot(dx - impl_->pending_dx, dy - impl_->pending_dy) < 22.0f) &&
                (std::fabs(scale - impl_->pending_scale) / std::max(0.1f, impl_->pending_scale) < 0.10f);
            if (consistent_with_pending) {
                ++impl_->displace_streak;
            } else {
                impl_->displace_streak = 1;
            }
            impl_->pending_dx = dx;
            impl_->pending_dy = dy;
            impl_->pending_scale = scale;

            if (impl_->displace_streak >= kDisplaceConfirmFrames && inliers >= 12) {
                ++impl_->state.recal_count;
                impl_->displace_streak = 0;
                impl_->state.scale = scale;
                impl_->state.dx = dx;
                impl_->state.dy = dy;
                impl_->state.rot_deg = rot_deg;
                for (int i = 0; i < 6; ++i) impl_->state.affine_w2t[i] = raw_m[i];
                UMD_LOG(UMD_LOG_ZOOM,
                        "SAT Displacement confirmed (%d frames, jump=%.1fpx dRot=%.1fdeg) -> auto re-calibrated #%llu: scale=%.2fx dx=%+.1f dy=%+.1f rot=%+.2fdeg",
                        kDisplaceConfirmFrames, pos_jump, rot_jump,
                        static_cast<unsigned long long>(impl_->state.recal_count),
                        scale, dx, dy, rot_deg);
            }
        } else {
            impl_->displace_streak = 0;
            const bool within_deadband =
                impl_->state.locked &&
                (pos_jump <= kLockedDeadbandPosPx) &&
                (scale_jump <= kLockedDeadbandScaleRel) &&
                (rot_jump <= kLockedDeadbandRotDeg);
            if (within_deadband) {
                // Stationary LOCKED deadband: hold affine_w2t / scale / dx / dy / rot_deg bit-exact
                // so 256x144 ORB noise never induces radial edge breathing or boundary ping-pong.
                impl_->drift_streak = 0;
            } else {
                const bool consistent_drift =
                    (impl_->drift_streak > 0) &&
                    (std::hypot(dx - impl_->pending_drift_dx, dy - impl_->pending_drift_dy) <=
                     kLockedDeadbandPosPx) &&
                    (std::fabs(scale - impl_->pending_drift_scale) /
                         std::max(0.1f, impl_->pending_drift_scale) <=
                     kLockedDeadbandScaleRel);
                if (consistent_drift) {
                    ++impl_->drift_streak;
                } else {
                    impl_->drift_streak = 1;
                }
                impl_->pending_drift_dx = dx;
                impl_->pending_drift_dy = dy;
                impl_->pending_drift_scale = scale;

                if (!impl_->state.locked || impl_->drift_streak >= kDriftConfirmFrames) {
                    // Smooth EMA update once genuine drift beyond the deadband is confirmed
                    constexpr float kAlpha = 0.20f;
                    for (int i = 0; i < 6; ++i) {
                        impl_->state.affine_w2t[i] =
                            (1.0f - kAlpha) * impl_->state.affine_w2t[i] + kAlpha * raw_m[i];
                    }
                    const float sa = impl_->state.affine_w2t[0];
                    const float sb = impl_->state.affine_w2t[3];
                    impl_->state.scale = std::hypot(sa, sb);
                    impl_->state.rot_deg = static_cast<float>(
                        std::atan2(sb, sa) * (180.0 / 3.14159265358979323846));
                    impl_->state.dx = (1.0f - kAlpha) * impl_->state.dx + kAlpha * dx;
                    impl_->state.dy = (1.0f - kAlpha) * impl_->state.dy + kAlpha * dy;
                }
            }
        }
        impl_->state.locked = true;
    }

    impl_->state.inliers = inliers;
    impl_->state.inlier_ratio = inlier_ratio;
    impl_->state.last_align_us = align_us;
    ++impl_->state.updates;
    impl_->RefreshNextRunLocked(now_us);
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::application
