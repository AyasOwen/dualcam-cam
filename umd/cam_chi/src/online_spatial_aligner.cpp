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

    void CommitAlignmentLocked(int crop_tier,
                               int inliers,
                               float inlier_ratio,
                               float scale,
                               float rot_deg,
                               float dx,
                               float dy,
                               const cv::Mat& M,
                               uint64_t align_us,
                               uint64_t now_us) {
        CAM_TRACE_SCOPE(TRACE_MASK_SAT_DETAIL, "SAT::MatrixCommit");
        CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Align_Inliers", inliers);
        CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Align_Scale_x100", static_cast<int64_t>(scale * 100.0f));
        CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Align_Us", align_us);

        const float raw_m[6] = {
            static_cast<float>(M.at<double>(0, 0)), static_cast<float>(M.at<double>(0, 1)),
            static_cast<float>(M.at<double>(0, 2)), static_cast<float>(M.at<double>(1, 0)),
            static_cast<float>(M.at<double>(1, 1)), static_cast<float>(M.at<double>(1, 2))
        };

        std::lock_guard<std::mutex> lock(mtx);
        miss_streak = 0;
        locked_crop_tier = crop_tier;

        if (!state.valid) {
            state.valid = true;
            state.locked = true;
            state.scale = scale;
            state.dx = dx;
            state.dy = dy;
            state.rot_deg = rot_deg;
            for (int i = 0; i < 6; ++i) state.affine_w2t[i] = raw_m[i];
            UMD_LOG(UMD_LOG_ZOOM,
                    "SAT Online Alignment LOCKED: scale=%.2fx dx=%+.1fpx dy=%+.1fpx rot=%+.2fdeg (inliers=%d/%.0f%% %.2fms)",
                    scale, dx, dy, rot_deg, inliers, inlier_ratio * 100.0f,
                    static_cast<double>(align_us) / 1000.0);
        } else {
            const float pos_jump = std::hypot(dx - state.dx, dy - state.dy);
            const float scale_jump = std::fabs(scale - state.scale) / std::max(0.1f, state.scale);
            const float rot_jump = std::fabs(rot_deg - state.rot_deg);
            const bool displaced = (pos_jump > 25.0f || scale_jump > 0.12f || rot_jump > 3.5f);

            if (displaced) {
                drift_streak = 0;
                const bool consistent_with_pending =
                    (displace_streak > 0) &&
                    (std::hypot(dx - pending_dx, dy - pending_dy) < 22.0f) &&
                    (std::fabs(scale - pending_scale) / std::max(0.1f, pending_scale) < 0.10f);
                if (consistent_with_pending) {
                    ++displace_streak;
                } else {
                    displace_streak = 1;
                }
                pending_dx = dx;
                pending_dy = dy;
                pending_scale = scale;

                if (displace_streak >= kDisplaceConfirmFrames && inliers >= 12) {
                    ++state.recal_count;
                    displace_streak = 0;
                    state.scale = scale;
                    state.dx = dx;
                    state.dy = dy;
                    state.rot_deg = rot_deg;
                    for (int i = 0; i < 6; ++i) state.affine_w2t[i] = raw_m[i];
                    UMD_LOG(UMD_LOG_ZOOM,
                            "SAT Displacement confirmed (%d frames, jump=%.1fpx dRot=%.1fdeg) -> auto re-calibrated #%llu: scale=%.2fx dx=%+.1f dy=%+.1f rot=%+.2fdeg",
                            kDisplaceConfirmFrames, pos_jump, rot_jump,
                            static_cast<unsigned long long>(state.recal_count),
                            scale, dx, dy, rot_deg);
                }
            } else {
                displace_streak = 0;
                const bool within_deadband =
                    state.locked &&
                    (pos_jump <= kLockedDeadbandPosPx) &&
                    (scale_jump <= kLockedDeadbandScaleRel) &&
                    (rot_jump <= kLockedDeadbandRotDeg);
                if (within_deadband) {
                    drift_streak = 0;
                } else {
                    const bool consistent_drift =
                        (drift_streak > 0) &&
                        (std::hypot(dx - pending_drift_dx, dy - pending_drift_dy) <=
                         kLockedDeadbandPosPx) &&
                        (std::fabs(scale - pending_drift_scale) /
                             std::max(0.1f, pending_drift_scale) <=
                         kLockedDeadbandScaleRel);
                    if (consistent_drift) {
                        ++drift_streak;
                    } else {
                        drift_streak = 1;
                    }
                    pending_drift_dx = dx;
                    pending_drift_dy = dy;
                    pending_drift_scale = scale;

                    if (!state.locked || drift_streak >= kDriftConfirmFrames) {
                        constexpr float kAlpha = 0.20f;
                        for (int i = 0; i < 6; ++i) {
                            state.affine_w2t[i] =
                                (1.0f - kAlpha) * state.affine_w2t[i] + kAlpha * raw_m[i];
                        }
                        const float sa = state.affine_w2t[0];
                        const float sb = state.affine_w2t[3];
                        state.scale = std::hypot(sa, sb);
                        state.rot_deg = static_cast<float>(
                            std::atan2(sb, sa) * (180.0 / 3.14159265358979323846));
                        state.dx = (1.0f - kAlpha) * state.dx + kAlpha * dx;
                        state.dy = (1.0f - kAlpha) * state.dy + kAlpha * dy;
                    }
                }
            }
            state.locked = true;
        }

        state.inliers = inliers;
        state.inlier_ratio = inlier_ratio;
        state.last_align_us = align_us;
        ++state.updates;
        RefreshNextRunLocked(now_us);
    }

    bool MatchPreparedBuffersLocked(int wide_w, int wide_h,
                                    int tele_w, int tele_h,
                                    int roi_x, int roi_y, int roi_w, int roi_h,
                                    int work_w, int work_h,
                                    bool use_fast_track,
                                    int& out_inliers,
                                    float& out_ratio,
                                    float& out_scale,
                                    float& out_rot_deg,
                                    float& out_dx,
                                    float& out_dy,
                                    cv::Mat& out_M) {
        auto* active_orb = use_fast_track ? orb_track.get() : orb.get();
        const size_t ransac_iters = use_fast_track ? 200U : 400U;

        {
            CAM_TRACE_SCOPE(TRACE_MASK_SAT_DETAIL, "SAT::OrbDetect");
            kp_w_buf.clear();
            kp_t_buf.clear();
            active_orb->detectAndCompute(wide_small_buf, cv::noArray(), kp_w_buf, desc_w_buf);
            active_orb->detectAndCompute(tele_small_buf, cv::noArray(), kp_t_buf, desc_t_buf);
            if (desc_w_buf.empty() || desc_t_buf.empty() ||
                kp_w_buf.size() < 12U || kp_t_buf.size() < 12U) {
                return false;
            }
        }

        {
            CAM_TRACE_SCOPE(TRACE_MASK_SAT_DETAIL, "SAT::KnnMatch");
            knn_buf.clear();
            matcher.knnMatch(desc_w_buf, desc_t_buf, knn_buf, 2);

            const float sx_w = static_cast<float>(roi_w) / static_cast<float>(work_w);
            const float sy_w = static_cast<float>(roi_h) / static_cast<float>(work_h);
            const float sx_t = static_cast<float>(tele_w) / static_cast<float>(work_w);
            const float sy_t = static_cast<float>(tele_h) / static_cast<float>(work_h);

            pts_w_buf.clear();
            pts_t_buf.clear();
            for (const auto& m : knn_buf) {
                if (m.size() >= 2 && m[0].distance < 0.78f * m[1].distance) {
                    const auto& pw = kp_w_buf[m[0].queryIdx].pt;
                    const auto& pt = kp_t_buf[m[0].trainIdx].pt;
                    pts_w_buf.emplace_back(static_cast<float>(roi_x) + pw.x * sx_w,
                                           static_cast<float>(roi_y) + pw.y * sy_w);
                    pts_t_buf.emplace_back(pt.x * sx_t, pt.y * sy_t);
                }
            }
            if (static_cast<int>(pts_w_buf.size()) < kMinInliers) {
                return false;
            }
        }

        cv::Mat cand_M;
        {
            CAM_TRACE_SCOPE(TRACE_MASK_SAT_DETAIL, "SAT::UndistortRansac");
            const std::vector<cv::Point2f>* fit_w_ptr = &pts_w_buf;
            const std::vector<cv::Point2f>* fit_t_ptr = &pts_t_buf;
            {
                std::lock_guard<std::mutex> lock(mtx);
                if (stereo_calib.intrinsics_valid &&
                    !wide_K_mat.empty() && !tele_K_mat.empty()) {
                    cv::undistortPoints(pts_w_buf, fit_w_buf, wide_K_mat, wide_D_mat,
                                        cv::noArray(), wide_K_mat);
                    cv::undistortPoints(pts_t_buf, fit_t_buf, tele_K_mat, tele_D_mat,
                                        cv::noArray(), tele_K_mat);
                    fit_w_ptr = &fit_w_buf;
                    fit_t_ptr = &fit_t_buf;
                }
            }
            cand_M = cv::estimateAffinePartial2D(
                *fit_w_ptr, *fit_t_ptr, inlier_mask_buf, cv::RANSAC, 12.0, ransac_iters, 0.99, 10);
            if (cand_M.empty() || cand_M.rows != 2 || cand_M.cols != 3) {
                return false;
            }
        }

        const int cand_inliers = cv::countNonZero(inlier_mask_buf);
        const float cand_ratio = static_cast<float>(cand_inliers) / static_cast<float>(pts_w_buf.size());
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
        if (!cand_ok) {
            return false;
        }
        out_inliers = cand_inliers;
        out_ratio = cand_ratio;
        out_scale = cand_scale;
        out_rot_deg = cand_rot;
        out_dx = cand_dx;
        out_dy = cand_dy;
        out_M = std::move(cand_M);
        return true;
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

void OnlineSpatialAligner::ReleaseScratch() noexcept {
    std::lock_guard<std::mutex> elock(impl_->exec_mtx);
    impl_->wide_small_buf.release();
    impl_->tele_small_buf.release();
    impl_->desc_w_buf.release();
    impl_->desc_t_buf.release();
    impl_->inlier_mask_buf.release();
    std::vector<cv::KeyPoint>().swap(impl_->kp_w_buf);
    std::vector<cv::KeyPoint>().swap(impl_->kp_t_buf);
    std::vector<std::vector<cv::DMatch>>().swap(impl_->knn_buf);
    std::vector<cv::Point2f>().swap(impl_->pts_w_buf);
    std::vector<cv::Point2f>().swap(impl_->pts_t_buf);
    std::vector<cv::Point2f>().swap(impl_->fit_w_buf);
    std::vector<cv::Point2f>().swap(impl_->fit_t_buf);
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

CamResult OnlineSpatialAligner::PrepareGrayRois(const domain::FrameBuffer& wide,
                                                const domain::FrameBuffer& tele,
                                                PreparedAlignJob& out_job,
                                                bool force_now,
                                                bool zoom_active) {
    out_job = PreparedAlignJob{};
    if (!wide.HasValidPixels() || !tele.HasValidPixels() ||
        !detail::IsSupportedColorFormat(wide.format) ||
        !detail::IsSupportedColorFormat(tele.format)) {
        return CAM_RESULT_E_NOT_READY;
    }

    const uint64_t now_us = SteadyNowUs();
    int crop_tier = 0;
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
            return CAM_RESULT_SCENE_NOT_MATCHED;
        }
        impl_->last_run_ts_us = now_us;
        impl_->RefreshNextRunLocked(now_us);
        int pref_order[3] = {1, 2, 0};
        impl_->PreferredTierOrder(pref_order);
        crop_tier = (impl_->locked_crop_tier >= 0 && impl_->miss_streak < 3)
                        ? impl_->locked_crop_tier
                        : pref_order[static_cast<size_t>(static_cast<uint64_t>(impl_->miss_streak) % 3ULL)];
        use_fast_track = (!force_now && impl_->state.locked && impl_->miss_streak == 0 &&
                          impl_->locked_crop_tier >= 0 && impl_->orb_track);
    }

    CAM_TRACE_SCOPE(TRACE_MASK_SAT_DETAIL, "SAT::RoiGrayCopy");
    const uint64_t t0 = SteadyNowUs();
    static constexpr int kCropPcts[3] = {22, 38, 75};
    const int crop_pct = kCropPcts[crop_tier];
    const int wide_w = wide.width;
    const int wide_h = wide.height;
    const int tele_w = tele.width;
    const int tele_h = tele.height;
    const int roi_w = (wide_w * crop_pct) / 100;
    const int roi_h = (wide_h * crop_pct) / 100;
    const int roi_x = (wide_w - roi_w) / 2;
    const int roi_y = (wide_h - roi_h) / 2;
    const int work_w = (crop_tier == 0) ? 320 : kWorkW;
    const int work_h = (crop_tier == 0) ? 180 : kWorkH;

    std::lock_guard<std::mutex> exec_lock(impl_->exec_mtx);
    const bool sampled_ok =
        detail::FrameToGrayRoiSmall(wide, cv::Rect(roi_x, roi_y, roi_w, roi_h),
                                    cv::Size(work_w, work_h), impl_->wide_small_buf) &&
        detail::FrameToGrayRoiSmall(tele, cv::Rect(0, 0, tele_w, tele_h),
                                    cv::Size(work_w, work_h), impl_->tele_small_buf);
    if (!sampled_ok) {
        return CAM_RESULT_E_DEGRADED;
    }

    out_job.ready = true;
    out_job.use_fast_track = use_fast_track;
    out_job.now_us = now_us;
    out_job.start_us = t0;
    out_job.wide_w = wide_w;
    out_job.wide_h = wide_h;
    out_job.tele_w = tele_w;
    out_job.tele_h = tele_h;
    out_job.crop_tier = crop_tier;
    out_job.roi_x = roi_x;
    out_job.roi_y = roi_y;
    out_job.roi_w = roi_w;
    out_job.roi_h = roi_h;
    out_job.work_w = work_w;
    out_job.work_h = work_h;
    return CAM_RESULT_SUCCESS;
}

CamResult OnlineSpatialAligner::RunPreparedMatch(const PreparedAlignJob& job) {
    if (!job.ready) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::OnlineSpatialAlign");
    std::lock_guard<std::mutex> exec_lock(impl_->exec_mtx);

    int inliers = 0;
    float inlier_ratio = 0.0f;
    float scale = 1.0f, rot_deg = 0.0f, dx = 0.0f, dy = 0.0f;
    cv::Mat M;
    const bool plausible = impl_->MatchPreparedBuffersLocked(
        job.wide_w, job.wide_h, job.tele_w, job.tele_h,
        job.roi_x, job.roi_y, job.roi_w, job.roi_h,
        job.work_w, job.work_h, job.use_fast_track,
        inliers, inlier_ratio, scale, rot_deg, dx, dy, M);

    const uint64_t align_us = SteadyNowUs() - (job.start_us > 0ULL ? job.start_us : SteadyNowUs());
    if (!plausible) {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        if (++impl_->miss_streak >= 8) impl_->state.locked = false;
        impl_->state.last_align_us = align_us;
        impl_->RefreshNextRunLocked(job.now_us);
        return CAM_RESULT_E_DEGRADED;
    }

    impl_->CommitAlignmentLocked(job.crop_tier, inliers, inlier_ratio,
                                 scale, rot_deg, dx, dy, M, align_us, job.now_us);
    return CAM_RESULT_SUCCESS;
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
        bool sampled_ok = false;
        {
            CAM_TRACE_SCOPE(TRACE_MASK_SAT_DETAIL, "SAT::RoiGrayCopy");
            sampled_ok =
                detail::FrameToGrayRoiSmall(wide, cv::Rect(roi_x, roi_y, roi_w, roi_h),
                                            cv::Size(work_w, work_h), impl_->wide_small_buf) &&
                detail::FrameToGrayRoiSmall(tele, cv::Rect(0, 0, tele_w, tele_h),
                                            cv::Size(work_w, work_h), impl_->tele_small_buf);
        }
        if (!released_frames && on_frames_consumed && (ti + 1U == tiers_cnt)) {
            on_frames_consumed();
            released_frames = true;
        }
        if (!sampled_ok) {
            continue;
        }

        if (impl_->MatchPreparedBuffersLocked(
                wide_w, wide_h, tele_w, tele_h,
                roi_x, roi_y, roi_w, roi_h,
                work_w, work_h, use_fast_track,
                inliers, inlier_ratio, scale, rot_deg, dx, dy, M)) {
            used_tier = t_idx;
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

    impl_->CommitAlignmentLocked(used_tier, inliers, inlier_ratio,
                                 scale, rot_deg, dx, dy, M, align_us, now_us);
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::application
