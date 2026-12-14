#include "cam_chi/online_spatial_aligner.hpp"

#include <chrono>
#include <cmath>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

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

uint64_t SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

}  // namespace

struct OnlineSpatialAligner::Impl {
    cv::Ptr<cv::ORB> orb;
    cv::BFMatcher matcher{cv::NORM_HAMMING, false};
    mutable std::mutex mtx;
    domain::SpatialAlignment state{};
    uint64_t last_run_ts_us{0};
    int miss_streak{0};
    int displace_streak{0};
    float pending_dx{0.0f};
    float pending_dy{0.0f};
    float pending_scale{1.65f};

    Impl() {
        // Multi-scale ORB tuned for wide-to-tele scale ratios (1.0x .. 5.5x), lean CPU footprint
        orb = cv::ORB::create(
            160,    // nfeatures
            1.20f,  // scaleFactor
            5,      // nlevels
            15,     // edgeThreshold
            0,      // firstLevel
            2,      // WTA_K
            cv::ORB::HARRIS_SCORE,
            31,     // patchSize
            14      // fastThreshold
        );
    }
};

OnlineSpatialAligner::OnlineSpatialAligner() : impl_(std::make_unique<Impl>()) {}
OnlineSpatialAligner::~OnlineSpatialAligner() = default;

void OnlineSpatialAligner::Reset() {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->state = domain::SpatialAlignment{};
    impl_->last_run_ts_us = 0;
    impl_->miss_streak = 0;
    impl_->displace_streak = 0;
}

domain::SpatialAlignment OnlineSpatialAligner::GetAlignment() const {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    return impl_->state;
}

CamResult OnlineSpatialAligner::Update(const domain::FrameBuffer& wide,
                                       const domain::FrameBuffer& tele,
                                       bool force_now,
                                       bool zoom_active) {
    if (!wide.HasValidPixels() || !tele.HasValidPixels() ||
        wide.format != domain::PixelFormat::NV12 ||
        tele.format != domain::PixelFormat::NV12) {
        return CAM_RESULT_E_NOT_READY;
    }

    const uint64_t now_us = SteadyNowUs();
    uint64_t attempt_idx = 0;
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
        attempt_idx = static_cast<uint64_t>(impl_->miss_streak);
    }

    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::OnlineSpatialAlign");
    const uint64_t t0 = SteadyNowUs();

    // 1. Build zero-copy Y-plane views (ZERO RGB conversion!)
    cv::Mat wide_y_full(wide.height, wide.width, CV_8UC1,
                        const_cast<uint8_t*>(wide.YPlane()),
                        static_cast<size_t>(wide.YStride()));
    cv::Mat tele_y_full(tele.height, tele.width, CV_8UC1,
                        const_cast<uint8_t*>(tele.YPlane()),
                        static_cast<size_t>(tele.YStride()));

    // Alternate Wide ROI crop ratio between 38% (ideal for 12mm M12 Tele ~3.5x-5.0x) and
    // 75% (ideal for 77deg Tele ~1.4x-2.5x) so ORB pyramid overlaps cleanly across lens swaps!
    const bool use_narrow_crop = ((attempt_idx & 1ULL) == 0ULL);
    const int roi_w = use_narrow_crop ? ((wide.width * 38) / 100) : ((wide.width * 3) / 4);
    const int roi_h = use_narrow_crop ? ((wide.height * 38) / 100) : ((wide.height * 3) / 4);
    const int roi_x = (wide.width - roi_w) / 2;
    const int roi_y = (wide.height - roi_h) / 2;
    cv::Mat wide_roi = wide_y_full(cv::Rect(roi_x, roi_y, roi_w, roi_h));

    cv::Mat wide_small, tele_small;
    cv::resize(wide_roi, wide_small, cv::Size(kWorkW, kWorkH), 0, 0, cv::INTER_AREA);
    cv::resize(tele_y_full, tele_small, cv::Size(kWorkW, kWorkH), 0, 0, cv::INTER_AREA);

    // 2. Extract ORB features & descriptors
    std::vector<cv::KeyPoint> kp_w, kp_t;
    cv::Mat desc_w, desc_t;
    impl_->orb->detectAndCompute(wide_small, cv::noArray(), kp_w, desc_w);
    impl_->orb->detectAndCompute(tele_small, cv::noArray(), kp_t, desc_t);

    if (desc_w.empty() || desc_t.empty() || kp_w.size() < 12 || kp_t.size() < 12) {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        if (++impl_->miss_streak >= 8) impl_->state.locked = false;
        impl_->state.last_align_us = SteadyNowUs() - t0;
        return CAM_RESULT_E_DEGRADED;
    }

    // 3. KNN Hamming matching + Lowe's ratio test
    std::vector<std::vector<cv::DMatch>> knn;
    impl_->matcher.knnMatch(desc_w, desc_t, knn, 2);

    const float sx_w = static_cast<float>(roi_w) / static_cast<float>(kWorkW);
    const float sy_w = static_cast<float>(roi_h) / static_cast<float>(kWorkH);
    const float sx_t = static_cast<float>(tele.width) / static_cast<float>(kWorkW);
    const float sy_t = static_cast<float>(tele.height) / static_cast<float>(kWorkH);

    std::vector<cv::Point2f> pts_w, pts_t;
    pts_w.reserve(knn.size());
    pts_t.reserve(knn.size());
    for (const auto& m : knn) {
        if (m.size() >= 2 && m[0].distance < 0.76f * m[1].distance) {
            const auto& pw = kp_w[m[0].queryIdx].pt;
            const auto& pt = kp_t[m[0].trainIdx].pt;
            // Convert directly back to full-resolution Wide & Tele pixel coordinates!
            pts_w.emplace_back(static_cast<float>(roi_x) + pw.x * sx_w,
                               static_cast<float>(roi_y) + pw.y * sy_w);
            pts_t.emplace_back(pt.x * sx_t, pt.y * sy_t);
        }
    }

    if (static_cast<int>(pts_w.size()) < kMinInliers) {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        if (++impl_->miss_streak >= 8) impl_->state.locked = false;
        impl_->state.last_align_us = SteadyNowUs() - t0;
        return CAM_RESULT_E_DEGRADED;
    }

    // 4. Fit 4-DoF Similarity Transform (scale, rotation, tx, ty) via RANSAC
    cv::Mat inlier_mask;
    cv::Mat M = cv::estimateAffinePartial2D(
        pts_w, pts_t, inlier_mask, cv::RANSAC, 8.0, 400, 0.99, 10);

    const uint64_t align_us = SteadyNowUs() - t0;
    if (M.empty() || M.rows != 2 || M.cols != 3) {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        if (++impl_->miss_streak >= 8) impl_->state.locked = false;
        impl_->state.last_align_us = align_us;
        return CAM_RESULT_E_DEGRADED;
    }

    const int inliers = cv::countNonZero(inlier_mask);
    const float inlier_ratio = static_cast<float>(inliers) / static_cast<float>(pts_w.size());

    const double a = M.at<double>(0, 0);
    const double b = M.at<double>(1, 0);
    const double tx = M.at<double>(0, 2);
    const double ty = M.at<double>(1, 2);
    const float scale = static_cast<float>(std::hypot(a, b));
    const float rot_deg = static_cast<float>(std::atan2(b, a) * (180.0 / 3.14159265358979323846));

    // Where Wide optical center maps inside Tele minus Tele optical center
    const double cx_w = static_cast<double>(wide.width) * 0.5;
    const double cy_w = static_cast<double>(wide.height) * 0.5;
    const double cx_t = static_cast<double>(tele.width) * 0.5;
    const double cy_t = static_cast<double>(tele.height) * 0.5;
    const float dx = static_cast<float>((a * cx_w - b * cy_w + tx) - cx_t);
    const float dy = static_cast<float>((b * cx_w + a * cy_w + ty) - cy_t);

    // Physical plausibility gate
    const bool plausible = (inliers >= kMinInliers) &&
                           (inlier_ratio >= kMinInlierRatio) &&
                           (scale >= 0.85f && scale <= 5.5f) &&
                           (std::fabs(rot_deg) <= 25.0f) &&
                           (std::fabs(dx) <= static_cast<float>(tele.width) * 0.65f) &&
                           (std::fabs(dy) <= static_cast<float>(tele.height) * 0.65f);

    if (!plausible) {
        std::lock_guard<std::mutex> lock(impl_->mtx);
        if (++impl_->miss_streak >= 8) impl_->state.locked = false;
        impl_->state.last_align_us = align_us;
        return CAM_RESULT_E_DEGRADED;
    }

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
            // Smooth EMA update for jitter-free continuous zoom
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
        impl_->state.locked = true;
    }

    impl_->state.inliers = inliers;
    impl_->state.inlier_ratio = inlier_ratio;
    impl_->state.last_align_us = align_us;
    ++impl_->state.updates;
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::application
