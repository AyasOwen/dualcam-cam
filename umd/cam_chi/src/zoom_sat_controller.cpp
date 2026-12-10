#include "cam_chi/zoom_sat_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cam_logger.hpp"

namespace cam::application {

namespace {

constexpr float kMinZoom = 1.0f;
constexpr float kMaxZoom = 4.0f;
constexpr float kDefaultOpticalScale = 1.65f;

void Nv12ToBgrZeroCopy(const domain::FrameBuffer& fb, cv::Mat& out_bgr) {
    const uint8_t* y_ptr = fb.YPlane();
    const uint8_t* uv_ptr = fb.UvPlane();
    const int ys = fb.YStride();
    const int uvs = fb.UvStride();
    if (!fb.IsZeroCopy() && ys == fb.width && uvs == fb.width) {
        cv::Mat nv12(fb.height * 3 / 2, fb.width, CV_8UC1, const_cast<uint8_t*>(y_ptr));
        cv::cvtColor(nv12, out_bgr, cv::COLOR_YUV2BGR_NV12);
    } else {
        cv::Mat y_mat(fb.height, fb.width, CV_8UC1,
                      const_cast<uint8_t*>(y_ptr), static_cast<size_t>(ys));
        cv::Mat uv_mat(fb.height / 2, fb.width / 2, CV_8UC2,
                       const_cast<uint8_t*>(uv_ptr), static_cast<size_t>(uvs));
        cv::cvtColorTwoPlane(y_mat, uv_mat, out_bgr, cv::COLOR_YUV2BGR_NV12);
    }
}

void CropZoomBgr(const cv::Mat& src, float zoom, int out_w, int out_h, cv::Mat& dst) {
    const float z = std::max(1.0f, zoom);
    const int cw = std::max(16, static_cast<int>(std::round(static_cast<float>(src.cols) / z)));
    const int ch = std::max(16, static_cast<int>(std::round(static_cast<float>(src.rows) / z)));
    const int x0 = std::max(0, (src.cols - cw) / 2);
    const int y0 = std::max(0, (src.rows - ch) / 2);
    cv::Mat roi = src(cv::Rect(x0, y0, std::min(cw, src.cols - x0), std::min(ch, src.rows - y0)));
    cv::resize(roi, dst, cv::Size(out_w, out_h), 0, 0,
               (roi.cols > out_w) ? cv::INTER_AREA : cv::INTER_LINEAR);
}

}  // namespace

ZoomSatController::ZoomSatController() = default;

float ZoomSatController::ClampZoom(float z) {
    if (z < kMinZoom) return kMinZoom;
    if (z > kMaxZoom) return kMaxZoom;
    return z;
}

CamResult ZoomSatController::SetZoomRatio(float ratio) {
    const float clamped = ClampZoom(ratio);
    const float prev = zoom_ratio_.exchange(clamped, std::memory_order_relaxed);
    if (std::fabs(clamped - prev) >= 0.01f) {
        UMD_LOG(UMD_LOG_ZOOM, "Zoom target updated: %.2fx -> %.2fx", prev, clamped);
    }
    CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Zoom_x100", static_cast<int64_t>(clamped * 100.0f));
    return CAM_RESULT_SUCCESS;
}

CamResult ZoomSatController::SetPowerSaveEnabled(bool enable) {
    power_save_.store(enable, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_ZOOM, "SAT PowerSave mode: %s", enable ? "ENABLED" : "DISABLED");
    return CAM_RESULT_SUCCESS;
}

void ZoomSatController::ResetAlignment() {
    aligner_.Reset();
    UMD_LOG(UMD_LOG_ZOOM, "SAT Online Alignment reset requested");
}

void ZoomSatController::ComputeHandoffParams(const domain::SpatialAlignment& al,
                                             float& out_start,
                                             float& out_end,
                                             float& out_scale) const {
    float s = kDefaultOpticalScale;
    if (al.valid && al.scale >= 1.15f && al.scale <= 4.5f) {
        s = al.scale;
    } else {
        std::lock_guard<std::mutex> lock(state_mtx_);
        s = learned_scale_;
    }
    out_scale = s;
    out_start = std::max(1.15f, s * 0.92f);
    out_end = std::min(kMaxZoom - 0.1f, std::max(out_start + 0.25f, s * 1.12f));
}

domain::SensorPowerMode ZoomSatController::ComputeDesiredPowerMode(
    domain::SensorPowerMode current_mode) const {
    if (!power_save_.load(std::memory_order_relaxed)) {
        return current_mode;
    }

    const float z = zoom_ratio_.load(std::memory_order_relaxed);
    const auto al = aligner_.GetAlignment();
    float h_start = 1.55f, h_end = 1.85f, s = kDefaultOpticalScale;
    ComputeHandoffParams(al, h_start, h_end, s);

    // Early Warm-Up & Hysteresis thresholds (prevents sensor on/off ping-pong)
    const float warmup_tele_on = std::max(1.10f, h_start - 0.25f);
    const float warmup_tele_off = std::max(1.05f, warmup_tele_on - 0.12f);
    const float deep_tele_on = std::min(kMaxZoom - 0.15f, h_end + 0.45f);
    const float deep_tele_off = std::max(h_end + 0.15f, deep_tele_on - 0.20f);

    if (current_mode == domain::SensorPowerMode::SINGLE_WIDE) {
        if (z >= warmup_tele_on) return domain::SensorPowerMode::DUAL_SYNC;
        return domain::SensorPowerMode::SINGLE_WIDE;
    }
    if (current_mode == domain::SensorPowerMode::SINGLE_TELE) {
        if (z <= deep_tele_off) return domain::SensorPowerMode::DUAL_SYNC;
        return domain::SensorPowerMode::SINGLE_TELE;
    }
    // Currently DUAL_SYNC / WARMUP
    if (z <= warmup_tele_off) {
        return domain::SensorPowerMode::SINGLE_WIDE;
    }
    if (z >= deep_tele_on && al.valid) {
        return domain::SensorPowerMode::SINGLE_TELE;
    }
    return domain::SensorPowerMode::DUAL_SYNC;
}

CamResult ZoomSatController::OnSyncedFrame(const domain::SyncedDualFrame& frame, bool force_align) {
    if (!frame.wide.HasValidPixels() || !frame.tele.HasValidPixels()) {
        return CAM_RESULT_SUCCESS;
    }
    CamResult r = aligner_.Update(frame.wide, frame.tele, force_align);
    const auto al = aligner_.GetAlignment();
    if (al.valid && al.scale >= 1.15f && al.scale <= 4.5f) {
        std::lock_guard<std::mutex> lock(state_mtx_);
        learned_scale_ = al.scale;
    }
    return r;
}

CamResult ZoomSatController::RenderZoomJpeg(const domain::SyncedDualFrame& frame,
                                            int out_width,
                                            int out_height,
                                            int jpeg_quality,
                                            std::vector<uint8_t>& out_jpeg,
                                            const ports::IFrameComposer::BgrTileHook& post_hook) const {
    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::RenderZoomJpeg");

    const float z = zoom_ratio_.load(std::memory_order_relaxed);
    const auto al = aligner_.GetAlignment();
    float h_start = 1.55f, h_end = 1.85f, s = kDefaultOpticalScale;
    ComputeHandoffParams(al, h_start, h_end, s);

    const bool has_wide = frame.wide.HasValidPixels() && frame.wide.format == domain::PixelFormat::NV12;
    const bool has_tele = frame.tele.HasValidPixels() && frame.tele.format == domain::PixelFormat::NV12;
    if (!has_wide && !has_tele) {
        return CAM_RESULT_E_NOT_READY;
    }

    float alpha = 0.0f;
    if (!has_wide) {
        alpha = 1.0f;
    } else if (!has_tele) {
        alpha = 0.0f;
    } else if (z <= h_start) {
        alpha = 0.0f;
    } else if (z >= h_end) {
        alpha = 1.0f;
    } else {
        alpha = (z - h_start) / std::max(0.01f, h_end - h_start);
    }

    cv::Mat canvas(out_height, out_width, CV_8UC3);

    if (alpha <= 0.001f) {
        // Pure Wide digital zoom
        cv::Mat wide_bgr;
        Nv12ToBgrZeroCopy(frame.wide, wide_bgr);
        CropZoomBgr(wide_bgr, z, out_width, out_height, canvas);
    } else if (alpha >= 0.999f) {
        // Pure Tele digital zoom (aligned smoothly with optical ratio s)
        cv::Mat tele_bgr;
        Nv12ToBgrZeroCopy(frame.tele, tele_bgr);
        const float tele_z = std::max(1.0f, z / s);
        CropZoomBgr(tele_bgr, tele_z, out_width, out_height, canvas);
    } else {
        // Transition Cross-Fade Zone: warp Tele into exact Wide virtual viewport using A_w2t!
        cv::Mat wide_bgr, tele_bgr;
        Nv12ToBgrZeroCopy(frame.wide, wide_bgr);
        Nv12ToBgrZeroCopy(frame.tele, tele_bgr);

        cv::Mat wide_view;
        CropZoomBgr(wide_bgr, z, out_width, out_height, wide_view);

        cv::Mat tele_view;
        if (al.valid) {
            // Map output canvas (u, v) -> Wide crop (xw, yw) -> Tele (xt, yt) via A_w2t
            const double w_crop_w = static_cast<double>(frame.wide.width) / static_cast<double>(z);
            const double w_crop_h = static_cast<double>(frame.wide.height) / static_cast<double>(z);
            const double x0 = (static_cast<double>(frame.wide.width) - w_crop_w) * 0.5;
            const double y0 = (static_cast<double>(frame.wide.height) - w_crop_h) * 0.5;
            const double sx = w_crop_w / static_cast<double>(out_width);
            const double sy = w_crop_h / static_cast<double>(out_height);

            // Composite M_out2tele = A_w2t * [sx, 0, x0; 0, sy, y0; 0, 0, 1]
            cv::Mat M(2, 3, CV_64F);
            M.at<double>(0, 0) = static_cast<double>(al.affine_w2t[0]) * sx;
            M.at<double>(0, 1) = static_cast<double>(al.affine_w2t[1]) * sy;
            M.at<double>(0, 2) = static_cast<double>(al.affine_w2t[0]) * x0 +
                                 static_cast<double>(al.affine_w2t[1]) * y0 +
                                 static_cast<double>(al.affine_w2t[2]);
            M.at<double>(1, 0) = static_cast<double>(al.affine_w2t[3]) * sx;
            M.at<double>(1, 1) = static_cast<double>(al.affine_w2t[4]) * sy;
            M.at<double>(1, 2) = static_cast<double>(al.affine_w2t[3]) * x0 +
                                 static_cast<double>(al.affine_w2t[4]) * y0 +
                                 static_cast<double>(al.affine_w2t[5]);

            cv::warpAffine(tele_bgr, tele_view, M, cv::Size(out_width, out_height),
                           cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_REPLICATE);
        } else {
            CropZoomBgr(tele_bgr, std::max(1.0f, z / s), out_width, out_height, tele_view);
        }

        cv::addWeighted(wide_view, 1.0 - static_cast<double>(alpha),
                        tele_view, static_cast<double>(alpha), 0.0, canvas);
    }

    if (post_hook && alpha < 0.5f) {
        post_hook(canvas.data, canvas.cols, canvas.rows, static_cast<int>(canvas.step));
    }

    // Compact SAT Zoom HUD bar
    cv::rectangle(canvas, cv::Point(0, 0), cv::Point(out_width, 32),
                  cv::Scalar(16, 18, 22), cv::FILLED);
    const char* active_str = (alpha <= 0.001f) ? "WIDE" : ((alpha >= 0.999f) ? "TELE" : "FUSION");
    char hud[192];
    std::snprintf(hud, sizeof(hud),
                  "SAT ZOOM %.2fx [%s a=%.2f] | Align:%s (s=%.2fx dx=%+.0f dy=%+.0f r=%+.1fd in=%d)",
                  z, active_str, alpha,
                  al.locked ? "LOCKED" : (al.valid ? "HOLD" : "SEARCH"),
                  al.scale, al.dx, al.dy, al.rot_deg, al.inliers);
    cv::putText(canvas, hud, cv::Point(10, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.52,
                al.locked ? cv::Scalar(80, 240, 140) : cv::Scalar(80, 200, 255),
                1, cv::LINE_AA);

    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality};
    if (!cv::imencode(".jpg", canvas, out_jpeg, params)) {
        return CAM_RESULT_E_FAILED;
    }
    return CAM_RESULT_SUCCESS;
}

domain::ZoomSatStats ZoomSatController::GetStats(domain::SensorPowerMode current_power_mode) const {
    domain::ZoomSatStats st{};
    st.zoom_ratio = zoom_ratio_.load(std::memory_order_relaxed);
    st.sat_power_save = power_save_.load(std::memory_order_relaxed);
    st.power_mode = current_power_mode;
    st.alignment = aligner_.GetAlignment();

    float h_start = 1.55f, h_end = 1.85f, s = kDefaultOpticalScale;
    ComputeHandoffParams(st.alignment, h_start, h_end, s);
    st.handoff_zoom = s;

    if (current_power_mode == domain::SensorPowerMode::SINGLE_WIDE) {
        st.blend_alpha = 0.0f;
        st.active_camera = domain::CameraId::WIDE;
    } else if (current_power_mode == domain::SensorPowerMode::SINGLE_TELE) {
        st.blend_alpha = 1.0f;
        st.active_camera = domain::CameraId::TELE;
    } else if (st.zoom_ratio <= h_start) {
        st.blend_alpha = 0.0f;
        st.active_camera = domain::CameraId::WIDE;
    } else if (st.zoom_ratio >= h_end) {
        st.blend_alpha = 1.0f;
        st.active_camera = domain::CameraId::TELE;
    } else {
        st.blend_alpha = (st.zoom_ratio - h_start) / std::max(0.01f, h_end - h_start);
        st.active_camera = (st.blend_alpha >= 0.5f) ? domain::CameraId::TELE : domain::CameraId::WIDE;
    }
    return st;
}

}  // namespace cam::application
