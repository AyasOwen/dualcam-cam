#include "cam_chi/zoom_sat_controller.hpp"

#include <algorithm>
#include <chrono>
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

uint64_t ZoomSatController::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

float ZoomSatController::ClampZoom(float z) {
    if (z < kMinZoom) return kMinZoom;
    if (z > kMaxZoom) return kMaxZoom;
    return z;
}

float ZoomSatController::GetZoomRatio() const noexcept {
    const float tgt = target_zoom_.load(std::memory_order_relaxed);
    const uint32_t dur_ms = smooth_ms_.load(std::memory_order_relaxed);
    if (dur_ms == 0U) {
        return tgt;
    }
    float start_z = tgt;
    uint64_t start_us = 0;
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        start_z = ramp_start_zoom_;
        start_us = ramp_start_us_;
    }
    if (start_us == 0ULL || std::fabs(tgt - start_z) < 0.001f) {
        return tgt;
    }
    const uint64_t now_us = SteadyNowUs();
    const double dur_us = static_cast<double>(dur_ms) * 1000.0;
    const double t = std::min(1.0, std::max(0.0, static_cast<double>(now_us - start_us) / dur_us));
    // Smoothstep S-Curve: S(t) = 3t^2 - 2t^3 (zero velocity at start & end)
    const double s = t * t * (3.0 - 2.0 * t);
    return ClampZoom(static_cast<float>(static_cast<double>(start_z) +
                                        (static_cast<double>(tgt) - static_cast<double>(start_z)) * s));
}

CamResult ZoomSatController::SetZoomRatio(float ratio) {
    const float clamped = ClampZoom(ratio);
    const float cur = GetZoomRatio();
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        ramp_start_zoom_ = cur;
        ramp_start_us_ = SteadyNowUs();
    }
    const float prev_tgt = target_zoom_.exchange(clamped, std::memory_order_relaxed);
    if (std::fabs(clamped - prev_tgt) >= 0.01f) {
        UMD_LOG(UMD_LOG_ZOOM, "Zoom target updated: %.2fx -> %.2fx (cur=%.2fx smooth=%ums)",
                static_cast<double>(prev_tgt), static_cast<double>(clamped),
                static_cast<double>(cur), smooth_ms_.load(std::memory_order_relaxed));
    }
    CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Zoom_x100", static_cast<int64_t>(clamped * 100.0f));
    return CAM_RESULT_SUCCESS;
}

CamResult ZoomSatController::SetSmoothDurationMs(uint32_t smooth_ms) {
    const uint32_t clamped = std::min(2000U, smooth_ms);
    smooth_ms_.store(clamped, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_ZOOM, "SAT S-Curve smooth duration set to %u ms", clamped);
    return CAM_RESULT_SUCCESS;
}

CamResult ZoomSatController::SetAntiGhostEnabled(bool enable) {
    anti_ghost_.store(enable, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_ZOOM, "SAT Anti-Ghosting fusion: %s", enable ? "ENABLED" : "DISABLED");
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

    const float z = target_zoom_.load(std::memory_order_relaxed);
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

CamResult ZoomSatController::BlendTransitionAntiGhost(const cv::Mat& wide_view,
                                                      const cv::Mat& tele_view,
                                                      const cv::Mat& tele_valid_small,
                                                      float global_alpha,
                                                      cv::Mat& out_canvas,
                                                      float* out_ghost_ratio) {
    if (wide_view.empty() || tele_view.empty() || wide_view.size() != tele_view.size() ||
        wide_view.type() != CV_8UC3 || tele_view.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::AntiGhostBlend");
    const int W = wide_view.cols;
    const int H = wide_view.rows;
    const int sw = std::max(32, W / 4);
    const int sh = std::max(18, H / 4);

    // 1. Quarter-res color + Sobel structure discrepancy map (<0.4ms)
    cv::Mat w_small, t_small, w_gray, t_gray;
    cv::resize(wide_view, w_small, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
    cv::resize(tele_view, t_small, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
    cv::cvtColor(w_small, w_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(t_small, t_gray, cv::COLOR_BGR2GRAY);

    // Mean-shift equalize global exposure/tint so only local parallax & occlusion trigger
    const cv::Scalar mean_wb = cv::mean(w_small);
    const cv::Scalar mean_tb = cv::mean(t_small);
    cv::Mat w_bgr_f, t_bgr_f, bgr_abs;
    w_small.convertTo(w_bgr_f, CV_32FC3, 1.0 / 255.0);
    t_small.convertTo(t_bgr_f, CV_32FC3, 1.0 / 255.0);
    t_bgr_f += cv::Scalar((mean_wb[0] - mean_tb[0]) / 255.0,
                          (mean_wb[1] - mean_tb[1]) / 255.0,
                          (mean_wb[2] - mean_tb[2]) / 255.0);
    cv::absdiff(w_bgr_f, t_bgr_f, bgr_abs);
    std::vector<cv::Mat> chs(3);
    cv::split(bgr_abs, chs);
    cv::Mat color_diff = cv::max(chs[0], cv::max(chs[1], chs[2]));

    cv::Mat w_f, t_f;
    w_gray.convertTo(w_f, CV_32F, 1.0 / 255.0);
    t_gray.convertTo(t_f, CV_32F, 1.0 / 255.0);

    cv::Mat wgx, wgy, tgx, tgy, w_mag, t_mag, grad_diff;
    cv::Sobel(w_f, wgx, CV_32F, 1, 0, 3);
    cv::Sobel(w_f, wgy, CV_32F, 0, 1, 3);
    cv::Sobel(t_f, tgx, CV_32F, 1, 0, 3);
    cv::Sobel(t_f, tgy, CV_32F, 0, 1, 3);
    cv::magnitude(wgx, wgy, w_mag);
    cv::magnitude(tgx, tgy, t_mag);
    cv::absdiff(w_mag, t_mag, grad_diff);

    cv::Mat disc = color_diff * 0.70f + grad_diff * 0.30f;
    cv::GaussianBlur(disc, disc, cv::Size(5, 5), 1.2);

    cv::Mat valid_f;
    if (!tele_valid_small.empty() && tele_valid_small.size() == cv::Size(sw, sh)) {
        tele_valid_small.convertTo(valid_f, CV_32F, 1.0 / 255.0);
        cv::GaussianBlur(valid_f, valid_f, cv::Size(7, 7), 1.8);
    } else {
        valid_f = cv::Mat(sh, sw, CV_32F, cv::Scalar(1.0f));
    }

    // 2. Center-priority radial feather + parallax ghost suppression snap toward dominant lens
    cv::Mat alpha_small(sh, sw, CV_32F);
    const float cx = (sw - 1) * 0.5f;
    const float cy = (sh - 1) * 0.5f;
    const float inv_cx = 1.0f / std::max(1.0f, cx);
    const float inv_cy = 1.0f / std::max(1.0f, cy);
    const float dom_tele = (global_alpha >= 0.5f) ? 1.0f : 0.0f;

    int ghost_cells = 0;
    for (int y = 0; y < sh; ++y) {
        const float dy = (static_cast<float>(y) - cy) * inv_cy;
        const float* d_row = disc.ptr<float>(y);
        const float* v_row = valid_f.ptr<float>(y);
        float* a_row = alpha_small.ptr<float>(y);
        for (int x = 0; x < sw; ++x) {
            const float dx = (static_cast<float>(x) - cx) * inv_cx;
            const float r = std::min(1.25f, std::sqrt(dx * dx + dy * dy));
            // Center favors Tele slightly earlier; outer periphery feathers smoothly to Wide
            const float a_rad = std::min(1.0f, std::max(0.0f, global_alpha + 0.22f * (0.55f - r)));

            // Smoothstep ghost suppression weight from discrepancy [0.10 .. 0.30]
            const float d = d_row[x];
            const float gt = std::min(1.0f, std::max(0.0f, (d - 0.10f) / 0.20f));
            const float g = gt * gt * (3.0f - 2.0f * gt);
            if (g > 0.35f) ++ghost_cells;

            // High-discrepancy near-field parallax pixels snap to ONE crisp lens instead of 50/50 ghosting!
            const float a_anti = a_rad * (1.0f - g) + dom_tele * g;
            a_row[x] = std::min(1.0f, std::max(0.0f, a_anti * v_row[x]));
        }
    }

    const float ghost_ratio = static_cast<float>(ghost_cells) / static_cast<float>(sw * sh);
    if (out_ghost_ratio) *out_ghost_ratio = ghost_ratio;

    // 3. Smooth bilinear upsample & per-pixel blend
    cv::Mat alpha_full;
    cv::resize(alpha_small, alpha_full, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);

    out_canvas.create(H, W, CV_8UC3);
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* w_row = wide_view.ptr<cv::Vec3b>(y);
        const cv::Vec3b* t_row = tele_view.ptr<cv::Vec3b>(y);
        const float* a_row = alpha_full.ptr<float>(y);
        cv::Vec3b* o_row = out_canvas.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            const float a = a_row[x];
            const float ia = 1.0f - a;
            o_row[x][0] = static_cast<uint8_t>(w_row[x][0] * ia + t_row[x][0] * a + 0.5f);
            o_row[x][1] = static_cast<uint8_t>(w_row[x][1] * ia + t_row[x][1] * a + 0.5f);
            o_row[x][2] = static_cast<uint8_t>(w_row[x][2] * ia + t_row[x][2] * a + 0.5f);
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult ZoomSatController::RenderZoomJpeg(const domain::SyncedDualFrame& frame,
                                            int out_width,
                                            int out_height,
                                            int jpeg_quality,
                                            std::vector<uint8_t>& out_jpeg,
                                            const ports::IFrameComposer::BgrTileHook& post_hook) const {
    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::RenderZoomJpeg");

    const float z = GetZoomRatio();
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
    float ghost_ratio = 0.0f;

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
        cv::Mat tele_valid_small;
        const int sw = std::max(32, out_width / 4);
        const int sh = std::max(18, out_height / 4);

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

            // Quarter-res valid Tele coverage mask (prevents BORDER_REPLICATE edge smears!)
            cv::Mat Ms = M.clone();
            Ms.at<double>(0, 0) *= static_cast<double>(out_width) / static_cast<double>(sw);
            Ms.at<double>(0, 1) *= static_cast<double>(out_height) / static_cast<double>(sh);
            Ms.at<double>(1, 0) *= static_cast<double>(out_width) / static_cast<double>(sw);
            Ms.at<double>(1, 1) *= static_cast<double>(out_height) / static_cast<double>(sh);
            cv::Mat ones_mask(tele_bgr.rows, tele_bgr.cols, CV_8UC1, cv::Scalar(255));
            cv::warpAffine(ones_mask, tele_valid_small, Ms, cv::Size(sw, sh),
                           cv::INTER_NEAREST | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT, cv::Scalar(0));
        } else {
            CropZoomBgr(tele_bgr, std::max(1.0f, z / s), out_width, out_height, tele_view);
        }

        if (anti_ghost_.load(std::memory_order_relaxed)) {
            (void)BlendTransitionAntiGhost(wide_view, tele_view, tele_valid_small,
                                           alpha, canvas, &ghost_ratio);
            last_ghost_ratio_.store(ghost_ratio, std::memory_order_relaxed);
            CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_GhostRatio_Pct10",
                              static_cast<int64_t>(ghost_ratio * 1000.0f));
            UMD_LOG_VERBOSE(UMD_LOG_ZOOM,
                            "SAT Anti-Ghost blend: z=%.2fx a=%.2f ghostPct=%.1f%%",
                            static_cast<double>(z), static_cast<double>(alpha),
                            static_cast<double>(ghost_ratio * 100.0f));
        } else {
            cv::addWeighted(wide_view, 1.0 - static_cast<double>(alpha),
                            tele_view, static_cast<double>(alpha), 0.0, canvas);
            last_ghost_ratio_.store(0.0f, std::memory_order_relaxed);
        }
    }

    if (post_hook && alpha < 0.5f) {
        post_hook(canvas.data, canvas.cols, canvas.rows, static_cast<int>(canvas.step));
    }

    // Compact SAT Zoom HUD bar
    cv::rectangle(canvas, cv::Point(0, 0), cv::Point(out_width, 32),
                  cv::Scalar(16, 18, 22), cv::FILLED);
    const char* active_str = (alpha <= 0.001f) ? "WIDE" : ((alpha >= 0.999f) ? "TELE" : "FUSION");
    char hud[224];
    std::snprintf(hud, sizeof(hud),
                  "SAT ZOOM %.2fx [%s a=%.2f AG=%s g=%.0f%%] | Align:%s (s=%.2fx dx=%+.0f dy=%+.0f r=%+.1fd in=%d)",
                  static_cast<double>(z), active_str, static_cast<double>(alpha),
                  anti_ghost_.load(std::memory_order_relaxed) ? "ON" : "OFF",
                  static_cast<double>(ghost_ratio * 100.0f),
                  al.locked ? "LOCKED" : (al.valid ? "HOLD" : "SEARCH"),
                  static_cast<double>(al.scale), static_cast<double>(al.dx),
                  static_cast<double>(al.dy), static_cast<double>(al.rot_deg), al.inliers);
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
    st.zoom_ratio = GetZoomRatio();
    st.target_zoom = target_zoom_.load(std::memory_order_relaxed);
    st.smooth_ms = smooth_ms_.load(std::memory_order_relaxed);
    st.anti_ghost_enabled = anti_ghost_.load(std::memory_order_relaxed);
    st.last_ghost_ratio = last_ghost_ratio_.load(std::memory_order_relaxed);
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
