#include "cam_chi/zoom_sat_controller.hpp"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "chi_pixel_utils.hpp"
#include "cam_logger.hpp"

namespace cam::application {

namespace {

constexpr float kMinZoom = 1.0f;
constexpr float kMaxZoomHardCap = 12.0f;
constexpr float kDefaultOpticalScale = 2.45f;

void Nv12ToBgrZeroCopy(const domain::FrameBuffer& fb, cv::Mat& out_bgr) {
    (void)detail::FrameToBgrZeroCopy(fb, out_bgr);
}

void ApplyNoiseGatedSharpen(cv::Mat& img, float digital_zoom, float min_start_zoom,
                            float max_amount, int coring_thresh,
                            cv::Mat* scratch_blur);

struct YuvZoomPostOp {
    bool sharpen{false};
    float sharpen_min_zoom{1.50f};
    float sharpen_max_amt{0.20f};
    int sharpen_coring{9};
    double blur_sigma{0.0};
    bool prefer_linear{false};
    cv::Mat* scratch_y{nullptr};
    cv::Mat* scratch_uv{nullptr};
    cv::Mat* scratch_blur{nullptr};
};

// Zero-copy NV12 ROI crop BEFORE YUV->BGR conversion (optional center offset, pre-upscale zoom refine,
// and fused 1-channel Y-plane upscale/sharpen/blur that is ~3x faster than 3-channel BGR!)
// Returns true if the requested post-op (sharpen/blur) was already fused on the Y-plane.
bool CropZoomNv12ToBgr(const domain::FrameBuffer& fb, float zoom, int out_w, int out_h, cv::Mat& dst,
                       float center_offset_x = 0.0f, float center_offset_y = 0.0f,
                       bool enable_denoise = false, float denoise_start = 1.40f,
                       float denoise_strength = 0.45f, float noise_stress = 0.50f,
                       const YuvZoomPostOp* post_op = nullptr) {
    const float z = std::max(1.0f, zoom);
    int cw = std::max(16, static_cast<int>(std::round(static_cast<float>(fb.width) / z)));
    int ch = std::max(16, static_cast<int>(std::round(static_cast<float>(fb.height) / z)));
    cw = std::min(fb.width, (cw + 1) & ~1);
    ch = std::min(fb.height, (ch + 1) & ~1);
    const int ideal_x0 = static_cast<int>(std::lround((static_cast<float>(fb.width - cw) * 0.5f) + center_offset_x));
    const int ideal_y0 = static_cast<int>(std::lround((static_cast<float>(fb.height - ch) * 0.5f) + center_offset_y));
    int x0 = std::max(0, std::min(fb.width - cw, ideal_x0)) & ~1;
    int y0 = std::max(0, std::min(fb.height - ch, ideal_y0)) & ~1;
    cw = std::min(cw, (fb.width - x0) & ~1);
    ch = std::min(ch, (fb.height - y0) & ~1);

    cv::Mat roi_bgr;
    if (fb.format == domain::PixelFormat::NV12 || fb.format == domain::PixelFormat::NV21) {
        const uint8_t* y_ptr = fb.YPlane() + static_cast<size_t>(y0) * static_cast<size_t>(fb.YStride()) + x0;
        const uint8_t* uv_ptr = fb.UvPlane() + static_cast<size_t>(y0 / 2) * static_cast<size_t>(fb.UvStride()) + x0;
        cv::Mat y_roi(ch, cw, CV_8UC1, const_cast<uint8_t*>(y_ptr), static_cast<size_t>(fb.YStride()));
        cv::Mat uv_roi(ch / 2, cw / 2, CV_8UC2, const_cast<uint8_t*>(uv_ptr), static_cast<size_t>(fb.UvStride()));
        const int cvt_code = (fb.format == domain::PixelFormat::NV21)
                                 ? cv::COLOR_YUV2BGR_NV21
                                 : cv::COLOR_YUV2BGR_NV12;
        const bool want_y_post =
            post_op && ((post_op->sharpen && z >= post_op->sharpen_min_zoom) || post_op->blur_sigma >= 0.20);
        // Fast 1:1 NV12->BGR direct into dst when no denoise, resize, or Y post-op is needed
        if (!(enable_denoise && z >= denoise_start) && !want_y_post && cw == out_w && ch == out_h) {
            cv::cvtColorTwoPlane(y_roi, uv_roi, dst, cvt_code);
            return true;
        }
        // Fast YUV420-first resize (both downscale & upscale) + fused 1-ch Y sharpen/blur BEFORE cvtColor
        if (!(enable_denoise && z >= denoise_start) &&
            out_w >= 2 && out_h >= 2 && (out_w % 2 == 0) && (out_h % 2 == 0)) {
            cv::Mat local_y, local_uv;
            cv::Mat& y_out = (post_op && post_op->scratch_y) ? *post_op->scratch_y : local_y;
            cv::Mat& uv_out = (post_op && post_op->scratch_uv) ? *post_op->scratch_uv : local_uv;
            if (cw == out_w && ch == out_h) {
                y_roi.copyTo(y_out);
                uv_out = uv_roi;
            } else if (cw > out_w && ch > out_h) {
                cv::resize(y_roi, y_out, cv::Size(out_w, out_h), 0, 0, cv::INTER_AREA);
                cv::resize(uv_roi, uv_out, cv::Size(out_w / 2, out_h / 2), 0, 0, cv::INTER_NEAREST);
            } else {
                const bool use_cubic =
                    (!post_op || !post_op->prefer_linear) && (z >= 1.75f && cw <= 720);
                cv::resize(y_roi, y_out, cv::Size(out_w, out_h), 0, 0,
                           use_cubic ? cv::INTER_CUBIC : cv::INTER_LINEAR);
                cv::resize(uv_roi, uv_out, cv::Size(out_w / 2, out_h / 2), 0, 0, cv::INTER_LINEAR);
            }
            if (post_op) {
                if (post_op->blur_sigma >= 0.20) {
                    cv::GaussianBlur(y_out, y_out, cv::Size(3, 3), post_op->blur_sigma);
                }
                if (post_op->sharpen && z >= post_op->sharpen_min_zoom) {
                    ApplyNoiseGatedSharpen(y_out, z, post_op->sharpen_min_zoom,
                                           post_op->sharpen_max_amt, post_op->sharpen_coring,
                                           post_op->scratch_blur);
                }
            }
            cv::cvtColorTwoPlane(y_out, uv_out, dst, cvt_code);
            return true;
        }
        cv::cvtColorTwoPlane(y_roi, uv_roi, roi_bgr, cvt_code);
    } else if (fb.format == domain::PixelFormat::I420) {
        const size_t y_bytes = static_cast<size_t>(cw) * static_cast<size_t>(ch);
        const size_t uv_bytes = y_bytes / 4U;
        std::vector<uint8_t> buf(y_bytes + uv_bytes * 2U);
        const uint8_t* yp = fb.YPlane() + static_cast<size_t>(y0) * static_cast<size_t>(fb.YStride()) + x0;
        const uint8_t* up = fb.UPlane() + static_cast<size_t>(y0 / 2) * static_cast<size_t>(fb.UvStride()) + (x0 / 2);
        const uint8_t* vp = fb.VPlane() + static_cast<size_t>(y0 / 2) * static_cast<size_t>(fb.VStride()) + (x0 / 2);
        cv::Mat(ch, cw, CV_8UC1, const_cast<uint8_t*>(yp), static_cast<size_t>(fb.YStride()))
            .copyTo(cv::Mat(ch, cw, CV_8UC1, buf.data()));
        cv::Mat(ch / 2, cw / 2, CV_8UC1, const_cast<uint8_t*>(up), static_cast<size_t>(fb.UvStride()))
            .copyTo(cv::Mat(ch / 2, cw / 2, CV_8UC1, buf.data() + y_bytes));
        cv::Mat(ch / 2, cw / 2, CV_8UC1, const_cast<uint8_t*>(vp), static_cast<size_t>(fb.VStride()))
            .copyTo(cv::Mat(ch / 2, cw / 2, CV_8UC1, buf.data() + y_bytes + uv_bytes));
        cv::Mat i420(ch * 3 / 2, cw, CV_8UC1, buf.data());
        cv::cvtColor(i420, roi_bgr, cv::COLOR_YUV2BGR_I420);
    } else if (fb.format == domain::PixelFormat::BGRX || fb.format == domain::PixelFormat::RGBA) {
        const size_t step = std::max(static_cast<size_t>(fb.YStride()), static_cast<size_t>(fb.width) * 4U);
        const uint8_t* p = fb.YPlane() + static_cast<size_t>(y0) * step + static_cast<size_t>(x0) * 4U;
        cv::Mat c4_roi(ch, cw, CV_8UC4, const_cast<uint8_t*>(p), step);
        cv::cvtColor(c4_roi, roi_bgr,
                     (fb.format == domain::PixelFormat::RGBA) ? cv::COLOR_RGBA2BGR : cv::COLOR_BGRA2BGR);
    } else {
        const size_t step = std::max(static_cast<size_t>(fb.YStride()), static_cast<size_t>(fb.width) * 3U);
        const uint8_t* p = fb.YPlane() + static_cast<size_t>(y0) * step + static_cast<size_t>(x0) * 3U;
        cv::Mat(ch, cw, CV_8UC3, const_cast<uint8_t*>(p), step).copyTo(roi_bgr);
    }
    if (enable_denoise && z >= denoise_start) {
        (void)ZoomSatController::ApplyZoomDenoiseAndRefine(
            roi_bgr, z, denoise_start, denoise_strength, noise_stress);
    }
    if (roi_bgr.cols == out_w && roi_bgr.rows == out_h) {
        dst = std::move(roi_bgr);
    } else {
        // Use INTER_CUBIC on digital-zoom upscales (crisp edges at ~3x lower CPU cost than
        // 64-tap INTER_LANCZOS4 on 1280x720 live preview!).
        int interp = cv::INTER_LINEAR;
        if (roi_bgr.cols > out_w) {
            interp = cv::INTER_AREA;
        } else if (z >= 1.75f && roi_bgr.cols <= 720) {
            interp = cv::INTER_CUBIC;
        } else if (enable_denoise && z >= denoise_start) {
            interp = cv::INTER_CUBIC;
        }
        cv::resize(roi_bgr, dst, cv::Size(out_w, out_h), 0, 0, interp);
    }
    return false;
}

// Noise-gated coring unsharp mask (supports both 1-ch Y luma and 3-ch BGR):
// sharpens ONLY true edges above noise floor (|orig-blur| > coring), preventing grain amplification!
void ApplyNoiseGatedSharpen(cv::Mat& img, float digital_zoom, float min_start_zoom = 1.50f,
                            float max_amount = 0.22f, int coring_thresh = 7,
                            cv::Mat* scratch_blur = nullptr) {
    if (digital_zoom < min_start_zoom || img.empty() ||
        (img.type() != CV_8UC3 && img.type() != CV_8UC1)) return;
    const float amt = max_amount * std::min(1.0f, (digital_zoom - min_start_zoom + 0.35f) / 1.8f);
    if (amt < 0.03f) return;
    const int amt_q8 = static_cast<int>(std::lround(amt * 256.0f));

    cv::Mat local_blur;
    cv::Mat& blur_im = scratch_blur ? *scratch_blur : local_blur;
    cv::GaussianBlur(img, blur_im, cv::Size(3, 3), 0.85);
    const int rows = img.rows;
    const int n = img.cols * img.channels();
#if defined(__aarch64__)
    const int16x8_t v_thresh = vdupq_n_s16(static_cast<int16_t>(coring_thresh));
    const int16x8_t v_neg_thresh = vdupq_n_s16(static_cast<int16_t>(-coring_thresh));
    const int16x8_t v_amt = vdupq_n_s16(static_cast<int16_t>(amt_q8));
#endif
    for (int y = 0; y < rows; ++y) {
        uint8_t* __restrict__ p = img.ptr<uint8_t>(y);
        const uint8_t* __restrict__ b = blur_im.ptr<uint8_t>(y);
        int i = 0;
#if defined(__aarch64__)
        for (; i + 16 <= n; i += 16) {
            const uint8x16_t vp = vld1q_u8(p + i);
            const uint8x16_t vb = vld1q_u8(b + i);

            auto proc_half = [&](uint8x8_t hp, uint8x8_t hb) -> uint8x8_t {
                const int16x8_t sp = vreinterpretq_s16_u16(vmovl_u8(hp));
                const int16x8_t sb = vreinterpretq_s16_u16(vmovl_u8(hb));
                const int16x8_t d = vsubq_s16(sp, sb);
                const uint16x8_t pos_m = vcgtq_s16(d, v_thresh);
                const uint16x8_t neg_m = vcltq_s16(d, v_neg_thresh);
                const int16x8_t pos_delta = vshrq_n_s16(vmulq_s16(vsubq_s16(d, v_thresh), v_amt), 8);
                const int16x8_t neg_delta = vshrq_n_s16(vmulq_s16(vaddq_s16(d, v_thresh), v_amt), 8);
                const int16x8_t delta = vorrq_s16(
                    vandq_s16(pos_delta, vreinterpretq_s16_u16(pos_m)),
                    vandq_s16(neg_delta, vreinterpretq_s16_u16(neg_m)));
                return vqmovun_s16(vaddq_s16(sp, delta));
            };

            const uint8x8_t out_lo = proc_half(vget_low_u8(vp), vget_low_u8(vb));
            const uint8x8_t out_hi = proc_half(vget_high_u8(vp), vget_high_u8(vb));
            vst1q_u8(p + i, vcombine_u8(out_lo, out_hi));
        }
#endif
        for (; i < n; ++i) {
            const int d = static_cast<int>(p[i]) - static_cast<int>(b[i]);
            if (d > coring_thresh) {
                const int v = static_cast<int>(p[i]) + (((d - coring_thresh) * amt_q8) >> 8);
                p[i] = static_cast<uint8_t>(v > 255 ? 255 : v);
            } else if (d < -coring_thresh) {
                const int v = static_cast<int>(p[i]) + (((d + coring_thresh) * amt_q8) >> 8);
                p[i] = static_cast<uint8_t>(v < 0 ? 0 : v);
            }
        }
    }
}

struct QuarterResPair {
    cv::Mat ws;
    cv::Mat ts;
    cv::Scalar mw;
    cv::Scalar mt;
    bool valid{false};
};

void ApplyBgrLut3(cv::Mat& img, const uint8_t lut[3][256]) {
    const int rows = img.rows;
    const int cols = img.cols;
#if defined(__aarch64__)
    const uint8x16x4_t b0 = vld1q_u8_x4(lut[0] + 0);
    const uint8x16x4_t b1 = vld1q_u8_x4(lut[0] + 64);
    const uint8x16x4_t b2 = vld1q_u8_x4(lut[0] + 128);
    const uint8x16x4_t b3 = vld1q_u8_x4(lut[0] + 192);
    const uint8x16x4_t g0 = vld1q_u8_x4(lut[1] + 0);
    const uint8x16x4_t g1 = vld1q_u8_x4(lut[1] + 64);
    const uint8x16x4_t g2 = vld1q_u8_x4(lut[1] + 128);
    const uint8x16x4_t g3 = vld1q_u8_x4(lut[1] + 192);
    const uint8x16x4_t r0 = vld1q_u8_x4(lut[2] + 0);
    const uint8x16x4_t r1 = vld1q_u8_x4(lut[2] + 64);
    const uint8x16x4_t r2 = vld1q_u8_x4(lut[2] + 128);
    const uint8x16x4_t r3 = vld1q_u8_x4(lut[2] + 192);
    const uint8x16_t v64 = vdupq_n_u8(64);
    auto lut16 = [&](uint8x16_t idx, const uint8x16x4_t& t0, const uint8x16x4_t& t1,
                     const uint8x16x4_t& t2, const uint8x16x4_t& t3) -> uint8x16_t {
        uint8x16_t res = vqtbl4q_u8(t0, idx);
        idx = vsubq_u8(idx, v64);
        res = vqtbx4q_u8(res, t1, idx);
        idx = vsubq_u8(idx, v64);
        res = vqtbx4q_u8(res, t2, idx);
        idx = vsubq_u8(idx, v64);
        res = vqtbx4q_u8(res, t3, idx);
        return res;
    };
#endif
    for (int y = 0; y < rows; ++y) {
        uint8_t* __restrict__ p = img.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        for (; x + 16 <= cols; x += 16) {
            uint8x16x3_t px = vld3q_u8(p);
            px.val[0] = lut16(px.val[0], b0, b1, b2, b3);
            px.val[1] = lut16(px.val[1], g0, g1, g2, g3);
            px.val[2] = lut16(px.val[2], r0, r1, r2, r3);
            vst3q_u8(p, px);
            p += 48;
        }
#endif
        for (; x < cols; ++x) {
            p[0] = lut[0][p[0]];
            p[1] = lut[1][p[1]];
            p[2] = lut[2][p[2]];
            p += 3;
        }
    }
}

// Fast Q16 fixed-point inverse affine bilinear warp with BORDER_REPLICATE (~5-7x faster than
// single-threaded cv::warpAffine on 1280x720 ARM64, zero temporary remap buffers).
void FastWarpAffineBgr(const cv::Mat& src, cv::Mat& dst, const cv::Mat& M, cv::Size dst_size) {
    if (src.empty() || src.type() != CV_8UC3 || dst_size.width <= 0 || dst_size.height <= 0) {
        return;
    }
    const int sw = src.cols;
    const int sh = src.rows;
    const int dw = dst_size.width;
    const int dh = dst_size.height;
    dst.create(dh, dw, CV_8UC3);

    const double m00 = M.at<double>(0, 0);
    const double m01 = M.at<double>(0, 1);
    const double m02 = M.at<double>(0, 2);
    const double m10 = M.at<double>(1, 0);
    const double m11 = M.at<double>(1, 1);
    const double m12 = M.at<double>(1, 2);

    const int64_t step_x = static_cast<int64_t>(std::llround(m00 * 65536.0));
    const int64_t step_y = static_cast<int64_t>(std::llround(m10 * 65536.0));
    const int max_x = sw - 1;
    const int max_y = sh - 1;
    const int64_t max_xq = static_cast<int64_t>(max_x) << 16;
    const int64_t max_yq = static_cast<int64_t>(max_y) << 16;
    const size_t sstep = src.step;
    const uint8_t* sdata = src.data;

    for (int v = 0; v < dh; ++v) {
        int64_t xq = static_cast<int64_t>(std::llround((m01 * static_cast<double>(v) + m02) * 65536.0));
        int64_t yq = static_cast<int64_t>(std::llround((m11 * static_cast<double>(v) + m12) * 65536.0));
        uint8_t* __restrict__ out = dst.ptr<uint8_t>(v);

        const int64_t xq_end = xq + step_x * static_cast<int64_t>(dw - 1);
        const int64_t yq_end = yq + step_y * static_cast<int64_t>(dw - 1);
        const bool row_inside =
            (xq >= 0 && xq < max_xq && xq_end >= 0 && xq_end < max_xq &&
             yq >= 0 && yq < max_yq && yq_end >= 0 && yq_end < max_yq);

        if (row_inside) {
            for (int u = 0; u < dw; ++u) {
                const int ix = static_cast<int>(xq >> 16);
                const int iy = static_cast<int>(yq >> 16);
                const uint32_t fx = static_cast<uint32_t>((xq >> 8) & 0xFF);
                const uint32_t fy = static_cast<uint32_t>((yq >> 8) & 0xFF);
                const uint32_t ifx = 256U - fx;
                const uint32_t ify = 256U - fy;
                const uint32_t w00 = ifx * ify;
                const uint32_t w10 = fx * ify;
                const uint32_t w01 = ifx * fy;
                const uint32_t w11 = fx * fy;
                const uint8_t* p0 = sdata + static_cast<size_t>(iy) * sstep + static_cast<size_t>(ix) * 3U;
                const uint8_t* p1 = p0 + sstep;
                out[0] = static_cast<uint8_t>((p0[0] * w00 + p0[3] * w10 + p1[0] * w01 + p1[3] * w11 + 32768U) >> 16);
                out[1] = static_cast<uint8_t>((p0[1] * w00 + p0[4] * w10 + p1[1] * w01 + p1[4] * w11 + 32768U) >> 16);
                out[2] = static_cast<uint8_t>((p0[2] * w00 + p0[5] * w10 + p1[2] * w01 + p1[5] * w11 + 32768U) >> 16);
                out += 3;
                xq += step_x;
                yq += step_y;
            }
        } else {
            for (int u = 0; u < dw; ++u) {
                const int64_t cx = (xq < 0) ? 0 : ((xq > max_xq) ? max_xq : xq);
                const int64_t cy = (yq < 0) ? 0 : ((yq > max_yq) ? max_yq : yq);
                const int ix0 = static_cast<int>(cx >> 16);
                const int iy0 = static_cast<int>(cy >> 16);
                const int ix1 = (ix0 < max_x) ? (ix0 + 1) : max_x;
                const int iy1 = (iy0 < max_y) ? (iy0 + 1) : max_y;
                const uint32_t fx = static_cast<uint32_t>((cx >> 8) & 0xFF);
                const uint32_t fy = static_cast<uint32_t>((cy >> 8) & 0xFF);
                const uint32_t ifx = 256U - fx;
                const uint32_t ify = 256U - fy;
                const uint32_t w00 = ifx * ify;
                const uint32_t w10 = fx * ify;
                const uint32_t w01 = ifx * fy;
                const uint32_t w11 = fx * fy;
                const uint8_t* r0 = sdata + static_cast<size_t>(iy0) * sstep;
                const uint8_t* r1 = sdata + static_cast<size_t>(iy1) * sstep;
                const uint8_t* p00 = r0 + static_cast<size_t>(ix0) * 3U;
                const uint8_t* p10 = r0 + static_cast<size_t>(ix1) * 3U;
                const uint8_t* p01 = r1 + static_cast<size_t>(ix0) * 3U;
                const uint8_t* p11 = r1 + static_cast<size_t>(ix1) * 3U;
                out[0] = static_cast<uint8_t>((p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11 + 32768U) >> 16);
                out[1] = static_cast<uint8_t>((p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11 + 32768U) >> 16);
                out[2] = static_cast<uint8_t>((p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11 + 32768U) >> 16);
                out += 3;
                xq += step_x;
                yq += step_y;
            }
        }
    }
}

std::vector<cv::Point2d> ClipConvexPolyToRect(const std::vector<cv::Point2d>& in_poly,
                                              double x_max,
                                              double y_max) {
    auto clip_edge = [](const std::vector<cv::Point2d>& poly, auto inside, auto intersect) {
        std::vector<cv::Point2d> out;
        if (poly.empty()) return out;
        out.reserve(poly.size() + 2U);
        cv::Point2d prev = poly.back();
        bool prev_in = inside(prev);
        for (const auto& cur : poly) {
            const bool cur_in = inside(cur);
            if (cur_in) {
                if (!prev_in) out.push_back(intersect(prev, cur));
                out.push_back(cur);
            } else if (prev_in) {
                out.push_back(intersect(prev, cur));
            }
            prev = cur;
            prev_in = cur_in;
        }
        return out;
    };

    std::vector<cv::Point2d> poly = in_poly;
    poly = clip_edge(
        poly,
        [](const cv::Point2d& p) { return p.x >= 0.0; },
        [](const cv::Point2d& a, const cv::Point2d& b) {
            const double t = (0.0 - a.x) / (b.x - a.x);
            return cv::Point2d(0.0, a.y + t * (b.y - a.y));
        });
    poly = clip_edge(
        poly,
        [x_max](const cv::Point2d& p) { return p.x <= x_max; },
        [x_max](const cv::Point2d& a, const cv::Point2d& b) {
            const double t = (x_max - a.x) / (b.x - a.x);
            return cv::Point2d(x_max, a.y + t * (b.y - a.y));
        });
    poly = clip_edge(
        poly,
        [](const cv::Point2d& p) { return p.y >= 0.0; },
        [](const cv::Point2d& a, const cv::Point2d& b) {
            const double t = (0.0 - a.y) / (b.y - a.y);
            return cv::Point2d(a.x + t * (b.x - a.x), 0.0);
        });
    poly = clip_edge(
        poly,
        [y_max](const cv::Point2d& p) { return p.y <= y_max; },
        [y_max](const cv::Point2d& a, const cv::Point2d& b) {
            const double t = (y_max - a.y) / (b.y - a.y);
            return cv::Point2d(a.x + t * (b.x - a.x), y_max);
        });
    return poly;
}

// Rasterize valid Tele FOV mask in quarter-res (sw x sh) via fillConvexPoly (eliminates full-res
// ones_mask allocation + 2nd warpAffine!) and optionally compute 4px-aligned valid overlap bbox.
bool BuildTeleValidMaskAndBbox(const cv::Mat& M,
                               int tele_w,
                               int tele_h,
                               int out_w,
                               int out_h,
                               int sw,
                               int sh,
                               cv::Mat& out_mask_small,
                               cv::Rect* out_roi_full = nullptr) {
    out_mask_small = cv::Mat::zeros(sh, sw, CV_8UC1);
    if (out_roi_full) *out_roi_full = cv::Rect();
    if (tele_w <= 1 || tele_h <= 1 || out_w <= 0 || out_h <= 0 || sw <= 0 || sh <= 0) {
        return false;
    }

    const double m00 = M.at<double>(0, 0);
    const double m01 = M.at<double>(0, 1);
    const double m02 = M.at<double>(0, 2);
    const double m10 = M.at<double>(1, 0);
    const double m11 = M.at<double>(1, 1);
    const double m12 = M.at<double>(1, 2);
    const double det = m00 * m11 - m01 * m10;
    if (std::fabs(det) <= 1e-9) {
        return false;
    }

    const double inv_det = 1.0 / det;
    const double src_x[4] = {0.0, static_cast<double>(tele_w - 1),
                             static_cast<double>(tele_w - 1), 0.0};
    const double src_y[4] = {0.0, 0.0, static_cast<double>(tele_h - 1),
                             static_cast<double>(tele_h - 1)};
    const double scale_u = static_cast<double>(sw) / static_cast<double>(out_w);
    const double scale_v = static_cast<double>(sh) / static_cast<double>(out_h);

    double min_u = 1e12, max_u = -1e12;
    double min_v = 1e12, max_v = -1e12;
    std::vector<cv::Point2d> poly_s(4);
    for (int i = 0; i < 4; ++i) {
        const double dx = src_x[i] - m02;
        const double dy = src_y[i] - m12;
        const double u = (m11 * dx - m01 * dy) * inv_det;
        const double v = (-m10 * dx + m00 * dy) * inv_det;
        min_u = std::min(min_u, u);
        max_u = std::max(max_u, u);
        min_v = std::min(min_v, v);
        max_v = std::max(max_v, v);
        poly_s[static_cast<size_t>(i)] = cv::Point2d(u * scale_u, v * scale_v);
    }

    const auto clipped = ClipConvexPolyToRect(
        poly_s, static_cast<double>(sw - 1), static_cast<double>(sh - 1));
    if (clipped.size() < 3U) {
        return false;
    }

    std::vector<cv::Point> pts;
    pts.reserve(clipped.size());
    for (const auto& p : clipped) {
        pts.emplace_back(
            std::max(0, std::min(sw - 1, static_cast<int>(std::lround(p.x)))),
            std::max(0, std::min(sh - 1, static_cast<int>(std::lround(p.y)))));
    }
    cv::fillConvexPoly(out_mask_small, pts, cv::Scalar(255));

    if (out_roi_full) {
        if (max_u <= 0.0 || min_u >= static_cast<double>(out_w) ||
            max_v <= 0.0 || min_v >= static_cast<double>(out_h)) {
            return false;
        }
        if (out_w == sw * 4 && out_h == sh * 4) {
            // Pad 8 full pixels (2 small pixels) around mapped Tele FOV and align to 4px grid
            // so quarter-res roi_s aligns bit-exact and outer guard band feathers cleanly to 0.
            const int rx0 = std::max(0, (static_cast<int>(std::floor(min_u)) - 8) & ~3);
            const int ry0 = std::max(0, (static_cast<int>(std::floor(min_v)) - 8) & ~3);
            const int rx1 = std::min(out_w, (static_cast<int>(std::ceil(max_u)) + 8 + 3) & ~3);
            const int ry1 = std::min(out_h, (static_cast<int>(std::ceil(max_v)) + 8 + 3) & ~3);
            if (rx1 <= rx0 || ry1 <= ry0) {
                return false;
            }
            *out_roi_full = cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
        } else {
            *out_roi_full = cv::Rect(0, 0, out_w, out_h);
        }
    }
    return true;
}

float ComputeMaskedLumaP05(const cv::Mat& bgr_small, const cv::Mat& mask_small) noexcept {
    if (bgr_small.empty() || bgr_small.type() != CV_8UC3) return -1.0f;
    const bool use_mask = (!mask_small.empty() && mask_small.size() == bgr_small.size() &&
                           mask_small.type() == CV_8UC1);
    uint32_t hist[256] = {0};
    uint32_t cnt = 0;
    for (int y = 0; y < bgr_small.rows; ++y) {
        const uint8_t* p = bgr_small.ptr<uint8_t>(y);
        const uint8_t* mp = use_mask ? mask_small.ptr<uint8_t>(y) : nullptr;
        for (int x = 0; x < bgr_small.cols; ++x) {
            if (mp && mp[x] == 0U) continue;
            const int b = p[x * 3 + 0];
            const int g = p[x * 3 + 1];
            const int r = p[x * 3 + 2];
            const int yv = (29 * b + 150 * g + 77 * r + 128) >> 8;
            ++hist[yv < 0 ? 0 : (yv > 255 ? 255 : yv)];
            ++cnt;
        }
    }
    if (cnt < 32U) return -1.0f;
    const uint32_t target = std::max<uint32_t>(1U, (cnt * 5U) / 100U);
    uint32_t acc = 0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[v];
        if (acc >= target) return static_cast<float>(v);
    }
    return 0.0f;
}

float ComputeCenterRoiLumaP05(const cv::Mat& bgr) noexcept {
    if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.cols < 16 || bgr.rows < 16) return -1.0f;
    // Matches verify_zoom_continuity.py central ROI [18%..82%, 20%..80%] at full-res (stride 2,
    // <0.06ms @ 960x540, ZERO INTER_AREA percentile lifting bias!).
    const int y0 = (bgr.rows * 18) / 100;
    const int y1 = (bgr.rows * 82) / 100;
    const int x0 = (bgr.cols * 20) / 100;
    const int x1 = (bgr.cols * 80) / 100;
    const int step = (bgr.cols >= 640) ? 2 : 1;
    uint32_t hist[256] = {0};
    uint32_t cnt = 0;
    for (int y = y0; y < y1; y += step) {
        const uint8_t* p = bgr.ptr<uint8_t>(y);
        for (int x = x0; x < x1; x += step) {
            const int b = p[x * 3 + 0];
            const int g = p[x * 3 + 1];
            const int r = p[x * 3 + 2];
            const int yv = (29 * b + 150 * g + 77 * r + 128) >> 8;
            ++hist[yv < 0 ? 0 : (yv > 255 ? 255 : yv)];
            ++cnt;
        }
    }
    if (cnt < 32U) return -1.0f;
    const uint32_t target = std::max<uint32_t>(1U, (cnt * 5U) / 100U);
    uint32_t acc = 0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[v];
        if (acc >= target) return static_cast<float>(v);
    }
    return 0.0f;
}

float ComputeNv12CenterP05Bgr(const domain::FrameBuffer& fb,
                              int pct_lo,
                              int pct_hi,
                              const uint8_t* toe_lut) noexcept {
    if (!fb.HasValidPixels() || fb.width < 16 || fb.height < 16) return -1.0f;
    const int x0 = (fb.width * pct_lo) / 100;
    const int x1 = (fb.width * pct_hi) / 100;
    const int y0 = (fb.height * pct_lo) / 100;
    const int y1 = (fb.height * pct_hi) / 100;
    const int sx = std::max(2, (x1 - x0) / 48);
    const int sy = std::max(2, (y1 - y0) / 28);
    const bool is_studio_yuv =
        (fb.format == domain::PixelFormat::NV12 ||
         fb.format == domain::PixelFormat::NV21 ||
         fb.format == domain::PixelFormat::I420);
    uint32_t hist[256] = {0};
    uint32_t cnt = 0;
    for (int y = y0; y < y1; y += sy) {
        for (int x = x0; x < x1; x += sx) {
            int yv = static_cast<int>(detail::SamplePixelLuma(fb, x, y));
            if (is_studio_yuv) {
                yv = static_cast<int>(std::lround(std::max(0.0f, std::min(255.0f, (static_cast<float>(yv) - 16.0f) * 1.16438356f))));
            }
            if (toe_lut) {
                yv = static_cast<int>(toe_lut[yv]);
            }
            ++hist[yv < 0 ? 0 : (yv > 255 ? 255 : yv)];
            ++cnt;
        }
    }
    if (cnt < 32U) return -1.0f;
    const uint32_t target = std::max<uint32_t>(1U, (cnt * 5U) / 100U);
    uint32_t acc = 0;
    for (int v = 0; v < 256; ++v) {
        acc += hist[v];
        if (acc >= target) return static_cast<float>(v);
    }
    return 0.0f;
}

void BuildGammaShadowLut1D(uint8_t out_lut[256], float gamma) noexcept {
    for (int v = 0; v < 256; ++v) {
        if (gamma > 1.015f && v > 0 && v < 128) {
            const int oi = static_cast<int>(std::lround(
                128.0f * std::pow(static_cast<float>(v) / 128.0f, gamma)));
            out_lut[v] = static_cast<uint8_t>(std::max(0, std::min(255, oi)));
        } else {
            out_lut[v] = static_cast<uint8_t>(v);
        }
    }
}

CamResult MatchTransitionToneImpl(cv::Mat& wide_view,
                                  cv::Mat& tele_view,
                                  const cv::Mat& tele_valid_small,
                                  float alpha,
                                  QuarterResPair* qr = nullptr,
                                  const cv::Rect* tele_roi_s = nullptr) {
    if (wide_view.empty() || tele_view.empty() ||
        wide_view.type() != CV_8UC3 || tele_view.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const bool use_qr = (qr && qr->valid);
    if (!use_qr && wide_view.size() != tele_view.size()) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const float a = std::max(0.0f, std::min(1.0f, alpha));
    if (a <= 0.001f || a >= 0.999f) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    cv::Scalar mw, mt;
    if (use_qr) {
        mw = qr->mw;
        mt = qr->mt;
    } else {
        const int sw = std::max(32, wide_view.cols / 4);
        const int sh = std::max(18, wide_view.rows / 4);
        cv::Mat ws, ts;
        cv::resize(wide_view, ws, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        cv::resize(tele_view, ts, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        cv::Mat mask;
        if (!tele_valid_small.empty() && tele_valid_small.size() == cv::Size(sw, sh)) {
            mask = tele_valid_small;
        }
        mw = cv::mean(ws, mask);
        mt = cv::mean(ts, mask);
    }

    auto build_lut = [](const double src_m[3], const double tgt_m[3],
                        uint8_t lut[3][256], double out_g[3]) -> bool {
        bool any = false;
        for (int c = 0; c < 3; ++c) {
            double g = 1.0;
            if (src_m[c] >= 12.0 && tgt_m[c] >= 12.0) {
                g = std::max(0.75, std::min(1.32, tgt_m[c] / src_m[c]));
            }
            out_g[c] = g;
            if (std::fabs(g - 1.0) >= 0.012) any = true;
            for (int v = 0; v < 256; ++v) {
                const int out = static_cast<int>(std::lround(static_cast<double>(v) * g));
                lut[c][v] = static_cast<uint8_t>(std::max(0, std::min(255, out)));
            }
        }
        return any;
    };

    const double w_arr[3] = {mw[0], mw[1], mw[2]};
    const double t_arr[3] = {mt[0], mt[1], mt[2]};
    double tgt[3];
    for (int c = 0; c < 3; ++c) {
        tgt[c] = (1.0 - static_cast<double>(a)) * w_arr[c] + static_cast<double>(a) * t_arr[c];
    }

    uint8_t lut_w[3][256];
    uint8_t lut_t[3][256];
    double gw[3] = {1.0, 1.0, 1.0};
    double gt[3] = {1.0, 1.0, 1.0};
    const bool apply_w = build_lut(w_arr, tgt, lut_w, gw);
    const bool apply_t = build_lut(t_arr, tgt, lut_t, gt);

    if (apply_w) {
        ApplyBgrLut3(wide_view, lut_w);
        if (use_qr && !qr->ws.empty()) {
            ApplyBgrLut3(qr->ws, lut_w);
            for (int c = 0; c < 3; ++c) {
                qr->mw[c] = std::min(255.0, qr->mw[c] * gw[c]);
            }
        }
    }
    if (apply_t) {
        ApplyBgrLut3(tele_view, lut_t);
        if (use_qr && !qr->ts.empty()) {
            if (tele_roi_s && tele_roi_s->width > 0 && tele_roi_s->height > 0) {
                cv::Mat ts_sub = qr->ts(*tele_roi_s);
                ApplyBgrLut3(ts_sub, lut_t);
            } else {
                ApplyBgrLut3(qr->ts, lut_t);
            }
            for (int c = 0; c < 3; ++c) {
                qr->mt[c] = std::min(255.0, qr->mt[c] * gt[c]);
            }
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult BlendCenterFeatheredFusionImpl(const cv::Mat& wide_view,
                                         const cv::Mat& tele_roi,
                                         const cv::Rect& roi,
                                         const cv::Mat& tele_valid_small,
                                         float peak_weight,
                                         const QuarterResPair* qr,
                                         cv::Mat& out_canvas) {
    if (wide_view.empty() || tele_roi.empty() ||
        wide_view.type() != CV_8UC3 || tele_roi.type() != CV_8UC3 ||
        roi.x < 0 || roi.y < 0 || roi.width <= 0 || roi.height <= 0 ||
        roi.x + roi.width > wide_view.cols || roi.y + roi.height > wide_view.rows ||
        tele_roi.cols != roi.width || tele_roi.rows != roi.height) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const float pw = std::max(0.0f, std::min(0.85f, peak_weight));
    if (pw <= 0.01f || tele_valid_small.empty()) {
        if (&out_canvas != &wide_view) {
            wide_view.copyTo(out_canvas);
        }
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    const int W = wide_view.cols;
    const int H = wide_view.rows;
    const int sw = tele_valid_small.cols;
    const int sh = tele_valid_small.rows;
    const bool is_full_roi = (roi.x == 0 && roi.y == 0 && roi.width == W && roi.height == H);

    // 1. Erode outer border (~10% of valid width) + wide Gaussian feather for zero outer-box seam
    const int k_er = std::max(3, (sw / 12) | 1);
    cv::Mat eroded;
    cv::erode(tele_valid_small, eroded,
              cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k_er, k_er)));
    const int k_bl = std::max(9, (sw / 5) | 1);
    cv::Mat feather_u8;
    cv::GaussianBlur(eroded, feather_u8, cv::Size(k_bl, k_bl), static_cast<double>(k_bl) * 0.35);

    // 2. Strict color + Sobel gradient parallax hard-rejection (reuse shared quarter-res pair if given)
    cv::Mat w_s, t_s;
    cv::Scalar mw, mt;
    if (qr && qr->valid && qr->ws.size() == cv::Size(sw, sh) && qr->ts.size() == cv::Size(sw, sh)) {
        w_s = qr->ws;
        t_s = qr->ts;
        mw = qr->mw;
        mt = qr->mt;
    } else {
        cv::resize(wide_view, w_s, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        if (is_full_roi) {
            cv::resize(tele_roi, t_s, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        } else if (W == sw * 4 && H == sh * 4) {
            w_s.copyTo(t_s);
            const cv::Rect roi_s(roi.x / 4, roi.y / 4, roi.width / 4, roi.height / 4);
            cv::Mat ts_sub;
            cv::resize(tele_roi, ts_sub, roi_s.size(), 0, 0, cv::INTER_AREA);
            ts_sub.copyTo(t_s(roi_s));
        } else {
            return CAM_RESULT_E_INVALID_PARAM;
        }
        mw = cv::mean(w_s, tele_valid_small);
        mt = cv::mean(t_s, tele_valid_small);
    }

    cv::Mat w_gray, t_gray;
    cv::cvtColor(w_s, w_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(t_s, t_gray, cv::COLOR_BGR2GRAY);

    // Mean-aligned per-channel absdiff so minor exposure/tint difference never false-triggers
    cv::Mat wf3, tf3, bgr_abs, color_diff;
    w_s.convertTo(wf3, CV_32FC3, 1.0 / 255.0);
    t_s.convertTo(tf3, CV_32FC3, 1.0 / 255.0);
    tf3 += cv::Scalar((mw[0] - mt[0]) / 255.0, (mw[1] - mt[1]) / 255.0, (mw[2] - mt[2]) / 255.0);
    cv::absdiff(wf3, tf3, bgr_abs);
    std::vector<cv::Mat> chs(3);
    cv::split(bgr_abs, chs);
    cv::max(chs[0], chs[1], color_diff);
    cv::max(color_diff, chs[2], color_diff);

    cv::Mat wf, tf, wgx, wgy, tgx, tgy, wmag, tmag, gdiff, disc;
    w_gray.convertTo(wf, CV_32F, 1.0 / 255.0);
    t_gray.convertTo(tf, CV_32F, 1.0 / 255.0);
    cv::Sobel(wf, wgx, CV_32F, 1, 0, 3);
    cv::Sobel(wf, wgy, CV_32F, 0, 1, 3);
    cv::Sobel(tf, tgx, CV_32F, 1, 0, 3);
    cv::Sobel(tf, tgy, CV_32F, 0, 1, 3);
    cv::magnitude(wgx, wgy, wmag);
    cv::magnitude(tgx, tgy, tmag);
    cv::absdiff(wmag, tmag, gdiff);

    cv::addWeighted(color_diff, 0.55, gdiff, 0.45, 0.0, disc);
    static const cv::Mat k_dil = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::dilate(disc, disc, k_dil);
    cv::GaussianBlur(disc, disc, cv::Size(5, 5), 1.0);

    cv::Mat mask_s(sh, sw, CV_8UC1);
    for (int y = 0; y < sh; ++y) {
        const uint8_t* f_row = feather_u8.ptr<uint8_t>(y);
        const float* d_row = disc.ptr<float>(y);
        uint8_t* m_row = mask_s.ptr<uint8_t>(y);
        for (int x = 0; x < sw; ++x) {
            const float fv = static_cast<float>(f_row[x]) * (1.0f / 255.0f);
            if (fv <= 0.005f) {
                m_row[x] = 0;
                continue;
            }
            const float dv = d_row[x];
            float ghost_keep = 1.0f;
            if (dv > 0.06f) {
                ghost_keep = std::max(0.0f, 1.0f - (dv - 0.06f) / 0.08f);
            }
            const int w_u8 = static_cast<int>(std::lround(fv * ghost_keep * pw * 255.0f));
            m_row[x] = static_cast<uint8_t>(std::max(0, std::min(255, w_u8)));
        }
    }

    cv::Mat mask_roi;
    if (is_full_roi) {
        cv::resize(mask_s, mask_roi, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);
    } else {
        const cv::Rect roi_s(roi.x / 4, roi.y / 4, roi.width / 4, roi.height / 4);
        cv::Mat mask_sub = mask_s(roi_s).clone();
        // Smoothly zero the 2-small-pixel outer guard band (already outside Tele FOV) on
        // interior ROI edges so ROI-scoped blending has zero boundary discontinuity.
        if (roi_s.y > 0 && mask_sub.rows >= 2) {
            mask_sub.row(0).setTo(0);
            mask_sub.row(1) *= 0.5;
        }
        if (roi_s.y + roi_s.height < sh && mask_sub.rows >= 2) {
            mask_sub.row(mask_sub.rows - 1).setTo(0);
            mask_sub.row(mask_sub.rows - 2) *= 0.5;
        }
        if (roi_s.x > 0 && mask_sub.cols >= 2) {
            mask_sub.col(0).setTo(0);
            mask_sub.col(1) *= 0.5;
        }
        if (roi_s.x + roi_s.width < sw && mask_sub.cols >= 2) {
            mask_sub.col(mask_sub.cols - 1).setTo(0);
            mask_sub.col(mask_sub.cols - 2) *= 0.5;
        }
        cv::resize(mask_sub, mask_roi, roi.size(), 0, 0, cv::INTER_LINEAR);
    }

    // 3. High-Frequency Optical Detail Transfer via 2x downscale + 3x3 GaussianBlur + 2x upscale
    //    (equivalent cutoff to full-res 7x7 sigma=1.8 at ~1/6 the CPU cost, scoped strictly to roi).
    cv::Mat tele_lp;
    if (roi.width >= 8 && roi.height >= 8) {
        cv::Mat tele_half, tele_half_blur;
        cv::resize(tele_roi, tele_half, cv::Size(roi.width / 2, roi.height / 2), 0, 0, cv::INTER_AREA);
        cv::GaussianBlur(tele_half, tele_half_blur, cv::Size(3, 3), 0.9);
        cv::resize(tele_half_blur, tele_lp, roi.size(), 0, 0, cv::INTER_LINEAR);
    } else {
        cv::GaussianBlur(tele_roi, tele_lp, cv::Size(3, 3), 0.9);
    }

    const bool in_place = (&out_canvas == &wide_view);
    if (!in_place) {
        if (is_full_roi) {
            out_canvas.create(H, W, CV_8UC3);
        } else {
            wide_view.copyTo(out_canvas);
        }
    }

    const int rw = roi.width;
    const int rh = roi.height;
    for (int y = 0; y < rh; ++y) {
        const uint8_t* __restrict__ w_row = wide_view.ptr<uint8_t>(roi.y + y) + roi.x * 3;
        const uint8_t* __restrict__ t_row = tele_roi.ptr<uint8_t>(y);
        const uint8_t* __restrict__ lp_row = tele_lp.ptr<uint8_t>(y);
        const uint8_t* __restrict__ m_row = mask_roi.ptr<uint8_t>(y);
        uint8_t* __restrict__ o_row = out_canvas.ptr<uint8_t>(roi.y + y) + roi.x * 3;
        int x = 0;
#if defined(__aarch64__)
        for (; x + 16 <= rw; x += 16) {
            const uint8x16_t au = vld1q_u8(m_row + x);
            const uint8x16_t au7 = vshrq_n_u8(au, 7);
            const uint16x8_t a_lo = vaddq_u16(vmovl_u8(vget_low_u8(au)), vmovl_u8(vget_low_u8(au7)));
            const uint16x8_t a_hi = vaddq_u16(vmovl_u8(vget_high_u8(au)), vmovl_u8(vget_high_u8(au7)));
            const int16x8_t sa_lo = vreinterpretq_s16_u16(a_lo);
            const int16x8_t sa_hi = vreinterpretq_s16_u16(a_hi);

            const uint8x16x3_t wp = vld3q_u8(w_row + x * 3);
            const uint8x16x3_t tp = vld3q_u8(t_row + x * 3);
            const uint8x16x3_t lp = vld3q_u8(lp_row + x * 3);

            auto blend_hp = [&](uint8x16_t w16, uint8x16_t t16, uint8x16_t l16) -> uint8x16_t {
                auto half = [](uint8x8_t w8, uint8x8_t t8, uint8x8_t l8, int16x8_t a8) -> uint8x8_t {
                    const int16x8_t d = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(t8)),
                                                  vreinterpretq_s16_u16(vmovl_u8(l8)));
                    const int32x4_t p0 = vshrq_n_s32(vmull_s16(vget_low_s16(d), vget_low_s16(a8)), 8);
                    const int32x4_t p1 = vshrq_n_s32(vmull_s16(vget_high_s16(d), vget_high_s16(a8)), 8);
                    const int16x8_t delta = vcombine_s16(vmovn_s32(p0), vmovn_s32(p1));
                    const int16x8_t w_s = vreinterpretq_s16_u16(vmovl_u8(w8));
                    return vqmovun_s16(vaddq_s16(w_s, delta));
                };
                return vcombine_u8(half(vget_low_u8(w16), vget_low_u8(t16), vget_low_u8(l16), sa_lo),
                                   half(vget_high_u8(w16), vget_high_u8(t16), vget_high_u8(l16), sa_hi));
            };

            uint8x16x3_t out;
            out.val[0] = blend_hp(wp.val[0], tp.val[0], lp.val[0]);
            out.val[1] = blend_hp(wp.val[1], tp.val[1], lp.val[1]);
            out.val[2] = blend_hp(wp.val[2], tp.val[2], lp.val[2]);
            vst3q_u8(o_row + x * 3, out);
        }
#endif
        for (; x < rw; ++x) {
            const int au = static_cast<int>(m_row[x]);
            const int c = x * 3;
            if (au == 0) {
                if (!in_place) {
                    o_row[c + 0] = w_row[c + 0];
                    o_row[c + 1] = w_row[c + 1];
                    o_row[c + 2] = w_row[c + 2];
                }
            } else {
                const int a = au + (au >> 7);  // 0..256
                const int db = static_cast<int>(t_row[c + 0]) - static_cast<int>(lp_row[c + 0]);
                const int dg = static_cast<int>(t_row[c + 1]) - static_cast<int>(lp_row[c + 1]);
                const int dr = static_cast<int>(t_row[c + 2]) - static_cast<int>(lp_row[c + 2]);
                const int ob = static_cast<int>(w_row[c + 0]) + ((db * a) >> 8);
                const int og = static_cast<int>(w_row[c + 1]) + ((dg * a) >> 8);
                const int or_ = static_cast<int>(w_row[c + 2]) + ((dr * a) >> 8);
                o_row[c + 0] = static_cast<uint8_t>(std::max(0, std::min(255, ob)));
                o_row[c + 1] = static_cast<uint8_t>(std::max(0, std::min(255, og)));
                o_row[c + 2] = static_cast<uint8_t>(std::max(0, std::min(255, or_)));
            }
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult BlendTransitionAntiGhostImpl(const cv::Mat& wide_view,
                                       const cv::Mat& tele_view,
                                       const cv::Mat& tele_valid_small,
                                       float global_alpha,
                                       const QuarterResPair* qr,
                                       cv::Mat& out_canvas,
                                       float* out_ghost_ratio) {
    if (wide_view.empty() || tele_view.empty() || wide_view.size() != tele_view.size() ||
        wide_view.type() != CV_8UC3 || tele_view.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::AntiGhostBlend");
    const int W = wide_view.cols;
    const int H = wide_view.rows;
    const bool has_valid_mask = (!tele_valid_small.empty() && tele_valid_small.type() == CV_8UC1);
    const int sw = has_valid_mask ? tele_valid_small.cols : std::min(160, std::max(32, W / 4));
    const int sh = has_valid_mask ? tele_valid_small.rows : std::min(90, std::max(18, H / 4));

    // 1. Quarter-res color + Sobel structure discrepancy map (reuse shared quarter-res pair if given)
    cv::Mat w_small, t_small, w_gray, t_gray;
    cv::Scalar mean_wb, mean_tb;
    if (qr && qr->valid && qr->ws.size() == cv::Size(sw, sh) && qr->ts.size() == cv::Size(sw, sh)) {
        w_small = qr->ws;
        t_small = qr->ts;
        mean_wb = qr->mw;
        mean_tb = qr->mt;
    } else {
        cv::resize(wide_view, w_small, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        cv::resize(tele_view, t_small, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
        mean_wb = cv::mean(w_small);
        mean_tb = cv::mean(t_small);
    }
    cv::cvtColor(w_small, w_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(t_small, t_gray, cv::COLOR_BGR2GRAY);

    // Mean-shift equalize global exposure/tint so only local parallax & occlusion trigger
    cv::Mat w_bgr_f, t_bgr_f, bgr_abs, color_diff;
    w_small.convertTo(w_bgr_f, CV_32FC3, 1.0 / 255.0);
    t_small.convertTo(t_bgr_f, CV_32FC3, 1.0 / 255.0);
    t_bgr_f += cv::Scalar((mean_wb[0] - mean_tb[0]) / 255.0,
                          (mean_wb[1] - mean_tb[1]) / 255.0,
                          (mean_wb[2] - mean_tb[2]) / 255.0);
    cv::absdiff(w_bgr_f, t_bgr_f, bgr_abs);
    std::vector<cv::Mat> chs(3);
    cv::split(bgr_abs, chs);
    cv::max(chs[0], chs[1], color_diff);
    cv::max(color_diff, chs[2], color_diff);

    cv::Mat w_f, t_f, wgx, wgy, tgx, tgy, w_mag, t_mag, grad_diff, disc;
    w_gray.convertTo(w_f, CV_32F, 1.0 / 255.0);
    t_gray.convertTo(t_f, CV_32F, 1.0 / 255.0);

    cv::Sobel(w_f, wgx, CV_32F, 1, 0, 3);
    cv::Sobel(w_f, wgy, CV_32F, 0, 1, 3);
    cv::Sobel(t_f, tgx, CV_32F, 1, 0, 3);
    cv::Sobel(t_f, tgy, CV_32F, 0, 1, 3);
    cv::magnitude(wgx, wgy, w_mag);
    cv::magnitude(tgx, tgy, t_mag);
    cv::absdiff(w_mag, t_mag, grad_diff);

    cv::addWeighted(color_diff, 0.70, grad_diff, 0.30, 0.0, disc);
    cv::GaussianBlur(disc, disc, cv::Size(5, 5), 1.2);

    cv::Mat eroded_valid, valid_f;
    if (has_valid_mask && tele_valid_small.size() == cv::Size(sw, sh)) {
        static const cv::Mat k5 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        cv::erode(tele_valid_small, eroded_valid, k5);
        eroded_valid.convertTo(valid_f, CV_32F, 1.0 / 255.0);
        cv::GaussianBlur(valid_f, valid_f, cv::Size(7, 7), 1.6);
        for (int y = 0; y < sh; ++y) {
            const uint8_t* raw_v = tele_valid_small.ptr<uint8_t>(y);
            float* vf = valid_f.ptr<float>(y);
            for (int x = 0; x < sw; ++x) {
                if (raw_v[x] == 0U) vf[x] = 0.0f;
            }
        }
    } else {
        valid_f.create(sh, sw, CV_32F);
        valid_f.setTo(cv::Scalar(1.0f));
    }

    // 2. Center-priority radial feather + parallax ghost suppression snap toward dominant lens
    cv::Mat alpha_small_u8(sh, sw, CV_8UC1);
    cv::Mat alpha_full_u8;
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
        uint8_t* a_row = alpha_small_u8.ptr<uint8_t>(y);
        for (int x = 0; x < sw; ++x) {
            const float dx = (static_cast<float>(x) - cx) * inv_cx;
            const float r = std::min(1.25f, std::sqrt(dx * dx + dy * dy));
            const float a_rad = std::min(1.0f, std::max(0.0f, global_alpha + 0.22f * (0.55f - r)));

            const float d = d_row[x];
            const float gt = std::min(1.0f, std::max(0.0f, (d - 0.10f) / 0.20f));
            const float g = gt * gt * (3.0f - 2.0f * gt);
            if (g > 0.35f) ++ghost_cells;

            const float a_anti = a_rad * (1.0f - g) + dom_tele * g;
            const float a_final = std::min(1.0f, std::max(0.0f, a_anti * v_row[x]));
            a_row[x] = static_cast<uint8_t>(a_final * 255.0f + 0.5f);
        }
    }

    const float ghost_ratio = static_cast<float>(ghost_cells) / static_cast<float>(sw * sh);
    if (out_ghost_ratio) *out_ghost_ratio = ghost_ratio;

    // 3. Fast uint8 bilinear upsample (4x lower bandwidth) & integer fixed-point blend
    cv::resize(alpha_small_u8, alpha_full_u8, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);

    out_canvas.create(H, W, CV_8UC3);
#if defined(__aarch64__)
    const uint16x8_t v_256_ag = vdupq_n_u16(256);
#endif
    for (int y = 0; y < H; ++y) {
        const uint8_t* __restrict__ w_row = wide_view.ptr<uint8_t>(y);
        const uint8_t* __restrict__ t_row = tele_view.ptr<uint8_t>(y);
        const uint8_t* __restrict__ a_row = alpha_full_u8.ptr<uint8_t>(y);
        uint8_t* __restrict__ o_row = out_canvas.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        for (; x + 16 <= W; x += 16) {
            const uint8x16_t au = vld1q_u8(a_row + x);
            const uint8x16_t au7 = vshrq_n_u8(au, 7);
            const uint16x8_t a_lo = vaddq_u16(vmovl_u8(vget_low_u8(au)), vmovl_u8(vget_low_u8(au7)));
            const uint16x8_t a_hi = vaddq_u16(vmovl_u8(vget_high_u8(au)), vmovl_u8(vget_high_u8(au7)));
            const uint16x8_t ia_lo = vsubq_u16(v_256_ag, a_lo);
            const uint16x8_t ia_hi = vsubq_u16(v_256_ag, a_hi);

            const uint8x16x3_t wp = vld3q_u8(w_row + x * 3);
            const uint8x16x3_t tp = vld3q_u8(t_row + x * 3);

            auto blend_ch = [&](uint8x16_t w16, uint8x16_t t16) -> uint8x16_t {
                const uint16x8_t lo = vmlaq_u16(vmulq_u16(vmovl_u8(vget_low_u8(w16)), ia_lo),
                                                vmovl_u8(vget_low_u8(t16)), a_lo);
                const uint16x8_t hi = vmlaq_u16(vmulq_u16(vmovl_u8(vget_high_u8(w16)), ia_hi),
                                                vmovl_u8(vget_high_u8(t16)), a_hi);
                return vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8));
            };

            uint8x16x3_t out;
            out.val[0] = blend_ch(wp.val[0], tp.val[0]);
            out.val[1] = blend_ch(wp.val[1], tp.val[1]);
            out.val[2] = blend_ch(wp.val[2], tp.val[2]);
            vst3q_u8(o_row + x * 3, out);
        }
#endif
        for (; x < W; ++x) {
            const uint32_t au = a_row[x];
            const uint32_t a = au + (au >> 7);  // exact 0->0, 255->256 fixed-point scale
            const uint32_t ia = 256U - a;
            const int c = x * 3;
            o_row[c + 0] = static_cast<uint8_t>((w_row[c + 0] * ia + t_row[c + 0] * a + 128U) >> 8);
            o_row[c + 1] = static_cast<uint8_t>((w_row[c + 1] * ia + t_row[c + 1] * a + 128U) >> 8);
            o_row[c + 2] = static_cast<uint8_t>((w_row[c + 2] * ia + t_row[c + 2] * a + 128U) >> 8);
        }
    }
    return CAM_RESULT_SUCCESS;
}

}  // namespace

ZoomSatController::ZoomSatController() = default;

uint64_t ZoomSatController::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

float ZoomSatController::ClampZoom(float z) const noexcept {
    const float max_z = max_zoom_.load(std::memory_order_relaxed);
    if (z < kMinZoom) return kMinZoom;
    if (z > max_z) return max_z;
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
    const uint64_t now_us = SteadyNowUs();
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        ramp_start_zoom_ = cur;
        ramp_start_us_ = now_us;
    }
    const float prev_tgt = target_zoom_.exchange(clamped, std::memory_order_relaxed);
    if (std::fabs(clamped - prev_tgt) >= 0.01f) {
        last_zoom_change_us_.store(now_us, std::memory_order_relaxed);
        UMD_LOG(UMD_LOG_ZOOM, "Zoom target updated: %.2fx -> %.2fx (cur=%.2fx smooth=%ums)",
                static_cast<double>(prev_tgt), static_cast<double>(clamped),
                static_cast<double>(cur), smooth_ms_.load(std::memory_order_relaxed));
    }
    CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_Zoom_x100", static_cast<int64_t>(clamped * 100.0f));
    return CAM_RESULT_SUCCESS;
}

bool ZoomSatController::IsZoomActivelyChanging(uint32_t hold_ms) const noexcept {
    const uint32_t base_cd = cooldown_ms_.load(std::memory_order_relaxed);
    if (base_cd == 0U || hold_ms == 0U) return false;
    const uint64_t last_us = last_zoom_change_us_.load(std::memory_order_relaxed);
    if (last_us == 0ULL) return false;
    const uint64_t now_us = SteadyNowUs();
    const uint64_t eff_hold_us =
        static_cast<uint64_t>(std::min(hold_ms, base_cd)) * 1000ULL;
    return (now_us >= last_us) && ((now_us - last_us) < eff_hold_us);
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

CamResult ZoomSatController::SetColorMatchEnabled(bool enable) {
    color_match_.store(enable, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_ZOOM, "SAT Fusion Color/Luma Matching: %s", enable ? "ENABLED" : "DISABLED");
    return CAM_RESULT_SUCCESS;
}

CamResult ZoomSatController::SetZoomDenoiseEnabled(bool enable) {
    zoom_denoise_.store(enable, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_ZOOM, "SAT Pre-Upscale Zoom Denoise: %s", enable ? "ENABLED" : "DISABLED");
    return CAM_RESULT_SUCCESS;
}

void ZoomSatController::SetZoomDenoiseParams(float start_dz, float strength) noexcept {
    zoom_denoise_start_.store(std::max(1.05f, std::min(4.0f, start_dz)), std::memory_order_relaxed);
    zoom_denoise_strength_.store(std::max(0.0f, std::min(1.0f, strength)), std::memory_order_relaxed);
}

float ZoomSatController::SolveShadowToeGamma(float wide_p05_bgr,
                                             float tele_p05_bgr,
                                             float max_gamma) noexcept {
    const float cap_g = std::max(1.0f, std::min(3.5f, max_gamma));
    if (wide_p05_bgr < 0.0f || tele_p05_bgr <= wide_p05_bgr + 1.0f || tele_p05_bgr >= 124.0f) {
        return 1.0f;
    }
    const float tgt = std::max(2.0f, std::min(122.0f, wide_p05_bgr));
    const float tele_u = std::max(2.0f / 128.0f, std::min(124.0f / 128.0f, tele_p05_bgr / 128.0f));
    const float tgt_u = std::max(1.0f / 128.0f, std::min(tele_u, tgt / 128.0f));
    const float g = std::log(tgt_u) / std::log(tele_u);
    return std::max(1.0f, std::min(cap_g, g));
}

void ZoomSatController::ComputeAlignedShadowToeStrengths(float wide_p05,
                                                         float tele_p05,
                                                         float max_strength,
                                                         float& out_wide_eff,
                                                         float& out_tele_eff) noexcept {
    const float toe_max = std::max(0.0f, std::min(1.0f, max_strength));
    const float wide_haze = (wide_p05 > 1.0f)
                                ? std::max(0.0f, std::min(1.0f, (wide_p05 - 26.0f) / 30.0f))
                                : 0.60f;
    out_wide_eff = toe_max * wide_haze;

    if (wide_p05 <= 1.0f || tele_p05 <= 1.0f) {
        const float tele_haze = (tele_p05 > 1.0f)
                                    ? std::max(0.0f, std::min(1.0f, (tele_p05 - 20.0f) / 22.0f))
                                    : wide_haze;
        out_tele_eff = std::min(0.95f, toe_max * 1.65f) * tele_haze;
        return;
    }

    // Target shadow floor is Wide's post-ShadowToe p05 (matching Wide 1.80x handoff baseline)
    const float wide_u = std::max(1.0f / 128.0f, std::min(127.0f / 128.0f, wide_p05 / 128.0f));
    const float target_p05 = (wide_p05 < 128.0f)
                                 ? (128.0f * std::pow(wide_u, 1.0f + 1.05f * out_wide_eff))
                                 : wide_p05;

    // Analytically solve tele_eff so BuildShadowToeLut(tele_eff)[tele_p05] == target_p05
    if (tele_p05 <= target_p05 + 0.5f || tele_p05 >= 126.0f || target_p05 < 4.0f) {
        out_tele_eff = 0.0f;
        return;
    }
    const float tele_u = std::max(1.0f / 128.0f, std::min(126.0f / 128.0f, tele_p05 / 128.0f));
    const float tgt_u = std::max(1.0f / 128.0f, std::min(tele_u, target_p05 / 128.0f));
    const float gamma_needed = std::log(tgt_u) / std::log(tele_u);
    const float solved_eff = (gamma_needed - 1.0f) / 1.05f;
    out_tele_eff = std::max(0.0f, std::min(1.0f, solved_eff));
}

void ZoomSatController::SetShadowToeParams(bool enable, float wide_eff_strength, float tele_eff_strength) noexcept {
    const float w_clamped = std::max(0.0f, std::min(1.0f, wide_eff_strength));
    const float t_clamped = (tele_eff_strength < 0.0f)
                                ? w_clamped
                                : std::max(0.0f, std::min(1.0f, tele_eff_strength));
    shadow_toe_enable_.store(enable, std::memory_order_relaxed);
    const float prev_w = shadow_toe_eff_.exchange(w_clamped, std::memory_order_relaxed);
    const float prev_t = shadow_toe_tele_eff_.exchange(t_clamped, std::memory_order_relaxed);
    if (!shadow_toe_lut_ready_ || std::fabs(prev_w - w_clamped) >= 0.02f ||
        std::fabs(prev_t - t_clamped) >= 0.02f) {
        uint8_t w_lut[256];
        uint8_t t_lut[256];
        ColorShadingCorrector::BuildShadowToeLut(w_lut, w_clamped);
        ColorShadingCorrector::BuildShadowToeLut(t_lut, t_clamped);
        std::lock_guard<std::mutex> lock(toe_mtx_);
        std::memcpy(shadow_toe_lut_, w_lut, sizeof(w_lut));
        std::memcpy(shadow_toe_tele_lut_, t_lut, sizeof(t_lut));
        shadow_toe_lut_ready_ = true;
    }
}

CamResult ZoomSatController::BlendCenterFeatheredFusion(const cv::Mat& wide_view,
                                                        const cv::Mat& tele_view,
                                                        const cv::Mat& tele_valid_small,
                                                        float peak_weight,
                                                        cv::Mat& out_canvas) {
    if (wide_view.empty() || tele_view.empty() || wide_view.size() != tele_view.size() ||
        wide_view.type() != CV_8UC3 || tele_view.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    return BlendCenterFeatheredFusionImpl(
        wide_view, tele_view, cv::Rect(0, 0, wide_view.cols, wide_view.rows),
        tele_valid_small, peak_weight, nullptr, out_canvas);
}

CamResult ZoomSatController::ApplyMotionAdaptiveTnrStep(cv::Mat& cur_bgr,
                                                        cv::Mat& prev_bgr,
                                                        float tnr_strength,
                                                        float noise_stress) {
    if (cur_bgr.empty() || cur_bgr.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const float str = std::max(0.0f, std::min(0.85f, tnr_strength));
    if (str <= 0.02f) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (prev_bgr.empty() || prev_bgr.size() != cur_bgr.size() || prev_bgr.type() != CV_8UC3) {
        cur_bgr.copyTo(prev_bgr);
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    const int W = cur_bgr.cols;
    const int H = cur_bgr.rows;
    // 1. Fast 16x9 sparse global motion / drone-pan guard (<5us): instant reset -> ZERO pan smear!
    const int step_x = std::max(1, W / 16);
    const int step_y = std::max(1, H / 9);
    int64_t sad = 0;
    int samples = 0;
    for (int y = step_y / 2; y < H; y += step_y) {
        const uint8_t* cr = cur_bgr.ptr<uint8_t>(y);
        const uint8_t* pr = prev_bgr.ptr<uint8_t>(y);
        for (int x = step_x / 2; x < W; x += step_x) {
            const int c = x * 3;
            sad += std::abs(static_cast<int>(cr[c + 0]) - static_cast<int>(pr[c + 0])) +
                   std::abs(static_cast<int>(cr[c + 1]) - static_cast<int>(pr[c + 1])) +
                   std::abs(static_cast<int>(cr[c + 2]) - static_cast<int>(pr[c + 2]));
            samples += 3;
        }
    }
    const float global_mad = (samples > 0) ? (static_cast<float>(sad) / static_cast<float>(samples)) : 0.0f;
    if (global_mad > 14.0f) {
        cur_bgr.copyTo(prev_bgr);
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    // 2. Per-pixel motion-adaptive recursive TNR (256-entry LUT + AArch64 NEON, bit-exact to scalar):
    //    - Static pixels (d <= t_lo): recursive temporal average kills shimmering pixel dance!
    //    - Moving pixels (d >= t_hi): 100% current frame -> ZERO motion ghosting!
    const float ns = std::max(0.0f, std::min(1.0f, noise_stress));
    const int t_lo = std::max(5, static_cast<int>(std::lround(6.0f + 10.0f * ns)));
    const int t_hi = std::max(t_lo + 8, static_cast<int>(std::lround(static_cast<float>(t_lo) * 2.4f)));
    const int t_span = t_hi - t_lo;
    const int k_static = std::max(38, std::min(240, static_cast<int>(std::lround((1.0f - str) * 256.0f))));
    const int k_range = 256 - k_static;

    uint16_t k_lut[256];
    uint8_t ik_lut[256];
    for (int d = 0; d < 256; ++d) {
        int k = 256;
        if (d <= t_lo) {
            k = k_static;
        } else if (d < t_hi) {
            k = k_static + ((d - t_lo) * k_range) / t_span;
        }
        k_lut[d] = static_cast<uint16_t>(k);
        ik_lut[d] = static_cast<uint8_t>(256 - k);
    }

#if defined(__aarch64__)
    const bool use_neon = (t_hi <= 64);
    uint8x16x4_t ik_tbl{};
    const uint16x8_t v_256 = vdupq_n_u16(256);
    if (use_neon) {
        ik_tbl.val[0] = vld1q_u8(ik_lut + 0);
        ik_tbl.val[1] = vld1q_u8(ik_lut + 16);
        ik_tbl.val[2] = vld1q_u8(ik_lut + 32);
        ik_tbl.val[3] = vld1q_u8(ik_lut + 48);
    }
#endif

    for (int y = 0; y < H; ++y) {
        uint8_t* __restrict__ cr = cur_bgr.ptr<uint8_t>(y);
        uint8_t* __restrict__ pr = prev_bgr.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        if (use_neon) {
            for (; x + 16 <= W; x += 16) {
                uint8_t* cp = cr + x * 3;
                uint8_t* pp = pr + x * 3;
                const uint8x16x3_t cpx = vld3q_u8(cp);
                const uint8x16x3_t ppx = vld3q_u8(pp);
                const uint8x16_t db = vabdq_u8(cpx.val[0], ppx.val[0]);
                const uint8x16_t dg = vabdq_u8(cpx.val[1], ppx.val[1]);
                const uint8x16_t dr = vabdq_u8(cpx.val[2], ppx.val[2]);
                const uint8x16_t d = vmaxq_u8(db, vmaxq_u8(dg, dr));
                // vqtbl4q_u8 returns ik_lut[d] for d in [0..63] and 0 for d >= 64 (exact since t_hi <= 64)
                const uint8x16_t ik = vqtbl4q_u8(ik_tbl, d);

                const uint8x8_t ik_lo = vget_low_u8(ik);
                const uint8x8_t ik_hi = vget_high_u8(ik);
                const uint16x8_t k_lo = vsubq_u16(v_256, vmovl_u8(ik_lo));
                const uint16x8_t k_hi = vsubq_u16(v_256, vmovl_u8(ik_hi));

                auto blend_ch = [&](uint8x16_t c16, uint8x16_t p16) -> uint8x16_t {
                    const uint16x8_t lo = vmlaq_u16(
                        vmull_u8(vget_low_u8(p16), ik_lo), vmovl_u8(vget_low_u8(c16)), k_lo);
                    const uint16x8_t hi = vmlaq_u16(
                        vmull_u8(vget_high_u8(p16), ik_hi), vmovl_u8(vget_high_u8(c16)), k_hi);
                    return vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8));
                };

                uint8x16x3_t out;
                out.val[0] = blend_ch(cpx.val[0], ppx.val[0]);
                out.val[1] = blend_ch(cpx.val[1], ppx.val[1]);
                out.val[2] = blend_ch(cpx.val[2], ppx.val[2]);
                vst3q_u8(cp, out);
                vst3q_u8(pp, out);
            }
        }
#endif
        for (; x < W; ++x) {
            const int c = x * 3;
            const int db = std::abs(static_cast<int>(cr[c + 0]) - static_cast<int>(pr[c + 0]));
            const int dg = std::abs(static_cast<int>(cr[c + 1]) - static_cast<int>(pr[c + 1]));
            const int dr = std::abs(static_cast<int>(cr[c + 2]) - static_cast<int>(pr[c + 2]));
            const int d = std::max(db, std::max(dg, dr));
            const int k = static_cast<int>(k_lut[d]);
            const int ik = static_cast<int>(ik_lut[d]);
            if (ik == 0) {
                pr[c + 0] = cr[c + 0];
                pr[c + 1] = cr[c + 1];
                pr[c + 2] = cr[c + 2];
            } else {
                const uint8_t nb = static_cast<uint8_t>((pr[c + 0] * ik + cr[c + 0] * k + 128) >> 8);
                const uint8_t ng = static_cast<uint8_t>((pr[c + 1] * ik + cr[c + 1] * k + 128) >> 8);
                const uint8_t nr = static_cast<uint8_t>((pr[c + 2] * ik + cr[c + 2] * k + 128) >> 8);
                cr[c + 0] = pr[c + 0] = nb;
                cr[c + 1] = pr[c + 1] = ng;
                cr[c + 2] = pr[c + 2] = nr;
            }
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult ZoomSatController::ApplyZoomDenoiseAndRefine(cv::Mat& roi_bgr,
                                                       float digital_zoom,
                                                       float start_dz,
                                                       float strength,
                                                       float noise_stress) {
    if (roi_bgr.empty() || roi_bgr.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    if (digital_zoom < start_dz || strength <= 0.001f) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    const float ns = std::max(0.0f, std::min(1.0f, noise_stress));
    const float ramp = std::max(0.20f, std::min(1.0f, (digital_zoom - start_dz + 0.30f) / 1.80f));
    const float eff = std::max(0.05f, std::min(1.0f, ramp * strength));

    cv::Mat ycrcb;
    cv::cvtColor(roi_bgr, ycrcb, cv::COLOR_BGR2YCrCb);
    cv::Mat chs[3];
    cv::split(ycrcb, chs);

    // 1. Chroma (Cr/Cb): lightweight 3x3 separable Gaussian removes amplified color blotches
    //    with zero edge/luma distortion across any sensor!
    const double csig = 0.70 + 0.65 * static_cast<double>(eff * (0.4f + 0.6f * ns));
    cv::GaussianBlur(chs[1], chs[1], cv::Size(3, 3), csig);
    cv::GaussianBlur(chs[2], chs[2], cv::Size(3, 3), csig);

    // 2. Luma (Y): noise-stress-gated tiny d=3 edge-preserving cleanup blended with original Y.
    //    Replaces previous d=5 sigma=34 bilateral that produced 16px watercolor/oil-painting blobs
    //    at 7.65x; automatically skips luma smoothing when noise_stress <= 0.20 (clean sensor/daylight)!
    if (ns > 0.20f) {
        cv::Mat y_filt;
        const double sigma_color = 10.0 + 14.0 * static_cast<double>(eff);
        const double sigma_space = 1.2 + 0.6 * static_cast<double>(eff);
        cv::bilateralFilter(chs[0], y_filt, 3, sigma_color, sigma_space);
        const double blend = std::max(0.0, std::min(0.85, static_cast<double>((ns - 0.20f) / 0.80f) *
                                                          (0.40 + 0.60 * static_cast<double>(eff))));
        if (blend >= 0.84) {
            chs[0] = std::move(y_filt);
        } else if (blend > 0.02) {
            cv::addWeighted(chs[0], 1.0 - blend, y_filt, blend, 0.0, chs[0]);
        }
    }

    cv::merge(chs, 3, ycrcb);
    cv::cvtColor(ycrcb, roi_bgr, cv::COLOR_YCrCb2BGR);
    return CAM_RESULT_SUCCESS;
}

void ZoomSatController::SetMaxZoom(float max_zoom) {
    const float clamped = std::max(2.0f, std::min(kMaxZoomHardCap, max_zoom));
    max_zoom_.store(clamped, std::memory_order_relaxed);
    const float cur_tgt = target_zoom_.load(std::memory_order_relaxed);
    if (cur_tgt > clamped) {
        (void)SetZoomRatio(clamped);
    }
}

void ZoomSatController::SetLensProfileName(std::string name) {
    std::lock_guard<std::mutex> lock(state_mtx_);
    lens_profile_ = std::move(name);
}

CamResult ZoomSatController::SetPowerSaveEnabled(bool enable) {
    power_save_.store(enable, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_ZOOM, "SAT PowerSave mode: %s", enable ? "ENABLED" : "DISABLED");
    return CAM_RESULT_SUCCESS;
}

CamResult ZoomSatController::SetMainCameraSource(domain::MainCameraSource src) {
    const auto prev = main_source_.exchange(src, std::memory_order_relaxed);
    if (prev != src) {
        UMD_LOG(UMD_LOG_ZOOM, "Main Camera source changed: %s -> %s",
                domain::MainCameraSourceToStr(prev), domain::MainCameraSourceToStr(src));
    }
    return CAM_RESULT_SUCCESS;
}

void ZoomSatController::SetDefaultOpticalScale(float scale) {
    const float clamped = std::max(1.20f, std::min(10.00f, scale));
    bool big_shift = false;
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        big_shift = (std::fabs(clamped - default_scale_) > 0.35f);
        default_scale_ = clamped;
        if (big_shift || !aligner_.GetAlignment().valid) {
            learned_scale_ = clamped;
        }
    }
    aligner_.SetExpectedScale(clamped);
}

void ZoomSatController::ResetAlignment() {
    aligner_.Reset();
    UMD_LOG(UMD_LOG_ZOOM, "SAT Online Alignment reset requested");
}

void ZoomSatController::ResetToneMatch() noexcept {
    {
        std::lock_guard<std::mutex> tlock(tone_mtx_);
        tele_tone_gain_[0] = 1.0f;
        tele_tone_gain_[1] = 1.0f;
        tele_tone_gain_[2] = 1.0f;
        tele_p05_gamma_ = 1.0f;
        tele_tone_ts_us_ = 0ULL;
        wide_ref_p05_ = -1.0f;
        wide_ref_p05_ts_us_ = 0ULL;
    }
    {
        std::lock_guard<std::mutex> tnrlock(tnr_mtx_);
        tnr_prev_bgr_.release();
        tnr_prev_cam_ = -1;
        tnr_prev_seq_ = 0ULL;
    }
    UMD_LOG(UMD_LOG_ZOOM, "SAT Tele tone-match & TNR history reset");
}

void ZoomSatController::GetToneMatchState(float out_gain[3], float& out_p05_gamma) const noexcept {
    std::lock_guard<std::mutex> tlock(tone_mtx_);
    if (out_gain) {
        out_gain[0] = tele_tone_gain_[0];
        out_gain[1] = tele_tone_gain_[1];
        out_gain[2] = tele_tone_gain_[2];
    }
    out_p05_gamma = tele_p05_gamma_;
}

void ZoomSatController::ComputeHandoffParams(const domain::SpatialAlignment& al,
                                             float& out_start,
                                             float& out_end,
                                             float& out_scale) const {
    float s = kDefaultOpticalScale;
    if (al.valid && al.scale >= 1.15f && al.scale <= 9.5f) {
        s = al.scale;
    } else {
        std::lock_guard<std::mutex> lock(state_mtx_);
        s = learned_scale_;
    }
    out_scale = s;
    // Qualcomm SAT geometric invariant: NEVER start blending Tele before Tele's physical FOV
    // covers 100% of the output viewport (z >= 1.02*s). Blending at z < s leaves missing Tele
    // borders that fall back to blurry upscaled Wide pixels, creating a sharp split-seam!
    const float max_z = max_zoom_.load(std::memory_order_relaxed);
    const float start_ratio = 1.02f;
    const float end_ratio = 1.15f;
    out_start = std::max(1.20f, std::min(max_z - 0.50f, s * start_ratio));
    out_end = std::min(max_z - 0.10f, std::max(out_start + 0.35f, s * end_ratio));
}

domain::SensorPowerMode ZoomSatController::ComputeDesiredPowerMode(
    domain::SensorPowerMode current_mode) const {
    if (!power_save_.load(std::memory_order_relaxed)) {
        return current_mode;
    }

    const auto src = main_source_.load(std::memory_order_relaxed);
    const float z = target_zoom_.load(std::memory_order_relaxed);
    const auto al = aligner_.GetAlignment();
    float h_start = 5.50f, h_end = 8.10f, s = kDefaultOpticalScale;
    ComputeHandoffParams(al, h_start, h_end, s);

    // Early Warm-Up & Hysteresis thresholds tuned for wide optical ratios (e.g. 12mm ~7.75x):
    //   - Pre-warm Tele ~0.52*s (~4.0x) so ~400-500ms Argus Open + AE warm-up completes
    //     in background BEFORE reaching blend start (~5.5x).
    //   - Hysteresis + cooldown prevents sensor open/close ping-pong during fine zoom nudges.
    const float max_z = max_zoom_.load(std::memory_order_relaxed);
    const float warmup_tele_on = std::max(1.20f, std::min(h_start - 0.35f, s * 0.52f));
    const float warmup_tele_off = std::max(1.08f, warmup_tele_on - std::min(0.70f, s * 0.10f));
    const float deep_tele_on = std::min(max_z - 0.15f, h_end + 0.45f);
    const float deep_tele_off = std::max(h_end + 0.15f, deep_tele_on - 0.25f);

    const bool active_drag = IsZoomActivelyChanging(1200U);

    domain::SensorPowerMode raw_desired = current_mode;
    if (src == domain::MainCameraSource::FORCE_WIDE) {
        raw_desired = domain::SensorPowerMode::SINGLE_WIDE;
    } else if (src == domain::MainCameraSource::FORCE_TELE) {
        raw_desired = domain::SensorPowerMode::SINGLE_TELE;
    } else if (current_mode == domain::SensorPowerMode::SINGLE_WIDE) {
        if (z >= warmup_tele_on) raw_desired = domain::SensorPowerMode::DUAL_SYNC;
        else raw_desired = domain::SensorPowerMode::SINGLE_WIDE;
    } else if (current_mode == domain::SensorPowerMode::SINGLE_TELE) {
        if (z <= deep_tele_off) raw_desired = domain::SensorPowerMode::DUAL_SYNC;
        else raw_desired = domain::SensorPowerMode::SINGLE_TELE;
    } else if (current_mode == domain::SensorPowerMode::WARMUP_TELE) {
        // Never cancel an in-flight warmup while actively dragging zoom; finish into DUAL_SYNC!
        raw_desired = (!active_drag && z <= warmup_tele_off) ? domain::SensorPowerMode::SINGLE_WIDE
                                                             : domain::SensorPowerMode::DUAL_SYNC;
    } else if (current_mode == domain::SensorPowerMode::WARMUP_WIDE) {
        raw_desired = (!active_drag && z >= deep_tele_on) ? domain::SensorPowerMode::SINGLE_TELE
                                                          : domain::SensorPowerMode::DUAL_SYNC;
    } else {
        // Currently DUAL_SYNC: determine target single-cam state; both the hysteresis cooldown
        // and the Zoom-Activity Drag Hold (1200ms from last SetZoomRatio) run in parallel below
        // so total settle time is max(cooldown, drag_hold) instead of stacking sequentially.
        if (z <= warmup_tele_off) {
            raw_desired = domain::SensorPowerMode::SINGLE_WIDE;
        } else if (z >= deep_tele_on) {
            raw_desired = domain::SensorPowerMode::SINGLE_TELE;
        } else {
            raw_desired = domain::SensorPowerMode::DUAL_SYNC;
        }
    }

    // Upgrades (SINGLE -> DUAL) fire immediately; downgrades (DUAL -> SINGLE) wait for
    // BOTH cooldown_ms_ AND !active_drag (1200ms Zoom-Activity Hold from last SetZoomRatio)
    // so rapid 1x<->8x swings stay DUAL_SYNC without Open->Cancel->Close thrashing, then
    // power off the unused sensor promptly once dragging stops.
    const bool is_downgrade =
        (current_mode == domain::SensorPowerMode::DUAL_SYNC) &&
        (raw_desired == domain::SensorPowerMode::SINGLE_WIDE ||
         raw_desired == domain::SensorPowerMode::SINGLE_TELE);
    const uint32_t base_cd_ms = cooldown_ms_.load(std::memory_order_relaxed);
    const bool far_extreme = (z <= 1.25f) || (z >= h_end + 1.20f);
    const uint32_t eff_cd_ms = (far_extreme && base_cd_ms > 800U) ? 800U : base_cd_ms;
    const uint64_t cooldown_us = static_cast<uint64_t>(eff_cd_ms) * 1000ULL;

    std::lock_guard<std::mutex> lock(state_mtx_);
    if (!is_downgrade || cooldown_us == 0ULL) {
        pending_downgrade_since_us_ = 0ULL;
        pending_downgrade_mode_ = current_mode;
        return raw_desired;
    }

    const uint64_t now_us = SteadyNowUs();
    if (pending_downgrade_mode_ != raw_desired || pending_downgrade_since_us_ == 0ULL) {
        pending_downgrade_mode_ = raw_desired;
        pending_downgrade_since_us_ = now_us;
        return current_mode;
    }
    if (!active_drag && (now_us - pending_downgrade_since_us_) >= cooldown_us) {
        pending_downgrade_since_us_ = 0ULL;
        pending_downgrade_mode_ = raw_desired;
        return raw_desired;
    }
    return current_mode;
}

bool ZoomSatController::NeedsSpatialAlignNow() const noexcept {
    const bool zoom_active =
        (target_zoom_.load(std::memory_order_relaxed) > 1.05f) || (GetZoomRatio() > 1.05f);
    return aligner_.ShouldRunNow(zoom_active);
}

CamResult ZoomSatController::OnSyncedFrame(const domain::SyncedDualFrame& frame,
                                           bool force_align,
                                           const std::function<void()>& on_frames_consumed) {
    if (!frame.wide.HasValidPixels() || !frame.tele.HasValidPixels()) {
        return CAM_RESULT_SUCCESS;
    }
    const bool zoom_active =
        (target_zoom_.load(std::memory_order_relaxed) > 1.05f) || (GetZoomRatio() > 1.05f);
    CamResult r = aligner_.Update(frame.wide, frame.tele, force_align, zoom_active, on_frames_consumed);
    const auto al = aligner_.GetAlignment();
    if (al.valid && al.scale >= 1.15f && al.scale <= 9.5f) {
        std::lock_guard<std::mutex> lock(state_mtx_);
        learned_scale_ = al.scale;
    }
    return r;
}

CamResult ZoomSatController::MatchTransitionTone(cv::Mat& wide_view,
                                                 cv::Mat& tele_view,
                                                 const cv::Mat& tele_valid_small,
                                                 float alpha) {
    return MatchTransitionToneImpl(wide_view, tele_view, tele_valid_small, alpha, nullptr, nullptr);
}

CamResult ZoomSatController::BlendTransitionAntiGhost(const cv::Mat& wide_view,
                                                      const cv::Mat& tele_view,
                                                      const cv::Mat& tele_valid_small,
                                                      float global_alpha,
                                                      cv::Mat& out_canvas,
                                                      float* out_ghost_ratio) {
    return BlendTransitionAntiGhostImpl(
        wide_view, tele_view, tele_valid_small, global_alpha, nullptr, out_canvas, out_ghost_ratio);
}

CamResult ZoomSatController::RenderZoomFrame(const domain::SyncedDualFrame& frame,
                                             int out_width,
                                             int out_height,
                                             cv::Mat& out_bgr,
                                             const ports::IFrameComposer::BgrTileHook& post_hook,
                                             const ColorShadingCorrector* tele_lsc,
                                             bool draw_hud) const {
    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::RenderZoomFrame");

    const float z = GetZoomRatio();
    const auto al = aligner_.GetAlignment();
    float h_start = 1.55f, h_end = 1.85f, s = kDefaultOpticalScale;
    ComputeHandoffParams(al, h_start, h_end, s);

    const bool has_wide = frame.wide.HasValidPixels() && detail::IsSupportedColorFormat(frame.wide.format);
    const bool has_tele = frame.tele.HasValidPixels() && detail::IsSupportedColorFormat(frame.tele.format);
    if (!has_wide && !has_tele) {
        return CAM_RESULT_E_NOT_READY;
    }

    const auto msrc = main_source_.load(std::memory_order_relaxed);
    float alpha = 0.0f;
    if (!has_wide) {
        alpha = 1.0f;
    } else if (!has_tele) {
        alpha = 0.0f;
    } else if (msrc == domain::MainCameraSource::FORCE_WIDE) {
        alpha = 0.0f;
    } else if (msrc == domain::MainCameraSource::FORCE_TELE) {
        alpha = 1.0f;
    } else if (z <= h_start) {
        alpha = 0.0f;
    } else if (z >= h_end) {
        alpha = 1.0f;
    } else {
        const float lin_a = (z - h_start) / std::max(0.01f, h_end - h_start);
        alpha = lin_a * lin_a * (3.0f - 2.0f * lin_a);  // Smoothstep S-curve transition
    }

    out_bgr.create(out_height, out_width, CV_8UC3);
    cv::Mat& canvas = out_bgr;
    float ghost_ratio = 0.0f;
    const bool do_zdn = zoom_denoise_.load(std::memory_order_relaxed);
    const float zdn_start = zoom_denoise_start_.load(std::memory_order_relaxed);
    const float zdn_str = zoom_denoise_strength_.load(std::memory_order_relaxed);

    // Smooth pre-pan of virtual optical center from Wide center (at z <= 0.58*s) to Tele center
    // (by z >= h_start) while STILL in pure Wide, so by the time cross-fade begins at h_start,
    // Wide & Tele share the exact same center with 100% full-frame overlap -> ZERO snap & ZERO edge seam!
    double pan_wx = 0.0;
    double pan_wy = 0.0;
    if (al.valid && has_wide && msrc == domain::MainCameraSource::AUTO_SAT) {
        const float pan_start = std::max(1.10f, s * 0.58f);
        float pan_t = 0.0f;
        if (z >= h_start) {
            pan_t = 1.0f;
        } else if (z > pan_start) {
            const float lt = (z - pan_start) / std::max(0.05f, h_start - pan_start);
            pan_t = lt * lt * (3.0f - 2.0f * lt);  // Smoothstep
        }
        if (pan_t > 0.001f) {
            const double a = static_cast<double>(al.affine_w2t[0]);
            const double b = static_cast<double>(al.affine_w2t[1]);
            const double c = static_cast<double>(al.affine_w2t[2]);
            const double d = static_cast<double>(al.affine_w2t[3]);
            const double e = static_cast<double>(al.affine_w2t[4]);
            const double f = static_cast<double>(al.affine_w2t[5]);
            const double det = a * e - b * d;
            if (std::fabs(det) > 1e-6) {
                const double tc_x = static_cast<double>(frame.tele.width > 0 ? frame.tele.width : frame.wide.width) * 0.5 - c;
                const double tc_y = static_cast<double>(frame.tele.height > 0 ? frame.tele.height : frame.wide.height) * 0.5 - f;
                const double tele_c_in_wide_x = (e * tc_x - b * tc_y) / det;
                const double tele_c_in_wide_y = (-d * tc_x + a * tc_y) / det;
                pan_wx = static_cast<double>(pan_t) * (tele_c_in_wide_x - static_cast<double>(frame.wide.width) * 0.5);
                pan_wy = static_cast<double>(pan_t) * (tele_c_in_wide_y - static_cast<double>(frame.wide.height) * 0.5);
            }
        }
    }

    const float cur_stress = noise_stress_.load(std::memory_order_relaxed);
    const bool tnr_active = zoom_tnr_enable_.load(std::memory_order_relaxed);
    // Subtract redundant CPU spatial bilateral when HW HIGH_QUALITY + Motion-Adaptive TNR are active
    // (saves ~1.5-2.2ms CPU & 6 temporary cv::Mat allocations while preserving full optical sharpness!).
    const bool run_cpu_spatial_dn = do_zdn && !tnr_active;
    float cf_weight_applied = 0.0f;

    // Fetch per-camera Midtone-Preserving Shadow-Toe LUTs ONCE so Wide and Tele align their
    // black floors BEFORE cross-fade & pure-Tele rendering (eliminates washed-out Tele p05 jump!).
    uint8_t wide_toe_lut[256];
    uint8_t tele_toe_lut[256];
    bool apply_wide_toe = false;
    bool apply_tele_toe = false;
    if (shadow_toe_enable_.load(std::memory_order_relaxed)) {
        const bool w_on = shadow_toe_eff_.load(std::memory_order_relaxed) > 0.01f;
        const bool t_on = shadow_toe_tele_eff_.load(std::memory_order_relaxed) > 0.01f;
        if (w_on || t_on) {
            std::lock_guard<std::mutex> lock(toe_mtx_);
            if (shadow_toe_lut_ready_) {
                if (w_on) {
                    std::memcpy(wide_toe_lut, shadow_toe_lut_, sizeof(wide_toe_lut));
                    apply_wide_toe = true;
                }
                if (t_on) {
                    std::memcpy(tele_toe_lut, shadow_toe_tele_lut_, sizeof(tele_toe_lut));
                    apply_tele_toe = true;
                }
            }
        }
    }

    std::unique_lock<std::mutex> scratch_lock(tnr_mtx_, std::defer_lock);
    if (out_width >= 960) {
        scratch_lock.lock();
    }
    cv::Mat* p_blur = scratch_lock.owns_lock() ? &scratch_blur_ : nullptr;

    if (alpha <= 0.001f) {
        // Reclaim cross-fade scratch buffers when outside transition zone (0MB idle overhead!)
        if (scratch_lock.owns_lock()) {
            if (!scratch_wide_view_.empty()) scratch_wide_view_.release();
            if (!scratch_tele_bgr_.empty()) scratch_tele_bgr_.release();
            if (!scratch_tele_view_.empty()) scratch_tele_view_.release();
        }
        // Pure Wide digital zoom with smooth pre-pan + fused 1-ch Y upscale/sharpen
        YuvZoomPostOp w_post{};
        w_post.sharpen = true;
        w_post.sharpen_min_zoom = 1.50f;
        w_post.sharpen_max_amt = 0.20f;
        w_post.sharpen_coring = 9;
        w_post.scratch_y = scratch_lock.owns_lock() ? &scratch_y_up_ : nullptr;
        w_post.scratch_uv = scratch_lock.owns_lock() ? &scratch_uv_up_ : nullptr;
        w_post.scratch_blur = p_blur;
        if (!CropZoomNv12ToBgr(frame.wide, z, out_width, out_height, canvas,
                               static_cast<float>(pan_wx), static_cast<float>(pan_wy),
                               run_cpu_spatial_dn, zdn_start, zdn_str, cur_stress, &w_post)) {
            ApplyNoiseGatedSharpen(canvas, z, 1.50f, 0.20f, 9, p_blur);
        }
        if (apply_wide_toe) {
            ColorShadingCorrector::ApplyShadowToeBgr(
                canvas.data, canvas.cols, canvas.rows, static_cast<int>(canvas.step), wide_toe_lut);
        }
        // Record rendered Wide shadow-floor p05 baseline across pre-handoff zoom (1.40x..h_start)
        // so Cross-Fade & Pure Tele (2.85x..4.00x) align accurately even on single-frame sweeps!
        if (z >= 1.40f && msrc == domain::MainCameraSource::AUTO_SAT &&
            color_match_.load(std::memory_order_relaxed)) {
            const float w_p05_cur = ComputeCenterRoiLumaP05(canvas);
            if (w_p05_cur >= 0.0f) {
                const uint64_t now_us = SteadyNowUs();
                std::lock_guard<std::mutex> tlock(tone_mtx_);
                if (wide_ref_p05_ < 0.0f || wide_ref_p05_ts_us_ == 0ULL ||
                    now_us < wide_ref_p05_ts_us_ || (now_us - wide_ref_p05_ts_us_) > 4000000ULL) {
                    wide_ref_p05_ = w_p05_cur;
                } else {
                    wide_ref_p05_ = 0.65f * wide_ref_p05_ + 0.35f * w_p05_cur;
                }
                wide_ref_p05_ts_us_ = now_us;
            }
        }

        // Pre-Handoff Feathered Tele Center Fusion (0.65*s .. h_start, e.g. 1.57x..2.47x):
        // Reuses the ALREADY streaming DUAL_SYNC Tele 60fps frames (0MB extra RAM!) to ramp
        // center optical clarity smoothly before handoff, eliminating the blur->sharp pop!
        const float cf_start = std::max(1.25f, s * 0.65f);
        if (center_fusion_.load(std::memory_order_relaxed) &&
            has_wide && has_tele && al.valid && al.inliers >= 25 &&
            msrc == domain::MainCameraSource::AUTO_SAT &&
            z >= cf_start && z < h_start) {
            const float lt = std::max(0.0f, std::min(1.0f, (z - cf_start) / std::max(0.05f, h_start - cf_start)));
            const float peak_w = (lt * lt * (3.0f - 2.0f * lt)) * 0.80f;
            if (peak_w > 0.02f) {
                cv::Mat tele_bgr;
                double tele_scale_inv = 1.0;
                if (out_width <= 960 && frame.tele.width >= 1280 && frame.tele.height >= 720 &&
                    (frame.tele.format == domain::PixelFormat::NV12 ||
                     frame.tele.format == domain::PixelFormat::NV21)) {
                    const int tw = frame.tele.width / 2;
                    const int th = frame.tele.height / 2;
                    cv::Mat ty_src(frame.tele.height, frame.tele.width, CV_8UC1,
                                   const_cast<uint8_t*>(frame.tele.YPlane()),
                                   static_cast<size_t>(frame.tele.YStride()));
                    cv::Mat tuv_src(frame.tele.height / 2, frame.tele.width / 2, CV_8UC2,
                                    const_cast<uint8_t*>(frame.tele.UvPlane()),
                                    static_cast<size_t>(frame.tele.UvStride()));
                    cv::Mat ty_s, tuv_s;
                    cv::resize(ty_src, ty_s, cv::Size(tw, th), 0, 0, cv::INTER_AREA);
                    cv::resize(tuv_src, tuv_s, cv::Size(tw / 2, th / 2), 0, 0, cv::INTER_NEAREST);
                    cv::cvtColorTwoPlane(ty_s, tuv_s, tele_bgr,
                                         (frame.tele.format == domain::PixelFormat::NV21)
                                             ? cv::COLOR_YUV2BGR_NV21
                                             : cv::COLOR_YUV2BGR_NV12);
                    tele_scale_inv = 0.5;
                } else {
                    Nv12ToBgrZeroCopy(frame.tele, tele_bgr);
                }
                if (tele_lsc && tele_lsc->IsActive() && !tele_bgr.empty()) {
                    (void)tele_lsc->ApplyBgr(tele_bgr.data, tele_bgr.cols, tele_bgr.rows,
                                             static_cast<int>(tele_bgr.step));
                }
                const double w_crop_w = static_cast<double>(frame.wide.width) / static_cast<double>(z);
                const double w_crop_h = static_cast<double>(frame.wide.height) / static_cast<double>(z);
                const double x0 = std::max(0.0, std::min(static_cast<double>(frame.wide.width) - w_crop_w,
                                                         (static_cast<double>(frame.wide.width) - w_crop_w) * 0.5 + pan_wx));
                const double y0 = std::max(0.0, std::min(static_cast<double>(frame.wide.height) - w_crop_h,
                                                         (static_cast<double>(frame.wide.height) - w_crop_h) * 0.5 + pan_wy));
                const double sx = w_crop_w / static_cast<double>(out_width);
                const double sy = w_crop_h / static_cast<double>(out_height);
                cv::Mat M(2, 3, CV_64F);
                M.at<double>(0, 0) = static_cast<double>(al.affine_w2t[0]) * sx * tele_scale_inv;
                M.at<double>(0, 1) = static_cast<double>(al.affine_w2t[1]) * sy * tele_scale_inv;
                M.at<double>(0, 2) = (static_cast<double>(al.affine_w2t[0]) * x0 +
                                      static_cast<double>(al.affine_w2t[1]) * y0 +
                                      static_cast<double>(al.affine_w2t[2])) * tele_scale_inv;
                M.at<double>(1, 0) = static_cast<double>(al.affine_w2t[3]) * sx * tele_scale_inv;
                M.at<double>(1, 1) = static_cast<double>(al.affine_w2t[4]) * sy * tele_scale_inv;
                M.at<double>(1, 2) = (static_cast<double>(al.affine_w2t[3]) * x0 +
                                      static_cast<double>(al.affine_w2t[4]) * y0 +
                                      static_cast<double>(al.affine_w2t[5])) * tele_scale_inv;

                const int sw = std::max(32, out_width / 4);
                const int sh = std::max(18, out_height / 4);
                cv::Mat tele_valid_small;
                cv::Rect cf_roi;
                if (BuildTeleValidMaskAndBbox(M, tele_bgr.cols, tele_bgr.rows,
                                              out_width, out_height, sw, sh,
                                              tele_valid_small, &cf_roi) &&
                    cf_roi.width >= 16 && cf_roi.height >= 16) {
                    // Warp ONLY the valid overlap bounding box (saves ~45-55% warpAffine + ShadowToe
                    // + tone-LUT + low-pass blur work during pre-handoff Center Fusion!)
                    cv::Mat M_roi = M.clone();
                    M_roi.at<double>(0, 2) +=
                        M.at<double>(0, 0) * static_cast<double>(cf_roi.x) +
                        M.at<double>(0, 1) * static_cast<double>(cf_roi.y);
                    M_roi.at<double>(1, 2) +=
                        M.at<double>(1, 0) * static_cast<double>(cf_roi.x) +
                        M.at<double>(1, 1) * static_cast<double>(cf_roi.y);

                    cv::Mat tele_roi;
                    FastWarpAffineBgr(tele_bgr, tele_roi, M_roi, cf_roi.size());

                    if (apply_tele_toe && !tele_roi.empty()) {
                        ColorShadingCorrector::ApplyShadowToeBgr(
                            tele_roi.data, tele_roi.cols, tele_roi.rows,
                            static_cast<int>(tele_roi.step), tele_toe_lut);
                    }

                    // Single shared quarter-res (ws, ts) + overlap means reused across tone-ratio
                    // learning, MatchTransitionTone, and BlendCenterFeatheredFusion!
                    QuarterResPair qr{};
                    cv::resize(canvas, qr.ws, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
                    cv::Rect cf_roi_s(0, 0, sw, sh);
                    const bool is_full_cf =
                        (cf_roi.x == 0 && cf_roi.y == 0 &&
                         cf_roi.width == out_width && cf_roi.height == out_height);
                    if (is_full_cf) {
                        cv::resize(tele_roi, qr.ts, cv::Size(sw, sh), 0, 0, cv::INTER_AREA);
                    } else {
                        cf_roi_s = cv::Rect(cf_roi.x / 4, cf_roi.y / 4,
                                            cf_roi.width / 4, cf_roi.height / 4);
                        qr.ws.copyTo(qr.ts);
                        cv::Mat ts_sub;
                        cv::resize(tele_roi, ts_sub, cf_roi_s.size(), 0, 0, cv::INTER_AREA);
                        ts_sub.copyTo(qr.ts(cf_roi_s));
                    }
                    qr.mw = cv::mean(qr.ws, tele_valid_small);
                    qr.mt = cv::mean(qr.ts, tele_valid_small);
                    qr.valid = true;

                    if (color_match_.load(std::memory_order_relaxed)) {
                        // Learn Tele->Wide RGB ratio & aligned BGR p05 shadow gamma on exact overlap!
                        if (qr.mw[0] > 15.0 && qr.mw[1] > 15.0 && qr.mw[2] > 15.0 &&
                            qr.mt[0] > 15.0 && qr.mt[1] > 15.0 && qr.mt[2] > 15.0) {
                            const float w_p05_q = ComputeMaskedLumaP05(qr.ws, tele_valid_small);
                            const float t_p05_q = ComputeMaskedLumaP05(qr.ts, tele_valid_small);
                            std::lock_guard<std::mutex> tlock(tone_mtx_);
                            for (int c = 0; c < 3; ++c) {
                                const float raw_g =
                                    static_cast<float>(std::max(0.80, std::min(1.25, qr.mw[c] / qr.mt[c])));
                                tele_tone_gain_[c] = 0.75f * tele_tone_gain_[c] + 0.25f * raw_g;
                            }
                            if (w_p05_q >= 0.0f && t_p05_q >= 0.0f) {
                                const float g_luma = 0.114f * tele_tone_gain_[0] +
                                                     0.587f * tele_tone_gain_[1] +
                                                     0.299f * tele_tone_gain_[2];
                                const float raw_pg = SolveShadowToeGamma(w_p05_q, t_p05_q * g_luma, 2.60f);
                                tele_p05_gamma_ = (tele_tone_ts_us_ == 0ULL)
                                                      ? raw_pg
                                                      : (0.45f * tele_p05_gamma_ + 0.55f * raw_pg);
                            }
                            tele_tone_ts_us_ = SteadyNowUs();
                        }
                        // Align Tele tone closely onto Wide (alpha=0.05) before high-pass detail extraction
                        (void)MatchTransitionToneImpl(
                            canvas, tele_roi, tele_valid_small, 0.05f, &qr,
                            is_full_cf ? nullptr : &cf_roi_s);
                    }
                    if (CAM_SUCCEEDED(BlendCenterFeatheredFusionImpl(
                            canvas, tele_roi, cf_roi, tele_valid_small, peak_w, &qr, canvas))) {
                        cf_weight_applied = peak_w;
                    }
                }
            }
        }
    } else if (alpha >= 0.999f) {
        if (scratch_lock.owns_lock()) {
            if (!scratch_wide_view_.empty()) scratch_wide_view_.release();
            if (!scratch_tele_bgr_.empty()) scratch_tele_bgr_.release();
            if (!scratch_tele_view_.empty()) scratch_tele_view_.release();
        }
        // Pure Tele digital zoom: in FORCE_TELE mode z is direct Tele zoom; in AUTO_SAT aligned to z/s
        const float tele_z = (msrc == domain::MainCameraSource::FORCE_TELE)
                                 ? std::max(1.0f, z)
                                 : std::max(1.0f, z / s);
        YuvZoomPostOp t_post{};
        t_post.sharpen = true;
        t_post.sharpen_min_zoom = 1.05f;
        t_post.sharpen_max_amt = 0.20f;
        t_post.sharpen_coring = 10;
        t_post.scratch_y = scratch_lock.owns_lock() ? &scratch_y_up_ : nullptr;
        t_post.scratch_uv = scratch_lock.owns_lock() ? &scratch_uv_up_ : nullptr;
        t_post.scratch_blur = p_blur;
        const bool t_sharpened_on_y = CropZoomNv12ToBgr(
            frame.tele, tele_z, out_width, out_height, canvas,
            0.0f, 0.0f, run_cpu_spatial_dn, zdn_start, zdn_str, cur_stress, &t_post);
        if (tele_lsc && tele_lsc->IsActive()) {
            const float inv_z = 1.0f / tele_z;
            const float u0 = 0.5f - 0.5f * inv_z;
            (void)tele_lsc->ApplyBgr(canvas.data, canvas.cols, canvas.rows,
                                     static_cast<int>(canvas.step), u0, u0, inv_z, inv_z);
        }
        // Restrained noise-gated sharpening fallback for non-NV12 formats (already fused on Y for NV12!)
        if (!t_sharpened_on_y) {
            ApplyNoiseGatedSharpen(canvas, tele_z, 1.05f, 0.20f, 10, p_blur);
        }
        // Exponentially smooth residual Tele->Wide tone bridge fused with base Shadow-Toe LUT,
        // followed by exact closed-loop shadow-floor p05 alignment against Wide's rendered baseline
        // (eliminates residual +9..+14 Tele(2.85x) p05 lift even on single-frame /snapshot/zoom sweeps!).
        const bool do_cm_tele =
            color_match_.load(std::memory_order_relaxed) && (msrc == domain::MainCameraSource::AUTO_SAT);
        float g_eff[3] = {1.0f, 1.0f, 1.0f};
        bool apply_gain_bridge = false;
        float stored_p05_gamma = 1.0f;
        float ref_w_p05 = -1.0f;
        double ref_w_age_s = 1e9;
        if (do_cm_tele) {
            std::lock_guard<std::mutex> tlock(tone_mtx_);
            const uint64_t now_us = SteadyNowUs();
            if (tele_tone_ts_us_ > 0ULL && now_us >= tele_tone_ts_us_) {
                const double dt_s = static_cast<double>(now_us - tele_tone_ts_us_) * 1e-6;
                // Smooth decay from 1.0 -> 0.35 residual bridge (keeps residual cyan/tint neutral!)
                const float decay = static_cast<float>(0.35 + 0.65 * std::exp(-dt_s / 0.60));
                for (int c = 0; c < 3; ++c) {
                    g_eff[c] = 1.0f + (tele_tone_gain_[c] - 1.0f) * decay;
                    if (std::fabs(g_eff[c] - 1.0f) >= 0.012f) apply_gain_bridge = true;
                }
                const float p05_hold = static_cast<float>(0.88 + 0.12 * std::exp(-dt_s / 3.0));
                stored_p05_gamma = 1.0f + (tele_p05_gamma_ - 1.0f) * p05_hold;
            }
            if (wide_ref_p05_ >= 0.0f && wide_ref_p05_ts_us_ > 0ULL && now_us >= wide_ref_p05_ts_us_) {
                ref_w_p05 = wide_ref_p05_;
                ref_w_age_s = static_cast<double>(now_us - wide_ref_p05_ts_us_) * 1e-6;
            }
        }
        if (apply_gain_bridge) {
            uint8_t blut[3][256];
            for (int c = 0; c < 3; ++c) {
                for (int v = 0; v < 256; ++v) {
                    const int o = static_cast<int>(std::lround(static_cast<float>(v) * g_eff[c]));
                    const uint8_t vc = static_cast<uint8_t>(std::max(0, std::min(255, o)));
                    blut[c][v] = apply_tele_toe ? tele_toe_lut[vc] : vc;
                }
            }
            ApplyBgrLut3(canvas, blut);
        } else if (apply_tele_toe) {
            ColorShadingCorrector::ApplyShadowToeBgr(
                canvas.data, canvas.cols, canvas.rows, static_cast<int>(canvas.step), tele_toe_lut);
        }
        if (do_cm_tele) {
            const float cur_tele_p05 = ComputeCenterRoiLumaP05(canvas);
            // [33%..67%] of full Wide == exact central [20%..80%] ROI of 1.80x Wide view!
            const float live_wide_p05 =
                has_wide ? ComputeNv12CenterP05Bgr(frame.wide, 33, 67, apply_wide_toe ? wide_toe_lut : nullptr)
                         : -1.0f;
            float target_p05 = -1.0f;
            if (ref_w_p05 >= 0.0f && ref_w_age_s <= 20.0) {
                if (live_wide_p05 >= 0.0f) {
                    target_p05 = 0.55f * ref_w_p05 + 0.45f * live_wide_p05;
                } else {
                    // Hold full calibration across 8s SINGLE_TELE sweep, then gently release on long pans
                    const float hold = (ref_w_age_s <= 8.0)
                                           ? 1.0f
                                           : static_cast<float>(std::exp(-(ref_w_age_s - 8.0) / 12.0));
                    target_p05 = (cur_tele_p05 >= 0.0f)
                                     ? (cur_tele_p05 + hold * (ref_w_p05 - cur_tele_p05))
                                     : ref_w_p05;
                }
            } else if (live_wide_p05 >= 0.0f) {
                target_p05 = live_wide_p05;
            }

            float final_p05_gamma = 1.0f;
            if (target_p05 >= 0.0f && cur_tele_p05 >= 0.0f) {
                final_p05_gamma = SolveShadowToeGamma(target_p05, cur_tele_p05, 2.40f);
            } else if (stored_p05_gamma > 1.015f) {
                final_p05_gamma = stored_p05_gamma;
            }
            if (final_p05_gamma > 1.015f) {
                uint8_t p05_lut1d[256];
                BuildGammaShadowLut1D(p05_lut1d, final_p05_gamma);
                ColorShadingCorrector::ApplyShadowToeBgr(
                    canvas.data, canvas.cols, canvas.rows, static_cast<int>(canvas.step), p05_lut1d);
            }
        }
    } else {
        // Transition Cross-Fade Zone (z >= 1.02*s): Wide & Tele are already centered on Tele's
        // optical center and overlap 100% full-frame (zero missing-border blurry seam!).
        cv::Mat local_wide_view, local_tele_bgr, local_tele_view;
        cv::Mat& wide_view = scratch_lock.owns_lock() ? scratch_wide_view_ : local_wide_view;
        cv::Mat& tele_bgr = scratch_lock.owns_lock() ? scratch_tele_bgr_ : local_tele_bgr;
        cv::Mat& tele_view = scratch_lock.owns_lock() ? scratch_tele_view_ : local_tele_view;

        YuvZoomPostOp xf_w_post{};
        xf_w_post.sharpen = (alpha < 0.55f);
        xf_w_post.sharpen_min_zoom = 1.50f;
        xf_w_post.sharpen_max_amt = 0.20f;
        xf_w_post.sharpen_coring = 9;
        xf_w_post.prefer_linear = true;
        xf_w_post.scratch_y = scratch_lock.owns_lock() ? &scratch_y_up_ : nullptr;
        xf_w_post.scratch_uv = scratch_lock.owns_lock() ? &scratch_uv_up_ : nullptr;
        xf_w_post.scratch_blur = p_blur;
        if (!CropZoomNv12ToBgr(frame.wide, z, out_width, out_height, wide_view,
                               static_cast<float>(pan_wx), static_cast<float>(pan_wy),
                               run_cpu_spatial_dn, zdn_start, zdn_str, cur_stress, &xf_w_post) &&
            alpha < 0.55f) {
            ApplyNoiseGatedSharpen(wide_view, z, 1.50f, 0.20f, 9, p_blur);
        }
        if (apply_wide_toe) {
            ColorShadingCorrector::ApplyShadowToeBgr(
                wide_view.data, wide_view.cols, wide_view.rows, static_cast<int>(wide_view.step), wide_toe_lut);
        }

        cv::Mat tele_valid_small;
        // Cap discrepancy/anti-ghost grid to <=160x90 (4x faster Sobel/float on 1280x720 with identical smooth mask)
        const int sw = std::min(160, std::max(32, out_width / 4));
        const int sh = std::min(90, std::max(18, out_height / 4));

        bool tele_clarity_blurred = false;
        if (al.valid) {
            // Fast 2x YUV420 downscale BEFORE cvtColor for <=960w canvases (4x fewer Tele pixels -> ~3x faster!)
            double tele_scale_inv = 1.0;
            if (out_width <= 960 && frame.tele.width >= 1280 && frame.tele.height >= 720 &&
                (frame.tele.format == domain::PixelFormat::NV12 ||
                 frame.tele.format == domain::PixelFormat::NV21)) {
                const int tw = frame.tele.width / 2;
                const int th = frame.tele.height / 2;
                cv::Mat ty_src(frame.tele.height, frame.tele.width, CV_8UC1,
                               const_cast<uint8_t*>(frame.tele.YPlane()),
                               static_cast<size_t>(frame.tele.YStride()));
                cv::Mat tuv_src(frame.tele.height / 2, frame.tele.width / 2, CV_8UC2,
                                const_cast<uint8_t*>(frame.tele.UvPlane()),
                                static_cast<size_t>(frame.tele.UvStride()));
                cv::Mat ty_s, tuv_s;
                cv::resize(ty_src, ty_s, cv::Size(tw, th), 0, 0, cv::INTER_AREA);
                cv::resize(tuv_src, tuv_s, cv::Size(tw / 2, th / 2), 0, 0, cv::INTER_NEAREST);
                cv::cvtColorTwoPlane(ty_s, tuv_s, tele_bgr,
                                     (frame.tele.format == domain::PixelFormat::NV21)
                                         ? cv::COLOR_YUV2BGR_NV21
                                         : cv::COLOR_YUV2BGR_NV12);
                tele_scale_inv = 0.5;
            } else {
                Nv12ToBgrZeroCopy(frame.tele, tele_bgr);
            }
            // Apply inverse LSC on tele_bgr BEFORE warp so edge gains match sensor coords
            if (tele_lsc && tele_lsc->IsActive() && !tele_bgr.empty()) {
                (void)tele_lsc->ApplyBgr(tele_bgr.data, tele_bgr.cols, tele_bgr.rows,
                                         static_cast<int>(tele_bgr.step));
            }
            // Map output canvas (u, v) -> panned Wide crop (xw, yw) -> Tele (xt, yt) via A_w2t
            const double w_crop_w = static_cast<double>(frame.wide.width) / static_cast<double>(z);
            const double w_crop_h = static_cast<double>(frame.wide.height) / static_cast<double>(z);
            const double x0 = std::max(0.0, std::min(static_cast<double>(frame.wide.width) - w_crop_w,
                                                     (static_cast<double>(frame.wide.width) - w_crop_w) * 0.5 + pan_wx));
            const double y0 = std::max(0.0, std::min(static_cast<double>(frame.wide.height) - w_crop_h,
                                                     (static_cast<double>(frame.wide.height) - w_crop_h) * 0.5 + pan_wy));
            const double sx = w_crop_w / static_cast<double>(out_width);
            const double sy = w_crop_h / static_cast<double>(out_height);

            // Composite M_out2tele = tele_scale_inv * A_w2t * [sx, 0, x0; 0, sy, y0; 0, 0, 1],
            // smoothly decaying residual roll rotation (rot_deg -> 0) as alpha -> 1.0 so there
            // is ZERO rotation snap when handing off to pure unrotated Tele!
            cv::Mat M_align(2, 3, CV_64F);
            M_align.at<double>(0, 0) = static_cast<double>(al.affine_w2t[0]) * sx * tele_scale_inv;
            M_align.at<double>(0, 1) = static_cast<double>(al.affine_w2t[1]) * sy * tele_scale_inv;
            M_align.at<double>(0, 2) = (static_cast<double>(al.affine_w2t[0]) * x0 +
                                        static_cast<double>(al.affine_w2t[1]) * y0 +
                                        static_cast<double>(al.affine_w2t[2])) * tele_scale_inv;
            M_align.at<double>(1, 0) = static_cast<double>(al.affine_w2t[3]) * sx * tele_scale_inv;
            M_align.at<double>(1, 1) = static_cast<double>(al.affine_w2t[4]) * sy * tele_scale_inv;
            M_align.at<double>(1, 2) = (static_cast<double>(al.affine_w2t[3]) * x0 +
                                        static_cast<double>(al.affine_w2t[4]) * y0 +
                                        static_cast<double>(al.affine_w2t[5])) * tele_scale_inv;

            const double tele_z = std::max(1.0, static_cast<double>(z) / static_cast<double>(s));
            const double t_cw = static_cast<double>(tele_bgr.cols) / tele_z;
            const double t_ch = static_cast<double>(tele_bgr.rows) / tele_z;
            cv::Mat M_pure(2, 3, CV_64F);
            M_pure.at<double>(0, 0) = t_cw / static_cast<double>(out_width);
            M_pure.at<double>(0, 1) = 0.0;
            M_pure.at<double>(0, 2) = (static_cast<double>(tele_bgr.cols) - t_cw) * 0.5;
            M_pure.at<double>(1, 0) = 0.0;
            M_pure.at<double>(1, 1) = t_ch / static_cast<double>(out_height);
            M_pure.at<double>(1, 2) = (static_cast<double>(tele_bgr.rows) - t_ch) * 0.5;

            const double w_pure = static_cast<double>(alpha) * static_cast<double>(alpha);
            cv::Mat M = M_align * (1.0 - w_pure) + M_pure * w_pure;

            FastWarpAffineBgr(tele_bgr, tele_view, M, cv::Size(out_width, out_height));

            // Fast corner coverage check: when all 4 output corners map strictly inside tele_bgr
            // (always true for z >= 1.02*s!), skip ones_mask allocation & second warpAffine copy!
            auto corner_inside = [&](double u, double v) {
                const double tx = M.at<double>(0, 0) * u + M.at<double>(0, 1) * v + M.at<double>(0, 2);
                const double ty = M.at<double>(1, 0) * u + M.at<double>(1, 1) * v + M.at<double>(1, 2);
                return tx >= 0.0 && tx <= static_cast<double>(tele_bgr.cols - 1) &&
                       ty >= 0.0 && ty <= static_cast<double>(tele_bgr.rows - 1);
            };
            const bool full_coverage =
                corner_inside(0.0, 0.0) &&
                corner_inside(static_cast<double>(out_width - 1), 0.0) &&
                corner_inside(0.0, static_cast<double>(out_height - 1)) &&
                corner_inside(static_cast<double>(out_width - 1), static_cast<double>(out_height - 1));
            if (!full_coverage) {
                (void)BuildTeleValidMaskAndBbox(M, tele_bgr.cols, tele_bgr.rows,
                                                out_width, out_height, sw, sh,
                                                tele_valid_small, nullptr);
            }
        } else {
            const float tele_z = std::max(1.0f, z / s);
            YuvZoomPostOp xf_t_post{};
            xf_t_post.prefer_linear = true;
            if (alpha < 0.85f) {
                const double sig = 1.1 * static_cast<double>(1.0f - alpha);
                if (sig >= 0.20) xf_t_post.blur_sigma = sig;
            }
            xf_t_post.scratch_y = scratch_lock.owns_lock() ? &scratch_y_up_ : nullptr;
            xf_t_post.scratch_uv = scratch_lock.owns_lock() ? &scratch_uv_up_ : nullptr;
            tele_clarity_blurred = CropZoomNv12ToBgr(
                frame.tele, tele_z, out_width, out_height, tele_view,
                0.0f, 0.0f, false, 1.40f, 0.45f, 0.50f, &xf_t_post);
            if (tele_lsc && tele_lsc->IsActive() && !tele_view.empty()) {
                const float inv_z = 1.0f / tele_z;
                const float u0 = 0.5f - 0.5f * inv_z;
                (void)tele_lsc->ApplyBgr(tele_view.data, tele_view.cols, tele_view.rows,
                                         static_cast<int>(tele_view.step), u0, u0, inv_z, inv_z);
            }
        }

        // Progressive clarity ramp fallback when not already fused on Tele Y-plane
        if (!tele_clarity_blurred && alpha < 0.85f && !tele_view.empty()) {
            const double sig = 1.1 * static_cast<double>(1.0f - alpha);
            if (sig >= 0.20) {
                cv::GaussianBlur(tele_view, tele_view, cv::Size(3, 3), sig);
            }
        }

        if (apply_tele_toe && !tele_view.empty()) {
            ColorShadingCorrector::ApplyShadowToeBgr(
                tele_view.data, tele_view.cols, tele_view.rows, static_cast<int>(tele_view.step), tele_toe_lut);
        }

        // Shared quarter-res (ws, ts) + means reused across tone-bridge learning,
        // MatchTransitionTone, and BlendTransitionAntiGhost (saves 2x resize + 2x full-res mean!).
        const bool do_cm = color_match_.load(std::memory_order_relaxed);
        const bool do_ag = anti_ghost_.load(std::memory_order_relaxed);
        QuarterResPair qr{};
        if ((do_cm || do_ag) && !wide_view.empty() && !tele_view.empty()) {
            cv::resize(wide_view, qr.ws, cv::Size(sw, sh), 0, 0, cv::INTER_LINEAR);
            cv::resize(tele_view, qr.ts, cv::Size(sw, sh), 0, 0, cv::INTER_LINEAR);
            cv::Mat mask;
            if (!tele_valid_small.empty() && tele_valid_small.size() == cv::Size(sw, sh)) {
                mask = tele_valid_small;
            }
            qr.mw = cv::mean(qr.ws, mask);
            qr.mt = cv::mean(qr.ts, mask);
            qr.valid = true;
        }

        // Lens-agnostic real-time bi-directional color/luma alignment across handoff zone
        if (do_cm && qr.valid) {
            if (qr.mw[0] > 15.0 && qr.mw[1] > 15.0 && qr.mw[2] > 15.0 &&
                qr.mt[0] > 15.0 && qr.mt[1] > 15.0 && qr.mt[2] > 15.0) {
                std::lock_guard<std::mutex> tlock(tone_mtx_);
                for (int c = 0; c < 3; ++c) {
                    const float raw_g = static_cast<float>(std::max(0.80, std::min(1.25, qr.mw[c] / qr.mt[c])));
                    tele_tone_gain_[c] = 0.70f * tele_tone_gain_[c] + 0.30f * raw_g;
                }
                tele_tone_ts_us_ = SteadyNowUs();
            }
            (void)MatchTransitionToneImpl(wide_view, tele_view, tele_valid_small, alpha, &qr, nullptr);
            // Closed-loop full-res shadow-floor alignment on post-LSC/post-tone-matched tele_view
            // so Tele matches Wide's black floor continuously at EVERY alpha (zero handoff cliff!).
            const float w_p05_full = ComputeCenterRoiLumaP05(wide_view);
            const float t_p05_post = ComputeCenterRoiLumaP05(tele_view);
            if (w_p05_full >= 0.0f && t_p05_post >= 0.0f) {
                float target_p05 = w_p05_full;
                {
                    std::lock_guard<std::mutex> tlock(tone_mtx_);
                    const uint64_t now_us = SteadyNowUs();
                    if (wide_ref_p05_ >= 0.0f && wide_ref_p05_ts_us_ > 0ULL &&
                        now_us >= wide_ref_p05_ts_us_ && (now_us - wide_ref_p05_ts_us_) <= 6000000ULL) {
                        target_p05 = 0.50f * wide_ref_p05_ + 0.50f * w_p05_full;
                    }
                }
                const float xf_p05_gamma = SolveShadowToeGamma(target_p05, t_p05_post, 2.40f);
                {
                    std::lock_guard<std::mutex> tlock(tone_mtx_);
                    tele_p05_gamma_ = (tele_p05_gamma_ <= 1.001f)
                                          ? xf_p05_gamma
                                          : (0.40f * tele_p05_gamma_ + 0.60f * xf_p05_gamma);
                }
                if (xf_p05_gamma > 1.015f) {
                    uint8_t p05_lut1d[256];
                    BuildGammaShadowLut1D(p05_lut1d, xf_p05_gamma);
                    ColorShadingCorrector::ApplyShadowToeBgr(
                        tele_view.data, tele_view.cols, tele_view.rows,
                        static_cast<int>(tele_view.step), p05_lut1d);
                    if (!qr.ts.empty()) {
                        ColorShadingCorrector::ApplyShadowToeBgr(
                            qr.ts.data, qr.ts.cols, qr.ts.rows,
                            static_cast<int>(qr.ts.step), p05_lut1d);
                    }
                }
            }
        }

        if (do_ag) {
            (void)BlendTransitionAntiGhostImpl(wide_view, tele_view, tele_valid_small,
                                               alpha, qr.valid ? &qr : nullptr, canvas, &ghost_ratio);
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

    // Motion-Adaptive Temporal Noise Reduction on zoomed canvas (z >= 1.35x, <0.35ms, <0.7MB):
    // Kills static pixel shimmer/dancing while snapping moving/panning/zooming pixels to 100% cur.
    const int active_cam_id = (alpha <= 0.001f) ? 0 : ((alpha >= 0.999f) ? 1 : 2);
    const uint64_t active_seq = (active_cam_id == 1) ? frame.tele.seq : frame.wide.seq;
    if (!scratch_lock.owns_lock()) {
        scratch_lock.lock();
    }
    if (tnr_active && z >= 1.35f && active_cam_id != 2) {
        const float tnr_str = zoom_tnr_strength_.load(std::memory_order_relaxed);
        const bool need_reset = (std::fabs(z - tnr_prev_z_) > 0.015f) ||
                                (active_cam_id != tnr_prev_cam_) ||
                                (active_seq == tnr_prev_seq_);
        if (need_reset) {
            canvas.copyTo(tnr_prev_bgr_);
        } else {
            (void)ApplyMotionAdaptiveTnrStep(canvas, tnr_prev_bgr_, tnr_str, cur_stress);
        }
        tnr_prev_z_ = z;
        tnr_prev_cam_ = active_cam_id;
        tnr_prev_seq_ = active_seq;
    } else if (active_cam_id == 2) {
        // Cross-fade transition is transient (~180ms): invalidate TNR history cleanly without 2.76MB copy
        tnr_prev_cam_ = 2;
        tnr_prev_z_ = z;
        tnr_prev_seq_ = active_seq;
    } else {
        if (!tnr_prev_bgr_.empty()) {
            tnr_prev_bgr_.release();  // Reclaim memory immediately when back at 1.0x!
        }
        if (!scratch_blur_.empty()) {
            scratch_blur_.release();
        }
        if (!scratch_y_up_.empty()) {
            scratch_y_up_.release();
        }
        if (!scratch_uv_up_.empty()) {
            scratch_uv_up_.release();
        }
    }
    scratch_lock.unlock();

    if (draw_hud) {
        DrawZoomHud(canvas, has_wide, has_tele, alpha, cf_weight_applied > 0.02f);
    }

    return CAM_RESULT_SUCCESS;
}

void ZoomSatController::DrawZoomHud(cv::Mat& canvas,
                                    bool has_wide,
                                    bool has_tele,
                                    float blend_alpha,
                                    bool center_fusion_active) const {
    if (canvas.empty() || canvas.cols < 64 || canvas.rows < 40) return;
    const float z = GetZoomRatio();
    const auto al = aligner_.GetAlignment();
    float h_start = 1.55f, h_end = 1.85f, s = kDefaultOpticalScale;
    ComputeHandoffParams(al, h_start, h_end, s);
    const auto msrc = main_source_.load(std::memory_order_relaxed);
    float alpha = blend_alpha;
    if (alpha < 0.0f) {
        if (!has_wide) alpha = 1.0f;
        else if (!has_tele) alpha = 0.0f;
        else if (msrc == domain::MainCameraSource::FORCE_WIDE) alpha = 0.0f;
        else if (msrc == domain::MainCameraSource::FORCE_TELE) alpha = 1.0f;
        else if (z <= h_start) alpha = 0.0f;
        else if (z >= h_end) alpha = 1.0f;
        else {
            const float lin_a = (z - h_start) / std::max(0.01f, h_end - h_start);
            alpha = lin_a * lin_a * (3.0f - 2.0f * lin_a);
        }
    }

    cv::rectangle(canvas, cv::Point(0, 0), cv::Point(canvas.cols, 32),
                  cv::Scalar(16, 18, 22), cv::FILLED);
    const char* active_str = (alpha <= 0.001f) ? (center_fusion_active ? "WIDE+CF" : "WIDE")
                                               : ((alpha >= 0.999f) ? "TELE" : "FUSION");
    if (!has_wide && has_tele && z < h_start && msrc == domain::MainCameraSource::AUTO_SAT) {
        active_str = "WARMUP_WIDE";
    } else if (has_wide && !has_tele && z >= h_end && msrc == domain::MainCameraSource::AUTO_SAT) {
        active_str = "WARMUP_TELE";
    }
    char hud[240];
    std::snprintf(hud, sizeof(hud),
                  "MAIN[%s] %.2fx [%s a=%.2f AG=%s] | Align:%s (s=%.2fx in=%d)",
                  domain::MainCameraSourceToStr(msrc),
                  static_cast<double>(z), active_str, static_cast<double>(alpha),
                  anti_ghost_.load(std::memory_order_relaxed) ? "ON" : "OFF",
                  al.locked ? "LOCKED" : (al.valid ? "HOLD" : "SEARCH"),
                  static_cast<double>(al.scale), al.inliers);
    cv::putText(canvas, hud, cv::Point(10, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.52,
                al.locked ? cv::Scalar(80, 240, 140) : cv::Scalar(80, 200, 255),
                1, cv::LINE_AA);
}

CamResult ZoomSatController::RenderZoomJpeg(const domain::SyncedDualFrame& frame,
                                            int out_width,
                                            int out_height,
                                            int jpeg_quality,
                                            std::vector<uint8_t>& out_jpeg,
                                            const ports::IFrameComposer::BgrTileHook& post_hook,
                                            const ColorShadingCorrector* tele_lsc) const {
    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::RenderZoomJpeg");
    cv::Mat canvas;
    CamResult r = RenderZoomFrame(frame, out_width, out_height, canvas, post_hook, tele_lsc, true);
    if (CAM_FAILED(r)) {
        return r;
    }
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
    st.max_zoom = max_zoom_.load(std::memory_order_relaxed);
    st.smooth_ms = smooth_ms_.load(std::memory_order_relaxed);
    st.anti_ghost_enabled = anti_ghost_.load(std::memory_order_relaxed);
    st.color_match_enabled = color_match_.load(std::memory_order_relaxed);
    st.zoom_denoise_enabled = zoom_denoise_.load(std::memory_order_relaxed);
    st.last_ghost_ratio = last_ghost_ratio_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        st.lens_profile = lens_profile_;
    }
    st.main_source = main_source_.load(std::memory_order_relaxed);
    st.sat_power_save = power_save_.load(std::memory_order_relaxed);
    st.power_mode = current_power_mode;
    st.alignment = aligner_.GetAlignment();

    float h_start = 3.50f, h_end = 4.25f, s = kDefaultOpticalScale;
    ComputeHandoffParams(st.alignment, h_start, h_end, s);
    st.handoff_zoom = s;

    if (current_power_mode == domain::SensorPowerMode::SINGLE_WIDE ||
        st.main_source == domain::MainCameraSource::FORCE_WIDE) {
        st.blend_alpha = 0.0f;
        st.active_camera = domain::CameraId::WIDE;
    } else if (current_power_mode == domain::SensorPowerMode::SINGLE_TELE ||
               st.main_source == domain::MainCameraSource::FORCE_TELE) {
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
