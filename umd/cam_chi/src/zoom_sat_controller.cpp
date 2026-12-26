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

// L1-cached 2-row separable bilinear resize for 1-channel Y plane (NEON vertical pass, zero heap allocs;
// ~0.45ms for 492x276 -> 1280x720 vs ~2.7ms single-threaded cv::resize!).
void FastResizeU8Linear(const cv::Mat& src, cv::Mat& dst, int dw, int dh) {
    if (src.empty() || src.type() != CV_8UC1 || dw <= 0 || dh <= 0) return;
    const int sw = src.cols;
    const int sh = src.rows;
    if (sw == dw && sh == dh) {
        src.copyTo(dst);
        return;
    }
    if (dw > 2048 || sw < 2 || sh < 2 || sw > dw || sh > dh) {
        cv::resize(src, dst, cv::Size(dw, dh), 0, 0, cv::INTER_LINEAR);
        return;
    }
    dst.create(dh, dw, CV_8UC1);

    uint16_t x0[2048];
    uint16_t x1[2048];
    uint16_t wx[2048];
    const float sx = static_cast<float>(sw) / static_cast<float>(dw);
    for (int x = 0; x < dw; ++x) {
        const float fx = std::max(0.0f, std::min(static_cast<float>(sw - 1),
                                                 (static_cast<float>(x) + 0.5f) * sx - 0.5f));
        const int i0 = static_cast<int>(fx);
        x0[x] = static_cast<uint16_t>(i0);
        x1[x] = static_cast<uint16_t>(std::min(sw - 1, i0 + 1));
        wx[x] = static_cast<uint16_t>(std::lround((fx - static_cast<float>(i0)) * 256.0f));
    }

    uint8_t hrow0[2048];
    uint8_t hrow1[2048];
    int cached_y0 = -1;
    int cached_y1 = -1;

    auto build_hrow = [&](int sy, uint8_t* out) {
        const uint8_t* __restrict__ sr = src.ptr<uint8_t>(sy);
        for (int x = 0; x < dw; ++x) {
            const uint32_t w1 = wx[x];
            const uint32_t w0 = 256U - w1;
            out[x] = static_cast<uint8_t>((sr[x0[x]] * w0 + sr[x1[x]] * w1 + 128U) >> 8);
        }
    };

    const float sy_scale = static_cast<float>(sh) / static_cast<float>(dh);
    for (int y = 0; y < dh; ++y) {
        const float fy = std::max(0.0f, std::min(static_cast<float>(sh - 1),
                                                 (static_cast<float>(y) + 0.5f) * sy_scale - 0.5f));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(sh - 1, y0 + 1);
        const uint32_t wy1 = static_cast<uint32_t>(std::lround((fy - static_cast<float>(y0)) * 256.0f));
        const uint32_t wy0 = 256U - wy1;

        if (y0 != cached_y0) {
            if (y0 == cached_y1) {
                std::memcpy(hrow0, hrow1, static_cast<size_t>(dw));
            } else {
                build_hrow(y0, hrow0);
            }
            cached_y0 = y0;
        }
        if (y1 != cached_y1) {
            if (y1 == y0) {
                std::memcpy(hrow1, hrow0, static_cast<size_t>(dw));
            } else {
                build_hrow(y1, hrow1);
            }
            cached_y1 = y1;
        }

        uint8_t* __restrict__ out = dst.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        const uint16x8_t v_w0 = vdupq_n_u16(static_cast<uint16_t>(wy0));
        const uint16x8_t v_w1 = vdupq_n_u16(static_cast<uint16_t>(wy1));
        for (; x + 16 <= dw; x += 16) {
            const uint8x16_t r0 = vld1q_u8(hrow0 + x);
            const uint8x16_t r1 = vld1q_u8(hrow1 + x);
            const uint16x8_t lo = vmlaq_u16(vmulq_u16(vmovl_u8(vget_low_u8(r0)), v_w0),
                                            vmovl_u8(vget_low_u8(r1)), v_w1);
            const uint16x8_t hi = vmlaq_u16(vmulq_u16(vmovl_u8(vget_high_u8(r0)), v_w0),
                                            vmovl_u8(vget_high_u8(r1)), v_w1);
            vst1q_u8(out + x, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
        }
#endif
        for (; x < dw; ++x) {
            out[x] = static_cast<uint8_t>((hrow0[x] * wy0 + hrow1[x] * wy1 + 128U) >> 8);
        }
    }
}

// L1-cached 2-row separable bilinear resize for interleaved 2-channel UV plane (NEON vertical pass).
void FastResizeUvLinear(const cv::Mat& src, cv::Mat& dst, int dw, int dh) {
    if (src.empty() || src.type() != CV_8UC2 || dw <= 0 || dh <= 0) return;
    const int sw = src.cols;
    const int sh = src.rows;
    if (sw == dw && sh == dh) {
        src.copyTo(dst);
        return;
    }
    if (dw > 1024 || sw < 2 || sh < 2 || sw > dw || sh > dh) {
        cv::resize(src, dst, cv::Size(dw, dh), 0, 0, cv::INTER_LINEAR);
        return;
    }
    dst.create(dh, dw, CV_8UC2);

    uint16_t x0[1024];
    uint16_t x1[1024];
    uint16_t wx[1024];
    const float sx = static_cast<float>(sw) / static_cast<float>(dw);
    for (int x = 0; x < dw; ++x) {
        const float fx = std::max(0.0f, std::min(static_cast<float>(sw - 1),
                                                 (static_cast<float>(x) + 0.5f) * sx - 0.5f));
        const int i0 = static_cast<int>(fx);
        x0[x] = static_cast<uint16_t>(i0 * 2);
        x1[x] = static_cast<uint16_t>(std::min(sw - 1, i0 + 1) * 2);
        wx[x] = static_cast<uint16_t>(std::lround((fx - static_cast<float>(i0)) * 256.0f));
    }

    uint8_t hrow0[2048];
    uint8_t hrow1[2048];
    int cached_y0 = -1;
    int cached_y1 = -1;
    const int row_bytes = dw * 2;

    auto build_hrow = [&](int sy, uint8_t* out) {
        const uint8_t* __restrict__ sr = src.ptr<uint8_t>(sy);
        for (int x = 0; x < dw; ++x) {
            const uint32_t w1 = wx[x];
            const uint32_t w0 = 256U - w1;
            const int o0 = x0[x];
            const int o1 = x1[x];
            out[x * 2 + 0] = static_cast<uint8_t>((sr[o0 + 0] * w0 + sr[o1 + 0] * w1 + 128U) >> 8);
            out[x * 2 + 1] = static_cast<uint8_t>((sr[o0 + 1] * w0 + sr[o1 + 1] * w1 + 128U) >> 8);
        }
    };

    const float sy_scale = static_cast<float>(sh) / static_cast<float>(dh);
    for (int y = 0; y < dh; ++y) {
        const float fy = std::max(0.0f, std::min(static_cast<float>(sh - 1),
                                                 (static_cast<float>(y) + 0.5f) * sy_scale - 0.5f));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(sh - 1, y0 + 1);
        const uint32_t wy1 = static_cast<uint32_t>(std::lround((fy - static_cast<float>(y0)) * 256.0f));
        const uint32_t wy0 = 256U - wy1;

        if (y0 != cached_y0) {
            if (y0 == cached_y1) {
                std::memcpy(hrow0, hrow1, static_cast<size_t>(row_bytes));
            } else {
                build_hrow(y0, hrow0);
            }
            cached_y0 = y0;
        }
        if (y1 != cached_y1) {
            if (y1 == y0) {
                std::memcpy(hrow1, hrow0, static_cast<size_t>(row_bytes));
            } else {
                build_hrow(y1, hrow1);
            }
            cached_y1 = y1;
        }

        uint8_t* __restrict__ out = dst.ptr<uint8_t>(y);
        int b = 0;
#if defined(__aarch64__)
        const uint16x8_t v_w0 = vdupq_n_u16(static_cast<uint16_t>(wy0));
        const uint16x8_t v_w1 = vdupq_n_u16(static_cast<uint16_t>(wy1));
        for (; b + 16 <= row_bytes; b += 16) {
            const uint8x16_t r0 = vld1q_u8(hrow0 + b);
            const uint8x16_t r1 = vld1q_u8(hrow1 + b);
            const uint16x8_t lo = vmlaq_u16(vmulq_u16(vmovl_u8(vget_low_u8(r0)), v_w0),
                                            vmovl_u8(vget_low_u8(r1)), v_w1);
            const uint16x8_t hi = vmlaq_u16(vmulq_u16(vmovl_u8(vget_high_u8(r0)), v_w0),
                                            vmovl_u8(vget_high_u8(r1)), v_w1);
            vst1q_u8(out + b, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
        }
#endif
        for (; b < row_bytes; ++b) {
            out[b] = static_cast<uint8_t>((hrow0[b] * wy0 + hrow1[b] * wy1 + 128U) >> 8);
        }
    }
}

// Fast AArch64 NEON BT.601 studio-range NV12/NV21 -> BGR (processes 2 rows x 16px = 32px/iter,
// sharing each UV load across both rows; ~3-4x faster than single-threaded cv::cvtColorTwoPlane
// on Cortex-A78AE with <=1 LSB parity!).
void Nv12TwoPlaneToBgrFast(const cv::Mat& y_plane, const cv::Mat& uv_plane, cv::Mat& dst,
                           bool is_nv21) {
    const int w = y_plane.cols;
    const int h = y_plane.rows;
    if (w <= 0 || h <= 0 || (w & 1) != 0 || (h & 1) != 0 ||
        uv_plane.cols != (w / 2) || uv_plane.rows != (h / 2) ||
        y_plane.type() != CV_8UC1 || uv_plane.type() != CV_8UC2) {
        cv::cvtColorTwoPlane(y_plane, uv_plane, dst,
                             is_nv21 ? cv::COLOR_YUV2BGR_NV21 : cv::COLOR_YUV2BGR_NV12);
        return;
    }
    dst.create(h, w, CV_8UC3);
#if defined(__aarch64__)
    const int16x8_t v_126 = vdupq_n_s16(126);
    const int16x8_t v_128 = vdupq_n_s16(128);
    const int16x8_t v_32 = vdupq_n_s16(32);
    const int16x8_t v_75 = vdupq_n_s16(75);
    const int16x8_t v_129 = vdupq_n_s16(129);
    const int16x8_t v_102 = vdupq_n_s16(102);
    const int16x8_t v_25 = vdupq_n_s16(25);
    const int16x8_t v_52 = vdupq_n_s16(52);

    auto convert_row8 = [&](uint8x8_t y8, int16x8_t du_b, int16x8_t dg, int16x8_t dv_r,
                            uint8x8_t& ob, uint8x8_t& og, uint8x8_t& or_) {
        const int16x8_t yc = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(y8)), v_126);
        // 74.5 * yc + 32 == (298/4) * (Y - 126) + 32; strictly within int16_t range with UV terms!
        const int16x8_t yt = vaddq_s16(vsubq_s16(vmulq_s16(yc, v_75), vshrq_n_s16(yc, 1)), v_32);
        ob = vqmovun_s16(vaddq_s16(vshrq_n_s16(vaddq_s16(yt, du_b), 6), v_128));
        og = vqmovun_s16(vaddq_s16(vshrq_n_s16(vaddq_s16(yt, dg), 6), v_128));
        or_ = vqmovun_s16(vaddq_s16(vshrq_n_s16(vaddq_s16(yt, dv_r), 6), v_128));
    };

    for (int y = 0; y < h; y += 2) {
        const uint8_t* __restrict__ y0_ptr = y_plane.ptr<uint8_t>(y);
        const uint8_t* __restrict__ y1_ptr = y_plane.ptr<uint8_t>(y + 1);
        const uint8_t* __restrict__ uv_ptr = uv_plane.ptr<uint8_t>(y >> 1);
        uint8_t* __restrict__ d0_ptr = dst.ptr<uint8_t>(y);
        uint8_t* __restrict__ d1_ptr = dst.ptr<uint8_t>(y + 1);
        int x = 0;
        for (; x + 16 <= w; x += 16) {
            const uint8x8x2_t uv = vld2_u8(uv_ptr + x);
            const uint8x8_t u8 = is_nv21 ? uv.val[1] : uv.val[0];
            const uint8x8_t v8 = is_nv21 ? uv.val[0] : uv.val[1];
            const int16x8_t u_s = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(u8)), v_128);
            const int16x8_t v_s = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(v8)), v_128);

            const int16x8_t db_c = vmulq_s16(u_s, v_129);
            const int16x8_t dr_c = vmulq_s16(v_s, v_102);
            const int16x8_t dg_c = vnegq_s16(vmlaq_s16(vmulq_s16(u_s, v_25), v_s, v_52));

            // Duplicate each chroma sample horizontally for 2 pixels -> lo (0..7), hi (8..15)
            const int16x8_t db_lo = vzip1q_s16(db_c, db_c);
            const int16x8_t db_hi = vzip2q_s16(db_c, db_c);
            const int16x8_t dg_lo = vzip1q_s16(dg_c, dg_c);
            const int16x8_t dg_hi = vzip2q_s16(dg_c, dg_c);
            const int16x8_t dr_lo = vzip1q_s16(dr_c, dr_c);
            const int16x8_t dr_hi = vzip2q_s16(dr_c, dr_c);

            const uint8x16_t r0y = vld1q_u8(y0_ptr + x);
            uint8x8_t b0_lo, g0_lo, r0_lo, b0_hi, g0_hi, r0_hi;
            convert_row8(vget_low_u8(r0y), db_lo, dg_lo, dr_lo, b0_lo, g0_lo, r0_lo);
            convert_row8(vget_high_u8(r0y), db_hi, dg_hi, dr_hi, b0_hi, g0_hi, r0_hi);
            uint8x16x3_t out0;
            out0.val[0] = vcombine_u8(b0_lo, b0_hi);
            out0.val[1] = vcombine_u8(g0_lo, g0_hi);
            out0.val[2] = vcombine_u8(r0_lo, r0_hi);
            vst3q_u8(d0_ptr + x * 3, out0);

            const uint8x16_t r1y = vld1q_u8(y1_ptr + x);
            uint8x8_t b1_lo, g1_lo, r1_lo, b1_hi, g1_hi, r1_hi;
            convert_row8(vget_low_u8(r1y), db_lo, dg_lo, dr_lo, b1_lo, g1_lo, r1_lo);
            convert_row8(vget_high_u8(r1y), db_hi, dg_hi, dr_hi, b1_hi, g1_hi, r1_hi);
            uint8x16x3_t out1;
            out1.val[0] = vcombine_u8(b1_lo, b1_hi);
            out1.val[1] = vcombine_u8(g1_lo, g1_hi);
            out1.val[2] = vcombine_u8(r1_lo, r1_hi);
            vst3q_u8(d1_ptr + x * 3, out1);
        }
        for (; x < w; x += 2) {
            const int u = static_cast<int>(uv_ptr[is_nv21 ? (x + 1) : x]) - 128;
            const int v = static_cast<int>(uv_ptr[is_nv21 ? x : (x + 1)]) - 128;
            const int db = 516 * u;
            const int dg = -100 * u - 208 * v;
            const int dr = 409 * v;
            auto put_px = [&](uint8_t yv, uint8_t* p) {
                const int c = std::max(0, static_cast<int>(yv) - 16);
                const int ysc = 298 * c + 128;
                const int b = (ysc + db) >> 8;
                const int g = (ysc + dg) >> 8;
                const int r = (ysc + dr) >> 8;
                p[0] = static_cast<uint8_t>(b < 0 ? 0 : (b > 255 ? 255 : b));
                p[1] = static_cast<uint8_t>(g < 0 ? 0 : (g > 255 ? 255 : g));
                p[2] = static_cast<uint8_t>(r < 0 ? 0 : (r > 255 ? 255 : r));
            };
            put_px(y0_ptr[x], d0_ptr + x * 3);
            put_px(y0_ptr[x + 1], d0_ptr + (x + 1) * 3);
            put_px(y1_ptr[x], d1_ptr + x * 3);
            put_px(y1_ptr[x + 1], d1_ptr + (x + 1) * 3);
        }
    }
#else
    cv::cvtColorTwoPlane(y_plane, uv_plane, dst,
                         is_nv21 ? cv::COLOR_YUV2BGR_NV21 : cv::COLOR_YUV2BGR_NV12);
#endif
}

inline cv::Mat MakeReusableU8Plane(std::vector<uint8_t>& buf, int h, int w) {
    if (h <= 0 || w <= 0) return cv::Mat();
    const size_t need = static_cast<size_t>(h) * static_cast<size_t>(w);
    if (buf.size() < need) {
        buf.resize(need);
    }
    return cv::Mat(h, w, CV_8UC1, buf.data());
}

inline cv::Mat MakeReusableUvPlane(std::vector<uint8_t>& buf, int h, int w) {
    if (h <= 0 || w <= 0) return cv::Mat();
    const size_t need = static_cast<size_t>(h) * static_cast<size_t>(w) * 2U;
    if (buf.size() < need) {
        buf.resize(need);
    }
    return cv::Mat(h, w, CV_8UC2, buf.data());
}

// Ultra-fast 1-channel separable [1, 2, 1] / 4 blur (NEON vrhaddq_u8: ~0.18ms @ 1280x720,
// ~5.5x faster than cv::GaussianBlur(3x3) with zero allocations when scratch is provided).
void FastBlurY3x3(const cv::Mat& src, cv::Mat& dst, cv::Mat* tmp_buf = nullptr,
                  std::vector<uint8_t>* tmp_vec = nullptr) {
    if (src.empty() || src.type() != CV_8UC1 || src.cols < 4 || src.rows < 4) {
        if (&src != &dst) src.copyTo(dst);
        return;
    }
    const int w = src.cols;
    const int h = src.rows;
    cv::Mat local_tmp;
    cv::Mat* tmp_ptr = nullptr;
    if (tmp_vec) {
        local_tmp = MakeReusableU8Plane(*tmp_vec, h, w);
        tmp_ptr = &local_tmp;
    } else if (tmp_buf && tmp_buf != &src && tmp_buf != &dst) {
        tmp_ptr = tmp_buf;
        tmp_ptr->create(h, w, CV_8UC1);
    } else {
        local_tmp.create(h, w, CV_8UC1);
        tmp_ptr = &local_tmp;
    }
    cv::Mat& tmp = *tmp_ptr;

    // Horizontal [1, 2, 1] / 4
    for (int y = 0; y < h; ++y) {
        const uint8_t* __restrict__ s = src.ptr<uint8_t>(y);
        uint8_t* __restrict__ t = tmp.ptr<uint8_t>(y);
        t[0] = static_cast<uint8_t>((3 * s[0] + s[1] + 2) >> 2);
        int x = 1;
#if defined(__aarch64__)
        for (; x + 16 < w; x += 16) {
            const uint8x16_t vl = vld1q_u8(s + x - 1);
            const uint8x16_t vc = vld1q_u8(s + x);
            const uint8x16_t vr = vld1q_u8(s + x + 1);
            vst1q_u8(t + x, vrhaddq_u8(vrhaddq_u8(vl, vr), vc));
        }
#endif
        for (; x < w - 1; ++x) {
            t[x] = static_cast<uint8_t>((s[x - 1] + 2 * s[x] + s[x + 1] + 2) >> 2);
        }
        t[w - 1] = static_cast<uint8_t>((s[w - 2] + 3 * s[w - 1] + 2) >> 2);
    }

    dst.create(h, w, CV_8UC1);
    // Vertical [1, 2, 1] / 4
    for (int y = 0; y < h; ++y) {
        const uint8_t* __restrict__ r0 = tmp.ptr<uint8_t>(std::max(0, y - 1));
        const uint8_t* __restrict__ r1 = tmp.ptr<uint8_t>(y);
        const uint8_t* __restrict__ r2 = tmp.ptr<uint8_t>(std::min(h - 1, y + 1));
        uint8_t* __restrict__ d = dst.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        for (; x + 16 <= w; x += 16) {
            const uint8x16_t v0 = vld1q_u8(r0 + x);
            const uint8x16_t v1 = vld1q_u8(r1 + x);
            const uint8x16_t v2 = vld1q_u8(r2 + x);
            vst1q_u8(d + x, vrhaddq_u8(vrhaddq_u8(v0, v2), v1));
        }
#endif
        for (; x < w; ++x) {
            d[x] = static_cast<uint8_t>((r0[x] + 2 * r1[x] + r2[x] + 2) >> 2);
        }
    }
}

// Fast direct NV12/NV21 inverse-affine warp into planar Y (dw x dh) + UV (dw/2 x dh/2):
// eliminates full-frame Nv12ToBgr + 3-channel BGR warp (~4.5x faster than BGR warp on ARM64!).
bool FastWarpAffineNv12Planes(const domain::FrameBuffer& fb,
                              const cv::Mat& M,
                              cv::Size dst_size,
                              cv::Mat& out_y,
                              cv::Mat& out_uv,
                              bool warp_uv = true) {
    if (!fb.HasValidPixels() ||
        (fb.format != domain::PixelFormat::NV12 && fb.format != domain::PixelFormat::NV21) ||
        fb.width < 4 || fb.height < 4 ||
        dst_size.width < 2 || dst_size.height < 2 ||
        (dst_size.width & 1) != 0 || (dst_size.height & 1) != 0) {
        return false;
    }

    const int sw = fb.width;
    const int sh = fb.height;
    const int dw = dst_size.width;
    const int dh = dst_size.height;
    out_y.create(dh, dw, CV_8UC1);
    if (warp_uv) {
        out_uv.create(dh / 2, dw / 2, CV_8UC2);
    }

    const double m00 = M.at<double>(0, 0);
    const double m01 = M.at<double>(0, 1);
    const double m02 = M.at<double>(0, 2);
    const double m10 = M.at<double>(1, 0);
    const double m11 = M.at<double>(1, 1);
    const double m12 = M.at<double>(1, 2);

    // 1. 1-channel Y plane Q16 bilinear warp (caches row pointers across runs of constant iy)
    {
        const int32_t step_x = static_cast<int32_t>(std::llround(m00 * 65536.0));
        const int32_t step_y = static_cast<int32_t>(std::llround(m10 * 65536.0));
        const int max_x = sw - 1;
        const int max_y = sh - 1;
        const int32_t max_xq = max_x << 16;
        const int32_t max_yq = max_y << 16;
        const size_t ystep = static_cast<size_t>(fb.YStride());
        const uint8_t* __restrict__ ydata = fb.YPlane();

        for (int v = 0; v < dh; ++v) {
            int32_t xq = static_cast<int32_t>(std::llround((m01 * static_cast<double>(v) + m02) * 65536.0));
            int32_t yq = static_cast<int32_t>(std::llround((m11 * static_cast<double>(v) + m12) * 65536.0));
            uint8_t* __restrict__ out = out_y.ptr<uint8_t>(v);

            const int64_t xq_end = static_cast<int64_t>(xq) + static_cast<int64_t>(step_x) * (dw - 1);
            const int64_t yq_end = static_cast<int64_t>(yq) + static_cast<int64_t>(step_y) * (dw - 1);
            const bool row_inside =
                (xq >= 0 && xq < max_xq && xq_end >= 0 && xq_end < max_xq &&
                 yq >= 0 && yq < max_yq && yq_end >= 0 && yq_end < max_yq);

            if (row_inside) {
                int cached_iy = yq >> 16;
                const uint8_t* r0 = ydata + static_cast<size_t>(cached_iy) * ystep;
                const uint8_t* r1 = r0 + ystep;
                int u = 0;
#if defined(__aarch64__)
                if (step_x > 0 && step_x <= 131072) {
                    const int32x4_t v_step_x4 = vdupq_n_s32(step_x);
                    const int32x4_t v_step_y4 = vdupq_n_s32(step_y);
                    const int32x4_t v_k0123 = {0, 1, 2, 3};
                    const int32x4_t v_k4567 = {4, 5, 6, 7};
                    const int32x4_t v_dx_lo = vmulq_s32(v_k0123, v_step_x4);
                    const int32x4_t v_dx_hi = vmulq_s32(v_k4567, v_step_x4);
                    const int32x4_t v_dy_lo = vmulq_s32(v_k0123, v_step_y4);
                    const int32x4_t v_dy_hi = vmulq_s32(v_k4567, v_step_y4);
                    const int32x4_t v_ff = vdupq_n_s32(0xFF);
                    const uint16x8_t v_256 = vdupq_n_u16(256);
                    const uint8x8_t v_one = vdup_n_u8(1);
                    const int32_t sx7 = step_x * 7;
                    const int32_t sy7 = step_y * 7;
                    for (; u + 8 <= dw; ) {
                        const int ix0 = xq >> 16;
                        const int iy0 = yq >> 16;
                        const int ix7 = (xq + sx7) >> 16;
                        const int iy7 = (yq + sy7) >> 16;
                        if (__builtin_expect(iy0 == iy7 && ix7 >= ix0 && (ix7 - ix0) <= 14 && (ix0 + 16) <= sw, 1)) {
                            if (__builtin_expect(iy0 != cached_iy, 0)) {
                                cached_iy = iy0;
                                r0 = ydata + static_cast<size_t>(iy0) * ystep;
                                r1 = r0 + ystep;
                            }
                            const uint8x16_t row0_16 = vld1q_u8(r0 + ix0);
                            const uint8x16_t row1_16 = vld1q_u8(r1 + ix0);
                            const int32x4_t xq_lo = vaddq_s32(vdupq_n_s32(xq), v_dx_lo);
                            const int32x4_t xq_hi = vaddq_s32(vdupq_n_s32(xq), v_dx_hi);
                            const int32x4_t yq_lo = vaddq_s32(vdupq_n_s32(yq), v_dy_lo);
                            const int32x4_t yq_hi = vaddq_s32(vdupq_n_s32(yq), v_dy_hi);

                            const int32x4_t v_ix0 = vdupq_n_s32(ix0);
                            const uint16x8_t off16 = vcombine_u16(
                                vmovn_u32(vreinterpretq_u32_s32(vsubq_s32(vshrq_n_s32(xq_lo, 16), v_ix0))),
                                vmovn_u32(vreinterpretq_u32_s32(vsubq_s32(vshrq_n_s32(xq_hi, 16), v_ix0))));
                            const uint8x8_t idx0 = vmovn_u16(off16);
                            const uint8x8_t idx1 = vadd_u8(idx0, v_one);

                            const uint8x8_t p00 = vqtbl1_u8(row0_16, idx0);
                            const uint8x8_t p01 = vqtbl1_u8(row0_16, idx1);
                            const uint8x8_t p10 = vqtbl1_u8(row1_16, idx0);
                            const uint8x8_t p11 = vqtbl1_u8(row1_16, idx1);

                            const uint16x8_t fx = vcombine_u16(
                                vmovn_u32(vreinterpretq_u32_s32(vandq_s32(vshrq_n_s32(xq_lo, 8), v_ff))),
                                vmovn_u32(vreinterpretq_u32_s32(vandq_s32(vshrq_n_s32(xq_hi, 8), v_ff))));
                            const uint16x8_t fy = vcombine_u16(
                                vmovn_u32(vreinterpretq_u32_s32(vandq_s32(vshrq_n_s32(yq_lo, 8), v_ff))),
                                vmovn_u32(vreinterpretq_u32_s32(vandq_s32(vshrq_n_s32(yq_hi, 8), v_ff))));
                            const uint16x8_t ifx = vsubq_u16(v_256, fx);
                            const uint16x8_t ify = vsubq_u16(v_256, fy);

                            const uint16x8_t top = vrshrq_n_u16(
                                vmlaq_u16(vmulq_u16(vmovl_u8(p00), ifx), vmovl_u8(p01), fx), 8);
                            const uint16x8_t bot = vrshrq_n_u16(
                                vmlaq_u16(vmulq_u16(vmovl_u8(p10), ifx), vmovl_u8(p11), fx), 8);
                            const uint8x8_t res = vrshrn_n_u16(
                                vmlaq_u16(vmulq_u16(top, ify), bot, fy), 8);
                            vst1_u8(out + u, res);
                            xq += step_x * 8;
                            yq += step_y * 8;
                            u += 8;
                        } else {
                            if (iy0 != cached_iy) {
                                cached_iy = iy0;
                                r0 = ydata + static_cast<size_t>(iy0) * ystep;
                                r1 = r0 + ystep;
                            }
                            const uint32_t fx_s = static_cast<uint32_t>((xq >> 8) & 0xFF);
                            const uint32_t fy_s = static_cast<uint32_t>((yq >> 8) & 0xFF);
                            const uint32_t ifx_s = 256U - fx_s;
                            const uint32_t ify_s = 256U - fy_s;
                            const uint32_t top_s = r0[ix0] * ifx_s + r0[ix0 + 1] * fx_s;
                            const uint32_t bot_s = r1[ix0] * ifx_s + r1[ix0 + 1] * fx_s;
                            out[u] = static_cast<uint8_t>((top_s * ify_s + bot_s * fy_s + 32768U) >> 16);
                            xq += step_x;
                            yq += step_y;
                            ++u;
                        }
                    }
                }
#endif
                for (; u < dw; ++u) {
                    const int ix = xq >> 16;
                    const int iy = yq >> 16;
                    if (__builtin_expect(iy != cached_iy, 0)) {
                        cached_iy = iy;
                        r0 = ydata + static_cast<size_t>(iy) * ystep;
                        r1 = r0 + ystep;
                    }
                    const uint32_t fx = static_cast<uint32_t>((xq >> 8) & 0xFF);
                    const uint32_t fy = static_cast<uint32_t>((yq >> 8) & 0xFF);
                    const uint32_t ifx = 256U - fx;
                    const uint32_t ify = 256U - fy;
                    const uint32_t top = r0[ix] * ifx + r0[ix + 1] * fx;
                    const uint32_t bot = r1[ix] * ifx + r1[ix + 1] * fx;
                    out[u] = static_cast<uint8_t>((top * ify + bot * fy + 32768U) >> 16);
                    xq += step_x;
                    yq += step_y;
                }
            } else {
                for (int u = 0; u < dw; ++u) {
                    const int32_t cx = (xq < 0) ? 0 : ((xq > max_xq) ? max_xq : xq);
                    const int32_t cy = (yq < 0) ? 0 : ((yq > max_yq) ? max_yq : yq);
                    const int ix0 = cx >> 16;
                    const int iy0 = cy >> 16;
                    const int ix1 = (ix0 < max_x) ? (ix0 + 1) : max_x;
                    const int iy1 = (iy0 < max_y) ? (iy0 + 1) : max_y;
                    const uint32_t fx = static_cast<uint32_t>((cx >> 8) & 0xFF);
                    const uint32_t fy = static_cast<uint32_t>((cy >> 8) & 0xFF);
                    const uint32_t ifx = 256U - fx;
                    const uint32_t ify = 256U - fy;
                    const uint8_t* r0 = ydata + static_cast<size_t>(iy0) * ystep;
                    const uint8_t* r1 = ydata + static_cast<size_t>(iy1) * ystep;
                    const uint32_t top = r0[ix0] * ifx + r0[ix1] * fx;
                    const uint32_t bot = r1[ix0] * ifx + r1[ix1] * fx;
                    out[u] = static_cast<uint8_t>((top * ify + bot * fy + 32768U) >> 16);
                    xq += step_x;
                    yq += step_y;
                }
            }
        }
    }

    if (!warp_uv) {
        return true;
    }

    // 2. Half-res 2-channel UV plane (1/4 pixels -> ~0.3ms!)
    {
        const int usw = sw / 2;
        const int ush = sh / 2;
        const int udw = dw / 2;
        const int udh = dh / 2;
        // Output chroma (uc, vc) maps to full-res (2*uc + 0.5, 2*vc + 0.5) -> src chroma (tx*0.5 - 0.25, ty*0.5 - 0.25)
        const double u_m02 = 0.5 * (m00 * 0.5 + m01 * 0.5 + m02) - 0.25;
        const double u_m12 = 0.5 * (m10 * 0.5 + m11 * 0.5 + m12) - 0.25;
        const int32_t step_x = static_cast<int32_t>(std::llround(m00 * 65536.0));
        const int32_t step_y = static_cast<int32_t>(std::llround(m10 * 65536.0));
        const int max_x = usw - 1;
        const int max_y = ush - 1;
        const int32_t max_xq = max_x << 16;
        const int32_t max_yq = max_y << 16;
        const size_t uvstep = static_cast<size_t>(fb.UvStride());
        const uint8_t* __restrict__ uvdata = fb.UvPlane();

        for (int v = 0; v < udh; ++v) {
            int32_t xq = static_cast<int32_t>(std::llround((m01 * static_cast<double>(v) + u_m02) * 65536.0));
            int32_t yq = static_cast<int32_t>(std::llround((m11 * static_cast<double>(v) + u_m12) * 65536.0));
            uint8_t* __restrict__ out = out_uv.ptr<uint8_t>(v);

            const int64_t xq_end = static_cast<int64_t>(xq) + static_cast<int64_t>(step_x) * (udw - 1);
            const int64_t yq_end = static_cast<int64_t>(yq) + static_cast<int64_t>(step_y) * (udw - 1);
            const bool row_inside =
                (xq >= 0 && xq < max_xq && xq_end >= 0 && xq_end < max_xq &&
                 yq >= 0 && yq < max_yq && yq_end >= 0 && yq_end < max_yq);

            if (row_inside) {
                // Fast rounded-nearest 4:2:0 chroma warp (1 uint16 load/px -> ~0.18ms vs ~1.1ms bilinear;
                // chroma is already half-resolution and smooth across 2x2 blocks).
                int32_t xqr = xq + 32768;
                int32_t yqr = yq + 32768;
                int cached_iy = yqr >> 16;
                const uint8_t* r0 = uvdata + static_cast<size_t>(cached_iy) * uvstep;
                for (int u = 0; u < udw; ++u) {
                    const int iy = yqr >> 16;
                    if (__builtin_expect(iy != cached_iy, 0)) {
                        cached_iy = iy;
                        r0 = uvdata + static_cast<size_t>(iy) * uvstep;
                    }
                    const int ix = xqr >> 16;
                    const uint8_t* p0 = r0 + static_cast<size_t>(ix) * 2U;
                    out[0] = p0[0];
                    out[1] = p0[1];
                    out += 2;
                    xqr += step_x;
                    yqr += step_y;
                }
            } else {
                for (int u = 0; u < udw; ++u) {
                    const int32_t cx = (xq < 0) ? 0 : ((xq > max_xq) ? max_xq : xq);
                    const int32_t cy = (yq < 0) ? 0 : ((yq > max_yq) ? max_yq : yq);
                    const int ix0 = cx >> 16;
                    const int iy0 = cy >> 16;
                    const int ix1 = (ix0 < max_x) ? (ix0 + 1) : max_x;
                    const int iy1 = (iy0 < max_y) ? (iy0 + 1) : max_y;
                    const uint32_t fx = static_cast<uint32_t>((cx >> 8) & 0xFF);
                    const uint32_t fy = static_cast<uint32_t>((cy >> 8) & 0xFF);
                    const uint32_t ifx = 256U - fx;
                    const uint32_t ify = 256U - fy;
                    const uint8_t* r0 = uvdata + static_cast<size_t>(iy0) * uvstep;
                    const uint8_t* r1 = uvdata + static_cast<size_t>(iy1) * uvstep;
                    const uint8_t* p00 = r0 + static_cast<size_t>(ix0) * 2U;
                    const uint8_t* p10 = r0 + static_cast<size_t>(ix1) * 2U;
                    const uint8_t* p01 = r1 + static_cast<size_t>(ix0) * 2U;
                    const uint8_t* p11 = r1 + static_cast<size_t>(ix1) * 2U;
                    const uint32_t u_top = p00[0] * ifx + p10[0] * fx;
                    const uint32_t u_bot = p01[0] * ifx + p11[0] * fx;
                    const uint32_t v_top = p00[1] * ifx + p10[1] * fx;
                    const uint32_t v_bot = p01[1] * ifx + p11[1] * fx;
                    out[0] = static_cast<uint8_t>((u_top * ify + u_bot * fy + 32768U) >> 16);
                    out[1] = static_cast<uint8_t>((v_top * ify + v_bot * fy + 32768U) >> 16);
                    out += 2;
                    xq += step_x;
                    yq += step_y;
                }
            }
        }
    }
    return true;
}

// Compute clamped normalized Tele sensor UV bounds [u0, v0, uw, vh] mapped by M over dst_size.
void ComputeMappedTeleLscUvBounds(const cv::Mat& M, cv::Size dst_size, int tele_w, int tele_h,
                                  float& out_u0, float& out_v0, float& out_uw, float& out_vh) noexcept {
    const double inv_w = 1.0 / static_cast<double>(std::max(1, tele_w - 1));
    const double inv_h = 1.0 / static_cast<double>(std::max(1, tele_h - 1));
    const double m00 = M.at<double>(0, 0), m01 = M.at<double>(0, 1), m02 = M.at<double>(0, 2);
    const double m10 = M.at<double>(1, 0), m11 = M.at<double>(1, 1), m12 = M.at<double>(1, 2);
    const double xs[4] = {0.0, static_cast<double>(dst_size.width - 1),
                          0.0, static_cast<double>(dst_size.width - 1)};
    const double ys[4] = {0.0, 0.0,
                          static_cast<double>(dst_size.height - 1),
                          static_cast<double>(dst_size.height - 1)};
    double u_min = 1.0, u_max = 0.0, v_min = 1.0, v_max = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double u = std::max(0.0, std::min(1.0, (m00 * xs[i] + m01 * ys[i] + m02) * inv_w));
        const double v = std::max(0.0, std::min(1.0, (m10 * xs[i] + m11 * ys[i] + m12) * inv_h));
        u_min = std::min(u_min, u);
        u_max = std::max(u_max, u);
        v_min = std::min(v_min, v);
        v_max = std::max(v_max, v);
    }
    out_u0 = static_cast<float>(u_min);
    out_v0 = static_cast<float>(v_min);
    out_uw = static_cast<float>(std::max(0.02, u_max - u_min));
    out_vh = static_cast<float>(std::max(0.02, v_max - v_min));
}

// Fast strided 2x2-box downsample to quarter/eighth-res (e.g. 1280x720 -> 160x90 in ~0.04ms vs 1.75ms INTER_AREA!).
void DownsampleBgrFast(const cv::Mat& src, cv::Mat& dst, int sw, int sh) {
    if (src.empty() || src.type() != CV_8UC3 || sw <= 0 || sh <= 0) return;
    const int W = src.cols;
    const int H = src.rows;
    if (W < sw * 2 || H < sh * 2) {
        cv::resize(src, dst, cv::Size(sw, sh), 0, 0, cv::INTER_LINEAR);
        return;
    }
    dst.create(sh, sw, CV_8UC3);
    const int32_t sx_q16 = static_cast<int32_t>((static_cast<int64_t>(W) << 16) / sw);
    const int32_t sy_q16 = static_cast<int32_t>((static_cast<int64_t>(H) << 16) / sh);
    const int max_x = W - 2;
    const int max_y = H - 2;
    for (int y = 0; y < sh; ++y) {
        const int iy = std::min(max_y, static_cast<int>((static_cast<int64_t>(y) * sy_q16 + (sy_q16 >> 1)) >> 16));
        const uint8_t* __restrict__ r0 = src.ptr<uint8_t>(iy);
        const uint8_t* __restrict__ r1 = src.ptr<uint8_t>(iy + 1);
        uint8_t* __restrict__ out = dst.ptr<uint8_t>(y);
        int32_t xq = sx_q16 >> 1;
        for (int x = 0; x < sw; ++x) {
            const int ix = std::min(max_x, xq >> 16);
            const int c0 = ix * 3;
            const int c1 = c0 + 3;
            out[0] = static_cast<uint8_t>((r0[c0 + 0] + r0[c1 + 0] + r1[c0 + 0] + r1[c1 + 0] + 2) >> 2);
            out[1] = static_cast<uint8_t>((r0[c0 + 1] + r0[c1 + 1] + r1[c0 + 1] + r1[c1 + 1] + 2) >> 2);
            out[2] = static_cast<uint8_t>((r0[c0 + 2] + r0[c1 + 2] + r1[c0 + 2] + r1[c1 + 2] + 2) >> 2);
            out += 3;
            xq += sx_q16;
        }
    }
}

// Fast strided 2x2-box NV12/NV21 -> small BGR thumbnail (~0.03ms for 80x45, zero full-res BGR!).
void DownsampleNv12ToBgrFast(const cv::Mat& y_plane, const cv::Mat& uv_plane, bool is_nv21,
                             cv::Mat& dst, int sw, int sh) {
    if (y_plane.empty() || uv_plane.empty() || sw <= 0 || sh <= 0) return;
    const int W = y_plane.cols;
    const int H = y_plane.rows;
    dst.create(sh, sw, CV_8UC3);
    const int32_t sx_q16 = static_cast<int32_t>((static_cast<int64_t>(W) << 16) / sw);
    const int32_t sy_q16 = static_cast<int32_t>((static_cast<int64_t>(H) << 16) / sh);
    const int max_x = std::max(0, W - 2);
    const int max_y = std::max(0, H - 2);
    const int max_uv_x = std::max(0, uv_plane.cols - 1);
    const int max_uv_y = std::max(0, uv_plane.rows - 1);
    for (int y = 0; y < sh; ++y) {
        const int iy = std::min(max_y, static_cast<int>((static_cast<int64_t>(y) * sy_q16 + (sy_q16 >> 1)) >> 16));
        const uint8_t* __restrict__ r0 = y_plane.ptr<uint8_t>(iy);
        const uint8_t* __restrict__ r1 = y_plane.ptr<uint8_t>(std::min(H - 1, iy + 1));
        const uint8_t* __restrict__ uv = uv_plane.ptr<uint8_t>(std::min(max_uv_y, iy >> 1));
        uint8_t* __restrict__ out = dst.ptr<uint8_t>(y);
        int32_t xq = sx_q16 >> 1;
        for (int x = 0; x < sw; ++x) {
            const int ix = std::min(max_x, xq >> 16);
            const int ix1 = std::min(W - 1, ix + 1);
            const int y_avg = (static_cast<int>(r0[ix]) + static_cast<int>(r0[ix1]) +
                               static_cast<int>(r1[ix]) + static_cast<int>(r1[ix1]) + 2) >> 2;
            const int uix = std::min(max_uv_x, ix >> 1) * 2;
            const int u = static_cast<int>(uv[is_nv21 ? (uix + 1) : uix]) - 128;
            const int v = static_cast<int>(uv[is_nv21 ? uix : (uix + 1)]) - 128;
            const int c = std::max(0, y_avg - 16);
            const int ysc = 298 * c + 128;
            const int b = (ysc + 516 * u) >> 8;
            const int g = (ysc - 100 * u - 208 * v) >> 8;
            const int r = (ysc + 409 * v) >> 8;
            out[0] = static_cast<uint8_t>(b < 0 ? 0 : (b > 255 ? 255 : b));
            out[1] = static_cast<uint8_t>(g < 0 ? 0 : (g > 255 ? 255 : g));
            out[2] = static_cast<uint8_t>(r < 0 ? 0 : (r > 255 ? 255 : r));
            out += 3;
            xq += sx_q16;
        }
    }
}

// Sample small BGR patch directly from NV12/NV21 Tele source via affine M_full (e.g. 64x36 in ~0.03ms!).
void SampleWarpedNv12ToSmallBgr(const domain::FrameBuffer& fb, const cv::Mat& M_full,
                                int full_w, int full_h, int sw, int sh,
                                const cv::Rect& roi_s, cv::Mat& dst_sub) {
    if (!fb.HasValidPixels() || roi_s.width <= 0 || roi_s.height <= 0 || sw <= 0 || sh <= 0) return;
    const bool is_nv21 = (fb.format == domain::PixelFormat::NV21);
    const int fw = fb.width;
    const int fh = fb.height;
    const int fuv_w = fw / 2;
    const int fuv_h = fh / 2;
    const size_t ystep = static_cast<size_t>(fb.YStride());
    const size_t uvstep = static_cast<size_t>(fb.UvStride());
    const uint8_t* __restrict__ yp = fb.YPlane();
    const uint8_t* __restrict__ uvp = fb.UvPlane();
    const double m00 = M_full.at<double>(0, 0), m01 = M_full.at<double>(0, 1), m02 = M_full.at<double>(0, 2);
    const double m10 = M_full.at<double>(1, 0), m11 = M_full.at<double>(1, 1), m12 = M_full.at<double>(1, 2);
    const double gx = static_cast<double>(full_w) / static_cast<double>(sw);
    const double gy = static_cast<double>(full_h) / static_cast<double>(sh);

    dst_sub.create(roi_s.height, roi_s.width, CV_8UC3);
    for (int ry = 0; ry < roi_s.height; ++ry) {
        const double ov = (static_cast<double>(roi_s.y + ry) + 0.5) * gy;
        uint8_t* __restrict__ out = dst_sub.ptr<uint8_t>(ry);
        for (int rx = 0; rx < roi_s.width; ++rx) {
            const double ou = (static_cast<double>(roi_s.x + rx) + 0.5) * gx;
            const int tx = std::max(0, std::min(fw - 1, static_cast<int>(std::lround(m00 * ou + m01 * ov + m02))));
            const int ty = std::max(0, std::min(fh - 1, static_cast<int>(std::lround(m10 * ou + m11 * ov + m12))));
            const int yv = static_cast<int>(yp[static_cast<size_t>(ty) * ystep + static_cast<size_t>(tx)]);
            const int uix = std::min(fuv_w - 1, tx >> 1) * 2;
            const int uiy = std::min(fuv_h - 1, ty >> 1);
            const uint8_t* uvr = uvp + static_cast<size_t>(uiy) * uvstep;
            const int u = static_cast<int>(uvr[is_nv21 ? (uix + 1) : uix]) - 128;
            const int v = static_cast<int>(uvr[is_nv21 ? uix : (uix + 1)]) - 128;
            const int c = std::max(0, yv - 16);
            const int ysc = 298 * c + 128;
            const int b = (ysc + 516 * u) >> 8;
            const int g = (ysc - 100 * u - 208 * v) >> 8;
            const int r = (ysc + 409 * v) >> 8;
            out[0] = static_cast<uint8_t>(b < 0 ? 0 : (b > 255 ? 255 : b));
            out[1] = static_cast<uint8_t>(g < 0 ? 0 : (g > 255 ? 255 : g));
            out[2] = static_cast<uint8_t>(r < 0 ? 0 : (r > 255 ? 255 : r));
            out += 3;
        }
    }
}

float ComputeNv12CenterRoiP05WithLut(const cv::Mat& y_plane, const uint8_t* y_lut = nullptr) {
    if (y_plane.empty() || y_plane.type() != CV_8UC1 || y_plane.cols < 16 || y_plane.rows < 16) {
        return -1.0f;
    }
    const int x0 = (y_plane.cols * 20) / 100;
    const int x1 = (y_plane.cols * 80) / 100;
    const int y0 = (y_plane.rows * 20) / 100;
    const int y1 = (y_plane.rows * 80) / 100;
    const int step = std::max(1, y_plane.cols / 320);
    uint32_t hist[256] = {};
    uint32_t total = 0;
    for (int y = y0; y < y1; y += step) {
        const uint8_t* row = y_plane.ptr<uint8_t>(y);
        for (int x = x0; x < x1; x += step) {
            const uint8_t yv = y_lut ? y_lut[row[x]] : row[x];
            const int c = std::max(0, static_cast<int>(yv) - 16);
            const int luma = std::min(255, (298 * c + 128) >> 8);
            ++hist[luma];
            ++total;
        }
    }
    if (total < 16U) return -1.0f;
    const uint32_t target = (total * 5U) / 100U;
    uint32_t acc = 0;
    for (int b = 0; b < 256; ++b) {
        acc += hist[b];
        if (acc >= target) return static_cast<float>(b);
    }
    return 255.0f;
}

void ApplyYPlaneLutInPlace(cv::Mat& y_plane, const uint8_t lut[256]) {
    if (y_plane.empty() || y_plane.type() != CV_8UC1) return;
    const int w = y_plane.cols;
    const int h = y_plane.rows;
#if defined(__aarch64__)
    const uint8x16_t v64 = vdupq_n_u8(64);
    const uint8x16x4_t t0 = vld1q_u8_x4(lut + 0);
    const uint8x16x4_t t1 = vld1q_u8_x4(lut + 64);
    const uint8x16x4_t t2 = vld1q_u8_x4(lut + 128);
    const uint8x16x4_t t3 = vld1q_u8_x4(lut + 192);
    auto lut16 = [&](uint8x16_t idx) -> uint8x16_t {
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
    for (int y = 0; y < h; ++y) {
        uint8_t* __restrict__ p = y_plane.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        for (; x + 32 <= w; x += 32) {
            vst1q_u8(p + x, lut16(vld1q_u8(p + x)));
            vst1q_u8(p + x + 16, lut16(vld1q_u8(p + x + 16)));
        }
#endif
        for (; x < w; ++x) p[x] = lut[p[x]];
    }
}

struct ChromaToneParams {
    bool identity{true};
    int16_t u_y{0}, u_u{256}, u_v{0};
    int16_t v_y{0}, v_u{0}, v_v{256};
};

void BuildStudioYuvLutsFromBgr(const uint8_t* base_toe_lut,
                               const double g_bgr[3],
                               const uint8_t* p05_lut,
                               uint8_t out_y_lut[256],
                               ChromaToneParams& out_chroma,
                               bool& out_has_y_lut) {
    const double gb = g_bgr ? g_bgr[0] : 1.0;
    const double gg = g_bgr ? g_bgr[1] : 1.0;
    const double gr = g_bgr ? g_bgr[2] : 1.0;
    const double gy = 0.114 * gb + 0.587 * gg + 0.299 * gr;
    out_has_y_lut = (base_toe_lut != nullptr) || (p05_lut != nullptr) || (std::fabs(gy - 1.0) >= 0.008);
    for (int y = 0; y < 256; ++y) {
        if (!out_has_y_lut) {
            out_y_lut[y] = static_cast<uint8_t>(y);
            continue;
        }
        double yf = std::max(0.0, std::min(255.0, (static_cast<double>(y) - 16.0) * (255.0 / 219.0)));
        if (base_toe_lut) {
            const int i0 = std::min(254, static_cast<int>(yf));
            const double fr = yf - static_cast<double>(i0);
            yf = static_cast<double>(base_toe_lut[i0]) * (1.0 - fr) +
                 static_cast<double>(base_toe_lut[i0 + 1]) * fr;
        }
        yf = std::max(0.0, std::min(255.0, yf * gy));
        if (p05_lut) {
            const int i0 = std::min(254, static_cast<int>(yf));
            const double fr = yf - static_cast<double>(i0);
            yf = static_cast<double>(p05_lut[i0]) * (1.0 - fr) +
                 static_cast<double>(p05_lut[i0 + 1]) * fr;
        }
        const int yo = static_cast<int>(std::lround(16.0 + yf * (219.0 / 255.0)));
        out_y_lut[y] = static_cast<uint8_t>(std::max(0, std::min(255, yo)));
    }
    const bool chroma_id = (std::fabs(gb - 1.0) < 0.010 &&
                            std::fabs(gg - 1.0) < 0.010 &&
                            std::fabs(gr - 1.0) < 0.010);
    out_chroma.identity = chroma_id;
    if (chroma_id) {
        out_chroma.u_y = 0; out_chroma.u_u = 256; out_chroma.u_v = 0;
        out_chroma.v_y = 0; out_chroma.v_u = 0; out_chroma.v_v = 256;
    } else {
        // Exact studio BT.601 differential matrix for (R',G',B')=(gr*R, gg*G, gb*B)
        out_chroma.u_y = static_cast<int16_t>(std::lround((-0.148 * gr - 0.291 * gg + 0.439 * gb) * 256.0));
        out_chroma.u_u = static_cast<int16_t>(std::lround((0.291 * 0.391 * gg + 0.439 * 2.018 * gb) * 256.0));
        out_chroma.u_v = static_cast<int16_t>(std::lround((-0.148 * 1.596 * gr + 0.291 * 0.813 * gg) * 256.0));
        out_chroma.v_y = static_cast<int16_t>(std::lround((0.439 * gr - 0.368 * gg - 0.071 * gb) * 256.0));
        out_chroma.v_u = static_cast<int16_t>(std::lround((0.368 * 0.391 * gg - 0.071 * 2.018 * gb) * 256.0));
        out_chroma.v_v = static_cast<int16_t>(std::lround((0.439 * 1.596 * gr + 0.368 * 0.813 * gg) * 256.0));
    }
}

void ApplyChromaToneInPlace(const cv::Mat& y_plane, cv::Mat& uv_plane, bool is_nv21,
                            const ChromaToneParams& ct) {
    if (ct.identity || y_plane.empty() || uv_plane.empty()) return;
    const int hw = uv_plane.cols;
    const int hh = uv_plane.rows;
#if defined(__aarch64__)
    const int16x8_t v_16 = vdupq_n_s16(16);
    const int16x8_t v_128 = vdupq_n_s16(128);
    const int16x8_t v_298 = vdupq_n_s16(298);
    const int16x8_t v_uy = vdupq_n_s16(ct.u_y);
    const int16x8_t v_uu = vdupq_n_s16(ct.u_u);
    const int16x8_t v_uv = vdupq_n_s16(ct.u_v);
    const int16x8_t v_vy = vdupq_n_s16(ct.v_y);
    const int16x8_t v_vu = vdupq_n_s16(ct.v_u);
    const int16x8_t v_vv = vdupq_n_s16(ct.v_v);
    const int16x8_t v_0 = vdupq_n_s16(0);
    const int16x8_t v_255 = vdupq_n_s16(255);
#endif
    for (int hy = 0; hy < hh; ++hy) {
        const uint8_t* __restrict__ yr = y_plane.ptr<uint8_t>(hy * 2);
        uint8_t* __restrict__ uvr = uv_plane.ptr<uint8_t>(hy);
        int hx = 0;
#if defined(__aarch64__)
        for (; hx + 8 <= hw; hx += 8) {
            const uint8x16_t y16 = vld1q_u8(yr + hx * 2);
            const uint8x8_t y8 = vuzp1_u8(vget_low_u8(y16), vget_high_u8(y16));
            const int16x8_t yc = vmaxq_s16(v_0, vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(y8)), v_16));
            // yf = clamp((yc * 298 + 128) >> 8, 0, 255)
            const int16x8_t yf = vminq_s16(v_255, vrshrq_n_s16(vmulq_s16(yc, v_298), 8));
            const uint8x8x2_t uv = vld2_u8(uvr + hx * 2);
            const int16x8_t us = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(is_nv21 ? uv.val[1] : uv.val[0])), v_128);
            const int16x8_t vs = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(is_nv21 ? uv.val[0] : uv.val[1])), v_128);
            const int16x8_t nu = vaddq_s16(v_128, vrshrq_n_s16(
                vmlaq_s16(vmlaq_s16(vmulq_s16(yf, v_uy), us, v_uu), vs, v_uv), 8));
            const int16x8_t nv = vaddq_s16(v_128, vrshrq_n_s16(
                vmlaq_s16(vmlaq_s16(vmulq_s16(yf, v_vy), us, v_vu), vs, v_vv), 8));
            uint8x8x2_t out;
            out.val[0] = is_nv21 ? vqmovun_s16(nv) : vqmovun_s16(nu);
            out.val[1] = is_nv21 ? vqmovun_s16(nu) : vqmovun_s16(nv);
            vst2_u8(uvr + hx * 2, out);
        }
#endif
        for (; hx < hw; ++hx) {
            const int yc = std::max(0, static_cast<int>(yr[hx * 2]) - 16);
            const int yf = std::min(255, (yc * 298 + 128) >> 8);
            const int u = static_cast<int>(uvr[is_nv21 ? (hx * 2 + 1) : (hx * 2)]) - 128;
            const int v = static_cast<int>(uvr[is_nv21 ? (hx * 2) : (hx * 2 + 1)]) - 128;
            const int nu = 128 + ((yf * ct.u_y + u * ct.u_u + v * ct.u_v + 128) >> 8);
            const int nv = 128 + ((yf * ct.v_y + u * ct.v_u + v * ct.v_v + 128) >> 8);
            uvr[is_nv21 ? (hx * 2 + 1) : (hx * 2)] = static_cast<uint8_t>(std::max(0, std::min(255, nu)));
            uvr[is_nv21 ? (hx * 2) : (hx * 2 + 1)] = static_cast<uint8_t>(std::max(0, std::min(255, nv)));
        }
    }
}

void UpsampleAlphaRowFast(const cv::Mat& small_u8, int y_full, int H_full, int W_full,
                          uint8_t* out_row) {
    const int sw = small_u8.cols;
    const int sh = small_u8.rows;
    const float scale_y = static_cast<float>(sh) / static_cast<float>(H_full);
    const float fy = std::max(0.0f, std::min(static_cast<float>(sh - 1),
                                             (static_cast<float>(y_full) + 0.5f) * scale_y - 0.5f));
    const int sy0 = static_cast<int>(fy);
    const int sy1 = std::min(sh - 1, sy0 + 1);
    const uint32_t wy1 = static_cast<uint32_t>(std::lround((fy - static_cast<float>(sy0)) * 256.0f));
    const uint32_t wy0 = 256U - wy1;
    const uint8_t* __restrict__ s0 = small_u8.ptr<uint8_t>(sy0);
    const uint8_t* __restrict__ s1 = small_u8.ptr<uint8_t>(sy1);

    uint8_t vrow_stack[512];
    std::vector<uint8_t> vrow_heap;
    uint8_t* vrow = vrow_stack;
    if (sw > 512) {
        vrow_heap.resize(static_cast<size_t>(sw));
        vrow = vrow_heap.data();
    }
    int sx_i = 0;
#if defined(__aarch64__)
    const uint16x8_t v_wy0 = vdupq_n_u16(static_cast<uint16_t>(wy0));
    const uint16x8_t v_wy1 = vdupq_n_u16(static_cast<uint16_t>(wy1));
    for (; sx_i + 16 <= sw; sx_i += 16) {
        const uint8x16_t r0 = vld1q_u8(s0 + sx_i);
        const uint8x16_t r1 = vld1q_u8(s1 + sx_i);
        const uint16x8_t lo = vmlaq_u16(vmulq_u16(vmovl_u8(vget_low_u8(r0)), v_wy0),
                                        vmovl_u8(vget_low_u8(r1)), v_wy1);
        const uint16x8_t hi = vmlaq_u16(vmulq_u16(vmovl_u8(vget_high_u8(r0)), v_wy0),
                                        vmovl_u8(vget_high_u8(r1)), v_wy1);
        vst1q_u8(vrow + sx_i, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
    }
#endif
    for (; sx_i < sw; ++sx_i) {
        vrow[sx_i] = static_cast<uint8_t>((s0[sx_i] * wy0 + s1[sx_i] * wy1 + 128U) >> 8);
    }
    if (W_full == sw * 16) {
#if defined(__aarch64__)
        const int16x8_t v_k0 = {0, 1, 2, 3, 4, 5, 6, 7};
        const int16x8_t v_k1 = {8, 9, 10, 11, 12, 13, 14, 15};
        for (int i = 0; i < sw; ++i) {
            const int16_t v0 = static_cast<int16_t>(vrow[i]);
            const int16_t v1 = static_cast<int16_t>(vrow[std::min(sw - 1, i + 1)]);
            const int16x8_t vv0 = vdupq_n_s16(v0);
            const int16x8_t vdv = vdupq_n_s16(static_cast<int16_t>(v1 - v0));
            const uint8x8_t lo = vqmovun_s16(vaddq_s16(vv0, vrshrq_n_s16(vmulq_s16(vdv, v_k0), 4)));
            const uint8x8_t hi = vqmovun_s16(vaddq_s16(vv0, vrshrq_n_s16(vmulq_s16(vdv, v_k1), 4)));
            vst1q_u8(out_row + i * 16, vcombine_u8(lo, hi));
        }
#else
        for (int i = 0; i < sw; ++i) {
            const int v0 = vrow[i];
            const int v1 = vrow[std::min(sw - 1, i + 1)];
            const int dv = v1 - v0;
            uint8_t* dst16 = out_row + i * 16;
            for (int k = 0; k < 16; ++k) dst16[k] = static_cast<uint8_t>(v0 + ((dv * k + 8) >> 4));
        }
#endif
    } else if (W_full == sw * 8) {
#if defined(__aarch64__)
        const int16x8_t v_k0 = {0, 1, 2, 3, 4, 5, 6, 7};
        for (int i = 0; i < sw; ++i) {
            const int16_t v0 = static_cast<int16_t>(vrow[i]);
            const int16_t v1 = static_cast<int16_t>(vrow[std::min(sw - 1, i + 1)]);
            const int16x8_t vv0 = vdupq_n_s16(v0);
            const int16x8_t vdv = vdupq_n_s16(static_cast<int16_t>(v1 - v0));
            vst1_u8(out_row + i * 8, vqmovun_s16(vaddq_s16(vv0, vrshrq_n_s16(vmulq_s16(vdv, v_k0), 3))));
        }
#else
        for (int i = 0; i < sw; ++i) {
            const int v0 = vrow[i];
            const int v1 = vrow[std::min(sw - 1, i + 1)];
            const int dv = v1 - v0;
            uint8_t* dst8 = out_row + i * 8;
            for (int k = 0; k < 8; ++k) dst8[k] = static_cast<uint8_t>(v0 + ((dv * k + 4) >> 3));
        }
#endif
    } else {
        const float scale_x = static_cast<float>(sw) / static_cast<float>(W_full);
        for (int x = 0; x < W_full; ++x) {
            const float fx = std::max(0.0f, std::min(static_cast<float>(sw - 1),
                                                     (static_cast<float>(x) + 0.5f) * scale_x - 0.5f));
            const int i0 = static_cast<int>(fx);
            const int i1 = std::min(sw - 1, i0 + 1);
            const uint32_t wx1 = static_cast<uint32_t>(std::lround((fx - static_cast<float>(i0)) * 255.0f));
            const uint32_t wx0 = 255U - wx1;
            out_row[x] = static_cast<uint8_t>((vrow[i0] * wx0 + vrow[i1] * wx1 + 127U) >> 8);
        }
    }
}

// Single-pass YUV-domain LUT + AntiGhost/constant alpha blend -> NV12 (out_y, out_uv may alias wide!).
// Processes 1/3 the DRAM traffic of BGR blending (~0.85ms total for 1280x720 Y + 640x360 UV!).
void BlendNv12PlanesWithLutsAndAlpha(const cv::Mat& wide_y, const cv::Mat& wide_uv, bool w_nv21,
                                     const cv::Mat& tele_y, const cv::Mat& tele_uv, bool t_nv21,
                                     const cv::Mat* alpha_small_u8, uint8_t const_alpha_u8,
                                     const uint8_t* y_lut_w, const ChromaToneParams& chroma_w,
                                     const uint8_t* y_lut_t, const ChromaToneParams& chroma_t,
                                     cv::Mat& out_y, cv::Mat& out_uv) {
    const int W = wide_y.cols;
    const int H = wide_y.rows;
    const int hw = W / 2;
    const int hh = H / 2;
    if (out_y.data != wide_y.data || out_y.cols != W || out_y.rows != H) {
        out_y.create(H, W, CV_8UC1);
    }
    if (out_uv.data != wide_uv.data || out_uv.cols != hw || out_uv.rows != hh) {
        out_uv.create(hh, hw, CV_8UC2);
    }
    const bool use_map = (alpha_small_u8 != nullptr && !alpha_small_u8->empty() &&
                          alpha_small_u8->type() == CV_8UC1);
    const uint32_t ca_q8 = static_cast<uint32_t>(const_alpha_u8) + (static_cast<uint32_t>(const_alpha_u8) >> 7);
    const uint32_t cia_q8 = 256U - ca_q8;

    uint8_t a_row_stack[2048];
    std::vector<uint8_t> a_row_heap;
    uint8_t* a_row = a_row_stack;
    if (use_map && W > 2048) {
        a_row_heap.resize(static_cast<size_t>(W));
        a_row = a_row_heap.data();
    }

    // 1. Apply Chroma tone + blend UV plane FIRST (while original wide_y is still intact if aliased!)
    {
#if defined(__aarch64__)
        const int16x8_t v_0 = vdupq_n_s16(0);
        const int16x8_t v_16 = vdupq_n_s16(16);
        const int16x8_t v_128 = vdupq_n_s16(128);
        const int16x8_t v_255 = vdupq_n_s16(255);
        const int16x8_t v_298 = vdupq_n_s16(298);
        const uint16x8_t v_256 = vdupq_n_u16(256);
        const uint16x8_t v_ca = vdupq_n_u16(static_cast<uint16_t>(ca_q8));
        const uint16x8_t v_cia = vdupq_n_u16(static_cast<uint16_t>(cia_q8));
        auto apply_ct8 = [&](uint8x8_t y8, uint8x8_t u8, uint8x8_t v8, const ChromaToneParams& ct,
                             uint8x8_t& ou, uint8x8_t& ov) {
            if (ct.identity) {
                ou = u8;
                ov = v8;
                return;
            }
            const int16x8_t yc = vmaxq_s16(v_0, vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(y8)), v_16));
            const int16x8_t yf = vminq_s16(v_255, vrshrq_n_s16(vmulq_s16(yc, v_298), 8));
            const int16x8_t us = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(u8)), v_128);
            const int16x8_t vs = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(v8)), v_128);
            const int16x8_t nu = vaddq_s16(v_128, vrshrq_n_s16(
                vmlaq_s16(vmlaq_s16(vmulq_s16(yf, vdupq_n_s16(ct.u_y)), us, vdupq_n_s16(ct.u_u)),
                          vs, vdupq_n_s16(ct.u_v)), 8));
            const int16x8_t nv = vaddq_s16(v_128, vrshrq_n_s16(
                vmlaq_s16(vmlaq_s16(vmulq_s16(yf, vdupq_n_s16(ct.v_y)), us, vdupq_n_s16(ct.v_u)),
                          vs, vdupq_n_s16(ct.v_v)), 8));
            ou = vqmovun_s16(nu);
            ov = vqmovun_s16(nv);
        };
#endif
        for (int hy = 0; hy < hh; ++hy) {
            if (use_map) {
                UpsampleAlphaRowFast(*alpha_small_u8, hy, hh, hw, a_row);
            }
            const uint8_t* __restrict__ wy_r = wide_y.ptr<uint8_t>(hy * 2);
            const uint8_t* __restrict__ ty_r = tele_y.ptr<uint8_t>(hy * 2);
            const uint8_t* __restrict__ wuv_r = wide_uv.ptr<uint8_t>(hy);
            const uint8_t* __restrict__ tuv_r = tele_uv.ptr<uint8_t>(hy);
            uint8_t* __restrict__ ouv_r = out_uv.ptr<uint8_t>(hy);
            int hx = 0;
#if defined(__aarch64__)
            for (; hx + 8 <= hw; hx += 8) {
                const uint8x8x2_t wuv = vld2_u8(wuv_r + hx * 2);
                const uint8x8x2_t tuv = vld2_u8(tuv_r + hx * 2);
                uint8x8_t wu = w_nv21 ? wuv.val[1] : wuv.val[0];
                uint8x8_t wv = w_nv21 ? wuv.val[0] : wuv.val[1];
                uint8x8_t tu = t_nv21 ? tuv.val[1] : tuv.val[0];
                uint8x8_t tv = t_nv21 ? tuv.val[0] : tuv.val[1];
                if (!chroma_w.identity) {
                    const uint8x16_t y16 = vld1q_u8(wy_r + hx * 2);
                    const uint8x8_t y8 = vuzp1_u8(vget_low_u8(y16), vget_high_u8(y16));
                    apply_ct8(y8, wu, wv, chroma_w, wu, wv);
                }
                if (!chroma_t.identity) {
                    const uint8x16_t y16 = vld1q_u8(ty_r + hx * 2);
                    const uint8x8_t y8 = vuzp1_u8(vget_low_u8(y16), vget_high_u8(y16));
                    apply_ct8(y8, tu, tv, chroma_t, tu, tv);
                }
                uint16x8_t a8 = v_ca;
                uint16x8_t ia8 = v_cia;
                if (use_map) {
                    const uint8x8_t au = vld1_u8(a_row + hx);
                    a8 = vaddq_u16(vmovl_u8(au), vmovl_u8(vshr_n_u8(au, 7)));
                    ia8 = vsubq_u16(v_256, a8);
                }
                uint8x8x2_t out;
                out.val[0] = vrshrn_n_u16(vmlaq_u16(vmulq_u16(vmovl_u8(wu), ia8), vmovl_u8(tu), a8), 8);
                out.val[1] = vrshrn_n_u16(vmlaq_u16(vmulq_u16(vmovl_u8(wv), ia8), vmovl_u8(tv), a8), 8);
                vst2_u8(ouv_r + hx * 2, out);
            }
#endif
            for (; hx < hw; ++hx) {
                int wu = static_cast<int>(wuv_r[w_nv21 ? (hx * 2 + 1) : (hx * 2)]);
                int wv = static_cast<int>(wuv_r[w_nv21 ? (hx * 2) : (hx * 2 + 1)]);
                int tu = static_cast<int>(tuv_r[t_nv21 ? (hx * 2 + 1) : (hx * 2)]);
                int tv = static_cast<int>(tuv_r[t_nv21 ? (hx * 2) : (hx * 2 + 1)]);
                if (!chroma_w.identity) {
                    const int yf = std::min(255, (std::max(0, static_cast<int>(wy_r[hx * 2]) - 16) * 298 + 128) >> 8);
                    const int us = wu - 128, vs = wv - 128;
                    wu = std::max(0, std::min(255, 128 + ((yf * chroma_w.u_y + us * chroma_w.u_u + vs * chroma_w.u_v + 128) >> 8)));
                    wv = std::max(0, std::min(255, 128 + ((yf * chroma_w.v_y + us * chroma_w.v_u + vs * chroma_w.v_v + 128) >> 8)));
                }
                if (!chroma_t.identity) {
                    const int yf = std::min(255, (std::max(0, static_cast<int>(ty_r[hx * 2]) - 16) * 298 + 128) >> 8);
                    const int us = tu - 128, vs = tv - 128;
                    tu = std::max(0, std::min(255, 128 + ((yf * chroma_t.u_y + us * chroma_t.u_u + vs * chroma_t.u_v + 128) >> 8)));
                    tv = std::max(0, std::min(255, 128 + ((yf * chroma_t.v_y + us * chroma_t.v_u + vs * chroma_t.v_v + 128) >> 8)));
                }
                const uint32_t au = use_map ? a_row[hx] : const_alpha_u8;
                const uint32_t a = au + (au >> 7);
                const uint32_t ia = 256U - a;
                ouv_r[hx * 2]     = static_cast<uint8_t>((wu * ia + tu * a + 128U) >> 8);
                ouv_r[hx * 2 + 1] = static_cast<uint8_t>((wv * ia + tv * a + 128U) >> 8);
            }
        }
    }

    // 2. Single-pass NEON 1-ch Y LUT + Alpha Blend (8 regs for BOTH 256B LUTs -> zero spill!)
    {
#if defined(__aarch64__)
        const uint8x16_t v64 = vdupq_n_u8(64);
        const uint16x8_t v_256 = vdupq_n_u16(256);
        const uint16x8_t v_ca = vdupq_n_u16(static_cast<uint16_t>(ca_q8));
        const uint16x8_t v_cia = vdupq_n_u16(static_cast<uint16_t>(cia_q8));
        uint8x16x4_t wt0{}, wt1{}, wt2{}, wt3{};
        uint8x16x4_t tt0{}, tt1{}, tt2{}, tt3{};
        if (y_lut_w) {
            wt0 = vld1q_u8_x4(y_lut_w + 0);   wt1 = vld1q_u8_x4(y_lut_w + 64);
            wt2 = vld1q_u8_x4(y_lut_w + 128); wt3 = vld1q_u8_x4(y_lut_w + 192);
        }
        if (y_lut_t) {
            tt0 = vld1q_u8_x4(y_lut_t + 0);   tt1 = vld1q_u8_x4(y_lut_t + 64);
            tt2 = vld1q_u8_x4(y_lut_t + 128); tt3 = vld1q_u8_x4(y_lut_t + 192);
        }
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
        for (int y = 0; y < H; ++y) {
            if (use_map) {
                UpsampleAlphaRowFast(*alpha_small_u8, y, H, W, a_row);
            }
            const uint8_t* __restrict__ w_r = wide_y.ptr<uint8_t>(y);
            const uint8_t* __restrict__ t_r = tele_y.ptr<uint8_t>(y);
            uint8_t* __restrict__ o_r = out_y.ptr<uint8_t>(y);
            int x = 0;
#if defined(__aarch64__)
            for (; x + 16 <= W; x += 16) {
                uint8x16_t yw = vld1q_u8(w_r + x);
                uint8x16_t yt = vld1q_u8(t_r + x);
                if (y_lut_w) yw = lut16(yw, wt0, wt1, wt2, wt3);
                if (y_lut_t) yt = lut16(yt, tt0, tt1, tt2, tt3);
                uint16x8_t a_lo = v_ca, a_hi = v_ca;
                uint16x8_t ia_lo = v_cia, ia_hi = v_cia;
                if (use_map) {
                    const uint8x16_t au = vld1q_u8(a_row + x);
                    const uint8x16_t au7 = vshrq_n_u8(au, 7);
                    a_lo = vaddq_u16(vmovl_u8(vget_low_u8(au)), vmovl_u8(vget_low_u8(au7)));
                    a_hi = vaddq_u16(vmovl_u8(vget_high_u8(au)), vmovl_u8(vget_high_u8(au7)));
                    ia_lo = vsubq_u16(v_256, a_lo);
                    ia_hi = vsubq_u16(v_256, a_hi);
                }
                const uint16x8_t lo = vmlaq_u16(vmulq_u16(vmovl_u8(vget_low_u8(yw)), ia_lo),
                                                vmovl_u8(vget_low_u8(yt)), a_lo);
                const uint16x8_t hi = vmlaq_u16(vmulq_u16(vmovl_u8(vget_high_u8(yw)), ia_hi),
                                                vmovl_u8(vget_high_u8(yt)), a_hi);
                vst1q_u8(o_r + x, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
            }
#endif
            for (; x < W; ++x) {
                const uint32_t yw = y_lut_w ? y_lut_w[w_r[x]] : w_r[x];
                const uint32_t yt = y_lut_t ? y_lut_t[t_r[x]] : t_r[x];
                const uint32_t au = use_map ? a_row[x] : const_alpha_u8;
                const uint32_t a = au + (au >> 7);
                const uint32_t ia = 256U - a;
                o_r[x] = static_cast<uint8_t>((yw * ia + yt * a + 128U) >> 8);
            }
        }
    }
}

void Nv12ToBgrZeroCopy(const domain::FrameBuffer& fb, cv::Mat& out_bgr) {
    if (fb.format == domain::PixelFormat::NV12 || fb.format == domain::PixelFormat::NV21) {
        cv::Mat y_m(fb.height, fb.width, CV_8UC1, const_cast<uint8_t*>(fb.YPlane()),
                    static_cast<size_t>(fb.YStride()));
        cv::Mat uv_m(fb.height / 2, fb.width / 2, CV_8UC2, const_cast<uint8_t*>(fb.UvPlane()),
                     static_cast<size_t>(fb.UvStride()));
        Nv12TwoPlaneToBgrFast(y_m, uv_m, out_bgr, fb.format == domain::PixelFormat::NV21);
        return;
    }
    (void)detail::FrameToBgrZeroCopy(fb, out_bgr);
}

void ApplyNoiseGatedSharpen(cv::Mat& img, float digital_zoom, float min_start_zoom,
                            float max_amount, int coring_thresh,
                            cv::Mat* scratch_blur,
                            std::vector<uint8_t>* scratch_blur_buf = nullptr,
                            std::vector<uint8_t>* scratch_blur_tmp_buf = nullptr);

struct YuvZoomPostOp {
    bool sharpen{false};
    float sharpen_min_zoom{1.50f};
    float sharpen_max_amt{0.20f};
    int sharpen_coring{9};
    double blur_sigma{0.0};
    bool prefer_linear{false};
    std::vector<uint8_t>* scratch_y_buf{nullptr};
    std::vector<uint8_t>* scratch_uv_buf{nullptr};
    cv::Mat* scratch_blur{nullptr};
    std::vector<uint8_t>* scratch_roi_sharp_buf{nullptr};
    std::vector<uint8_t>* scratch_blur_buf{nullptr};
    std::vector<uint8_t>* scratch_blur_tmp_buf{nullptr};
};

// Direct NV12/NV21 crop + zoom into planar (out_y, out_uv) without YUV->BGR conversion.
// Caller can fuse LSC, tone LUTs, Center Fusion, or AntiGhost blend in YUV domain before ONE cvtColor!
bool CropZoomNv12ToPlanes(const domain::FrameBuffer& fb, float zoom, int out_w, int out_h,
                          cv::Mat& out_y, cv::Mat& out_uv,
                          float center_offset_x = 0.0f, float center_offset_y = 0.0f,
                          const YuvZoomPostOp* post_op = nullptr,
                          bool need_writable_y = false, bool need_writable_uv = false) {
    if (!fb.HasValidPixels() ||
        (fb.format != domain::PixelFormat::NV12 && fb.format != domain::PixelFormat::NV21) ||
        out_w < 2 || out_h < 2 || (out_w & 1) != 0 || (out_h & 1) != 0) {
        return false;
    }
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

    const uint8_t* y_ptr = fb.YPlane() + static_cast<size_t>(y0) * static_cast<size_t>(fb.YStride()) + x0;
    const uint8_t* uv_ptr = fb.UvPlane() + static_cast<size_t>(y0 / 2) * static_cast<size_t>(fb.UvStride()) + x0;
    cv::Mat y_roi(ch, cw, CV_8UC1, const_cast<uint8_t*>(y_ptr), static_cast<size_t>(fb.YStride()));
    cv::Mat uv_roi(ch / 2, cw / 2, CV_8UC2, const_cast<uint8_t*>(uv_ptr), static_cast<size_t>(fb.UvStride()));
    const bool want_y_post =
        post_op && ((post_op->sharpen && z >= post_op->sharpen_min_zoom) || post_op->blur_sigma >= 0.45);

    auto bind_writable_y = [&]() {
        if (post_op && post_op->scratch_y_buf) {
            out_y = MakeReusableU8Plane(*post_op->scratch_y_buf, out_h, out_w);
        } else if (out_y.data != nullptr && out_y.u == nullptr) {
            // Defense-in-depth: never write into an unowned external view (e.g. PROT_READ DMA-BUF)
            out_y.release();
        }
    };
    auto bind_writable_uv = [&]() {
        if (post_op && post_op->scratch_uv_buf) {
            out_uv = MakeReusableUvPlane(*post_op->scratch_uv_buf, out_h / 2, out_w / 2);
        } else if (out_uv.data != nullptr && out_uv.u == nullptr) {
            out_uv.release();
        }
    };

    bool pre_upscale_sharpened = false;
    if (cw == out_w && ch == out_h) {
        if (want_y_post || need_writable_y) {
            bind_writable_y();
            y_roi.copyTo(out_y);
        } else {
            out_y = y_roi;
        }
        if (need_writable_uv) {
            bind_writable_uv();
            uv_roi.copyTo(out_uv);
        } else {
            out_uv = uv_roi;
        }
    } else if (cw > out_w && ch > out_h) {
        bind_writable_y();
        bind_writable_uv();
        cv::resize(y_roi, out_y, cv::Size(out_w, out_h), 0, 0, cv::INTER_AREA);
        cv::resize(uv_roi, out_uv, cv::Size(out_w / 2, out_h / 2), 0, 0, cv::INTER_NEAREST);
    } else {
        const cv::Mat* y_src_for_resize = &y_roi;
        cv::Mat y_roi_sharp;
        if (post_op && post_op->sharpen && z >= post_op->sharpen_min_zoom &&
            post_op->blur_sigma < 0.20 && cw <= (out_w * 3) / 4) {
            if (post_op->scratch_roi_sharp_buf) {
                y_roi_sharp = MakeReusableU8Plane(*post_op->scratch_roi_sharp_buf, ch, cw);
            }
            y_roi.copyTo(y_roi_sharp);
            ApplyNoiseGatedSharpen(y_roi_sharp, z, post_op->sharpen_min_zoom,
                                   post_op->sharpen_max_amt, post_op->sharpen_coring,
                                   post_op->scratch_blur,
                                   post_op->scratch_blur_buf,
                                   post_op->scratch_blur_tmp_buf);
            y_src_for_resize = &y_roi_sharp;
            pre_upscale_sharpened = true;
        }
        bind_writable_y();
        bind_writable_uv();
        const bool use_cubic =
            (!post_op || !post_op->prefer_linear) && (out_w <= 960) && (z >= 1.75f && cw <= 720);
        if (use_cubic) {
            cv::resize(*y_src_for_resize, out_y, cv::Size(out_w, out_h), 0, 0, cv::INTER_CUBIC);
        } else {
            FastResizeU8Linear(*y_src_for_resize, out_y, out_w, out_h);
        }
        FastResizeUvLinear(uv_roi, out_uv, out_w / 2, out_h / 2);
    }
    if (post_op) {
        if (post_op->blur_sigma >= 0.45) {
            FastBlurY3x3(out_y, out_y, post_op->scratch_blur, post_op->scratch_blur_tmp_buf);
        }
        if (!pre_upscale_sharpened && post_op->sharpen && z >= post_op->sharpen_min_zoom) {
            ApplyNoiseGatedSharpen(out_y, z, post_op->sharpen_min_zoom,
                                   post_op->sharpen_max_amt, post_op->sharpen_coring,
                                   post_op->scratch_blur,
                                   post_op->scratch_blur_buf,
                                   post_op->scratch_blur_tmp_buf);
        }
    }
    return true;
}

// Zero-copy NV12 ROI crop BEFORE YUV->BGR conversion (optional center offset, pre-upscale zoom refine,
// and fused 1-channel Y-plane upscale/sharpen/blur that is ~3x faster than 3-channel BGR!)
// Returns true if the requested post-op (sharpen/blur) was already fused on the Y-plane.
bool CropZoomNv12ToBgr(const domain::FrameBuffer& fb, float zoom, int out_w, int out_h, cv::Mat& dst,
                       float center_offset_x = 0.0f, float center_offset_y = 0.0f,
                       bool enable_denoise = false, float denoise_start = 1.40f,
                       float denoise_strength = 0.45f, float noise_stress = 0.50f,
                       const YuvZoomPostOp* post_op = nullptr) {
    const float z = std::max(1.0f, zoom);
    if ((fb.format == domain::PixelFormat::NV12 || fb.format == domain::PixelFormat::NV21) &&
        !(enable_denoise && z >= denoise_start) &&
        out_w >= 2 && out_h >= 2 && (out_w % 2 == 0) && (out_h % 2 == 0)) {
        cv::Mat local_y, local_uv;
        if (CropZoomNv12ToPlanes(fb, z, out_w, out_h, local_y, local_uv,
                                 center_offset_x, center_offset_y, post_op, false, false)) {
            Nv12TwoPlaneToBgrFast(local_y, local_uv, dst, fb.format == domain::PixelFormat::NV21);
            return true;
        }
    }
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
        Nv12TwoPlaneToBgrFast(y_roi, uv_roi, roi_bgr, fb.format == domain::PixelFormat::NV21);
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
                            cv::Mat* scratch_blur = nullptr,
                            std::vector<uint8_t>* scratch_blur_buf,
                            std::vector<uint8_t>* scratch_blur_tmp_buf) {
    if (digital_zoom < min_start_zoom || img.empty() ||
        (img.type() != CV_8UC3 && img.type() != CV_8UC1)) return;
    const float amt = max_amount * std::min(1.0f, (digital_zoom - min_start_zoom + 0.35f) / 1.8f);
    if (amt < 0.03f) return;
    const int amt_q8 = static_cast<int>(std::lround(amt * 256.0f));

    cv::Mat local_blur;
    cv::Mat* blur_ptr = &local_blur;
    if (img.type() == CV_8UC1 && scratch_blur_buf) {
        local_blur = MakeReusableU8Plane(*scratch_blur_buf, img.rows, img.cols);
    } else if (scratch_blur) {
        blur_ptr = scratch_blur;
    }
    cv::Mat& blur_im = *blur_ptr;
    if (img.type() == CV_8UC1) {
        FastBlurY3x3(img, blur_im, nullptr, scratch_blur_tmp_buf);
    } else {
        cv::GaussianBlur(img, blur_im, cv::Size(3, 3), 0.85);
    }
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
        if ((out_w % sw) == 0 && (out_h % sh) == 0) {
            const int gx = out_w / sw;
            const int gy = out_h / sh;
            // Pad 2 small pixels around mapped Tele FOV and align to grid (gx, gy) so
            // low-res roi_s aligns bit-exact and outer guard band feathers cleanly to 0.
            const int pad_x = gx * 2;
            const int pad_y = gy * 2;
            const int rx0 = std::max(0, ((static_cast<int>(std::floor(min_u)) - pad_x) / gx) * gx);
            const int ry0 = std::max(0, ((static_cast<int>(std::floor(min_v)) - pad_y) / gy) * gy);
            const int rx1 = std::min(out_w, ((static_cast<int>(std::ceil(max_u)) + pad_x + gx - 1) / gx) * gx);
            const int ry1 = std::min(out_h, ((static_cast<int>(std::ceil(max_v)) + pad_y + gy - 1) / gy) * gy);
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

float ComputeCenterRoiLumaP05WithLut(const cv::Mat& bgr, const uint8_t (*lut)[256]) noexcept {
    if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.cols < 16 || bgr.rows < 16) return -1.0f;
    // Matches verify_zoom_continuity.py central ROI [18%..82%, 20%..80%] at full-res (stride 2/4,
    // <0.05ms @ 1280x720, ZERO INTER_AREA percentile lifting bias, inline LUT evaluation!).
    const int y0 = (bgr.rows * 18) / 100;
    const int y1 = (bgr.rows * 82) / 100;
    const int x0 = (bgr.cols * 20) / 100;
    const int x1 = (bgr.cols * 80) / 100;
    const int step = (bgr.cols >= 1200) ? 4 : ((bgr.cols >= 640) ? 2 : 1);
    uint32_t hist[256] = {0};
    uint32_t cnt = 0;
    for (int y = y0; y < y1; y += step) {
        const uint8_t* p = bgr.ptr<uint8_t>(y);
        for (int x = x0; x < x1; x += step) {
            int b = p[x * 3 + 0];
            int g = p[x * 3 + 1];
            int r = p[x * 3 + 2];
            if (lut) {
                b = lut[0][b];
                g = lut[1][g];
                r = lut[2][r];
            }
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
    return ComputeCenterRoiLumaP05WithLut(bgr, nullptr);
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

void ComputeCenterFusionMaskSmall(const QuarterResPair& qr,
                                  const cv::Mat& tele_valid_small,
                                  float peak_weight,
                                  cv::Mat& out_mask_s) {
    const int sw = tele_valid_small.cols;
    const int sh = tele_valid_small.rows;
    const float pw = std::max(0.0f, std::min(0.85f, peak_weight));

    const int k_er = std::max(3, (sw / 12) | 1);
    cv::Mat eroded;
    cv::erode(tele_valid_small, eroded,
              cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k_er, k_er)));
    const int k_bl = std::max(9, (sw / 5) | 1);
    cv::Mat feather_u8;
    cv::GaussianBlur(eroded, feather_u8, cv::Size(k_bl, k_bl), static_cast<double>(k_bl) * 0.35);

    cv::Mat w_gray, t_gray;
    cv::cvtColor(qr.ws, w_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(qr.ts, t_gray, cv::COLOR_BGR2GRAY);

    cv::Mat wf3, tf3, bgr_abs, color_diff;
    qr.ws.convertTo(wf3, CV_32FC3, 1.0 / 255.0);
    qr.ts.convertTo(tf3, CV_32FC3, 1.0 / 255.0);
    tf3 += cv::Scalar((qr.mw[0] - qr.mt[0]) / 255.0,
                      (qr.mw[1] - qr.mt[1]) / 255.0,
                      (qr.mw[2] - qr.mt[2]) / 255.0);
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

    out_mask_s.create(sh, sw, CV_8UC1);
    for (int y = 0; y < sh; ++y) {
        const uint8_t* f_row = feather_u8.ptr<uint8_t>(y);
        const float* d_row = disc.ptr<float>(y);
        uint8_t* m_row = out_mask_s.ptr<uint8_t>(y);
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
}

// Ultra-fast 1-ch Y-plane Center Fusion optical high-pass detail injection (~0.55ms vs 10ms BGR!).
// Optical sharpness lives entirely in luma Y; injecting 1-ch Y detail preserves Wide's seamless
// chroma while delivering identical Tele detail transfer with zero box seam!
void InjectCenterFusionYHighPass(cv::Mat& wide_y,
                                 const cv::Mat& tele_y_roi,
                                 const cv::Rect& roi,
                                 const cv::Mat& mask_s,
                                 float detail_gain,
                                 cv::Mat* scratch_tmp,
                                 cv::Mat* scratch_lp,
                                 std::vector<uint8_t>* scratch_tmp_buf = nullptr,
                                 std::vector<uint8_t>* scratch_lp_buf = nullptr) {
    if (wide_y.empty() || tele_y_roi.empty() || mask_s.empty() ||
        roi.width <= 0 || roi.height <= 0 ||
        tele_y_roi.cols != roi.width || tele_y_roi.rows != roi.height) {
        return;
    }
    const int W = wide_y.cols;
    const int H = wide_y.rows;
    const int sw = mask_s.cols;
    const int sh = mask_s.rows;
    const bool is_full = (roi.x == 0 && roi.y == 0 && roi.width == W && roi.height == H);

    cv::Mat mask_sub;
    if (is_full) {
        mask_sub = mask_s;
    } else {
        const int gx = std::max(1, W / sw);
        const int gy = std::max(1, H / sh);
        const cv::Rect roi_s(roi.x / gx, roi.y / gy,
                             std::max(1, roi.width / gx), std::max(1, roi.height / gy));
        mask_sub = mask_s(roi_s).clone();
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
    }

    // 2x separable NEON [1,2,1]/4 blur on 1-ch Y (~0.28ms on cf_roi!)
    cv::Mat local_lp;
    cv::Mat* lp_ptr = &local_lp;
    if (scratch_lp_buf) {
        local_lp = MakeReusableU8Plane(*scratch_lp_buf, roi.height, roi.width);
    } else if (scratch_lp) {
        lp_ptr = scratch_lp;
    }
    cv::Mat& tele_lp = *lp_ptr;
    FastBlurY3x3(tele_y_roi, tele_lp, scratch_tmp, scratch_tmp_buf);
    FastBlurY3x3(tele_lp, tele_lp, scratch_tmp, scratch_tmp_buf);

    const int rw = roi.width;
    const int rh = roi.height;
    const float clamped_gain = std::max(0.70f, std::min(1.35f, detail_gain));
    const uint32_t g_q8 = static_cast<uint32_t>(std::lround(clamped_gain * 256.0f));
    uint8_t m_row_stack[2048];
    std::vector<uint8_t> m_row_heap;
    uint8_t* m_row = m_row_stack;
    if (rw > 2048) {
        m_row_heap.resize(static_cast<size_t>(rw));
        m_row = m_row_heap.data();
    }

    for (int y = 0; y < rh; ++y) {
        UpsampleAlphaRowFast(mask_sub, y, rh, rw, m_row);
        uint8_t* __restrict__ w_r = wide_y.ptr<uint8_t>(roi.y + y) + roi.x;
        const uint8_t* __restrict__ t_r = tele_y_roi.ptr<uint8_t>(y);
        const uint8_t* __restrict__ l_r = tele_lp.ptr<uint8_t>(y);
        int x = 0;
#if defined(__aarch64__)
        const uint16x8_t v_g = vdupq_n_u16(static_cast<uint16_t>(g_q8));
        for (; x + 16 <= rw; x += 16) {
            const uint8x16_t au = vld1q_u8(m_row + x);
            const uint8x16_t au7 = vshrq_n_u8(au, 7);
            const uint16x8_t a_lo = vrshrq_n_u16(
                vmulq_u16(vaddq_u16(vmovl_u8(vget_low_u8(au)), vmovl_u8(vget_low_u8(au7))), v_g), 8);
            const uint16x8_t a_hi = vrshrq_n_u16(
                vmulq_u16(vaddq_u16(vmovl_u8(vget_high_u8(au)), vmovl_u8(vget_high_u8(au7))), v_g), 8);
            const int16x8_t sa_lo = vreinterpretq_s16_u16(a_lo);
            const int16x8_t sa_hi = vreinterpretq_s16_u16(a_hi);
            const uint8x16_t w16 = vld1q_u8(w_r + x);
            const uint8x16_t t16 = vld1q_u8(t_r + x);
            const uint8x16_t l16 = vld1q_u8(l_r + x);
            auto hp8 = [](uint8x8_t w8, uint8x8_t t8, uint8x8_t l8, int16x8_t a8) -> uint8x8_t {
                const int16x8_t d = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(t8)),
                                              vreinterpretq_s16_u16(vmovl_u8(l8)));
                const int32x4_t p0 = vshrq_n_s32(vmull_s16(vget_low_s16(d), vget_low_s16(a8)), 8);
                const int32x4_t p1 = vshrq_n_s32(vmull_s16(vget_high_s16(d), vget_high_s16(a8)), 8);
                const int16x8_t delta = vcombine_s16(vmovn_s32(p0), vmovn_s32(p1));
                return vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(w8)), delta));
            };
            vst1q_u8(w_r + x, vcombine_u8(hp8(vget_low_u8(w16), vget_low_u8(t16), vget_low_u8(l16), sa_lo),
                                          hp8(vget_high_u8(w16), vget_high_u8(t16), vget_high_u8(l16), sa_hi)));
        }
#endif
        for (; x < rw; ++x) {
            const uint32_t au = m_row[x];
            if (au == 0U) continue;
            const int a = static_cast<int>(((au + (au >> 7)) * g_q8 + 128U) >> 8);
            const int d = static_cast<int>(t_r[x]) - static_cast<int>(l_r[x]);
            const int ov = static_cast<int>(w_r[x]) + ((d * a) >> 8);
            w_r[x] = static_cast<uint8_t>(std::max(0, std::min(255, ov)));
        }
    }
}

CamResult BlendCenterFeatheredFusionImpl(const cv::Mat& wide_view,
                                         const cv::Mat& tele_roi,
                                         const cv::Rect& roi,
                                         const cv::Mat& tele_valid_small,
                                         float peak_weight,
                                         const QuarterResPair* qr,
                                         cv::Mat& out_canvas,
                                         cv::Mat* scratch_half = nullptr,
                                         cv::Mat* scratch_half_blur = nullptr,
                                         cv::Mat* scratch_lp = nullptr) {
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
        } else if ((W % sw) == 0 && (H % sh) == 0) {
            const int gx = W / sw;
            const int gy = H / sh;
            w_s.copyTo(t_s);
            const cv::Rect roi_s(roi.x / gx, roi.y / gy, roi.width / gx, roi.height / gy);
            cv::Mat ts_sub;
            DownsampleBgrFast(tele_roi, ts_sub, roi_s.width, roi_s.height);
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
        const int gx = W / sw;
        const int gy = H / sh;
        const cv::Rect roi_s(roi.x / gx, roi.y / gy, roi.width / gx, roi.height / gy);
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

    // 3. High-Frequency Optical Detail Transfer via fast 2x2-box downscale + NEON [1,2,1]/4 blur
    //    + 2x nearest/linear upscale (~5x faster than cv::resize + cv::GaussianBlur + cv::resize on BGR!).
    cv::Mat local_lp, local_half, local_half_blur;
    cv::Mat& tele_lp = scratch_lp ? *scratch_lp : local_lp;
    if (roi.width >= 8 && roi.height >= 8) {
        const int hw = roi.width / 2;
        const int hh = roi.height / 2;
        cv::Mat& tele_half = scratch_half ? *scratch_half : local_half;
        cv::Mat& tele_half_blur = scratch_half_blur ? *scratch_half_blur : local_half_blur;
        tele_half.create(hh, hw, CV_8UC3);
        for (int y = 0; y < hh; ++y) {
            const uint8_t* __restrict__ r0 = tele_roi.ptr<uint8_t>(y * 2);
            const uint8_t* __restrict__ r1 = tele_roi.ptr<uint8_t>(y * 2 + 1);
            uint8_t* __restrict__ out = tele_half.ptr<uint8_t>(y);
            int x = 0;
#if defined(__aarch64__)
            for (; x + 8 <= hw; x += 8) {
                const uint8x16x3_t p0 = vld3q_u8(r0 + x * 6);
                const uint8x16x3_t p1 = vld3q_u8(r1 + x * 6);
                auto avg2x2 = [](uint8x16_t a, uint8x16_t b) -> uint8x8_t {
                    const uint8x16_t v = vrhaddq_u8(a, b);
                    const uint8x8x2_t d = vuzp_u8(vget_low_u8(v), vget_high_u8(v));
                    return vrhadd_u8(d.val[0], d.val[1]);
                };
                uint8x8x3_t oh;
                oh.val[0] = avg2x2(p0.val[0], p1.val[0]);
                oh.val[1] = avg2x2(p0.val[1], p1.val[1]);
                oh.val[2] = avg2x2(p0.val[2], p1.val[2]);
                vst3_u8(out + x * 3, oh);
            }
#endif
            for (; x < hw; ++x) {
                const int c0 = x * 6;
                const int c1 = c0 + 3;
                out[x * 3 + 0] = static_cast<uint8_t>((r0[c0 + 0] + r0[c1 + 0] + r1[c0 + 0] + r1[c1 + 0] + 2) >> 2);
                out[x * 3 + 1] = static_cast<uint8_t>((r0[c0 + 1] + r0[c1 + 1] + r1[c0 + 1] + r1[c1 + 1] + 2) >> 2);
                out[x * 3 + 2] = static_cast<uint8_t>((r0[c0 + 2] + r0[c1 + 2] + r1[c0 + 2] + r1[c1 + 2] + 2) >> 2);
            }
        }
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

// L1-cached strip LUT + bilinear-upsampled-alpha NEON blend: fuses wide_lut, tele_lut,
// on-the-fly alpha_small_u8 row upsampling (zero 0.92MB alpha_full_u8 alloc!), and
// Anti-Ghost / constant-alpha blending in a SINGLE DRAM pass over wide_view/tele_view/out_canvas!
void BlendWithFusedLutsAndAlpha(const cv::Mat& wide_view,
                                const cv::Mat& tele_view,
                                const cv::Mat* alpha_small_u8,
                                uint8_t const_alpha_u8,
                                const uint8_t (*wide_lut)[256],
                                const uint8_t (*tele_lut)[256],
                                cv::Mat& out_canvas) {
    const int W = wide_view.cols;
    const int H = wide_view.rows;
    out_canvas.create(H, W, CV_8UC3);

    const bool use_map = (alpha_small_u8 != nullptr && !alpha_small_u8->empty() &&
                          alpha_small_u8->type() == CV_8UC1);
    const int sw = use_map ? alpha_small_u8->cols : 1;
    const int sh = use_map ? alpha_small_u8->rows : 1;

    // Precompute horizontal bilinear interpolation tables for alpha_small_u8 -> W once (stack L1!)
    uint16_t ax0_stack[2048];
    uint16_t ax1_stack[2048];
    uint8_t afx_stack[2048];
    std::vector<uint16_t> ax0_heap, ax1_heap;
    std::vector<uint8_t> afx_heap;
    uint16_t* ax0_p = ax0_stack;
    uint16_t* ax1_p = ax1_stack;
    uint8_t* afx_p = afx_stack;
    if (use_map) {
        if (W > 2048) {
            ax0_heap.resize(static_cast<size_t>(W));
            ax1_heap.resize(static_cast<size_t>(W));
            afx_heap.resize(static_cast<size_t>(W));
            ax0_p = ax0_heap.data();
            ax1_p = ax1_heap.data();
            afx_p = afx_heap.data();
        }
        const float scale_x = static_cast<float>(sw) / static_cast<float>(W);
        for (int x = 0; x < W; ++x) {
            const float fx = std::max(0.0f, std::min(static_cast<float>(sw - 1),
                                                     (static_cast<float>(x) + 0.5f) * scale_x - 0.5f));
            const int i0 = static_cast<int>(fx);
            ax0_p[x] = static_cast<uint16_t>(i0);
            ax1_p[x] = static_cast<uint16_t>(std::min(sw - 1, i0 + 1));
            afx_p[x] = static_cast<uint8_t>(std::lround((fx - static_cast<float>(i0)) * 255.0f));
        }
    }

    // 8-row L1-hot strip buffers (for W=1280: 8 * 3840 = 30KB each -> 100% L1/L2 resident!)
    constexpr int kStrip = 8;
    const size_t row_bytes = static_cast<size_t>(W) * 3U;
    std::vector<uint8_t> w_strip_buf;
    std::vector<uint8_t> t_strip_buf;
    if (wide_lut) w_strip_buf.resize(static_cast<size_t>(kStrip) * row_bytes);
    if (tele_lut) t_strip_buf.resize(static_cast<size_t>(kStrip) * row_bytes);
    uint8_t alpha_row_stack[2048];
    std::vector<uint8_t> alpha_row_heap;
    uint8_t* a_row_buf = alpha_row_stack;
    if (use_map && W > 2048) {
        alpha_row_heap.resize(static_cast<size_t>(W));
        a_row_buf = alpha_row_heap.data();
    }

    auto apply_lut_strip = [&](const cv::Mat& src, int y0, int rows,
                               const uint8_t lut[3][256], uint8_t* dst_strip) {
        const bool mono_lut =
            (std::memcmp(lut[0], lut[1], 256) == 0) && (std::memcmp(lut[0], lut[2], 256) == 0);
#if defined(__aarch64__)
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
        if (mono_lut) {
            const uint8x16x4_t t0 = vld1q_u8_x4(lut[0] + 0);
            const uint8x16x4_t t1 = vld1q_u8_x4(lut[0] + 64);
            const uint8x16x4_t t2 = vld1q_u8_x4(lut[0] + 128);
            const uint8x16x4_t t3 = vld1q_u8_x4(lut[0] + 192);
            const int nb = static_cast<int>(row_bytes);
            for (int dy = 0; dy < rows; ++dy) {
                const uint8_t* __restrict__ sp = src.ptr<uint8_t>(y0 + dy);
                uint8_t* __restrict__ dp = dst_strip + static_cast<size_t>(dy) * row_bytes;
                int i = 0;
                for (; i + 32 <= nb; i += 32) {
                    vst1q_u8(dp + i, lut16(vld1q_u8(sp + i), t0, t1, t2, t3));
                    vst1q_u8(dp + i + 16, lut16(vld1q_u8(sp + i + 16), t0, t1, t2, t3));
                }
                for (; i < nb; ++i) dp[i] = lut[0][sp[i]];
            }
            return;
        }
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
#endif
        (void)mono_lut;
        for (int dy = 0; dy < rows; ++dy) {
            const uint8_t* __restrict__ sp = src.ptr<uint8_t>(y0 + dy);
            uint8_t* __restrict__ dp = dst_strip + static_cast<size_t>(dy) * row_bytes;
            int x = 0;
#if defined(__aarch64__)
            for (; x + 16 <= W; x += 16) {
                uint8x16x3_t px = vld3q_u8(sp);
                px.val[0] = lut16(px.val[0], b0, b1, b2, b3);
                px.val[1] = lut16(px.val[1], g0, g1, g2, g3);
                px.val[2] = lut16(px.val[2], r0, r1, r2, r3);
                vst3q_u8(dp, px);
                sp += 48;
                dp += 48;
            }
#endif
            for (; x < W; ++x) {
                dp[0] = lut[0][sp[0]];
                dp[1] = lut[1][sp[1]];
                dp[2] = lut[2][sp[2]];
                sp += 3;
                dp += 3;
            }
        }
    };

    const float scale_y = static_cast<float>(sh) / static_cast<float>(H);
    const uint32_t ca_q8 = static_cast<uint32_t>(const_alpha_u8) + (static_cast<uint32_t>(const_alpha_u8) >> 7);
    const uint32_t cia_q8 = 256U - ca_q8;
#if defined(__aarch64__)
    const uint16x8_t v_256_ag = vdupq_n_u16(256);
    const uint16x8_t v_ca_q8 = vdupq_n_u16(static_cast<uint16_t>(ca_q8));
    const uint16x8_t v_cia_q8 = vdupq_n_u16(static_cast<uint16_t>(cia_q8));
#endif

    for (int y0 = 0; y0 < H; y0 += kStrip) {
        const int rows = std::min(kStrip, H - y0);
        if (wide_lut) apply_lut_strip(wide_view, y0, rows, wide_lut, w_strip_buf.data());
        if (tele_lut) apply_lut_strip(tele_view, y0, rows, tele_lut, t_strip_buf.data());

        for (int dy = 0; dy < rows; ++dy) {
            const int y = y0 + dy;
            const uint8_t* __restrict__ w_row =
                wide_lut ? (w_strip_buf.data() + static_cast<size_t>(dy) * row_bytes)
                         : wide_view.ptr<uint8_t>(y);
            const uint8_t* __restrict__ t_row =
                tele_lut ? (t_strip_buf.data() + static_cast<size_t>(dy) * row_bytes)
                         : tele_view.ptr<uint8_t>(y);
            uint8_t* __restrict__ o_row = out_canvas.ptr<uint8_t>(y);

            if (use_map) {
                const float fy = std::max(0.0f, std::min(static_cast<float>(sh - 1),
                                                         (static_cast<float>(y) + 0.5f) * scale_y - 0.5f));
                const int sy0 = static_cast<int>(fy);
                const int sy1 = std::min(sh - 1, sy0 + 1);
                const uint32_t wy1 = static_cast<uint32_t>(std::lround((fy - static_cast<float>(sy0)) * 256.0f));
                const uint32_t wy0 = 256U - wy1;
                const uint8_t* __restrict__ s0 = alpha_small_u8->ptr<uint8_t>(sy0);
                const uint8_t* __restrict__ s1 = alpha_small_u8->ptr<uint8_t>(sy1);
                // 2-step vertical (sw=160) -> horizontal (W=1280) upsample (~6x faster than 2D per-pixel!)
                uint8_t vrow_stack[512];
                std::vector<uint8_t> vrow_heap;
                uint8_t* vrow = vrow_stack;
                if (sw > 512) {
                    vrow_heap.resize(static_cast<size_t>(sw));
                    vrow = vrow_heap.data();
                }
                int sx_i = 0;
#if defined(__aarch64__)
                const uint16x8_t v_wy0 = vdupq_n_u16(static_cast<uint16_t>(wy0));
                const uint16x8_t v_wy1 = vdupq_n_u16(static_cast<uint16_t>(wy1));
                for (; sx_i + 16 <= sw; sx_i += 16) {
                    const uint8x16_t r0 = vld1q_u8(s0 + sx_i);
                    const uint8x16_t r1 = vld1q_u8(s1 + sx_i);
                    const uint16x8_t lo = vmlaq_u16(vmulq_u16(vmovl_u8(vget_low_u8(r0)), v_wy0),
                                                    vmovl_u8(vget_low_u8(r1)), v_wy1);
                    const uint16x8_t hi = vmlaq_u16(vmulq_u16(vmovl_u8(vget_high_u8(r0)), v_wy0),
                                                    vmovl_u8(vget_high_u8(r1)), v_wy1);
                    vst1q_u8(vrow + sx_i, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
                }
#endif
                for (; sx_i < sw; ++sx_i) {
                    vrow[sx_i] = static_cast<uint8_t>((s0[sx_i] * wy0 + s1[sx_i] * wy1 + 128U) >> 8);
                }
                // Fast 80x45 -> 1280x720 (or 160x90 -> 1280x720) smooth mask expansion:
                // exact power-of-2 block linear ramp avoids 921,600 indexed scalar loads!
                if (W == sw * 16) {
                    for (int i = 0; i < sw; ++i) {
                        const int v0 = vrow[i];
                        const int v1 = vrow[std::min(sw - 1, i + 1)];
                        const int dv = v1 - v0;
                        uint8_t* dst16 = a_row_buf + i * 16;
                        for (int k = 0; k < 16; ++k) {
                            dst16[k] = static_cast<uint8_t>(v0 + ((dv * k + 8) >> 4));
                        }
                    }
                } else if (W == sw * 8) {
                    for (int i = 0; i < sw; ++i) {
                        const int v0 = vrow[i];
                        const int v1 = vrow[std::min(sw - 1, i + 1)];
                        const int dv = v1 - v0;
                        uint8_t* dst8 = a_row_buf + i * 8;
                        for (int k = 0; k < 8; ++k) {
                            dst8[k] = static_cast<uint8_t>(v0 + ((dv * k + 4) >> 3));
                        }
                    }
                } else {
                    for (int x = 0; x < W; ++x) {
                        const uint32_t wx1 = afx_p[x];
                        const uint32_t wx0 = 255U - wx1;
                        a_row_buf[x] = static_cast<uint8_t>((vrow[ax0_p[x]] * wx0 + vrow[ax1_p[x]] * wx1 + 127U) >> 8);
                    }
                }
            }

            int x = 0;
#if defined(__aarch64__)
            if (use_map) {
                for (; x + 16 <= W; x += 16) {
                    const uint8x16_t au = vld1q_u8(a_row_buf + x);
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
            } else {
                const int n_bytes = W * 3;
                int b = 0;
                for (; b + 16 <= n_bytes; b += 16) {
                    const uint8x16_t w16 = vld1q_u8(w_row + b);
                    const uint8x16_t t16 = vld1q_u8(t_row + b);
                    const uint16x8_t lo = vmlaq_u16(vmulq_u16(vmovl_u8(vget_low_u8(w16)), v_cia_q8),
                                                    vmovl_u8(vget_low_u8(t16)), v_ca_q8);
                    const uint16x8_t hi = vmlaq_u16(vmulq_u16(vmovl_u8(vget_high_u8(w16)), v_cia_q8),
                                                    vmovl_u8(vget_high_u8(t16)), v_ca_q8);
                    vst1q_u8(o_row + b, vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8)));
                }
                x = b / 3;
                for (int rem = x * 3; rem < n_bytes; ++rem) {
                    o_row[rem] = static_cast<uint8_t>((w_row[rem] * cia_q8 + t_row[rem] * ca_q8 + 128U) >> 8);
                }
                x = W;
            }
#endif
            for (; x < W; ++x) {
                const uint32_t au = use_map ? a_row_buf[x] : const_alpha_u8;
                const uint32_t a = au + (au >> 7);
                const uint32_t ia = 256U - a;
                const int c = x * 3;
                o_row[c + 0] = static_cast<uint8_t>((w_row[c + 0] * ia + t_row[c + 0] * a + 128U) >> 8);
                o_row[c + 1] = static_cast<uint8_t>((w_row[c + 1] * ia + t_row[c + 1] * a + 128U) >> 8);
                o_row[c + 2] = static_cast<uint8_t>((w_row[c + 2] * ia + t_row[c + 2] * a + 128U) >> 8);
            }
        }
    }
}

void ComputeAntiGhostAlphaSmall(const QuarterResPair& qr,
                                const cv::Mat& tele_valid_small,
                                float global_alpha,
                                cv::Mat& out_alpha_small_u8,
                                float* out_ghost_ratio) {
    const int sw = qr.ws.cols;
    const int sh = qr.ws.rows;
    const bool has_valid_mask =
        (!tele_valid_small.empty() && tele_valid_small.type() == CV_8UC1 &&
         tele_valid_small.size() == cv::Size(sw, sh));

    cv::Mat w_gray, t_gray;
    cv::cvtColor(qr.ws, w_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(qr.ts, t_gray, cv::COLOR_BGR2GRAY);

    // Mean-shift equalize global exposure/tint so only local parallax & occlusion trigger
    cv::Mat w_bgr_f, t_bgr_f, bgr_abs, color_diff;
    qr.ws.convertTo(w_bgr_f, CV_32FC3, 1.0 / 255.0);
    qr.ts.convertTo(t_bgr_f, CV_32FC3, 1.0 / 255.0);
    t_bgr_f += cv::Scalar((qr.mw[0] - qr.mt[0]) / 255.0,
                          (qr.mw[1] - qr.mt[1]) / 255.0,
                          (qr.mw[2] - qr.mt[2]) / 255.0);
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
    if (has_valid_mask) {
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

    out_alpha_small_u8.create(sh, sw, CV_8UC1);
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
        uint8_t* a_row = out_alpha_small_u8.ptr<uint8_t>(y);
        for (int x = 0; x < sw; ++x) {
            const float dx = (static_cast<float>(x) - cx) * inv_cx;
            const float r = std::min(1.25f, std::sqrt(dx * dx + dy * dy));
            const float rad_env = 4.0f * global_alpha * (1.0f - global_alpha);
            const float a_rad = std::min(1.0f, std::max(0.0f, global_alpha + 0.22f * rad_env * (0.55f - r)));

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
}

CamResult BlendTransitionAntiGhostImpl(const cv::Mat& wide_view,
                                       const cv::Mat& tele_view,
                                       const cv::Mat& tele_valid_small,
                                       float global_alpha,
                                       const QuarterResPair* qr,
                                       cv::Mat& out_canvas,
                                       float* out_ghost_ratio,
                                       const uint8_t (*wide_lut)[256] = nullptr,
                                       const uint8_t (*tele_lut)[256] = nullptr) {
    if (wide_view.empty() || tele_view.empty() || wide_view.size() != tele_view.size() ||
        wide_view.type() != CV_8UC3 || tele_view.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::AntiGhostBlend");
    const int W = wide_view.cols;
    const int H = wide_view.rows;
    const bool has_valid_mask = (!tele_valid_small.empty() && tele_valid_small.type() == CV_8UC1);
    const bool has_qr_dims = (qr && qr->valid && !qr->ws.empty() && !qr->ts.empty() &&
                              qr->ws.size() == qr->ts.size());
    const int sw = has_valid_mask ? tele_valid_small.cols
                                  : (has_qr_dims ? qr->ws.cols : std::min(160, std::max(32, W / 4)));
    const int sh = has_valid_mask ? tele_valid_small.rows
                                  : (has_qr_dims ? qr->ws.rows : std::min(90, std::max(18, H / 4)));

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
            const float rad_env = 4.0f * global_alpha * (1.0f - global_alpha);
            const float a_rad = std::min(1.0f, std::max(0.0f, global_alpha + 0.22f * rad_env * (0.55f - r)));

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

    // 3. Fused on-the-fly alpha row upsample + L1-cached LUT + NEON blend (zero alpha_full_u8 alloc!)
    BlendWithFusedLutsAndAlpha(wide_view, tele_view, &alpha_small_u8, 0U,
                               wide_lut, tele_lut, out_canvas);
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

float ZoomSatController::ComputeSmoothZoomRatio(float start_z, float target_z, double t) noexcept {
    const double tc = std::min(1.0, std::max(0.0, t));
    // Smoothstep S-Curve: S(t) = 3t^2 - 2t^3 (zero velocity at start & end)
    const double s = tc * tc * (3.0 - 2.0 * tc);
    const double sz = static_cast<double>(start_z);
    const double tz = static_cast<double>(target_z);
    if (sz > 0.0 && tz > 0.0) {
        // Geometric/logarithmic interpolation preserves constant perceptual FOV velocity across
        // wide ranges (e.g. 8x -> 1x) instead of concentrating 2x area steps at the low-zoom tail.
        return static_cast<float>(sz * std::exp(std::log(tz / sz) * s));
    }
    return static_cast<float>(sz + (tz - sz) * s);
}

size_t ZoomSatController::GetScratchCapacityBytes() const noexcept {
    std::lock_guard<std::mutex> lock(tnr_mtx_);
    auto mat_bytes = [](const cv::Mat& m) -> size_t {
        return m.empty() ? 0U : (m.total() * m.elemSize());
    };
    return scratch_y_up_buf_.capacity() +
           scratch_uv_up_buf_.capacity() +
           scratch_tele_uv_buf_.capacity() +
           scratch_roi_sharp_buf_.capacity() +
           scratch_blur_buf_.capacity() +
           scratch_blur_tmp_buf_.capacity() +
           scratch_tele_y_buf_.capacity() +
           scratch_cf_half_buf_.capacity() +
           scratch_cf_lp_buf_.capacity() +
           mat_bytes(scratch_blur_) +
           mat_bytes(scratch_wide_view_) +
           mat_bytes(scratch_tele_bgr_) +
           mat_bytes(scratch_tele_view_) +
           mat_bytes(scratch_cf_half_) +
           mat_bytes(scratch_cf_half_blur_) +
           mat_bytes(scratch_cf_lp_) +
           mat_bytes(tnr_prev_bgr_);
}

void ZoomSatController::ReleaseTransientScratch(bool release_all) noexcept {
    aligner_.ReleaseScratch();
    std::lock_guard<std::mutex> lock(tnr_mtx_);
    scratch_wide_view_.release();
    scratch_tele_bgr_.release();
    scratch_tele_view_.release();
    scratch_cf_half_.release();
    scratch_cf_half_blur_.release();
    scratch_cf_lp_.release();
    std::vector<uint8_t>().swap(scratch_tele_y_buf_);
    std::vector<uint8_t>().swap(scratch_tele_uv_buf_);
    std::vector<uint8_t>().swap(scratch_cf_half_buf_);
    std::vector<uint8_t>().swap(scratch_cf_lp_buf_);
    if (release_all) {
        tnr_prev_bgr_.release();
        scratch_blur_.release();
        std::vector<uint8_t>().swap(scratch_y_up_buf_);
        std::vector<uint8_t>().swap(scratch_uv_up_buf_);
        std::vector<uint8_t>().swap(scratch_roi_sharp_buf_);
        std::vector<uint8_t>().swap(scratch_blur_buf_);
        std::vector<uint8_t>().swap(scratch_blur_tmp_buf_);
        tnr_prev_cam_ = -1;
        tnr_prev_seq_ = 0ULL;
    }
}

uint32_t ZoomSatController::ComputeEffectiveCooldownMs(uint32_t configured_ms,
                                                       bool recent_zoom_trigger) noexcept {
    if (configured_ms == 0U) {
        return 0U;
    }
    if (recent_zoom_trigger && configured_ms >= 2000U) {
        return std::max<uint32_t>(configured_ms, kZoomHotStandbyCooldownMs);
    }
    return configured_ms;
}

void ZoomSatController::SetMinFusionFrames(uint32_t frames) noexcept {
    min_fusion_frames_.store(std::min<uint32_t>(8U, frames), std::memory_order_relaxed);
    min_fusion_explicit_.store(true, std::memory_order_relaxed);
}

uint32_t ZoomSatController::GetMinFusionFrames() const noexcept {
    if (min_fusion_explicit_.load(std::memory_order_relaxed)) {
        return min_fusion_frames_.load(std::memory_order_relaxed);
    }
    return (smooth_ms_.load(std::memory_order_relaxed) > 0U)
               ? min_fusion_frames_.load(std::memory_order_relaxed)
               : 0U;
}

ZoomSatController::TransitionStep ZoomSatController::StepFrameTransition(
    const domain::SyncedDualFrame& frame) const noexcept {
    const float z = GetZoomRatio();
    const auto al = aligner_.GetAlignment();
    float h_start = 1.55f, h_end = 1.85f, s = kDefaultOpticalScale;
    ComputeHandoffParams(al, h_start, h_end, s);

    const bool has_wide = frame.wide.HasValidPixels();
    const bool has_tele = frame.tele.HasValidPixels();
    const auto msrc = main_source_.load(std::memory_order_relaxed);

    float raw_alpha = 0.0f;
    (void)ResolveRenderAlpha(z, h_start, h_end, has_wide, has_tele, msrc, false, raw_alpha);

    const uint32_t min_frames = GetMinFusionFrames();
    const uint64_t now_us = SteadyNowUs();
    const uint64_t w_seq = frame.wide.seq;
    const uint64_t t_seq = frame.tele.seq;
    const uint64_t z_chg_us = last_zoom_change_us_.load(std::memory_order_relaxed);

    std::lock_guard<std::mutex> lock(fusion_mtx_);
    auto clear_memo = [&]() {
        for (auto& m : fusion_.memo) m.valid = false;
        fusion_.memo_head = 0U;
    };
    auto record_memo = [&](const TransitionStep& st) -> TransitionStep {
        if (has_wide && has_tele && (w_seq > 0ULL || t_seq > 0ULL)) {
            fusion_.memo[fusion_.memo_head] = ForcedFusionState::StepMemo{
                true, has_wide, has_tele, w_seq, t_seq, msrc, z_chg_us, st};
            fusion_.memo_head = (fusion_.memo_head + 1U) % ForcedFusionState::kStepMemoCap;
        }
        return st;
    };

    if (msrc != domain::MainCameraSource::AUTO_SAT || min_frames == 0U) {
        fusion_.active = false;
        fusion_.waiting_partner_since_us = 0ULL;
        fusion_.natural_fusion_frames = 0;
        clear_memo();
        if (has_wide || has_tele) {
            fusion_.has_prev = true;
            fusion_.prev_in_fusion = (raw_alpha > 0.001f && raw_alpha < 0.999f);
            if (!fusion_.prev_in_fusion) {
                fusion_.prev_dom_cam = (raw_alpha >= 0.999f) ? 1 : 0;
            }
        }
        fusion_hold_active_.store(false, std::memory_order_release);
        last_rendered_zoom_.store(z, std::memory_order_relaxed);
        return TransitionStep{false, raw_alpha, z};
    }

    // 1. Active-camera boundary hold: while standby partner is waking (~35-55ms from stopRepeat),
    //    hold rendered zoom at handoff edge instead of letting Wide stall at pixelated 8.0x digital
    //    zoom or Tele freeze below handoff (400ms fail-safe guarantees graceful fallback if partner fails).
    constexpr uint64_t kMaxPartnerHoldUs = 400000ULL;
    if (has_wide && !has_tele) {
        float z_eff = z;
        bool held = false;
        if (z > h_start) {
            if (fusion_.waiting_partner_since_us == 0ULL) {
                fusion_.waiting_partner_since_us = now_us;
            }
            if ((now_us - fusion_.waiting_partner_since_us) < kMaxPartnerHoldUs) {
                z_eff = h_start;
                held = true;
            }
        } else {
            fusion_.waiting_partner_since_us = 0ULL;
        }
        fusion_.active = false;
        fusion_.has_prev = true;
        fusion_.prev_dom_cam = 0;
        fusion_.prev_in_fusion = false;
        fusion_.natural_fusion_frames = 0;
        fusion_.last_w_seq = 0ULL;
        fusion_.last_t_seq = 0ULL;
        clear_memo();
        fusion_hold_active_.store(held, std::memory_order_release);
        last_rendered_zoom_.store(z_eff, std::memory_order_relaxed);
        return TransitionStep{false, 0.0f, z_eff};
    }
    if (has_tele && !has_wide) {
        float z_eff = z;
        bool held = false;
        if (z < h_end) {
            if (fusion_.waiting_partner_since_us == 0ULL) {
                fusion_.waiting_partner_since_us = now_us;
            }
            if ((now_us - fusion_.waiting_partner_since_us) < kMaxPartnerHoldUs) {
                z_eff = h_end;
                held = true;
            }
        } else {
            fusion_.waiting_partner_since_us = 0ULL;
        }
        fusion_.active = false;
        fusion_.has_prev = true;
        fusion_.prev_dom_cam = 1;
        fusion_.prev_in_fusion = false;
        fusion_.natural_fusion_frames = 0;
        fusion_.last_w_seq = 0ULL;
        fusion_.last_t_seq = 0ULL;
        clear_memo();
        fusion_hold_active_.store(held, std::memory_order_release);
        last_rendered_zoom_.store(z_eff, std::memory_order_relaxed);
        return TransitionStep{false, 1.0f, z_eff};
    }

    fusion_.waiting_partner_since_us = 0ULL;
    if (!has_wide && !has_tele) {
        fusion_hold_active_.store(false, std::memory_order_release);
        return TransitionStep{false, raw_alpha, z};
    }

    // 1b. Per-frame memo & out-of-order lag guard: StreamDispatchNode (DRQ prio 6) steps frames
    //     ahead of RenderZoomFrame (CHI_PrevRender prio 4). Returning the exact memoized step for
    //     an already-stepped (w_seq, t_seq) prevents double-stepping fusion_.step_index, rewinding
    //     last_w_seq/last_t_seq, or rendering frame N with frame N+1's post-fusion camera state!
    const bool is_latest_pair = (w_seq == fusion_.last_w_seq) && (t_seq == fusion_.last_t_seq);
    const bool is_lagging_pair =
        (fusion_.last_w_seq > 0ULL && w_seq <= fusion_.last_w_seq &&
         (fusion_.last_w_seq - w_seq) <= 32ULL) &&
        (fusion_.last_t_seq > 0ULL && t_seq <= fusion_.last_t_seq &&
         (fusion_.last_t_seq - t_seq) <= 32ULL) &&
        !is_latest_pair;
    if (w_seq > 0ULL || t_seq > 0ULL) {
        for (const auto& m : fusion_.memo) {
            if (m.valid && m.has_wide == has_wide && m.has_tele == has_tele &&
                m.w_seq == w_seq && m.t_seq == t_seq && m.msrc == msrc &&
                (is_lagging_pair || m.zoom_change_us == z_chg_us)) {
                return m.step;
            }
        }
        if (is_lagging_pair) {
            // Lagging frame evicted from memo ring: never advance/rewind state machine backwards!
            if (fusion_.active) {
                return TransitionStep{true, fusion_.active_alpha, fusion_.active_zoom};
            }
            return TransitionStep{false, raw_alpha, z};
        }
    }

    // 2. Both sensors valid in DUAL_SYNC: advance active forced-fusion ramp once per new frame pair
    const bool new_frame = !is_latest_pair;
    if (fusion_.active) {
        if (!new_frame) {
            return TransitionStep{true, fusion_.active_alpha, fusion_.active_zoom};
        }
        ++fusion_.step_index;
        fusion_.last_w_seq = w_seq;
        fusion_.last_t_seq = t_seq;
        if (fusion_.step_index <= fusion_.total_frames) {
            const float frac = static_cast<float>(fusion_.step_index) /
                               static_cast<float>(fusion_.total_frames + 1);
            const float sm = frac * frac * (3.0f - 2.0f * frac);
            const float a = fusion_.start_alpha + sm * (fusion_.end_alpha - fusion_.start_alpha);
            fusion_.active_alpha = std::max(0.05f, std::min(0.95f, a));
            fusion_.active_zoom = h_start + fusion_.active_alpha * (h_end - h_start);
            fusion_hold_active_.store(true, std::memory_order_release);
            last_rendered_zoom_.store(fusion_.active_zoom, std::memory_order_relaxed);
            return record_memo(TransitionStep{true, fusion_.active_alpha, fusion_.active_zoom});
        }
        // Forced fusion completed cleanly -> release to target camera.
        // If smooth_ms > 0 and the wall-clock S-curve raced far ahead during the 4 forced-fusion
        // frames (or standby wake hold), re-anchor the remaining ramp from the handoff exit edge
        // so pure-camera takeover NEVER teleports (e.g. 2.81x -> 7.75x or 2.49x -> 1.00x in 1 frame).
        const int finished_dir = fusion_.direction;
        fusion_.active = false;
        fusion_.has_prev = true;
        fusion_.prev_in_fusion = false;
        fusion_.natural_fusion_frames = 0;

        float out_z = z;
        float out_a = raw_alpha;
        const uint32_t base_dur_ms = smooth_ms_.load(std::memory_order_relaxed);
        const float tgt = target_zoom_.load(std::memory_order_relaxed);
        if (base_dur_ms > 0U) {
            const float exit_z = (finished_dir > 0)
                                     ? std::min(tgt, h_end + 1e-3f)
                                     : std::max(tgt, h_start);
            const bool need_reanchor =
                (finished_dir > 0 && tgt > exit_z * 1.05f && z > exit_z * 1.12f) ||
                (finished_dir < 0 && tgt < exit_z / 1.05f && z < exit_z / 1.12f);
            if (need_reanchor) {
                const double log_rem = std::fabs(std::log(static_cast<double>(tgt) /
                                                          static_cast<double>(exit_z)));
                constexpr double kRefLogSpan = 2.0794415416798357;  // ln(8.0)
                const double frac_rem = std::min(1.0, std::max(0.35, log_rem / kRefLogSpan));
                const uint32_t rem_ms = std::max<uint32_t>(
                    75U, std::min<uint32_t>(base_dur_ms,
                                            static_cast<uint32_t>(std::lround(
                                                static_cast<double>(base_dur_ms) * frac_rem))));
                {
                    std::lock_guard<std::mutex> slock(state_mtx_);
                    ramp_start_zoom_ = exit_z;
                    ramp_start_us_ = now_us;
                    ramp_dur_ms_ = rem_ms;
                }
                out_z = exit_z;
                out_a = (finished_dir > 0) ? 1.0f : 0.0f;
            }
        }
        fusion_.prev_dom_cam = (out_a >= 0.999f)
                                   ? 1
                                   : ((out_a <= 0.001f) ? 0 : ((finished_dir > 0) ? 1 : 0));
        fusion_hold_active_.store(false, std::memory_order_release);
        last_rendered_zoom_.store(out_z, std::memory_order_relaxed);
        return record_memo(TransitionStep{false, out_a, out_z});
    }

    const bool want_tele = (raw_alpha >= 0.999f);
    const bool want_wide = (raw_alpha <= 0.001f);
    const bool raw_in_fusion = (!want_wide && !want_tele);

    if (raw_in_fusion) {
        if (new_frame) {
            ++fusion_.natural_fusion_frames;
            fusion_.last_w_seq = w_seq;
            fusion_.last_t_seq = t_seq;
        }
        fusion_.last_natural_alpha = raw_alpha;
        fusion_.has_prev = true;
        fusion_.prev_in_fusion = true;
        fusion_hold_active_.store(false, std::memory_order_release);
        last_rendered_zoom_.store(z, std::memory_order_relaxed);
        return record_memo(TransitionStep{false, raw_alpha, z});
    }

    // Crossing detected (WIDE->TELE or TELE->WIDE) with fewer than min_frames fusion frames:
    // enforce remaining smooth FUSION frames monotonically across [h_start, h_end] so neither
    // 0-frame hard-cuts nor backward zoom jerks occur!
    const bool crossed_w2t = fusion_.has_prev && (fusion_.prev_dom_cam == 0) && want_tele;
    const bool crossed_t2w = fusion_.has_prev && (fusion_.prev_dom_cam == 1) && want_wide;
    if ((crossed_w2t || crossed_t2w) &&
        fusion_.natural_fusion_frames < static_cast<int>(min_frames)) {
        const int rem_frames = std::max(1, static_cast<int>(min_frames) - fusion_.natural_fusion_frames);
        fusion_.active = true;
        fusion_.direction = crossed_w2t ? +1 : -1;
        fusion_.total_frames = rem_frames;
        fusion_.step_index = 1;
        fusion_.start_alpha = (fusion_.natural_fusion_frames > 0)
                                  ? fusion_.last_natural_alpha
                                  : (crossed_w2t ? 0.0f : 1.0f);
        fusion_.end_alpha = crossed_w2t ? 1.0f : 0.0f;
        fusion_.last_w_seq = w_seq;
        fusion_.last_t_seq = t_seq;
        const float frac = static_cast<float>(fusion_.step_index) /
                           static_cast<float>(fusion_.total_frames + 1);
        const float sm = frac * frac * (3.0f - 2.0f * frac);
        const float a = fusion_.start_alpha + sm * (fusion_.end_alpha - fusion_.start_alpha);
        fusion_.active_alpha = std::max(0.05f, std::min(0.95f, a));
        fusion_.active_zoom = h_start + fusion_.active_alpha * (h_end - h_start);
        fusion_.natural_fusion_frames = 0;
        fusion_hold_active_.store(true, std::memory_order_release);
        last_rendered_zoom_.store(fusion_.active_zoom, std::memory_order_relaxed);
        return record_memo(TransitionStep{true, fusion_.active_alpha, fusion_.active_zoom});
    }

    fusion_.has_prev = true;
    fusion_.prev_in_fusion = false;
    fusion_.prev_dom_cam = want_tele ? 1 : 0;
    fusion_.natural_fusion_frames = 0;
    fusion_.last_w_seq = w_seq;
    fusion_.last_t_seq = t_seq;
    fusion_hold_active_.store(false, std::memory_order_release);
    last_rendered_zoom_.store(z, std::memory_order_relaxed);
    return record_memo(TransitionStep{false, raw_alpha, z});
}

float ZoomSatController::GetZoomRatio() const noexcept {
    const float tgt = target_zoom_.load(std::memory_order_relaxed);
    const uint32_t base_dur_ms = smooth_ms_.load(std::memory_order_relaxed);
    if (base_dur_ms == 0U) {
        return tgt;
    }
    float start_z = tgt;
    uint64_t start_us = 0;
    uint32_t eff_dur_ms = base_dur_ms;
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        start_z = ramp_start_zoom_;
        start_us = ramp_start_us_;
        if (ramp_dur_ms_ > 0U) {
            eff_dur_ms = ramp_dur_ms_;
        }
    }
    if (start_us == 0ULL || std::fabs(tgt - start_z) < 0.001f) {
        return tgt;
    }
    const uint64_t now_us = SteadyNowUs();
    const double dur_us = static_cast<double>(eff_dur_ms) * 1000.0;
    const double t = (now_us >= start_us)
                         ? std::min(1.0, static_cast<double>(now_us - start_us) / dur_us)
                         : 0.0;
    return ClampZoom(ComputeSmoothZoomRatio(start_z, tgt, t));
}

CamResult ZoomSatController::SetZoomRatio(float ratio) {
    const float clamped = ClampZoom(ratio);
    const float cur = fusion_hold_active_.load(std::memory_order_acquire)
                          ? ClampZoom(last_rendered_zoom_.load(std::memory_order_relaxed))
                          : GetZoomRatio();
    const uint64_t now_us = SteadyNowUs();
    {
        std::lock_guard<std::mutex> lock(state_mtx_);
        ramp_start_zoom_ = cur;
        ramp_start_us_ = now_us;
        ramp_dur_ms_ = 0U;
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

float ZoomSatController::StepSmoothedP05Gamma(float prev_gamma,
                                              float target_gamma,
                                              float max_step) noexcept {
    const float p = std::max(1.0f, std::min(3.5f, prev_gamma));
    const float t = std::max(1.0f, std::min(3.5f, target_gamma));
    const float cap = std::max(0.02f, std::min(1.0f, max_step));
    if (p <= 1.001f && t <= 1.015f) {
        return 1.0f;
    }
    const float blended = 0.55f * p + 0.45f * t;
    const float delta = blended - p;
    if (delta > cap) return p + cap;
    if (delta < -cap) return p - cap;
    return blended;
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
        pure_tele_latched_.store(src == domain::MainCameraSource::FORCE_TELE, std::memory_order_relaxed);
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
    pure_tele_latched_.store(false, std::memory_order_relaxed);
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

    // Upgrades (SINGLE -> DUAL) fire immediately; downgrades (DUAL -> SINGLE) wait for:
    //  1) Configured cooldown_ms_ (honors 0ms & <2000ms unit-test overrides),
    //  2) Zoom-triggered hot-standby window (5.5s from last zoom change, NO 800ms extreme clamp
    //     so rapid 1x<->8x swings stay warm in DUAL_SYNC before returning to stopRepeat Standby),
    //  3) !active_drag (1200ms drag hold from last SetZoomRatio).
    const bool is_downgrade =
        (current_mode == domain::SensorPowerMode::DUAL_SYNC) &&
        (raw_desired == domain::SensorPowerMode::SINGLE_WIDE ||
         raw_desired == domain::SensorPowerMode::SINGLE_TELE);
    const uint32_t base_cd_ms = cooldown_ms_.load(std::memory_order_relaxed);
    const uint64_t now_us = SteadyNowUs();
    const uint64_t last_z_us = last_zoom_change_us_.load(std::memory_order_relaxed);
    const uint64_t base_cd_us = static_cast<uint64_t>(base_cd_ms) * 1000ULL;
    const uint32_t hot_cd_ms = ComputeEffectiveCooldownMs(base_cd_ms, last_z_us > 0ULL);
    const uint64_t hot_cd_us = static_cast<uint64_t>(hot_cd_ms) * 1000ULL;

    std::lock_guard<std::mutex> lock(state_mtx_);
    if (!is_downgrade || base_cd_us == 0ULL) {
        pending_downgrade_since_us_ = 0ULL;
        pending_downgrade_mode_ = current_mode;
        return raw_desired;
    }

    if (pending_downgrade_mode_ != raw_desired || pending_downgrade_since_us_ == 0ULL) {
        pending_downgrade_mode_ = raw_desired;
        pending_downgrade_since_us_ = now_us;
        return current_mode;
    }
    const bool base_elapsed = (now_us >= pending_downgrade_since_us_) &&
                              ((now_us - pending_downgrade_since_us_) >= base_cd_us);
    const bool zoom_hot_elapsed = (last_z_us == 0ULL) ||
                                  (now_us >= last_z_us && (now_us - last_z_us) >= hot_cd_us);
    if (!active_drag && base_elapsed && zoom_hot_elapsed) {
        pending_downgrade_since_us_ = 0ULL;
        pending_downgrade_mode_ = raw_desired;
        return raw_desired;
    }
    return current_mode;
}

bool ZoomSatController::IsSpatialAlignZoomActive() const noexcept {
    const float tgt = target_zoom_.load(std::memory_order_relaxed);
    const float cur = GetZoomRatio();
    if (std::fabs(cur - tgt) > 0.005f) {
        return true;
    }
    const uint64_t last_us = last_zoom_change_us_.load(std::memory_order_relaxed);
    if (last_us > 0ULL) {
        const uint64_t now_us = SteadyNowUs();
        if (now_us >= last_us && (now_us - last_us) < 1500000ULL) {
            return true;
        }
    }
    return false;
}

bool ZoomSatController::ResolveRenderAlpha(float z,
                                           float h_start,
                                           float h_end,
                                           bool has_wide,
                                           bool has_tele,
                                           domain::MainCameraSource msrc,
                                           bool update_hysteresis,
                                           float& out_alpha,
                                           float* out_lin_alpha) const noexcept {
    if (!has_wide) {
        if (update_hysteresis) {
            pure_tele_latched_.store(true, std::memory_order_relaxed);
        }
        out_alpha = 1.0f;
        if (out_lin_alpha) *out_lin_alpha = 1.0f;
        return true;
    }
    if (!has_tele) {
        if (update_hysteresis) {
            pure_tele_latched_.store(false, std::memory_order_relaxed);
        }
        out_alpha = 0.0f;
        if (out_lin_alpha) *out_lin_alpha = 0.0f;
        return false;
    }
    if (msrc == domain::MainCameraSource::FORCE_WIDE) {
        if (update_hysteresis) {
            pure_tele_latched_.store(false, std::memory_order_relaxed);
        }
        out_alpha = 0.0f;
        if (out_lin_alpha) *out_lin_alpha = 0.0f;
        return false;
    }
    if (msrc == domain::MainCameraSource::FORCE_TELE) {
        if (update_hysteresis) {
            pure_tele_latched_.store(true, std::memory_order_relaxed);
        }
        out_alpha = 1.0f;
        if (out_lin_alpha) *out_lin_alpha = 1.0f;
        return true;
    }

    const float span = std::max(0.01f, h_end - h_start);
    const float lin_a = (z - h_start) / span;
    if (lin_a <= 0.0f) {
        if (update_hysteresis) {
            pure_tele_latched_.store(false, std::memory_order_relaxed);
        }
        out_alpha = 0.0f;
        if (out_lin_alpha) *out_lin_alpha = 0.0f;
        return false;
    }

    bool latched = pure_tele_latched_.load(std::memory_order_relaxed);
    if (latched) {
        if (lin_a <= kExitPureTeleLinAlpha) {
            latched = false;
        }
    } else {
        if (lin_a >= kEnterPureTeleLinAlpha) {
            latched = true;
        }
    }
    if (update_hysteresis) {
        pure_tele_latched_.store(latched, std::memory_order_relaxed);
    }

    if (latched) {
        out_alpha = 1.0f;
        if (out_lin_alpha) *out_lin_alpha = 1.0f;
        return true;
    }

    const float clamped_lin = std::max(0.0f, std::min(1.0f, lin_a));
    const float smooth_a = clamped_lin * clamped_lin * (3.0f - 2.0f * clamped_lin);
    out_alpha = std::min(0.998f, smooth_a);
    if (out_lin_alpha) *out_lin_alpha = std::min(0.998f, clamped_lin);
    return false;
}

bool ZoomSatController::NeedsSpatialAlignNow() const noexcept {
    return aligner_.ShouldRunNow(IsSpatialAlignZoomActive());
}

CamResult ZoomSatController::OnSyncedFrame(const domain::SyncedDualFrame& frame,
                                           bool force_align,
                                           const std::function<void()>& on_frames_consumed) {
    if (!frame.wide.HasValidPixels() || !frame.tele.HasValidPixels()) {
        return CAM_RESULT_SUCCESS;
    }
    CamResult r = aligner_.Update(
        frame.wide, frame.tele, force_align, IsSpatialAlignZoomActive(), on_frames_consumed);
    const auto al = aligner_.GetAlignment();
    if (al.valid && al.scale >= 1.15f && al.scale <= 9.5f) {
        std::lock_guard<std::mutex> lock(state_mtx_);
        learned_scale_ = al.scale;
    }
    return r;
}

CamResult ZoomSatController::PrepareSpatialAlignSeq1(const domain::SyncedDualFrame& frame,
                                                     OnlineSpatialAligner::PreparedAlignJob& out_job,
                                                     bool force_align) {
    out_job = OnlineSpatialAligner::PreparedAlignJob{};
    if (!frame.wide.HasValidPixels() || !frame.tele.HasValidPixels()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    return aligner_.PrepareGrayRois(
        frame.wide, frame.tele, out_job, force_align, IsSpatialAlignZoomActive());
}

CamResult ZoomSatController::RunSpatialAlignSeq2(const OnlineSpatialAligner::PreparedAlignJob& job) {
    if (!job.ready) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    CamResult r = aligner_.RunPreparedMatch(job);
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

    const TransitionStep tstep = StepFrameTransition(frame);
    const float z = tstep.render_zoom;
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
    bool use_pure_tele = false;
    if (tstep.forced_fusion && has_wide && has_tele) {
        alpha = tstep.alpha;
        use_pure_tele = false;
    } else {
        use_pure_tele =
            ResolveRenderAlpha(z, h_start, h_end, has_wide, has_tele, msrc, true, alpha);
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
    std::vector<uint8_t>* p_roi_sharp_buf = scratch_lock.owns_lock() ? &scratch_roi_sharp_buf_ : nullptr;
    std::vector<uint8_t>* p_blur_buf = scratch_lock.owns_lock() ? &scratch_blur_buf_ : nullptr;
    std::vector<uint8_t>* p_blur_tmp_buf = scratch_lock.owns_lock() ? &scratch_blur_tmp_buf_ : nullptr;

    const bool high_res_yuv_ok =
        (out_width > 640) && !run_cpu_spatial_dn &&
        (out_width % 2 == 0) && (out_height % 2 == 0);
    const bool is_nv12_wide =
        has_wide && (frame.wide.format == domain::PixelFormat::NV12 ||
                     frame.wide.format == domain::PixelFormat::NV21);
    const bool is_nv12_tele =
        has_tele && (frame.tele.format == domain::PixelFormat::NV12 ||
                     frame.tele.format == domain::PixelFormat::NV21);

    if (alpha <= 0.001f) {
        // Reclaim cross-fade scratch buffers when outside transition zone (0MB idle overhead!)
        if (scratch_lock.owns_lock()) {
            if (!scratch_wide_view_.empty()) scratch_wide_view_.release();
            if (!scratch_tele_bgr_.empty()) scratch_tele_bgr_.release();
        }
        // Pure Wide digital zoom with smooth pre-pan + fused 1-ch Y upscale/sharpen
        YuvZoomPostOp w_post{};
        w_post.sharpen = true;
        w_post.sharpen_min_zoom = 1.50f;
        w_post.sharpen_max_amt = 0.20f;
        w_post.sharpen_coring = 9;
        w_post.scratch_y_buf = scratch_lock.owns_lock() ? &scratch_y_up_buf_ : nullptr;
        w_post.scratch_uv_buf = scratch_lock.owns_lock() ? &scratch_uv_up_buf_ : nullptr;
        w_post.scratch_blur = p_blur;
        w_post.scratch_roi_sharp_buf = p_roi_sharp_buf;
        w_post.scratch_blur_buf = p_blur_buf;
        w_post.scratch_blur_tmp_buf = p_blur_tmp_buf;

        const float cf_start = std::max(1.25f, s * 0.65f);
        const bool want_cf =
            center_fusion_.load(std::memory_order_relaxed) &&
            has_wide && has_tele && al.valid && al.inliers >= 25 &&
            msrc == domain::MainCameraSource::AUTO_SAT &&
            z >= cf_start && z < h_start;

        if (high_res_yuv_ok && is_nv12_wide && (!want_cf || is_nv12_tele)) {
            // High-res (>640w) YUV-domain Wide + Center Fusion fast path:
            // stays in planar NV12 through Shadow-Toe + 1-ch Y Tele High-Pass injection, then ONE
            // NEON NV12->BGR conversion (cuts 1280x720 2.20x CF from ~29ms -> ~7.5ms!).
            cv::Mat wide_y, wide_uv;
            const bool w_nv21 = (frame.wide.format == domain::PixelFormat::NV21);
            (void)CropZoomNv12ToPlanes(frame.wide, z, out_width, out_height, wide_y, wide_uv,
                                       static_cast<float>(pan_wx), static_cast<float>(pan_wy),
                                       &w_post, apply_wide_toe || want_cf, false);
            if (apply_wide_toe) {
                uint8_t y_toe_lut[256];
                ChromaToneParams dummy_ct{};
                bool has_ylut = false;
                BuildStudioYuvLutsFromBgr(wide_toe_lut, nullptr, nullptr, y_toe_lut, dummy_ct, has_ylut);
                if (has_ylut) {
                    ApplyYPlaneLutInPlace(wide_y, y_toe_lut);
                }
            }
            if (z >= 1.40f && msrc == domain::MainCameraSource::AUTO_SAT &&
                color_match_.load(std::memory_order_relaxed)) {
                const float w_p05_cur = ComputeNv12CenterRoiP05WithLut(wide_y, nullptr);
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
            if (want_cf) {
                const float lt = std::max(0.0f, std::min(1.0f, (z - cf_start) / std::max(0.05f, h_start - cf_start)));
                const float peak_w = (lt * lt * (3.0f - 2.0f * lt)) * 0.80f;
                if (peak_w > 0.02f) {
                    const double w_crop_w = static_cast<double>(frame.wide.width) / static_cast<double>(z);
                    const double w_crop_h = static_cast<double>(frame.wide.height) / static_cast<double>(z);
                    const double x0 = std::max(0.0, std::min(static_cast<double>(frame.wide.width) - w_crop_w,
                                                             (static_cast<double>(frame.wide.width) - w_crop_w) * 0.5 + pan_wx));
                    const double y0 = std::max(0.0, std::min(static_cast<double>(frame.wide.height) - w_crop_h,
                                                             (static_cast<double>(frame.wide.height) - w_crop_h) * 0.5 + pan_wy));
                    const double sx = w_crop_w / static_cast<double>(out_width);
                    const double sy = w_crop_h / static_cast<double>(out_height);
                    cv::Mat M_full(2, 3, CV_64F);
                    M_full.at<double>(0, 0) = static_cast<double>(al.affine_w2t[0]) * sx;
                    M_full.at<double>(0, 1) = static_cast<double>(al.affine_w2t[1]) * sy;
                    M_full.at<double>(0, 2) = static_cast<double>(al.affine_w2t[0]) * x0 +
                                              static_cast<double>(al.affine_w2t[1]) * y0 +
                                              static_cast<double>(al.affine_w2t[2]);
                    M_full.at<double>(1, 0) = static_cast<double>(al.affine_w2t[3]) * sx;
                    M_full.at<double>(1, 1) = static_cast<double>(al.affine_w2t[4]) * sy;
                    M_full.at<double>(1, 2) = static_cast<double>(al.affine_w2t[3]) * x0 +
                                              static_cast<double>(al.affine_w2t[4]) * y0 +
                                              static_cast<double>(al.affine_w2t[5]);

                    const int sw = (out_width >= 1280) ? 80 : std::min(160, std::max(32, out_width / 4));
                    const int sh = (out_height >= 720) ? 45 : std::min(90, std::max(18, out_height / 4));
                    cv::Mat tele_valid_small;
                    cv::Rect cf_roi;
                    if (BuildTeleValidMaskAndBbox(M_full, frame.tele.width, frame.tele.height,
                                                  out_width, out_height, sw, sh,
                                                  tele_valid_small, &cf_roi) &&
                        cf_roi.width >= 16 && cf_roi.height >= 16 &&
                        (cf_roi.width & 1) == 0 && (cf_roi.height & 1) == 0) {
                        cv::Mat M_roi = M_full.clone();
                        M_roi.at<double>(0, 2) +=
                            M_full.at<double>(0, 0) * static_cast<double>(cf_roi.x) +
                            M_full.at<double>(0, 1) * static_cast<double>(cf_roi.y);
                        M_roi.at<double>(1, 2) +=
                            M_full.at<double>(1, 0) * static_cast<double>(cf_roi.x) +
                            M_full.at<double>(1, 1) * static_cast<double>(cf_roi.y);

                        cv::Mat tele_y, tele_uv;
                        if (scratch_lock.owns_lock()) {
                            tele_y = MakeReusableU8Plane(scratch_tele_y_buf_, cf_roi.height, cf_roi.width);
                        }
                        // Warp Y-plane ONLY (skips UV warp, full-res NV12->BGR, and full-res LSC!)
                        (void)FastWarpAffineNv12Planes(frame.tele, M_roi, cf_roi.size(),
                                                       tele_y, tele_uv, false);

                        QuarterResPair qr{};
                        DownsampleNv12ToBgrFast(wide_y, wide_uv, w_nv21, qr.ws, sw, sh);
                        const bool is_full_cf =
                            (cf_roi.x == 0 && cf_roi.y == 0 &&
                             cf_roi.width == out_width && cf_roi.height == out_height);
                        const int gx = std::max(1, out_width / sw);
                        const int gy = std::max(1, out_height / sh);
                        const cv::Rect cf_roi_s = is_full_cf
                            ? cv::Rect(0, 0, sw, sh)
                            : cv::Rect(cf_roi.x / gx, cf_roi.y / gy,
                                       std::max(1, cf_roi.width / gx), std::max(1, cf_roi.height / gy));
                        cv::Mat ts_sub;
                        SampleWarpedNv12ToSmallBgr(frame.tele, M_full, out_width, out_height,
                                                   sw, sh, cf_roi_s, ts_sub);
                        if (tele_lsc && tele_lsc->IsActive() && !ts_sub.empty()) {
                            float u0 = 0.0f, v0 = 0.0f, uw = 1.0f, vh = 1.0f;
                            ComputeMappedTeleLscUvBounds(M_roi, cf_roi.size(),
                                                         frame.tele.width, frame.tele.height,
                                                         u0, v0, uw, vh);
                            (void)tele_lsc->ApplyBgr(ts_sub.data, ts_sub.cols, ts_sub.rows,
                                                     static_cast<int>(ts_sub.step), u0, v0, uw, vh);
                        }
                        if (apply_tele_toe && !ts_sub.empty()) {
                            ColorShadingCorrector::ApplyShadowToeBgr(
                                ts_sub.data, ts_sub.cols, ts_sub.rows,
                                static_cast<int>(ts_sub.step), tele_toe_lut);
                        }
                        if (is_full_cf) {
                            qr.ts = std::move(ts_sub);
                        } else {
                            qr.ws.copyTo(qr.ts);
                            ts_sub.copyTo(qr.ts(cf_roi_s));
                        }
                        qr.mw = cv::mean(qr.ws, tele_valid_small);
                        qr.mt = cv::mean(qr.ts, tele_valid_small);
                        qr.valid = true;

                        float detail_gain = 1.0f;
                        if (color_match_.load(std::memory_order_relaxed)) {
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
                                    tele_p05_gamma_ = StepSmoothedP05Gamma(tele_p05_gamma_, raw_pg);
                                }
                                tele_tone_ts_us_ = SteadyNowUs();
                            }
                            double gt[3] = {1.0, 1.0, 1.0};
                            bool any_t = false;
                            uint8_t tone_t[3][256];
                            for (int c = 0; c < 3; ++c) {
                                const double tgt_c = 0.95 * qr.mw[c] + 0.05 * qr.mt[c];
                                double g = 1.0;
                                if (qr.mt[c] >= 12.0 && tgt_c >= 12.0) {
                                    g = std::max(0.75, std::min(1.32, tgt_c / qr.mt[c]));
                                }
                                gt[c] = g;
                                if (std::fabs(g - 1.0) >= 0.012) any_t = true;
                                for (int v = 0; v < 256; ++v) {
                                    const int o = static_cast<int>(std::lround(static_cast<double>(v) * g));
                                    tone_t[c][v] = static_cast<uint8_t>(std::max(0, std::min(255, o)));
                                }
                            }
                            detail_gain = static_cast<float>(0.114 * gt[0] + 0.587 * gt[1] + 0.299 * gt[2]);
                            if (any_t) {
                                for (int c = 0; c < 3; ++c) qr.mt[c] = std::min(255.0, qr.mt[c] * gt[c]);
                                if (is_full_cf) {
                                    ApplyBgrLut3(qr.ts, tone_t);
                                } else {
                                    cv::Mat ts_sub_roi = qr.ts(cf_roi_s);
                                    ApplyBgrLut3(ts_sub_roi, tone_t);
                                }
                            }
                        }
                        cv::Mat mask_s;
                        ComputeCenterFusionMaskSmall(qr, tele_valid_small, peak_w, mask_s);
                        InjectCenterFusionYHighPass(
                            wide_y, tele_y, cf_roi, mask_s, detail_gain,
                            scratch_lock.owns_lock() ? &scratch_cf_half_ : nullptr,
                            scratch_lock.owns_lock() ? &scratch_cf_lp_ : nullptr,
                            scratch_lock.owns_lock() ? &scratch_cf_half_buf_ : nullptr,
                            scratch_lock.owns_lock() ? &scratch_cf_lp_buf_ : nullptr);
                        cf_weight_applied = peak_w;
                    }
                }
            }
            Nv12TwoPlaneToBgrFast(wide_y, wide_uv, canvas, w_nv21);
        } else {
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
            if (want_cf) {
                const float lt = std::max(0.0f, std::min(1.0f, (z - cf_start) / std::max(0.05f, h_start - cf_start)));
                const float peak_w = (lt * lt * (3.0f - 2.0f * lt)) * 0.80f;
                if (peak_w > 0.02f) {
                    const double w_crop_w = static_cast<double>(frame.wide.width) / static_cast<double>(z);
                    const double w_crop_h = static_cast<double>(frame.wide.height) / static_cast<double>(z);
                    const double x0 = std::max(0.0, std::min(static_cast<double>(frame.wide.width) - w_crop_w,
                                                             (static_cast<double>(frame.wide.width) - w_crop_w) * 0.5 + pan_wx));
                    const double y0 = std::max(0.0, std::min(static_cast<double>(frame.wide.height) - w_crop_h,
                                                             (static_cast<double>(frame.wide.height) - w_crop_h) * 0.5 + pan_wy));
                    const double sx = w_crop_w / static_cast<double>(out_width);
                    const double sy = w_crop_h / static_cast<double>(out_height);
                    cv::Mat M_full(2, 3, CV_64F);
                    M_full.at<double>(0, 0) = static_cast<double>(al.affine_w2t[0]) * sx;
                    M_full.at<double>(0, 1) = static_cast<double>(al.affine_w2t[1]) * sy;
                    M_full.at<double>(0, 2) = static_cast<double>(al.affine_w2t[0]) * x0 +
                                              static_cast<double>(al.affine_w2t[1]) * y0 +
                                              static_cast<double>(al.affine_w2t[2]);
                    M_full.at<double>(1, 0) = static_cast<double>(al.affine_w2t[3]) * sx;
                    M_full.at<double>(1, 1) = static_cast<double>(al.affine_w2t[4]) * sy;
                    M_full.at<double>(1, 2) = static_cast<double>(al.affine_w2t[3]) * x0 +
                                              static_cast<double>(al.affine_w2t[4]) * y0 +
                                              static_cast<double>(al.affine_w2t[5]);

                    const int sw = (out_width >= 1280) ? 80 : std::min(160, std::max(32, out_width / 4));
                    const int sh = (out_height >= 720) ? 45 : std::min(90, std::max(18, out_height / 4));
                    cv::Mat tele_valid_small;
                    cv::Rect cf_roi;
                    if (BuildTeleValidMaskAndBbox(M_full, frame.tele.width, frame.tele.height,
                                                  out_width, out_height, sw, sh,
                                                  tele_valid_small, &cf_roi) &&
                        cf_roi.width >= 16 && cf_roi.height >= 16) {
                        cv::Mat M_roi = M_full.clone();
                        M_roi.at<double>(0, 2) +=
                            M_full.at<double>(0, 0) * static_cast<double>(cf_roi.x) +
                            M_full.at<double>(0, 1) * static_cast<double>(cf_roi.y);
                        M_roi.at<double>(1, 2) +=
                            M_full.at<double>(1, 0) * static_cast<double>(cf_roi.x) +
                            M_full.at<double>(1, 1) * static_cast<double>(cf_roi.y);

                        cv::Mat local_tele_roi;
                        cv::Mat& tele_roi = scratch_lock.owns_lock() ? scratch_tele_view_ : local_tele_roi;
                        cv::Mat tele_bgr;
                        double tele_scale_inv = 1.0;
                        if (out_width <= 960 && frame.tele.width >= 1280 && frame.tele.height >= 720 &&
                            is_nv12_tele) {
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
                            Nv12TwoPlaneToBgrFast(ty_s, tuv_s, tele_bgr,
                                                  frame.tele.format == domain::PixelFormat::NV21);
                            tele_scale_inv = 0.5;
                        } else {
                            Nv12ToBgrZeroCopy(frame.tele, tele_bgr);
                        }
                        if (tele_lsc && tele_lsc->IsActive() && !tele_bgr.empty()) {
                            (void)tele_lsc->ApplyBgr(tele_bgr.data, tele_bgr.cols, tele_bgr.rows,
                                                     static_cast<int>(tele_bgr.step));
                        }
                        cv::Mat M_roi_scaled = M_roi * tele_scale_inv;
                        FastWarpAffineBgr(tele_bgr, tele_roi, M_roi_scaled, cf_roi.size());

                        QuarterResPair qr{};
                        DownsampleBgrFast(canvas, qr.ws, sw, sh);
                        cv::Rect cf_roi_s(0, 0, sw, sh);
                        const bool is_full_cf =
                            (cf_roi.x == 0 && cf_roi.y == 0 &&
                             cf_roi.width == out_width && cf_roi.height == out_height);
                        if (is_full_cf) {
                            DownsampleBgrFast(tele_roi, qr.ts, sw, sh);
                        } else {
                            const int gx = out_width / sw;
                            const int gy = out_height / sh;
                            cf_roi_s = cv::Rect(cf_roi.x / gx, cf_roi.y / gy,
                                                cf_roi.width / gx, cf_roi.height / gy);
                            qr.ws.copyTo(qr.ts);
                            cv::Mat ts_sub;
                            DownsampleBgrFast(tele_roi, ts_sub, cf_roi_s.width, cf_roi_s.height);
                            ts_sub.copyTo(qr.ts(cf_roi_s));
                        }
                        if (apply_tele_toe && !qr.ts.empty()) {
                            if (is_full_cf) {
                                ColorShadingCorrector::ApplyShadowToeBgr(
                                    qr.ts.data, qr.ts.cols, qr.ts.rows,
                                    static_cast<int>(qr.ts.step), tele_toe_lut);
                            } else {
                                cv::Mat ts_sub = qr.ts(cf_roi_s);
                                ColorShadingCorrector::ApplyShadowToeBgr(
                                    ts_sub.data, ts_sub.cols, ts_sub.rows,
                                    static_cast<int>(ts_sub.step), tele_toe_lut);
                            }
                        }
                        qr.mw = cv::mean(qr.ws, tele_valid_small);
                        qr.mt = cv::mean(qr.ts, tele_valid_small);
                        qr.valid = true;

                        bool apply_tele_lut = apply_tele_toe;
                        uint8_t cf_tele_lut[3][256];
                        for (int c = 0; c < 3; ++c) {
                            for (int v = 0; v < 256; ++v) {
                                cf_tele_lut[c][v] = apply_tele_toe ? tele_toe_lut[v] : static_cast<uint8_t>(v);
                            }
                        }

                        if (color_match_.load(std::memory_order_relaxed)) {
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
                                    tele_p05_gamma_ = StepSmoothedP05Gamma(tele_p05_gamma_, raw_pg);
                                }
                                tele_tone_ts_us_ = SteadyNowUs();
                            }
                            uint8_t tone_t[3][256];
                            bool any_t = false;
                            double gt[3] = {1.0, 1.0, 1.0};
                            for (int c = 0; c < 3; ++c) {
                                const double tgt_c = 0.95 * qr.mw[c] + 0.05 * qr.mt[c];
                                double g = 1.0;
                                if (qr.mt[c] >= 12.0 && tgt_c >= 12.0) {
                                    g = std::max(0.75, std::min(1.32, tgt_c / qr.mt[c]));
                                }
                                gt[c] = g;
                                if (std::fabs(g - 1.0) >= 0.012) any_t = true;
                                for (int v = 0; v < 256; ++v) {
                                    const int o = static_cast<int>(std::lround(static_cast<double>(v) * g));
                                    tone_t[c][v] = static_cast<uint8_t>(std::max(0, std::min(255, o)));
                                }
                            }
                            if (any_t) {
                                for (int c = 0; c < 3; ++c) {
                                    for (int v = 0; v < 256; ++v) {
                                        cf_tele_lut[c][v] = tone_t[c][cf_tele_lut[c][v]];
                                    }
                                    qr.mt[c] = std::min(255.0, qr.mt[c] * gt[c]);
                                }
                                if (is_full_cf) {
                                    ApplyBgrLut3(qr.ts, tone_t);
                                } else {
                                    cv::Mat ts_sub = qr.ts(cf_roi_s);
                                    ApplyBgrLut3(ts_sub, tone_t);
                                }
                                apply_tele_lut = true;
                            }
                        }
                        if (apply_tele_lut && !tele_roi.empty()) {
                            ApplyBgrLut3(tele_roi, cf_tele_lut);
                        }
                        if (CAM_SUCCEEDED(BlendCenterFeatheredFusionImpl(
                                canvas, tele_roi, cf_roi, tele_valid_small, peak_w, &qr, canvas,
                                scratch_lock.owns_lock() ? &scratch_cf_half_ : nullptr,
                                scratch_lock.owns_lock() ? &scratch_cf_half_blur_ : nullptr,
                                scratch_lock.owns_lock() ? &scratch_cf_lp_ : nullptr))) {
                            cf_weight_applied = peak_w;
                        }
                    }
                }
            }
        }
    } else if (use_pure_tele) {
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
        t_post.scratch_y_buf = scratch_lock.owns_lock() ? &scratch_y_up_buf_ : nullptr;
        t_post.scratch_uv_buf = scratch_lock.owns_lock() ? &scratch_uv_up_buf_ : nullptr;
        t_post.scratch_blur = p_blur;
        t_post.scratch_roi_sharp_buf = p_roi_sharp_buf;
        t_post.scratch_blur_buf = p_blur_buf;
        t_post.scratch_blur_tmp_buf = p_blur_tmp_buf;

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
                // Smoothly decay any residual Tele gain bridge all the way to 1.0 (native Tele)
                // so Cross-Fade (gt -> 1.0 at alpha -> 1.0) and PURE_TELE are strictly C0-continuous.
                const float decay = static_cast<float>(std::exp(-dt_s / 0.60));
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

        if (high_res_yuv_ok && is_nv12_tele) {
            // High-res (>640w) YUV-domain Pure Tele path: NV12 LSC (~1.5ms) + fused Y/UV tone + 1x NV12->BGR!
            cv::Mat tele_y, tele_uv;
            const bool t_nv21 = (frame.tele.format == domain::PixelFormat::NV21);
            const bool need_lsc = (tele_lsc && tele_lsc->IsActive());
            (void)CropZoomNv12ToPlanes(frame.tele, tele_z, out_width, out_height, tele_y, tele_uv,
                                       0.0f, 0.0f, &t_post,
                                       need_lsc || apply_tele_toe || do_cm_tele,
                                       need_lsc || apply_gain_bridge);
            if (need_lsc) {
                const float inv_z = 1.0f / tele_z;
                const float u0 = 0.5f - 0.5f * inv_z;
                (void)tele_lsc->ApplyNv12PlanesInPlace(
                    tele_y.data, static_cast<int>(tele_y.step),
                    tele_uv.data, static_cast<int>(tele_uv.step),
                    out_width, out_height, t_nv21, u0, u0, inv_z, inv_z, false);
            }
            const double gd[3] = {static_cast<double>(g_eff[0]),
                                  static_cast<double>(g_eff[1]),
                                  static_cast<double>(g_eff[2])};
            uint8_t y_lut_t[256];
            ChromaToneParams chroma_t{};
            bool has_y_t = false;
            BuildStudioYuvLutsFromBgr(apply_tele_toe ? tele_toe_lut : nullptr,
                                      apply_gain_bridge ? gd : nullptr,
                                      nullptr, y_lut_t, chroma_t, has_y_t);
            if (do_cm_tele) {
                const float cur_tele_p05 = ComputeNv12CenterRoiP05WithLut(tele_y, has_y_t ? y_lut_t : nullptr);
                const float live_wide_p05 =
                    has_wide ? ComputeNv12CenterP05Bgr(frame.wide, 33, 67, apply_wide_toe ? wide_toe_lut : nullptr)
                             : -1.0f;
                float target_p05 = -1.0f;
                if (ref_w_p05 >= 0.0f && ref_w_age_s <= 20.0) {
                    if (live_wide_p05 >= 0.0f) {
                        target_p05 = 0.55f * ref_w_p05 + 0.45f * live_wide_p05;
                    } else {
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
                float final_p05_gamma = stored_p05_gamma;
                // Keep closed-loop rendered-crop p05 alignment across handoff..4.0x (matching Wide
                // center FOV); above 4.05x (tiny sub-crop <2% Wide area) hold the converged physical
                // sensor gamma so a shadow-free 8x patch cannot spike gamma to 2.40 and cliff on zoom-out.
                if (z <= 4.05f) {
                    float raw_p05_gamma = stored_p05_gamma;
                    if (target_p05 >= 0.0f && cur_tele_p05 >= 0.0f) {
                        raw_p05_gamma = SolveShadowToeGamma(target_p05, cur_tele_p05, 2.40f);
                    }
                    std::lock_guard<std::mutex> tlock(tone_mtx_);
                    tele_p05_gamma_ = StepSmoothedP05Gamma(tele_p05_gamma_, raw_p05_gamma);
                    final_p05_gamma = tele_p05_gamma_;
                }
                if (final_p05_gamma > 1.015f) {
                    uint8_t p05_lut1d[256];
                    BuildGammaShadowLut1D(p05_lut1d, final_p05_gamma);
                    BuildStudioYuvLutsFromBgr(apply_tele_toe ? tele_toe_lut : nullptr,
                                              apply_gain_bridge ? gd : nullptr,
                                              p05_lut1d, y_lut_t, chroma_t, has_y_t);
                }
            }
            if (!chroma_t.identity) {
                ApplyChromaToneInPlace(tele_y, tele_uv, t_nv21, chroma_t);
            }
            if (has_y_t) {
                ApplyYPlaneLutInPlace(tele_y, y_lut_t);
            }
            Nv12TwoPlaneToBgrFast(tele_y, tele_uv, canvas, t_nv21);
        } else {
            const bool t_sharpened_on_y = CropZoomNv12ToBgr(
                frame.tele, tele_z, out_width, out_height, canvas,
                0.0f, 0.0f, run_cpu_spatial_dn, zdn_start, zdn_str, cur_stress, &t_post);
            if (tele_lsc && tele_lsc->IsActive()) {
                const float inv_z = 1.0f / tele_z;
                const float u0 = 0.5f - 0.5f * inv_z;
                (void)tele_lsc->ApplyBgr(canvas.data, canvas.cols, canvas.rows,
                                         static_cast<int>(canvas.step), u0, u0, inv_z, inv_z);
            }
            if (!t_sharpened_on_y) {
                ApplyNoiseGatedSharpen(canvas, tele_z, 1.05f, 0.20f, 10, p_blur);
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
                const float live_wide_p05 =
                    has_wide ? ComputeNv12CenterP05Bgr(frame.wide, 33, 67, apply_wide_toe ? wide_toe_lut : nullptr)
                             : -1.0f;
                float target_p05 = -1.0f;
                if (ref_w_p05 >= 0.0f && ref_w_age_s <= 20.0) {
                    if (live_wide_p05 >= 0.0f) {
                        target_p05 = 0.55f * ref_w_p05 + 0.45f * live_wide_p05;
                    } else {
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

                float final_p05_gamma = stored_p05_gamma;
                // Keep closed-loop rendered-crop p05 alignment across handoff..4.0x (matching Wide
                // center FOV); above 4.05x (tiny sub-crop <2% Wide area) hold the converged physical
                // sensor gamma so a shadow-free 8x patch cannot spike gamma to 2.40 and cliff on zoom-out.
                if (z <= 4.05f) {
                    float raw_p05_gamma = stored_p05_gamma;
                    if (target_p05 >= 0.0f && cur_tele_p05 >= 0.0f) {
                        raw_p05_gamma = SolveShadowToeGamma(target_p05, cur_tele_p05, 2.40f);
                    }
                    std::lock_guard<std::mutex> tlock(tone_mtx_);
                    tele_p05_gamma_ = StepSmoothedP05Gamma(tele_p05_gamma_, raw_p05_gamma);
                    final_p05_gamma = tele_p05_gamma_;
                }
                if (final_p05_gamma > 1.015f) {
                    uint8_t p05_lut1d[256];
                    BuildGammaShadowLut1D(p05_lut1d, final_p05_gamma);
                    ColorShadingCorrector::ApplyShadowToeBgr(
                        canvas.data, canvas.cols, canvas.rows, static_cast<int>(canvas.step), p05_lut1d);
                }
            }
        }
    } else if (high_res_yuv_ok && is_nv12_wide && is_nv12_tele) {
        // High-res (>640w) YUV-domain Cross-Fade Zone:
        // Wide & Tele stay planar NV12 through zoom/warp, Tele NV12 LSC (~1.5ms), tone+p05+AntiGhost
        // fusion (~0.85ms), and ONE SINGLE NEON NV12->BGR conversion (1280x720 XF: 24.5ms -> ~9.5ms!).
        if (scratch_lock.owns_lock()) {
            if (!scratch_wide_view_.empty()) scratch_wide_view_.release();
            if (!scratch_tele_bgr_.empty()) scratch_tele_bgr_.release();
            if (!scratch_tele_view_.empty()) scratch_tele_view_.release();
        }
        cv::Mat wide_y, wide_uv, tele_y, tele_uv;
        const bool w_nv21 = (frame.wide.format == domain::PixelFormat::NV21);
        const bool t_nv21 = (frame.tele.format == domain::PixelFormat::NV21);

        YuvZoomPostOp xf_w_post{};
        xf_w_post.sharpen = (alpha < 0.55f);
        xf_w_post.sharpen_min_zoom = 1.50f;
        xf_w_post.sharpen_max_amt = 0.20f;
        xf_w_post.sharpen_coring = 9;
        xf_w_post.prefer_linear = true;
        xf_w_post.scratch_y_buf = scratch_lock.owns_lock() ? &scratch_y_up_buf_ : nullptr;
        xf_w_post.scratch_uv_buf = scratch_lock.owns_lock() ? &scratch_uv_up_buf_ : nullptr;
        xf_w_post.scratch_blur = p_blur;
        xf_w_post.scratch_roi_sharp_buf = p_roi_sharp_buf;
        xf_w_post.scratch_blur_buf = p_blur_buf;
        xf_w_post.scratch_blur_tmp_buf = p_blur_tmp_buf;
        (void)CropZoomNv12ToPlanes(frame.wide, z, out_width, out_height, wide_y, wide_uv,
                                   static_cast<float>(pan_wx), static_cast<float>(pan_wy),
                                   &xf_w_post, true, true);

        const int sw = (out_width >= 1280) ? 80 : std::min(160, std::max(32, out_width / 4));
        const int sh = (out_height >= 720) ? 45 : std::min(90, std::max(18, out_height / 4));
        cv::Mat tele_valid_small;
        float lsc_u0 = 0.0f, lsc_v0 = 0.0f, lsc_uw = 1.0f, lsc_vh = 1.0f;

        if (al.valid) {
            const double w_crop_w = static_cast<double>(frame.wide.width) / static_cast<double>(z);
            const double w_crop_h = static_cast<double>(frame.wide.height) / static_cast<double>(z);
            const double x0 = std::max(0.0, std::min(static_cast<double>(frame.wide.width) - w_crop_w,
                                                     (static_cast<double>(frame.wide.width) - w_crop_w) * 0.5 + pan_wx));
            const double y0 = std::max(0.0, std::min(static_cast<double>(frame.wide.height) - w_crop_h,
                                                     (static_cast<double>(frame.wide.height) - w_crop_h) * 0.5 + pan_wy));
            const double sx = w_crop_w / static_cast<double>(out_width);
            const double sy = w_crop_h / static_cast<double>(out_height);

            cv::Mat M_align(2, 3, CV_64F);
            M_align.at<double>(0, 0) = static_cast<double>(al.affine_w2t[0]) * sx;
            M_align.at<double>(0, 1) = static_cast<double>(al.affine_w2t[1]) * sy;
            M_align.at<double>(0, 2) = static_cast<double>(al.affine_w2t[0]) * x0 +
                                       static_cast<double>(al.affine_w2t[1]) * y0 +
                                       static_cast<double>(al.affine_w2t[2]);
            M_align.at<double>(1, 0) = static_cast<double>(al.affine_w2t[3]) * sx;
            M_align.at<double>(1, 1) = static_cast<double>(al.affine_w2t[4]) * sy;
            M_align.at<double>(1, 2) = static_cast<double>(al.affine_w2t[3]) * x0 +
                                       static_cast<double>(al.affine_w2t[4]) * y0 +
                                       static_cast<double>(al.affine_w2t[5]);

            const double tele_z = std::max(1.0, static_cast<double>(z) / static_cast<double>(s));
            const double t_cw = static_cast<double>(frame.tele.width) / tele_z;
            const double t_ch = static_cast<double>(frame.tele.height) / tele_z;
            cv::Mat M_pure(2, 3, CV_64F);
            M_pure.at<double>(0, 0) = t_cw / static_cast<double>(out_width);
            M_pure.at<double>(0, 1) = 0.0;
            M_pure.at<double>(0, 2) = (static_cast<double>(frame.tele.width) - t_cw) * 0.5;
            M_pure.at<double>(1, 0) = 0.0;
            M_pure.at<double>(1, 1) = t_ch / static_cast<double>(out_height);
            M_pure.at<double>(1, 2) = (static_cast<double>(frame.tele.height) - t_ch) * 0.5;

            const double w_pure = static_cast<double>(alpha) * static_cast<double>(alpha);
            cv::Mat M_full = M_align * (1.0 - w_pure) + M_pure * w_pure;

            if (scratch_lock.owns_lock()) {
                tele_y = MakeReusableU8Plane(scratch_tele_y_buf_, out_height, out_width);
                tele_uv = MakeReusableUvPlane(scratch_tele_uv_buf_, out_height / 2, out_width / 2);
            }
            (void)FastWarpAffineNv12Planes(frame.tele, M_full, cv::Size(out_width, out_height),
                                           tele_y, tele_uv, true);
            if (alpha < 0.65f) {
                FastBlurY3x3(tele_y, tele_y, p_blur, p_blur_tmp_buf);
            }
            ComputeMappedTeleLscUvBounds(M_full, cv::Size(out_width, out_height),
                                         frame.tele.width, frame.tele.height,
                                         lsc_u0, lsc_v0, lsc_uw, lsc_vh);

            auto corner_inside = [&](double u, double v) {
                const double tx = M_full.at<double>(0, 0) * u + M_full.at<double>(0, 1) * v + M_full.at<double>(0, 2);
                const double ty = M_full.at<double>(1, 0) * u + M_full.at<double>(1, 1) * v + M_full.at<double>(1, 2);
                return tx >= 0.0 && tx <= static_cast<double>(frame.tele.width - 1) &&
                       ty >= 0.0 && ty <= static_cast<double>(frame.tele.height - 1);
            };
            const bool full_coverage =
                corner_inside(0.0, 0.0) &&
                corner_inside(static_cast<double>(out_width - 1), 0.0) &&
                corner_inside(0.0, static_cast<double>(out_height - 1)) &&
                corner_inside(static_cast<double>(out_width - 1), static_cast<double>(out_height - 1));
            if (!full_coverage) {
                (void)BuildTeleValidMaskAndBbox(M_full, frame.tele.width, frame.tele.height,
                                                out_width, out_height, sw, sh,
                                                tele_valid_small, nullptr);
            }
        } else {
            const float tele_z = std::max(1.0f, z / s);
            YuvZoomPostOp xf_t_post{};
            xf_t_post.prefer_linear = true;
            if (alpha < 0.65f) {
                const double sig = 1.1 * static_cast<double>(1.0f - alpha);
                if (sig >= 0.45) xf_t_post.blur_sigma = sig;
            }
            xf_t_post.scratch_y_buf = scratch_lock.owns_lock() ? &scratch_tele_y_buf_ : nullptr;
            xf_t_post.scratch_uv_buf = scratch_lock.owns_lock() ? &scratch_tele_uv_buf_ : nullptr;
            xf_t_post.scratch_blur = p_blur;
            xf_t_post.scratch_roi_sharp_buf = p_roi_sharp_buf;
            xf_t_post.scratch_blur_buf = p_blur_buf;
            xf_t_post.scratch_blur_tmp_buf = p_blur_tmp_buf;
            (void)CropZoomNv12ToPlanes(frame.tele, tele_z, out_width, out_height, tele_y, tele_uv,
                                       0.0f, 0.0f, &xf_t_post,
                                       tele_lsc && tele_lsc->IsActive(),
                                       tele_lsc && tele_lsc->IsActive());
            const float inv_z = 1.0f / tele_z;
            lsc_u0 = 0.5f - 0.5f * inv_z;
            lsc_v0 = lsc_u0;
            lsc_uw = inv_z;
            lsc_vh = inv_z;
        }

        if (tele_lsc && tele_lsc->IsActive()) {
            (void)tele_lsc->ApplyNv12PlanesInPlace(
                tele_y.data, static_cast<int>(tele_y.step),
                tele_uv.data, static_cast<int>(tele_uv.step),
                out_width, out_height, t_nv21, lsc_u0, lsc_v0, lsc_uw, lsc_vh, false);
        }

        const bool do_cm = color_match_.load(std::memory_order_relaxed);
        const bool do_ag = anti_ghost_.load(std::memory_order_relaxed);
        QuarterResPair qr{};
        if (do_cm || do_ag) {
            DownsampleNv12ToBgrFast(wide_y, wide_uv, w_nv21, qr.ws, sw, sh);
            DownsampleNv12ToBgrFast(tele_y, tele_uv, t_nv21, qr.ts, sw, sh);
            if (apply_wide_toe) {
                ColorShadingCorrector::ApplyShadowToeBgr(
                    qr.ws.data, qr.ws.cols, qr.ws.rows, static_cast<int>(qr.ws.step), wide_toe_lut);
            }
            if (apply_tele_toe) {
                ColorShadingCorrector::ApplyShadowToeBgr(
                    qr.ts.data, qr.ts.cols, qr.ts.rows, static_cast<int>(qr.ts.step), tele_toe_lut);
            }
            cv::Mat mask;
            if (!tele_valid_small.empty() && tele_valid_small.size() == cv::Size(sw, sh)) {
                mask = tele_valid_small;
            }
            qr.mw = cv::mean(qr.ws, mask);
            qr.mt = cv::mean(qr.ts, mask);
            qr.valid = true;
        }

        double gw[3] = {1.0, 1.0, 1.0};
        double gt[3] = {1.0, 1.0, 1.0};
        bool apply_tw = false, apply_tt = false;
        uint8_t y_lut_w[256];
        uint8_t y_lut_t[256];
        ChromaToneParams chroma_w{};
        ChromaToneParams chroma_t{};
        bool has_yw = false, has_yt = false;
        uint8_t p05_lut1d[256];
        bool has_p05 = false;

        if (do_cm && qr.valid) {
            uint8_t tone_w[3][256];
            uint8_t tone_t[3][256];
            const double da = static_cast<double>(std::max(0.0f, std::min(1.0f, alpha)));
            for (int c = 0; c < 3; ++c) {
                const double tgt_c = (1.0 - da) * qr.mw[c] + da * qr.mt[c];
                if (qr.mw[c] >= 12.0 && tgt_c >= 12.0) {
                    gw[c] = std::max(0.75, std::min(1.32, tgt_c / qr.mw[c]));
                }
                if (qr.mt[c] >= 12.0 && tgt_c >= 12.0) {
                    gt[c] = std::max(0.75, std::min(1.32, tgt_c / qr.mt[c]));
                }
                if (std::fabs(gw[c] - 1.0) >= 0.012) apply_tw = true;
                if (std::fabs(gt[c] - 1.0) >= 0.012) apply_tt = true;
                for (int v = 0; v < 256; ++v) {
                    const int ow = static_cast<int>(std::lround(static_cast<double>(v) * gw[c]));
                    const int ot = static_cast<int>(std::lround(static_cast<double>(v) * gt[c]));
                    tone_w[c][v] = static_cast<uint8_t>(std::max(0, std::min(255, ow)));
                    tone_t[c][v] = static_cast<uint8_t>(std::max(0, std::min(255, ot)));
                }
            }
            if (qr.mw[0] > 15.0 && qr.mw[1] > 15.0 && qr.mw[2] > 15.0 &&
                qr.mt[0] > 15.0 && qr.mt[1] > 15.0 && qr.mt[2] > 15.0) {
                // Track the actually rendered Tele tone gain gt[c] (converges to 1.0 as alpha -> 1.0)
                // instead of raw mw/mt so entering PURE_TELE has zero brightness step.
                std::lock_guard<std::mutex> tlock(tone_mtx_);
                for (int c = 0; c < 3; ++c) {
                    tele_tone_gain_[c] = static_cast<float>(std::max(0.80, std::min(1.25, gt[c])));
                }
                tele_tone_ts_us_ = SteadyNowUs();
            }
            if (apply_tw) {
                for (int c = 0; c < 3; ++c) qr.mw[c] = std::min(255.0, qr.mw[c] * gw[c]);
                ApplyBgrLut3(qr.ws, tone_w);
            }
            if (apply_tt) {
                for (int c = 0; c < 3; ++c) qr.mt[c] = std::min(255.0, qr.mt[c] * gt[c]);
                ApplyBgrLut3(qr.ts, tone_t);
            }
        }

        BuildStudioYuvLutsFromBgr(apply_wide_toe ? wide_toe_lut : nullptr,
                                  apply_tw ? gw : nullptr, nullptr, y_lut_w, chroma_w, has_yw);
        BuildStudioYuvLutsFromBgr(apply_tele_toe ? tele_toe_lut : nullptr,
                                  apply_tt ? gt : nullptr, nullptr, y_lut_t, chroma_t, has_yt);

        if (do_cm && qr.valid) {
            const float w_p05_full = ComputeNv12CenterRoiP05WithLut(wide_y, has_yw ? y_lut_w : nullptr);
            const float t_p05_post = ComputeNv12CenterRoiP05WithLut(tele_y, has_yt ? y_lut_t : nullptr);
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
                float applied_p05_gamma = 1.0f;
                {
                    std::lock_guard<std::mutex> tlock(tone_mtx_);
                    tele_p05_gamma_ = StepSmoothedP05Gamma(tele_p05_gamma_, xf_p05_gamma);
                    applied_p05_gamma = tele_p05_gamma_;
                }
                if (applied_p05_gamma > 1.015f) {
                    BuildGammaShadowLut1D(p05_lut1d, applied_p05_gamma);
                    has_p05 = true;
                    BuildStudioYuvLutsFromBgr(apply_tele_toe ? tele_toe_lut : nullptr,
                                              apply_tt ? gt : nullptr, p05_lut1d, y_lut_t, chroma_t, has_yt);
                    if (!qr.ts.empty()) {
                        ColorShadingCorrector::ApplyShadowToeBgr(
                            qr.ts.data, qr.ts.cols, qr.ts.rows,
                            static_cast<int>(qr.ts.step), p05_lut1d);
                    }
                }
            }
        }
        (void)has_p05;

        cv::Mat alpha_small_u8;
        if (do_ag && qr.valid) {
            CAM_TRACE_SCOPE(TRACE_MASK_ZOOM, "SAT::AntiGhostBlend");
            ComputeAntiGhostAlphaSmall(qr, tele_valid_small, alpha, alpha_small_u8, &ghost_ratio);
            last_ghost_ratio_.store(ghost_ratio, std::memory_order_relaxed);
            CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_GhostRatio_Pct10",
                              static_cast<int64_t>(ghost_ratio * 1000.0f));
            UMD_LOG_VERBOSE(UMD_LOG_ZOOM,
                            "SAT Anti-Ghost blend (YUV): z=%.2fx a=%.2f ghostPct=%.1f%%",
                            static_cast<double>(z), static_cast<double>(alpha),
                            static_cast<double>(ghost_ratio * 100.0f));
        } else {
            last_ghost_ratio_.store(0.0f, std::memory_order_relaxed);
        }

        const uint8_t a_u8 = static_cast<uint8_t>(
            std::max(0, std::min(255, static_cast<int>(std::lround(alpha * 255.0f)))));
        BlendNv12PlanesWithLutsAndAlpha(
            wide_y, wide_uv, w_nv21, tele_y, tele_uv, t_nv21,
            (do_ag && !alpha_small_u8.empty()) ? &alpha_small_u8 : nullptr, a_u8,
            has_yw ? y_lut_w : nullptr, chroma_w,
            has_yt ? y_lut_t : nullptr, chroma_t,
            wide_y, wide_uv);
        Nv12TwoPlaneToBgrFast(wide_y, wide_uv, canvas, false);
    } else {
        // Transition Cross-Fade Zone (z >= 1.02*s): Wide & Tele are already centered on Tele's
        // optical center and overlap 100% full-frame (zero missing-border blurry seam!).
        cv::Mat local_wide_view, local_tele_bgr, local_tele_view, tele_y, tele_uv;
        cv::Mat& wide_view = scratch_lock.owns_lock() ? scratch_wide_view_ : local_wide_view;
        cv::Mat& tele_bgr = scratch_lock.owns_lock() ? scratch_tele_bgr_ : local_tele_bgr;
        cv::Mat& tele_view = scratch_lock.owns_lock() ? scratch_tele_view_ : local_tele_view;

        YuvZoomPostOp xf_w_post{};
        xf_w_post.sharpen = (alpha < 0.55f);
        xf_w_post.sharpen_min_zoom = 1.50f;
        xf_w_post.sharpen_max_amt = 0.20f;
        xf_w_post.sharpen_coring = 9;
        xf_w_post.prefer_linear = true;
        xf_w_post.scratch_y_buf = scratch_lock.owns_lock() ? &scratch_y_up_buf_ : nullptr;
        xf_w_post.scratch_uv_buf = scratch_lock.owns_lock() ? &scratch_uv_up_buf_ : nullptr;
        xf_w_post.scratch_blur = p_blur;
        xf_w_post.scratch_roi_sharp_buf = p_roi_sharp_buf;
        xf_w_post.scratch_blur_buf = p_blur_buf;
        xf_w_post.scratch_blur_tmp_buf = p_blur_tmp_buf;
        if (!CropZoomNv12ToBgr(frame.wide, z, out_width, out_height, wide_view,
                               static_cast<float>(pan_wx), static_cast<float>(pan_wy),
                               run_cpu_spatial_dn, zdn_start, zdn_str, cur_stress, &xf_w_post) &&
            alpha < 0.55f) {
            ApplyNoiseGatedSharpen(wide_view, z, 1.50f, 0.20f, 9, p_blur);
        }

        cv::Mat tele_valid_small;
        // Cap discrepancy/anti-ghost grid to <=80x45 for >=1280w (4x faster Sobel/morph/float,
        // exact 16x smooth radial+parallax feather mask!) and <=160x90 for smaller canvases.
        const int sw = (out_width >= 1280) ? 80 : std::min(160, std::max(32, out_width / 4));
        const int sh = (out_height >= 720) ? 45 : std::min(90, std::max(18, out_height / 4));

        bool tele_clarity_blurred = false;
        if (al.valid) {
            const bool is_nv12_tele =
                (frame.tele.format == domain::PixelFormat::NV12 ||
                 frame.tele.format == domain::PixelFormat::NV21) &&
                (out_width % 2 == 0) && (out_height % 2 == 0);

            // Map output canvas (u, v) -> panned Wide crop (xw, yw) -> Tele (xt, yt) via A_w2t
            const double w_crop_w = static_cast<double>(frame.wide.width) / static_cast<double>(z);
            const double w_crop_h = static_cast<double>(frame.wide.height) / static_cast<double>(z);
            const double x0 = std::max(0.0, std::min(static_cast<double>(frame.wide.width) - w_crop_w,
                                                     (static_cast<double>(frame.wide.width) - w_crop_w) * 0.5 + pan_wx));
            const double y0 = std::max(0.0, std::min(static_cast<double>(frame.wide.height) - w_crop_h,
                                                     (static_cast<double>(frame.wide.height) - w_crop_h) * 0.5 + pan_wy));
            const double sx = w_crop_w / static_cast<double>(out_width);
            const double sy = w_crop_h / static_cast<double>(out_height);

            // Composite M_out2tele = A_w2t * [sx, 0, x0; 0, sy, y0; 0, 0, 1],
            // smoothly decaying residual roll rotation (rot_deg -> 0) as alpha -> 1.0!
            cv::Mat M_align(2, 3, CV_64F);
            M_align.at<double>(0, 0) = static_cast<double>(al.affine_w2t[0]) * sx;
            M_align.at<double>(0, 1) = static_cast<double>(al.affine_w2t[1]) * sy;
            M_align.at<double>(0, 2) = static_cast<double>(al.affine_w2t[0]) * x0 +
                                       static_cast<double>(al.affine_w2t[1]) * y0 +
                                       static_cast<double>(al.affine_w2t[2]);
            M_align.at<double>(1, 0) = static_cast<double>(al.affine_w2t[3]) * sx;
            M_align.at<double>(1, 1) = static_cast<double>(al.affine_w2t[4]) * sy;
            M_align.at<double>(1, 2) = static_cast<double>(al.affine_w2t[3]) * x0 +
                                       static_cast<double>(al.affine_w2t[4]) * y0 +
                                       static_cast<double>(al.affine_w2t[5]);

            const double tele_z = std::max(1.0, static_cast<double>(z) / static_cast<double>(s));
            const double t_cw = static_cast<double>(frame.tele.width) / tele_z;
            const double t_ch = static_cast<double>(frame.tele.height) / tele_z;
            cv::Mat M_pure(2, 3, CV_64F);
            M_pure.at<double>(0, 0) = t_cw / static_cast<double>(out_width);
            M_pure.at<double>(0, 1) = 0.0;
            M_pure.at<double>(0, 2) = (static_cast<double>(frame.tele.width) - t_cw) * 0.5;
            M_pure.at<double>(1, 0) = 0.0;
            M_pure.at<double>(1, 1) = t_ch / static_cast<double>(out_height);
            M_pure.at<double>(1, 2) = (static_cast<double>(frame.tele.height) - t_ch) * 0.5;

            const double w_pure = static_cast<double>(alpha) * static_cast<double>(alpha);
            cv::Mat M_full = M_align * (1.0 - w_pure) + M_pure * w_pure;

            if (is_nv12_tele && out_width > 640) {
                // Direct NV12 planar affine warp + 1-ch Y clarity blur + NEON NV12->BGR + ROI LSC:
                // eliminates 1280x720 Nv12ToBgr + 3-ch BGR warp + 3-ch GaussianBlur (~11ms saved!)
                if (scratch_lock.owns_lock()) {
                    tele_y = MakeReusableU8Plane(scratch_tele_y_buf_, out_height, out_width);
                    tele_uv = MakeReusableUvPlane(scratch_tele_uv_buf_, out_height / 2, out_width / 2);
                }
                (void)FastWarpAffineNv12Planes(frame.tele, M_full, cv::Size(out_width, out_height),
                                               tele_y, tele_uv);
                if (alpha < 0.65f) {
                    FastBlurY3x3(tele_y, tele_y, p_blur, p_blur_tmp_buf);
                }
                tele_clarity_blurred = true;
                Nv12TwoPlaneToBgrFast(tele_y, tele_uv, tele_view,
                                      frame.tele.format == domain::PixelFormat::NV21);
                if (tele_lsc && tele_lsc->IsActive() && !tele_view.empty()) {
                    float u0 = 0.0f, v0 = 0.0f, uw = 1.0f, vh = 1.0f;
                    ComputeMappedTeleLscUvBounds(M_full, cv::Size(out_width, out_height),
                                                 frame.tele.width, frame.tele.height,
                                                 u0, v0, uw, vh);
                    (void)tele_lsc->ApplyBgr(tele_view.data, tele_view.cols, tele_view.rows,
                                             static_cast<int>(tele_view.step), u0, v0, uw, vh);
                }
            } else {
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
                    Nv12TwoPlaneToBgrFast(ty_s, tuv_s, tele_bgr,
                                          frame.tele.format == domain::PixelFormat::NV21);
                    tele_scale_inv = 0.5;
                } else {
                    Nv12ToBgrZeroCopy(frame.tele, tele_bgr);
                }
                if (tele_lsc && tele_lsc->IsActive() && !tele_bgr.empty()) {
                    (void)tele_lsc->ApplyBgr(tele_bgr.data, tele_bgr.cols, tele_bgr.rows,
                                             static_cast<int>(tele_bgr.step));
                }
                cv::Mat M_scaled = M_full * tele_scale_inv;
                FastWarpAffineBgr(tele_bgr, tele_view, M_scaled, cv::Size(out_width, out_height));
            }

            // Fast corner coverage check: when all 4 output corners map strictly inside frame.tele
            // (always true for z >= 1.02*s!), skip valid mask rasterization!
            auto corner_inside = [&](double u, double v) {
                const double tx = M_full.at<double>(0, 0) * u + M_full.at<double>(0, 1) * v + M_full.at<double>(0, 2);
                const double ty = M_full.at<double>(1, 0) * u + M_full.at<double>(1, 1) * v + M_full.at<double>(1, 2);
                return tx >= 0.0 && tx <= static_cast<double>(frame.tele.width - 1) &&
                       ty >= 0.0 && ty <= static_cast<double>(frame.tele.height - 1);
            };
            const bool full_coverage =
                corner_inside(0.0, 0.0) &&
                corner_inside(static_cast<double>(out_width - 1), 0.0) &&
                corner_inside(0.0, static_cast<double>(out_height - 1)) &&
                corner_inside(static_cast<double>(out_width - 1), static_cast<double>(out_height - 1));
            if (!full_coverage) {
                (void)BuildTeleValidMaskAndBbox(M_full, frame.tele.width, frame.tele.height,
                                                out_width, out_height, sw, sh,
                                                tele_valid_small, nullptr);
            }
        } else {
            const float tele_z = std::max(1.0f, z / s);
            YuvZoomPostOp xf_t_post{};
            xf_t_post.prefer_linear = true;
            if (alpha < 0.65f) {
                const double sig = 1.1 * static_cast<double>(1.0f - alpha);
                if (sig >= 0.20) xf_t_post.blur_sigma = sig;
            }
            xf_t_post.scratch_y_buf = scratch_lock.owns_lock() ? &scratch_y_up_buf_ : nullptr;
            xf_t_post.scratch_uv_buf = scratch_lock.owns_lock() ? &scratch_uv_up_buf_ : nullptr;
            xf_t_post.scratch_blur = p_blur;
            xf_t_post.scratch_roi_sharp_buf = p_roi_sharp_buf;
            xf_t_post.scratch_blur_buf = p_blur_buf;
            xf_t_post.scratch_blur_tmp_buf = p_blur_tmp_buf;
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
        if (!tele_clarity_blurred && alpha < 0.65f && !tele_view.empty()) {
            const double sig = 1.1 * static_cast<double>(1.0f - alpha);
            if (sig >= 0.45) {
                cv::GaussianBlur(tele_view, tele_view, cv::Size(3, 3), sig);
            }
        }

        // Compose ALL 1D/3D LUTs (wide_toe + tone_w; tele_toe + tone_t + p05_gamma) on tiny <=160x90
        // thumbnails and fuse them directly into the L1-strip blend pass (eliminates 5 full-res passes!).
        uint8_t final_w_lut[3][256];
        uint8_t final_t_lut[3][256];
        bool has_w_lut = apply_wide_toe;
        bool has_t_lut = apply_tele_toe;
        for (int c = 0; c < 3; ++c) {
            for (int v = 0; v < 256; ++v) {
                final_w_lut[c][v] = apply_wide_toe ? wide_toe_lut[v] : static_cast<uint8_t>(v);
                final_t_lut[c][v] = apply_tele_toe ? tele_toe_lut[v] : static_cast<uint8_t>(v);
            }
        }

        const bool do_cm = color_match_.load(std::memory_order_relaxed);
        const bool do_ag = anti_ghost_.load(std::memory_order_relaxed);
        QuarterResPair qr{};
        if ((do_cm || do_ag) && !wide_view.empty() && !tele_view.empty()) {
            DownsampleBgrFast(wide_view, qr.ws, sw, sh);
            DownsampleBgrFast(tele_view, qr.ts, sw, sh);
            if (apply_wide_toe) {
                ColorShadingCorrector::ApplyShadowToeBgr(
                    qr.ws.data, qr.ws.cols, qr.ws.rows, static_cast<int>(qr.ws.step), wide_toe_lut);
            }
            if (apply_tele_toe) {
                ColorShadingCorrector::ApplyShadowToeBgr(
                    qr.ts.data, qr.ts.cols, qr.ts.rows, static_cast<int>(qr.ts.step), tele_toe_lut);
            }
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
            // Compute bi-directional MatchTransitionTone LUTs and compose into final_w_lut/final_t_lut
            uint8_t tone_w[3][256];
            uint8_t tone_t[3][256];
            double gw[3] = {1.0, 1.0, 1.0};
            double gt[3] = {1.0, 1.0, 1.0};
            bool apply_tw = false, apply_tt = false;
            const double da = static_cast<double>(std::max(0.0f, std::min(1.0f, alpha)));
            for (int c = 0; c < 3; ++c) {
                const double tgt_c = (1.0 - da) * qr.mw[c] + da * qr.mt[c];
                if (qr.mw[c] >= 12.0 && tgt_c >= 12.0) {
                    gw[c] = std::max(0.75, std::min(1.32, tgt_c / qr.mw[c]));
                }
                if (qr.mt[c] >= 12.0 && tgt_c >= 12.0) {
                    gt[c] = std::max(0.75, std::min(1.32, tgt_c / qr.mt[c]));
                }
                if (std::fabs(gw[c] - 1.0) >= 0.012) apply_tw = true;
                if (std::fabs(gt[c] - 1.0) >= 0.012) apply_tt = true;
                for (int v = 0; v < 256; ++v) {
                    const int ow = static_cast<int>(std::lround(static_cast<double>(v) * gw[c]));
                    const int ot = static_cast<int>(std::lround(static_cast<double>(v) * gt[c]));
                    tone_w[c][v] = static_cast<uint8_t>(std::max(0, std::min(255, ow)));
                    tone_t[c][v] = static_cast<uint8_t>(std::max(0, std::min(255, ot)));
                }
            }
            if (qr.mw[0] > 15.0 && qr.mw[1] > 15.0 && qr.mw[2] > 15.0 &&
                qr.mt[0] > 15.0 && qr.mt[1] > 15.0 && qr.mt[2] > 15.0) {
                // Track the actually rendered Tele tone gain gt[c] (converges to 1.0 as alpha -> 1.0)
                // instead of raw mw/mt so entering PURE_TELE has zero brightness step.
                std::lock_guard<std::mutex> tlock(tone_mtx_);
                for (int c = 0; c < 3; ++c) {
                    tele_tone_gain_[c] = static_cast<float>(std::max(0.80, std::min(1.25, gt[c])));
                }
                tele_tone_ts_us_ = SteadyNowUs();
            }
            if (apply_tw) {
                for (int c = 0; c < 3; ++c) {
                    for (int v = 0; v < 256; ++v) final_w_lut[c][v] = tone_w[c][final_w_lut[c][v]];
                    qr.mw[c] = std::min(255.0, qr.mw[c] * gw[c]);
                }
                ApplyBgrLut3(qr.ws, tone_w);
                has_w_lut = true;
            }
            if (apply_tt) {
                for (int c = 0; c < 3; ++c) {
                    for (int v = 0; v < 256; ++v) final_t_lut[c][v] = tone_t[c][final_t_lut[c][v]];
                    qr.mt[c] = std::min(255.0, qr.mt[c] * gt[c]);
                }
                ApplyBgrLut3(qr.ts, tone_t);
                has_t_lut = true;
            }

            // Closed-loop shadow-floor p05 alignment evaluated inline through composed LUTs (0 full-res pass!)
            const float w_p05_full = ComputeCenterRoiLumaP05WithLut(wide_view, has_w_lut ? final_w_lut : nullptr);
            const float t_p05_post = ComputeCenterRoiLumaP05WithLut(tele_view, has_t_lut ? final_t_lut : nullptr);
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
                float applied_p05_gamma = 1.0f;
                {
                    std::lock_guard<std::mutex> tlock(tone_mtx_);
                    tele_p05_gamma_ = StepSmoothedP05Gamma(tele_p05_gamma_, xf_p05_gamma);
                    applied_p05_gamma = tele_p05_gamma_;
                }
                if (applied_p05_gamma > 1.015f) {
                    uint8_t p05_lut1d[256];
                    BuildGammaShadowLut1D(p05_lut1d, applied_p05_gamma);
                    for (int c = 0; c < 3; ++c) {
                        for (int v = 0; v < 256; ++v) final_t_lut[c][v] = p05_lut1d[final_t_lut[c][v]];
                    }
                    has_t_lut = true;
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
                                               alpha, qr.valid ? &qr : nullptr, canvas, &ghost_ratio,
                                               has_w_lut ? final_w_lut : nullptr,
                                               has_t_lut ? final_t_lut : nullptr);
            last_ghost_ratio_.store(ghost_ratio, std::memory_order_relaxed);
            CAM_TRACE_COUNTER(TRACE_MASK_ZOOM, "SAT_GhostRatio_Pct10",
                              static_cast<int64_t>(ghost_ratio * 1000.0f));
            UMD_LOG_VERBOSE(UMD_LOG_ZOOM,
                            "SAT Anti-Ghost blend: z=%.2fx a=%.2f ghostPct=%.1f%%",
                            static_cast<double>(z), static_cast<double>(alpha),
                            static_cast<double>(ghost_ratio * 100.0f));
        } else {
            const uint8_t a_u8 = static_cast<uint8_t>(std::max(0, std::min(255, static_cast<int>(std::lround(alpha * 255.0f)))));
            BlendWithFusedLutsAndAlpha(wide_view, tele_view, nullptr, a_u8,
                                       has_w_lut ? final_w_lut : nullptr,
                                       has_t_lut ? final_t_lut : nullptr,
                                       canvas);
            last_ghost_ratio_.store(0.0f, std::memory_order_relaxed);
        }
    }

    if (post_hook && alpha < 0.5f) {
        post_hook(canvas.data, canvas.cols, canvas.rows, static_cast<int>(canvas.step));
    }

    // Motion-Adaptive Temporal Noise Reduction on zoomed canvas (z >= 1.35x, <0.35ms, <0.7MB):
    // Kills static pixel shimmer/dancing while snapping moving/panning/zooming pixels to 100% cur.
    const int active_cam_id = (alpha <= 0.001f) ? 0 : (use_pure_tele ? 1 : 2);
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
    } else if (!IsZoomActivelyChanging()) {
        // Reclaim memory cleanly once idle at 1.0x (skip munmap/re-mmap churn mid-rapid-drag!)
        if (!tnr_prev_bgr_.empty()) {
            tnr_prev_bgr_.release();
        }
        if (!scratch_blur_.empty()) {
            scratch_blur_.release();
        }
        if (!scratch_tele_view_.empty()) {
            scratch_tele_view_.release();
        }
        if (!scratch_cf_half_.empty()) {
            scratch_cf_half_.release();
        }
        if (!scratch_cf_half_blur_.empty()) {
            scratch_cf_half_blur_.release();
        }
        if (!scratch_cf_lp_.empty()) {
            scratch_cf_lp_.release();
        }
        std::vector<uint8_t>().swap(scratch_y_up_buf_);
        std::vector<uint8_t>().swap(scratch_uv_up_buf_);
        std::vector<uint8_t>().swap(scratch_tele_uv_buf_);
        std::vector<uint8_t>().swap(scratch_roi_sharp_buf_);
        std::vector<uint8_t>().swap(scratch_blur_buf_);
        std::vector<uint8_t>().swap(scratch_blur_tmp_buf_);
        std::vector<uint8_t>().swap(scratch_tele_y_buf_);
        std::vector<uint8_t>().swap(scratch_cf_half_buf_);
        std::vector<uint8_t>().swap(scratch_cf_lp_buf_);
    } else {
        // Brief 1.0x bounce during active drag: invalidate TNR history without munmapping scratch
        tnr_prev_cam_ = active_cam_id;
        tnr_prev_z_ = z;
        tnr_prev_seq_ = active_seq;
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
        (void)ResolveRenderAlpha(z, h_start, h_end, has_wide, has_tele, msrc, false, alpha);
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

    const bool stats_has_wide = (current_power_mode != domain::SensorPowerMode::SINGLE_TELE);
    const bool stats_has_tele = (current_power_mode != domain::SensorPowerMode::SINGLE_WIDE);
    float smooth_a = 0.0f;
    float lin_a = 0.0f;
    bool use_pure_tele = ResolveRenderAlpha(
        st.zoom_ratio, h_start, h_end, stats_has_wide, stats_has_tele, st.main_source, false,
        smooth_a, &lin_a);
    bool forced_fusion_now = false;
    float forced_a = 0.0f;
    if (stats_has_wide && stats_has_tele && st.main_source == domain::MainCameraSource::AUTO_SAT) {
        std::lock_guard<std::mutex> flock(fusion_mtx_);
        if (fusion_.active) {
            forced_fusion_now = true;
            forced_a = fusion_.active_alpha;
        }
    }
    if (forced_fusion_now) {
        use_pure_tele = false;
        st.blend_alpha = forced_a;
    } else {
        st.blend_alpha = use_pure_tele ? 1.0f : lin_a;
    }
    if (st.blend_alpha <= 0.001f) {
        st.active_camera = domain::CameraId::WIDE;
    } else if (use_pure_tele) {
        st.active_camera = domain::CameraId::TELE;
    } else {
        st.active_camera = (st.blend_alpha >= 0.5f) ? domain::CameraId::TELE : domain::CameraId::WIDE;
    }
    return st;
}

}  // namespace cam::application
