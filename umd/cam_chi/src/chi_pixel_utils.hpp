#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "cam_core/domain/camera_types.hpp"

namespace cam::application::detail {

inline bool IsSupportedColorFormat(domain::PixelFormat fmt) noexcept {
    switch (fmt) {
    case domain::PixelFormat::NV12:
    case domain::PixelFormat::NV21:
    case domain::PixelFormat::I420:
    case domain::PixelFormat::BGRX:
    case domain::PixelFormat::RGBA:
    case domain::PixelFormat::BGR:
        return true;
    default:
        return false;
    }
}

inline const char* PixelFormatFileExt(domain::PixelFormat fmt) noexcept {
    switch (fmt) {
    case domain::PixelFormat::NV12:  return ".nv12";
    case domain::PixelFormat::NV21:  return ".nv21";
    case domain::PixelFormat::I420:  return ".i420";
    case domain::PixelFormat::BGRX:  return ".bgrx";
    case domain::PixelFormat::RGBA:  return ".rgba";
    case domain::PixelFormat::BGR:   return ".bgr";
    case domain::PixelFormat::RAW10: return ".raw10";
    default:                         return ".raw";
    }
}

inline int ClampByte(int v) noexcept {
    return (v < 0) ? 0 : ((v > 255) ? 255 : v);
}

// Integer BT.601 studio-range RGB -> YCbCr (exact inverse of OpenCV COLOR_YUV2BGR_NV12)
inline void RgbToYuvStudio(int r, int g, int b, int& out_y, int& out_cb, int& out_cr) noexcept {
    out_y = ClampByte(16 + ((66 * r + 129 * g + 25 * b + 128) >> 8));
    out_cb = ClampByte(128 + ((-38 * r - 74 * g + 112 * b + 128) >> 8));
    out_cr = ClampByte(128 + ((112 * r - 94 * g - 18 * b + 128) >> 8));
}

// Zero-copy per-pixel (Y, Cb, Cr) sampler across NV12, NV21, I420, BGRX, RGBA, BGR
inline bool SamplePixelYuv(const domain::FrameBuffer& fb, int x, int y,
                           int& out_y, int& out_cb, int& out_cr) noexcept {
    const uint8_t* y_ptr = fb.YPlane();
    if (!y_ptr || x < 0 || y < 0 || x >= fb.width || y >= fb.height) return false;
    const size_t ys = static_cast<size_t>(fb.YStride());
    switch (fb.format) {
    case domain::PixelFormat::NV12: {
        const uint8_t* uv = fb.UvPlane();
        if (!uv) return false;
        const size_t uvs = static_cast<size_t>(fb.UvStride());
        const int uvx = x & ~1;
        out_y = y_ptr[static_cast<size_t>(y) * ys + static_cast<size_t>(x)];
        const uint8_t* row = uv + static_cast<size_t>(y / 2) * uvs;
        out_cb = row[uvx];
        out_cr = row[uvx + 1];
        return true;
    }
    case domain::PixelFormat::NV21: {
        const uint8_t* vu = fb.UvPlane();
        if (!vu) return false;
        const size_t vus = static_cast<size_t>(fb.UvStride());
        const int uvx = x & ~1;
        out_y = y_ptr[static_cast<size_t>(y) * ys + static_cast<size_t>(x)];
        const uint8_t* row = vu + static_cast<size_t>(y / 2) * vus;
        out_cr = row[uvx];
        out_cb = row[uvx + 1];
        return true;
    }
    case domain::PixelFormat::I420: {
        const uint8_t* u = fb.UPlane();
        const uint8_t* v = fb.VPlane();
        if (!u || !v) return false;
        out_y = y_ptr[static_cast<size_t>(y) * ys + static_cast<size_t>(x)];
        out_cb = u[static_cast<size_t>(y / 2) * static_cast<size_t>(fb.UvStride()) + static_cast<size_t>(x / 2)];
        out_cr = v[static_cast<size_t>(y / 2) * static_cast<size_t>(fb.VStride()) + static_cast<size_t>(x / 2)];
        return true;
    }
    case domain::PixelFormat::BGR: {
        const uint8_t* p = y_ptr + static_cast<size_t>(y) * ys + static_cast<size_t>(x) * 3U;
        RgbToYuvStudio(p[2], p[1], p[0], out_y, out_cb, out_cr);
        return true;
    }
    case domain::PixelFormat::BGRX: {
        const uint8_t* p = y_ptr + static_cast<size_t>(y) * ys + static_cast<size_t>(x) * 4U;
        RgbToYuvStudio(p[2], p[1], p[0], out_y, out_cb, out_cr);
        return true;
    }
    case domain::PixelFormat::RGBA: {
        const uint8_t* p = y_ptr + static_cast<size_t>(y) * ys + static_cast<size_t>(x) * 4U;
        RgbToYuvStudio(p[0], p[1], p[2], out_y, out_cb, out_cr);
        return true;
    }
    default:
        return false;
    }
}

inline int SamplePixelLuma(const domain::FrameBuffer& fb, int x, int y) noexcept {
    const uint8_t* y_ptr = fb.YPlane();
    if (!y_ptr || x < 0 || y < 0 || x >= fb.width || y >= fb.height) return 0;
    const size_t ys = static_cast<size_t>(fb.YStride());
    switch (fb.format) {
    case domain::PixelFormat::NV12:
    case domain::PixelFormat::NV21:
    case domain::PixelFormat::I420:
        return y_ptr[static_cast<size_t>(y) * ys + static_cast<size_t>(x)];
    case domain::PixelFormat::BGR: {
        const uint8_t* p = y_ptr + static_cast<size_t>(y) * ys + static_cast<size_t>(x) * 3U;
        return ClampByte(16 + ((66 * p[2] + 129 * p[1] + 25 * p[0] + 128) >> 8));
    }
    case domain::PixelFormat::BGRX: {
        const uint8_t* p = y_ptr + static_cast<size_t>(y) * ys + static_cast<size_t>(x) * 4U;
        return ClampByte(16 + ((66 * p[2] + 129 * p[1] + 25 * p[0] + 128) >> 8));
    }
    case domain::PixelFormat::RGBA: {
        const uint8_t* p = y_ptr + static_cast<size_t>(y) * ys + static_cast<size_t>(x) * 4U;
        return ClampByte(16 + ((66 * p[0] + 129 * p[1] + 25 * p[2] + 128) >> 8));
    }
    default:
        return 0;
    }
}

inline bool FrameToBgrZeroCopy(const domain::FrameBuffer& fb, cv::Mat& out_bgr) {
    if (!fb.HasValidPixels() || !IsSupportedColorFormat(fb.format)) {
        return false;
    }
    const uint8_t* y_ptr = fb.YPlane();
    if (!y_ptr) return false;
    const int ys = fb.YStride();

    switch (fb.format) {
    case domain::PixelFormat::NV12:
    case domain::PixelFormat::NV21: {
        const uint8_t* uv_ptr = fb.UvPlane();
        if (!uv_ptr) return false;
        const int uvs = fb.UvStride();
        const int code = (fb.format == domain::PixelFormat::NV21)
                             ? cv::COLOR_YUV2BGR_NV21
                             : cv::COLOR_YUV2BGR_NV12;
        if (!fb.IsZeroCopy() && ys == fb.width && uvs == fb.width) {
            cv::Mat yuv(fb.height * 3 / 2, fb.width, CV_8UC1, const_cast<uint8_t*>(y_ptr));
            cv::cvtColor(yuv, out_bgr, code);
        } else {
            cv::Mat y_mat(fb.height, fb.width, CV_8UC1,
                          const_cast<uint8_t*>(y_ptr), static_cast<size_t>(ys));
            cv::Mat uv_mat(fb.height / 2, fb.width / 2, CV_8UC2,
                           const_cast<uint8_t*>(uv_ptr), static_cast<size_t>(uvs));
            cv::cvtColorTwoPlane(y_mat, uv_mat, out_bgr, code);
        }
        return !out_bgr.empty();
    }
    case domain::PixelFormat::I420: {
        const uint8_t* u_ptr = fb.UPlane();
        const uint8_t* v_ptr = fb.VPlane();
        if (!u_ptr || !v_ptr) return false;
        const size_t y_bytes = static_cast<size_t>(fb.width) * static_cast<size_t>(fb.height);
        const size_t uv_bytes = y_bytes / 4U;
        std::vector<uint8_t> buf(y_bytes + uv_bytes * 2U);
        cv::Mat(fb.height, fb.width, CV_8UC1, const_cast<uint8_t*>(y_ptr), static_cast<size_t>(ys))
            .copyTo(cv::Mat(fb.height, fb.width, CV_8UC1, buf.data()));
        cv::Mat(fb.height / 2, fb.width / 2, CV_8UC1, const_cast<uint8_t*>(u_ptr),
                static_cast<size_t>(fb.UvStride()))
            .copyTo(cv::Mat(fb.height / 2, fb.width / 2, CV_8UC1, buf.data() + y_bytes));
        cv::Mat(fb.height / 2, fb.width / 2, CV_8UC1, const_cast<uint8_t*>(v_ptr),
                static_cast<size_t>(fb.VStride()))
            .copyTo(cv::Mat(fb.height / 2, fb.width / 2, CV_8UC1, buf.data() + y_bytes + uv_bytes));
        cv::Mat i420(fb.height * 3 / 2, fb.width, CV_8UC1, buf.data());
        cv::cvtColor(i420, out_bgr, cv::COLOR_YUV2BGR_I420);
        return !out_bgr.empty();
    }
    case domain::PixelFormat::BGRX: {
        const size_t step = (ys >= fb.width * 4) ? static_cast<size_t>(ys) : static_cast<size_t>(fb.width) * 4U;
        cv::Mat c4(fb.height, fb.width, CV_8UC4, const_cast<uint8_t*>(y_ptr), step);
        cv::cvtColor(c4, out_bgr, cv::COLOR_BGRA2BGR);
        return !out_bgr.empty();
    }
    case domain::PixelFormat::RGBA: {
        const size_t step = (ys >= fb.width * 4) ? static_cast<size_t>(ys) : static_cast<size_t>(fb.width) * 4U;
        cv::Mat c4(fb.height, fb.width, CV_8UC4, const_cast<uint8_t*>(y_ptr), step);
        cv::cvtColor(c4, out_bgr, cv::COLOR_RGBA2BGR);
        return !out_bgr.empty();
    }
    case domain::PixelFormat::BGR: {
        const size_t step = (ys >= fb.width * 3) ? static_cast<size_t>(ys) : static_cast<size_t>(fb.width) * 3U;
        cv::Mat view(fb.height, fb.width, CV_8UC3, const_cast<uint8_t*>(y_ptr), step);
        view.copyTo(out_bgr);
        return !out_bgr.empty();
    }
    default:
        return false;
    }
}

inline bool FrameToGrayRoiSmall(const domain::FrameBuffer& fb, const cv::Rect& roi,
                                cv::Size out_size, cv::Mat& out_gray) {
    if (!fb.HasValidPixels() || !IsSupportedColorFormat(fb.format) ||
        roi.x < 0 || roi.y < 0 || roi.width <= 0 || roi.height <= 0 ||
        roi.x + roi.width > fb.width || roi.y + roi.height > fb.height) {
        return false;
    }
    const uint8_t* ptr = fb.YPlane();
    if (!ptr) return false;
    const size_t ys = static_cast<size_t>(fb.YStride());
    const int interp = (roi.width < out_size.width) ? cv::INTER_LINEAR : cv::INTER_AREA;

    if (fb.format == domain::PixelFormat::NV12 ||
        fb.format == domain::PixelFormat::NV21 ||
        fb.format == domain::PixelFormat::I420) {
        cv::Mat y_full(fb.height, fb.width, CV_8UC1, const_cast<uint8_t*>(ptr), ys);
        cv::resize(y_full(roi), out_gray, out_size, 0, 0, interp);
        return !out_gray.empty();
    }
    if (fb.format == domain::PixelFormat::BGR) {
        const size_t step = std::max(ys, static_cast<size_t>(fb.width) * 3U);
        cv::Mat full(fb.height, fb.width, CV_8UC3, const_cast<uint8_t*>(ptr), step);
        cv::Mat small_bgr;
        cv::resize(full(roi), small_bgr, out_size, 0, 0, interp);
        cv::cvtColor(small_bgr, out_gray, cv::COLOR_BGR2GRAY);
        return !out_gray.empty();
    }
    const size_t step = std::max(ys, static_cast<size_t>(fb.width) * 4U);
    cv::Mat full(fb.height, fb.width, CV_8UC4, const_cast<uint8_t*>(ptr), step);
    cv::Mat small_c4;
    cv::resize(full(roi), small_c4, out_size, 0, 0, interp);
    cv::cvtColor(small_c4, out_gray,
                 (fb.format == domain::PixelFormat::RGBA) ? cv::COLOR_RGBA2GRAY : cv::COLOR_BGRA2GRAY);
    return !out_gray.empty();
}

// Preserve source aspect ratio strictly inside (max_w x max_h) so 16:9 stays exact 640x360
// and 4:3 (e.g. 1640x1232, 3280x2464) renders cleanly at 480x360 without inflation or stretching.
inline void ComputeAspectFitSize(int src_w, int src_h, int max_w, int max_h,
                                 int& out_w, int& out_h) noexcept {
    if (src_w <= 0 || src_h <= 0 || max_w <= 0 || max_h <= 0) {
        out_w = max_w;
        out_h = max_h;
        return;
    }
    const double src_ar = static_cast<double>(src_w) / static_cast<double>(src_h);
    const double max_ar = static_cast<double>(max_w) / static_cast<double>(max_h);
    if (std::fabs(src_ar - max_ar) <= 0.03) {
        out_w = max_w;
        out_h = max_h;
        return;
    }
    if (src_ar > max_ar) {
        out_w = max_w;
        out_h = static_cast<int>(std::lround(static_cast<double>(max_w) / src_ar));
    } else {
        out_h = max_h;
        out_w = static_cast<int>(std::lround(static_cast<double>(max_h) * src_ar));
    }
    out_w = std::max(64, std::min(max_w, (out_w + 1) & ~1));
    out_h = std::max(64, std::min(max_h, (out_h + 1) & ~1));
}

}  // namespace cam::application::detail
