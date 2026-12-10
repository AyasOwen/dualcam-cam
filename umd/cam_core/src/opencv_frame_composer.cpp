#include "cam_core/adapters/opencv_frame_composer.hpp"

#include <cstdio>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cam_logger.hpp"

namespace cam::adapters::outbound {

OpenCvFrameComposer::OpenCvFrameComposer(int jpeg_quality)
    : jpeg_quality_(jpeg_quality) {
    // Keep OpenCV single-threaded NEON: avoids waking multi-core worker pools on tiny
    // 640x360 debug tiles and reserves CPU cores for 60fps CAM0/CAM1 and co-resident apps.
    cv::setNumThreads(1);
}

namespace {

void BuildTileInto(const domain::FrameBuffer& frame,
                   const std::string& label,
                   double fps,
                   cv::Mat& dst_tile,
                   const ports::IFrameComposer::BgrTileHook& hook = nullptr) {
    const int target_width = dst_tile.cols;
    const int target_height = dst_tile.rows;

    if (frame.HasValidPixels()) {
        if (frame.format == domain::PixelFormat::NV12) {
            const uint8_t* y_ptr = frame.YPlane();
            const uint8_t* uv_ptr = frame.UvPlane();
            const int y_stride = frame.YStride();
            const int uv_stride = frame.UvStride();

            // Fast NV12-first downscale directly from zero-copy DMA-BUF Y & UV planes!
            // Shrinks 1280x720 -> 640x360 BEFORE cvtColor (4x fewer pixels, zero full-frame copy).
            if ((target_width % 2 == 0) && (target_height % 2 == 0) &&
                (target_width < frame.width || target_height < frame.height)) {
                thread_local std::vector<uint8_t> small_nv12_buf;
                const size_t sy_bytes = static_cast<size_t>(target_width) * static_cast<size_t>(target_height);
                const size_t suv_bytes = sy_bytes / 2U;
                if (small_nv12_buf.size() != sy_bytes + suv_bytes) {
                    small_nv12_buf.resize(sy_bytes + suv_bytes);
                }
                {
                    CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Composer::Nv12Downscale");
                    cv::Mat src_y(frame.height, frame.width, CV_8UC1,
                                  const_cast<uint8_t*>(y_ptr), static_cast<size_t>(y_stride));
                    cv::Mat dst_y(target_height, target_width, CV_8UC1, small_nv12_buf.data());
                    cv::resize(src_y, dst_y, cv::Size(target_width, target_height), 0, 0, cv::INTER_AREA);

                    cv::Mat src_uv(frame.height / 2, frame.width / 2, CV_8UC2,
                                   const_cast<uint8_t*>(uv_ptr), static_cast<size_t>(uv_stride));
                    cv::Mat dst_uv(target_height / 2, target_width / 2, CV_8UC2,
                                   small_nv12_buf.data() + sy_bytes);
                    cv::resize(src_uv, dst_uv, cv::Size(target_width / 2, target_height / 2), 0, 0, cv::INTER_NEAREST);
                }
                {
                    CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Composer::CvtColor");
                    cv::Mat small_nv12(target_height * 3 / 2, target_width, CV_8UC1, small_nv12_buf.data());
                    cv::cvtColor(small_nv12, dst_tile, cv::COLOR_YUV2BGR_NV12);
                }
            } else {
                cv::Mat bgr;
                {
                    CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Composer::CvtColor");
                    if (!frame.IsZeroCopy() && y_stride == frame.width && uv_stride == frame.width) {
                        cv::Mat nv12(frame.height * 3 / 2, frame.width, CV_8UC1,
                                     const_cast<uint8_t*>(y_ptr));
                        cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
                    } else {
                        cv::Mat y_mat(frame.height, frame.width, CV_8UC1,
                                      const_cast<uint8_t*>(y_ptr), static_cast<size_t>(y_stride));
                        cv::Mat uv_mat(frame.height / 2, frame.width / 2, CV_8UC2,
                                       const_cast<uint8_t*>(uv_ptr), static_cast<size_t>(uv_stride));
                        cv::cvtColorTwoPlane(y_mat, uv_mat, bgr, cv::COLOR_YUV2BGR_NV12);
                    }
                }
                if (bgr.cols != target_width || bgr.rows != target_height) {
                    CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Composer::Resize");
                    cv::resize(bgr, dst_tile, cv::Size(target_width, target_height));
                } else {
                    bgr.copyTo(dst_tile);
                }
            }
        } else if (frame.format == domain::PixelFormat::BGRX) {
            cv::Mat bgr;
            {
                CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Composer::CvtColor");
                cv::Mat bgrx(frame.height, frame.width, CV_8UC4,
                             const_cast<uint8_t*>(frame.YPlane()));
                cv::cvtColor(bgrx, bgr, cv::COLOR_BGRA2BGR);
            }
            cv::resize(bgr, dst_tile, cv::Size(target_width, target_height));
        } else {
            cv::Mat bgr(frame.height, frame.width, CV_8UC3,
                        const_cast<uint8_t*>(frame.YPlane()));
            cv::resize(bgr, dst_tile, cv::Size(target_width, target_height));
        }
    } else {
        dst_tile.setTo(cv::Scalar(28, 28, 32));
        cv::putText(dst_tile, "NO SIGNAL / DEGRADED",
                    cv::Point(target_width / 4, target_height / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(70, 90, 240), 2);
    }

    if (hook && frame.HasValidPixels()) {
        hook(dst_tile.data, dst_tile.cols, dst_tile.rows, static_cast<int>(dst_tile.step));
    }

    cv::rectangle(dst_tile, cv::Point(0, 0), cv::Point(target_width, 32),
                  cv::Scalar(16, 18, 22), cv::FILLED);
    char hud[128];
    std::snprintf(hud, sizeof(hud), "%s | %.1f FPS", label.c_str(), fps);
    cv::putText(dst_tile, hud, cv::Point(10, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(80, 240, 140), 1, cv::LINE_AA);
}

}  // namespace

cv::Mat OpenCvFrameComposer::BuildTile(const domain::FrameBuffer& frame,
                                       const std::string& label,
                                       double fps,
                                       int target_width,
                                       int target_height) {
    cv::Mat tile(target_height, target_width, CV_8UC3);
    BuildTileInto(frame, label, fps, tile);
    return tile;
}

CamResult OpenCvFrameComposer::ComposeDualJpeg(const domain::FrameBuffer& wide,
                                               const domain::FrameBuffer& tele,
                                               double wide_fps,
                                               double tele_fps,
                                               int target_width,
                                               int target_height,
                                               std::vector<uint8_t>& out_jpeg) {
    return ComposeDualJpegWithHook(wide, tele, wide_fps, tele_fps,
                                   target_width, target_height, nullptr, out_jpeg);
}

CamResult OpenCvFrameComposer::ComposeDualJpegWithHook(const domain::FrameBuffer& wide,
                                                       const domain::FrameBuffer& tele,
                                                       double wide_fps,
                                                       double tele_fps,
                                                       int target_width,
                                                       int target_height,
                                                       const BgrTileHook& wide_hook,
                                                       std::vector<uint8_t>& out_jpeg,
                                                       const BgrTileHook& tele_hook) {
    // Write left/right tiles directly into a single combined canvas (eliminates hconcat copy)
    thread_local cv::Mat combined;
    if (combined.rows != target_height || combined.cols != target_width * 2 ||
        combined.type() != CV_8UC3) {
        combined.create(target_height, target_width * 2, CV_8UC3);
    }
    cv::Mat left_roi = combined(cv::Rect(0, 0, target_width, target_height));
    cv::Mat right_roi = combined(cv::Rect(target_width, 0, target_width, target_height));

    BuildTileInto(wide, "CAM0: WIDE (120deg)", wide_fps, left_roi, wide_hook);
    BuildTileInto(tele, "CAM1: TELE (77deg+12mm)", tele_fps, right_roi, tele_hook);

    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};
    {
        CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Composer::JpegEncode");
        if (!cv::imencode(".jpg", combined, out_jpeg, params)) {
            return CAM_RESULT_E_FAILED;
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult OpenCvFrameComposer::EncodeSingleJpeg(const domain::FrameBuffer& frame,
                                                const std::string& label,
                                                double fps,
                                                int target_width,
                                                int target_height,
                                                std::vector<uint8_t>& out_jpeg) {
    return EncodeSingleJpegWithHook(frame, label, fps, target_width, target_height,
                                    nullptr, out_jpeg);
}

CamResult OpenCvFrameComposer::EncodeSingleJpegWithHook(const domain::FrameBuffer& frame,
                                                        const std::string& label,
                                                        double fps,
                                                        int target_width,
                                                        int target_height,
                                                        const BgrTileHook& tile_hook,
                                                        std::vector<uint8_t>& out_jpeg) {
    thread_local cv::Mat tile;
    if (tile.rows != target_height || tile.cols != target_width || tile.type() != CV_8UC3) {
        tile.create(target_height, target_width, CV_8UC3);
    }
    BuildTileInto(frame, label, fps, tile, tile_hook);
    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};
    {
        CAM_TRACE_SCOPE(TRACE_MASK_HTTP_IO, "Composer::JpegEncode");
        if (!cv::imencode(".jpg", tile, out_jpeg, params)) {
            return CAM_RESULT_E_FAILED;
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult OpenCvFrameComposer::ComposeNativeDualJpeg(const domain::FrameBuffer& wide,
                                                     const domain::FrameBuffer& tele,
                                                     int jpeg_quality,
                                                     std::vector<uint8_t>& out_jpeg,
                                                     const BgrTileHook& tele_hook) {
    const int nat_w = wide.HasValidPixels() ? wide.width : (tele.HasValidPixels() ? tele.width : 0);
    const int nat_h = wide.HasValidPixels() ? wide.height : (tele.HasValidPixels() ? tele.height : 0);
    if (nat_w <= 0 || nat_h <= 0) {
        return CAM_RESULT_E_NOT_READY;
    }

    auto fill_native = [](const domain::FrameBuffer& frame, cv::Mat& dst) {
        if (!frame.HasValidPixels()) {
            dst.setTo(cv::Scalar(0, 0, 0));
            return;
        }
        cv::Mat bgr;
        if (frame.format == domain::PixelFormat::NV12) {
            const uint8_t* y_ptr = frame.YPlane();
            const uint8_t* uv_ptr = frame.UvPlane();
            const int ys = frame.YStride();
            const int uvs = frame.UvStride();
            if (!frame.IsZeroCopy() && ys == frame.width && uvs == frame.width) {
                cv::Mat nv12(frame.height * 3 / 2, frame.width, CV_8UC1,
                             const_cast<uint8_t*>(y_ptr));
                cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
            } else {
                cv::Mat y_mat(frame.height, frame.width, CV_8UC1,
                              const_cast<uint8_t*>(y_ptr), static_cast<size_t>(ys));
                cv::Mat uv_mat(frame.height / 2, frame.width / 2, CV_8UC2,
                               const_cast<uint8_t*>(uv_ptr), static_cast<size_t>(uvs));
                cv::cvtColorTwoPlane(y_mat, uv_mat, bgr, cv::COLOR_YUV2BGR_NV12);
            }
        } else if (frame.format == domain::PixelFormat::BGRX) {
            cv::Mat bgrx(frame.height, frame.width, CV_8UC4, const_cast<uint8_t*>(frame.YPlane()));
            cv::cvtColor(bgrx, bgr, cv::COLOR_BGRA2BGR);
        } else {
            bgr = cv::Mat(frame.height, frame.width, CV_8UC3, const_cast<uint8_t*>(frame.YPlane()));
        }

        if (bgr.cols == dst.cols && bgr.rows == dst.rows) {
            bgr.copyTo(dst);
        } else {
            cv::resize(bgr, dst, dst.size(), 0, 0, cv::INTER_LINEAR);
        }
    };

    // Local Mat (NOT thread_local) so 2560x720 temporary buffer unmaps immediately after save
    cv::Mat combined(nat_h, nat_w * 2, CV_8UC3);
    cv::Mat left_roi = combined(cv::Rect(0, 0, nat_w, nat_h));
    cv::Mat right_roi = combined(cv::Rect(nat_w, 0, nat_w, nat_h));
    fill_native(wide, left_roi);
    fill_native(tele, right_roi);
    if (tele_hook && tele.HasValidPixels()) {
        tele_hook(right_roi.data, right_roi.cols, right_roi.rows, static_cast<int>(right_roi.step));
    }

    const int q = (jpeg_quality > 0) ? std::max(50, std::min(100, jpeg_quality)) : 95;
    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, q};
    if (!cv::imencode(".jpg", combined, out_jpeg, params)) {
        return CAM_RESULT_E_FAILED;
    }
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::adapters::outbound
