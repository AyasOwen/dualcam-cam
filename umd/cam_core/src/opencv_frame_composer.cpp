#include "cam_core/adapters/opencv_frame_composer.hpp"

#include <cstdio>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace cam::adapters::outbound {

OpenCvFrameComposer::OpenCvFrameComposer(int jpeg_quality)
    : jpeg_quality_(jpeg_quality) {}

cv::Mat OpenCvFrameComposer::BuildTile(const domain::FrameBuffer& frame,
                                       const std::string& label,
                                       double fps,
                                       int target_width,
                                       int target_height) {
    cv::Mat tile;
    if (frame.valid && frame.width > 0 && frame.height > 0 &&
        frame.bgr_data.size() >=
            static_cast<size_t>(frame.width * frame.height * frame.channels)) {
        cv::Mat raw(frame.height, frame.width, CV_8UC3,
                    const_cast<uint8_t*>(frame.bgr_data.data()));
        if (frame.width != target_width || frame.height != target_height) {
            cv::resize(raw, tile, cv::Size(target_width, target_height));
        } else {
            tile = raw.clone();
        }
    } else {
        tile = cv::Mat(target_height, target_width, CV_8UC3, cv::Scalar(28, 28, 32));
        cv::putText(tile, "NO SIGNAL / DEGRADED",
                    cv::Point(target_width / 4, target_height / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(70, 90, 240), 2);
    }

    // Translucent-like dark top HUD bar
    cv::rectangle(tile, cv::Point(0, 0), cv::Point(target_width, 32),
                  cv::Scalar(16, 18, 22), cv::FILLED);
    char hud[128];
    std::snprintf(hud, sizeof(hud), "%s | %.1f FPS", label.c_str(), fps);
    cv::putText(tile, hud, cv::Point(10, 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(80, 240, 140), 1, cv::LINE_AA);
    return tile;
}

CamResult OpenCvFrameComposer::ComposeDualJpeg(const domain::FrameBuffer& wide,
                                               const domain::FrameBuffer& tele,
                                               double wide_fps,
                                               double tele_fps,
                                               int target_width,
                                               int target_height,
                                               std::vector<uint8_t>& out_jpeg) {
    cv::Mat left = BuildTile(wide, "CAM0: WIDE (120deg)", wide_fps, target_width, target_height);
    cv::Mat right = BuildTile(tele, "CAM1: TELE (77deg+12mm)", tele_fps, target_width, target_height);

    cv::Mat combined;
    cv::hconcat(left, right, combined);

    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};
    if (!cv::imencode(".jpg", combined, out_jpeg, params)) {
        return CAM_RESULT_E_FAILED;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult OpenCvFrameComposer::EncodeSingleJpeg(const domain::FrameBuffer& frame,
                                                const std::string& label,
                                                double fps,
                                                int target_width,
                                                int target_height,
                                                std::vector<uint8_t>& out_jpeg) {
    cv::Mat tile = BuildTile(frame, label, fps, target_width, target_height);
    const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};
    if (!cv::imencode(".jpg", tile, out_jpeg, params)) {
        return CAM_RESULT_E_FAILED;
    }
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::adapters::outbound
