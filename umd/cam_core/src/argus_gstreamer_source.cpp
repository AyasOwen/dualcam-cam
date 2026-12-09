#include "cam_core/adapters/argus_gstreamer_source.hpp"

#include <chrono>
#include <cstring>
#include <sstream>

#include <opencv2/core.hpp>

#include "cam_logger.hpp"

namespace cam::adapters::outbound {

ArgusGStreamerSource::ArgusGStreamerSource() = default;

ArgusGStreamerSource::~ArgusGStreamerSource() {
    (void)Close();
}

std::string ArgusGStreamerSource::BuildPipeline(const domain::CameraProfile& profile) {
    std::ostringstream oss;
    oss << "nvarguscamerasrc sensor-id=" << profile.sensor_id
        << " ! video/x-raw(memory:NVMM), width=(int)" << profile.width
        << ", height=(int)" << profile.height
        << ", format=(string)NV12, framerate=(fraction)" << profile.fps << "/1"
        << " ! nvvidconv flip-method=0"
        << " ! video/x-raw, width=(int)" << profile.width
        << ", height=(int)" << profile.height << ", format=(string)BGRx"
        << " ! videoconvert"
        << " ! video/x-raw, format=(string)BGR"
        << " ! appsink drop=true max-buffers=1 sync=false";
    return oss.str();
}

CamResult ArgusGStreamerSource::Open(const domain::CameraProfile& profile) {
    profile_ = profile;
    seq_ = 0;
    const std::string pipeline = BuildPipeline(profile);
    UMD_LOG(UMD_LOG_STREAM, "opening GStreamer pipeline [sensor-id=%d]: %s",
            profile.sensor_id, pipeline.c_str());

    if (!cap_.open(pipeline, cv::CAP_GSTREAMER)) {
        return CAM_RESULT_E_IO;
    }
    if (!cap_.isOpened()) {
        return CAM_RESULT_E_NOT_READY;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult ArgusGStreamerSource::ReadFrame(domain::FrameBuffer& out_frame) {
    if (!cap_.isOpened()) {
        return CAM_RESULT_E_NOT_READY;
    }

    cv::Mat bgr;
    if (!cap_.read(bgr) || bgr.empty()) {
        return CAM_RESULT_E_TIMEOUT;
    }

    if (!bgr.isContinuous()) {
        bgr = bgr.clone();
    }

    const size_t bytes = bgr.total() * bgr.elemSize();
    out_frame.camera_id = profile_.id;
    out_frame.format = domain::PixelFormat::BGR;
    out_frame.width = bgr.cols;
    out_frame.height = bgr.rows;
    out_frame.stride = bgr.cols * bgr.channels();
    out_frame.channels = bgr.channels();
    out_frame.seq = ++seq_;
    out_frame.hw_pts_us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    out_frame.capture_ts_us = out_frame.hw_pts_us;
    out_frame.data.resize(bytes);
    std::memcpy(out_frame.data.data(), bgr.data, bytes);
    out_frame.valid = true;
    return CAM_RESULT_SUCCESS;
}

CamResult ArgusGStreamerSource::Close() {
    if (cap_.isOpened()) {
        cap_.release();
    }
    return CAM_RESULT_SUCCESS;
}

bool ArgusGStreamerSource::IsOpen() const {
    return cap_.isOpened();
}

}  // namespace cam::adapters::outbound
