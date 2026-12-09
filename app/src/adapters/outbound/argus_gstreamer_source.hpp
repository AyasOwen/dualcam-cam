#pragma once

#include <opencv2/videoio.hpp>

#include "ports/camera_ports.hpp"

namespace cam::adapters::outbound {

class ArgusGStreamerSource final : public ports::ICameraSource {
public:
    ArgusGStreamerSource() = default;
    ~ArgusGStreamerSource() override;

    CamResult Open(const domain::CameraProfile& profile) override;
    CamResult ReadFrame(domain::FrameBuffer& out_frame) override;
    CamResult Close() override;
    bool IsOpen() const override;

private:
    static std::string BuildPipeline(const domain::CameraProfile& profile);

    cv::VideoCapture cap_;
    domain::CameraProfile profile_{};
    uint64_t seq_{0};
};

}  // namespace cam::adapters::outbound
