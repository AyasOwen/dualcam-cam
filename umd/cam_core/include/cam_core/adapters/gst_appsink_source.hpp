#pragma once

#include <cstdint>
#include <string>

#include "cam_core/ports/camera_ports.hpp"

namespace cam::adapters::outbound {

/**
 * @brief Native GStreamer 1.20 appsink source reading hardware/Argus PTS
 *        unified onto the monotonic system clock (base_time + GST_BUFFER_PTS).
 *        GStreamer C types are hidden behind opaque pointers to keep headers clean.
 */
class GstAppsinkSource final : public ports::ICameraSource {
public:
    GstAppsinkSource();
    ~GstAppsinkSource() override;

    CamResult SetOutputFormat(domain::PixelFormat fmt);
    domain::PixelFormat GetOutputFormat() const noexcept { return output_format_; }

    CamResult Open(const domain::CameraProfile& profile) override;
    CamResult ReadFrame(domain::FrameBuffer& out_frame) override;
    CamResult Close() override;
    bool IsOpen() const override;

private:
    static std::string BuildPipeline(const domain::CameraProfile& profile,
                                     domain::PixelFormat fmt);

    void* pipeline_{nullptr};
    void* appsink_{nullptr};
    domain::CameraProfile profile_{};
    domain::PixelFormat output_format_{domain::PixelFormat::NV12};
    uint64_t seq_{0};
    bool is_open_{false};
};

}  // namespace cam::adapters::outbound
