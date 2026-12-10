#pragma once

#include <opencv2/core.hpp>

#include "cam_core/ports/camera_ports.hpp"

namespace cam::adapters::outbound {

class OpenCvFrameComposer final : public ports::IFrameComposer {
public:
    explicit OpenCvFrameComposer(int jpeg_quality = 80);

    CamResult ComposeDualJpeg(const domain::FrameBuffer& wide,
                              const domain::FrameBuffer& tele,
                              double wide_fps,
                              double tele_fps,
                              int target_width,
                              int target_height,
                              std::vector<uint8_t>& out_jpeg) override;

    CamResult EncodeSingleJpeg(const domain::FrameBuffer& frame,
                               const std::string& label,
                               double fps,
                               int target_width,
                               int target_height,
                               std::vector<uint8_t>& out_jpeg) override;

    CamResult ComposeDualJpegWithHook(const domain::FrameBuffer& wide,
                                      const domain::FrameBuffer& tele,
                                      double wide_fps,
                                      double tele_fps,
                                      int target_width,
                                      int target_height,
                                      const BgrTileHook& wide_hook,
                                      std::vector<uint8_t>& out_jpeg,
                                      const BgrTileHook& tele_hook = nullptr) override;

    CamResult EncodeSingleJpegWithHook(const domain::FrameBuffer& frame,
                                       const std::string& label,
                                       double fps,
                                       int target_width,
                                       int target_height,
                                       const BgrTileHook& tile_hook,
                                       std::vector<uint8_t>& out_jpeg) override;

    CamResult ComposeNativeDualJpeg(const domain::FrameBuffer& wide,
                                    const domain::FrameBuffer& tele,
                                    int jpeg_quality,
                                    std::vector<uint8_t>& out_jpeg,
                                    const BgrTileHook& tele_hook = nullptr) override;

private:
    static cv::Mat BuildTile(const domain::FrameBuffer& frame,
                             const std::string& label,
                             double fps,
                             int target_width,
                             int target_height);
    int jpeg_quality_;
};

}  // namespace cam::adapters::outbound
