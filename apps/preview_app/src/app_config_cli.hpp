#pragma once

#include <cstdint>
#include <string>

#include "cam_core/domain/camera_types.hpp"

namespace cam::app {

struct AppCliOptions {
    uint16_t port{8080};
    int width{1280};
    int height{720};
    int still_width{0};
    int still_height{0};
    int fps{30};
    domain::PixelFormat pixel_format{domain::PixelFormat::NV12};
    std::string backend{"argus"};
    std::string config_path{"/home/aa/Camera/config/cam_override_settings.txt"};
    std::string log_dir{"/home/aa/Camera/logs"};
    bool console_log{false};
    bool show_help{false};

    bool width_set{false};
    bool height_set{false};
    bool fps_set{false};
    bool pixel_format_set{false};
};

bool IsRuntimeSupportedPixelFormat(domain::PixelFormat fmt) noexcept;

bool ParseResolutionWxH(const std::string& raw, int& out_w, int& out_h) noexcept;

CamResult ParseAppCliArgs(int argc, const char* const* argv,
                          AppCliOptions& out_opts,
                          std::string& out_error);

CamResult ResolveCaptureFormatWithConfig(AppCliOptions& opts,
                                         const domain::OverrideSettings& cfg,
                                         std::string& out_error);

std::string FormatAppUsage(const char* prog);

}  // namespace cam::app
