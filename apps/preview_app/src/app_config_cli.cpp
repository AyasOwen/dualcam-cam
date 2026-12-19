#include "app_config_cli.hpp"

#include <climits>
#include <cstdlib>
#include <sstream>

namespace cam::app {

namespace {

bool ParseStrictInt(const std::string& raw, int& out_val) noexcept {
    if (raw.empty()) return false;
    // Reject leading whitespace or signs other than digits for strict CLI/query parsing
    size_t pos = 0;
    if (raw[0] == '+') pos = 1;
    if (pos >= raw.size()) return false;
    for (size_t i = pos; i < raw.size(); ++i) {
        if (raw[i] < '0' || raw[i] > '9') return false;
    }
    char* end_ptr = nullptr;
    const long v = std::strtol(raw.c_str(), &end_ptr, 10);
    if (end_ptr == raw.c_str() || *end_ptr != '\0' || v < INT_MIN || v > INT_MAX) {
        return false;
    }
    out_val = static_cast<int>(v);
    return true;
}

bool IsValidEvenDimension(int v) noexcept {
    return v >= 64 && v <= 8192 && (v & 1) == 0;
}

}  // namespace

bool IsRuntimeSupportedPixelFormat(domain::PixelFormat fmt) noexcept {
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

bool ParseResolutionWxH(const std::string& raw, int& out_w, int& out_h) noexcept {
    const size_t x_pos = raw.find_first_of("xX");
    if (x_pos == std::string::npos || x_pos == 0 || x_pos + 1 >= raw.size()) {
        return false;
    }
    if (raw.find_first_of("xX", x_pos + 1) != std::string::npos) {
        return false;
    }
    int w = 0;
    int h = 0;
    if (!ParseStrictInt(raw.substr(0, x_pos), w) ||
        !ParseStrictInt(raw.substr(x_pos + 1), h)) {
        return false;
    }
    if (!IsValidEvenDimension(w) || !IsValidEvenDimension(h)) {
        return false;
    }
    out_w = w;
    out_h = h;
    return true;
}

CamResult ParseAppCliArgs(int argc, const char* const* argv,
                          AppCliOptions& out_opts,
                          std::string& out_error) {
    out_opts = AppCliOptions{};
    out_error.clear();

    if (argc < 0 || (argc > 0 && argv == nullptr)) {
        out_error = "invalid argument vector";
        return CAM_RESULT_E_INVALID_PARAM;
    }

    auto require_value = [&](int& idx, const std::string& flag, std::string& out_val) -> bool {
        if (idx + 1 >= argc || argv[idx + 1] == nullptr) {
            out_error = "missing value for " + flag;
            return false;
        }
        out_val = argv[++idx];
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) continue;
        const std::string arg = argv[i];
        std::string val;

        if (arg == "--help" || arg == "-h") {
            out_opts.show_help = true;
            return CAM_RESULT_SUCCESS;
        } else if (arg == "--console-log") {
            out_opts.console_log = true;
        } else if (arg == "--port") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            int p = 0;
            if (!ParseStrictInt(val, p) || p < 1 || p > 65535) {
                out_error = "invalid --port value (expected 1..65535): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.port = static_cast<uint16_t>(p);
        } else if (arg == "--width") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            int w = 0;
            if (!ParseStrictInt(val, w) || !IsValidEvenDimension(w)) {
                out_error = "invalid --width value (expected even integer in 64..8192): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.width = w;
            out_opts.width_set = true;
        } else if (arg == "--height") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            int h = 0;
            if (!ParseStrictInt(val, h) || !IsValidEvenDimension(h)) {
                out_error = "invalid --height value (expected even integer in 64..8192): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.height = h;
            out_opts.height_set = true;
        } else if (arg == "--resolution" || arg == "--res") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            int w = 0;
            int h = 0;
            if (!ParseResolutionWxH(val, w, h)) {
                out_error = "invalid " + arg + " value (expected even <W>x<H> in 64..8192): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.width = w;
            out_opts.height = h;
            out_opts.width_set = true;
            out_opts.height_set = true;
        } else if (arg == "--still-width") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            int sw = 0;
            if (!ParseStrictInt(val, sw) || (sw != 0 && !IsValidEvenDimension(sw))) {
                out_error = "invalid --still-width value (expected 0 or even integer in 64..8192): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.still_width = sw;
        } else if (arg == "--still-height") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            int sh = 0;
            if (!ParseStrictInt(val, sh) || (sh != 0 && !IsValidEvenDimension(sh))) {
                out_error = "invalid --still-height value (expected 0 or even integer in 64..8192): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.still_height = sh;
        } else if (arg == "--fps") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            int fps = 0;
            if (!ParseStrictInt(val, fps) || fps < 1 || fps > 240) {
                out_error = "invalid --fps value (expected integer in 1..240): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.fps = fps;
            out_opts.fps_set = true;
        } else if (arg == "--format" || arg == "--pixel-format") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            domain::PixelFormat pf = domain::PixelFormat::NV12;
            if (!domain::ParsePixelFormatStr(val, pf)) {
                out_error = "invalid " + arg + " value (supported: NV12, NV21, I420, BGRX, RGBA, BGR): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            if (!IsRuntimeSupportedPixelFormat(pf)) {
                out_error = "unsupported pixel format for runtime capture: " +
                            std::string(domain::PixelFormatToStr(pf)) +
                            " (supported: NV12, NV21, I420, BGRX, RGBA, BGR)";
                return CAM_RESULT_E_NOT_SUPPORTED;
            }
            out_opts.pixel_format = pf;
            out_opts.pixel_format_set = true;
        } else if (arg == "--backend") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            if (val != "argus" && val != "gst") {
                out_error = "invalid --backend value (expected argus|gst): " + val;
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.backend = val;
        } else if (arg == "--config") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            if (val.empty()) {
                out_error = "invalid --config path (empty)";
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.config_path = val;
        } else if (arg == "--log-dir") {
            if (!require_value(i, arg, val)) return CAM_RESULT_E_INVALID_PARAM;
            if (val.empty()) {
                out_error = "invalid --log-dir path (empty)";
                return CAM_RESULT_E_INVALID_PARAM;
            }
            out_opts.log_dir = val;
        } else {
            out_error = "unknown option: " + arg;
            return CAM_RESULT_E_INVALID_PARAM;
        }
    }

    return CAM_RESULT_SUCCESS;
}

CamResult ResolveCaptureFormatWithConfig(AppCliOptions& opts,
                                         const domain::OverrideSettings& cfg,
                                         std::string& out_error) {
    out_error.clear();

    if (!opts.width_set && cfg.capture_width > 0) {
        opts.width = cfg.capture_width;
    }
    if (!opts.height_set && cfg.capture_height > 0) {
        opts.height = cfg.capture_height;
    }
    if (!opts.fps_set && cfg.capture_fps > 0) {
        opts.fps = cfg.capture_fps;
    }
    if (!opts.pixel_format_set && cfg.has_pixel_format) {
        opts.pixel_format = cfg.pixel_format;
    }

    if (!IsValidEvenDimension(opts.width) || !IsValidEvenDimension(opts.height)) {
        out_error = "resolved capture resolution must be even in [64..8192]";
        return CAM_RESULT_E_INVALID_PARAM;
    }
    if (opts.fps < 1 || opts.fps > 240) {
        out_error = "resolved capture FPS must be in [1..240]";
        return CAM_RESULT_E_INVALID_PARAM;
    }
    if (!IsRuntimeSupportedPixelFormat(opts.pixel_format)) {
        out_error = std::string("unsupported runtime pixel format: ") +
                    domain::PixelFormatToStr(opts.pixel_format);
        return CAM_RESULT_E_NOT_SUPPORTED;
    }

    return CAM_RESULT_SUCCESS;
}

std::string FormatAppUsage(const char* prog) {
    std::ostringstream oss;
    oss << "Usage: " << (prog ? prog : "camera_preview_app") << " [options]\n"
        << "  --port <N>                  HTTP MJPEG port (default: 8080)\n"
        << "  --width <N>                 Capture width per sensor, even 64..8192 (default: 1280)\n"
        << "  --height <N>                Capture height per sensor, even 64..8192 (default: 720)\n"
        << "  --resolution <WxH>          Capture resolution shorthand, e.g. 1280x720 or 1640x1232\n"
        << "  --still-width <N>           Optional dedicated StillStream width (0 = mode native)\n"
        << "  --still-height <N>          Optional dedicated StillStream height (0 = mode native)\n"
        << "  --fps <N>                   Capture FPS, 1..240 (default: 30)\n"
        << "  --format, --pixel-format <F> Output pixel format: NV12|NV21|I420|BGRX|RGBA|BGR (default: NV12)\n"
        << "  --backend argus|gst         Camera backend (default: argus = native libargus HW SOF)\n"
        << "  --config <path>             Override settings txt\n"
        << "  --log-dir <dir>             Offline log directory (default: /home/aa/Camera/logs)\n"
        << "  --console-log               Also echo UMD logs to stderr (default: file only)\n"
        << "  --help, -h                  Show this help\n";
    return oss.str();
}

}  // namespace cam::app
