#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cam_logmask.h"
#include "cam_result.h"

namespace cam::domain {

enum class CameraId : int {
    WIDE = 0,  // CAM0: IMX219 120deg Wide (CSI-A)
    TELE = 1,  // CAM1: IMX219 77deg + 12mm M12 F1.4 Tele (CSI-C)
};

enum class PreviewMode : int {
    DUAL_SIDE_BY_SIDE = 0,
    WIDE_ONLY         = 1,
    TELE_ONLY         = 2,
};

struct CameraProfile {
    CameraId id{CameraId::WIDE};
    int sensor_id{0};
    int width{1280};
    int height{720};
    int fps{30};
    std::string label;
};

struct OverrideSettings {
    uint32_t kmd_log_mask{KMD_LOG_DEFAULT};
    uint32_t umd_log_mask{UMD_LOG_DEFAULT};
    uint32_t trace_mask{TRACE_MASK_DEFAULT};
};

struct FrameBuffer {
    CameraId camera_id{CameraId::WIDE};
    int width{0};
    int height{0};
    int channels{3};
    uint64_t seq{0};
    uint64_t timestamp_us{0};
    bool valid{false};
    std::vector<uint8_t> bgr_data;
};

struct EncodedImage {
    std::vector<uint8_t> jpeg_bytes;
    uint64_t timestamp_us{0};
    bool degraded{false};
};

}  // namespace cam::domain
