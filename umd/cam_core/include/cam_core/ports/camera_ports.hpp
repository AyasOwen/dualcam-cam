#pragma once

#include "cam_core/domain/camera_types.hpp"

namespace cam::ports {

class ICameraSource {
public:
    virtual ~ICameraSource() = default;
    virtual CamResult Open(const domain::CameraProfile& profile) = 0;
    virtual CamResult ReadFrame(domain::FrameBuffer& out_frame) = 0;
    virtual CamResult Close() = 0;
    virtual bool IsOpen() const = 0;

    // Optional zero-copy driver DMA-BUF capability (avoids CPU ByteBufferPool allocation)
    virtual bool SupportsZeroCopy() const { return false; }

    // Optional hardware 3A control & capability discovery (sensor-agnostic Hexagonal Port)
    virtual bool Supports3AControl() const { return false; }
    virtual domain::Sensor3ACapability Get3ACapability() const { return {}; }
    virtual CamResult Apply3AControl(const domain::Sensor3AControl& /*ctrl*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    // Pre-seed initial 3A settings applied BEFORE stream repeat() starts (prevents cold boot flash)
    virtual void SetInitial3ASeed(const domain::Sensor3AControl& /*seed*/, bool /*enable*/) {}

    // Optional hardware Auto-AE exposure compensation (EV) & Tap-to-AE metering region
    virtual CamResult SetExposureCompensation(float /*ev*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    virtual CamResult SetAeRegion(float /*norm_x*/, float /*norm_y*/,
                                  float /*box_size*/, float /*weight*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    virtual CamResult ResetAeRegion() {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
};

class IConfigProvider {
public:
    virtual ~IConfigProvider() = default;
    virtual CamResult Load(domain::OverrideSettings& out_settings) = 0;
    virtual std::string GetSourcePath() const = 0;
};

class IKmdControl {
public:
    virtual ~IKmdControl() = default;
    virtual CamResult ApplyMasks(uint32_t kmd_log_mask, uint32_t trace_mask) = 0;
};

class IFrameComposer {
public:
    virtual ~IFrameComposer() = default;
    virtual CamResult ComposeDualJpeg(const domain::FrameBuffer& wide,
                                      const domain::FrameBuffer& tele,
                                      double wide_fps,
                                      double tele_fps,
                                      int target_width,
                                      int target_height,
                                      std::vector<uint8_t>& out_jpeg) = 0;

    virtual CamResult EncodeSingleJpeg(const domain::FrameBuffer& frame,
                                       const std::string& label,
                                       double fps,
                                       int target_width,
                                       int target_height,
                                       std::vector<uint8_t>& out_jpeg) = 0;
};

}  // namespace cam::ports
