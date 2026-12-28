#pragma once

#include <functional>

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

    // Optional sensor mode & active format discovery (default implementations preserve ABI compatibility)
    virtual domain::CameraProfile GetActiveProfile() const {
        domain::CameraProfile empty{};
        empty.width = 0;
        empty.height = 0;
        empty.fps = 0;
        return empty;
    }
    virtual std::vector<domain::SensorModeInfo> GetSupportedModes() const { return {}; }
    virtual std::vector<domain::PixelFormat> GetSupportedPixelFormats() const {
        return {domain::PixelFormat::NV12};
    }
    virtual size_t GetActiveRingCapacity() const { return 0U; }

    // Optional hardware 3A control & capability discovery (sensor-agnostic Hexagonal Port)
    virtual bool Supports3AControl() const { return false; }
    virtual domain::Sensor3ACapability Get3ACapability() const { return {}; }
    virtual CamResult Apply3AControl(const domain::Sensor3AControl& /*ctrl*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    // Pre-seed initial 3A settings applied BEFORE stream repeat() starts (prevents cold boot flash)
    virtual void SetInitial3ASeed(const domain::Sensor3AControl& /*seed*/, bool /*enable*/) {}

    // Optional hardware Auto-AE exposure compensation (EV), AE Lock & Tap-to-AE metering region
    virtual CamResult SetExposureCompensation(float /*ev*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    virtual CamResult SetAeLock(bool /*locked*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    virtual CamResult SetAeRegion(float /*norm_x*/, float /*norm_y*/,
                                  float /*box_size*/, float /*weight*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    virtual CamResult ResetAeRegion() {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }

    // Optional hardware ISP Denoise (FAST / HIGH_QUALITY RAW BNR+3D TNR), Edge-Enhance,
    // RAW Optical Black & DeFog tuning (0% CPU/GPU on Orin ISP5; sensor-agnostic port).
    virtual CamResult SetIspTuning(float /*denoise_strength*/, float /*edge_enhance_strength*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    virtual CamResult SetIspTuning(const domain::SensorIspTuning& tuning) {
        return SetIspTuning(tuning.denoise_strength, tuning.edge_enhance_strength);
    }

    // Optional dedicated Qualcomm-style StillStream AEB burst capture (never stops preview repeat())
    virtual bool SupportsStillStream() const { return false; }
    virtual void SetLazyStillStream(bool /*enable*/) {}
    virtual CamResult CaptureAebBurst(const std::vector<float>& /*ev_offsets*/,
                                      std::vector<domain::FrameBuffer>& /*out_frames*/,
                                      uint32_t /*timeout_ms*/ = 1500) {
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
    virtual CamResult NotifyFrameDrop(uint64_t /*req_id*/, int64_t /*frame_id*/,
                                      const char* /*reason*/) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
};

class IFrameComposer {
public:
    // Pure raw-pixel post-processing hook (keeps cam_core/ports zero-dependency on CHI/OpenCV)
    using BgrTileHook = std::function<void(uint8_t* bgr_data, int width, int height, int stride)>;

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

    virtual CamResult ComposeDualJpegWithHook(const domain::FrameBuffer& wide,
                                              const domain::FrameBuffer& tele,
                                              double wide_fps,
                                              double tele_fps,
                                              int target_width,
                                              int target_height,
                                              const BgrTileHook& /*wide_hook*/,
                                              std::vector<uint8_t>& out_jpeg,
                                              const BgrTileHook& /*tele_hook*/ = nullptr) {
        return ComposeDualJpeg(wide, tele, wide_fps, tele_fps,
                               target_width, target_height, out_jpeg);
    }

    virtual CamResult EncodeSingleJpegWithHook(const domain::FrameBuffer& frame,
                                               const std::string& label,
                                               double fps,
                                               int target_width,
                                               int target_height,
                                               const BgrTileHook& /*tile_hook*/,
                                               std::vector<uint8_t>& out_jpeg) {
        return EncodeSingleJpeg(frame, label, fps, target_width, target_height, out_jpeg);
    }

    // Native full-resolution side-by-side capture JPEG (no preview downscale, no HUD bar)
    virtual CamResult ComposeNativeDualJpeg(const domain::FrameBuffer& wide,
                                            const domain::FrameBuffer& tele,
                                            int jpeg_quality,
                                            std::vector<uint8_t>& out_jpeg,
                                            const BgrTileHook& /*tele_hook*/ = nullptr) {
        const int w = wide.HasValidPixels() ? wide.width : (tele.HasValidPixels() ? tele.width : 1280);
        const int h = wide.HasValidPixels() ? wide.height : (tele.HasValidPixels() ? tele.height : 720);
        (void)jpeg_quality;
        return ComposeDualJpeg(wide, tele, 0.0, 0.0, w, h, out_jpeg);
    }
};

}  // namespace cam::ports
