#pragma once

#include <memory>

#include "cam_core/ports/camera_ports.hpp"

namespace cam::adapters::outbound {

/**
 * @brief Native Jetson libargus + NvBufSurface camera adapter (pure NV12, zero GStreamer).
 *
 * Delivers:
 *  - True hardware MIPI CSI SOF timestamp (`ICaptureMetadata::getSensorTimestamp()`)
 *  - Exact Rolling Shutter readout time (`getFrameReadoutTime()`) for Phase 3 RSC/EIS
 *  - Per-frame 3A metadata (exposure, analog/digital gain, scene lux) for 3A Sync & scene gating
 *  - Pitch-linear NV12 Y/UV extraction via NvBufSurface (EGL_NO_DISPLAY headless)
 */
class LibArgusSource final : public ports::ICameraSource {
public:
    LibArgusSource();
    ~LibArgusSource() override;

    CamResult Open(const domain::CameraProfile& profile) override;
    CamResult ReadFrame(domain::FrameBuffer& out_frame) override;
    CamResult Close() override;
    bool IsOpen() const override;

    bool SupportsZeroCopy() const override { return true; }
    bool Supports3AControl() const override { return true; }
    domain::Sensor3ACapability Get3ACapability() const override;
    CamResult Apply3AControl(const domain::Sensor3AControl& ctrl) override;
    void SetInitial3ASeed(const domain::Sensor3AControl& seed, bool enable) override;
    CamResult SetExposureCompensation(float ev) override;
    CamResult SetAeRegion(float norm_x, float norm_y, float box_size, float weight) override;
    CamResult ResetAeRegion() override;
    CamResult SetIspTuning(float denoise_strength, float edge_enhance_strength) override;
    CamResult SetIspTuning(const domain::SensorIspTuning& tuning) override;
    bool SupportsStillStream() const override;
    void SetLazyStillStream(bool enable) override;
    CamResult CaptureAebBurst(const std::vector<float>& ev_offsets,
                              std::vector<domain::FrameBuffer>& out_frames,
                              uint32_t timeout_ms = 1500) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cam::adapters::outbound
