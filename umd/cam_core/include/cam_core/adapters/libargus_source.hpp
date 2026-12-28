#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "cam_core/ports/camera_ports.hpp"
#include "cam_core/standby_control.hpp"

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
class LibArgusSource final : public ports::ICameraSource, public core::IStandbyControl {
public:
    struct SensorModeCandidate {
        uint32_t width{0};
        uint32_t height{0};
        uint64_t min_frame_duration_ns{0};
        uint64_t max_frame_duration_ns{0};
    };

    // Deterministic aspect-ratio & FPS-aware sensor mode selector (unit-testable)
    static int SelectBestSensorModeIndex(const std::vector<SensorModeCandidate>& modes,
                                         int req_w, int req_h, int req_fps) noexcept;

    // 4GB Orin Nano adaptive NvBuf ring capacity: 6 slots at <=2MP YUV420 (720p/1080p zero regression),
    // adaptively scaled to 3..4 slots for >2MP or 4Bpp (BGRX/RGBA) frames to stay inside RAM budget.
    static size_t ComputeAdaptiveRingCapacity(int width, int height, domain::PixelFormat fmt) noexcept;

    // AArch64 NEON vectorized Pitch-Linear BGRx -> packed 24-bit BGR converter (unit-testable)
    static void PackBgrxToBgr(const uint8_t* src_bgrx,
                              uint32_t width,
                              uint32_t height,
                              uint32_t src_pitch,
                              uint8_t* dst_bgr,
                              uint32_t dst_pitch) noexcept;

    // Release residual CPU heap capacity on a FrameBuffer when switching to zero-copy DMA-BUF
    static void ReleaseFrameCpuData(domain::FrameBuffer& frame) noexcept;

    // Detect abnormal consecutive frame EOF interval gaps (>threshold_us, default 25ms @ 60fps)
    static bool CheckFrameIntervalGapMs(uint64_t prev_eof_us,
                                        uint64_t cur_eof_us,
                                        double& out_dt_ms,
                                        uint64_t threshold_us = 25000ULL) noexcept;

    // Cold-start first-frame acquireFrame timeout (500ms covers IMX219+Argus VI/ISP bring-up
    // ~210-250ms without spurious STATUS_TIMEOUT=6 WARNs) vs 200ms steady-state timeout.
    static uint64_t ComputeAcquireTimeoutNs(uint64_t seq) noexcept;

    // Pre-populate zero-copy NvBufSurface ring slots across warm-up frames 1..ring_capacity so
    // entering DUAL_SYNC never triggers lazy createNvBuffer/NvBufSurfaceMap mm->mmap_lock stalls.
    static bool ShouldPreallocateRingSlot(size_t current_ring_size, size_t ring_capacity) noexcept;

    // Auto-AE 50Hz antibanding policy: at >50fps (frame_dur < 20ms, e.g. 60fps 16.67ms),
    // 50Hz antibanding locks exposure ceiling at 10.00ms, throwing away ~62% photon headroom
    // and causing optically darker Tele sensors to underexpose by 30-41 Y in 3A-Sync OFF.
    static bool ShouldDisable50HzAntibandingForAutoAe(uint64_t frame_dur_ns) noexcept;

    // Safe Auto-AE upper exposure bound within active frame duration (~16.17ms at 60fps).
    static uint64_t ComputeAutoAeMaxExposureNs(uint64_t min_exp_ns,
                                               uint64_t max_exp_ns,
                                               uint64_t frame_dur_ns) noexcept;

    // Clamp pre-seeded 3A exposure/gain/isp_gain to real sensor hardware limits while preserving
    // total exposure product (spills clipped analog gain into exposure headroom & isp_digital_gain).
    static void ClampSeedPreservingExposure(uint64_t seed_exp_ns,
                                            float seed_gain,
                                            float seed_isp_gain,
                                            uint64_t min_exp_ns,
                                            uint64_t max_exp_ns,
                                            float min_gain,
                                            float max_gain,
                                            float min_isp_gain,
                                            float max_isp_gain,
                                            uint64_t& out_exp_ns,
                                            float& out_gain,
                                            float& out_isp_gain) noexcept;

    // Safe AEB bracket exposure/gain allocation: reserves a 1.5ms VTS safety margin below
    // frame_dur_ns so +EV brackets never stretch 60fps frame duration, preferring analog gain
    // headroom before extending exposure or ISP digital gain (preserving 50Hz antibanding grid).
    static void ComputeAebBracketExposure(uint64_t base_exp_ns,
                                          float base_gain,
                                          float base_isp_gain,
                                          float ev_offset,
                                          uint64_t min_exp_ns,
                                          uint64_t max_exp_ns,
                                          uint64_t frame_dur_ns,
                                          float min_gain,
                                          float max_gain,
                                          float min_isp_gain,
                                          float max_isp_gain,
                                          uint64_t& out_exp_ns,
                                          float& out_gain,
                                          float& out_isp_gain) noexcept;

    // Deterministic eligibility check for fast stopRepeat->repeat() Standby resume (unit-testable).
    static bool CanFastResumeFromStandby(bool is_standby,
                                         bool is_open,
                                         bool has_session,
                                         const domain::CameraProfile& cached_profile,
                                         const domain::CameraProfile& req_profile,
                                         domain::PixelFormat req_fmt) noexcept;

    // Prefer Tegra-wide VI5 HW TSC SOF timestamp (Argus::Ext::ISensorTimestampTsc, ns -> us)
    // over legacy Linux-clock-converted getSensorTimestamp(), eliminating 5-10ms scheduling
    // timestamp jitter under 5-core CPU contention while keeping both CSI sensors in one domain.
    static uint64_t SelectPreferredSofTimestampUs(bool supports_tsc,
                                                  uint64_t tsc_sof_ns,
                                                  uint64_t legacy_sensor_ns,
                                                  uint64_t fallback_eof_us,
                                                  bool has_prev_tsc = false,
                                                  uint64_t prev_tsc_sof_us = 0ULL,
                                                  uint64_t frame_dur_ns = 16666667ULL,
                                                  bool* out_used_tsc = nullptr) noexcept;

    LibArgusSource();
    ~LibArgusSource() override;

    // Select output pixel format (NV12 default, NV21, I420, BGRX, RGBA zero-copy VIC; BGR packed)
    CamResult SetOutputFormat(domain::PixelFormat fmt);
    domain::PixelFormat GetOutputFormat() const noexcept;
    int GetEffectiveFps() const noexcept;

    CamResult Open(const domain::CameraProfile& profile) override;
    CamResult ReadFrame(domain::FrameBuffer& out_frame) override;
    CamResult Close() override;
    bool IsOpen() const override;

    // Warm 0fps Standby (stopRepeat without destroying CaptureSession; releases NvBufSlot ring)
    CamResult EnterStandby() override;
    bool IsStandby() const noexcept override;
    size_t GetAllocatedRingSlots() const noexcept override;

    bool SupportsZeroCopy() const override { return true; }
    domain::CameraProfile GetActiveProfile() const override;
    std::vector<domain::SensorModeInfo> GetSupportedModes() const override;
    std::vector<domain::PixelFormat> GetSupportedPixelFormats() const override;
    size_t GetActiveRingCapacity() const override;
    bool Supports3AControl() const override { return true; }
    domain::Sensor3ACapability Get3ACapability() const override;
    CamResult Apply3AControl(const domain::Sensor3AControl& ctrl) override;
    void SetInitial3ASeed(const domain::Sensor3AControl& seed, bool enable) override;
    CamResult SetExposureCompensation(float ev) override;
    CamResult SetAeLock(bool locked) override;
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
