#include "cam_core/adapters/libargus_source.hpp"
#include "cam_core/bufq_diag.hpp"
#include "cam_core/thread_affinity.hpp"

#include <Argus/Argus.h>
#include <Argus/Ext/DeFog.h>
#include <Argus/Ext/SensorTimestampTsc.h>
#include <EGLStream/ArgusCaptureMetadata.h>
#include <EGLStream/EGLStream.h>
#include <EGLStream/NV/ImageNativeBuffer.h>
#include <nvbufsurface.h>
#include <malloc.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#include "cam_logger.hpp"

namespace cam::adapters::outbound {

namespace {

uint64_t SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

// Process-wide singleton Argus CameraProvider shared by CAM0 (Wide) & CAM1 (Tele)
std::mutex g_provider_mtx;
Argus::CameraProvider* g_camera_provider = nullptr;

Argus::ICameraProvider* GetSharedCameraProvider() {
    std::lock_guard<std::mutex> lock(g_provider_mtx);
    if (!g_camera_provider) {
        g_camera_provider = Argus::CameraProvider::create();
    }
    return Argus::interface_cast<Argus::ICameraProvider>(g_camera_provider);
}

}  // namespace

struct NvBufSlot {
    int dmabuf_fd{-1};
    NvBufSurface* surf{nullptr};
    bool mapped{false};
    const uint8_t* y_ptr{nullptr};
    const uint8_t* uv_ptr{nullptr};
    const uint8_t* v_ptr{nullptr};
    uint32_t y_pitch{0};
    uint32_t uv_pitch{0};
    uint32_t v_pitch{0};

    ~NvBufSlot() {
        if (surf) {
            if (mapped) {
                (void)NvBufSurfaceUnMap(surf, 0, -1);
                mapped = false;
            }
            (void)NvBufSurfaceDestroy(surf);
            surf = nullptr;
            dmabuf_fd = -1;
        }
    }
};

struct LibArgusSource::Impl {
    static constexpr size_t kNvBufRingSize = 8;  // 8-slot zero-copy ring (2 ZSL + 2 PreviewQ + 1 Render + 2 VideoQ/Writer + 1 in-flight = 0 overflow!)

    domain::CameraProfile profile{};
    domain::PixelFormat output_format{domain::PixelFormat::NV12};
    bool format_override_set{false};
    int effective_fps{0};
    size_t active_ring_capacity{kNvBufRingSize};
    std::vector<domain::SensorModeInfo> supported_modes;
    mutable std::mutex still_mtx;  // Guards still_output_stream / still_frame_consumer lifecycle (always ordered BEFORE ctrl_mtx)
    mutable std::mutex ctrl_mtx;
    mutable std::mutex meta_mtx;
    Argus::UniqueObj<Argus::CaptureSession> capture_session;
    Argus::UniqueObj<Argus::OutputStream> output_stream;
    Argus::UniqueObj<EGLStream::FrameConsumer> frame_consumer;
    Argus::UniqueObj<Argus::OutputStream> still_output_stream;
    Argus::UniqueObj<EGLStream::FrameConsumer> still_frame_consumer;
    Argus::UniqueObj<Argus::Request> request;
    Argus::SensorMode* active_sensor_mode{nullptr};
    bool lazy_still_stream{true};
    uint64_t last_frame_eof_us{0};
    Argus::Range<uint64_t> exp_range{100000ULL, 16666667ULL};
    Argus::Range<float> gain_range{1.0f, 16.0f};
    Argus::Range<float> isp_gain_range{1.0f, 8.0f};
    uint64_t frame_dur_ns{16666667ULL};
    uint32_t sensor_mode_w{1280};
    uint32_t sensor_mode_h{720};
    uint32_t still_w{1280};
    uint32_t still_h{720};
    uint32_t min_ae_region_w{64};
    uint32_t min_ae_region_h{64};
    uint32_t max_ae_regions{1};
    std::vector<Argus::AcRegion> default_ae_regions;
    bool has_custom_ae_region{false};
    bool has_ev_comp{false};
    float last_ev_comp{0.0f};
    bool has_ae_lock{false};
    bool last_ae_lock{false};
    float denoise_strength{0.65f};
    float edge_enhance_strength{0.20f};
    domain::SensorIspTuning isp_tuning{};
    bool has_isp_tuning{false};
    bool supports_hw_defog{false};
    bool supports_hw_tsc{false};
    bool has_tsc_sof{false};
    uint64_t last_tsc_sof_us{0};
    bool has_native_optical_black{false};
    float native_optical_black[4]{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t raw_bit_depth{10};
    bool has_initial_seed{false};
    domain::Sensor3AControl initial_seed{};
    domain::FrameMetadata last_meta{};
    bool has_last_meta{false};
    std::vector<float> ccm_scratch;
    float cached_ccm[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    bool has_cached_ccm{false};

    // Zero-copy Pitch-Linear NvBufSurface hardware ring pool (shared via ref-counted FrameBuffer::native_owner)
    std::vector<std::shared_ptr<NvBufSlot>> ring_pool;
    size_t ring_cursor{0};
    std::atomic<size_t> allocated_ring_slots{0};
    std::unique_ptr<core::BufferPoolDiagTracker> ring_diag;
    // Session-persistent 3-slot StillStream DMA-BUF ring (guarded by still_mtx): eliminates
    // per-AEB createNvBuffer/NvBufSurfaceMap/UnMap/Destroy mmap_lock & nvmap-bz/kcompactd0 churn!
    static constexpr size_t kStillRingSize = 3;
    std::vector<std::shared_ptr<NvBufSlot>> still_ring_pool;
    uint32_t still_ring_w{0};
    uint32_t still_ring_h{0};
    uint64_t seq{0};
    std::atomic<bool> is_open{false};
    std::atomic<bool> is_standby{false};
    uint64_t acquire_err_count{0};

    // Per-stage microsecond accumulators for UMD_LOG_PERF breakdown
    uint64_t perf_frames{0};
    uint64_t sum_meta_us{0};
    uint64_t sum_copy_nvbuf_us{0};
    uint64_t sum_sync_cpu_us{0};
    uint64_t ring_busy_allocs{0};

    void ReleaseBuffers() {
        std::vector<std::shared_ptr<NvBufSlot>>().swap(ring_pool);
        ring_cursor = 0;
        allocated_ring_slots.store(0U, std::memory_order_relaxed);
        std::vector<std::shared_ptr<NvBufSlot>>().swap(still_ring_pool);
        still_ring_w = 0;
        still_ring_h = 0;
    }

    void ApplyIspTuningToRequestLocked(Argus::IRequest* iRequest,
                                       Argus::ISourceSettings* iSrcSettings) {
        if (!iRequest) return;
        domain::SensorIspTuning init_t{};
        if (has_isp_tuning) {
            init_t = isp_tuning;
        } else {
            init_t.denoise_mode = domain::IspDenoiseMode::FAST;
            init_t.denoise_strength = denoise_strength;
            init_t.edge_enhance_strength = edge_enhance_strength;
        }
        auto* iDenoise = Argus::interface_cast<Argus::IDenoiseSettings>(request);
        if (iDenoise) {
            Argus::DenoiseMode dm = Argus::DENOISE_MODE_OFF;
            if (init_t.denoise_strength > 0.001f && init_t.denoise_mode != domain::IspDenoiseMode::OFF) {
                dm = (init_t.denoise_mode == domain::IspDenoiseMode::HIGH_QUALITY ||
                      init_t.denoise_mode == domain::IspDenoiseMode::AUTO)
                         ? Argus::DENOISE_MODE_HIGH_QUALITY
                         : Argus::DENOISE_MODE_FAST;
            }
            (void)iDenoise->setDenoiseMode(dm);
            (void)iDenoise->setDenoiseStrength(init_t.denoise_strength);
        }
        auto* iEdge = Argus::interface_cast<Argus::IEdgeEnhanceSettings>(request);
        if (iEdge) {
            (void)iEdge->setEdgeEnhanceMode(
                init_t.edge_enhance_strength > 0.001f ? Argus::EDGE_ENHANCE_MODE_FAST
                                                      : Argus::EDGE_ENHANCE_MODE_OFF);
            (void)iEdge->setEdgeEnhanceStrength(init_t.edge_enhance_strength);
        }
        if (iSrcSettings) {
            if (init_t.optical_black_enable &&
                has_native_optical_black && init_t.optical_black_delta > 1e-4f) {
                auto clamp_ob = [](float v) { return (v < 0.0f) ? 0.0f : ((v > 0.25f) ? 0.25f : v); };
                (void)iSrcSettings->setOpticalBlack(Argus::BayerTuple<float>(
                    clamp_ob(native_optical_black[0] + init_t.optical_black_delta),
                    clamp_ob(native_optical_black[1] + init_t.optical_black_delta),
                    clamp_ob(native_optical_black[2] + init_t.optical_black_delta),
                    clamp_ob(native_optical_black[3] + init_t.optical_black_delta)));
                (void)iSrcSettings->setOpticalBlackEnable(true);
            } else {
                (void)iSrcSettings->setOpticalBlackEnable(false);
            }
        }
        if (supports_hw_defog) {
            auto* iDefog = Argus::interface_cast<Argus::Ext::IDeFogSettings>(request);
            if (iDefog) {
                if (init_t.defog_enable && init_t.defog_amount > 0.005f) {
                    iDefog->setDeFogEnable(true);
                    (void)iDefog->setDeFogAmount(init_t.defog_amount);
                    (void)iDefog->setDeFogQuality(0.5f);
                } else {
                    iDefog->setDeFogEnable(false);
                }
            }
        }
    }

    void ApplyInitialSeedToRequestLocked(Argus::IRequest* iRequest,
                                         Argus::ISourceSettings* iSrcSettings,
                                         bool is_standby_resume) {
        if (!iRequest) return;
        auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(
            iRequest->getAutoControlSettings());
        if (has_initial_seed) {
            const auto& seed = initial_seed;
            if (iSrcSettings && iAuto && seed.manual_ae) {
                const uint64_t max_exp = ComputeAutoAeMaxExposureNs(
                    exp_range.min(), exp_range.max(), frame_dur_ns);
                uint64_t exp = seed.exposure_ns;
                float gain = seed.analog_gain;
                float isp_g = seed.isp_digital_gain;
                ClampSeedPreservingExposure(
                    seed.exposure_ns, seed.analog_gain, seed.isp_digital_gain,
                    exp_range.min(), max_exp,
                    gain_range.min(), gain_range.max(),
                    isp_gain_range.min(), isp_gain_range.max(),
                    exp, gain, isp_g);
                (void)iAuto->setAeAntibandingMode(Argus::AE_ANTIBANDING_MODE_OFF);
                (void)iSrcSettings->setExposureTimeRange(Argus::Range<uint64_t>(exp, exp));
                (void)iSrcSettings->setGainRange(Argus::Range<float>(gain, gain));
                (void)iAuto->setIspDigitalGainRange(Argus::Range<float>(isp_g, isp_g));
                (void)iAuto->setAeLock(false);
                UMD_LOG(UMD_LOG_3A_SYNC,
                        "LibArgus sensor-id=%d pre-seeded initial 3A before repeat() (%s): exp=%.2fms gain=%.2fx isp=%.2fx awb=(%.2f,%.2f)",
                        profile.sensor_id, is_standby_resume ? "standby-resume" : "cold-open",
                        static_cast<double>(exp) / 1e6,
                        static_cast<double>(gain), static_cast<double>(isp_g),
                        static_cast<double>(seed.awb_gains[0]), static_cast<double>(seed.awb_gains[3]));
            }
            if (iAuto && seed.manual_awb) {
                auto clamp_wb = [](float v) { return (v < 0.5f) ? 0.5f : ((v > 8.0f) ? 8.0f : v); };
                (void)iAuto->setAwbLock(false);
                (void)iAuto->setAwbMode(Argus::AWB_MODE_MANUAL);
                (void)iAuto->setWbGains(Argus::BayerTuple<float>(
                    clamp_wb(seed.awb_gains[0]), clamp_wb(seed.awb_gains[1]),
                    clamp_wb(seed.awb_gains[2]), clamp_wb(seed.awb_gains[3])));
                if (seed.apply_ccm) {
                    std::vector<float> ccm_vec(seed.ccm, seed.ccm + 9);
                    (void)iAuto->setColorCorrectionMatrixEnable(true);
                    (void)iAuto->setColorCorrectionMatrix(ccm_vec);
                } else {
                    (void)iAuto->setColorCorrectionMatrixEnable(false);
                }
            }
        } else if (is_standby_resume) {
            // Standby resume without a Shadow 3A seed: restore clean Auto-AE/Auto-AWB bounds
            // so a previously manual-locked session never wakes stuck on stale manual limits.
            if (iAuto) {
                const auto auto_ab = ShouldDisable50HzAntibandingForAutoAe(frame_dur_ns)
                                         ? Argus::AE_ANTIBANDING_MODE_OFF
                                         : Argus::AE_ANTIBANDING_MODE_50HZ;
                (void)iAuto->setAeAntibandingMode(auto_ab);
                (void)iAuto->setIspDigitalGainRange(isp_gain_range);
                (void)iAuto->setAeLock(false);
                (void)iAuto->setAwbLock(false);
                (void)iAuto->setColorCorrectionMatrixEnable(false);
                (void)iAuto->setAwbMode(Argus::AWB_MODE_AUTO);
            }
            if (iSrcSettings) {
                const uint64_t auto_max_exp = ComputeAutoAeMaxExposureNs(
                    exp_range.min(), exp_range.max(), frame_dur_ns);
                (void)iSrcSettings->setExposureTimeRange(
                    Argus::Range<uint64_t>(exp_range.min(), auto_max_exp));
                (void)iSrcSettings->setGainRange(gain_range);
            }
        }
    }

    void CloseAllLocked() {
        is_open.store(false, std::memory_order_release);
        is_standby.store(false, std::memory_order_release);
        last_frame_eof_us = 0ULL;
        supports_hw_tsc = false;
        has_tsc_sof = false;
        last_tsc_sof_us = 0ULL;
        if (capture_session) {
            auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(capture_session);
            if (iSession) {
                iSession->stopRepeat();
                (void)iSession->waitForIdle(2000000000ULL);
            }
        }
        if (still_output_stream) {
            auto* iStillEgl = Argus::interface_cast<Argus::IEGLOutputStream>(still_output_stream);
            if (iStillEgl) iStillEgl->disconnect();
        }
        if (output_stream) {
            auto* iEgl = Argus::interface_cast<Argus::IEGLOutputStream>(output_stream);
            if (iEgl) iEgl->disconnect();
        }
        ReleaseBuffers();
        std::vector<float>().swap(ccm_scratch);
        request.reset();
        still_frame_consumer.reset();
        still_output_stream.reset();
        frame_consumer.reset();
        output_stream.reset();
        capture_session.reset();
        active_sensor_mode = nullptr;
    }

    void CloseAll() {
        std::lock_guard<std::mutex> still_lock(still_mtx);
        std::lock_guard<std::mutex> lock(ctrl_mtx);
        CloseAllLocked();
    }
};

int LibArgusSource::SelectBestSensorModeIndex(const std::vector<SensorModeCandidate>& modes,
                                              int req_w, int req_h, int req_fps) noexcept {
    if (modes.empty() || req_w <= 0 || req_h <= 0) {
        return -1;
    }
    const uint64_t target_dur_ns =
        req_fps > 0 ? (1000000000ULL / static_cast<uint64_t>(req_fps)) : 33333333ULL;
    const double req_ar = static_cast<double>(req_w) / static_cast<double>(req_h);

    int best_idx = -1;
    int best_tier = 99;
    double best_ar_diff = 1e9;
    uint64_t best_area = UINT64_MAX;
    uint64_t best_min_dur = UINT64_MAX;

    for (size_t i = 0; i < modes.size(); ++i) {
        const auto& m = modes[i];
        if (m.width == 0U || m.height == 0U) continue;
        const bool exact_res = (static_cast<int>(m.width) == req_w && static_cast<int>(m.height) == req_h);
        const bool covers = (static_cast<int>(m.width) >= req_w && static_cast<int>(m.height) >= req_h);
        const bool meets_fps = (m.min_frame_duration_ns == 0ULL ||
                                m.min_frame_duration_ns <= target_dur_ns + 500000ULL);
        int tier = 4;
        if (exact_res && meets_fps) {
            tier = 0;
        } else if (exact_res) {
            tier = 1;
        } else if (covers && meets_fps) {
            tier = 2;
        } else if (covers) {
            tier = 3;
        }

        const double mode_ar = static_cast<double>(m.width) / static_cast<double>(m.height);
        const double ar_diff = std::fabs(mode_ar - req_ar);
        const uint64_t area = static_cast<uint64_t>(m.width) * static_cast<uint64_t>(m.height);
        const uint64_t min_dur = m.min_frame_duration_ns;

        bool better = false;
        if (best_idx < 0 || tier < best_tier) {
            better = true;
        } else if (tier == best_tier) {
            if (tier == 0 || tier == 1) {
                better = (min_dur < best_min_dur);
            } else if (tier == 2) {
                // Prefer matching aspect ratio (e.g. 4:3 -> 1640x1232 instead of 16:9 1280x720),
                // then smallest covering sensor area to minimize bandwidth & RAM.
                if (std::fabs(ar_diff - best_ar_diff) > 0.02) {
                    better = (ar_diff < best_ar_diff);
                } else if (area != best_area) {
                    better = (area < best_area);
                } else {
                    better = (min_dur < best_min_dur);
                }
            } else if (tier == 3) {
                if (std::fabs(ar_diff - best_ar_diff) > 0.05) {
                    better = (ar_diff < best_ar_diff);
                } else if (min_dur != best_min_dur) {
                    better = (min_dur < best_min_dur);
                } else {
                    better = (area < best_area);
                }
            } else {
                if (area != best_area) {
                    better = (area > best_area);
                } else {
                    better = (ar_diff < best_ar_diff);
                }
            }
        }
        if (better) {
            best_idx = static_cast<int>(i);
            best_tier = tier;
            best_ar_diff = ar_diff;
            best_area = area;
            best_min_dur = min_dur;
        }
    }
    return best_idx;
}

size_t LibArgusSource::ComputeAdaptiveRingCapacity(int width, int height,
                                                   domain::PixelFormat fmt) noexcept {
    if (width <= 0 || height <= 0) {
        return Impl::kNvBufRingSize;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const bool is_4bpp = (fmt == domain::PixelFormat::BGRX || fmt == domain::PixelFormat::RGBA);
    const bool is_3bpp = (fmt == domain::PixelFormat::BGR);
    // Keep exact kNvBufRingSize=8 for <=2.1MP YUV420 (720p, 1640x1232, 1080p) to absorb concurrent
    // LocalPreview + ZSL + VideoRecorder consumers with 0 NvBufSlot overflow stalls!
    if (pixels <= 2100000ULL && !is_4bpp && !is_3bpp) {
        return Impl::kNvBufRingSize;
    }
    const size_t frame_bytes = is_4bpp
        ? static_cast<size_t>(pixels * 4ULL)
        : (is_3bpp ? static_cast<size_t>(pixels * 3ULL)
                   : static_cast<size_t>((pixels * 3ULL) / 2ULL));
    // Cap per-camera DMA-BUF ring around ~38MB on 4GB Orin Nano (floor 3 slots, ceiling 4 slots)
    constexpr size_t kMaxHighMemRingBytesPerCam = 38U * 1024U * 1024U;
    size_t cap = (frame_bytes > 0U) ? (kMaxHighMemRingBytesPerCam / frame_bytes) : 4U;
    if (cap > 4U) cap = 4U;
    if (cap < 3U) cap = 3U;
    return cap;
}

void LibArgusSource::PackBgrxToBgr(const uint8_t* src_bgrx,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t src_pitch,
                                   uint8_t* dst_bgr,
                                   uint32_t dst_pitch) noexcept {
    if (!src_bgrx || !dst_bgr || width == 0U || height == 0U ||
        src_pitch < width * 4U || dst_pitch < width * 3U) {
        return;
    }
    const uint32_t simd_end = width & ~15U;
    for (uint32_t y = 0U; y < height; ++y) {
        const uint8_t* src = src_bgrx + static_cast<size_t>(y) * static_cast<size_t>(src_pitch);
        uint8_t* dst = dst_bgr + static_cast<size_t>(y) * static_cast<size_t>(dst_pitch);
        uint32_t x = 0U;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; x < simd_end; x += 16U) {
            const uint8x16x4_t px4 = vld4q_u8(src);
            uint8x16x3_t px3;
            px3.val[0] = px4.val[0];
            px3.val[1] = px4.val[1];
            px3.val[2] = px4.val[2];
            vst3q_u8(dst, px3);
            src += 64;
            dst += 48;
        }
#else
        (void)simd_end;
#endif
        for (; x < width; ++x) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            src += 4;
            dst += 3;
        }
    }
}

void LibArgusSource::ReleaseFrameCpuData(domain::FrameBuffer& frame) noexcept {
    if (frame.data.capacity() > 0U) {
        std::vector<uint8_t>().swap(frame.data);
    }
}

bool LibArgusSource::CheckFrameIntervalGapMs(uint64_t prev_eof_us,
                                             uint64_t cur_eof_us,
                                             double& out_dt_ms,
                                             uint64_t threshold_us) noexcept {
    if (prev_eof_us == 0ULL || cur_eof_us <= prev_eof_us) {
        out_dt_ms = 0.0;
        return false;
    }
    const uint64_t dt_us = cur_eof_us - prev_eof_us;
    out_dt_ms = static_cast<double>(dt_us) / 1000.0;
    return dt_us > threshold_us;
}

uint64_t LibArgusSource::ComputeAcquireTimeoutNs(uint64_t seq) noexcept {
    return (seq == 0ULL) ? 500000000ULL : 200000000ULL;
}

bool LibArgusSource::ShouldPreallocateRingSlot(size_t current_ring_size, size_t ring_capacity) noexcept {
    return (ring_capacity > 0U) && (current_ring_size < ring_capacity);
}

bool LibArgusSource::ShouldDisable50HzAntibandingForAutoAe(uint64_t frame_dur_ns) noexcept {
    // 50Hz mains half-period is 10ms; the next multiple (20ms) cannot fit inside frame_dur_ns < 20ms
    // (e.g. 60fps = 16.67ms), so 50Hz antibanding hard-caps Auto-AE at 10.00ms instead of ~16.17ms.
    return (frame_dur_ns > 0ULL) && (frame_dur_ns < 20000000ULL);
}

uint64_t LibArgusSource::ComputeAutoAeMaxExposureNs(uint64_t min_exp_ns,
                                                    uint64_t max_exp_ns,
                                                    uint64_t frame_dur_ns) noexcept {
    uint64_t max_e = max_exp_ns;
    if (frame_dur_ns > 500000ULL) {
        const uint64_t period_cap = frame_dur_ns - 500000ULL;
        if (max_e > period_cap) {
            max_e = period_cap;
        }
    } else if (frame_dur_ns > 0ULL && max_e > frame_dur_ns) {
        max_e = frame_dur_ns;
    }
    if (max_e < min_exp_ns) {
        max_e = min_exp_ns;
    }
    return max_e;
}

void LibArgusSource::ClampSeedPreservingExposure(uint64_t seed_exp_ns,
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
                                                 float& out_isp_gain) noexcept {
    const uint64_t lo_exp = std::max<uint64_t>(1ULL, min_exp_ns);
    const uint64_t hi_exp = std::max(lo_exp, max_exp_ns);
    const float lo_g = std::max(0.01f, min_gain);
    const float hi_g = std::max(lo_g, max_gain);
    const float lo_isp = std::max(1.0f, min_isp_gain);
    const float hi_isp = std::max(lo_isp, max_isp_gain);

    const double total_et = static_cast<double>(std::max<uint64_t>(1ULL, seed_exp_ns)) *
                            static_cast<double>(std::max(0.01f, seed_gain)) *
                            static_cast<double>(std::max(1.0f, seed_isp_gain));

    uint64_t exp = std::max(lo_exp, std::min(hi_exp, seed_exp_ns));
    double rem_gain = total_et / static_cast<double>(exp);
    if (rem_gain < static_cast<double>(lo_g)) {
        const uint64_t shorter = static_cast<uint64_t>(total_et / static_cast<double>(lo_g));
        exp = std::max(lo_exp, std::min(hi_exp, shorter));
        rem_gain = total_et / static_cast<double>(exp);
    } else if (rem_gain > static_cast<double>(hi_g)) {
        // Photon-first: consume remaining exposure headroom up to hi_exp BEFORE spilling to ISP digital gain
        const uint64_t longer = static_cast<uint64_t>(total_et / static_cast<double>(hi_g));
        exp = std::max(lo_exp, std::min(hi_exp, longer));
        rem_gain = total_et / static_cast<double>(exp);
    }

    const float gain = std::max(lo_g, std::min(hi_g, static_cast<float>(rem_gain)));
    const float isp_g = std::max(
        lo_isp, std::min(hi_isp, static_cast<float>(rem_gain / static_cast<double>(std::max(0.01f, gain)))));

    out_exp_ns = exp;
    out_gain = gain;
    out_isp_gain = isp_g;
}

void LibArgusSource::ComputeAebBracketExposure(uint64_t base_exp_ns,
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
                                               float& out_isp_gain) noexcept {
    const uint64_t lo_exp = std::max<uint64_t>(1ULL, min_exp_ns);
    const uint64_t auto_hi_exp = ComputeAutoAeMaxExposureNs(lo_exp, max_exp_ns, frame_dur_ns);
    // Reserve a 1.5ms VTS/I2C safety margin below frame_dur_ns for +EV AEB brackets so
    // back-to-back coarse_time changes inside captureBurst never stretch 60fps frame duration.
    uint64_t aeb_hi_exp = auto_hi_exp;
    if (frame_dur_ns > 0ULL) {
        const uint64_t vts_margin_ns = std::min<uint64_t>(1500000ULL, frame_dur_ns / 10ULL);
        if (frame_dur_ns > vts_margin_ns) {
            const uint64_t safe_cap = frame_dur_ns - vts_margin_ns;
            if (aeb_hi_exp > safe_cap) {
                aeb_hi_exp = safe_cap;
            }
        }
    }
    if (aeb_hi_exp < lo_exp) aeb_hi_exp = lo_exp;

    const float lo_g = std::max(0.01f, min_gain);
    const float hi_g = std::max(lo_g, max_gain);
    const float lo_isp = std::max(1.0f, min_isp_gain);
    const float hi_isp = std::max(lo_isp, max_isp_gain);

    const uint64_t safe_base_exp = std::max<uint64_t>(1ULL, base_exp_ns);
    const float safe_base_g = std::max(lo_g, std::min(hi_g, std::max(1.0f, base_gain)));
    const float safe_base_isp = std::max(lo_isp, std::min(hi_isp, std::max(1.0f, base_isp_gain)));

    const double base_et = static_cast<double>(safe_base_exp) *
                           static_cast<double>(std::max(1.0f, base_gain)) *
                           static_cast<double>(std::max(1.0f, base_isp_gain));
    const double target_et = base_et * std::exp2(static_cast<double>(ev_offset));

    uint64_t exp_ns = safe_base_exp;
    float gain = safe_base_g;
    float isp_g = safe_base_isp;

    if (std::fabs(ev_offset) < 0.01f) {
        // 0 EV: preserve exact base exposure/gain/isp (keeps 50Hz mains antibanding grid)
        exp_ns = std::max(lo_exp, std::min(auto_hi_exp, exp_ns));
        if (exp_ns != safe_base_exp) {
            const double rem = base_et / static_cast<double>(exp_ns);
            gain = std::max(lo_g, std::min(hi_g, static_cast<float>(rem / static_cast<double>(lo_isp))));
            isp_g = std::max(lo_isp, std::min(hi_isp, static_cast<float>(rem / static_cast<double>(gain))));
        }
    } else if (ev_offset < 0.0f) {
        // Negative EV (-1.5EV): drop digital ISP gain -> analog gain FIRST (lower noise & keeps 50Hz exp),
        // then shorten exposure time only if analog gain hits min_gain.
        exp_ns = std::max(lo_exp, std::min(auto_hi_exp, exp_ns));
        isp_g = lo_isp;
        const double req_gain = target_et / (static_cast<double>(exp_ns) * static_cast<double>(isp_g));
        if (req_gain < static_cast<double>(lo_g)) {
            gain = lo_g;
            exp_ns = static_cast<uint64_t>(std::llround(
                target_et / (static_cast<double>(gain) * static_cast<double>(isp_g))));
            exp_ns = std::max(lo_exp, std::min(auto_hi_exp, exp_ns));
        } else {
            gain = std::max(lo_g, std::min(hi_g, static_cast<float>(req_gain)));
            isp_g = std::max(lo_isp, std::min(hi_isp, static_cast<float>(
                target_et / (static_cast<double>(exp_ns) * static_cast<double>(gain)))));
        }
    } else {
        // Positive EV (+1.5EV): hold exposure at <= aeb_hi_exp (frame_dur - 1.5ms margin) and consume
        // analog gain headroom FIRST so 60fps VTS & 50Hz mains grid stay undisturbed; only extend
        // exposure (strictly bounded by aeb_hi_exp) and ISP digital gain if analog gain saturates.
        exp_ns = std::max(lo_exp, std::min(aeb_hi_exp, safe_base_exp));
        isp_g = lo_isp;
        const double req_gain = target_et / (static_cast<double>(exp_ns) * static_cast<double>(isp_g));
        if (req_gain <= static_cast<double>(hi_g)) {
            gain = std::max(lo_g, std::min(hi_g, static_cast<float>(req_gain)));
            isp_g = std::max(lo_isp, std::min(hi_isp, static_cast<float>(
                target_et / (static_cast<double>(exp_ns) * static_cast<double>(gain)))));
        } else {
            gain = hi_g;
            const uint64_t wanted_exp = static_cast<uint64_t>(std::llround(
                target_et / (static_cast<double>(gain) * static_cast<double>(lo_isp))));
            exp_ns = std::max(lo_exp, std::min(aeb_hi_exp, wanted_exp));
            isp_g = std::max(lo_isp, std::min(hi_isp, static_cast<float>(
                target_et / (static_cast<double>(exp_ns) * static_cast<double>(gain)))));
        }
    }

    out_exp_ns = exp_ns;
    out_gain = gain;
    out_isp_gain = isp_g;
}

bool LibArgusSource::CanFastResumeFromStandby(bool is_standby,
                                              bool is_open,
                                              bool has_session,
                                              const domain::CameraProfile& cached_profile,
                                              const domain::CameraProfile& req_profile,
                                              domain::PixelFormat req_fmt) noexcept {
    if (!is_standby || is_open || !has_session) {
        return false;
    }
    return cached_profile.sensor_id == req_profile.sensor_id &&
           cached_profile.width == req_profile.width &&
           cached_profile.height == req_profile.height &&
           cached_profile.fps == req_profile.fps &&
           cached_profile.pixel_format == req_fmt;
}

uint64_t LibArgusSource::SelectPreferredSofTimestampUs(bool supports_tsc,
                                                       uint64_t tsc_sof_ns,
                                                       uint64_t legacy_sensor_ns,
                                                       uint64_t fallback_eof_us,
                                                       bool has_prev_tsc,
                                                       uint64_t prev_tsc_sof_us,
                                                       uint64_t frame_dur_ns,
                                                       bool* out_used_tsc) noexcept {
    if (supports_tsc && tsc_sof_ns > 0ULL) {
        if (out_used_tsc) *out_used_tsc = true;
        return tsc_sof_ns / 1000ULL;
    }
    // Never mix TSC and CLOCK_MONOTONIC epochs mid-stream if a single frame lacks a TSC reading:
    // extrapolate one frame period inside the established TSC domain instead of injecting a
    // multi-second epoch jump into FrameSyncEngine.
    if (supports_tsc && has_prev_tsc && prev_tsc_sof_us > 0ULL) {
        if (out_used_tsc) *out_used_tsc = true;
        const uint64_t step_us = (frame_dur_ns >= 1000000ULL) ? (frame_dur_ns / 1000ULL) : 16667ULL;
        return prev_tsc_sof_us + step_us;
    }
    if (out_used_tsc) *out_used_tsc = false;
    if (legacy_sensor_ns > 0ULL) {
        return legacy_sensor_ns / 1000ULL;
    }
    return fallback_eof_us;
}

CamResult LibArgusSource::SetOutputFormat(domain::PixelFormat fmt) {
    if (fmt != domain::PixelFormat::NV12 &&
        fmt != domain::PixelFormat::NV21 &&
        fmt != domain::PixelFormat::I420 &&
        fmt != domain::PixelFormat::BGRX &&
        fmt != domain::PixelFormat::RGBA &&
        fmt != domain::PixelFormat::BGR) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_NOT_SUPPORTED,
                    "LibArgusSource unsupported output PixelFormat=%s (supported: NV12, NV21, I420, BGRX, RGBA, BGR)",
                    domain::PixelFormatToStr(fmt));
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    impl_->output_format = fmt;
    impl_->format_override_set = true;
    return CAM_RESULT_SUCCESS;
}

domain::PixelFormat LibArgusSource::GetOutputFormat() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    return impl_->output_format;
}

int LibArgusSource::GetEffectiveFps() const noexcept {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    return impl_->effective_fps;
}

domain::CameraProfile LibArgusSource::GetActiveProfile() const {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    domain::CameraProfile p = impl_->profile;
    if (!impl_->is_open) {
        p.width = 0;
        p.height = 0;
        p.fps = 0;
        return p;
    }
    p.fps = (impl_->effective_fps > 0) ? impl_->effective_fps : p.fps;
    p.pixel_format = impl_->output_format;
    return p;
}

std::vector<domain::SensorModeInfo> LibArgusSource::GetSupportedModes() const {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    return impl_->supported_modes;
}

std::vector<domain::PixelFormat> LibArgusSource::GetSupportedPixelFormats() const {
    return {
        domain::PixelFormat::NV12,
        domain::PixelFormat::NV21,
        domain::PixelFormat::I420,
        domain::PixelFormat::BGRX,
        domain::PixelFormat::RGBA,
        domain::PixelFormat::BGR,
    };
}

size_t LibArgusSource::GetActiveRingCapacity() const {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    return impl_->active_ring_capacity;
}

LibArgusSource::LibArgusSource() : impl_(std::make_unique<Impl>()) {}

LibArgusSource::~LibArgusSource() {
    (void)Close();
}

CamResult LibArgusSource::Open(const domain::CameraProfile& profile) {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "LibArgusSource::Open");
    if (profile.width < 64 || profile.height < 64 ||
        (profile.width & 1) != 0 || (profile.height & 1) != 0) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_INVALID_PARAM,
                    "LibArgus invalid capture resolution %dx%d (must be even >= 64x64)",
                    profile.width, profile.height);
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const domain::PixelFormat req_fmt =
        impl_->format_override_set ? impl_->output_format : profile.pixel_format;
    if (req_fmt != domain::PixelFormat::NV12 &&
        req_fmt != domain::PixelFormat::NV21 &&
        req_fmt != domain::PixelFormat::I420 &&
        req_fmt != domain::PixelFormat::BGRX &&
        req_fmt != domain::PixelFormat::RGBA &&
        req_fmt != domain::PixelFormat::BGR) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_NOT_SUPPORTED,
                    "LibArgus unsupported pixel_format=%s",
                    domain::PixelFormatToStr(req_fmt));
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    // Fast Standby Resume (stopRepeat -> repeat()): avoids 205~240ms createCaptureSession &
    // nvargus-daemon lock storm that caused 27.6~70.8ms jitter on the active partner sensor!
    {
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        const bool has_warm_session =
            impl_->capture_session && impl_->output_stream &&
            impl_->frame_consumer && impl_->request;
        if (CanFastResumeFromStandby(impl_->is_standby.load(std::memory_order_acquire),
                                     impl_->is_open.load(std::memory_order_acquire),
                                     has_warm_session, impl_->profile, profile, req_fmt)) {
            CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "LibArgusSource::ResumeFromStandby");
            auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
            auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
            if (iSession && iRequest) {
                auto* iSrcSettings = Argus::interface_cast<Argus::ISourceSettings>(
                    iRequest->getSourceSettings());
                impl_->profile = profile;
                impl_->profile.pixel_format = req_fmt;
                impl_->output_format = req_fmt;
                impl_->active_ring_capacity =
                    ComputeAdaptiveRingCapacity(profile.width, profile.height, req_fmt);
                impl_->ring_diag = std::make_unique<core::BufferPoolDiagTracker>(
                    (profile.id == domain::CameraId::WIDE) ? "NvBufRing_WIDE" : "NvBufRing_TELE",
                    impl_->active_ring_capacity, true);
                impl_->seq = 0;
                impl_->last_frame_eof_us = 0ULL;
                impl_->has_tsc_sof = false;
                impl_->last_tsc_sof_us = 0ULL;
                impl_->acquire_err_count = 0ULL;
                if (iSrcSettings && impl_->frame_dur_ns > 0ULL) {
                    (void)iSrcSettings->setFrameDurationRange(
                        Argus::Range<uint64_t>(impl_->frame_dur_ns, impl_->frame_dur_ns));
                }
                impl_->ApplyIspTuningToRequestLocked(iRequest, iSrcSettings);
                impl_->ApplyInitialSeedToRequestLocked(iRequest, iSrcSettings, true);
                if (iSession->repeat(impl_->request.get()) == Argus::STATUS_OK) {
                    impl_->is_standby.store(false, std::memory_order_release);
                    impl_->is_open.store(true, std::memory_order_release);
                    (void)core::EnforceProcessNonKmdAffinity();
                    UMD_LOG(UMD_LOG_POWER,
                            "LibArgus sensor-id=%d RESUME FROM STANDBY (fast repeat(), seeded=%d, ringCap=%zu, tsc=%d)",
                            profile.sensor_id, impl_->has_initial_seed ? 1 : 0,
                            impl_->active_ring_capacity, impl_->supports_hw_tsc ? 1 : 0);
                    return CAM_RESULT_SUCCESS;
                }
                UMD_LOG_WARN(UMD_LOG_POWER,
                             "LibArgus sensor-id=%d fast standby repeat() failed -> falling back to cold Open()",
                             profile.sensor_id);
            }
        }
    }

    if (impl_->is_open.load(std::memory_order_acquire) ||
        impl_->is_standby.load(std::memory_order_acquire) ||
        impl_->capture_session) {
        (void)Close();
    }

    impl_->profile = profile;
    impl_->profile.pixel_format = req_fmt;
    impl_->output_format = req_fmt;
    impl_->active_ring_capacity = ComputeAdaptiveRingCapacity(profile.width, profile.height, req_fmt);
    impl_->ring_diag = std::make_unique<core::BufferPoolDiagTracker>(
        (profile.id == domain::CameraId::WIDE) ? "NvBufRing_WIDE" : "NvBufRing_TELE",
        impl_->active_ring_capacity, true);
    impl_->effective_fps = profile.fps;
    impl_->seq = 0;
    impl_->last_frame_eof_us = 0;

    Argus::ICameraProvider* iProvider = GetSharedCameraProvider();
    if (!iProvider) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_NOT_READY, "Argus::CameraProvider::create failed");
        return CAM_RESULT_E_NOT_READY;
    }

    std::vector<Argus::CameraDevice*> devices;
    if (iProvider->getCameraDevices(&devices) != Argus::STATUS_OK ||
        profile.sensor_id < 0 ||
        static_cast<size_t>(profile.sensor_id) >= devices.size()) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_INVALID_PARAM,
                    "Argus sensor-id=%d out of range (found=%zu)",
                    profile.sensor_id, devices.size());
        return CAM_RESULT_E_INVALID_PARAM;
    }

    Argus::CameraDevice* device = devices[static_cast<size_t>(profile.sensor_id)];
    auto* iCamProps = Argus::interface_cast<Argus::ICameraProperties>(device);
    if (!iCamProps) return CAM_RESULT_E_FAILED;

    impl_->capture_session.reset(iProvider->createCaptureSession(device));
    auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
    if (!iSession) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO,
                    "createCaptureSession failed for sensor-id=%d", profile.sensor_id);
        impl_->CloseAll();
        return CAM_RESULT_E_IO;
    }

    // Pick best matching sensor mode for requested preview/still resolution, aspect ratio & FPS
    std::vector<Argus::SensorMode*> modes;
    iCamProps->getBasicSensorModes(&modes);
    Argus::SensorMode* chosen_mode = nullptr;
    const uint64_t target_dur_ns =
        profile.fps > 0 ? (1000000000ULL / static_cast<uint64_t>(profile.fps)) : 33333333ULL;
    const int req_mode_w = (profile.still_width > profile.width) ? profile.still_width : profile.width;
    const int req_mode_h = (profile.still_height > profile.height) ? profile.still_height : profile.height;

    std::vector<SensorModeCandidate> candidates;
    std::vector<domain::SensorModeInfo> mode_infos;
    candidates.reserve(modes.size());
    mode_infos.reserve(modes.size());
    for (size_t idx = 0; idx < modes.size(); ++idx) {
        SensorModeCandidate cand{};
        auto* iMode = Argus::interface_cast<Argus::ISensorMode>(modes[idx]);
        if (iMode) {
            const auto res = iMode->getResolution();
            const auto dur = iMode->getFrameDurationRange();
            cand.width = res.width();
            cand.height = res.height();
            cand.min_frame_duration_ns = dur.min();
            cand.max_frame_duration_ns = dur.max();

            domain::SensorModeInfo info{};
            info.mode_index = static_cast<int>(idx);
            info.width = res.width();
            info.height = res.height();
            info.max_fps = (dur.min() > 0ULL) ? (1e9 / static_cast<double>(dur.min())) : 0.0;
            info.min_fps = (dur.max() > 0ULL) ? (1e9 / static_cast<double>(dur.max())) : 0.0;
            info.raw_bit_depth = iMode->getInputBitDepth() > 0 ? iMode->getInputBitDepth() : 10U;
            mode_infos.push_back(info);
        }
        candidates.push_back(cand);
    }
    {
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        impl_->supported_modes = std::move(mode_infos);
    }
    const int best_mode_idx = SelectBestSensorModeIndex(candidates, req_mode_w, req_mode_h, profile.fps);
    if (best_mode_idx >= 0 && static_cast<size_t>(best_mode_idx) < modes.size()) {
        chosen_mode = modes[static_cast<size_t>(best_mode_idx)];
    }
    impl_->active_sensor_mode = chosen_mode;

    uint32_t resolved_still_w = static_cast<uint32_t>(profile.width);
    uint32_t resolved_still_h = static_cast<uint32_t>(profile.height);
    if (chosen_mode) {
        auto* iMode = Argus::interface_cast<Argus::ISensorMode>(chosen_mode);
        if (iMode) {
            resolved_still_w = (profile.still_width > 0)
                                   ? std::min(static_cast<uint32_t>(profile.still_width), iMode->getResolution().width())
                                   : iMode->getResolution().width();
            resolved_still_h = (profile.still_height > 0)
                                   ? std::min(static_cast<uint32_t>(profile.still_height), iMode->getResolution().height())
                                   : iMode->getResolution().height();
        }
    }
    impl_->still_w = resolved_still_w;
    impl_->still_h = resolved_still_h;

    // Create headless EGLStream Preview OutputStream (no X11 display needed) with per-frame metadata
    Argus::UniqueObj<Argus::OutputStreamSettings> stream_settings(
        iSession->createOutputStreamSettings(Argus::STREAM_TYPE_EGL));
    auto* iEglSettings = Argus::interface_cast<Argus::IEGLOutputStreamSettings>(stream_settings);
    if (!iEglSettings) {
        impl_->CloseAll();
        return CAM_RESULT_E_FAILED;
    }

    iEglSettings->setPixelFormat(Argus::PIXEL_FMT_YCbCr_420_888);
    iEglSettings->setEGLDisplay(EGL_NO_DISPLAY);
    iEglSettings->setMode(Argus::EGL_STREAM_MODE_MAILBOX);
    iEglSettings->setResolution(Argus::Size2D<uint32_t>(
        static_cast<uint32_t>(profile.width), static_cast<uint32_t>(profile.height)));
    iEglSettings->setMetadataEnable(true);

    impl_->output_stream.reset(iSession->createOutputStream(stream_settings.get()));
    if (!impl_->output_stream) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "createOutputStream(preview) failed");
        impl_->CloseAll();
        return CAM_RESULT_E_IO;
    }

    impl_->frame_consumer.reset(EGLStream::FrameConsumer::create(impl_->output_stream.get()));
    if (!impl_->frame_consumer) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "EGLStream::FrameConsumer::create(preview) failed");
        impl_->CloseAll();
        return CAM_RESULT_E_IO;
    }

    // Qualcomm-style Dual-OutputStream: only pre-create dedicated StillStream when eager mode
    // is explicitly requested. With lazy_still_stream=true (default), StillStream is created
    // lazily on the first CaptureAebBurst() and then kept session-persistent (reused across
    // subsequent bursts until CloseAll()) to avoid per-capture Argus stream teardown stalls!
    const bool eager_still = profile.enable_still_stream && !impl_->lazy_still_stream;
    if (eager_still) {
        iEglSettings->setResolution(Argus::Size2D<uint32_t>(impl_->still_w, impl_->still_h));
        iEglSettings->setMetadataEnable(true);
        impl_->still_output_stream.reset(iSession->createOutputStream(stream_settings.get()));
        if (impl_->still_output_stream) {
            impl_->still_frame_consumer.reset(
                EGLStream::FrameConsumer::create(impl_->still_output_stream.get()));
            if (!impl_->still_frame_consumer) {
                impl_->still_output_stream.reset();
            }
        }
    }
    UMD_LOG(UMD_LOG_MEM, "LibArgus sensor-id=%d StillStream policy=%s (fmt=%s ringCap=%zu)",
            profile.sensor_id,
            !profile.enable_still_stream ? "DISABLED" : (eager_still ? "EAGER" : "LAZY_ON_DEMAND"),
            domain::PixelFormatToStr(impl_->output_format),
            impl_->active_ring_capacity);

    impl_->request.reset(iSession->createRequest(Argus::CAPTURE_INTENT_PREVIEW));
    auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
    if (!iRequest) {
        impl_->CloseAll();
        return CAM_RESULT_E_FAILED;
    }
    iRequest->enableOutputStream(impl_->output_stream.get());

    impl_->frame_dur_ns = target_dur_ns;
    auto* iSrcSettings = Argus::interface_cast<Argus::ISourceSettings>(iRequest->getSourceSettings());
    if (iSrcSettings && chosen_mode) {
        auto* iMode = Argus::interface_cast<Argus::ISensorMode>(chosen_mode);
        iSrcSettings->setSensorMode(chosen_mode);
        const auto dur_range = iMode->getFrameDurationRange();
        uint64_t clamped_dur = target_dur_ns;
        if (clamped_dur < dur_range.min()) clamped_dur = dur_range.min();
        if (clamped_dur > dur_range.max()) clamped_dur = dur_range.max();
        impl_->frame_dur_ns = clamped_dur;
        impl_->effective_fps = (clamped_dur > 0ULL)
                                   ? std::max(1, static_cast<int>(std::lround(1e9 / static_cast<double>(clamped_dur))))
                                   : profile.fps;
        impl_->sensor_mode_w = iMode->getResolution().width();
        impl_->sensor_mode_h = iMode->getResolution().height();
        impl_->max_ae_regions = iCamProps->getMaxAeRegions();
        const auto min_ae_sz = iCamProps->getMinAeRegionSize();
        impl_->min_ae_region_w = min_ae_sz.width() > 0 ? min_ae_sz.width() : 64U;
        impl_->min_ae_region_h = min_ae_sz.height() > 0 ? min_ae_sz.height() : 64U;
        impl_->has_ev_comp = false;
        impl_->last_ev_comp = 0.0f;
        impl_->has_ae_lock = false;
        impl_->last_ae_lock = false;
        impl_->exp_range = iMode->getExposureTimeRange();
        impl_->gain_range = iMode->getAnalogGainRange();
        impl_->isp_gain_range = iCamProps->getIspDigitalGainRange();
        impl_->raw_bit_depth = iMode->getInputBitDepth() > 0 ? iMode->getInputBitDepth() : 10U;
        impl_->supports_hw_defog = iProvider->supportsExtension(Argus::EXT_DE_FOG);
        impl_->supports_hw_tsc = iProvider->supportsExtension(Argus::EXT_SENSOR_TIMESTAMP_TSC);
        impl_->has_tsc_sof = false;
        impl_->last_tsc_sof_us = 0ULL;
        {
            const auto ob = iSrcSettings->getOpticalBlack();
            impl_->native_optical_black[0] = ob.r();
            impl_->native_optical_black[1] = ob.gEven();
            impl_->native_optical_black[2] = ob.gOdd();
            impl_->native_optical_black[3] = ob.b();
            // Valid native OB reported by Argus driver lies strictly inside (0.001, 0.25)
            const float ob_avg = 0.25f * (ob.r() + ob.gEven() + ob.gOdd() + ob.b());
            impl_->has_native_optical_black = (ob_avg > 0.001f && ob_avg < 0.25f);
        }
        iSrcSettings->setFrameDurationRange(Argus::Range<uint64_t>(clamped_dur, clamped_dur));
        UMD_LOG(UMD_LOG_STREAM,
                "LibArgus sensor-id=%d selected mode %ux%u (preview=%dx%d still=%ux%u fmt=%s RAW%u), frame_dur=%llu ns (%.2f fps), exp=[%llu..%llu]ns gain=[%.2f..%.2f] ispGain=[%.2f..%.2f] defog=%d tsc=%d nativeOB=(%.4f,%.4f,%.4f,%.4f valid=%d)",
                profile.sensor_id, iMode->getResolution().width(), iMode->getResolution().height(),
                profile.width, profile.height, impl_->still_w, impl_->still_h,
                domain::PixelFormatToStr(impl_->output_format),
                impl_->raw_bit_depth,
                static_cast<unsigned long long>(clamped_dur),
                1e9 / static_cast<double>(clamped_dur),
                static_cast<unsigned long long>(impl_->exp_range.min()),
                static_cast<unsigned long long>(impl_->exp_range.max()),
                impl_->gain_range.min(), impl_->gain_range.max(),
                impl_->isp_gain_range.min(), impl_->isp_gain_range.max(),
                impl_->supports_hw_defog ? 1 : 0,
                impl_->supports_hw_tsc ? 1 : 0,
                static_cast<double>(impl_->native_optical_black[0]),
                static_cast<double>(impl_->native_optical_black[1]),
                static_cast<double>(impl_->native_optical_black[2]),
                static_cast<double>(impl_->native_optical_black[3]),
                impl_->has_native_optical_black ? 1 : 0);
    }

    // Configure zero-overhead hardware ISP Denoise (FAST or HIGH_QUALITY RAW BNR+3D TNR),
    // Edge-Enhance, and optional RAW Optical Black / DeFog (0% CPU/GPU, 0 MB RAM).
    {
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        impl_->ApplyIspTuningToRequestLocked(iRequest, iSrcSettings);
    }

    // Configure Auto-AE antibanding & exposure range: at >50fps (e.g. 60fps 16.67ms), disable
    // 50Hz antibanding so indoor/low-light Auto-AE can extend up to ~16.17ms instead of locking at 10.00ms.
    {
        auto* iAutoInit = Argus::interface_cast<Argus::IAutoControlSettings>(
            iRequest->getAutoControlSettings());
        if (iAutoInit) {
            const auto init_ab = ShouldDisable50HzAntibandingForAutoAe(impl_->frame_dur_ns)
                                     ? Argus::AE_ANTIBANDING_MODE_OFF
                                     : Argus::AE_ANTIBANDING_MODE_50HZ;
            (void)iAutoInit->setAeAntibandingMode(init_ab);
            impl_->default_ae_regions.clear();
            (void)iAutoInit->getAeRegions(&impl_->default_ae_regions);
            impl_->has_custom_ae_region = false;
        }
        if (iSrcSettings) {
            const uint64_t auto_max_exp = ComputeAutoAeMaxExposureNs(
                impl_->exp_range.min(), impl_->exp_range.max(), impl_->frame_dur_ns);
            (void)iSrcSettings->setExposureTimeRange(
                Argus::Range<uint64_t>(impl_->exp_range.min(), auto_max_exp));
        }
    }

    // Apply pre-seeded 3A settings BEFORE repeat() starts so Frame #1 boots straight into
    // converged exposure & white balance (zero cold-boot dark flash on warm-up)!
    {
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        impl_->ApplyInitialSeedToRequestLocked(iRequest, iSrcSettings, false);
    }

    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO,
                    "ICaptureSession::repeat failed for sensor-id=%d", profile.sensor_id);
        impl_->CloseAll();
        return CAM_RESULT_E_IO;
    }

    auto* iEglOut = Argus::interface_cast<Argus::IEGLOutputStream>(impl_->output_stream);
    if (iEglOut) {
        const Argus::Status conn_st = iEglOut->waitUntilConnected(3000000000ULL);
        if (conn_st != Argus::STATUS_OK) {
            UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO,
                        "IEGLOutputStream::waitUntilConnected failed for sensor-id=%d (status=%d)",
                        profile.sensor_id, static_cast<int>(conn_st));
            impl_->CloseAll();
            return CAM_RESULT_E_IO;
        }
    }

    impl_->last_frame_eof_us = 0ULL;
    impl_->acquire_err_count = 0ULL;
    impl_->is_open.store(true, std::memory_order_release);
    (void)core::EnforceProcessNonKmdAffinity();
    (void)core::BoostProcessNiceByName("nvargus-daemon", -10);
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::ReadFrame(domain::FrameBuffer& out_frame) {
    if (!impl_->is_open.load(std::memory_order_acquire) || !impl_->frame_consumer) {
        return CAM_RESULT_E_NOT_READY;
    }

    auto* iConsumer = Argus::interface_cast<EGLStream::IFrameConsumer>(impl_->frame_consumer);
    if (!iConsumer) return CAM_RESULT_E_NOT_READY;

    Argus::Status argus_status = Argus::STATUS_OK;
    const uint64_t acquire_timeout_ns = ComputeAcquireTimeoutNs(impl_->seq);
    const bool diag_on = core::IsBufqDiagLogEnabled();
    const uint64_t acq_t0 = diag_on ? SteadyNowUs() : 0ULL;
    Argus::UniqueObj<EGLStream::Frame> frame(
        iConsumer->acquireFrame(acquire_timeout_ns, &argus_status));
    if (!frame || argus_status != Argus::STATUS_OK) {
        const bool disconnected =
            (argus_status == Argus::STATUS_DISCONNECTED ||
             argus_status == Argus::STATUS_CANCELLED ||
             argus_status == Argus::STATUS_END_OF_STREAM);
        const uint64_t err_n = ++impl_->acquire_err_count;
        if (disconnected || err_n == 1ULL || (err_n % 10ULL) == 0ULL) {
            UMD_LOG_WARN(UMD_LOG_STREAM,
                         "LibArgus acquireFrame failed: sensor_id=%d status=%d disconnected=%d (count=%llu)",
                         impl_->profile.sensor_id, static_cast<int>(argus_status),
                         disconnected ? 1 : 0, static_cast<unsigned long long>(err_n));
        }
        if (diag_on && !disconnected && impl_->ring_diag) {
            size_t busy_slots = 0U;
            for (const auto& s : impl_->ring_pool) {
                if (s && s.use_count() > 1) ++busy_slots;
            }
            const size_t cap = impl_->active_ring_capacity;
            const size_t avail = (cap > busy_slots) ? (cap - busy_slots) : 0U;
            impl_->ring_diag->LogLockTimeout(
                (impl_->profile.id == domain::CameraId::WIDE) ? "CAM0_Wide_KMD" : "CAM1_Tele_KMD",
                "Argus::acquireFrame",
                static_cast<uint32_t>(acquire_timeout_ns / 1000000ULL),
                SteadyNowUs() - acq_t0,
                "nvargus-daemon",
                "ARGUS_ACQUIRE_TIMEOUT",
                avail, busy_slots);
        }
        return disconnected ? CAM_RESULT_E_IO : CAM_RESULT_E_TIMEOUT;
    }
    impl_->acquire_err_count = 0ULL;

    const uint64_t eof_us = SteadyNowUs();
    if (impl_->last_frame_eof_us > 0 && eof_us >= impl_->last_frame_eof_us) {
        const uint64_t interval_us = eof_us - impl_->last_frame_eof_us;
        CAM_TRACE_COUNTER(TRACE_MASK_FRAME_PIPE,
                          (impl_->profile.id == domain::CameraId::WIDE)
                              ? "CAM0_Interval_us"
                              : "CAM1_Interval_us",
                          interval_us);
        double gap_dt_ms = 0.0;
        if (CheckFrameIntervalGapMs(impl_->last_frame_eof_us, eof_us, gap_dt_ms, 25000ULL)) {
            UMD_LOG_WARN(UMD_LOG_STREAM,
                         "LibArgus frame gap >25ms: sensor_id=%d dt_ms=%.2f (seq=%llu)",
                         impl_->profile.sensor_id,
                         gap_dt_ms,
                         static_cast<unsigned long long>(impl_->seq + 1ULL));
        }
    }
    impl_->last_frame_eof_us = eof_us;
    auto* iFrame = Argus::interface_cast<EGLStream::IFrame>(frame);
    if (!iFrame) return CAM_RESULT_E_FAILED;

    // 1. Extract TRUE hardware MIPI CSI SOF timestamp + 3A/Readout metadata!
    const uint64_t t_meta0 = SteadyNowUs();
    uint64_t hw_sof_us = eof_us;
    domain::FrameMetadata meta{};
    {
        CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::ReadMetadata");
        auto* iArgusMeta = Argus::interface_cast<EGLStream::IArgusCaptureMetadata>(frame);
        if (iArgusMeta) {
            Argus::CaptureMetadata* raw_meta = iArgusMeta->getMetadata();
            auto* iMeta = Argus::interface_cast<Argus::ICaptureMetadata>(raw_meta);
            if (iMeta) {
                uint64_t tsc_sof_ns = 0ULL;
                if (impl_->supports_hw_tsc) {
                    auto* iTsc = Argus::interface_cast<Argus::Ext::ISensorTimestampTsc>(raw_meta);
                    if (iTsc) {
                        tsc_sof_ns = iTsc->getSensorSofTimestampTsc();
                    }
                }
                const uint64_t sensor_ts_ns = iMeta->getSensorTimestamp();
                bool used_tsc = false;
                hw_sof_us = SelectPreferredSofTimestampUs(
                    impl_->supports_hw_tsc, tsc_sof_ns, sensor_ts_ns, eof_us,
                    impl_->has_tsc_sof, impl_->last_tsc_sof_us, impl_->frame_dur_ns, &used_tsc);
                if (used_tsc) {
                    impl_->has_tsc_sof = true;
                    impl_->last_tsc_sof_us = hw_sof_us;
                }
                meta.exposure_ns = iMeta->getSensorExposureTime();
                meta.readout_time_ns = iMeta->getFrameReadoutTime();
                meta.frame_duration_ns = iMeta->getFrameDuration();
                meta.analog_gain = iMeta->getSensorAnalogGain();
                meta.isp_digital_gain = iMeta->getIspDigitalGain();
                meta.scene_lux = iMeta->getSceneLux();
                const auto wb = iMeta->getAwbGains();
                meta.awb_gains[0] = wb.r();
                meta.awb_gains[1] = wb.gEven();
                meta.awb_gains[2] = wb.gOdd();
                meta.awb_gains[3] = wb.b();
                meta.awb_cct = iMeta->getAwbCct();
                meta.awb_valid = (wb.r() > 0.01f && wb.b() > 0.01f);

                // Refresh 3x3 CCM every 6th frame (~10Hz) into preallocated scratch buffer (avoids 120Hz heap alloc)
                if (!impl_->has_cached_ccm || (impl_->seq % 6ULL) == 0ULL) {
                    impl_->ccm_scratch.clear();
                    impl_->ccm_scratch.reserve(9U);
                    if (iMeta->getColorCorrectionMatrix(&impl_->ccm_scratch) == Argus::STATUS_OK &&
                        impl_->ccm_scratch.size() == 9U) {
                        for (size_t i = 0; i < 9U; ++i) impl_->cached_ccm[i] = impl_->ccm_scratch[i];
                        impl_->has_cached_ccm = true;
                    }
                }
                if (impl_->has_cached_ccm) {
                    for (size_t i = 0; i < 9U; ++i) meta.ccm[i] = impl_->cached_ccm[i];
                    meta.ccm_valid = true;
                }
            }
        }
    }
    const uint64_t t_meta1 = SteadyNowUs();

    // 2. TRUE ZERO-COPY NvBufSurface Ring Pool (Pitch-Linear hardware VIC detile -> ZERO memcpy!)
    //    EGLStream::IImage::mapBuffer exposes Tegra Block-Linear tiled memory which corrupts CPU reads.
    //    Using an 8-slot persistently mapped Pitch-Linear NvBufSurface ring gives crisp NV12 pixels
    //    directly from DMA-BUF memory with ZERO CPU copy and ZERO per-frame allocation!
    auto* iNativeBuf = Argus::interface_cast<EGLStream::NV::IImageNativeBuffer>(iFrame->getImage());
    if (!iNativeBuf) return CAM_RESULT_E_FAILED;

    const uint32_t w = static_cast<uint32_t>(impl_->profile.width);
    const uint32_t h = static_cast<uint32_t>(impl_->profile.height);
    const domain::PixelFormat out_fmt = impl_->output_format;
    NvBufSurfaceColorFormat nv_fmt = NVBUF_COLOR_FORMAT_NV12;
    switch (out_fmt) {
    case domain::PixelFormat::NV12: nv_fmt = NVBUF_COLOR_FORMAT_NV12; break;
    case domain::PixelFormat::NV21: nv_fmt = NVBUF_COLOR_FORMAT_NV21; break;
    case domain::PixelFormat::I420: nv_fmt = NVBUF_COLOR_FORMAT_YUV420; break;
    case domain::PixelFormat::RGBA: nv_fmt = NVBUF_COLOR_FORMAT_RGBA; break;
    case domain::PixelFormat::BGRX:
    case domain::PixelFormat::BGR:
    default:                        nv_fmt = NVBUF_COLOR_FORMAT_BGRx; break;
    }

    auto create_slot = [&]() -> std::shared_ptr<NvBufSlot> {
        auto slot = std::make_shared<NvBufSlot>();
        slot->dmabuf_fd = iNativeBuf->createNvBuffer(
            Argus::Size2D<uint32_t>(w, h),
            nv_fmt,
            NVBUF_LAYOUT_PITCH);
        if (slot->dmabuf_fd == -1) {
            UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "createNvBuffer(fmt=%s) failed",
                        domain::PixelFormatToStr(out_fmt));
            return nullptr;
        }
        if (NvBufSurfaceFromFd(slot->dmabuf_fd, reinterpret_cast<void**>(&slot->surf)) != 0 ||
            !slot->surf) {
            UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "NvBufSurfaceFromFd failed");
            return nullptr;
        }
        if (NvBufSurfaceMap(slot->surf, 0, -1, NVBUF_MAP_READ) != 0) {
            UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "NvBufSurfaceMap(READ) failed");
            return nullptr;
        }
        slot->mapped = true;
        const auto& p = slot->surf->surfaceList[0];
        slot->y_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[0]);
        slot->y_pitch = p.planeParams.pitch[0];
        if (out_fmt == domain::PixelFormat::NV12 || out_fmt == domain::PixelFormat::NV21) {
            slot->uv_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[1]);
            slot->uv_pitch = p.planeParams.pitch[1];
            slot->v_ptr = nullptr;
            slot->v_pitch = 0;
            if (!slot->y_ptr || !slot->uv_ptr) return nullptr;
        } else if (out_fmt == domain::PixelFormat::I420) {
            slot->uv_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[1]);
            slot->uv_pitch = p.planeParams.pitch[1];
            slot->v_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[2]);
            slot->v_pitch = p.planeParams.pitch[2];
            if (!slot->y_ptr || !slot->uv_ptr || !slot->v_ptr) return nullptr;
        } else {
            slot->uv_ptr = nullptr;
            slot->uv_pitch = 0;
            slot->v_ptr = nullptr;
            slot->v_pitch = 0;
            if (!slot->y_ptr) return nullptr;
        }
        return slot;
    };

    std::shared_ptr<NvBufSlot> chosen;
    bool fresh_created = false;

    {
        CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::VicDetileToRing");
        if (ShouldPreallocateRingSlot(impl_->ring_pool.size(), impl_->active_ring_capacity)) {
            // Pre-populate all ring slots across the first active_ring_capacity frames (warm-up)
            // so entering DUAL_SYNC never triggers lazy NvBufSurfaceMap mm->mmap_lock stalls!
            chosen = create_slot();
            if (!chosen) return CAM_RESULT_E_IO;
            impl_->ring_pool.push_back(chosen);
            impl_->allocated_ring_slots.store(impl_->ring_pool.size(), std::memory_order_relaxed);
            fresh_created = true;
        } else {
            // Find a free slot in the existing ring (use_count == 1 means no downstream consumer holds it)
            const size_t n_slots = impl_->ring_pool.size();
            for (size_t i = 0; i < n_slots; ++i) {
                const size_t idx = (impl_->ring_cursor + i) % n_slots;
                if (impl_->ring_pool[idx].use_count() == 1) {
                    chosen = impl_->ring_pool[idx];
                    impl_->ring_cursor = (idx + 1) % n_slots;
                    break;
                }
            }
            if (!chosen) {
                // Downstream consumers hold all ring slots: allocate temporary overflow slot safely
                chosen = create_slot();
                if (!chosen) return CAM_RESULT_E_IO;
                fresh_created = true;
                ++impl_->ring_busy_allocs;
                if (core::IsBufqDiagEnabled() && impl_->ring_diag) {
                    impl_->ring_diag->LogNoBufferDrop(
                        (impl_->profile.id == domain::CameraId::WIDE) ? "CAM0_Wide_KMD" : "CAM1_Tele_KMD",
                        "NVBUF_RING_EXHAUSTED_OVERFLOW",
                        0U, impl_->ring_pool.size(), impl_->ring_busy_allocs);
                }
            }
        }
        if (!fresh_created) {
            if (iNativeBuf->copyToNvBuffer(chosen->dmabuf_fd) != Argus::STATUS_OK) {
                return CAM_RESULT_E_IO;
            }
        }
    }
    const uint64_t t_copy1 = SteadyNowUs();

    {
        CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::SyncForCpu");
        if (NvBufSurfaceSyncForCpu(chosen->surf, 0, -1) != 0) {
            return CAM_RESULT_E_IO;
        }
    }
    const uint64_t t_sync1 = SteadyNowUs();

    impl_->sum_meta_us += (t_meta1 - t_meta0);
    impl_->sum_copy_nvbuf_us += (t_copy1 - t_meta1);
    impl_->sum_sync_cpu_us += (t_sync1 - t_copy1);
    if ((impl_->seq % 60ULL) == 0ULL &&
        cam::LogManager::Instance().IsTraceEnabled(TRACE_MASK_MEM)) {
        CAM_TRACE_COUNTER(TRACE_MASK_MEM,
                          (impl_->profile.id == domain::CameraId::WIDE)
                              ? "CAM0_NvBuf_RingUsed"
                              : "CAM1_NvBuf_RingUsed",
                          impl_->ring_pool.size());
        CAM_TRACE_COUNTER(TRACE_MASK_MEM,
                          (impl_->profile.id == domain::CameraId::WIDE)
                              ? "CAM0_NvBuf_Overflow"
                              : "CAM1_NvBuf_Overflow",
                          impl_->ring_busy_allocs);
    }
    if ((impl_->seq % 60ULL) == 0ULL && core::IsBufqDiagEnabled() && impl_->ring_diag) {
        size_t busy_slots = 0U;
        for (const auto& s : impl_->ring_pool) {
            if (s && s.use_count() > 1) ++busy_slots;
        }
        const size_t cap = impl_->active_ring_capacity;
        const size_t avail = (cap > busy_slots) ? (cap - busy_slots) : 0U;
        impl_->ring_diag->LogHolderState(
            (impl_->profile.id == domain::CameraId::WIDE) ? "CAM0_Wide_KMD" : "CAM1_Tele_KMD",
            avail, busy_slots);
    }
    if (++impl_->perf_frames >= 120ULL) {
        const double n = static_cast<double>(impl_->perf_frames);
        UMD_LOG(UMD_LOG_PERF,
                "LibArgus[sensor=%d] zero-copy avg=%.2fms (meta=%.2fms vicDetile=%.2fms syncCpu=%.2fms memcpy=0.00ms) ring=%zu/%zu overflow=%llu pitch=%u/%u",
                impl_->profile.sensor_id,
                static_cast<double>(impl_->sum_meta_us + impl_->sum_copy_nvbuf_us +
                                    impl_->sum_sync_cpu_us) / (n * 1000.0),
                static_cast<double>(impl_->sum_meta_us) / (n * 1000.0),
                static_cast<double>(impl_->sum_copy_nvbuf_us) / (n * 1000.0),
                static_cast<double>(impl_->sum_sync_cpu_us) / (n * 1000.0),
                impl_->ring_pool.size(), impl_->active_ring_capacity,
                static_cast<unsigned long long>(impl_->ring_busy_allocs),
                chosen->y_pitch, chosen->uv_pitch);
        impl_->perf_frames = 0;
        impl_->sum_meta_us = 0;
        impl_->sum_copy_nvbuf_us = 0;
        impl_->sum_sync_cpu_us = 0;
    }

    if (meta.exposure_ns > 0) {
        std::lock_guard<std::mutex> mlock(impl_->meta_mtx);
        impl_->last_meta = meta;
        impl_->has_last_meta = true;
    }

    out_frame.camera_id = impl_->profile.id;
    out_frame.format = out_fmt;
    out_frame.width = static_cast<int>(w);
    out_frame.height = static_cast<int>(h);
    out_frame.seq = ++impl_->seq;
    out_frame.sof_ts_us = hw_sof_us;
    out_frame.eof_ts_us = eof_us;
    out_frame.meta = meta;
    if (out_fmt == domain::PixelFormat::BGR) {
        // Pack hardware-converted Pitch-Linear BGRx -> tight 24-bit BGR via NEON vld4q/vst3q
        // and immediately release the DMA-BUF ring slot back to the pool.
        const size_t row_bgr = static_cast<size_t>(w) * 3U;
        out_frame.data.resize(row_bgr * static_cast<size_t>(h));
        PackBgrxToBgr(chosen->y_ptr, w, h, chosen->y_pitch,
                      out_frame.data.data(), static_cast<uint32_t>(row_bgr));
        out_frame.stride = static_cast<int>(row_bgr);
        out_frame.uv_stride = 0;
        out_frame.v_stride = 0;
        out_frame.channels = 3;
        out_frame.ext_y_ptr = nullptr;
        out_frame.ext_uv_ptr = nullptr;
        out_frame.ext_v_ptr = nullptr;
        out_frame.dmabuf_fd = -1;
        out_frame.native_owner.reset();
    } else {
        out_frame.stride = static_cast<int>(chosen->y_pitch);
        out_frame.uv_stride = static_cast<int>(chosen->uv_pitch);
        out_frame.v_stride = static_cast<int>(chosen->v_pitch);
        out_frame.channels = (out_fmt == domain::PixelFormat::BGRX || out_fmt == domain::PixelFormat::RGBA) ? 4 : 1;
        out_frame.ext_y_ptr = chosen->y_ptr;
        out_frame.ext_uv_ptr = chosen->uv_ptr;
        out_frame.ext_v_ptr = chosen->v_ptr;
        out_frame.dmabuf_fd = chosen->dmabuf_fd;
        out_frame.native_owner = std::move(chosen);
        ReleaseFrameCpuData(out_frame);  // ZERO CPU pixel copy & release residual BGR capacity!
    }
    out_frame.valid = true;
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::Close() {
    impl_->CloseAll();
    return CAM_RESULT_SUCCESS;
}

bool LibArgusSource::IsOpen() const {
    return impl_->is_open.load(std::memory_order_acquire);
}

CamResult LibArgusSource::EnterStandby() {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "LibArgusSource::EnterStandby");
    size_t freed_slots = 0U;
    bool tore_down_still = false;
    int sensor_id_log = -1;
    {
        std::lock_guard<std::mutex> still_lock(impl_->still_mtx);
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        sensor_id_log = impl_->profile.sensor_id;
        if (!impl_->capture_session || !impl_->output_stream ||
            !impl_->frame_consumer || !impl_->request) {
            impl_->CloseAllLocked();
            return CAM_RESULT_SUCCESS;
        }
        impl_->is_open.store(false, std::memory_order_release);
        impl_->last_frame_eof_us = 0ULL;
        impl_->has_tsc_sof = false;
        impl_->last_tsc_sof_us = 0ULL;
        impl_->acquire_err_count = 0ULL;

        auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
        if (iSession) {
            iSession->stopRepeat();
            (void)iSession->waitForIdle(500000000ULL);
        }

        // Drain any residual frame buffered in the MAILBOX consumer so no stale frame or EGL
        // slot is retained during standby and the next repeat() resume yields a fresh frame.
        auto* iConsumer = Argus::interface_cast<EGLStream::IFrameConsumer>(impl_->frame_consumer);
        if (iConsumer) {
            for (int i = 0; i < 4; ++i) {
                Argus::Status dst = Argus::STATUS_OK;
                Argus::UniqueObj<EGLStream::Frame> stale(iConsumer->acquireFrame(0ULL, &dst));
                if (!stale || dst != Argus::STATUS_OK) {
                    break;
                }
            }
        }

        // Release inactive StillStream + its 3-slot DMA-BUF ring when lazy policy is active.
        if (impl_->lazy_still_stream && impl_->still_output_stream) {
            auto* iStillEgl = Argus::interface_cast<Argus::IEGLOutputStream>(impl_->still_output_stream);
            if (iStillEgl) iStillEgl->disconnect();
            impl_->still_frame_consumer.reset();
            impl_->still_output_stream.reset();
            tore_down_still = true;
            CAM_TRACE_COUNTER(TRACE_MASK_MEM, "StillStream_Active", 0);
        }

        // Release ALL NvBufSlot DMA-BUF ring slots (0 slots kept in standby -> saves ~11MB/cam!)
        freed_slots = impl_->ring_pool.size();
        impl_->ReleaseBuffers();
        std::vector<float>().swap(impl_->ccm_scratch);
        impl_->is_standby.store(true, std::memory_order_release);
    }

    (void)::malloc_trim(0);
    UMD_LOG(UMD_LOG_POWER,
            "LibArgus sensor-id=%d ENTER STANDBY (stopRepeat 0fps, session warm, freed_nvbuf_slots=%zu still_freed=%d)",
            sensor_id_log, freed_slots, tore_down_still ? 1 : 0);
    return CAM_RESULT_SUCCESS;
}

bool LibArgusSource::IsStandby() const noexcept {
    return impl_->is_standby.load(std::memory_order_acquire);
}

size_t LibArgusSource::GetAllocatedRingSlots() const noexcept {
    return impl_->allocated_ring_slots.load(std::memory_order_relaxed);
}

bool LibArgusSource::SupportsStillStream() const {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    return impl_->profile.enable_still_stream;
}

void LibArgusSource::SetLazyStillStream(bool enable) {
    std::lock_guard<std::mutex> still_lock(impl_->still_mtx);
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    const bool prev = impl_->lazy_still_stream;
    impl_->lazy_still_stream = enable;
    // Only tear down an eager StillStream when explicitly transitioning eager(false)->lazy(true);
    // repeated /reload-config calls with lazyStillStream=1 preserve session-persistent reuse!
    if (!prev && enable && impl_->still_output_stream) {
        auto* iStillEgl = Argus::interface_cast<Argus::IEGLOutputStream>(impl_->still_output_stream);
        if (iStillEgl) iStillEgl->disconnect();
        std::vector<std::shared_ptr<NvBufSlot>>().swap(impl_->still_ring_pool);
        impl_->still_ring_w = 0;
        impl_->still_ring_h = 0;
        impl_->still_frame_consumer.reset();
        impl_->still_output_stream.reset();
        (void)::malloc_trim(0);
        UMD_LOG(UMD_LOG_MEM, "LibArgus sensor-id=%d tore down eager StillStream on lazy switch",
                impl_->profile.sensor_id);
    }
}

void LibArgusSource::SetInitial3ASeed(const domain::Sensor3AControl& seed, bool enable) {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    impl_->initial_seed = seed;
    impl_->has_initial_seed = enable;
}

domain::Sensor3ACapability LibArgusSource::Get3ACapability() const {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    domain::Sensor3ACapability cap{};
    cap.supports_hw_ae = true;
    cap.supports_hw_awb = true;
    cap.supports_hw_ccm = true;
    cap.supports_hw_hq_denoise = true;
    cap.supports_hw_optical_black = impl_->has_native_optical_black;
    cap.supports_hw_defog = impl_->supports_hw_defog;
    cap.has_native_optical_black = impl_->has_native_optical_black;
    for (int i = 0; i < 4; ++i) {
        cap.native_optical_black[i] = impl_->native_optical_black[i];
    }
    cap.raw_bit_depth = impl_->raw_bit_depth;
    cap.min_exp_ns = impl_->exp_range.min();
    cap.max_exp_ns = ComputeAutoAeMaxExposureNs(
        impl_->exp_range.min(), impl_->exp_range.max(), impl_->frame_dur_ns);
    cap.min_gain = impl_->gain_range.min();
    cap.max_gain = impl_->gain_range.max();
    cap.min_isp_gain = impl_->isp_gain_range.min();
    cap.max_isp_gain = impl_->isp_gain_range.max();
    return cap;
}

CamResult LibArgusSource::Apply3AControl(const domain::Sensor3AControl& ctrl) {
    CAM_TRACE_SCOPE(TRACE_MASK_3A, "LibArgusSource::Apply3AControl");
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    if (!impl_->is_open || !impl_->capture_session || !impl_->request) {
        return CAM_RESULT_E_NOT_READY;
    }

    auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
    auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
    if (!iSession || !iRequest) return CAM_RESULT_E_FAILED;

    auto* iSrc = Argus::interface_cast<Argus::ISourceSettings>(iRequest->getSourceSettings());
    auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(iRequest->getAutoControlSettings());
    if (!iSrc || !iAuto) return CAM_RESULT_E_FAILED;

    if (impl_->frame_dur_ns > 0ULL) {
        (void)iSrc->setFrameDurationRange(
            Argus::Range<uint64_t>(impl_->frame_dur_ns, impl_->frame_dur_ns));
    }

    if (ctrl.manual_ae) {
        const uint64_t max_exp = ComputeAutoAeMaxExposureNs(
            impl_->exp_range.min(), impl_->exp_range.max(), impl_->frame_dur_ns);
        uint64_t exp = ctrl.exposure_ns;
        if (exp < impl_->exp_range.min()) exp = impl_->exp_range.min();
        if (exp > max_exp) exp = max_exp;

        float gain = ctrl.analog_gain;
        if (gain < impl_->gain_range.min()) gain = impl_->gain_range.min();
        if (gain > impl_->gain_range.max()) gain = impl_->gain_range.max();

        float isp_gain = ctrl.isp_digital_gain;
        if (isp_gain < impl_->isp_gain_range.min()) isp_gain = impl_->isp_gain_range.min();
        if (isp_gain > impl_->isp_gain_range.max()) isp_gain = impl_->isp_gain_range.max();

        (void)iAuto->setAeAntibandingMode(Argus::AE_ANTIBANDING_MODE_OFF);
        (void)iSrc->setExposureTimeRange(Argus::Range<uint64_t>(exp, exp));
        (void)iSrc->setGainRange(Argus::Range<float>(gain, gain));
        (void)iAuto->setIspDigitalGainRange(Argus::Range<float>(isp_gain, isp_gain));
        // Official Argus manual-exposure pattern: AeLock=false so tight Range(x,x) takes effect immediately
        (void)iAuto->setAeLock(false);
    } else {
        const auto auto_ab = ShouldDisable50HzAntibandingForAutoAe(impl_->frame_dur_ns)
                                 ? Argus::AE_ANTIBANDING_MODE_OFF
                                 : Argus::AE_ANTIBANDING_MODE_50HZ;
        const uint64_t auto_max_exp = ComputeAutoAeMaxExposureNs(
            impl_->exp_range.min(), impl_->exp_range.max(), impl_->frame_dur_ns);
        (void)iAuto->setAeAntibandingMode(auto_ab);
        (void)iSrc->setExposureTimeRange(Argus::Range<uint64_t>(impl_->exp_range.min(), auto_max_exp));
        (void)iSrc->setGainRange(impl_->gain_range);
        (void)iAuto->setIspDigitalGainRange(impl_->isp_gain_range);
        (void)iAuto->setAeLock(false);
    }

    if (ctrl.manual_awb) {
        auto clamp_wb = [](float v) {
            if (v < 0.5f) return 0.5f;
            if (v > 8.0f) return 8.0f;
            return v;
        };
        // CRITICAL: AwbLock MUST be false in AWB_MODE_MANUAL; AwbLock=true freezes old auto-AWB
        // and causes LibArgus to ignore setWbGains()!
        (void)iAuto->setAwbLock(false);
        (void)iAuto->setAwbMode(Argus::AWB_MODE_MANUAL);
        (void)iAuto->setWbGains(Argus::BayerTuple<float>(
            clamp_wb(ctrl.awb_gains[0]),
            clamp_wb(ctrl.awb_gains[1]),
            clamp_wb(ctrl.awb_gains[2]),
            clamp_wb(ctrl.awb_gains[3])));
        if (ctrl.apply_ccm) {
            std::vector<float> ccm_vec(ctrl.ccm, ctrl.ccm + 9);
            (void)iAuto->setColorCorrectionMatrixEnable(true);
            (void)iAuto->setColorCorrectionMatrix(ccm_vec);
        } else {
            (void)iAuto->setColorCorrectionMatrixEnable(false);
        }
    } else {
        // Avoid resetting Argus Auto-AWB / CCM state redundantly (e.g. MASTER_SLAVE_AE -> OFF)
        // and never force wbGains back to (1,1,1,1) when handing off to AWB_MODE_AUTO so
        // Argus Auto-AWB takes over smoothly from the converged gains without a magenta window.
        if (iAuto->getColorCorrectionMatrixEnable()) {
            (void)iAuto->setColorCorrectionMatrixEnable(false);
        }
        (void)iAuto->setAwbLock(false);
        if (iAuto->getAwbMode() != Argus::AWB_MODE_AUTO) {
            auto clamp_wb = [](float v) {
                if (v < 0.5f) return 0.5f;
                if (v > 8.0f) return 8.0f;
                return v;
            };
            const bool has_converged_gains =
                (ctrl.awb_gains[0] >= 0.5f && ctrl.awb_gains[0] <= 8.0f) &&
                (ctrl.awb_gains[1] >= 0.5f && ctrl.awb_gains[1] <= 8.0f) &&
                (ctrl.awb_gains[2] >= 0.5f && ctrl.awb_gains[2] <= 8.0f) &&
                (ctrl.awb_gains[3] >= 0.5f && ctrl.awb_gains[3] <= 8.0f) &&
                (std::fabs(ctrl.awb_gains[0] - 1.0f) > 0.02f ||
                 std::fabs(ctrl.awb_gains[3] - 1.0f) > 0.02f);
            if (has_converged_gains) {
                (void)iAuto->setWbGains(Argus::BayerTuple<float>(
                    clamp_wb(ctrl.awb_gains[0]),
                    clamp_wb(ctrl.awb_gains[1]),
                    clamp_wb(ctrl.awb_gains[2]),
                    clamp_wb(ctrl.awb_gains[3])));
            }
            (void)iAuto->setAwbMode(Argus::AWB_MODE_AUTO);
        }
    }

    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_3A_SYNC, CAM_RESULT_E_IO,
                    "LibArgus repeat() failed applying 3A control to sensor-id=%d",
                    impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::SetExposureCompensation(float ev) {
    CAM_TRACE_SCOPE(TRACE_MASK_SCENE, "LibArgusSource::SetExposureComp");
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    if (!impl_->is_open || !impl_->capture_session || !impl_->request) {
        return CAM_RESULT_E_NOT_READY;
    }

    float clamped = ev;
    if (clamped < -2.0f) clamped = -2.0f;
    if (clamped > 2.0f) clamped = 2.0f;
    if (impl_->has_ev_comp && std::fabs(clamped - impl_->last_ev_comp) < 0.02f) {
        return CAM_RESULT_SUCCESS;
    }

    auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
    auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
    if (!iSession || !iRequest) return CAM_RESULT_E_FAILED;
    auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(iRequest->getAutoControlSettings());
    if (!iAuto) return CAM_RESULT_E_FAILED;

    if (iAuto->setExposureCompensation(clamped) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_AE, CAM_RESULT_E_IO,
                    "LibArgus setExposureCompensation(%.2f) failed on sensor-id=%d",
                    static_cast<double>(clamped), impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_AE, CAM_RESULT_E_IO,
                    "LibArgus repeat() failed after EV=%.2f on sensor-id=%d",
                    static_cast<double>(clamped), impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    impl_->has_ev_comp = true;
    impl_->last_ev_comp = clamped;
    UMD_LOG_VERBOSE(UMD_LOG_AE, "LibArgus sensor-id=%d setExposureCompensation=%.2f EV",
                    impl_->profile.sensor_id, static_cast<double>(clamped));
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::SetAeLock(bool locked) {
    CAM_TRACE_SCOPE(TRACE_MASK_SCENE, "LibArgusSource::SetAeLock");
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    if (!impl_->is_open || !impl_->capture_session || !impl_->request) {
        return CAM_RESULT_E_NOT_READY;
    }

    if (impl_->has_ae_lock && impl_->last_ae_lock == locked) {
        return CAM_RESULT_SUCCESS;
    }

    auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
    auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
    if (!iSession || !iRequest) return CAM_RESULT_E_FAILED;
    auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(iRequest->getAutoControlSettings());
    if (!iAuto) return CAM_RESULT_E_FAILED;

    if (iAuto->setAeLock(locked) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_AE, CAM_RESULT_E_IO,
                    "LibArgus setAeLock(%d) failed on sensor-id=%d",
                    locked ? 1 : 0, impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_AE, CAM_RESULT_E_IO,
                    "LibArgus repeat() failed after setAeLock(%d) on sensor-id=%d",
                    locked ? 1 : 0, impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    impl_->has_ae_lock = true;
    impl_->last_ae_lock = locked;
    UMD_LOG_VERBOSE(UMD_LOG_AE, "LibArgus sensor-id=%d setAeLock=%d",
                    impl_->profile.sensor_id, locked ? 1 : 0);
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::SetIspTuning(float denoise_strength, float edge_enhance_strength) {
    domain::SensorIspTuning t{};
    {
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        t = impl_->has_isp_tuning ? impl_->isp_tuning : domain::SensorIspTuning{};
    }
    t.denoise_strength = denoise_strength;
    t.edge_enhance_strength = edge_enhance_strength;
    return SetIspTuning(t);
}

CamResult LibArgusSource::SetIspTuning(const domain::SensorIspTuning& tuning) {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "LibArgusSource::SetIspTuning");
    auto clamp_f = [](float v, float lo, float hi) {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    };
    domain::SensorIspTuning clamped = tuning;
    clamped.denoise_strength = clamp_f(tuning.denoise_strength, 0.0f, 1.0f);
    clamped.edge_enhance_strength = clamp_f(tuning.edge_enhance_strength, 0.0f, 1.0f);
    clamped.optical_black_delta = clamp_f(tuning.optical_black_delta, 0.0f, 0.04f);
    clamped.defog_amount = clamp_f(tuning.defog_amount, 0.0f, 0.50f);
    if (clamped.denoise_mode == domain::IspDenoiseMode::AUTO) {
        clamped.denoise_mode = domain::IspDenoiseMode::HIGH_QUALITY;
    }

    bool degraded = false;
    int log_sensor_id = -1;
    bool log_has_native_ob = false;
    {
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        const bool changed = !impl_->has_isp_tuning ||
                             (clamped.denoise_mode != impl_->isp_tuning.denoise_mode) ||
                             (std::fabs(clamped.denoise_strength - impl_->isp_tuning.denoise_strength) >= 0.005f) ||
                             (std::fabs(clamped.edge_enhance_strength - impl_->isp_tuning.edge_enhance_strength) >= 0.005f) ||
                             (clamped.optical_black_enable != impl_->isp_tuning.optical_black_enable) ||
                             (std::fabs(clamped.optical_black_delta - impl_->isp_tuning.optical_black_delta) >= 0.0005f) ||
                             (clamped.defog_enable != impl_->isp_tuning.defog_enable) ||
                             (std::fabs(clamped.defog_amount - impl_->isp_tuning.defog_amount) >= 0.01f);
        impl_->isp_tuning = clamped;
        impl_->has_isp_tuning = true;
        impl_->denoise_strength = clamped.denoise_strength;
        impl_->edge_enhance_strength = clamped.edge_enhance_strength;
        if (!impl_->is_open || !impl_->capture_session || !impl_->request || !changed) {
            return CAM_RESULT_SUCCESS;
        }

        auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
        auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
        if (!iSession || !iRequest) return CAM_RESULT_E_FAILED;

        auto* iDenoise = Argus::interface_cast<Argus::IDenoiseSettings>(impl_->request);
        if (iDenoise) {
            Argus::DenoiseMode dm = Argus::DENOISE_MODE_OFF;
            if (clamped.denoise_strength > 0.001f && clamped.denoise_mode != domain::IspDenoiseMode::OFF) {
                dm = (clamped.denoise_mode == domain::IspDenoiseMode::HIGH_QUALITY)
                         ? Argus::DENOISE_MODE_HIGH_QUALITY
                         : Argus::DENOISE_MODE_FAST;
            }
            if (iDenoise->setDenoiseMode(dm) != Argus::STATUS_OK) {
                // Graceful fallback to FAST if sensor/pipeline rejects HIGH_QUALITY
                (void)iDenoise->setDenoiseMode(Argus::DENOISE_MODE_FAST);
                degraded = true;
            }
            (void)iDenoise->setDenoiseStrength(clamped.denoise_strength);
        }

        auto* iEdge = Argus::interface_cast<Argus::IEdgeEnhanceSettings>(impl_->request);
        if (iEdge) {
            (void)iEdge->setEdgeEnhanceMode(
                clamped.edge_enhance_strength > 0.001f ? Argus::EDGE_ENHANCE_MODE_FAST
                                                       : Argus::EDGE_ENHANCE_MODE_OFF);
            (void)iEdge->setEdgeEnhanceStrength(clamped.edge_enhance_strength);
        }

        // RAW-domain Optical Black subtraction BEFORE isp_digital_gain & Gamma.
        // Strictly guarded by runtime-discovered native_optical_black so unknown sensors are never crushed!
        auto* iSrc = Argus::interface_cast<Argus::ISourceSettings>(iRequest->getSourceSettings());
        if (iSrc) {
            if (clamped.optical_black_enable && impl_->has_native_optical_black &&
                clamped.optical_black_delta > 1e-4f) {
                auto clamp_ob = [](float v) { return (v < 0.0f) ? 0.0f : ((v > 0.25f) ? 0.25f : v); };
                if (iSrc->setOpticalBlack(Argus::BayerTuple<float>(
                        clamp_ob(impl_->native_optical_black[0] + clamped.optical_black_delta),
                        clamp_ob(impl_->native_optical_black[1] + clamped.optical_black_delta),
                        clamp_ob(impl_->native_optical_black[2] + clamped.optical_black_delta),
                        clamp_ob(impl_->native_optical_black[3] + clamped.optical_black_delta))) == Argus::STATUS_OK) {
                    (void)iSrc->setOpticalBlackEnable(true);
                } else {
                    (void)iSrc->setOpticalBlackEnable(false);
                    degraded = true;
                }
            } else {
                (void)iSrc->setOpticalBlackEnable(false);
            }
        }

        if (impl_->supports_hw_defog) {
            auto* iDefog = Argus::interface_cast<Argus::Ext::IDeFogSettings>(impl_->request);
            if (iDefog) {
                if (clamped.defog_enable && clamped.defog_amount > 0.005f) {
                    iDefog->setDeFogEnable(true);
                    (void)iDefog->setDeFogAmount(clamped.defog_amount);
                    (void)iDefog->setDeFogQuality(0.5f);
                } else {
                    iDefog->setDeFogEnable(false);
                }
            }
        }

        log_sensor_id = impl_->profile.sensor_id;
        log_has_native_ob = impl_->has_native_optical_black;
        if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
            UMD_LOG_ERR(UMD_LOG_CONFIG, CAM_RESULT_E_IO,
                        "LibArgus repeat() failed applying ISP tuning (mode=%s dn=%.2f ee=%.2f ob=+%.4f defog=%.2f) on sensor-id=%d",
                        domain::IspDenoiseModeToStr(clamped.denoise_mode),
                        static_cast<double>(clamped.denoise_strength),
                        static_cast<double>(clamped.edge_enhance_strength),
                        static_cast<double>(clamped.optical_black_enable ? clamped.optical_black_delta : 0.0f),
                        static_cast<double>(clamped.defog_enable ? clamped.defog_amount : 0.0f),
                        log_sensor_id);
            return CAM_RESULT_E_IO;
        }
    }
    UMD_LOG(UMD_LOG_CONFIG,
            "LibArgus sensor-id=%d ISP %s tuning updated: denoise=%.2f edgeEnhance=%.2f rawOb=+%.4f(en=%d) defog=%.2f",
            log_sensor_id,
            domain::IspDenoiseModeToStr(clamped.denoise_mode),
            static_cast<double>(clamped.denoise_strength),
            static_cast<double>(clamped.edge_enhance_strength),
            static_cast<double>(clamped.optical_black_delta),
            (clamped.optical_black_enable && log_has_native_ob) ? 1 : 0,
            static_cast<double>(clamped.defog_enable ? clamped.defog_amount : 0.0f));
    return degraded ? CAM_RESULT_E_DEGRADED : CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::SetAeRegion(float norm_x, float norm_y, float box_size, float weight) {
    CAM_TRACE_SCOPE(TRACE_MASK_SCENE, "LibArgusSource::SetAeRegion");
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    if (!impl_->is_open || !impl_->capture_session || !impl_->request) {
        return CAM_RESULT_E_NOT_READY;
    }
    if (impl_->max_ae_regions == 0U) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }

    auto clamp01 = [](float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); };
    const float cx = clamp01(norm_x);
    const float cy = clamp01(norm_y);
    const float bs = (box_size < 0.05f) ? 0.05f : ((box_size > 0.80f) ? 0.80f : box_size);
    const float wt = (weight < 0.1f) ? 0.1f : ((weight > 10.0f) ? 10.0f : weight);

    const uint32_t W = impl_->sensor_mode_w > 0 ? impl_->sensor_mode_w : static_cast<uint32_t>(impl_->profile.width);
    const uint32_t H = impl_->sensor_mode_h > 0 ? impl_->sensor_mode_h : static_cast<uint32_t>(impl_->profile.height);

    // Jetson Orin ISP LAC1 hardware constraint (verified via nvargus-daemon):
    // effective LAC1 metering window after Bayer/ISP border trim MUST be >= 256x256
    // and start offsets/sizes must be 16px-aligned inside safe margins!
    constexpr uint32_t kMinLac1W = 320U;
    constexpr uint32_t kMinLac1H = 288U;
    constexpr uint32_t kBorderMargin = 16U;

    const uint32_t min_w = std::max(impl_->min_ae_region_w, kMinLac1W);
    const uint32_t min_h = std::max(impl_->min_ae_region_h, kMinLac1H);
    const uint32_t max_w = (W > 2U * kBorderMargin) ? ((W - 2U * kBorderMargin) & ~15U) : W;
    const uint32_t max_h = (H > 2U * kBorderMargin) ? ((H - 2U * kBorderMargin) & ~15U) : H;

    uint32_t rw = (static_cast<uint32_t>(std::round(static_cast<float>(W) * bs)) + 15U) & ~15U;
    uint32_t rh = (static_cast<uint32_t>(std::round(static_cast<float>(H) * bs)) + 15U) & ~15U;
    if (rw < min_w) rw = min_w;
    if (rh < min_h) rh = min_h;
    if (rw > max_w) rw = max_w;
    if (rh > max_h) rh = max_h;

    int left = static_cast<int>(std::round(cx * static_cast<float>(W))) - static_cast<int>(rw / 2U);
    int top = static_cast<int>(std::round(cy * static_cast<float>(H))) - static_cast<int>(rh / 2U);
    const int min_x = static_cast<int>(kBorderMargin);
    const int min_y = static_cast<int>(kBorderMargin);
    const int max_x = std::max(min_x, static_cast<int>(W - kBorderMargin - rw));
    const int max_y = std::max(min_y, static_cast<int>(H - kBorderMargin - rh));
    if (left < min_x) left = min_x;
    if (top < min_y) top = min_y;
    if (left > max_x) left = max_x;
    if (top > max_y) top = max_y;

    // Align start offsets to 16px boundary (prevents Orin ISP CheckStartOffset failure)
    const uint32_t uleft = static_cast<uint32_t>(left) & ~15U;
    const uint32_t utop = static_cast<uint32_t>(top) & ~15U;
    const uint32_t uright = std::min(W, uleft + rw);
    const uint32_t ubottom = std::min(H, utop + rh);

    auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
    auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
    if (!iSession || !iRequest) return CAM_RESULT_E_FAILED;
    auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(iRequest->getAutoControlSettings());
    if (!iAuto) return CAM_RESULT_E_FAILED;

    std::vector<Argus::AcRegion> regions;
    regions.emplace_back(uleft, utop, uright, ubottom, wt);
    if (iAuto->setAeRegions(regions) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_AE, CAM_RESULT_E_IO,
                    "LibArgus setAeRegions([%u,%u,%u,%u] w=%.2f) failed on sensor-id=%d",
                    uleft, utop, uright, ubottom, static_cast<double>(wt), impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_AE, CAM_RESULT_E_IO,
                    "LibArgus repeat() failed after setAeRegions on sensor-id=%d",
                    impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    impl_->has_custom_ae_region = true;
    UMD_LOG(UMD_LOG_AE,
            "LibArgus sensor-id=%d Tap-to-AE ROI applied: norm=(%.2f,%.2f,sz=%.2f,w=%.1f) -> px=[%u,%u,%u,%u]/%ux%u",
            impl_->profile.sensor_id, static_cast<double>(cx), static_cast<double>(cy),
            static_cast<double>(bs), static_cast<double>(wt),
            uleft, utop, uright, ubottom, W, H);
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::ResetAeRegion() {
    CAM_TRACE_SCOPE(TRACE_MASK_SCENE, "LibArgusSource::ResetAeRegion");
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    if (!impl_->is_open || !impl_->capture_session || !impl_->request) {
        return CAM_RESULT_E_NOT_READY;
    }
    if (!impl_->has_custom_ae_region) {
        return CAM_RESULT_SUCCESS;
    }
    auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
    auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
    if (!iSession || !iRequest) return CAM_RESULT_E_FAILED;
    auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(iRequest->getAutoControlSettings());
    if (!iAuto) return CAM_RESULT_E_FAILED;

    std::vector<Argus::AcRegion> restore_regions = impl_->default_ae_regions;
    if (restore_regions.empty()) {
        const uint32_t W = impl_->sensor_mode_w > 0 ? impl_->sensor_mode_w : static_cast<uint32_t>(impl_->profile.width);
        const uint32_t H = impl_->sensor_mode_h > 0 ? impl_->sensor_mode_h : static_cast<uint32_t>(impl_->profile.height);
        restore_regions.emplace_back(0U, 0U, W, H, 1.0f);
    }
    if (iAuto->setAeRegions(restore_regions) != Argus::STATUS_OK) {
        return CAM_RESULT_E_IO;
    }
    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        return CAM_RESULT_E_IO;
    }
    impl_->has_custom_ae_region = false;
    UMD_LOG(UMD_LOG_AE, "LibArgus sensor-id=%d Tap-to-AE ROI reset to full-frame metering",
            impl_->profile.sensor_id);
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::CaptureAebBurst(const std::vector<float>& ev_offsets,
                                          std::vector<domain::FrameBuffer>& out_frames,
                                          uint32_t timeout_ms) {
    CAM_TRACE_SCOPE(TRACE_MASK_CAPTURE, "LibArgusSource::CaptureAebBurst");
    out_frames.clear();
    if (ev_offsets.empty()) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    domain::FrameMetadata base_meta{};
    bool have_meta = false;
    {
        std::lock_guard<std::mutex> mlock(impl_->meta_mtx);
        base_meta = impl_->last_meta;
        have_meta = impl_->has_last_meta && base_meta.exposure_ns > 0;
    }
    if (!have_meta) {
        return CAM_RESULT_E_NOT_READY;
    }

    // Hold still_mtx across burst lifecycle so CloseAll() cannot destroy capture_session while
    // still_output_stream / still_frame_consumer are in use, while keeping ctrl_mtx COMPLETELY FREE
    // during one-time StillStream creation and acquireFrame() (zero 3A/EV lock contention!).
    // StillStream is kept session-persistent once created (released only on CloseAll()) so
    // nvargus-daemon never stalls preview with repeated stream creation/teardown!
    std::lock_guard<std::mutex> still_lock(impl_->still_mtx);

    uint32_t sw = 0, sh = 0;
    uint64_t frame_dur = 16666667ULL;
    Argus::Range<uint64_t> exp_rng{};
    Argus::Range<float> gain_rng{};
    Argus::Range<float> isp_rng{};
    std::vector<Argus::UniqueObj<Argus::Request>> req_objs;
    std::vector<const Argus::Request*> req_ptrs;

    // 1a. Snapshot session & sensor parameters under brief ctrl_mtx lock; create session-persistent
    //     StillStream OUTSIDE ctrl_mtx and WITHOUT waitUntilConnected(500ms) (Argus producer
    //     connects on first captureBurst submission, so pre-wait always burned 500ms!).
    Argus::ICaptureSession* iSession = nullptr;
    Argus::OutputStream* preview_stream_ptr = nullptr;
    Argus::SensorMode* active_mode_ptr = nullptr;
    int sensor_id_log = 0;
    {
        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        if (!impl_->is_open || !impl_->capture_session || !impl_->profile.enable_still_stream) {
            return CAM_RESULT_E_NOT_READY;
        }
        iSession = Argus::interface_cast<Argus::ICaptureSession>(impl_->capture_session);
        if (!iSession) return CAM_RESULT_E_FAILED;
        preview_stream_ptr = impl_->output_stream.get();
        active_mode_ptr = impl_->active_sensor_mode;
        sensor_id_log = impl_->profile.sensor_id;
        sw = impl_->still_w;
        sh = impl_->still_h;
        frame_dur = impl_->frame_dur_ns;
        exp_rng = impl_->exp_range;
        gain_rng = impl_->gain_range;
        isp_rng = impl_->isp_gain_range;
    }

    if (!impl_->still_output_stream || !impl_->still_frame_consumer) {
        CAM_TRACE_SCOPE(TRACE_MASK_CAPTURE, "Argus::CreatePersistentStillStream");
        Argus::UniqueObj<Argus::OutputStreamSettings> ss(
            iSession->createOutputStreamSettings(Argus::STREAM_TYPE_EGL));
        auto* iStillEglSet = Argus::interface_cast<Argus::IEGLOutputStreamSettings>(ss);
        if (!iStillEglSet) return CAM_RESULT_E_FAILED;
        iStillEglSet->setPixelFormat(Argus::PIXEL_FMT_YCbCr_420_888);
        iStillEglSet->setEGLDisplay(EGL_NO_DISPLAY);
        iStillEglSet->setMode(Argus::EGL_STREAM_MODE_MAILBOX);
        iStillEglSet->setResolution(Argus::Size2D<uint32_t>(sw, sh));
        iStillEglSet->setMetadataEnable(true);
        impl_->still_output_stream.reset(iSession->createOutputStream(ss.get()));
        if (!impl_->still_output_stream) {
            UMD_LOG_ERR(UMD_LOG_CAPTURE, CAM_RESULT_E_IO,
                        "createOutputStream(still) failed on sensor-id=%d",
                        sensor_id_log);
            return CAM_RESULT_E_IO;
        }
        impl_->still_frame_consumer.reset(
            EGLStream::FrameConsumer::create(impl_->still_output_stream.get()));
        if (!impl_->still_frame_consumer) {
            impl_->still_output_stream.reset();
            return CAM_RESULT_E_IO;
        }
        CAM_TRACE_COUNTER(TRACE_MASK_MEM, "StillStream_Active", 1);
        UMD_LOG(UMD_LOG_MEM,
                "LibArgus sensor-id=%d created session-persistent StillStream (%ux%u) for AEB bursts",
                sensor_id_log, sw, sh);
        // Pin & RT-protect any newly spawned EglStrmComm* thread for the StillStream
        (void)core::EnforceProcessNonKmdAffinity();
    }

    // 1b. Construct bracketed manual-exposure requests targeting BOTH session-persistent
    //     still_output_stream AND preview output_stream (keeps CAM0_Wide_KMD ticking continuously
    //     at 60fps while analog-gain-first +1.5EV allocation reserves 1.5ms VTS safety margin!).
    {
        auto clamp_wb = [](float v) { return (v < 0.5f) ? 0.5f : ((v > 8.0f) ? 8.0f : v); };

        for (size_t i = 0; i < ev_offsets.size(); ++i) {
            const float ev = ev_offsets[i];
            uint64_t exp_ns = base_meta.exposure_ns;
            float gain = base_meta.analog_gain;
            float isp_g = base_meta.isp_digital_gain;
            ComputeAebBracketExposure(
                base_meta.exposure_ns, base_meta.analog_gain, base_meta.isp_digital_gain,
                ev, exp_rng.min(), exp_rng.max(), frame_dur,
                gain_rng.min(), gain_rng.max(), isp_rng.min(), isp_rng.max(),
                exp_ns, gain, isp_g);

            Argus::UniqueObj<Argus::Request> req(iSession->createRequest(Argus::CAPTURE_INTENT_PREVIEW));
            auto* iReq = Argus::interface_cast<Argus::IRequest>(req);
            if (!iReq) return CAM_RESULT_E_FAILED;

            if (preview_stream_ptr) {
                (void)iReq->enableOutputStream(preview_stream_ptr);
            }
            if (iReq->enableOutputStream(impl_->still_output_stream.get()) != Argus::STATUS_OK) {
                return CAM_RESULT_E_IO;
            }
            // Per NVIDIA multiStream sample: disable post-processing on periodic still stream
            // so Argus does not rebuild the preview stream's internal post-processing pipeline!
            auto* iStillSettings = Argus::interface_cast<Argus::IStreamSettings>(
                iReq->getStreamSettings(impl_->still_output_stream.get()));
            if (iStillSettings) {
                (void)iStillSettings->setPostProcessingEnable(false);
            }

            auto* iSrc = Argus::interface_cast<Argus::ISourceSettings>(iReq->getSourceSettings());
            auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(iReq->getAutoControlSettings());
            if (iSrc) {
                if (active_mode_ptr) {
                    (void)iSrc->setSensorMode(active_mode_ptr);
                }
                (void)iSrc->setFrameDurationRange(Argus::Range<uint64_t>(frame_dur, frame_dur));
                (void)iSrc->setExposureTimeRange(Argus::Range<uint64_t>(exp_ns, exp_ns));
                (void)iSrc->setGainRange(Argus::Range<float>(gain, gain));
            }
            if (iAuto) {
                (void)iAuto->setAeAntibandingMode(Argus::AE_ANTIBANDING_MODE_OFF);
                (void)iAuto->setIspDigitalGainRange(Argus::Range<float>(isp_g, isp_g));
                // Lock AE during AEB bracket requests so Argus AE integrator does NOT absorb
                // -1.5EV/+1.5EV frames and cause a post-burst preview brightness spike!
                (void)iAuto->setAeLock(true);
                if (base_meta.awb_valid) {
                    (void)iAuto->setAwbLock(false);
                    (void)iAuto->setAwbMode(Argus::AWB_MODE_MANUAL);
                    (void)iAuto->setWbGains(Argus::BayerTuple<float>(
                        clamp_wb(base_meta.awb_gains[0]), clamp_wb(base_meta.awb_gains[1]),
                        clamp_wb(base_meta.awb_gains[2]), clamp_wb(base_meta.awb_gains[3])));
                    if (base_meta.ccm_valid) {
                        std::vector<float> ccm_vec(base_meta.ccm, base_meta.ccm + 9);
                        (void)iAuto->setColorCorrectionMatrixEnable(true);
                        (void)iAuto->setColorCorrectionMatrix(ccm_vec);
                    }
                }
            }
            auto* iDenoise = Argus::interface_cast<Argus::IDenoiseSettings>(req);
            if (iDenoise) {
                (void)iDenoise->setDenoiseMode(Argus::DENOISE_MODE_FAST);
                (void)iDenoise->setDenoiseStrength(0.25f);
            }
            auto* iEdge = Argus::interface_cast<Argus::IEdgeEnhanceSettings>(req);
            if (iEdge) {
                (void)iEdge->setEdgeEnhanceMode(Argus::EDGE_ENHANCE_MODE_FAST);
                (void)iEdge->setEdgeEnhanceStrength(0.50f);
            }

            UMD_LOG_VERBOSE(UMD_LOG_CAPTURE,
                            "AEB req[%zu] ev=%+.1f -> target exp=%.2fms gain=%.2fx isp=%.2fx (base exp=%.2fms g=%.2fx)",
                            i, static_cast<double>(ev),
                            static_cast<double>(exp_ns) / 1e6,
                            static_cast<double>(gain), static_cast<double>(isp_g),
                            static_cast<double>(base_meta.exposure_ns) / 1e6,
                            static_cast<double>(base_meta.analog_gain));

            req_ptrs.push_back(req.get());
            req_objs.push_back(std::move(req));
        }

        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        if (!impl_->is_open || !impl_->capture_session) {
            return CAM_RESULT_E_NOT_READY;
        }
        Argus::Status st = Argus::STATUS_OK;
        const uint32_t cap_id = iSession->captureBurst(req_ptrs, 1000000000ULL, &st);
        if (cap_id == 0U || st != Argus::STATUS_OK) {
            UMD_LOG_ERR(UMD_LOG_CAPTURE, CAM_RESULT_E_IO,
                        "LibArgus captureBurst(%zu frames) failed (status=%d)",
                        req_ptrs.size(), static_cast<int>(st));
            return CAM_RESULT_E_IO;
        }
    }

    // 2. Acquire all burst frames from session-persistent still_frame_consumer (outside ctrl_mtx!)
    auto* iStillConsumer = Argus::interface_cast<EGLStream::IFrameConsumer>(impl_->still_frame_consumer);
    if (!iStillConsumer) return CAM_RESULT_E_NOT_READY;

    const uint64_t per_frame_ns =
        static_cast<uint64_t>(std::max<uint32_t>(300U, timeout_ms / static_cast<uint32_t>(ev_offsets.size()))) * 1000000ULL;

    if (impl_->still_ring_w != sw || impl_->still_ring_h != sh) {
        std::vector<std::shared_ptr<NvBufSlot>>().swap(impl_->still_ring_pool);
        impl_->still_ring_w = sw;
        impl_->still_ring_h = sh;
    }

    for (size_t i = 0; i < ev_offsets.size(); ++i) {
        Argus::Status ast = Argus::STATUS_OK;
        Argus::UniqueObj<EGLStream::Frame> frame(iStillConsumer->acquireFrame(per_frame_ns, &ast));
        if (!frame || ast != Argus::STATUS_OK) {
            UMD_LOG_ERR(UMD_LOG_CAPTURE, CAM_RESULT_E_TIMEOUT,
                        "StillStream acquireFrame[%zu/%zu] timed out (status=%d)",
                        i + 1, ev_offsets.size(), static_cast<int>(ast));
            break;
        }
        auto* iFrame = Argus::interface_cast<EGLStream::IFrame>(frame);
        if (!iFrame) continue;

        domain::FrameMetadata meta{};
        uint64_t hw_sof_us = SteadyNowUs();
        auto* iArgusMeta = Argus::interface_cast<EGLStream::IArgusCaptureMetadata>(frame);
        if (iArgusMeta) {
            Argus::CaptureMetadata* raw_meta = iArgusMeta->getMetadata();
            auto* iMeta = Argus::interface_cast<Argus::ICaptureMetadata>(raw_meta);
            if (iMeta) {
                uint64_t tsc_sof_ns = 0ULL;
                if (impl_->supports_hw_tsc) {
                    auto* iTsc = Argus::interface_cast<Argus::Ext::ISensorTimestampTsc>(raw_meta);
                    if (iTsc) {
                        tsc_sof_ns = iTsc->getSensorSofTimestampTsc();
                    }
                }
                const uint64_t ts_ns = iMeta->getSensorTimestamp();
                hw_sof_us = SelectPreferredSofTimestampUs(
                    impl_->supports_hw_tsc, tsc_sof_ns, ts_ns, hw_sof_us,
                    false, 0ULL, frame_dur, nullptr);
                meta.exposure_ns = iMeta->getSensorExposureTime();
                meta.analog_gain = iMeta->getSensorAnalogGain();
                meta.isp_digital_gain = iMeta->getIspDigitalGain();
                meta.frame_duration_ns = iMeta->getFrameDuration();
            }
        }

        auto* iNativeBuf = Argus::interface_cast<EGLStream::NV::IImageNativeBuffer>(iFrame->getImage());
        if (!iNativeBuf) continue;

        // Reuse session-persistent mapped NvBufSlot via copyToNvBuffer (0 mmap/munmap, 0 nvmap churn!)
        std::shared_ptr<NvBufSlot> slot;
        bool fresh_slot = false;
        for (const auto& candidate : impl_->still_ring_pool) {
            if (candidate && candidate.use_count() == 1) {
                slot = candidate;
                break;
            }
        }
        if (slot) {
            if (iNativeBuf->copyToNvBuffer(slot->dmabuf_fd) != Argus::STATUS_OK) {
                continue;
            }
        } else {
            slot = std::make_shared<NvBufSlot>();
            slot->dmabuf_fd = iNativeBuf->createNvBuffer(
                Argus::Size2D<uint32_t>(sw, sh), NVBUF_COLOR_FORMAT_NV12, NVBUF_LAYOUT_PITCH);
            if (slot->dmabuf_fd == -1) continue;
            if (NvBufSurfaceFromFd(slot->dmabuf_fd, reinterpret_cast<void**>(&slot->surf)) != 0 || !slot->surf) {
                continue;
            }
            if (NvBufSurfaceMap(slot->surf, 0, -1, NVBUF_MAP_READ) != 0) continue;
            slot->mapped = true;
            const auto& p = slot->surf->surfaceList[0];
            slot->y_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[0]);
            slot->uv_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[1]);
            slot->y_pitch = p.planeParams.pitch[0];
            slot->uv_pitch = p.planeParams.pitch[1];
            if (!slot->y_ptr || !slot->uv_ptr) continue;
            fresh_slot = true;
        }
        if (NvBufSurfaceSyncForCpu(slot->surf, 0, -1) != 0) continue;
        if (fresh_slot && impl_->still_ring_pool.size() < Impl::kStillRingSize) {
            impl_->still_ring_pool.push_back(slot);
        }

        domain::FrameBuffer fb{};
        fb.camera_id = impl_->profile.id;
        fb.format = domain::PixelFormat::NV12;
        fb.width = static_cast<int>(sw);
        fb.height = static_cast<int>(sh);
        fb.stride = static_cast<int>(slot->y_pitch);
        fb.uv_stride = static_cast<int>(slot->uv_pitch);
        fb.channels = 1;
        fb.seq = i + 1;
        fb.sof_ts_us = hw_sof_us;
        fb.eof_ts_us = SteadyNowUs();
        fb.meta = meta;
        fb.ext_y_ptr = slot->y_ptr;
        fb.ext_uv_ptr = slot->uv_ptr;
        fb.dmabuf_fd = slot->dmabuf_fd;
        fb.native_owner = std::move(slot);
        fb.valid = true;

        UMD_LOG_VERBOSE(UMD_LOG_CAPTURE,
                        "StillStream AEB got[%zu] %ux%u: actual exp=%.2fms gain=%.2fx isp=%.2fx (target ev=%+.1f)",
                        i, sw, sh,
                        static_cast<double>(meta.exposure_ns) / 1e6,
                        static_cast<double>(meta.analog_gain),
                        static_cast<double>(meta.isp_digital_gain),
                        static_cast<double>(ev_offsets[i]));
        out_frames.push_back(std::move(fb));
    }

    if (out_frames.empty()) {
        return CAM_RESULT_E_TIMEOUT;
    }
    return (out_frames.size() == ev_offsets.size()) ? CAM_RESULT_SUCCESS : CAM_RESULT_E_DEGRADED;
}

}  // namespace cam::adapters::outbound
