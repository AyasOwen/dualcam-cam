#include "cam_core/adapters/libargus_source.hpp"
#include "cam_core/thread_affinity.hpp"

#include <Argus/Argus.h>
#include <Argus/Ext/DeFog.h>
#include <EGLStream/ArgusCaptureMetadata.h>
#include <EGLStream/EGLStream.h>
#include <EGLStream/NV/ImageNativeBuffer.h>
#include <nvbufsurface.h>
#include <malloc.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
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
    static constexpr size_t kNvBufRingSize = 6;  // 6-slot zero-copy ring (2 ZSL + 2 VideoQ + 1 VideoWriter + 1 in-flight = 0 overflow!)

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
    float denoise_strength{0.65f};
    float edge_enhance_strength{0.20f};
    domain::SensorIspTuning isp_tuning{};
    bool has_isp_tuning{false};
    bool supports_hw_defog{false};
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
    uint64_t seq{0};
    bool is_open{false};

    // Zero-rebuild preview-stream AEB capture tap (matched via ICaptureMetadata::getCaptureId)
    std::atomic<bool> aeb_tap_active{false};
    mutable std::mutex aeb_tap_mtx;
    std::condition_variable aeb_tap_cv;
    bool aeb_tap_armed{false};
    bool aeb_tap_burst_passed{false};
    uint32_t aeb_tap_start_cap_id{0};
    uint32_t aeb_tap_expected{0};
    std::vector<domain::FrameBuffer> aeb_tap_frames;
    std::vector<bool> aeb_tap_filled;
    uint32_t aeb_tap_filled_count{0};
    std::deque<std::pair<uint32_t, domain::FrameBuffer>> aeb_tap_pre_arm;

    // Async idle-reclaim worker for lazy high-res StillStream (eliminates synchronous teardown stall)
    static constexpr uint64_t kStillIdleReclaimUs = 5000000ULL;
    std::mutex still_reclaim_mtx;
    std::condition_variable still_reclaim_cv;
    bool still_reclaim_stop{false};
    bool still_reclaim_pending{false};
    uint64_t still_reclaim_deadline_us{0};
    std::thread still_reclaim_thread;

    ~Impl() {
        StopStillReclaimThread();
    }

    void StopStillReclaimThread() {
        {
            std::lock_guard<std::mutex> lk(still_reclaim_mtx);
            still_reclaim_stop = true;
            still_reclaim_pending = false;
        }
        still_reclaim_cv.notify_all();
        if (still_reclaim_thread.joinable()) {
            still_reclaim_thread.join();
        }
    }

    void CancelLazyStillReclaim() {
        std::lock_guard<std::mutex> lk(still_reclaim_mtx);
        still_reclaim_pending = false;
        still_reclaim_deadline_us = 0ULL;
    }

    void ScheduleLazyStillReclaim() {
        std::lock_guard<std::mutex> lk(still_reclaim_mtx);
        still_reclaim_stop = false;
        still_reclaim_pending = true;
        still_reclaim_deadline_us = SteadyNowUs() + kStillIdleReclaimUs;
        if (!still_reclaim_thread.joinable()) {
            still_reclaim_thread = std::thread([this]() {
                (void)core::PinCurrentThreadToNonSensorCores("CHI_StillRecl");
                (void)core::DemoteCurrentThreadPriority("CHI_StillRecl", 10, true);
                while (true) {
                    {
                        std::unique_lock<std::mutex> ulock(still_reclaim_mtx);
                        still_reclaim_cv.wait(ulock, [this]() {
                            return still_reclaim_stop || still_reclaim_pending;
                        });
                        if (still_reclaim_stop) break;
                        const uint64_t now_us = SteadyNowUs();
                        if (still_reclaim_deadline_us > now_us) {
                            const uint64_t wait_us = still_reclaim_deadline_us - now_us;
                            still_reclaim_cv.wait_for(
                                ulock, std::chrono::microseconds(wait_us),
                                [this]() { return still_reclaim_stop || !still_reclaim_pending; });
                            if (still_reclaim_stop) break;
                            if (!still_reclaim_pending) continue;
                            if (SteadyNowUs() < still_reclaim_deadline_us) continue;
                        }
                        still_reclaim_pending = false;
                    }
                    std::lock_guard<std::mutex> slock(still_mtx);
                    // Re-check whether a new AEB burst rescheduled/canceled reclaim while we waited
                    {
                        std::lock_guard<std::mutex> rlock(still_reclaim_mtx);
                        if (still_reclaim_stop || still_reclaim_pending) continue;
                    }
                    bool lazy_now = true;
                    int sid = 0;
                    {
                        std::lock_guard<std::mutex> clock(ctrl_mtx);
                        lazy_now = lazy_still_stream;
                        sid = profile.sensor_id;
                    }
                    if (!lazy_now || !still_output_stream) continue;
                    auto* iStillEgl = Argus::interface_cast<Argus::IEGLOutputStream>(still_output_stream);
                    if (iStillEgl) iStillEgl->disconnect();
                    still_frame_consumer.reset();
                    still_output_stream.reset();
                    CAM_TRACE_COUNTER(TRACE_MASK_MEM, "StillStream_Active", 0);
                    UMD_LOG(UMD_LOG_MEM,
                            "LibArgus sensor-id=%d asynchronously reclaimed idle lazy StillStream",
                            sid);
                }
            });
        }
        still_reclaim_cv.notify_one();
    }

    // Per-stage microsecond accumulators for UMD_LOG_PERF breakdown
    uint64_t perf_frames{0};
    uint64_t sum_meta_us{0};
    uint64_t sum_copy_nvbuf_us{0};
    uint64_t sum_sync_cpu_us{0};
    uint64_t ring_busy_allocs{0};

    void ReleaseBuffers() {
        std::vector<std::shared_ptr<NvBufSlot>>().swap(ring_pool);
        ring_cursor = 0;
    }

    void CloseAll() {
        StopStillReclaimThread();
        {
            std::lock_guard<std::mutex> tlock(aeb_tap_mtx);
            aeb_tap_active.store(false, std::memory_order_release);
            aeb_tap_burst_passed = true;
            aeb_tap_pre_arm.clear();
        }
        aeb_tap_cv.notify_all();
        std::lock_guard<std::mutex> still_lock(still_mtx);
        std::lock_guard<std::mutex> lock(ctrl_mtx);
        is_open = false;
        last_frame_eof_us = 0ULL;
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
        request.reset();
        still_frame_consumer.reset();
        still_output_stream.reset();
        frame_consumer.reset();
        output_stream.reset();
        capture_session.reset();
        active_sensor_mode = nullptr;
        (void)::malloc_trim(0);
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
    // Keep exact kNvBufRingSize=6 for <=2.1MP YUV420 (720p, 1640x1232, 1080p) -> 0% regression!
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

bool LibArgusSource::ShouldUsePreviewAebTap(bool lazy_still_stream,
                                            bool has_still_stream,
                                            uint32_t still_w,
                                            uint32_t still_h,
                                            int preview_w,
                                            int preview_h,
                                            domain::PixelFormat output_fmt) noexcept {
    if (!lazy_still_stream || has_still_stream) {
        return false;
    }
    if (output_fmt != domain::PixelFormat::NV12 || preview_w <= 0 || preview_h <= 0) {
        return false;
    }
    return (still_w == static_cast<uint32_t>(preview_w)) &&
           (still_h == static_cast<uint32_t>(preview_h));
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
    if (impl_->is_open) {
        (void)Close();
    }

    impl_->profile = profile;
    impl_->profile.pixel_format = req_fmt;
    impl_->output_format = req_fmt;
    impl_->active_ring_capacity = ComputeAdaptiveRingCapacity(profile.width, profile.height, req_fmt);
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
    // on-demand inside CaptureAebBurst() and destroyed immediately after, saving ~35-55MB RAM
    // inside nvargus-daemon during steady-state preview/zoom/video!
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
        impl_->exp_range = iMode->getExposureTimeRange();
        impl_->gain_range = iMode->getAnalogGainRange();
        impl_->isp_gain_range = iCamProps->getIspDigitalGainRange();
        impl_->raw_bit_depth = iMode->getInputBitDepth() > 0 ? iMode->getInputBitDepth() : 10U;
        impl_->supports_hw_defog = iProvider->supportsExtension(Argus::EXT_DE_FOG);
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
                "LibArgus sensor-id=%d selected mode %ux%u (preview=%dx%d still=%ux%u fmt=%s RAW%u), frame_dur=%llu ns (%.2f fps), exp=[%llu..%llu]ns gain=[%.2f..%.2f] ispGain=[%.2f..%.2f] defog=%d nativeOB=(%.4f,%.4f,%.4f,%.4f valid=%d)",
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
                static_cast<double>(impl_->native_optical_black[0]),
                static_cast<double>(impl_->native_optical_black[1]),
                static_cast<double>(impl_->native_optical_black[2]),
                static_cast<double>(impl_->native_optical_black[3]),
                impl_->has_native_optical_black ? 1 : 0);
    }

    // Configure zero-overhead hardware ISP Denoise (FAST or HIGH_QUALITY RAW BNR+3D TNR),
    // Edge-Enhance, and optional RAW Optical Black / DeFog (0% CPU/GPU, 0 MB RAM).
    {
        domain::SensorIspTuning init_t{};
        {
            std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
            if (impl_->has_isp_tuning) {
                init_t = impl_->isp_tuning;
            } else {
                init_t.denoise_mode = domain::IspDenoiseMode::FAST;
                init_t.denoise_strength = impl_->denoise_strength;
                init_t.edge_enhance_strength = impl_->edge_enhance_strength;
            }
        }
        auto* iDenoise = Argus::interface_cast<Argus::IDenoiseSettings>(impl_->request);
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
        auto* iEdge = Argus::interface_cast<Argus::IEdgeEnhanceSettings>(impl_->request);
        if (iEdge) {
            (void)iEdge->setEdgeEnhanceMode(
                init_t.edge_enhance_strength > 0.001f ? Argus::EDGE_ENHANCE_MODE_FAST
                                                      : Argus::EDGE_ENHANCE_MODE_OFF);
            (void)iEdge->setEdgeEnhanceStrength(init_t.edge_enhance_strength);
        }
        if (iSrcSettings && init_t.optical_black_enable &&
            impl_->has_native_optical_black && init_t.optical_black_delta > 1e-4f) {
            auto clamp_ob = [](float v) { return (v < 0.0f) ? 0.0f : ((v > 0.25f) ? 0.25f : v); };
            (void)iSrcSettings->setOpticalBlack(Argus::BayerTuple<float>(
                clamp_ob(impl_->native_optical_black[0] + init_t.optical_black_delta),
                clamp_ob(impl_->native_optical_black[1] + init_t.optical_black_delta),
                clamp_ob(impl_->native_optical_black[2] + init_t.optical_black_delta),
                clamp_ob(impl_->native_optical_black[3] + init_t.optical_black_delta)));
            (void)iSrcSettings->setOpticalBlackEnable(true);
        }
        if (impl_->supports_hw_defog && init_t.defog_enable && init_t.defog_amount > 0.005f) {
            auto* iDefog = Argus::interface_cast<Argus::Ext::IDeFogSettings>(impl_->request);
            if (iDefog) {
                iDefog->setDeFogEnable(true);
                (void)iDefog->setDeFogAmount(init_t.defog_amount);
                (void)iDefog->setDeFogQuality(0.5f);
            }
        }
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
        if (impl_->has_initial_seed) {
            auto* iAuto = Argus::interface_cast<Argus::IAutoControlSettings>(
                iRequest->getAutoControlSettings());
            const auto& seed = impl_->initial_seed;
            if (iSrcSettings && iAuto && seed.manual_ae) {
                const uint64_t max_exp = ComputeAutoAeMaxExposureNs(
                    impl_->exp_range.min(), impl_->exp_range.max(), impl_->frame_dur_ns);
                uint64_t exp = seed.exposure_ns;
                float gain = seed.analog_gain;
                float isp_g = seed.isp_digital_gain;
                ClampSeedPreservingExposure(
                    seed.exposure_ns, seed.analog_gain, seed.isp_digital_gain,
                    impl_->exp_range.min(), max_exp,
                    impl_->gain_range.min(), impl_->gain_range.max(),
                    impl_->isp_gain_range.min(), impl_->isp_gain_range.max(),
                    exp, gain, isp_g);
                (void)iAuto->setAeAntibandingMode(Argus::AE_ANTIBANDING_MODE_OFF);
                (void)iSrcSettings->setExposureTimeRange(Argus::Range<uint64_t>(exp, exp));
                (void)iSrcSettings->setGainRange(Argus::Range<float>(gain, gain));
                (void)iAuto->setIspDigitalGainRange(Argus::Range<float>(isp_g, isp_g));
                (void)iAuto->setAeLock(false);
                UMD_LOG(UMD_LOG_3A_SYNC,
                        "LibArgus sensor-id=%d pre-seeded initial 3A before repeat(): exp=%.2fms gain=%.2fx isp=%.2fx awb=(%.2f,%.2f)",
                        profile.sensor_id, static_cast<double>(exp) / 1e6,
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
                }
            }
        }
    }

    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO,
                    "ICaptureSession::repeat failed for sensor-id=%d", profile.sensor_id);
        impl_->CloseAll();
        return CAM_RESULT_E_IO;
    }

    auto* iEglOut = Argus::interface_cast<Argus::IEGLOutputStream>(impl_->output_stream);
    if (iEglOut) {
        (void)iEglOut->waitUntilConnected(3000000000ULL);
    }

    impl_->last_frame_eof_us = 0ULL;
    impl_->is_open = true;
    (void)core::EnforceProcessNonKmdAffinity();
    return CAM_RESULT_SUCCESS;
}

CamResult LibArgusSource::ReadFrame(domain::FrameBuffer& out_frame) {
    if (!impl_->is_open || !impl_->frame_consumer) {
        return CAM_RESULT_E_NOT_READY;
    }

    auto* iConsumer = Argus::interface_cast<EGLStream::IFrameConsumer>(impl_->frame_consumer);
    if (!iConsumer) return CAM_RESULT_E_NOT_READY;

    Argus::Status argus_status = Argus::STATUS_OK;
    Argus::UniqueObj<EGLStream::Frame> frame(
        iConsumer->acquireFrame(200000000ULL, &argus_status));  // 200ms timeout
    if (!frame || argus_status != Argus::STATUS_OK) {
        return CAM_RESULT_E_TIMEOUT;
    }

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
    const bool aeb_tap_now = impl_->aeb_tap_active.load(std::memory_order_acquire);
    uint32_t frame_cap_id = 0U;
    domain::FrameMetadata meta{};
    {
        CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::ReadMetadata");
        auto* iArgusMeta = Argus::interface_cast<EGLStream::IArgusCaptureMetadata>(frame);
        if (iArgusMeta) {
            auto* iMeta = Argus::interface_cast<Argus::ICaptureMetadata>(iArgusMeta->getMetadata());
            if (iMeta) {
                if (aeb_tap_now) {
                    frame_cap_id = iMeta->getCaptureId();
                }
                const uint64_t sensor_ts_ns = iMeta->getSensorTimestamp();
                if (sensor_ts_ns > 0) {
                    hw_sof_us = sensor_ts_ns / 1000ULL;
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
            if (impl_->ring_pool.size() < impl_->active_ring_capacity) {
                chosen = create_slot();
                if (!chosen) return CAM_RESULT_E_IO;
                impl_->ring_pool.push_back(chosen);
                fresh_created = true;
            } else {
                // Downstream consumers hold all ring slots: allocate temporary overflow slot safely
                chosen = create_slot();
                if (!chosen) return CAM_RESULT_E_IO;
                fresh_created = true;
                ++impl_->ring_busy_allocs;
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

    // Zero-rebuild preview-stream AEB tap: active ONLY for ~50-85ms during HDR AEB bursts,
    // copying only the exact captureBurst frames ([start_cap_id..start_cap_id+N-1]) into CPU NV12
    // so preview ring slots are never pinned and StillStream is never created/destroyed!
    if (aeb_tap_now && out_fmt == domain::PixelFormat::NV12 &&
        chosen->y_ptr && chosen->uv_ptr && frame_cap_id > 0U) {
        bool need_copy = false;
        bool is_pre_arm = false;
        size_t target_idx = 0U;
        bool notify_passed = false;
        {
            std::lock_guard<std::mutex> tlock(impl_->aeb_tap_mtx);
            if (impl_->aeb_tap_active.load(std::memory_order_relaxed)) {
                if (!impl_->aeb_tap_armed) {
                    need_copy = true;
                    is_pre_arm = true;
                } else if (frame_cap_id >= impl_->aeb_tap_start_cap_id &&
                           frame_cap_id < impl_->aeb_tap_start_cap_id + impl_->aeb_tap_expected) {
                    target_idx = static_cast<size_t>(frame_cap_id - impl_->aeb_tap_start_cap_id);
                    if (target_idx < impl_->aeb_tap_filled.size() && !impl_->aeb_tap_filled[target_idx]) {
                        need_copy = true;
                    }
                } else if (frame_cap_id >= impl_->aeb_tap_start_cap_id + impl_->aeb_tap_expected) {
                    impl_->aeb_tap_burst_passed = true;
                    notify_passed = true;
                }
            }
        }
        if (notify_passed) {
            impl_->aeb_tap_cv.notify_all();
        }
        if (need_copy) {
            domain::FrameBuffer fb{};
            fb.camera_id = impl_->profile.id;
            fb.format = domain::PixelFormat::NV12;
            fb.width = static_cast<int>(w);
            fb.height = static_cast<int>(h);
            fb.stride = static_cast<int>(w);
            fb.uv_stride = static_cast<int>(w);
            fb.channels = 1;
            fb.seq = is_pre_arm ? frame_cap_id : (target_idx + 1U);
            fb.sof_ts_us = hw_sof_us;
            fb.eof_ts_us = eof_us;
            fb.meta = meta;
            const size_t y_plane_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
            const size_t uv_rows = static_cast<size_t>(h) / 2U;
            fb.data.resize(y_plane_bytes + static_cast<size_t>(w) * uv_rows);
            uint8_t* y_dst = fb.data.data();
            if (chosen->y_pitch == w) {
                std::memcpy(y_dst, chosen->y_ptr, y_plane_bytes);
            } else {
                for (uint32_t row = 0; row < h; ++row) {
                    std::memcpy(y_dst + static_cast<size_t>(row) * w,
                                chosen->y_ptr + static_cast<size_t>(row) * chosen->y_pitch, w);
                }
            }
            uint8_t* uv_dst = y_dst + y_plane_bytes;
            if (chosen->uv_pitch == w) {
                std::memcpy(uv_dst, chosen->uv_ptr, static_cast<size_t>(w) * uv_rows);
            } else {
                for (size_t row = 0; row < uv_rows; ++row) {
                    std::memcpy(uv_dst + row * w,
                                chosen->uv_ptr + row * chosen->uv_pitch, w);
                }
            }
            fb.valid = true;

            bool notify_done = false;
            {
                std::lock_guard<std::mutex> tlock(impl_->aeb_tap_mtx);
                if (impl_->aeb_tap_active.load(std::memory_order_relaxed)) {
                    if (!impl_->aeb_tap_armed) {
                        if (impl_->aeb_tap_pre_arm.size() >= 8U) {
                            impl_->aeb_tap_pre_arm.pop_front();
                        }
                        impl_->aeb_tap_pre_arm.emplace_back(frame_cap_id, std::move(fb));
                    } else if (frame_cap_id >= impl_->aeb_tap_start_cap_id &&
                               frame_cap_id < impl_->aeb_tap_start_cap_id + impl_->aeb_tap_expected) {
                        const size_t idx = static_cast<size_t>(frame_cap_id - impl_->aeb_tap_start_cap_id);
                        if (idx < impl_->aeb_tap_filled.size() && !impl_->aeb_tap_filled[idx]) {
                            fb.seq = idx + 1U;
                            impl_->aeb_tap_frames[idx] = std::move(fb);
                            impl_->aeb_tap_filled[idx] = true;
                            ++impl_->aeb_tap_filled_count;
                            if (impl_->aeb_tap_filled_count >= impl_->aeb_tap_expected) {
                                notify_done = true;
                            }
                        }
                    }
                }
            }
            if (notify_done) {
                impl_->aeb_tap_cv.notify_all();
            }
        }
    }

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
    return impl_->is_open;
}

bool LibArgusSource::SupportsStillStream() const {
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    return impl_->profile.enable_still_stream;
}

void LibArgusSource::SetLazyStillStream(bool enable) {
    impl_->CancelLazyStillReclaim();
    std::lock_guard<std::mutex> still_lock(impl_->still_mtx);
    std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
    impl_->lazy_still_stream = enable;
    if (enable && impl_->still_output_stream) {
        auto* iStillEgl = Argus::interface_cast<Argus::IEGLOutputStream>(impl_->still_output_stream);
        if (iStillEgl) iStillEgl->disconnect();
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

    bool degraded = false;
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

    if (iSession->repeat(impl_->request.get()) != Argus::STATUS_OK) {
        UMD_LOG_ERR(UMD_LOG_CONFIG, CAM_RESULT_E_IO,
                    "LibArgus repeat() failed applying ISP tuning (mode=%s dn=%.2f ee=%.2f ob=+%.4f defog=%.2f) on sensor-id=%d",
                    domain::IspDenoiseModeToStr(clamped.denoise_mode),
                    static_cast<double>(clamped.denoise_strength),
                    static_cast<double>(clamped.edge_enhance_strength),
                    static_cast<double>(clamped.optical_black_enable ? clamped.optical_black_delta : 0.0f),
                    static_cast<double>(clamped.defog_enable ? clamped.defog_amount : 0.0f),
                    impl_->profile.sensor_id);
        return CAM_RESULT_E_IO;
    }
    UMD_LOG(UMD_LOG_CONFIG,
            "LibArgus sensor-id=%d ISP %s tuning updated: denoise=%.2f edgeEnhance=%.2f rawOb=+%.4f(en=%d) defog=%.2f",
            impl_->profile.sensor_id,
            domain::IspDenoiseModeToStr(clamped.denoise_mode),
            static_cast<double>(clamped.denoise_strength),
            static_cast<double>(clamped.edge_enhance_strength),
            static_cast<double>(clamped.optical_black_delta),
            (clamped.optical_black_enable && impl_->has_native_optical_black) ? 1 : 0,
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
    // during stream setup, frame wait, and idle-reclaim scheduling (zero 3A/EV lock contention!).
    impl_->CancelLazyStillReclaim();
    std::lock_guard<std::mutex> still_lock(impl_->still_mtx);

    uint32_t sw = 0, sh = 0;
    int preview_w = 0, preview_h = 0;
    domain::PixelFormat out_fmt = domain::PixelFormat::NV12;
    bool lazy_still = true;
    uint64_t frame_dur = 16666667ULL;
    Argus::Range<uint64_t> exp_rng{};
    Argus::Range<float> gain_rng{};
    Argus::Range<float> isp_rng{};
    domain::SensorIspTuning active_isp{};
    bool has_native_ob = false;
    float native_ob[4]{0.0f, 0.0f, 0.0f, 0.0f};
    bool supports_defog = false;
    std::vector<Argus::UniqueObj<Argus::Request>> req_objs;
    std::vector<const Argus::Request*> req_ptrs;

    // 1a. Snapshot session, sensor & active ISP parameters under brief ctrl_mtx lock.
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
        preview_w = impl_->profile.width;
        preview_h = impl_->profile.height;
        out_fmt = impl_->output_format;
        lazy_still = impl_->lazy_still_stream;
        frame_dur = impl_->frame_dur_ns;
        exp_rng = impl_->exp_range;
        gain_rng = impl_->gain_range;
        isp_rng = impl_->isp_gain_range;
        if (impl_->has_isp_tuning) {
            active_isp = impl_->isp_tuning;
        } else {
            active_isp.denoise_mode = domain::IspDenoiseMode::FAST;
            active_isp.denoise_strength = impl_->denoise_strength;
            active_isp.edge_enhance_strength = impl_->edge_enhance_strength;
        }
        has_native_ob = impl_->has_native_optical_black;
        for (int c = 0; c < 4; ++c) native_ob[c] = impl_->native_optical_black[c];
        supports_defog = impl_->supports_hw_defog;
    }

    const bool use_preview_tap =
        (preview_stream_ptr != nullptr) &&
        ShouldUsePreviewAebTap(lazy_still,
                               static_cast<bool>(impl_->still_output_stream && impl_->still_frame_consumer),
                               sw, sh, preview_w, preview_h, out_fmt);

    if (!use_preview_tap && (!impl_->still_output_stream || !impl_->still_frame_consumer)) {
        CAM_TRACE_SCOPE(TRACE_MASK_CAPTURE, "Argus::CreateLazyStillStream");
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
                        "createOutputStream(lazy_still) failed on sensor-id=%d",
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
        UMD_LOG(UMD_LOG_MEM, "LibArgus sensor-id=%d created reusable lazy StillStream (%ux%u) for AEB burst",
                sensor_id_log, sw, sh);
    }

    // Async idle-reclaim guard for high-res lazy StillStream (never blocks CaptureAebBurst exit!)
    struct AsyncLazyStillGuard {
        Impl* impl{nullptr};
        bool schedule_reclaim{false};
        ~AsyncLazyStillGuard() {
            if (impl && schedule_reclaim && impl->still_output_stream) {
                impl->ScheduleLazyStillReclaim();
            }
        }
    } async_still_guard{impl_.get(), !use_preview_tap && lazy_still};

    // RAII cleanup for preview-stream AEB tap so aeb_tap_active is ALWAYS cleared on every exit path.
    struct PreviewTapGuard {
        Impl* impl{nullptr};
        bool active{false};
        ~PreviewTapGuard() {
            if (!impl || !active) return;
            std::lock_guard<std::mutex> tlock(impl->aeb_tap_mtx);
            impl->aeb_tap_active.store(false, std::memory_order_release);
            impl->aeb_tap_armed = false;
            impl->aeb_tap_burst_passed = false;
            impl->aeb_tap_expected = 0U;
            impl->aeb_tap_filled_count = 0U;
            impl->aeb_tap_frames.clear();
            impl->aeb_tap_filled.clear();
            impl->aeb_tap_pre_arm.clear();
        }
    } tap_guard{impl_.get(), false};

    // 1b. Construct bracketed manual-exposure requests mirroring the active repeating request's
    //     stream & ISP graph (zero 3D-TNR rebuild, zero VTS stretch, zero 60fps preview gap!).
    uint32_t burst_cap_id = 0U;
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
            if (!use_preview_tap) {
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
                if (active_isp.optical_black_enable && has_native_ob && active_isp.optical_black_delta > 1e-4f) {
                    auto clamp_ob = [](float v) { return (v < 0.0f) ? 0.0f : ((v > 0.25f) ? 0.25f : v); };
                    (void)iSrc->setOpticalBlack(Argus::BayerTuple<float>(
                        clamp_ob(native_ob[0] + active_isp.optical_black_delta),
                        clamp_ob(native_ob[1] + active_isp.optical_black_delta),
                        clamp_ob(native_ob[2] + active_isp.optical_black_delta),
                        clamp_ob(native_ob[3] + active_isp.optical_black_delta)));
                    (void)iSrc->setOpticalBlackEnable(true);
                }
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
            // Mirror active repeating ISP Denoise / EdgeEnhance mode so Orin HW ISP never
            // flushes or rebuilds its 3D-TNR pipeline across AEB burst entry/exit!
            auto* iDenoise = Argus::interface_cast<Argus::IDenoiseSettings>(req);
            if (iDenoise) {
                Argus::DenoiseMode dm = Argus::DENOISE_MODE_OFF;
                if (active_isp.denoise_strength > 0.001f &&
                    active_isp.denoise_mode != domain::IspDenoiseMode::OFF) {
                    dm = (active_isp.denoise_mode == domain::IspDenoiseMode::HIGH_QUALITY ||
                          active_isp.denoise_mode == domain::IspDenoiseMode::AUTO)
                             ? Argus::DENOISE_MODE_HIGH_QUALITY
                             : Argus::DENOISE_MODE_FAST;
                }
                (void)iDenoise->setDenoiseMode(dm);
                (void)iDenoise->setDenoiseStrength(active_isp.denoise_strength);
            }
            auto* iEdge = Argus::interface_cast<Argus::IEdgeEnhanceSettings>(req);
            if (iEdge) {
                (void)iEdge->setEdgeEnhanceMode(
                    active_isp.edge_enhance_strength > 0.001f ? Argus::EDGE_ENHANCE_MODE_FAST
                                                              : Argus::EDGE_ENHANCE_MODE_OFF);
                (void)iEdge->setEdgeEnhanceStrength(active_isp.edge_enhance_strength);
            }
            if (supports_defog) {
                auto* iDefog = Argus::interface_cast<Argus::Ext::IDeFogSettings>(req);
                if (iDefog) {
                    if (active_isp.defog_enable && active_isp.defog_amount > 0.005f) {
                        iDefog->setDeFogEnable(true);
                        (void)iDefog->setDeFogAmount(active_isp.defog_amount);
                        (void)iDefog->setDeFogQuality(0.5f);
                    } else {
                        iDefog->setDeFogEnable(false);
                    }
                }
            }

            UMD_LOG_VERBOSE(UMD_LOG_CAPTURE,
                            "AEB req[%zu] ev=%+.1f -> target exp=%.2fms gain=%.2fx isp=%.2fx (base exp=%.2fms g=%.2fx, path=%s)",
                            i, static_cast<double>(ev),
                            static_cast<double>(exp_ns) / 1e6,
                            static_cast<double>(gain), static_cast<double>(isp_g),
                            static_cast<double>(base_meta.exposure_ns) / 1e6,
                            static_cast<double>(base_meta.analog_gain),
                            use_preview_tap ? "preview_tap" : "still_stream");

            req_ptrs.push_back(req.get());
            req_objs.push_back(std::move(req));
        }

        if (use_preview_tap) {
            std::lock_guard<std::mutex> tlock(impl_->aeb_tap_mtx);
            impl_->aeb_tap_armed = false;
            impl_->aeb_tap_burst_passed = false;
            impl_->aeb_tap_start_cap_id = 0U;
            impl_->aeb_tap_expected = static_cast<uint32_t>(ev_offsets.size());
            impl_->aeb_tap_frames.assign(ev_offsets.size(), domain::FrameBuffer{});
            impl_->aeb_tap_filled.assign(ev_offsets.size(), false);
            impl_->aeb_tap_filled_count = 0U;
            impl_->aeb_tap_pre_arm.clear();
            impl_->aeb_tap_active.store(true, std::memory_order_release);
            tap_guard.active = true;
        }

        std::lock_guard<std::mutex> lock(impl_->ctrl_mtx);
        if (!impl_->is_open || !impl_->capture_session) {
            return CAM_RESULT_E_NOT_READY;
        }
        Argus::Status st = Argus::STATUS_OK;
        burst_cap_id = iSession->captureBurst(req_ptrs, 1000000000ULL, &st);
        if (burst_cap_id == 0U || st != Argus::STATUS_OK) {
            UMD_LOG_ERR(UMD_LOG_CAPTURE, CAM_RESULT_E_IO,
                        "LibArgus captureBurst(%zu frames) failed (status=%d)",
                        req_ptrs.size(), static_cast<int>(st));
            return CAM_RESULT_E_IO;
        }
    }

    // 2a. Zero-rebuild Preview-Stream AEB Tap path (same-resolution NV12, 0 OutputStream churn!)
    if (use_preview_tap) {
        const uint64_t frame_ms = std::max<uint64_t>(16ULL, (frame_dur + 999999ULL) / 1000000ULL);
        const uint32_t wait_ms = std::min<uint32_t>(
            timeout_ms,
            std::max<uint32_t>(600U, static_cast<uint32_t>(frame_ms * ev_offsets.size() * 6ULL)));
        std::unique_lock<std::mutex> tlock(impl_->aeb_tap_mtx);
        impl_->aeb_tap_start_cap_id = burst_cap_id;
        impl_->aeb_tap_armed = true;
        // Harvest any frames captured by ReadFrame() between captureBurst() submission and arming
        for (auto& item : impl_->aeb_tap_pre_arm) {
            const uint32_t cid = item.first;
            if (cid >= burst_cap_id && cid < burst_cap_id + impl_->aeb_tap_expected) {
                const size_t idx = static_cast<size_t>(cid - burst_cap_id);
                if (idx < impl_->aeb_tap_filled.size() && !impl_->aeb_tap_filled[idx]) {
                    item.second.seq = idx + 1U;
                    impl_->aeb_tap_frames[idx] = std::move(item.second);
                    impl_->aeb_tap_filled[idx] = true;
                    ++impl_->aeb_tap_filled_count;
                }
            } else if (cid >= burst_cap_id + impl_->aeb_tap_expected) {
                impl_->aeb_tap_burst_passed = true;
            }
        }
        impl_->aeb_tap_pre_arm.clear();

        (void)impl_->aeb_tap_cv.wait_for(
            tlock, std::chrono::milliseconds(wait_ms), [&]() {
                return impl_->aeb_tap_filled_count >= impl_->aeb_tap_expected ||
                       impl_->aeb_tap_burst_passed ||
                       !impl_->aeb_tap_active.load(std::memory_order_relaxed);
            });

        for (size_t i = 0; i < ev_offsets.size(); ++i) {
            if (i < impl_->aeb_tap_filled.size() && impl_->aeb_tap_filled[i]) {
                domain::FrameBuffer fb = std::move(impl_->aeb_tap_frames[i]);
                UMD_LOG_VERBOSE(UMD_LOG_CAPTURE,
                                "StillStream AEB got[%zu] %ux%u: actual exp=%.2fms gain=%.2fx isp=%.2fx (target ev=%+.1f)",
                                i, sw, sh,
                                static_cast<double>(fb.meta.exposure_ns) / 1e6,
                                static_cast<double>(fb.meta.analog_gain),
                                static_cast<double>(fb.meta.isp_digital_gain),
                                static_cast<double>(ev_offsets[i]));
                out_frames.push_back(std::move(fb));
            }
        }
        if (out_frames.empty()) {
            return CAM_RESULT_E_TIMEOUT;
        }
        return (out_frames.size() == ev_offsets.size()) ? CAM_RESULT_SUCCESS : CAM_RESULT_E_DEGRADED;
    }

    // 2b. Dedicated StillStream path (high-res still > preview or eager StillStream)
    auto* iStillConsumer = Argus::interface_cast<EGLStream::IFrameConsumer>(impl_->still_frame_consumer);
    if (!iStillConsumer) return CAM_RESULT_E_NOT_READY;

    const uint64_t per_frame_ns =
        static_cast<uint64_t>(std::max<uint32_t>(300U, timeout_ms / static_cast<uint32_t>(ev_offsets.size()))) * 1000000ULL;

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
            auto* iMeta = Argus::interface_cast<Argus::ICaptureMetadata>(iArgusMeta->getMetadata());
            if (iMeta) {
                const uint64_t ts_ns = iMeta->getSensorTimestamp();
                if (ts_ns > 0) hw_sof_us = ts_ns / 1000ULL;
                meta.exposure_ns = iMeta->getSensorExposureTime();
                meta.analog_gain = iMeta->getSensorAnalogGain();
                meta.isp_digital_gain = iMeta->getIspDigitalGain();
                meta.frame_duration_ns = iMeta->getFrameDuration();
            }
        }

        auto* iNativeBuf = Argus::interface_cast<EGLStream::NV::IImageNativeBuffer>(iFrame->getImage());
        if (!iNativeBuf) continue;

        auto slot = std::make_shared<NvBufSlot>();
        slot->dmabuf_fd = iNativeBuf->createNvBuffer(
            Argus::Size2D<uint32_t>(sw, sh), NVBUF_COLOR_FORMAT_NV12, NVBUF_LAYOUT_PITCH);
        if (slot->dmabuf_fd == -1) continue;
        if (NvBufSurfaceFromFd(slot->dmabuf_fd, reinterpret_cast<void**>(&slot->surf)) != 0 || !slot->surf) {
            continue;
        }
        if (NvBufSurfaceMap(slot->surf, 0, -1, NVBUF_MAP_READ) != 0) continue;
        slot->mapped = true;
        if (NvBufSurfaceSyncForCpu(slot->surf, 0, -1) != 0) continue;

        const auto& p = slot->surf->surfaceList[0];
        slot->y_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[0]);
        slot->uv_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[1]);
        slot->y_pitch = p.planeParams.pitch[0];
        slot->uv_pitch = p.planeParams.pitch[1];
        if (!slot->y_ptr || !slot->uv_ptr) continue;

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
