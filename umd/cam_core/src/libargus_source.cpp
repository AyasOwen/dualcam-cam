#include "cam_core/adapters/libargus_source.hpp"

#include <Argus/Argus.h>
#include <EGLStream/ArgusCaptureMetadata.h>
#include <EGLStream/EGLStream.h>
#include <EGLStream/NV/ImageNativeBuffer.h>
#include <nvbufsurface.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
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
    uint32_t y_pitch{0};
    uint32_t uv_pitch{0};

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
    static constexpr size_t kNvBufRingSize = 8;

    domain::CameraProfile profile{};
    mutable std::mutex ctrl_mtx;
    Argus::UniqueObj<Argus::CaptureSession> capture_session;
    Argus::UniqueObj<Argus::OutputStream> output_stream;
    Argus::UniqueObj<EGLStream::FrameConsumer> frame_consumer;
    Argus::UniqueObj<Argus::Request> request;
    Argus::Range<uint64_t> exp_range{100000ULL, 16666667ULL};
    Argus::Range<float> gain_range{1.0f, 16.0f};
    Argus::Range<float> isp_gain_range{1.0f, 8.0f};
    uint64_t frame_dur_ns{16666667ULL};
    uint32_t sensor_mode_w{1280};
    uint32_t sensor_mode_h{720};
    uint32_t min_ae_region_w{64};
    uint32_t min_ae_region_h{64};
    uint32_t max_ae_regions{1};
    std::vector<Argus::AcRegion> default_ae_regions;
    bool has_custom_ae_region{false};
    bool has_ev_comp{false};
    float last_ev_comp{0.0f};
    bool has_initial_seed{false};
    domain::Sensor3AControl initial_seed{};

    // Zero-copy Pitch-Linear NvBufSurface hardware ring pool (shared via ref-counted FrameBuffer::native_owner)
    std::vector<std::shared_ptr<NvBufSlot>> ring_pool;
    size_t ring_cursor{0};
    uint64_t seq{0};
    bool is_open{false};

    // Per-stage microsecond accumulators for UMD_LOG_PERF breakdown
    uint64_t perf_frames{0};
    uint64_t sum_meta_us{0};
    uint64_t sum_copy_nvbuf_us{0};
    uint64_t sum_sync_cpu_us{0};
    uint64_t ring_busy_allocs{0};

    void ReleaseBuffers() {
        ring_pool.clear();
        ring_cursor = 0;
    }

    void CloseAll() {
        std::lock_guard<std::mutex> lock(ctrl_mtx);
        is_open = false;
        if (capture_session) {
            auto* iSession = Argus::interface_cast<Argus::ICaptureSession>(capture_session);
            if (iSession) {
                iSession->stopRepeat();
                (void)iSession->waitForIdle(2000000000ULL);
            }
        }
        if (output_stream) {
            auto* iEgl = Argus::interface_cast<Argus::IEGLOutputStream>(output_stream);
            if (iEgl) iEgl->disconnect();
        }
        ReleaseBuffers();
        request.reset();
        frame_consumer.reset();
        output_stream.reset();
        capture_session.reset();
    }
};

LibArgusSource::LibArgusSource() : impl_(std::make_unique<Impl>()) {}

LibArgusSource::~LibArgusSource() {
    (void)Close();
}

CamResult LibArgusSource::Open(const domain::CameraProfile& profile) {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "LibArgusSource::Open");
    if (impl_->is_open) {
        (void)Close();
    }

    impl_->profile = profile;
    impl_->seq = 0;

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

    // Create headless EGLStream output (no X11 display needed) with per-frame metadata enabled
    Argus::UniqueObj<Argus::OutputStreamSettings> stream_settings(
        iSession->createOutputStreamSettings(Argus::STREAM_TYPE_EGL));
    auto* iEglSettings = Argus::interface_cast<Argus::IEGLOutputStreamSettings>(stream_settings);
    if (!iEglSettings) {
        impl_->CloseAll();
        return CAM_RESULT_E_FAILED;
    }

    iEglSettings->setPixelFormat(Argus::PIXEL_FMT_YCbCr_420_888);
    iEglSettings->setEGLDisplay(EGL_NO_DISPLAY);
    iEglSettings->setResolution(Argus::Size2D<uint32_t>(
        static_cast<uint32_t>(profile.width), static_cast<uint32_t>(profile.height)));
    iEglSettings->setMetadataEnable(true);

    impl_->output_stream.reset(iSession->createOutputStream(stream_settings.get()));
    if (!impl_->output_stream) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "createOutputStream failed");
        impl_->CloseAll();
        return CAM_RESULT_E_IO;
    }

    impl_->frame_consumer.reset(EGLStream::FrameConsumer::create(impl_->output_stream.get()));
    if (!impl_->frame_consumer) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "EGLStream::FrameConsumer::create failed");
        impl_->CloseAll();
        return CAM_RESULT_E_IO;
    }

    impl_->request.reset(iSession->createRequest(Argus::CAPTURE_INTENT_PREVIEW));
    auto* iRequest = Argus::interface_cast<Argus::IRequest>(impl_->request);
    if (!iRequest) {
        impl_->CloseAll();
        return CAM_RESULT_E_FAILED;
    }
    iRequest->enableOutputStream(impl_->output_stream.get());

    // Pick best matching sensor mode for requested resolution & FPS
    std::vector<Argus::SensorMode*> modes;
    iCamProps->getBasicSensorModes(&modes);
    Argus::SensorMode* chosen_mode = nullptr;
    const uint64_t target_dur_ns =
        profile.fps > 0 ? (1000000000ULL / static_cast<uint64_t>(profile.fps)) : 33333333ULL;

    for (auto* m : modes) {
        auto* iMode = Argus::interface_cast<Argus::ISensorMode>(m);
        if (!iMode) continue;
        const auto res = iMode->getResolution();
        const auto dur = iMode->getFrameDurationRange();
        if (static_cast<int>(res.width()) == profile.width &&
            static_cast<int>(res.height()) == profile.height &&
            dur.min() <= target_dur_ns + 500000ULL) {
            chosen_mode = m;
            break;
        }
    }
    if (!chosen_mode && !modes.empty()) {
        // Fallback: pick fastest mode supporting >= requested resolution
        for (auto* m : modes) {
            auto* iMode = Argus::interface_cast<Argus::ISensorMode>(m);
            if (!iMode) continue;
            const auto res = iMode->getResolution();
            if (static_cast<int>(res.width()) >= profile.width &&
                static_cast<int>(res.height()) >= profile.height) {
                chosen_mode = m;
            }
        }
        if (!chosen_mode) chosen_mode = modes.back();
    }

    auto* iSrcSettings = Argus::interface_cast<Argus::ISourceSettings>(iRequest->getSourceSettings());
    if (iSrcSettings && chosen_mode) {
        auto* iMode = Argus::interface_cast<Argus::ISensorMode>(chosen_mode);
        iSrcSettings->setSensorMode(chosen_mode);
        const auto dur_range = iMode->getFrameDurationRange();
        uint64_t clamped_dur = target_dur_ns;
        if (clamped_dur < dur_range.min()) clamped_dur = dur_range.min();
        if (clamped_dur > dur_range.max()) clamped_dur = dur_range.max();
        impl_->frame_dur_ns = clamped_dur;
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
        iSrcSettings->setFrameDurationRange(Argus::Range<uint64_t>(clamped_dur, clamped_dur));
        UMD_LOG(UMD_LOG_STREAM,
                "LibArgus sensor-id=%d selected mode %ux%u, frame_dur=%llu ns (%.2f fps), exp=[%llu..%llu]ns gain=[%.2f..%.2f]",
                profile.sensor_id, iMode->getResolution().width(), iMode->getResolution().height(),
                static_cast<unsigned long long>(clamped_dur),
                1e9 / static_cast<double>(clamped_dur),
                static_cast<unsigned long long>(impl_->exp_range.min()),
                static_cast<unsigned long long>(impl_->exp_range.max()),
                impl_->gain_range.min(), impl_->gain_range.max());
    }

    // Configure zero-overhead hardware ISP FAST Denoise + FAST Edge Enhancement
    // (pure hardware registers on Orin ISP: 0% CPU/GPU, 0 MB RAM, no FPS impact).
    {
        auto* iDenoise = Argus::interface_cast<Argus::IDenoiseSettings>(impl_->request);
        if (iDenoise) {
            (void)iDenoise->setDenoiseMode(Argus::DENOISE_MODE_FAST);
            (void)iDenoise->setDenoiseStrength(0.25f);
        }
        auto* iEdge = Argus::interface_cast<Argus::IEdgeEnhanceSettings>(impl_->request);
        if (iEdge) {
            (void)iEdge->setEdgeEnhanceMode(Argus::EDGE_ENHANCE_MODE_FAST);
            (void)iEdge->setEdgeEnhanceStrength(0.50f);
        }
    }

    // Set 50Hz antibanding upfront so auto-AE boots directly on 10ms mains grid
    // instead of starting at 16.67ms and stepping ~1s later during SINGLE_TELE -> DUAL_SYNC!
    {
        auto* iAutoInit = Argus::interface_cast<Argus::IAutoControlSettings>(
            iRequest->getAutoControlSettings());
        if (iAutoInit) {
            (void)iAutoInit->setAeAntibandingMode(Argus::AE_ANTIBANDING_MODE_50HZ);
            impl_->default_ae_regions.clear();
            (void)iAutoInit->getAeRegions(&impl_->default_ae_regions);
            impl_->has_custom_ae_region = false;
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
                uint64_t max_exp = impl_->exp_range.max();
                if (impl_->frame_dur_ns > 500000ULL && max_exp > impl_->frame_dur_ns - 500000ULL) {
                    max_exp = impl_->frame_dur_ns - 500000ULL;
                }
                uint64_t exp = seed.exposure_ns;
                if (exp < impl_->exp_range.min()) exp = impl_->exp_range.min();
                if (exp > max_exp) exp = max_exp;
                float gain = seed.analog_gain;
                if (gain < impl_->gain_range.min()) gain = impl_->gain_range.min();
                if (gain > impl_->gain_range.max()) gain = impl_->gain_range.max();
                float isp_g = seed.isp_digital_gain;
                if (isp_g < impl_->isp_gain_range.min()) isp_g = impl_->isp_gain_range.min();
                if (isp_g > impl_->isp_gain_range.max()) isp_g = impl_->isp_gain_range.max();
                (void)iSrcSettings->setExposureTimeRange(Argus::Range<uint64_t>(exp, exp));
                (void)iSrcSettings->setGainRange(Argus::Range<float>(gain, gain));
                (void)iAuto->setIspDigitalGainRange(Argus::Range<float>(isp_g, isp_g));
                (void)iAuto->setAeLock(false);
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
            UMD_LOG(UMD_LOG_3A_SYNC,
                    "LibArgus sensor-id=%d pre-seeded initial 3A before repeat(): exp=%.2fms gain=%.2fx awb=(%.2f,%.2f)",
                    profile.sensor_id, static_cast<double>(seed.exposure_ns) / 1e6,
                    seed.analog_gain, seed.awb_gains[0], seed.awb_gains[3]);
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

    impl_->is_open = true;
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
            auto* iMeta = Argus::interface_cast<Argus::ICaptureMetadata>(iArgusMeta->getMetadata());
            if (iMeta) {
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

                std::vector<float> ccm;
                if (iMeta->getColorCorrectionMatrix(&ccm) == Argus::STATUS_OK && ccm.size() == 9U) {
                    for (size_t i = 0; i < 9U; ++i) meta.ccm[i] = ccm[i];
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

    auto create_slot = [&]() -> std::shared_ptr<NvBufSlot> {
        auto slot = std::make_shared<NvBufSlot>();
        slot->dmabuf_fd = iNativeBuf->createNvBuffer(
            Argus::Size2D<uint32_t>(w, h),
            NVBUF_COLOR_FORMAT_NV12,
            NVBUF_LAYOUT_PITCH);
        if (slot->dmabuf_fd == -1) {
            UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "createNvBuffer(NV12_PITCH) failed");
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
        slot->uv_ptr = static_cast<const uint8_t*>(p.mappedAddr.addr[1]);
        slot->y_pitch = p.planeParams.pitch[0];
        slot->uv_pitch = p.planeParams.pitch[1];
        if (!slot->y_ptr || !slot->uv_ptr) return nullptr;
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
            if (impl_->ring_pool.size() < Impl::kNvBufRingSize) {
                chosen = create_slot();
                if (!chosen) return CAM_RESULT_E_IO;
                impl_->ring_pool.push_back(chosen);
                fresh_created = true;
            } else {
                // Downstream consumers hold all 8 ring slots: allocate temporary overflow slot safely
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

    impl_->sum_meta_us += (t_meta1 - t_meta0);
    impl_->sum_copy_nvbuf_us += (t_copy1 - t_meta1);
    impl_->sum_sync_cpu_us += (t_sync1 - t_copy1);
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
                impl_->ring_pool.size(), Impl::kNvBufRingSize,
                static_cast<unsigned long long>(impl_->ring_busy_allocs),
                chosen->y_pitch, chosen->uv_pitch);
        impl_->perf_frames = 0;
        impl_->sum_meta_us = 0;
        impl_->sum_copy_nvbuf_us = 0;
        impl_->sum_sync_cpu_us = 0;
    }

    out_frame.camera_id = impl_->profile.id;
    out_frame.format = domain::PixelFormat::NV12;
    out_frame.width = static_cast<int>(w);
    out_frame.height = static_cast<int>(h);
    out_frame.stride = static_cast<int>(chosen->y_pitch);
    out_frame.uv_stride = static_cast<int>(chosen->uv_pitch);
    out_frame.channels = 1;
    out_frame.seq = ++impl_->seq;
    out_frame.sof_ts_us = hw_sof_us;
    out_frame.eof_ts_us = eof_us;
    out_frame.meta = meta;
    out_frame.ext_y_ptr = chosen->y_ptr;
    out_frame.ext_uv_ptr = chosen->uv_ptr;
    out_frame.dmabuf_fd = chosen->dmabuf_fd;
    out_frame.native_owner = std::move(chosen);
    out_frame.data.clear();  // ZERO CPU pixel copy!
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
    cap.min_exp_ns = impl_->exp_range.min();
    uint64_t max_e = impl_->exp_range.max();
    if (impl_->frame_dur_ns > 500000ULL && max_e > impl_->frame_dur_ns - 500000ULL) {
        max_e = impl_->frame_dur_ns - 500000ULL;
    }
    cap.max_exp_ns = max_e;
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

    if (ctrl.manual_ae) {
        uint64_t max_exp = impl_->exp_range.max();
        if (impl_->frame_dur_ns > 500000ULL && max_exp > impl_->frame_dur_ns - 500000ULL) {
            max_exp = impl_->frame_dur_ns - 500000ULL;
        }
        uint64_t exp = ctrl.exposure_ns;
        if (exp < impl_->exp_range.min()) exp = impl_->exp_range.min();
        if (exp > max_exp) exp = max_exp;

        float gain = ctrl.analog_gain;
        if (gain < impl_->gain_range.min()) gain = impl_->gain_range.min();
        if (gain > impl_->gain_range.max()) gain = impl_->gain_range.max();

        float isp_gain = ctrl.isp_digital_gain;
        if (isp_gain < impl_->isp_gain_range.min()) isp_gain = impl_->isp_gain_range.min();
        if (isp_gain > impl_->isp_gain_range.max()) isp_gain = impl_->isp_gain_range.max();

        (void)iSrc->setExposureTimeRange(Argus::Range<uint64_t>(exp, exp));
        (void)iSrc->setGainRange(Argus::Range<float>(gain, gain));
        (void)iAuto->setIspDigitalGainRange(Argus::Range<float>(isp_gain, isp_gain));
        // Official Argus manual-exposure pattern: AeLock=false so tight Range(x,x) takes effect immediately
        (void)iAuto->setAeLock(false);
    } else {
        (void)iSrc->setExposureTimeRange(impl_->exp_range);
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
        (void)iAuto->setColorCorrectionMatrixEnable(false);
        (void)iAuto->setAwbLock(false);
        (void)iAuto->setAwbMode(Argus::AWB_MODE_AUTO);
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

}  // namespace cam::adapters::outbound
