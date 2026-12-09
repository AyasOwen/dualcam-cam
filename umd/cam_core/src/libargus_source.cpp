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

struct LibArgusSource::Impl {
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
    int dmabuf_fd{-1};
    NvBufSurface* nvbuf_surf{nullptr};
    bool mapped{false};
    uint64_t seq{0};
    bool is_open{false};

    // Per-stage microsecond accumulators for UMD_LOG_PERF breakdown
    uint64_t perf_frames{0};
    uint64_t sum_meta_us{0};
    uint64_t sum_copy_nvbuf_us{0};
    uint64_t sum_sync_cpu_us{0};
    uint64_t sum_memcpy_us{0};

    void ReleaseBuffer() {
        if (nvbuf_surf) {
            if (mapped) {
                (void)NvBufSurfaceUnMap(nvbuf_surf, 0, -1);
                mapped = false;
            }
            (void)NvBufSurfaceDestroy(nvbuf_surf);
            nvbuf_surf = nullptr;
            dmabuf_fd = -1;
        }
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
        ReleaseBuffer();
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
            }
        }
    }
    const uint64_t t_meta1 = SteadyNowUs();

    // 2. Zero-VIC fast path: direct EGLStream::IImage::mapBuffer(0/1) (~0.95ms vs ~5.1ms copyToNvBuffer!)
    //    Falls back to NvBufSurface copyToNvBuffer only if IImage::mapBuffer is unavailable.
    auto* image = iFrame->getImage();
    auto* iImage = Argus::interface_cast<EGLStream::IImage>(image);
    auto* iImage2D = Argus::interface_cast<EGLStream::IImage2D>(image);

    const uint32_t w = static_cast<uint32_t>(impl_->profile.width);
    const uint32_t h = static_cast<uint32_t>(impl_->profile.height);
    const size_t y_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t uv_rows = h / 2U;
    uint32_t y_pitch = w;
    uint32_t uv_pitch = w;

    bool copied_direct = false;
    uint64_t t_copy1 = t_meta1;
    uint64_t t_sync1 = t_meta1;

    if (iImage && iImage2D && iImage->getBufferCount() >= 2U) {
        const uint8_t* y_src = nullptr;
        const uint8_t* uv_src = nullptr;
        {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::MapBufferDirect");
            y_src = static_cast<const uint8_t*>(iImage->mapBuffer(0U));
            uv_src = static_cast<const uint8_t*>(iImage->mapBuffer(1U));
        }
        t_copy1 = SteadyNowUs();
        t_sync1 = t_copy1;

        if (y_src && uv_src) {
            y_pitch = iImage2D->getStride(0U);
            uv_pitch = iImage2D->getStride(1U);
            if (y_pitch >= w && uv_pitch >= w) {
                CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::MemcpyNV12");
                out_frame.data.resize(y_bytes + (static_cast<size_t>(w) * uv_rows));
                uint8_t* y_dst = out_frame.data.data();
                if (y_pitch == w) {
                    std::memcpy(y_dst, y_src, y_bytes);
                } else {
                    for (uint32_t r = 0; r < h; ++r) {
                        std::memcpy(y_dst + static_cast<size_t>(r) * w,
                                    y_src + static_cast<size_t>(r) * y_pitch, w);
                    }
                }
                uint8_t* uv_dst = y_dst + y_bytes;
                if (uv_pitch == w) {
                    std::memcpy(uv_dst, uv_src, static_cast<size_t>(w) * uv_rows);
                } else {
                    for (uint32_t r = 0; r < uv_rows; ++r) {
                        std::memcpy(uv_dst + static_cast<size_t>(r) * w,
                                    uv_src + static_cast<size_t>(r) * uv_pitch, w);
                    }
                }
                copied_direct = true;
            }
        }
    }

    if (!copied_direct) {
        auto* iNativeBuf = Argus::interface_cast<EGLStream::NV::IImageNativeBuffer>(image);
        if (!iNativeBuf) return CAM_RESULT_E_FAILED;

        {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::CopyToNvBuf");
            if (impl_->dmabuf_fd == -1) {
                impl_->dmabuf_fd = iNativeBuf->createNvBuffer(
                    Argus::Size2D<uint32_t>(w, h),
                    NVBUF_COLOR_FORMAT_NV12,
                    NVBUF_LAYOUT_PITCH);
                if (impl_->dmabuf_fd == -1) {
                    UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "createNvBuffer(NV12) failed");
                    return CAM_RESULT_E_IO;
                }
                if (NvBufSurfaceFromFd(impl_->dmabuf_fd, reinterpret_cast<void**>(&impl_->nvbuf_surf)) != 0 ||
                    !impl_->nvbuf_surf) {
                    UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "NvBufSurfaceFromFd failed");
                    return CAM_RESULT_E_IO;
                }
                if (NvBufSurfaceMap(impl_->nvbuf_surf, 0, -1, NVBUF_MAP_READ) != 0) {
                    UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO, "NvBufSurfaceMap(READ) failed");
                    return CAM_RESULT_E_IO;
                }
                impl_->mapped = true;
            } else {
                if (iNativeBuf->copyToNvBuffer(impl_->dmabuf_fd) != Argus::STATUS_OK) {
                    return CAM_RESULT_E_IO;
                }
            }
        }
        t_copy1 = SteadyNowUs();

        {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::SyncForCpu");
            if (NvBufSurfaceSyncForCpu(impl_->nvbuf_surf, 0, -1) != 0) {
                return CAM_RESULT_E_IO;
            }
        }
        t_sync1 = SteadyNowUs();

        const auto& params = impl_->nvbuf_surf->surfaceList[0];
        const auto* y_src = static_cast<const uint8_t*>(params.mappedAddr.addr[0]);
        const auto* uv_src = static_cast<const uint8_t*>(params.mappedAddr.addr[1]);
        if (!y_src || !uv_src) {
            return CAM_RESULT_E_IO;
        }
        y_pitch = params.planeParams.pitch[0];
        uv_pitch = params.planeParams.pitch[1];

        {
            CAM_TRACE_SCOPE(TRACE_MASK_FRAME_PIPE, "Argus::MemcpyNV12");
            out_frame.data.resize(y_bytes + (static_cast<size_t>(w) * uv_rows));
            uint8_t* y_dst = out_frame.data.data();
            if (y_pitch == w) {
                std::memcpy(y_dst, y_src, y_bytes);
            } else {
                for (uint32_t r = 0; r < h; ++r) {
                    std::memcpy(y_dst + static_cast<size_t>(r) * w,
                                y_src + static_cast<size_t>(r) * y_pitch, w);
                }
            }
            uint8_t* uv_dst = y_dst + y_bytes;
            if (uv_pitch == w) {
                std::memcpy(uv_dst, uv_src, static_cast<size_t>(w) * uv_rows);
            } else {
                for (uint32_t r = 0; r < uv_rows; ++r) {
                    std::memcpy(uv_dst + static_cast<size_t>(r) * w,
                                uv_src + static_cast<size_t>(r) * uv_pitch, w);
                }
            }
        }
    }
    const uint64_t t_mem1 = SteadyNowUs();

    impl_->sum_meta_us += (t_meta1 - t_meta0);
    impl_->sum_copy_nvbuf_us += (t_copy1 - t_meta1);
    impl_->sum_sync_cpu_us += (t_sync1 - t_copy1);
    impl_->sum_memcpy_us += (t_mem1 - t_sync1);
    if (++impl_->perf_frames >= 120ULL) {
        const double n = static_cast<double>(impl_->perf_frames);
        UMD_LOG(UMD_LOG_PERF,
                "LibArgus[sensor=%d] active_avg=%.2fms (meta=%.2fms copyNvBuf=%.2fms syncCpu=%.2fms memcpy=%.2fms) pitch=%u/%u",
                impl_->profile.sensor_id,
                static_cast<double>(impl_->sum_meta_us + impl_->sum_copy_nvbuf_us +
                                    impl_->sum_sync_cpu_us + impl_->sum_memcpy_us) / (n * 1000.0),
                static_cast<double>(impl_->sum_meta_us) / (n * 1000.0),
                static_cast<double>(impl_->sum_copy_nvbuf_us) / (n * 1000.0),
                static_cast<double>(impl_->sum_sync_cpu_us) / (n * 1000.0),
                static_cast<double>(impl_->sum_memcpy_us) / (n * 1000.0),
                y_pitch, uv_pitch);
        impl_->perf_frames = 0;
        impl_->sum_meta_us = 0;
        impl_->sum_copy_nvbuf_us = 0;
        impl_->sum_sync_cpu_us = 0;
        impl_->sum_memcpy_us = 0;
    }

    out_frame.camera_id = impl_->profile.id;
    out_frame.format = domain::PixelFormat::NV12;
    out_frame.width = static_cast<int>(w);
    out_frame.height = static_cast<int>(h);
    out_frame.stride = static_cast<int>(w);
    out_frame.channels = 1;
    out_frame.seq = ++impl_->seq;
    out_frame.sof_ts_us = hw_sof_us;
    out_frame.eof_ts_us = eof_us;
    out_frame.meta = meta;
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
        (void)iAuto->setAeLock(true);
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
        (void)iAuto->setAwbMode(Argus::AWB_MODE_MANUAL);
        (void)iAuto->setAwbLock(true);
        (void)iAuto->setWbGains(Argus::BayerTuple<float>(
            clamp_wb(ctrl.awb_gains[0]),
            clamp_wb(ctrl.awb_gains[1]),
            clamp_wb(ctrl.awb_gains[2]),
            clamp_wb(ctrl.awb_gains[3])));
    } else {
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

}  // namespace cam::adapters::outbound
