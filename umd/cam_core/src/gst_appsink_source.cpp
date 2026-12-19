#include "cam_core/adapters/gst_appsink_source.hpp"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <chrono>
#include <cstring>
#include <mutex>
#include <sstream>

#include "cam_logger.hpp"

namespace cam::adapters::outbound {

namespace {

std::once_flag g_gst_init_flag;

void EnsureGstInitialized() {
    std::call_once(g_gst_init_flag, []() {
        gst_init(nullptr, nullptr);
    });
}

uint64_t SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

}  // namespace

GstAppsinkSource::GstAppsinkSource() = default;

GstAppsinkSource::~GstAppsinkSource() {
    (void)Close();
}

CamResult GstAppsinkSource::SetOutputFormat(domain::PixelFormat fmt) {
    if (fmt != domain::PixelFormat::NV12 &&
        fmt != domain::PixelFormat::NV21 &&
        fmt != domain::PixelFormat::I420 &&
        fmt != domain::PixelFormat::BGRX &&
        fmt != domain::PixelFormat::RGBA &&
        fmt != domain::PixelFormat::BGR) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }
    output_format_ = fmt;
    return CAM_RESULT_SUCCESS;
}

std::string GstAppsinkSource::BuildPipeline(const domain::CameraProfile& profile,
                                            domain::PixelFormat fmt) {
    // Hardware pipeline: nvarguscamerasrc (NVMM NV12) -> nvvidconv (HW VIC CSC/copy) -> appsink
    std::ostringstream oss;
    oss << "nvarguscamerasrc sensor-id=" << profile.sensor_id
        << " ! video/x-raw(memory:NVMM), width=(int)" << profile.width
        << ", height=(int)" << profile.height
        << ", format=(string)NV12, framerate=(fraction)" << profile.fps << "/1"
        << " ! nvvidconv flip-method=0";
    if (fmt == domain::PixelFormat::BGRX) {
        oss << " ! video/x-raw, width=(int)" << profile.width
            << ", height=(int)" << profile.height << ", format=(string)BGRx";
    } else if (fmt == domain::PixelFormat::RGBA) {
        oss << " ! video/x-raw, width=(int)" << profile.width
            << ", height=(int)" << profile.height << ", format=(string)RGBA";
    } else if (fmt == domain::PixelFormat::I420) {
        oss << " ! video/x-raw, width=(int)" << profile.width
            << ", height=(int)" << profile.height << ", format=(string)I420";
    } else if (fmt == domain::PixelFormat::NV21) {
        oss << " ! video/x-raw, width=(int)" << profile.width
            << ", height=(int)" << profile.height << ", format=(string)NV21";
    } else if (fmt == domain::PixelFormat::BGR) {
        oss << " ! video/x-raw, width=(int)" << profile.width
            << ", height=(int)" << profile.height << ", format=(string)BGRx"
            << " ! videoconvert ! video/x-raw, format=(string)BGR";
    } else {
        oss << " ! video/x-raw, width=(int)" << profile.width
            << ", height=(int)" << profile.height << ", format=(string)NV12";
    }
    oss << " ! appsink name=sink drop=true max-buffers=1 sync=false";
    return oss.str();
}

CamResult GstAppsinkSource::Open(const domain::CameraProfile& profile) {
    CAM_TRACE_SCOPE(TRACE_MASK_UMD_ENTRY, "GstAppsinkSource::Open");
    if (is_open_) {
        (void)Close();
    }

    EnsureGstInitialized();
    profile_ = profile;
    seq_ = 0;

    const std::string desc = BuildPipeline(profile, output_format_);
    UMD_LOG(UMD_LOG_STREAM, "opening native GstAppsink [sensor-id=%d]: %s",
            profile.sensor_id, desc.c_str());

    GError* err = nullptr;
    GstElement* pipe = gst_parse_launch(desc.c_str(), &err);
    if (!pipe || err != nullptr) {
        if (err) {
            UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO,
                        "gst_parse_launch failed: %s", err->message);
            g_error_free(err);
        }
        if (pipe) gst_object_unref(pipe);
        return CAM_RESULT_E_IO;
    }

    // Force monotonic system clock so CAM0 and CAM1 share the exact same clock domain
    GstClock* mono_clock = gst_system_clock_obtain();
    if (mono_clock) {
        g_object_set(mono_clock, "clock-type", GST_CLOCK_TYPE_MONOTONIC, nullptr);
        gst_pipeline_use_clock(GST_PIPELINE(pipe), mono_clock);
        gst_object_unref(mono_clock);
    }

    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipe), "sink");
    if (!sink) {
        gst_object_unref(pipe);
        return CAM_RESULT_E_FAILED;
    }

    const GstStateChangeReturn ret = gst_element_set_state(pipe, GST_STATE_PLAYING);
    if (ret == GST_STATE_CHANGE_FAILURE) {
        UMD_LOG_ERR(UMD_LOG_STREAM, CAM_RESULT_E_IO,
                    "failed to set GstPipeline to PLAYING (sensor-id=%d)",
                    profile.sensor_id);
        gst_object_unref(sink);
        gst_object_unref(pipe);
        return CAM_RESULT_E_IO;
    }

    // Wait briefly for pipeline to reach PLAYING (or PREROLL)
    GstState state = GST_STATE_NULL;
    GstState pending = GST_STATE_VOID_PENDING;
    const GstStateChangeReturn wait_ret =
        gst_element_get_state(pipe, &state, &pending, 5 * GST_SECOND);
    if (wait_ret == GST_STATE_CHANGE_FAILURE) {
        gst_element_set_state(pipe, GST_STATE_NULL);
        gst_object_unref(sink);
        gst_object_unref(pipe);
        return CAM_RESULT_E_TIMEOUT;
    }

    pipeline_ = pipe;
    appsink_ = sink;
    is_open_ = true;
    return CAM_RESULT_SUCCESS;
}

CamResult GstAppsinkSource::ReadFrame(domain::FrameBuffer& out_frame) {
    if (!is_open_ || !appsink_ || !pipeline_) {
        return CAM_RESULT_E_NOT_READY;
    }

    GstSample* sample = gst_app_sink_try_pull_sample(
        GST_APP_SINK(appsink_), 200 * GST_MSECOND);
    if (!sample) {
        return CAM_RESULT_E_TIMEOUT;
    }

    GstBuffer* buffer = gst_sample_get_buffer(sample);
    GstCaps* caps = gst_sample_get_caps(sample);
    if (!buffer || !caps) {
        gst_sample_unref(sample);
        return CAM_RESULT_E_FAILED;
    }

    int width = profile_.width;
    int height = profile_.height;
    GstStructure* st = gst_caps_get_structure(caps, 0);
    if (st) {
        gst_structure_get_int(st, "width", &width);
        gst_structure_get_int(st, "height", &height);
    }

    GstMapInfo map{};
    if (!gst_buffer_map(buffer, &map, GST_MAP_READ)) {
        gst_sample_unref(sample);
        return CAM_RESULT_E_IO;
    }

    const uint64_t capture_us = SteadyNowUs();
    uint64_t hw_pts_us = capture_us;
    const GstClockTime pts = GST_BUFFER_PTS(buffer);
    const GstClockTime base_time = gst_element_get_base_time(GST_ELEMENT(pipeline_));
    if (GST_CLOCK_TIME_IS_VALID(pts) && GST_CLOCK_TIME_IS_VALID(base_time)) {
        hw_pts_us = static_cast<uint64_t>((base_time + pts) / 1000ULL);
    }

    size_t expected_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3U / 2U;
    int stride = width;
    int uv_stride = width;
    int v_stride = 0;
    int channels = 1;
    if (output_format_ == domain::PixelFormat::BGRX || output_format_ == domain::PixelFormat::RGBA) {
        expected_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4U;
        stride = width * 4;
        uv_stride = 0;
        channels = 4;
    } else if (output_format_ == domain::PixelFormat::BGR) {
        expected_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3U;
        stride = width * 3;
        uv_stride = 0;
        channels = 3;
    } else if (output_format_ == domain::PixelFormat::I420) {
        uv_stride = width / 2;
        v_stride = width / 2;
    }
    const size_t copy_bytes = map.size < expected_bytes ? map.size : expected_bytes;

    out_frame.camera_id = profile_.id;
    out_frame.format = output_format_;
    out_frame.width = width;
    out_frame.height = height;
    out_frame.stride = stride;
    out_frame.uv_stride = uv_stride;
    out_frame.v_stride = v_stride;
    out_frame.channels = channels;
    out_frame.seq = ++seq_;
    out_frame.sof_ts_us = hw_pts_us;
    out_frame.eof_ts_us = capture_us;
    out_frame.data.resize(copy_bytes);
    std::memcpy(out_frame.data.data(), map.data, copy_bytes);
    out_frame.valid = (copy_bytes == expected_bytes);

    gst_buffer_unmap(buffer, &map);
    gst_sample_unref(sample);
    return out_frame.valid ? CAM_RESULT_SUCCESS : CAM_RESULT_E_FAILED;
}

CamResult GstAppsinkSource::Close() {
    if (!is_open_) return CAM_RESULT_SUCCESS;
    is_open_ = false;
    if (pipeline_) {
        gst_element_set_state(GST_ELEMENT(pipeline_), GST_STATE_NULL);
    }
    if (appsink_) {
        gst_object_unref(GST_ELEMENT(appsink_));
        appsink_ = nullptr;
    }
    if (pipeline_) {
        gst_object_unref(GST_ELEMENT(pipeline_));
        pipeline_ = nullptr;
    }
    return CAM_RESULT_SUCCESS;
}

bool GstAppsinkSource::IsOpen() const {
    return is_open_;
}

}  // namespace cam::adapters::outbound
