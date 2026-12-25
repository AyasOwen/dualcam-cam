#include "cam_core/adapters/yuv_file_storage.hpp"

#include <fcntl.h>

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>

#include "cam_logger.hpp"

namespace cam::adapters::outbound {

namespace {

std::string NowTimestamp() {
    const std::time_t tt = std::chrono::system_clock::to_time_t(
        std::chrono::system_clock::now());
    std::tm tm_now{};
    localtime_r(&tt, &tm_now);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d",
                  tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
                  tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);
    return std::string(buf);
}

bool WriteNv12Planes(std::FILE* fp, const domain::FrameBuffer& frame, size_t* out_bytes = nullptr) {
    const uint8_t* y = frame.YPlane();
    const uint8_t* uv = frame.UvPlane();
    if (!fp || !y || !uv || frame.width <= 0 || frame.height <= 0) return false;
    const size_t w = static_cast<size_t>(frame.width);
    const size_t h = static_cast<size_t>(frame.height);
    const size_t ys = static_cast<size_t>(frame.YStride());
    const size_t uvs = static_cast<size_t>(frame.UvStride());
    size_t total = 0;

    if (ys == w) {
        total += std::fwrite(y, 1, w * h, fp);
    } else {
        for (size_t r = 0; r < h; ++r) {
            total += std::fwrite(y + r * ys, 1, w, fp);
        }
    }
    const size_t uv_rows = h / 2U;
    if (uvs == w) {
        total += std::fwrite(uv, 1, w * uv_rows, fp);
    } else {
        for (size_t r = 0; r < uv_rows; ++r) {
            total += std::fwrite(uv + r * uvs, 1, w, fp);
        }
    }
    if (out_bytes) *out_bytes = total;
    return total == (w * h + w * uv_rows);
}

bool WriteI420Planes(std::FILE* fp, const domain::FrameBuffer& frame, size_t* out_bytes = nullptr) {
    const uint8_t* y = frame.YPlane();
    const uint8_t* u = frame.UPlane();
    const uint8_t* v = frame.VPlane();
    if (!fp || !y || !u || !v || frame.width <= 0 || frame.height <= 0) return false;
    const size_t w = static_cast<size_t>(frame.width);
    const size_t h = static_cast<size_t>(frame.height);
    const size_t cw = w / 2U;
    const size_t ch = h / 2U;
    const size_t ys = static_cast<size_t>(frame.YStride());
    const size_t us = static_cast<size_t>(frame.UvStride());
    const size_t vs = static_cast<size_t>(frame.VStride());
    size_t total = 0;

    auto write_plane = [&](const uint8_t* ptr, size_t row_w, size_t rows, size_t stride) {
        if (stride == row_w) {
            total += std::fwrite(ptr, 1, row_w * rows, fp);
        } else {
            for (size_t r = 0; r < rows; ++r) {
                total += std::fwrite(ptr + r * stride, 1, row_w, fp);
            }
        }
    };
    write_plane(y, w, h, ys);
    write_plane(u, cw, ch, us);
    write_plane(v, cw, ch, vs);
    if (out_bytes) *out_bytes = total;
    return total == (w * h + 2U * cw * ch);
}

size_t CompactRowBytes(const domain::FrameBuffer& frame) {
    const size_t w = static_cast<size_t>(std::max(0, frame.width));
    switch (frame.format) {
    case domain::PixelFormat::NV12:
    case domain::PixelFormat::NV21:
    case domain::PixelFormat::I420:  return w;
    case domain::PixelFormat::BGR:   return w * 3U;
    case domain::PixelFormat::BGRX:
    case domain::PixelFormat::RGBA:  return w * 4U;
    case domain::PixelFormat::RAW10: return static_cast<size_t>(std::max(0, frame.YStride()));
    default:                         return 0U;
    }
}

bool WriteFramePixels(std::FILE* fp, const domain::FrameBuffer& frame, size_t* out_bytes = nullptr) {
    if (!fp || !frame.HasValidPixels()) return false;
    if (frame.format == domain::PixelFormat::NV12 || frame.format == domain::PixelFormat::NV21) {
        return WriteNv12Planes(fp, frame, out_bytes);
    }
    if (frame.format == domain::PixelFormat::I420) {
        return WriteI420Planes(fp, frame, out_bytes);
    }
    const uint8_t* ptr = frame.YPlane();
    if (!ptr || frame.width <= 0 || frame.height <= 0) return false;
    const size_t row_bytes = CompactRowBytes(frame);
    const size_t h = static_cast<size_t>(frame.height);
    const size_t stride = std::max(row_bytes, static_cast<size_t>(frame.YStride()));
    if (row_bytes == 0U) return false;

    size_t total = 0;
    if (stride == row_bytes) {
        total = std::fwrite(ptr, 1, row_bytes * h, fp);
    } else {
        for (size_t r = 0; r < h; ++r) {
            total += std::fwrite(ptr + r * stride, 1, row_bytes, fp);
        }
    }
    if (out_bytes) *out_bytes = total;
    return total == (row_bytes * h);
}

}  // namespace

CamResult YuvFileStorage::SaveFrameNv12(const domain::FrameBuffer& frame,
                                        const std::string& file_path) {
    if (!frame.HasValidPixels()) {
        return CAM_RESULT_E_NOT_READY;
    }
    std::error_code ec;
    const auto parent = std::filesystem::path(file_path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }

    std::FILE* fp = std::fopen(file_path.c_str(), "wb");
    if (!fp) return CAM_RESULT_E_IO;
    size_t written = 0;
    const bool ok = WriteFramePixels(fp, frame, &written);
    std::fclose(fp);
    if (!ok) {
        return CAM_RESULT_E_IO;
    }

    // Write companion sidecar metadata for offline algorithm replay
    std::ofstream meta(file_path + ".meta.txt");
    if (meta.is_open()) {
        meta << "format=" << domain::PixelFormatToStr(frame.format) << "\n"
             << "width=" << frame.width << "\n"
             << "height=" << frame.height << "\n"
             << "stride=" << CompactRowBytes(frame) << "\n"
             << "zero_copy_dmabuf=" << (frame.IsZeroCopy() ? 1 : 0) << "\n"
             << "seq=" << frame.seq << "\n"
             << "sof_ts_us=" << frame.sof_ts_us << "\n"
             << "eof_ts_us=" << frame.eof_ts_us << "\n"
             << "exposure_ns=" << frame.meta.exposure_ns << "\n"
             << "readout_time_ns=" << frame.meta.readout_time_ns << "\n"
             << "analog_gain=" << frame.meta.analog_gain << "\n"
             << "isp_digital_gain=" << frame.meta.isp_digital_gain << "\n"
             << "awb_valid=" << (frame.meta.awb_valid ? 1 : 0) << "\n"
             << "awb_gains=" << frame.meta.awb_gains[0] << "," << frame.meta.awb_gains[1]
             << "," << frame.meta.awb_gains[2] << "," << frame.meta.awb_gains[3] << "\n"
             << "awb_cct=" << frame.meta.awb_cct << "\n"
             << "scene_lux=" << frame.meta.scene_lux << "\n"
             << "bytes=" << written << "\n";
    }
    return CAM_RESULT_SUCCESS;
}

CamResult YuvFileStorage::SaveBytes(const std::vector<uint8_t>& bytes,
                                    const std::string& file_path) {
    if (bytes.empty()) return CAM_RESULT_E_INVALID_PARAM;
    std::error_code ec;
    const auto parent = std::filesystem::path(file_path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
    std::FILE* fp = std::fopen(file_path.c_str(), "wb");
    if (!fp) return CAM_RESULT_E_IO;
    const size_t written = std::fwrite(bytes.data(), 1, bytes.size(), fp);
    std::fclose(fp);
    return written == bytes.size() ? CAM_RESULT_SUCCESS : CAM_RESULT_E_IO;
}

void YuvFileStorage::DropPageCache(std::FILE* fp) noexcept {
    if (!fp) return;
    (void)std::fflush(fp);
#if defined(__linux__)
    const int fd = ::fileno(fp);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
}

Nv12VideoRecorder::~Nv12VideoRecorder() {
    (void)Stop();
}

CamResult Nv12VideoRecorder::Start(const std::string& output_dir,
                                   int width, int height, int fps) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (wide_fp_ || tele_fp_) {
        return CAM_RESULT_SUCCESS;
    }

    std::error_code ec;
    std::filesystem::create_directories(output_dir, ec);
    if (ec) return CAM_RESULT_E_IO;

    const std::string ts = NowTimestamp();
    prefix_ = output_dir + "/video_" + ts + "_" + std::to_string(width) + "x" +
              std::to_string(height) + "_" + std::to_string(fps) + "fps";

    const std::string wide_path = prefix_ + "_cam0_wide.nv12";
    const std::string tele_path = prefix_ + "_cam1_tele.nv12";

    wide_fp_ = std::fopen(wide_path.c_str(), "wb");
    tele_fp_ = std::fopen(tele_path.c_str(), "wb");
    if (!wide_fp_ || !tele_fp_) {
        if (wide_fp_) { std::fclose(wide_fp_); wide_fp_ = nullptr; }
        if (tele_fp_) { std::fclose(tele_fp_); tele_fp_ = nullptr; }
        return CAM_RESULT_E_IO;
    }
    // Reuse pre-allocated 512KB stdio buffers across recordings (eliminates runtime mmap/munmap!)
    constexpr size_t kIoBufBytes = 512U * 1024U;
    if (wide_io_buf_.size() != kIoBufBytes) wide_io_buf_.resize(kIoBufBytes);
    if (tele_io_buf_.size() != kIoBufBytes) tele_io_buf_.resize(kIoBufBytes);
    (void)std::setvbuf(wide_fp_, wide_io_buf_.data(), _IOFBF, wide_io_buf_.size());
    (void)std::setvbuf(tele_fp_, tele_io_buf_.data(), _IOFBF, tele_io_buf_.size());
    frames_ = 0;
    UMD_LOG(UMD_LOG_PIPELINE, "Nv12VideoRecorder STARTED: %s_{cam0_wide,cam1_tele}.nv12",
            prefix_.c_str());
    return CAM_RESULT_SUCCESS;
}

CamResult Nv12VideoRecorder::WriteDualFrame(const domain::SyncedDualFrame& frame) {
    return WriteFrames(frame.wide, frame.tele);
}

CamResult Nv12VideoRecorder::WriteFrames(const domain::FrameBuffer& wide,
                                         const domain::FrameBuffer& tele) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!wide_fp_ && !tele_fp_) return CAM_RESULT_E_NOT_READY;

    if (wide_fp_ && wide.HasValidPixels()) {
        (void)WriteFramePixels(wide_fp_, wide);
    }
    if (tele_fp_ && tele.HasValidPixels()) {
        (void)WriteFramePixels(tele_fp_, tele);
    }
    ++frames_;
    return CAM_RESULT_SUCCESS;
}

CamResult Nv12VideoRecorder::Stop() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!wide_fp_ && !tele_fp_) return CAM_RESULT_SUCCESS;

    if (wide_fp_) {
        YuvFileStorage::DropPageCache(wide_fp_);
        std::fclose(wide_fp_);
        wide_fp_ = nullptr;
    }
    if (tele_fp_) {
        YuvFileStorage::DropPageCache(tele_fp_);
        std::fclose(tele_fp_);
        tele_fp_ = nullptr;
    }
    UMD_LOG(UMD_LOG_PIPELINE, "Nv12VideoRecorder STOPPED: %s (frames=%llu)",
            prefix_.c_str(), static_cast<unsigned long long>(frames_));
    return CAM_RESULT_SUCCESS;
}

bool Nv12VideoRecorder::IsRecording() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return (wide_fp_ != nullptr || tele_fp_ != nullptr);
}

std::string Nv12VideoRecorder::GetOutputPrefix() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return prefix_;
}

uint64_t Nv12VideoRecorder::GetRecordedFrames() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return frames_;
}

}  // namespace cam::adapters::outbound
