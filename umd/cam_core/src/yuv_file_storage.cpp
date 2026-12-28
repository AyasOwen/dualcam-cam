#include "cam_core/adapters/yuv_file_storage.hpp"

#include <fcntl.h>

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>

#include "cam_core/thread_affinity.hpp"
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

void YuvFileStorage::DropPageCache(std::FILE* fp, int64_t start_off) noexcept {
    if (!fp) return;
    (void)std::fflush(fp);
#if defined(__linux__)
    const int fd = ::fileno(fp);
    if (fd >= 0) {
        const off_t off = (start_off > 0) ? static_cast<off_t>(start_off) : static_cast<off_t>(0);
        (void)::posix_fadvise(fd, off, 0, POSIX_FADV_DONTNEED);
    }
#else
    (void)start_off;
#endif
}

void YuvFileStorage::AdviseRollingPageCache(std::FILE* fp,
                                            int64_t& last_synced_off,
                                            int64_t& last_dropped_off,
                                            int64_t chunk_bytes,
                                            int64_t initial_phase_bytes) noexcept {
    if (!fp || chunk_bytes <= 0) return;
#if defined(__linux__)
    const off_t cur_pos = ::ftello(fp);
    if (cur_pos <= 0) return;
    const int64_t cur_off = static_cast<int64_t>(cur_pos);
    const int64_t threshold =
        (last_synced_off == 0 && initial_phase_bytes > 0 && initial_phase_bytes < chunk_bytes)
            ? initial_phase_bytes
            : chunk_bytes;
    if (cur_off - last_synced_off < threshold) {
        return;
    }
    (void)std::fflush(fp);
    const int fd = ::fileno(fp);
    if (fd < 0) return;
    if (last_synced_off > last_dropped_off) {
        // Re-sweep trailing 2-chunk window [max(0, last_dropped_off - chunk_bytes) .. last_synced_off]
        // so any page still under NVMe writeback on the prior pass gets cleanly evicted on the next
        // pass without ever scanning from offset 0 or blocking.
        const int64_t evict_start =
            (last_dropped_off > chunk_bytes) ? (last_dropped_off - chunk_bytes) : 0;
        const int64_t evict_len = last_synced_off - evict_start;
        if (evict_len > 0) {
            (void)::posix_fadvise(fd,
                                  static_cast<off_t>(evict_start),
                                  static_cast<off_t>(evict_len),
                                  POSIX_FADV_DONTNEED);
        }
        last_dropped_off = last_synced_off;
    }
    const int64_t write_len = cur_off - last_synced_off;
    if (write_len > 0) {
        // Strictly asynchronous non-blocking writeback kick (never WAIT_BEFORE/WAIT_AFTER).
        (void)::sync_file_range(fd,
                                static_cast<off64_t>(last_synced_off),
                                static_cast<off64_t>(write_len),
                                SYNC_FILE_RANGE_WRITE);
        last_synced_off = cur_off;
    }
#else
    (void)last_synced_off;
    (void)last_dropped_off;
    (void)chunk_bytes;
    (void)initial_phase_bytes;
#endif
}

Nv12VideoRecorder::~Nv12VideoRecorder() {
    (void)Stop();
    std::thread to_join;
    {
        std::unique_lock<std::mutex> lock(mtx_);
        idle_cv_.wait(lock, [this]() {
            return state_.load(std::memory_order_acquire) != State::FINALIZING;
        });
        if (finalize_thread_.joinable()) {
            to_join = std::move(finalize_thread_);
        }
    }
    if (to_join.joinable()) {
        to_join.join();
    }
}

CamResult Nv12VideoRecorder::Start(const std::string& output_dir,
                                   int width, int height, int fps) {
    std::thread prev_thread;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        const State cur = state_.load(std::memory_order_acquire);
        if (cur == State::RECORDING) {
            return CAM_RESULT_SUCCESS;
        }
        if (cur == State::FINALIZING) {
            return CAM_RESULT_E_BUSY;
        }
        if (finalize_thread_.joinable()) {
            prev_thread = std::move(finalize_thread_);
        }
    }
    if (prev_thread.joinable()) {
        prev_thread.join();
    }

    std::error_code ec;
    std::filesystem::create_directories(output_dir, ec);
    if (ec) return CAM_RESULT_E_IO;

    const std::string ts = NowTimestamp();
    const std::string new_prefix = output_dir + "/video_" + ts + "_" + std::to_string(width) + "x" +
                                   std::to_string(height) + "_" + std::to_string(fps) + "fps";

    const std::string wide_path = new_prefix + "_cam0_wide.nv12";
    const std::string tele_path = new_prefix + "_cam1_tele.nv12";

    std::FILE* wfp = std::fopen(wide_path.c_str(), "wb");
    std::FILE* tfp = std::fopen(tele_path.c_str(), "wb");
    if (!wfp || !tfp) {
        if (wfp) std::fclose(wfp);
        if (tfp) std::fclose(tfp);
        return CAM_RESULT_E_IO;
    }

    std::lock_guard<std::mutex> lock(mtx_);
    const State cur = state_.load(std::memory_order_acquire);
    if (cur != State::IDLE) {
        std::fclose(wfp);
        std::fclose(tfp);
        return (cur == State::FINALIZING) ? CAM_RESULT_E_BUSY : CAM_RESULT_SUCCESS;
    }
    // Reuse pre-mapped 512KB TransientPageSlab stdio buffers across recordings (0 runtime mmap/munmap!)
    constexpr size_t kIoBufBytes = 512U * 1024U;
    if (wide_io_buf_.resize(kIoBufBytes) && wide_io_buf_.data()) {
        (void)std::setvbuf(wfp, reinterpret_cast<char*>(wide_io_buf_.data()), _IOFBF, wide_io_buf_.size());
    }
    if (tele_io_buf_.resize(kIoBufBytes) && tele_io_buf_.data()) {
        (void)std::setvbuf(tfp, reinterpret_cast<char*>(tele_io_buf_.data()), _IOFBF, tele_io_buf_.size());
    }
    wide_fp_ = wfp;
    tele_fp_ = tfp;
    wide_synced_off_ = 0;
    wide_dropped_off_ = 0;
    tele_synced_off_ = 0;
    tele_dropped_off_ = 0;
    std::atomic_store_explicit(
        &prefix_snapshot_, std::make_shared<const std::string>(new_prefix), std::memory_order_release);
    frames_.store(0, std::memory_order_relaxed);
    state_.store(State::RECORDING, std::memory_order_release);
    UMD_LOG(UMD_LOG_PIPELINE, "Nv12VideoRecorder STARTED: %s_{cam0_wide,cam1_tele}.nv12",
            new_prefix.c_str());
    return CAM_RESULT_SUCCESS;
}

CamResult Nv12VideoRecorder::WriteDualFrame(const domain::SyncedDualFrame& frame) {
    return WriteFrames(frame.wide, frame.tele);
}

CamResult Nv12VideoRecorder::WriteWideFrame(const domain::FrameBuffer& wide, bool advise_cache) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (state_.load(std::memory_order_acquire) != State::RECORDING || (!wide_fp_ && !tele_fp_)) {
        return CAM_RESULT_E_NOT_READY;
    }
    if (wide_fp_ && wide.HasValidPixels()) {
        (void)WriteFramePixels(wide_fp_, wide);
        if (advise_cache) {
            YuvFileStorage::AdviseRollingPageCache(
                wide_fp_, wide_synced_off_, wide_dropped_off_,
                YuvFileStorage::kDefaultRollingChunkBytes, 0);
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult Nv12VideoRecorder::WriteTeleFrame(const domain::FrameBuffer& tele,
                                            bool advance_frame_count,
                                            bool advise_cache) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (state_.load(std::memory_order_acquire) != State::RECORDING || (!wide_fp_ && !tele_fp_)) {
        return CAM_RESULT_E_NOT_READY;
    }
    if (tele_fp_ && tele.HasValidPixels()) {
        (void)WriteFramePixels(tele_fp_, tele);
        if (advise_cache) {
            YuvFileStorage::AdviseRollingPageCache(
                tele_fp_, tele_synced_off_, tele_dropped_off_,
                YuvFileStorage::kDefaultRollingChunkBytes,
                YuvFileStorage::kTeleRollingPhaseBytes);
        }
    }
    if (advance_frame_count) {
        frames_.fetch_add(1, std::memory_order_relaxed);
    }
    return CAM_RESULT_SUCCESS;
}

void Nv12VideoRecorder::AdviseRollingCache() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (state_.load(std::memory_order_acquire) != State::RECORDING) {
        return;
    }
    if (wide_fp_) {
        YuvFileStorage::AdviseRollingPageCache(
            wide_fp_, wide_synced_off_, wide_dropped_off_,
            YuvFileStorage::kDefaultRollingChunkBytes, 0);
    }
    if (tele_fp_) {
        YuvFileStorage::AdviseRollingPageCache(
            tele_fp_, tele_synced_off_, tele_dropped_off_,
            YuvFileStorage::kDefaultRollingChunkBytes,
            YuvFileStorage::kTeleRollingPhaseBytes);
    }
}

CamResult Nv12VideoRecorder::WriteFrames(const domain::FrameBuffer& wide,
                                         const domain::FrameBuffer& tele) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (state_.load(std::memory_order_acquire) != State::RECORDING || (!wide_fp_ && !tele_fp_)) {
        return CAM_RESULT_E_NOT_READY;
    }

    if (wide_fp_ && wide.HasValidPixels()) {
        (void)WriteFramePixels(wide_fp_, wide);
        YuvFileStorage::AdviseRollingPageCache(
            wide_fp_, wide_synced_off_, wide_dropped_off_,
            YuvFileStorage::kDefaultRollingChunkBytes, 0);
    }
    if (tele_fp_ && tele.HasValidPixels()) {
        (void)WriteFramePixels(tele_fp_, tele);
        YuvFileStorage::AdviseRollingPageCache(
            tele_fp_, tele_synced_off_, tele_dropped_off_,
            YuvFileStorage::kDefaultRollingChunkBytes,
            YuvFileStorage::kTeleRollingPhaseBytes);
    }
    frames_.fetch_add(1, std::memory_order_relaxed);
    return CAM_RESULT_SUCCESS;
}

CamResult Nv12VideoRecorder::Stop() {
    std::thread prev_thread;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        const State cur = state_.load(std::memory_order_acquire);
        if (cur == State::FINALIZING) {
            return CAM_RESULT_SUCCESS;
        }
        if (cur == State::IDLE || (!wide_fp_ && !tele_fp_)) {
            if (cur == State::IDLE && finalize_thread_.joinable()) {
                prev_thread = std::move(finalize_thread_);
            }
        } else {
            if (finalize_thread_.joinable()) {
                prev_thread = std::move(finalize_thread_);
            }
            std::FILE* wfp = wide_fp_;
            std::FILE* tfp = tele_fp_;
            const int64_t kChunk = YuvFileStorage::kDefaultRollingChunkBytes;
            const int64_t wide_tail_off =
                (wide_dropped_off_ > kChunk) ? (wide_dropped_off_ - kChunk) : 0;
            const int64_t tele_tail_off =
                (tele_dropped_off_ > kChunk) ? (tele_dropped_off_ - kChunk) : 0;
            wide_fp_ = nullptr;
            tele_fp_ = nullptr;
            wide_synced_off_ = 0;
            wide_dropped_off_ = 0;
            tele_synced_off_ = 0;
            tele_dropped_off_ = 0;
            const std::string pfx = GetOutputPrefix();
            const uint64_t fcnt = frames_.load(std::memory_order_relaxed);
            state_.store(State::FINALIZING, std::memory_order_release);

            // Start() returns E_BUSY while FINALIZING and joins finalize_thread_ before reusing
            // wide_io_buf_/tele_io_buf_, so CHI_VidFin holds exclusive ownership until IDLE.
            finalize_thread_ = std::thread(
                [this, wfp, tfp, wide_tail_off, tele_tail_off, pfx, fcnt]() mutable {
                    constexpr int kBgCores[2] = {4, 5};
                    (void)core::PinCurrentThreadToCores(kBgCores, 2U, "CHI_VidFin");
                    (void)core::DemoteCurrentThreadPriority("CHI_VidFin", 10, true);
                    if (wfp) {
                        YuvFileStorage::DropPageCache(wfp, wide_tail_off);
                        std::fclose(wfp);
                    }
                    if (tfp) {
                        YuvFileStorage::DropPageCache(tfp, tele_tail_off);
                        std::fclose(tfp);
                    }
                    // Return physical pages under mmap_lock READ lock (0 munmap write-lock stall, 0 PSS)
                    (void)wide_io_buf_.DontNeed();
                    (void)tele_io_buf_.DontNeed();
                    UMD_LOG(UMD_LOG_PIPELINE, "Nv12VideoRecorder STOPPED: %s (frames=%llu)",
                            pfx.c_str(), static_cast<unsigned long long>(fcnt));
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        state_.store(State::IDLE, std::memory_order_release);
                    }
                    idle_cv_.notify_all();
                });
        }
    }
    if (prev_thread.joinable()) {
        prev_thread.join();
    }
    return CAM_RESULT_SUCCESS;
}

CamResult Nv12VideoRecorder::WaitFinalized(uint32_t timeout_ms) {
    std::thread to_join;
    {
        std::unique_lock<std::mutex> lock(mtx_);
        const bool ok = idle_cv_.wait_for(
            lock, std::chrono::milliseconds(timeout_ms),
            [this]() { return state_.load(std::memory_order_acquire) != State::FINALIZING; });
        if (!ok) return CAM_RESULT_E_TIMEOUT;
        if (state_.load(std::memory_order_acquire) == State::IDLE && finalize_thread_.joinable()) {
            to_join = std::move(finalize_thread_);
        }
    }
    if (to_join.joinable()) {
        to_join.join();
    }
    return CAM_RESULT_SUCCESS;
}

Nv12VideoRecorder::State Nv12VideoRecorder::GetState() const {
    return state_.load(std::memory_order_acquire);
}

bool Nv12VideoRecorder::IsRecording() const {
    return state_.load(std::memory_order_acquire) == State::RECORDING;
}

bool Nv12VideoRecorder::IsFinalizing() const {
    return state_.load(std::memory_order_acquire) == State::FINALIZING;
}

std::string Nv12VideoRecorder::GetOutputPrefix() const {
    auto snap = std::atomic_load_explicit(&prefix_snapshot_, std::memory_order_acquire);
    return snap ? *snap : std::string{};
}

uint64_t Nv12VideoRecorder::GetRecordedFrames() const {
    return frames_.load(std::memory_order_relaxed);
}

}  // namespace cam::adapters::outbound
