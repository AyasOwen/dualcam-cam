#pragma once

#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>

#include "cam_logmask.h"
#include "cam_result.h"

namespace cam {

/**
 * @brief UMD Offline File Logger + Dual-Mode Perfetto Tracer:
 *
 *  1. Kernel ftrace `trace_marker` (Android atrace protocol: B|pid|name, E|pid, C|pid|name|val)
 *     - Automatically opened when `/sys/kernel/tracing/trace_marker` is writable (e.g. during
 *       `sudo cam_diag.sh systrace 10`). Shares the exact kernel monotonic clock with
 *       sched_switch (Running/Runnable/IO Sleeping), sched_waking, cpu_frequency, and IRQs!
 *  2. Chrome Trace Event JSON fallback (`<log_dir>/trace/cam_trace_*.json`)
 *     - Always available without root via `cam_diag.sh trace 10`.
 */
class LogManager {
public:
    static LogManager& Instance()
    {
        static LogManager instance;
        return instance;
    }

    ~LogManager()
    {
        CloseFiles();
    }

    CamResult InitFileLogging(const std::string& base_log_dir,
                              bool echo_console = false,
                              size_t max_file_bytes = 10U * 1024U * 1024U)
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        base_log_dir_ = base_log_dir;
        echo_console_ = echo_console;
        max_file_bytes_ = max_file_bytes;
        pid_ = static_cast<int>(::getpid());

        std::error_code ec;
        std::filesystem::create_directories(base_log_dir_ + "/umd", ec);
        if (ec) return CAM_RESULT_E_IO;
        std::filesystem::create_directories(base_log_dir_ + "/trace", ec);
        if (ec) return CAM_RESULT_E_IO;

        return OpenUmdLogFileLocked();
    }

    void SetUmdMask(uint32_t mask) noexcept { umd_mask_.store(mask, std::memory_order_relaxed); }
    uint32_t GetUmdMask() const noexcept { return umd_mask_.load(std::memory_order_relaxed); }

    void SetUmdVerboseMask(uint32_t mask) noexcept {
        umd_verbose_mask_.store(mask, std::memory_order_relaxed);
    }
    uint32_t GetUmdVerboseMask() const noexcept {
        return umd_verbose_mask_.load(std::memory_order_relaxed);
    }

    void SetTraceMask(uint32_t mask) noexcept
    {
        const uint32_t prev = trace_mask_.exchange(mask, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (mask != 0U) {
            TryOpenTraceMarkerLocked();
            if (prev == 0U && trace_marker_fd_ < 0) {
                (void)OpenTraceFileLocked();
            }
        } else if (prev != 0U) {
            CloseTraceMarkerLocked();
            CloseTraceFileLocked();
        }
    }
    uint32_t GetTraceMask() const noexcept { return trace_mask_.load(std::memory_order_relaxed); }

    bool IsUmdEnabled(uint32_t bit) const noexcept
    {
        return CAM_MASK_ENABLED(GetUmdMask(), bit);
    }

    bool IsUmdVerboseEnabled(uint32_t bit) const noexcept
    {
        return CAM_MASK_ENABLED(GetUmdVerboseMask(), bit);
    }

    bool IsTraceEnabled(uint32_t bit) const noexcept
    {
        return CAM_MASK_ENABLED(GetTraceMask(), bit);
    }

    bool IsKernelTraceMarkerActive() const noexcept
    {
        std::lock_guard<std::mutex> lock(trace_mutex_);
        return trace_marker_fd_ >= 0;
    }

    std::string GetUmdLogPath() const
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        return umd_log_path_;
    }

    std::string GetTracePath() const
    {
        std::lock_guard<std::mutex> lock(trace_mutex_);
        return trace_file_path_;
    }

    static const char* FileBasename(const char* path) noexcept
    {
        if (!path) return "";
        const char* last = path;
        for (const char* p = path; *p != '\0'; ++p) {
            if (*p == '/' || *p == '\\') last = p + 1;
        }
        return last;
    }

    static int CachedKernelTid() noexcept
    {
        thread_local int tl_tid = static_cast<int>(::syscall(SYS_gettid));
        return tl_tid;
    }

    static double BootNowMs() noexcept
    {
        struct timespec ts {};
        if (::clock_gettime(CLOCK_BOOTTIME, &ts) == 0) {
            return static_cast<double>(ts.tv_sec) * 1000.0 +
                   static_cast<double>(ts.tv_nsec) * 1e-6;
        }
        return 0.0;
    }

    void Log(const char* domain, const char* group, const char* level,
             const char* func, int line, const char* fmt, ...) noexcept
    {
        char msg_buf[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, args);
        va_end(args);
        EmitFormatted(domain, group, level, nullptr, func, line, msg_buf);
    }

    void LogWithFile(const char* domain, const char* group, const char* level,
                     const char* file, const char* func, int line, const char* fmt, ...) noexcept
    {
        char msg_buf[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, args);
        va_end(args);
        EmitFormatted(domain, group, level, file, func, line, msg_buf);
    }

    void LogErr(const char* domain, const char* group, CamResult res,
                const char* func, int line, const char* fmt, ...) noexcept
    {
        char msg_buf[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, args);
        va_end(args);

        char full_buf[1152];
        std::snprintf(full_buf, sizeof(full_buf), "[%s(%d)] %s",
                      CamResultToStr(res), static_cast<int>(res), msg_buf);
        EmitFormatted(domain, group, "ERR", nullptr, func, line, full_buf);
    }

    void LogErrWithFile(const char* domain, const char* group, CamResult res,
                        const char* file, const char* func, int line, const char* fmt, ...) noexcept
    {
        char msg_buf[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, args);
        va_end(args);

        char full_buf[1152];
        std::snprintf(full_buf, sizeof(full_buf), "[%s(%d)] %s",
                      CamResultToStr(res), static_cast<int>(res), msg_buf);
        EmitFormatted(domain, group, "ERR", file, func, line, full_buf);
    }

private:
    void EmitFormatted(const char* domain, const char* group, const char* level,
                       const char* file, const char* func, int line, const char* msg_buf) noexcept
    {
        const double boot_ms = BootNowMs();
        const int tid = CachedKernelTid();
        const auto now = std::chrono::system_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            now.time_since_epoch()) % 1000;
        const std::time_t tt = std::chrono::system_clock::to_time_t(now);
        std::tm tm_now{};
        localtime_r(&tt, &tm_now);

        const char* base = FileBasename(file);
        char loc_buf[160];
        if (base && base[0] != '\0') {
            std::snprintf(loc_buf, sizeof(loc_buf), "%s:%d(%s)", base, line, func ? func : "?");
        } else {
            std::snprintf(loc_buf, sizeof(loc_buf), "%s:%d", func ? func : "?", line);
        }

        char line_buf[1408];
        const int n = std::snprintf(
            line_buf, sizeof(line_buf),
            "%04d-%02d-%02d %02d:%02d:%02d.%03lld [B:%.3f] [T:%d] [%s][%s][%s] %s - %s\n",
            tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
            tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec,
            static_cast<long long>(ms.count()),
            boot_ms, tid, domain, group, level, loc_buf, msg_buf);
        if (n <= 0) return;

        std::lock_guard<std::mutex> lock(io_mutex_);
        if (umd_fp_) {
            if (umd_bytes_written_ + static_cast<size_t>(n) > max_file_bytes_) {
                (void)OpenUmdLogFileLocked();
            }
            if (umd_fp_) {
                std::fwrite(line_buf, 1, static_cast<size_t>(n), umd_fp_);
                umd_bytes_written_ += static_cast<size_t>(n);
                ++umd_unflushed_lines_;
                const bool is_urgent = (level && (level[0] == 'E' || level[0] == 'W'));
                if (is_urgent || umd_unflushed_lines_ >= 16U) {
                    std::fflush(umd_fp_);
                    umd_unflushed_lines_ = 0;
                }
            }
        }
        if (echo_console_ || !umd_fp_) {
            std::fwrite(line_buf, 1, static_cast<size_t>(n), stderr);
        }
    }

public:

    void TraceBegin(uint32_t trace_bit, const char* name) noexcept
    {
        if (!IsTraceEnabled(trace_bit)) return;

        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (trace_marker_fd_ >= 0) {
            char buf[256];
            const int n = std::snprintf(buf, sizeof(buf), "B|%d|%s", pid_, name);
            if (n > 0) {
                const ssize_t wr = ::write(trace_marker_fd_, buf, static_cast<size_t>(n));
                (void)wr;
            }
            return;
        }
        WriteJsonEventLocked(trace_bit, name, 'B', 0);
    }

    void TraceEnd(uint32_t trace_bit, const char* name) noexcept
    {
        if (!IsTraceEnabled(trace_bit)) return;

        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (trace_marker_fd_ >= 0) {
            char buf[64];
            const int n = std::snprintf(buf, sizeof(buf), "E|%d", pid_);
            if (n > 0) {
                const ssize_t wr = ::write(trace_marker_fd_, buf, static_cast<size_t>(n));
                (void)wr;
            }
            return;
        }
        WriteJsonEventLocked(trace_bit, name, 'E', 0);
    }

    void TraceCounter(uint32_t trace_bit, const char* name, int64_t value) noexcept
    {
        if (!IsTraceEnabled(trace_bit)) return;

        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (trace_marker_fd_ >= 0) {
            char buf[256];
            const int n = std::snprintf(buf, sizeof(buf), "C|%d|%s|%lld",
                                        pid_, name, static_cast<long long>(value));
            if (n > 0) {
                const ssize_t wr = ::write(trace_marker_fd_, buf, static_cast<size_t>(n));
                (void)wr;
            }
            return;
        }
        WriteJsonEventLocked(trace_bit, name, 'C', value);
    }

    // Android atrace / Perfetto cross-thread Async Track Events (S|pid|name|cookie, F|pid|name|cookie)
    // Used by CamX DRQ WaitDep spans and HAL3 end-to-end CaptureRequest spans across threads!
    void TraceAsyncBegin(uint32_t trace_bit, const char* name, int64_t cookie) noexcept
    {
        if (!IsTraceEnabled(trace_bit)) return;

        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (trace_marker_fd_ >= 0) {
            char buf[256];
            const int n = std::snprintf(buf, sizeof(buf), "S|%d|%s|%lld",
                                        pid_, name, static_cast<long long>(cookie));
            if (n > 0) {
                const ssize_t wr = ::write(trace_marker_fd_, buf, static_cast<size_t>(n));
                (void)wr;
            }
            return;
        }
        WriteJsonEventLocked(trace_bit, name, 'b', cookie);
    }

    void TraceAsyncEnd(uint32_t trace_bit, const char* name, int64_t cookie) noexcept
    {
        if (!IsTraceEnabled(trace_bit)) return;

        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (trace_marker_fd_ >= 0) {
            char buf[256];
            const int n = std::snprintf(buf, sizeof(buf), "F|%d|%s|%lld",
                                        pid_, name, static_cast<long long>(cookie));
            if (n > 0) {
                const ssize_t wr = ::write(trace_marker_fd_, buf, static_cast<size_t>(n));
                (void)wr;
            }
            return;
        }
        WriteJsonEventLocked(trace_bit, name, 'e', cookie);
    }

    void CloseFiles() noexcept
    {
        {
            std::lock_guard<std::mutex> lock(io_mutex_);
            if (umd_fp_) {
                std::fflush(umd_fp_);
                std::fclose(umd_fp_);
                umd_fp_ = nullptr;
                umd_unflushed_lines_ = 0;
            }
        }
        {
            std::lock_guard<std::mutex> lock(trace_mutex_);
            CloseTraceMarkerLocked();
            CloseTraceFileLocked();
        }
    }

private:
    LogManager() : pid_(static_cast<int>(::getpid())) {}

    static std::string MakeTimestamp()
    {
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

    void TryOpenTraceMarkerLocked() noexcept
    {
        if (trace_marker_fd_ >= 0) return;
        trace_marker_fd_ = ::open("/sys/kernel/tracing/trace_marker", O_WRONLY | O_CLOEXEC);
        if (trace_marker_fd_ < 0) {
            trace_marker_fd_ = ::open("/sys/kernel/debug/tracing/trace_marker", O_WRONLY | O_CLOEXEC);
        }
    }

    void CloseTraceMarkerLocked() noexcept
    {
        if (trace_marker_fd_ >= 0) {
            ::close(trace_marker_fd_);
            trace_marker_fd_ = -1;
        }
    }

    CamResult OpenUmdLogFileLocked()
    {
        if (umd_fp_) {
            std::fclose(umd_fp_);
            umd_fp_ = nullptr;
        }
        umd_log_path_ = base_log_dir_ + "/umd/cam_umd_" + MakeTimestamp() + ".log";
        umd_fp_ = std::fopen(umd_log_path_.c_str(), "a");
        if (!umd_fp_) {
            return CAM_RESULT_E_IO;
        }
        umd_bytes_written_ = 0;
        return CAM_RESULT_SUCCESS;
    }

    CamResult OpenTraceFileLocked()
    {
        if (base_log_dir_.empty()) return CAM_RESULT_E_NOT_READY;
        CloseTraceFileLocked();
        trace_file_path_ = base_log_dir_ + "/trace/cam_trace_" + MakeTimestamp() + ".json";
        trace_fp_ = std::fopen(trace_file_path_.c_str(), "w");
        if (!trace_fp_) {
            return CAM_RESULT_E_IO;
        }
        std::fputs("{\"traceEvents\":[\n", trace_fp_);
        std::fflush(trace_fp_);
        trace_first_event_ = true;
        return CAM_RESULT_SUCCESS;
    }

    void CloseTraceFileLocked() noexcept
    {
        if (trace_fp_) {
            std::fputs("\n]}\n", trace_fp_);
            std::fclose(trace_fp_);
            trace_fp_ = nullptr;
        }
    }

    void WriteJsonEventLocked(uint32_t trace_bit, const char* name, char phase,
                              int64_t counter_val) noexcept
    {
        if (!trace_fp_ && !base_log_dir_.empty()) {
            (void)OpenTraceFileLocked();
        }
        if (!trace_fp_) return;

        const uint64_t ts_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        const size_t tid = std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xFFFFU;

        if (!trace_first_event_) {
            std::fputs(",\n", trace_fp_);
        }
        trace_first_event_ = false;
        if (phase == 'C') {
            std::fprintf(trace_fp_,
                         "  {\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"C\",\"ts\":%llu,\"pid\":%d,\"args\":{\"val\":%lld}}",
                         name, TraceGroupName(trace_bit),
                         static_cast<unsigned long long>(ts_us), pid_,
                         static_cast<long long>(counter_val));
        } else if (phase == 'b' || phase == 'e') {
            std::fprintf(trace_fp_,
                         "  {\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"%c\",\"ts\":%llu,\"pid\":%d,\"id\":%lld}",
                         name, TraceGroupName(trace_bit), phase,
                         static_cast<unsigned long long>(ts_us), pid_,
                         static_cast<long long>(counter_val));
        } else {
            std::fprintf(trace_fp_,
                         "  {\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"%c\",\"ts\":%llu,\"pid\":%d,\"tid\":%zu}",
                         name, TraceGroupName(trace_bit), phase,
                         static_cast<unsigned long long>(ts_us), pid_, tid);
        }
        std::fflush(trace_fp_);
    }

    int pid_{0};
    std::atomic<uint32_t> umd_mask_{UMD_LOG_DEFAULT};
    std::atomic<uint32_t> umd_verbose_mask_{UMD_VERBOSE_DEFAULT};
    std::atomic<uint32_t> trace_mask_{TRACE_MASK_DEFAULT};

    mutable std::mutex io_mutex_;
    std::string base_log_dir_;
    std::string umd_log_path_;
    std::FILE* umd_fp_{nullptr};
    size_t umd_bytes_written_{0};
    size_t umd_unflushed_lines_{0};
    size_t max_file_bytes_{10U * 1024U * 1024U};
    bool echo_console_{false};

    mutable std::mutex trace_mutex_;
    int trace_marker_fd_{-1};
    std::string trace_file_path_;
    std::FILE* trace_fp_{nullptr};
    bool trace_first_event_{true};
};

class ScopedTrace {
public:
    ScopedTrace(uint32_t trace_bit, const char* name) noexcept
        : trace_bit_(trace_bit), name_(name),
          enabled_(LogManager::Instance().IsTraceEnabled(trace_bit))
    {
        if (enabled_) {
            LogManager::Instance().TraceBegin(trace_bit_, name_);
        }
    }

    ~ScopedTrace() noexcept
    {
        if (enabled_) {
            LogManager::Instance().TraceEnd(trace_bit_, name_);
        }
    }

private:
    uint32_t trace_bit_;
    const char* name_;
    bool enabled_;
};

class ScopedTraceFmt {
public:
    ScopedTraceFmt(uint32_t trace_bit, const char* fmt, ...) noexcept
        : trace_bit_(trace_bit),
          enabled_(LogManager::Instance().IsTraceEnabled(trace_bit))
    {
        if (enabled_) {
            va_list args;
            va_start(args, fmt);
            std::vsnprintf(buf_, sizeof(buf_), fmt, args);
            va_end(args);
            LogManager::Instance().TraceBegin(trace_bit_, buf_);
        }
    }

    ~ScopedTraceFmt() noexcept
    {
        if (enabled_) {
            LogManager::Instance().TraceEnd(trace_bit_, buf_);
        }
    }

private:
    uint32_t trace_bit_;
    bool enabled_;
    char buf_[192]{};
};

/**
 * @brief Qualcomm CAMX_TRACE_INT-style frame pulse counter (0 -> frame_seq -> 0).
 * Renders in Perfetto as a flat 0 baseline with crisp vertical needles spaced by
 * frame period (e.g. 16.67ms @ 60fps); hovering shows exact frame_seq, zooming in
 * shows a rectangular pulse.
 */
class ScopedFramePulse {
public:
    ScopedFramePulse(uint32_t trace_bit, const char* track_name, uint64_t frame_seq) noexcept
        : trace_bit_(trace_bit), track_name_(track_name),
          enabled_(LogManager::Instance().IsTraceEnabled(trace_bit))
    {
        if (enabled_) {
            const int64_t val = frame_seq > 0 ? static_cast<int64_t>(frame_seq) : 1;
            LogManager::Instance().TraceCounter(trace_bit_, track_name_, val);
        }
    }

    ~ScopedFramePulse() noexcept
    {
        if (enabled_) {
            LogManager::Instance().TraceCounter(trace_bit_, track_name_, 0);
        }
    }

private:
    uint32_t trace_bit_;
    const char* track_name_;
    bool enabled_;
};

}  // namespace cam

#define UMD_LOG(group_bit, ...)                                                 \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsUmdEnabled(group_bit)) {            \
            ::cam::LogManager::Instance().LogWithFile(                          \
                "UMD", UmdLogGroupName(group_bit), "INFO",                      \
                __FILE__, __func__, __LINE__, __VA_ARGS__);                     \
        }                                                                       \
    } while (0)

#define UMD_LOG_VERBOSE(group_bit, ...)                                         \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsUmdVerboseEnabled(group_bit)) {     \
            ::cam::LogManager::Instance().LogWithFile(                          \
                "UMD", UmdLogGroupName(group_bit), "VERB",                      \
                __FILE__, __func__, __LINE__, __VA_ARGS__);                     \
        }                                                                       \
    } while (0)

// Severity-level warning (orthogonal to umdLogMask, like Qualcomm CAM_WARN):
// always emitted & flushed immediately for drops, stalls, degradations & timeouts.
#define UMD_LOG_WARN(group_bit, ...)                                            \
    do {                                                                        \
        ::cam::LogManager::Instance().LogWithFile(                              \
            "UMD", UmdLogGroupName(group_bit), "WARN",                          \
            __FILE__, __func__, __LINE__, __VA_ARGS__);                         \
    } while (0)

#define UMD_LOG_ERR(group_bit, res, ...)                                        \
    do {                                                                        \
        ::cam::LogManager::Instance().LogErrWithFile(                           \
            "UMD", UmdLogGroupName(group_bit), (res),                           \
            __FILE__, __func__, __LINE__, __VA_ARGS__);                         \
    } while (0)

#define CAM_TRACE(trace_bit, ...)                                               \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsTraceEnabled(trace_bit)) {          \
            ::cam::LogManager::Instance().LogWithFile(                          \
                "TRACE", TraceGroupName(trace_bit), "TRC",                      \
                __FILE__, __func__, __LINE__, __VA_ARGS__);                     \
        }                                                                       \
    } while (0)

#define CAM_TRACE_CONCAT_IMPL(a, b) a##b
#define CAM_TRACE_CONCAT(a, b) CAM_TRACE_CONCAT_IMPL(a, b)

#define CAM_TRACE_SCOPE(trace_bit, name)                                        \
    ::cam::ScopedTrace CAM_TRACE_CONCAT(_cam_trace_scope_, __LINE__)(           \
        (trace_bit), (name))

#define CAM_TRACE_SCOPE_FMT(trace_bit, ...)                                     \
    ::cam::ScopedTraceFmt CAM_TRACE_CONCAT(_cam_trace_fmt_, __LINE__)(          \
        (trace_bit), __VA_ARGS__)

#define CAM_TRACE_COUNTER(trace_bit, name, val)                                 \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsTraceEnabled(trace_bit)) {          \
            ::cam::LogManager::Instance().TraceCounter(                         \
                (trace_bit), (name), static_cast<int64_t>(val));                \
        }                                                                       \
    } while (0)

#define CAM_TRACE_FRAME_PULSE(trace_bit, track_name, frame_seq)                 \
    ::cam::ScopedFramePulse CAM_TRACE_CONCAT(_cam_trace_pulse_, __LINE__)(      \
        (trace_bit), (track_name), (frame_seq))

#define CAM_TRACE_ASYNC_BEGIN(trace_bit, name, cookie)                          \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsTraceEnabled(trace_bit)) {          \
            ::cam::LogManager::Instance().TraceAsyncBegin(                      \
                (trace_bit), (name), static_cast<int64_t>(cookie));             \
        }                                                                       \
    } while (0)

#define CAM_TRACE_ASYNC_END(trace_bit, name, cookie)                            \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsTraceEnabled(trace_bit)) {          \
            ::cam::LogManager::Instance().TraceAsyncEnd(                        \
                (trace_bit), (name), static_cast<int64_t>(cookie));             \
        }                                                                       \
    } while (0)
