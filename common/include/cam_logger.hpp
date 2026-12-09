#pragma once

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
 * @brief UMD Offline File Logger + Perfetto-compatible Chrome Trace JSON writer.
 *
 * - UMD logs are written strictly to dedicated files under <log_dir>/umd/
 *   (no terminal spam by default; optional console echo via SetConsoleOutput).
 * - KMD logs remain strictly in Linux kernel ring buffer (captured separately
 *   via cam_diag.sh grab-kmd into <log_dir>/kmd/).
 * - Perfetto traces are written as Chrome Trace Event JSON under <log_dir>/trace/
 *   and can be opened directly in https://ui.perfetto.dev.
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

        std::error_code ec;
        std::filesystem::create_directories(base_log_dir_ + "/umd", ec);
        if (ec) return CAM_RESULT_E_IO;
        std::filesystem::create_directories(base_log_dir_ + "/trace", ec);
        if (ec) return CAM_RESULT_E_IO;

        return OpenUmdLogFileLocked();
    }

    void SetUmdMask(uint32_t mask) noexcept { umd_mask_.store(mask, std::memory_order_relaxed); }
    uint32_t GetUmdMask() const noexcept { return umd_mask_.load(std::memory_order_relaxed); }

    void SetTraceMask(uint32_t mask) noexcept
    {
        const uint32_t prev = trace_mask_.exchange(mask, std::memory_order_relaxed);
        if (prev == 0U && mask != 0U) {
            std::lock_guard<std::mutex> lock(trace_mutex_);
            (void)OpenTraceFileLocked();
        } else if (prev != 0U && mask == 0U) {
            std::lock_guard<std::mutex> lock(trace_mutex_);
            CloseTraceFileLocked();
        }
    }
    uint32_t GetTraceMask() const noexcept { return trace_mask_.load(std::memory_order_relaxed); }

    bool IsUmdEnabled(uint32_t bit) const noexcept
    {
        return CAM_MASK_ENABLED(GetUmdMask(), bit);
    }

    bool IsTraceEnabled(uint32_t bit) const noexcept
    {
        return CAM_MASK_ENABLED(GetTraceMask(), bit);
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

    void Log(const char* domain, const char* group, const char* level,
             const char* func, int line, const char* fmt, ...) noexcept
    {
        char msg_buf[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, args);
        va_end(args);

        const auto now = std::chrono::system_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            now.time_since_epoch()) % 1000;
        const std::time_t tt = std::chrono::system_clock::to_time_t(now);
        std::tm tm_now{};
        localtime_r(&tt, &tm_now);

        char line_buf[1280];
        const int n = std::snprintf(
            line_buf, sizeof(line_buf),
            "%04d-%02d-%02d %02d:%02d:%02d.%03lld [%s][%s][%s] %s:%d - %s\n",
            tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
            tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec,
            static_cast<long long>(ms.count()),
            domain, group, level, func, line, msg_buf);
        if (n <= 0) return;

        std::lock_guard<std::mutex> lock(io_mutex_);
        if (umd_fp_) {
            if (umd_bytes_written_ + static_cast<size_t>(n) > max_file_bytes_) {
                (void)OpenUmdLogFileLocked();
            }
            if (umd_fp_) {
                std::fwrite(line_buf, 1, static_cast<size_t>(n), umd_fp_);
                std::fflush(umd_fp_);
                umd_bytes_written_ += static_cast<size_t>(n);
            }
        }
        if (echo_console_ || !umd_fp_) {
            std::fwrite(line_buf, 1, static_cast<size_t>(n), stderr);
        }
    }

    void LogErr(const char* domain, const char* group, CamResult res,
                const char* func, int line, const char* fmt, ...) noexcept
    {
        char msg_buf[1024];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(msg_buf, sizeof(msg_buf), fmt, args);
        va_end(args);

        Log(domain, group, "ERR", func, line, "[%s(%d)] %s",
            CamResultToStr(res), static_cast<int>(res), msg_buf);
    }

    void TraceEvent(uint32_t trace_bit, const char* name, char phase) noexcept
    {
        if (!IsTraceEnabled(trace_bit)) return;

        const uint64_t ts_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        const size_t tid = std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xFFFFU;

        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (!trace_fp_ && !base_log_dir_.empty()) {
            (void)OpenTraceFileLocked();
        }
        if (!trace_fp_) return;

        if (!trace_first_event_) {
            std::fputs(",\n", trace_fp_);
        }
        trace_first_event_ = false;
        std::fprintf(trace_fp_,
                     "  {\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"%c\",\"ts\":%llu,\"pid\":1,\"tid\":%zu}",
                     name, TraceGroupName(trace_bit), phase,
                     static_cast<unsigned long long>(ts_us), tid);
        std::fflush(trace_fp_);
    }

    void CloseFiles() noexcept
    {
        {
            std::lock_guard<std::mutex> lock(io_mutex_);
            if (umd_fp_) {
                std::fclose(umd_fp_);
                umd_fp_ = nullptr;
            }
        }
        {
            std::lock_guard<std::mutex> lock(trace_mutex_);
            CloseTraceFileLocked();
        }
    }

private:
    LogManager() = default;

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

    std::atomic<uint32_t> umd_mask_{UMD_LOG_DEFAULT};
    std::atomic<uint32_t> trace_mask_{TRACE_MASK_DEFAULT};

    mutable std::mutex io_mutex_;
    std::string base_log_dir_;
    std::string umd_log_path_;
    std::FILE* umd_fp_{nullptr};
    size_t umd_bytes_written_{0};
    size_t max_file_bytes_{10U * 1024U * 1024U};
    bool echo_console_{false};

    mutable std::mutex trace_mutex_;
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
            LogManager::Instance().TraceEvent(trace_bit_, name_, 'B');
        }
    }

    ~ScopedTrace() noexcept
    {
        if (enabled_) {
            LogManager::Instance().TraceEvent(trace_bit_, name_, 'E');
        }
    }

private:
    uint32_t trace_bit_;
    const char* name_;
    bool enabled_;
};

}  // namespace cam

#define UMD_LOG(group_bit, ...)                                                 \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsUmdEnabled(group_bit)) {            \
            ::cam::LogManager::Instance().Log(                                  \
                "UMD", UmdLogGroupName(group_bit), "INFO",                      \
                __func__, __LINE__, __VA_ARGS__);                               \
        }                                                                       \
    } while (0)

#define UMD_LOG_ERR(group_bit, res, ...)                                        \
    do {                                                                        \
        ::cam::LogManager::Instance().LogErr(                                   \
            "UMD", UmdLogGroupName(group_bit), (res),                           \
            __func__, __LINE__, __VA_ARGS__);                                   \
    } while (0)

#define CAM_TRACE(trace_bit, ...)                                               \
    do {                                                                        \
        if (::cam::LogManager::Instance().IsTraceEnabled(trace_bit)) {          \
            ::cam::LogManager::Instance().Log(                                  \
                "TRACE", TraceGroupName(trace_bit), "TRC",                      \
                __func__, __LINE__, __VA_ARGS__);                               \
        }                                                                       \
    } while (0)

#define CAM_TRACE_CONCAT_IMPL(a, b) a##b
#define CAM_TRACE_CONCAT(a, b) CAM_TRACE_CONCAT_IMPL(a, b)
#define CAM_TRACE_SCOPE(trace_bit, name)                                        \
    ::cam::ScopedTrace CAM_TRACE_CONCAT(_cam_trace_scope_, __LINE__)(           \
        (trace_bit), (name))
