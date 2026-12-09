#pragma once

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <mutex>

#include "cam_logmask.h"
#include "cam_result.h"

namespace cam {

class LogManager {
public:
    static LogManager& Instance()
    {
        static LogManager instance;
        return instance;
    }

    void SetUmdMask(uint32_t mask) noexcept { umd_mask_.store(mask, std::memory_order_relaxed); }
    uint32_t GetUmdMask() const noexcept { return umd_mask_.load(std::memory_order_relaxed); }

    void SetTraceMask(uint32_t mask) noexcept { trace_mask_.store(mask, std::memory_order_relaxed); }
    uint32_t GetTraceMask() const noexcept { return trace_mask_.load(std::memory_order_relaxed); }

    bool IsUmdEnabled(uint32_t bit) const noexcept
    {
        return CAM_MASK_ENABLED(GetUmdMask(), bit);
    }

    bool IsTraceEnabled(uint32_t bit) const noexcept
    {
        return CAM_MASK_ENABLED(GetTraceMask(), bit);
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

        std::lock_guard<std::mutex> lock(io_mutex_);
        std::fprintf(stderr, "%02d:%02d:%02d.%03lld [%s][%s][%s] %s:%d - %s\n",
                     tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec,
                     static_cast<long long>(ms.count()),
                     domain, group, level, func, line, msg_buf);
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

private:
    LogManager() = default;
    std::atomic<uint32_t> umd_mask_{UMD_LOG_DEFAULT};
    std::atomic<uint32_t> trace_mask_{TRACE_MASK_DEFAULT};
    std::mutex io_mutex_;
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
