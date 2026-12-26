#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "cam_core/thread_affinity.hpp"
#include "cam_logger.hpp"
#include "cam_result.h"

namespace cam::core {

/**
 * @brief Qualcomm CamX/CSLFence-inspired synchronization primitive for UMD pipeline nodes.
 * Supports non-blocking Signal() and bounded Wait(timeout_ms) returning CamResult.
 */
class CamFence {
public:
    using SignalCallback = std::function<void(const std::string& tag, uint64_t signal_ts_us, CamResult status)>;

    explicit CamFence(uint64_t fence_id = 0, std::string tag = "fence")
        : fence_id_(fence_id), tag_(std::move(tag)) {
        callbacks_.reserve(2);
    }

    CamResult Signal(CamResult signal_status = CAM_RESULT_SUCCESS) {
        CAM_TRACE_SCOPE_FMT(TRACE_MASK_FENCE, "CamFence::Signal[%s]", tag_.c_str());
        std::vector<SignalCallback> cbs;
        uint64_t ts_us = 0;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (signaled_) return CAM_RESULT_SUCCESS;
            ts_us = SteadyNowUs();
            signaled_ = true;
            status_ = signal_status;
            signal_ts_us_ = ts_us;
            cbs.swap(callbacks_);
        }
        cv_.notify_all();
        for (auto& cb : cbs) {
            if (cb) cb(tag_, ts_us, signal_status);
        }
        UMD_LOG(UMD_LOG_FENCE, "signaled fence[%llu:%s] status=%s",
                static_cast<unsigned long long>(fence_id_), tag_.c_str(),
                CamResultToStr(signal_status));
        return CAM_RESULT_SUCCESS;
    }

    // Event-driven dependency registration used by DRQ (zero polling, deadlock-free)
    void RegisterCallback(SignalCallback cb) {
        if (!cb) return;
        bool already = false;
        uint64_t ts_us = 0;
        CamResult st = CAM_RESULT_SUCCESS;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (signaled_) {
                already = true;
                ts_us = signal_ts_us_;
                st = status_;
            } else {
                callbacks_.push_back(std::move(cb));
            }
        }
        if (already) {
            cb(tag_, ts_us, st);
        }
    }

    CamResult Wait(uint32_t timeout_ms) {
        CAM_TRACE_SCOPE_FMT(TRACE_MASK_FENCE, "CamFence::Wait[%s]", tag_.c_str());
        std::unique_lock<std::mutex> lock(mtx_);
        if (!signaled_) {
            const bool ok = cv_.wait_for(
                lock, std::chrono::milliseconds(timeout_ms),
                [this]() { return signaled_; });
            if (!ok) {
                UMD_LOG(UMD_LOG_FENCE, "timeout waiting fence[%llu:%s] (%u ms)",
                        static_cast<unsigned long long>(fence_id_), tag_.c_str(), timeout_ms);
                return CAM_RESULT_E_TIMEOUT;
            }
        }
        return status_;
    }

    bool IsSignaled() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return signaled_;
    }

    uint64_t SignalTimestampUs() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return signal_ts_us_;
    }

    CamResult Status() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return status_;
    }

    uint64_t Id() const noexcept { return fence_id_; }
    const std::string& Tag() const noexcept { return tag_; }

private:
    static uint64_t SteadyNowUs() {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
    }

    uint64_t fence_id_;
    std::string tag_;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    bool signaled_{false};
    uint64_t signal_ts_us_{0};
    CamResult status_{CAM_RESULT_SUCCESS};
    std::vector<SignalCallback> callbacks_;
};

/**
 * @brief Node input/output fence dependency descriptor (CamX Pipeline Node Dependency).
 */
struct NodeDependency {
    std::string node_name;
    std::vector<std::shared_ptr<CamFence>> wait_fences;
    std::shared_ptr<CamFence> signal_fence;

    CamResult WaitAll(uint32_t timeout_ms) const {
        CAM_TRACE_SCOPE(TRACE_MASK_FENCE, "NodeDependency::WaitAll");
        for (const auto& f : wait_fences) {
            if (!f) continue;
            CamResult res = f->Wait(timeout_ms);
            if (CAM_FAILED(res)) {
                return res;
            }
        }
        return CAM_RESULT_SUCCESS;
    }

    void SignalOut(CamResult res = CAM_RESULT_SUCCESS) const {
        if (signal_fence) {
            (void)signal_fence->Signal(res);
        }
    }
};

/**
 * @brief Non-blocking producer / bounded consumer BufferQueue (CamX BufferQ style).
 *
 * Producer (KMD / capture thread) calls PushDropOldest() and NEVER blocks on slow
 * UMD algorithms. If UMD falls behind, oldest buffered frames are dropped cleanly
 * and counted so KMD keeps streaming at full sensor FPS.
 */
template <typename T>
class BufferQueue {
public:
    explicit BufferQueue(size_t capacity = 4, std::string name = "bufq")
        : capacity_(capacity > 0 ? capacity : 1), name_(std::move(name)) {}

    CamResult PushDropOldest(T&& item, bool* out_dropped_oldest = nullptr) {
        bool dropped = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (closed_) return CAM_RESULT_E_NOT_READY;
            if (queue_.size() >= capacity_) {
                queue_.pop_front();
                ++drop_count_;
                dropped = true;
            }
            queue_.push_back(std::move(item));
        }
        if (dropped) {
            UMD_LOG(UMD_LOG_BUFQ, "[%s] consumer slow -> dropped oldest frame (total_drops=%llu)",
                    name_.c_str(), static_cast<unsigned long long>(drop_count_.load()));
        }
        if (out_dropped_oldest) *out_dropped_oldest = dropped;
        cv_.notify_one();
        return CAM_RESULT_SUCCESS;
    }

    CamResult PopWait(T& out_item, uint32_t timeout_ms) {
        std::unique_lock<std::mutex> lock(mtx_);
        const bool ok = cv_.wait_for(
            lock, std::chrono::milliseconds(timeout_ms),
            [this]() { return !queue_.empty() || closed_; });
        if (!ok) return CAM_RESULT_E_TIMEOUT;
        if (queue_.empty()) return CAM_RESULT_E_NOT_READY;
        out_item = std::move(queue_.front());
        queue_.pop_front();
        return CAM_RESULT_SUCCESS;
    }

    CamResult SnapshotAll(std::vector<T>& out_items) const {
        std::lock_guard<std::mutex> lock(mtx_);
        if (queue_.empty()) return CAM_RESULT_E_NOT_READY;
        out_items.assign(queue_.begin(), queue_.end());
        return CAM_RESULT_SUCCESS;
    }

    CamResult PeekLatest(T& out_item) const {
        std::lock_guard<std::mutex> lock(mtx_);
        if (queue_.empty()) return CAM_RESULT_E_NOT_READY;
        out_item = queue_.back();
        return CAM_RESULT_SUCCESS;
    }

    void Clear() {
        std::lock_guard<std::mutex> lock(mtx_);
        queue_.clear();
    }

    void Close() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    void Reset() {
        std::lock_guard<std::mutex> lock(mtx_);
        closed_ = false;
        queue_.clear();
    }

    uint64_t DropCount() const noexcept { return drop_count_.load(std::memory_order_relaxed); }

    size_t Size() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return queue_.size();
    }

private:
    size_t capacity_;
    std::string name_;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<T> queue_;
    bool closed_{false};
    std::atomic<uint64_t> drop_count_{0};
};

/**
 * @brief Pre-faulted Recyclable Frame ByteBufferPool (CamX BufferPool style).
 *
 * Eliminates 120x/sec glibc mmap/munmap syscalls & ~40k/sec minor page faults for
 * >128KB NV12 frames (1.38MB @ 720p). Returned buffers keep their heap capacity
 * warm and pre-faulted across the entire lifetime of the camera session.
 */
class ByteBufferPool {
public:
    struct Stats {
        size_t pooled_now{0};
        size_t max_buffers{0};
        uint64_t hits{0};
        uint64_t misses{0};
        uint64_t returns{0};
    };

    explicit ByteBufferPool(size_t max_buffers = 24, size_t prealloc_bytes = 0)
        : max_buffers_(max_buffers > 0 ? max_buffers : 16) {
        if (prealloc_bytes > 0) {
            Prewarm(max_buffers_ / 2 > 0 ? max_buffers_ / 2 : 1, prealloc_bytes);
        }
    }

    ~ByteBufferPool() {
        Clear();
    }

    void Prewarm(size_t count, size_t bytes) {
        std::lock_guard<std::mutex> lock(mtx_);
        used_ = true;
        while (pool_.size() < count && pool_.size() < max_buffers_) {
            std::vector<uint8_t> buf(bytes, 0);  // Touch pages once to eliminate runtime faults
            PinBufferLocked(buf);
            pool_.push_back(std::move(buf));
        }
    }

    std::vector<uint8_t> Acquire(size_t min_bytes) {
        std::vector<uint8_t> buf;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            used_ = true;
            if (!pool_.empty()) {
                buf = std::move(pool_.back());
                pool_.pop_back();
                ++hits_;
            } else {
                ++misses_;
            }
            if (buf.capacity() < min_bytes) {
                UnpinBufferLocked(buf);
                buf.reserve(min_bytes);
                buf.resize(min_bytes);
                PinBufferLocked(buf);
            } else {
                buf.resize(min_bytes);
            }
        }
        return buf;
    }

    void Release(std::vector<uint8_t>&& buf) {
        if (buf.capacity() == 0) return;
        std::lock_guard<std::mutex> lock(mtx_);
        // Only pool buffers when this pool is actively used via Prewarm()/Acquire() and has room.
        // Otherwise unlock and free heap capacity immediately so zero-copy sources never retain
        // ~2.76MB/frame inside an unused pool!
        if (used_ && pool_.size() < max_buffers_) {
            pool_.push_back(std::move(buf));
            ++returns_;
            return;
        }
        UnpinBufferLocked(buf);
        std::vector<uint8_t>().swap(buf);
    }

    void Clear() {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& reg : locked_regions_) {
            UnpinWorkingSetPages(reg.first, reg.second);
        }
        locked_regions_.clear();
        std::vector<std::vector<uint8_t>>().swap(pool_);
        used_ = false;
    }

    Stats GetStats() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return Stats{pool_.size(), max_buffers_, hits_, misses_, returns_};
    }

private:
    void PinBufferLocked(std::vector<uint8_t>& buf) noexcept {
        if (buf.empty()) return;
        void* ptr = buf.data();
        for (const auto& reg : locked_regions_) {
            if (reg.first == ptr) return;
        }
        size_t locked = 0U;
        if (PinWorkingSetPages(ptr, buf.capacity(), &locked) == MemoryPinResult::kMlockApplied &&
            locked > 0U) {
            locked_regions_.emplace_back(ptr, locked);
        }
    }

    void UnpinBufferLocked(const std::vector<uint8_t>& buf) noexcept {
        if (buf.capacity() == 0U || locked_regions_.empty()) return;
        void* ptr = const_cast<uint8_t*>(buf.data());
        for (size_t i = 0; i < locked_regions_.size(); ++i) {
            if (locked_regions_[i].first == ptr) {
                UnpinWorkingSetPages(locked_regions_[i].first, locked_regions_[i].second);
                locked_regions_[i] = locked_regions_.back();
                locked_regions_.pop_back();
                return;
            }
        }
    }

    size_t max_buffers_;
    mutable std::mutex mtx_;
    std::vector<std::vector<uint8_t>> pool_;
    std::vector<std::pair<void*, size_t>> locked_regions_;
    bool used_{false};
    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t returns_{0};
};

}  // namespace cam::core
