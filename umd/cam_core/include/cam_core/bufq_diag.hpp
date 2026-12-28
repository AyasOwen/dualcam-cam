#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "cam_logger.hpp"
#include "cam_logmask.h"
#include "cam_result.h"

namespace cam::core {

/**
 * @brief Lock-free hot-path predicates for opt-in BufferQ/Pool diagnostics.
 *
 * When UMD_LOG_BUFQ_DIAG and TRACE_MASK_BUFQ_DIAG are both OFF (default),
 * every diagnostic site exits on a single relaxed atomic load + bitmask check
 * with ZERO string formatting, ZERO steady_clock syscalls, and ZERO extra locks.
 */
inline bool IsBufqDiagLogEnabled() noexcept {
    return ::cam::LogManager::Instance().IsUmdEnabled(UMD_LOG_BUFQ_DIAG);
}

inline bool IsBufqDiagTraceEnabled() noexcept {
    return ::cam::LogManager::Instance().IsTraceEnabled(TRACE_MASK_BUFQ_DIAG);
}

inline bool IsBufqDiagEnabled() noexcept {
    return IsBufqDiagLogEnabled() || IsBufqDiagTraceEnabled();
}

/**
 * @brief Lock-free per-pool / per-node buffer availability & holder tracker.
 *
 * Clearly distinguishes three diagnostic classes under UMD_LOG_BUFQ_DIAG:
 *   1) [BUFQ_NO_BUFFER_DROP] : 0 available buffers/slots causing drop/evict/busy/overflow
 *   2) [BUFQ_HOLDER_STATE]   : per-node holder & in_flight breakdown (avail/cap + holders=[...])
 *   3) [BUFQ_LOCK_TIMEOUT] / [BUFQ_LOCK_WAIT] : business-logic lock/cv/fence wait or timeout
 */
class BufferPoolDiagTracker {
public:
    static constexpr size_t kMaxHolders = 16U;

    struct Snapshot {
        std::string pool_name;
        size_t capacity{0};
        size_t in_flight{0};
        size_t available{0};
        bool allows_overflow{false};
        uint64_t no_buffer_drops{0};
        uint64_t lock_timeouts{0};
        uint64_t lock_waits{0};
        std::vector<std::pair<std::string, uint32_t>> holders;
    };

    class ScopedHold {
    public:
        ScopedHold() noexcept = default;
        ScopedHold(BufferPoolDiagTracker* tracker, const char* holder_tag) noexcept
            : tracker_(tracker) {
            if (tracker_ && IsBufqDiagEnabled()) {
                slot_idx_ = tracker_->Acquire(holder_tag);
            }
        }
        ~ScopedHold() noexcept { Reset(); }

        ScopedHold(const ScopedHold&) = delete;
        ScopedHold& operator=(const ScopedHold&) = delete;

        ScopedHold(ScopedHold&& other) noexcept
            : tracker_(other.tracker_), slot_idx_(other.slot_idx_) {
            other.tracker_ = nullptr;
            other.slot_idx_ = -1;
        }

        ScopedHold& operator=(ScopedHold&& other) noexcept {
            if (this != &other) {
                Reset();
                tracker_ = other.tracker_;
                slot_idx_ = other.slot_idx_;
                other.tracker_ = nullptr;
                other.slot_idx_ = -1;
            }
            return *this;
        }

        void Reset() noexcept {
            if (tracker_ && slot_idx_ >= 0) {
                tracker_->Release(slot_idx_);
            }
            tracker_ = nullptr;
            slot_idx_ = -1;
        }

        bool Active() const noexcept { return tracker_ != nullptr && slot_idx_ >= 0; }

    private:
        BufferPoolDiagTracker* tracker_{nullptr};
        int slot_idx_{-1};
    };

    BufferPoolDiagTracker(std::string pool_name,
                          size_t capacity,
                          bool allows_overflow = false) noexcept
        : pool_name_(std::move(pool_name)),
          capacity_(capacity),
          allows_overflow_(allows_overflow) {}

    void SetCapacity(size_t capacity) noexcept {
        capacity_.store(capacity, std::memory_order_relaxed);
    }

    size_t Capacity() const noexcept {
        return capacity_.load(std::memory_order_relaxed);
    }

    size_t InFlight() const noexcept {
        const int64_t v = in_flight_.load(std::memory_order_relaxed);
        return v > 0 ? static_cast<size_t>(v) : 0U;
    }

    size_t Available() const noexcept {
        const size_t cap = Capacity();
        const size_t used = InFlight();
        return (cap > used) ? (cap - used) : 0U;
    }

    bool AllowsOverflow() const noexcept { return allows_overflow_; }
    const std::string& PoolName() const noexcept { return pool_name_; }

    // Lock-free acquire returning a direct slot index for O(1) Release().
    // Returns -1 immediately when UMD_LOG_BUFQ_DIAG and TRACE_MASK_BUFQ_DIAG are both OFF.
    int Acquire(const char* holder_tag) noexcept {
        if (!IsBufqDiagEnabled()) {
            return -1;
        }
        const int idx = FindOrAllocateSlot(holder_tag ? holder_tag : "unknown");
        if (idx >= 0) {
            slots_[static_cast<size_t>(idx)].count.fetch_add(1, std::memory_order_relaxed);
            in_flight_.fetch_add(1, std::memory_order_relaxed);
        }
        return idx;
    }

    void Release(int slot_idx) noexcept {
        if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= kMaxHolders) {
            return;
        }
        DecrementSlot(static_cast<size_t>(slot_idx));
    }

    // Tag-based acquire/release for value-returning pools (e.g. ByteBufferPool / ZslRing).
    // Safe across runtime mask toggles (never underflows if enabled mid-flight).
    void AcquireByTag(const char* holder_tag) noexcept {
        (void)Acquire(holder_tag);
    }

    void ReleaseByTag(const char* holder_tag) noexcept {
        if (in_flight_.load(std::memory_order_relaxed) <= 0) {
            return;
        }
        const int idx = FindSlot(holder_tag ? holder_tag : "unknown");
        if (idx >= 0) {
            DecrementSlot(static_cast<size_t>(idx));
        }
    }

    uint32_t HolderCount(const char* holder_tag) const noexcept {
        const int idx = FindSlot(holder_tag ? holder_tag : "unknown");
        if (idx < 0) return 0U;
        const int32_t c = slots_[static_cast<size_t>(idx)].count.load(std::memory_order_relaxed);
        return c > 0 ? static_cast<uint32_t>(c) : 0U;
    }

    void FormatHolders(char* out, size_t cap) const noexcept {
        if (!out || cap == 0U) return;
        size_t pos = 0U;
        bool any = false;
        for (size_t i = 0; i < kMaxHolders; ++i) {
            const char* tag = slots_[i].tag.load(std::memory_order_acquire);
            if (!tag) continue;
            const int32_t c = slots_[i].count.load(std::memory_order_relaxed);
            if (c <= 0) continue;
            const int n = std::snprintf(
                out + pos, (pos < cap) ? (cap - pos) : 0U,
                "%s%s:%d", any ? "," : "", tag, c);
            if (n > 0) {
                pos += static_cast<size_t>(n);
                if (pos >= cap) {
                    pos = cap - 1U;
                    break;
                }
            }
            any = true;
        }
        if (!any) {
            std::snprintf(out, cap, "none");
        }
    }

    Snapshot GetSnapshot() const {
        Snapshot snap{};
        snap.pool_name = pool_name_;
        snap.capacity = Capacity();
        snap.in_flight = InFlight();
        snap.available = (snap.capacity > snap.in_flight) ? (snap.capacity - snap.in_flight) : 0U;
        snap.allows_overflow = allows_overflow_;
        snap.no_buffer_drops = no_buffer_drops_.load(std::memory_order_relaxed);
        snap.lock_timeouts = lock_timeouts_.load(std::memory_order_relaxed);
        snap.lock_waits = lock_waits_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < kMaxHolders; ++i) {
            const char* tag = slots_[i].tag.load(std::memory_order_acquire);
            if (!tag) continue;
            const int32_t c = slots_[i].count.load(std::memory_order_relaxed);
            if (c > 0) {
                snap.holders.emplace_back(tag, static_cast<uint32_t>(c));
            }
        }
        return snap;
    }

    // (a) No available buffer / slot exhaustion drop or overflow event
    void LogNoBufferDrop(const char* node_name,
                         const char* reason = "NO_AVAILABLE_BUFFER",
                         size_t override_avail = SIZE_MAX,
                         size_t override_in_flight = SIZE_MAX,
                         uint64_t override_total_drops = UINT64_MAX) noexcept {
        if (!IsBufqDiagEnabled()) return;
        const uint64_t ev = no_buffer_drops_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        const size_t cap = Capacity();
        const size_t in_flt = (override_in_flight != SIZE_MAX) ? override_in_flight : InFlight();
        const size_t avail = (override_avail != SIZE_MAX)
                                 ? override_avail
                                 : ((cap > in_flt) ? (cap - in_flt) : 0U);
        const uint64_t drops = (override_total_drops != UINT64_MAX) ? override_total_drops : ev;

        if (IsBufqDiagTraceEnabled()) {
            EmitAvailTraceCounter(avail);
        }
        if (!IsBufqDiagLogEnabled()) return;
        if (ShouldEmitEvent(ev)) {
            char holders[256];
            FormatHolders(holders, sizeof(holders));
            UMD_LOG(UMD_LOG_BUFQ_DIAG,
                    "[BUFQ_NO_BUFFER_DROP] pool=%s node=%s avail=%zu/%zu in_flight=%zu drops=%llu holders=[%s] reason=%s",
                    pool_name_.c_str(),
                    node_name ? node_name : "unknown",
                    avail, cap, in_flt,
                    static_cast<unsigned long long>(drops),
                    holders,
                    reason ? reason : "NO_AVAILABLE_BUFFER");
        }
    }

    // (b) Per-node availability & holder state snapshot (low-freq or on-demand)
    void LogHolderState(const char* node_name,
                        size_t override_avail = SIZE_MAX,
                        size_t override_in_flight = SIZE_MAX) const noexcept {
        if (!IsBufqDiagEnabled()) return;
        const size_t cap = Capacity();
        const size_t in_flt = (override_in_flight != SIZE_MAX) ? override_in_flight : InFlight();
        const size_t avail = (override_avail != SIZE_MAX)
                                 ? override_avail
                                 : ((cap > in_flt) ? (cap - in_flt) : 0U);
        if (IsBufqDiagTraceEnabled()) {
            EmitAvailTraceCounter(avail);
        }
        if (!IsBufqDiagLogEnabled()) return;
        char holders[256];
        FormatHolders(holders, sizeof(holders));
        UMD_LOG(UMD_LOG_BUFQ_DIAG,
                "[BUFQ_HOLDER_STATE] pool=%s node=%s avail=%zu/%zu in_flight=%zu holders=[%s]",
                pool_name_.c_str(),
                node_name ? node_name : "unknown",
                avail, cap, in_flt, holders);
    }

    // (c) Business-logic lock / condition_variable / fence timeout (distinct from buffer exhaustion)
    void LogLockTimeout(const char* node_name,
                        const char* lock_name,
                        uint32_t timeout_ms,
                        uint64_t waited_us,
                        const char* lock_owner = nullptr,
                        const char* reason = "LOCK_WAIT_TIMEOUT",
                        size_t override_avail = SIZE_MAX,
                        size_t override_in_flight = SIZE_MAX) noexcept {
        if (!IsBufqDiagLogEnabled()) return;
        const uint64_t ev = lock_timeouts_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        if (!ShouldEmitEvent(ev)) return;
        const size_t cap = Capacity();
        const size_t in_flt = (override_in_flight != SIZE_MAX) ? override_in_flight : InFlight();
        const size_t avail = (override_avail != SIZE_MAX)
                                 ? override_avail
                                 : ((cap > in_flt) ? (cap - in_flt) : 0U);
        char holders[256];
        FormatHolders(holders, sizeof(holders));
        UMD_LOG(UMD_LOG_BUFQ_DIAG,
                "[BUFQ_LOCK_TIMEOUT] pool=%s node=%s lock=%s owner=%s timeout_ms=%u waited_us=%llu avail=%zu/%zu in_flight=%zu holders=[%s] reason=%s",
                pool_name_.c_str(),
                node_name ? node_name : "unknown",
                lock_name ? lock_name : "unknown",
                (lock_owner && lock_owner[0] != '\0') ? lock_owner : "none",
                timeout_ms,
                static_cast<unsigned long long>(waited_us),
                avail, cap, in_flt, holders,
                reason ? reason : "LOCK_WAIT_TIMEOUT");
    }

    // (c2) Over-threshold lock contention wait (succeeded after waiting)
    void LogLockWait(const char* node_name,
                     const char* lock_name,
                     uint64_t waited_us,
                     const char* lock_owner = nullptr,
                     size_t override_avail = SIZE_MAX,
                     size_t override_in_flight = SIZE_MAX) noexcept {
        if (!IsBufqDiagLogEnabled()) return;
        const uint64_t ev = lock_waits_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        if (!ShouldEmitEvent(ev)) return;
        const size_t cap = Capacity();
        const size_t in_flt = (override_in_flight != SIZE_MAX) ? override_in_flight : InFlight();
        const size_t avail = (override_avail != SIZE_MAX)
                                 ? override_avail
                                 : ((cap > in_flt) ? (cap - in_flt) : 0U);
        char holders[256];
        FormatHolders(holders, sizeof(holders));
        UMD_LOG(UMD_LOG_BUFQ_DIAG,
                "[BUFQ_LOCK_WAIT] pool=%s node=%s lock=%s owner=%s waited_us=%llu avail=%zu/%zu in_flight=%zu holders=[%s] reason=LOCK_CONTENTION",
                pool_name_.c_str(),
                node_name ? node_name : "unknown",
                lock_name ? lock_name : "unknown",
                (lock_owner && lock_owner[0] != '\0') ? lock_owner : "none",
                static_cast<unsigned long long>(waited_us),
                avail, cap, in_flt, holders);
    }

    uint64_t NoBufferDropEvents() const noexcept {
        return no_buffer_drops_.load(std::memory_order_relaxed);
    }
    uint64_t LockTimeoutEvents() const noexcept {
        return lock_timeouts_.load(std::memory_order_relaxed);
    }

    static uint64_t SteadyNowUs() noexcept {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
    }

private:
    struct HolderSlot {
        std::atomic<const char*> tag{nullptr};
        std::atomic<int32_t> count{0};
    };

    static bool ShouldEmitEvent(uint64_t event_count) noexcept {
        return (event_count <= 8ULL) || ((event_count % 30ULL) == 0ULL);
    }

    static bool SameTag(const char* a, const char* b) noexcept {
        return (a == b) || (a && b && std::strcmp(a, b) == 0);
    }

    int FindSlot(const char* holder_tag) const noexcept {
        for (size_t i = 0; i < kMaxHolders; ++i) {
            const char* cur = slots_[i].tag.load(std::memory_order_acquire);
            if (!cur) break;
            if (SameTag(cur, holder_tag)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    int FindOrAllocateSlot(const char* holder_tag) noexcept {
        for (size_t i = 0; i < kMaxHolders; ++i) {
            const char* cur = slots_[i].tag.load(std::memory_order_acquire);
            if (cur) {
                if (SameTag(cur, holder_tag)) {
                    return static_cast<int>(i);
                }
                continue;
            }
            const char* expected = nullptr;
            if (slots_[i].tag.compare_exchange_strong(
                    expected, holder_tag, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return static_cast<int>(i);
            }
            if (SameTag(expected, holder_tag)) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    void DecrementSlot(size_t idx) noexcept {
        int32_t cur = slots_[idx].count.load(std::memory_order_relaxed);
        while (cur > 0) {
            if (slots_[idx].count.compare_exchange_weak(
                    cur, cur - 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
                int64_t flt = in_flight_.load(std::memory_order_relaxed);
                while (flt > 0 && !in_flight_.compare_exchange_weak(
                                      flt, flt - 1, std::memory_order_relaxed, std::memory_order_relaxed)) {
                }
                return;
            }
        }
    }

    void EmitAvailTraceCounter(size_t avail) const noexcept {
        char cname[96];
        std::snprintf(cname, sizeof(cname), "BufQ_Avail_%s", pool_name_.c_str());
        CAM_TRACE_COUNTER(TRACE_MASK_BUFQ_DIAG, cname, static_cast<int64_t>(avail));
    }

    std::string pool_name_;
    std::atomic<size_t> capacity_{0};
    bool allows_overflow_{false};
    std::array<HolderSlot, kMaxHolders> slots_{};
    std::atomic<int64_t> in_flight_{0};
    std::atomic<uint64_t> no_buffer_drops_{0};
    std::atomic<uint64_t> lock_timeouts_{0};
    std::atomic<uint64_t> lock_waits_{0};
};

/**
 * @brief Business-logic timed mutex with opt-in UMD_LOG_BUFQ_DIAG lock-wait / deadlock-timeout attribution.
 *
 * When UMD_LOG_BUFQ_DIAG is OFF: zero clock calls, zero owner tracking writes, zero string formatting.
 * When UMD_LOG_BUFQ_DIAG is ON : reports [BUFQ_LOCK_TIMEOUT] (with current lock owner + pool buffer
 *                                state) or [BUFQ_LOCK_WAIT] when wait exceeds threshold, clearly
 *                                separating business-logic lock contention/deadlock from buffer exhaustion.
 */
class DiagTimedMutex {
public:
    explicit DiagTimedMutex(const char* lock_name = "biz_mtx") noexcept
        : lock_name_(lock_name ? lock_name : "biz_mtx") {}

    class ScopedLock {
    public:
        ScopedLock(DiagTimedMutex& mtx,
                   const char* node_name,
                   uint32_t timeout_ms,
                   BufferPoolDiagTracker* pool_diag = nullptr,
                   uint64_t slow_wait_threshold_us = 2000ULL) noexcept
            : mtx_(&mtx) {
            const bool diag_on = IsBufqDiagLogEnabled();
            const uint64_t t0 = diag_on ? BufferPoolDiagTracker::SteadyNowUs() : 0ULL;
            if (mtx_->raw_.try_lock_for(std::chrono::milliseconds(timeout_ms))) {
                owns_ = true;
                status_ = CAM_RESULT_SUCCESS;
                if (diag_on) {
                    const uint64_t waited = BufferPoolDiagTracker::SteadyNowUs() - t0;
                    const char* prev_owner = mtx_->owner_.exchange(
                        node_name ? node_name : "unknown", std::memory_order_acq_rel);
                    recorded_owner_ = true;
                    if (waited >= slow_wait_threshold_us) {
                        if (pool_diag) {
                            pool_diag->LogLockWait(node_name, mtx_->lock_name_, waited, prev_owner);
                        } else {
                            UMD_LOG(UMD_LOG_BUFQ_DIAG,
                                    "[BUFQ_LOCK_WAIT] pool=NONE node=%s lock=%s owner=%s waited_us=%llu reason=LOCK_CONTENTION",
                                    node_name ? node_name : "unknown",
                                    mtx_->lock_name_,
                                    (prev_owner && prev_owner[0] != '\0') ? prev_owner : "none",
                                    static_cast<unsigned long long>(waited));
                        }
                    }
                }
            } else {
                owns_ = false;
                status_ = CAM_RESULT_E_TIMEOUT;
                if (diag_on) {
                    const uint64_t waited = BufferPoolDiagTracker::SteadyNowUs() - t0;
                    const char* cur_owner = mtx_->owner_.load(std::memory_order_acquire);
                    if (pool_diag) {
                        pool_diag->LogLockTimeout(
                            node_name, mtx_->lock_name_, timeout_ms, waited,
                            cur_owner, "MUTEX_LOCK_TIMEOUT");
                    } else {
                        UMD_LOG(UMD_LOG_BUFQ_DIAG,
                                "[BUFQ_LOCK_TIMEOUT] pool=NONE node=%s lock=%s owner=%s timeout_ms=%u waited_us=%llu reason=MUTEX_LOCK_TIMEOUT",
                                node_name ? node_name : "unknown",
                                mtx_->lock_name_,
                                (cur_owner && cur_owner[0] != '\0') ? cur_owner : "none",
                                timeout_ms,
                                static_cast<unsigned long long>(waited));
                    }
                }
            }
        }

        ~ScopedLock() noexcept { Unlock(); }

        ScopedLock(const ScopedLock&) = delete;
        ScopedLock& operator=(const ScopedLock&) = delete;

        void Unlock() noexcept {
            if (owns_ && mtx_) {
                if (recorded_owner_) {
                    mtx_->owner_.store(nullptr, std::memory_order_release);
                    recorded_owner_ = false;
                }
                mtx_->raw_.unlock();
                owns_ = false;
            }
        }

        bool OwnsLock() const noexcept { return owns_; }
        CamResult Status() const noexcept { return status_; }

    private:
        DiagTimedMutex* mtx_{nullptr};
        bool owns_{false};
        bool recorded_owner_{false};
        CamResult status_{CAM_RESULT_E_TIMEOUT};
    };

    const char* Name() const noexcept { return lock_name_; }
    const char* CurrentOwner() const noexcept { return owner_.load(std::memory_order_acquire); }

private:
    const char* lock_name_;
    std::timed_mutex raw_;
    std::atomic<const char*> owner_{nullptr};
};

}  // namespace cam::core
