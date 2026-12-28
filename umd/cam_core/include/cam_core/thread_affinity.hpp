#pragma once

#include <cstddef>
#include <cstdint>

namespace cam::core {

// Moderate low-RT priority hierarchy for Jetson Orin Nano camera pipeline:
//   CAM0/1_KMD (10) > EglStrmComm (9) > CHI_ResultPipe (8) > CHI_ReqSubmit (7) > DRQ_Worker (6)
//   > CHI_PrevRender (4) >> SCHED_OTHER stress (0) > CHI_PhotoWorker (nice +5)
// Hard ceiling kMaxModerateRtFifoPrio = 10 keeps all camera threads strictly below
// kernel IRQ/migration/ksoftirqd/watchdog threads (never starving the kernel).
inline constexpr int kMaxModerateRtFifoPrio = 10;
inline constexpr int kKmdCaptureFifoPrio = 10;
inline constexpr int kEglStreamCommFifoPrio = 9;
inline constexpr int kResultDispatchFifoPrio = 8;
inline constexpr int kReqSubmitFifoPrio = 7;
inline constexpr int kDrqWorkerFifoPrio = 6;
inline constexpr int kPreviewRenderFifoPrio = 4;
inline constexpr int kPhotoWorkerNice = 5;
// Dedicated non-sensor core for CHI_PrevRender on 6-core Orin Nano:
// Core 1 has the lowest nvmap-bz / SCF / kworker load, keeping Core 0 clear for nvmap-bz
// (~51% wakeups) & Argus IPC and Cores 4/5 clear for CHI_VideoRec/CHI_PrevRec/CHI_VidFin/NVMe IRQ.
inline constexpr int kPreviewRenderCore = 1;

enum class ThreadSchedResult {
    kRtFifoApplied = 0,
    kNiceFallbackApplied = 1,
    kUnchangedNoPermission = 2,
};

enum class MemoryPinResult {
    kMlockApplied = 0,
    kMadviseWillNeedFallback = 1,
    kSkipped = 2,
};

// Pure helper clamping any requested RT FIFO priority into moderate low-RT range [1..10].
constexpr int ClampModerateRtPriority(int fifo_priority) noexcept {
    return (fifo_priority < 1)
               ? 1
               : ((fifo_priority > kMaxModerateRtFifoPrio) ? kMaxModerateRtFifoPrio : fifo_priority);
}

// Pin calling thread to non-sensor cores ({0, 1, 4, 5} on 6-core Orin Nano, keeping Cores 2/3
// strictly isolated for CAM0_Wide_KMD and CAM1_Tele_KMD). Optionally sets pthread name (<=15 chars).
bool PinCurrentThreadToNonSensorCores(const char* thread_name = nullptr) noexcept;

// Pin calling thread to an explicit subset of online CPU cores (e.g. {4, 5} for heavy background
// photo/HDR fusion workers so Cores 0/1 stay dedicated to ResultDispatch/DRQ/PreviewRender and
// Cores 2/3 stay isolated for CAM0/CAM1). Falls back to PinCurrentThreadToNonSensorCores() if none
// of the requested cores are online. Optionally sets pthread name (<=15 chars).
bool PinCurrentThreadToCores(const int* cores, size_t count, const char* thread_name = nullptr) noexcept;

// Elevate scheduling priority for latency-critical, event-driven camera threads:
// tries SCHED_FIFO with moderate low-RT priority clamped to [1..10], and on EPERM/no CAP_SYS_NICE
// gracefully falls back to setpriority(PRIO_PROCESS, 0, fallback_nice) with one concise info log.
ThreadSchedResult ElevateCurrentThreadPriority(const char* thread_name,
                                               int fifo_priority,
                                               int fallback_nice = -15) noexcept;

// Demote best-effort background threads (e.g. CHI_PhotoWorker, CHI_VideoRec, CHI_PrevRec) to
// SCHED_OTHER or SCHED_BATCH + non-negative nice [0..19] so they NEVER preempt CHI_PrevRender,
// ResultDispatchLoop, DRQ_Worker, KMD capture threads, or nvargus-daemon.
bool DemoteCurrentThreadPriority(const char* thread_name,
                                 int nice_val = 10,
                                 bool use_batch_policy = true) noexcept;

// Identify NVIDIA libargus internal EGLStream IPC relay threads ("EglStrmComm*").
bool IsEglStreamCommThreadName(const char* comm) noexcept;

// Sweep /proc/self/task and pin every non-KMD thread (skipping CAM0_Wide_KMD and CAM1_Tele_KMD,
// preserving CHI_PrevRender on {1}, DRQ_Worker* on {0, 4, 5}, and background workers on {4, 5})
// to non-sensor cores {0, 1, 4, 5}, while elevating EglStrmComm* IPC threads to moderate RT FIFO (9).
size_t EnforceProcessNonKmdAffinity() noexcept;

// Opportunistically boost all threads of a co-operating camera daemon (e.g. "nvargus-daemon")
// to a moderate CFS nice priority (clamped [-15..0], default -10) without RT throttling or clock
// pinning. Gracefully logs one info line and returns 0 when lacking permission (never errors).
size_t BoostProcessNiceByName(const char* process_name, int nice_val = -10) noexcept;

// Moderately lock hot working-set buffer interior pages via mlock() (bounded by a conservative
// process-wide budget so 4GB Orin Nano page cache is never starved). On RLIMIT_MEMLOCK / EPERM /
// ENOMEM or budget cap, silently falls back to madvise(MADV_WILLNEED) + page pre-touch.
MemoryPinResult PinWorkingSetPages(void* addr, size_t bytes, size_t* out_locked_bytes = nullptr) noexcept;

// Release previously mlock()-ed working-set interior pages (safe no-op if locked_bytes == 0).
void UnpinWorkingSetPages(void* addr, size_t locked_bytes) noexcept;

// Current process-wide mlock-ed working-set bytes tracked by PinWorkingSetPages().
size_t GetPinnedWorkingSetBytes() noexcept;

// Page-aligned anonymous mmap scratch slab for large transient image buffers (e.g. AEB/HDR):
// - Bypasses glibc malloc/brk arenas completely (zero M_MMAP_THRESHOLD inflation or heap bloat).
// - Reserve() pre-maps demand-paged VA at startup (0 physical pages / 0 PSS until touched) so
//   low-priority worker threads never execute hot-path mmap()/munmap() under mm->mmap_lock write lock.
// - DontNeed() issues madvise(MADV_DONTNEED) under mm->mmap_lock READ lock (zero write-lock
//   priority inversion against 60fps KMD threads) and immediately returns 100% of physical RAM
//   pages to the OS while keeping the VA mapping warm for zero-mmap reuse on subsequent captures.
// - Release() unmaps the VA range cleanly on Stop()/destruction.
class TransientPageSlab {
public:
    TransientPageSlab() noexcept = default;
    ~TransientPageSlab() noexcept { Release(); }

    TransientPageSlab(const TransientPageSlab&) = delete;
    TransientPageSlab& operator=(const TransientPageSlab&) = delete;

    TransientPageSlab(TransientPageSlab&& other) noexcept;
    TransientPageSlab& operator=(TransientPageSlab&& other) noexcept;

    bool Reserve(size_t bytes) noexcept;
    bool resize(size_t bytes) noexcept;
    bool DontNeed() noexcept;
    void Release() noexcept;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return mapped_bytes_; }
    size_t resident_bytes() const noexcept { return resident_ ? mapped_bytes_ : 0U; }
    bool empty() const noexcept { return size_ == 0U; }

    // Kernel page-table residency probe via mincore() (for telemetry & unit tests).
    static size_t CountResidentPages(const void* addr, size_t bytes) noexcept;

private:
    uint8_t* ptr_{nullptr};
    size_t size_{0U};
    size_t mapped_bytes_{0U};
    bool resident_{false};
};

}  // namespace cam::core
