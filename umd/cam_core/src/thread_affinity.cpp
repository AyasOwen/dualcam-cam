#include "cam_core/thread_affinity.hpp"

#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cam_logger.hpp"

namespace cam::core {

namespace {

bool BuildNonSensorCpuSet(cpu_set_t& out_set) noexcept {
    const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 6) {
        return false;
    }
    CPU_ZERO(&out_set);
    CPU_SET(0, &out_set);
    CPU_SET(1, &out_set);
    CPU_SET(4, &out_set);
    CPU_SET(5, &out_set);
    for (long c = 6; c < ncpu && c < CPU_SETSIZE; ++c) {
        CPU_SET(static_cast<int>(c), &out_set);
    }
    return true;
}

bool IsKmdSensorThreadName(const char* comm) noexcept {
    if (!comm) return false;
    return (std::strcmp(comm, "CAM0_Wide_KMD") == 0) ||
           (std::strcmp(comm, "CAM1_Tele_KMD") == 0);
}

bool IsBackgroundWorkerThreadName(const char* comm) noexcept {
    if (!comm) return false;
    return (std::strcmp(comm, "CHI_PhotoWorker") == 0) ||
           (std::strcmp(comm, "CHI_VideoRec") == 0) ||
           (std::strcmp(comm, "CHI_PrevRec") == 0) ||
           (std::strcmp(comm, "CHI_VidFin") == 0);
}

bool IsPreviewRenderThreadName(const char* comm) noexcept {
    if (!comm) return false;
    return (std::strcmp(comm, "CHI_PrevRender") == 0);
}

bool IsDrqWorkerThreadName(const char* comm) noexcept {
    if (!comm) return false;
    return (std::strncmp(comm, "DRQ_Worker", 10) == 0);
}

bool IsEisIsolatedThreadName(const char* comm) noexcept {
    if (!comm) return false;
    return (std::strcmp(comm, "EIS_Worker") == 0) ||
           (std::strcmp(comm, "EIS_VpiRot") == 0) ||
           (std::strcmp(comm, "Work queue") == 0);
}

void ElevateTidModerateRt(pid_t tid, int fifo_prio, int fallback_nice) noexcept {
    const int clamped_prio = ClampModerateRtPriority(fifo_prio);
    const int cur_pol = ::sched_getscheduler(tid);
    struct sched_param cur_sp{};
    if (cur_pol == SCHED_FIFO && ::sched_getparam(tid, &cur_sp) == 0 &&
        cur_sp.sched_priority >= clamped_prio) {
        return;
    }
    struct sched_param sp{};
    sp.sched_priority = clamped_prio;
    if (::sched_setscheduler(tid, SCHED_FIFO, &sp) == 0) {
        return;
    }
    const int target_nice = (fallback_nice < -20) ? -20 : ((fallback_nice > 0) ? 0 : fallback_nice);
    (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), target_nice);
}

bool BuildCoreSubsetCpuSet(const int* cores, size_t count, cpu_set_t& out_set) noexcept {
    if (!cores || count == 0U) {
        return false;
    }
    const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 0) {
        return false;
    }
    CPU_ZERO(&out_set);
    size_t added = 0U;
    for (size_t i = 0; i < count; ++i) {
        const int c = cores[i];
        if (c >= 0 && static_cast<long>(c) < ncpu && c < CPU_SETSIZE) {
            CPU_SET(c, &out_set);
            ++added;
        }
    }
    return added > 0U;
}

// Conservative working-set mlock cap (24 MB on 4GB Orin Nano) so hot frame pools stay resident
// without ever starving kernel page cache or triggering OOM/kswapd pressure.
constexpr size_t kMaxWorkingSetMlockBytes = 24U * 1024U * 1024U;
std::atomic<size_t> g_pinned_working_set_bytes{0U};
std::atomic<bool> g_mlock_fallback_logged{false};

size_t GetPageSizeBytes() noexcept {
    static const size_t kPageSize = []() noexcept -> size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<size_t>(ps) : 4096U;
    }();
    return kPageSize;
}

bool ComputeInwardPageRange(void* addr, size_t bytes, uintptr_t& out_start, size_t& out_len) noexcept {
    out_start = 0U;
    out_len = 0U;
    if (!addr || bytes == 0U) {
        return false;
    }
    const size_t pg = GetPageSizeBytes();
    const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t end = p + bytes;
    if (end <= p) {
        return false;
    }
    const uintptr_t aligned_start = (p + pg - 1U) & ~(static_cast<uintptr_t>(pg) - 1U);
    const uintptr_t aligned_end = end & ~(static_cast<uintptr_t>(pg) - 1U);
    if (aligned_end <= aligned_start) {
        return false;
    }
    out_start = aligned_start;
    out_len = static_cast<size_t>(aligned_end - aligned_start);
    return true;
}

void PreTouchPages(void* addr, size_t bytes) noexcept {
    if (!addr || bytes == 0U) return;
    const size_t pg = GetPageSizeBytes();
    auto* ptr = static_cast<volatile uint8_t*>(addr);
    for (size_t off = 0; off < bytes; off += pg) {
        const uint8_t v = ptr[off];
        ptr[off] = v;
    }
    const uint8_t tail = ptr[bytes - 1U];
    ptr[bytes - 1U] = tail;
}

}  // namespace

bool PinCurrentThreadToNonSensorCores(const char* thread_name) noexcept {
    if (thread_name && thread_name[0] != '\0') {
        (void)::pthread_setname_np(::pthread_self(), thread_name);
    }
    cpu_set_t cpuset;
    if (!BuildNonSensorCpuSet(cpuset)) {
        return false;
    }
    return (::pthread_setaffinity_np(::pthread_self(), sizeof(cpuset), &cpuset) == 0);
}

bool PinCurrentThreadToCores(const int* cores, size_t count, const char* thread_name) noexcept {
    if (thread_name && thread_name[0] != '\0') {
        (void)::pthread_setname_np(::pthread_self(), thread_name);
    }
    cpu_set_t cpuset;
    if (BuildCoreSubsetCpuSet(cores, count, cpuset)) {
        return (::pthread_setaffinity_np(::pthread_self(), sizeof(cpuset), &cpuset) == 0);
    }
    return PinCurrentThreadToNonSensorCores(nullptr);
}

ThreadSchedResult ElevateCurrentThreadPriority(const char* thread_name,
                                               int fifo_priority,
                                               int fallback_nice) noexcept {
    const char* name = (thread_name && thread_name[0] != '\0') ? thread_name : "CAM_Thread";
    // Clamp to moderate low-RT range [1..10] so camera threads stay strictly layered above
    // SCHED_OTHER CPU stress without ever preempting kernel IRQ/migration/watchdog threads.
    const int clamped_prio = ClampModerateRtPriority(fifo_priority);
    struct sched_param sp{};
    sp.sched_priority = clamped_prio;
    const int rt_rc = ::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp);
    if (rt_rc == 0) {
        UMD_LOG(UMD_LOG_PERF, "thread=%s sched=SCHED_FIFO prio=%d", name, clamped_prio);
        return ThreadSchedResult::kRtFifoApplied;
    }

    int target_nice = (fallback_nice < -20) ? -20 : ((fallback_nice > 0) ? 0 : fallback_nice);
    errno = 0;
    if (::setpriority(PRIO_PROCESS, 0, target_nice) == 0) {
        UMD_LOG(UMD_LOG_PERF,
                "thread=%s sched=SCHED_OTHER nice=%d (SCHED_FIFO prio=%d unavailable: %s)",
                name, target_nice, clamped_prio, std::strerror(rt_rc));
        return ThreadSchedResult::kNiceFallbackApplied;
    }

    const int nice_err = errno;
    struct rlimit rl{};
    if ((nice_err == EPERM || nice_err == EACCES) &&
        ::getrlimit(RLIMIT_NICE, &rl) == 0 && rl.rlim_cur > 20U) {
        const int best_nice = 20 - static_cast<int>(rl.rlim_cur);
        const int try_nice = (best_nice < target_nice) ? target_nice : best_nice;
        if (try_nice < 0 && ::setpriority(PRIO_PROCESS, 0, try_nice) == 0) {
            UMD_LOG(UMD_LOG_PERF,
                    "thread=%s sched=SCHED_OTHER nice=%d (SCHED_FIFO prio=%d fallback via RLIMIT_NICE)",
                    name, try_nice, clamped_prio);
            return ThreadSchedResult::kNiceFallbackApplied;
        }
    }

    UMD_LOG(UMD_LOG_PERF,
            "thread=%s sched=unchanged (SCHED_FIFO prio=%d & nice=%d unavailable: %s)",
            name, clamped_prio, target_nice, std::strerror(nice_err != 0 ? nice_err : rt_rc));
    return ThreadSchedResult::kUnchangedNoPermission;
}

bool DemoteCurrentThreadPriority(const char* thread_name,
                                 int nice_val,
                                 bool use_batch_policy) noexcept {
    const char* name = (thread_name && thread_name[0] != '\0') ? thread_name : "CAM_BgThread";
    const int target_nice = (nice_val < 0) ? 0 : ((nice_val > 19) ? 19 : nice_val);
    bool policy_applied = false;
    struct sched_param sp{};
    sp.sched_priority = 0;
    if (use_batch_policy) {
        policy_applied = (::pthread_setschedparam(::pthread_self(), SCHED_BATCH, &sp) == 0);
    } else {
        policy_applied = (::pthread_setschedparam(::pthread_self(), SCHED_OTHER, &sp) == 0);
    }
    errno = 0;
    const bool nice_applied = (::setpriority(PRIO_PROCESS, 0, target_nice) == 0);
    UMD_LOG(UMD_LOG_PERF,
            "thread=%s sched=%s nice=%d (applied=%d)",
            name,
            (use_batch_policy && policy_applied) ? "SCHED_BATCH" : "SCHED_OTHER",
            target_nice,
            (policy_applied || nice_applied) ? 1 : 0);
    return policy_applied || nice_applied;
}

bool IsEglStreamCommThreadName(const char* comm) noexcept {
    if (!comm) return false;
    return (std::strncmp(comm, "EglStrmComm", 11) == 0);
}

size_t EnforceProcessNonKmdAffinity() noexcept {
    cpu_set_t cpuset;
    if (!BuildNonSensorCpuSet(cpuset)) {
        return 0U;
    }
    constexpr int kPhotoCores[2] = {4, 5};
    cpu_set_t photo_cpuset;
    const bool has_photo_cpuset = BuildCoreSubsetCpuSet(kPhotoCores, 2U, photo_cpuset);
    constexpr int kPrevRenderCores[1] = {kPreviewRenderCore};
    cpu_set_t prev_render_cpuset;
    const bool has_prev_render_cpuset = BuildCoreSubsetCpuSet(kPrevRenderCores, 1U, prev_render_cpuset);
    constexpr int kDrqCores[3] = {0, 4, 5};
    cpu_set_t drq_cpuset;
    const bool has_drq_cpuset = BuildCoreSubsetCpuSet(kDrqCores, 3U, drq_cpuset);
    DIR* dir = ::opendir("/proc/self/task");
    if (!dir) {
        return 0U;
    }
    size_t pinned = 0U;
    struct dirent* ent = nullptr;
    while ((ent = ::readdir(dir)) != nullptr) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
        char* endp = nullptr;
        const long tid_l = std::strtol(ent->d_name, &endp, 10);
        if (!endp || *endp != '\0' || tid_l <= 0) continue;

        char comm_path[64];
        std::snprintf(comm_path, sizeof(comm_path), "/proc/self/task/%ld/comm", tid_l);
        char comm[32] = {};
        if (FILE* f = std::fopen(comm_path, "r")) {
            if (std::fgets(comm, sizeof(comm), f) != nullptr) {
                const size_t len = std::strlen(comm);
                if (len > 0 && comm[len - 1] == '\n') {
                    comm[len - 1] = '\0';
                }
            }
            std::fclose(f);
        }
        if (IsKmdSensorThreadName(comm)) {
            continue;
        }
        const pid_t tid = static_cast<pid_t>(tid_l);
        const cpu_set_t* target_set = &cpuset;
        if (has_photo_cpuset && IsBackgroundWorkerThreadName(comm)) {
            target_set = &photo_cpuset;
        } else if (has_prev_render_cpuset && IsPreviewRenderThreadName(comm)) {
            target_set = &prev_render_cpuset;
        } else if (has_drq_cpuset && (IsDrqWorkerThreadName(comm) || IsEisIsolatedThreadName(comm))) {
            target_set = &drq_cpuset;
        }
        if (::sched_setaffinity(tid, sizeof(*target_set), target_set) == 0) {
            ++pinned;
        }
        // Protect libargus internal EglStrmComm* IPC relays from kcompactd0/CPU-storm preemption
        if (IsEglStreamCommThreadName(comm)) {
            ElevateTidModerateRt(tid, kEglStreamCommFifoPrio, -15);
        }
    }
    ::closedir(dir);
    return pinned;
}

size_t BoostProcessNiceByName(const char* process_name, int nice_val) noexcept {
    if (!process_name || process_name[0] == '\0') {
        return 0U;
    }
    // Keep nice in moderate CFS range [-15..0] so the daemon beats SCHED_OTHER CPU stress
    // (~9x weight at -10) without RT starvation or forced high-CLK locking.
    const int target_nice = (nice_val < -15) ? -15 : ((nice_val > 0) ? 0 : nice_val);
    DIR* proc_dir = ::opendir("/proc");
    if (!proc_dir) {
        return 0U;
    }
    size_t boosted_threads = 0U;
    long matched_pid = -1;
    int last_err = 0;
    struct dirent* pent = nullptr;
    while ((pent = ::readdir(proc_dir)) != nullptr) {
        if (pent->d_name[0] < '0' || pent->d_name[0] > '9') continue;
        char* endp = nullptr;
        const long pid_l = std::strtol(pent->d_name, &endp, 10);
        if (!endp || *endp != '\0' || pid_l <= 0) continue;

        char comm_path[64];
        std::snprintf(comm_path, sizeof(comm_path), "/proc/%ld/comm", pid_l);
        char comm[32] = {};
        if (FILE* f = std::fopen(comm_path, "r")) {
            if (std::fgets(comm, sizeof(comm), f) != nullptr) {
                const size_t len = std::strlen(comm);
                if (len > 0 && comm[len - 1] == '\n') {
                    comm[len - 1] = '\0';
                }
            }
            std::fclose(f);
        }
        if (std::strcmp(comm, process_name) != 0) {
            continue;
        }
        matched_pid = pid_l;

        char task_dir_path[64];
        std::snprintf(task_dir_path, sizeof(task_dir_path), "/proc/%ld/task", pid_l);
        DIR* tdir = ::opendir(task_dir_path);
        if (!tdir) {
            errno = 0;
            if (::setpriority(PRIO_PROCESS, static_cast<id_t>(pid_l), target_nice) == 0) {
                ++boosted_threads;
            } else {
                last_err = errno;
            }
            break;
        }
        struct dirent* tent = nullptr;
        while ((tent = ::readdir(tdir)) != nullptr) {
            if (tent->d_name[0] < '0' || tent->d_name[0] > '9') continue;
            char* tend = nullptr;
            const long tid_l = std::strtol(tent->d_name, &tend, 10);
            if (!tend || *tend != '\0' || tid_l <= 0) continue;
            errno = 0;
            if (::setpriority(PRIO_PROCESS, static_cast<id_t>(tid_l), target_nice) == 0) {
                ++boosted_threads;
            } else {
                last_err = errno;
                if (last_err == EPERM || last_err == EACCES) {
                    break;
                }
            }
        }
        ::closedir(tdir);
        break;
    }
    ::closedir(proc_dir);

    if (boosted_threads > 0U) {
        UMD_LOG(UMD_LOG_PERF, "boosted process=%s pid=%ld threads=%zu nice=%d",
                process_name, matched_pid, boosted_threads, target_nice);
    } else if (matched_pid > 0) {
        UMD_LOG(UMD_LOG_PERF, "process=%s pid=%ld nice=%d skipped (%s)",
                process_name, matched_pid, target_nice,
                std::strerror(last_err != 0 ? last_err : EPERM));
    }
    return boosted_threads;
}

MemoryPinResult PinWorkingSetPages(void* addr, size_t bytes, size_t* out_locked_bytes) noexcept {
    if (out_locked_bytes) *out_locked_bytes = 0U;
    if (!addr || bytes == 0U) {
        return MemoryPinResult::kSkipped;
    }

    uintptr_t aligned_start = 0U;
    size_t aligned_len = 0U;
    if (!ComputeInwardPageRange(addr, bytes, aligned_start, aligned_len)) {
        PreTouchPages(addr, bytes);
        return MemoryPinResult::kSkipped;
    }

    // Reserve from the moderate process-wide mlock budget atomically before calling mlock().
    bool budget_reserved = false;
    size_t cur = g_pinned_working_set_bytes.load(std::memory_order_relaxed);
    while (aligned_len <= kMaxWorkingSetMlockBytes &&
           cur <= (kMaxWorkingSetMlockBytes - aligned_len)) {
        if (g_pinned_working_set_bytes.compare_exchange_weak(
                cur, cur + aligned_len, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            budget_reserved = true;
            break;
        }
    }

    void* const aligned_ptr = reinterpret_cast<void*>(aligned_start);
    if (budget_reserved) {
        PreTouchPages(addr, bytes);
        errno = 0;
        if (::mlock(aligned_ptr, aligned_len) == 0) {
            if (out_locked_bytes) *out_locked_bytes = aligned_len;
            return MemoryPinResult::kMlockApplied;
        }
        const int lock_err = errno;
        g_pinned_working_set_bytes.fetch_sub(aligned_len, std::memory_order_acq_rel);
        if (!g_mlock_fallback_logged.exchange(true, std::memory_order_relaxed)) {
            UMD_LOG(UMD_LOG_MEM,
                    "working-set mlock(%zu KB) unavailable (%s) -> silent MADV_WILLNEED fallback",
                    aligned_len / 1024U, std::strerror(lock_err));
        }
    } else {
        PreTouchPages(addr, bytes);
    }

    (void)::madvise(aligned_ptr, aligned_len, MADV_WILLNEED);
    return MemoryPinResult::kMadviseWillNeedFallback;
}

void UnpinWorkingSetPages(void* addr, size_t locked_bytes) noexcept {
    if (!addr || locked_bytes == 0U) {
        return;
    }
    const size_t pg = GetPageSizeBytes();
    const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t aligned_start = (p + pg - 1U) & ~(static_cast<uintptr_t>(pg) - 1U);
    (void)::munlock(reinterpret_cast<void*>(aligned_start), locked_bytes);

    size_t cur = g_pinned_working_set_bytes.load(std::memory_order_relaxed);
    while (cur > 0U) {
        const size_t next = (cur > locked_bytes) ? (cur - locked_bytes) : 0U;
        if (g_pinned_working_set_bytes.compare_exchange_weak(
                cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
}

size_t GetPinnedWorkingSetBytes() noexcept {
    return g_pinned_working_set_bytes.load(std::memory_order_acquire);
}

TransientPageSlab::TransientPageSlab(TransientPageSlab&& other) noexcept
    : ptr_(other.ptr_),
      size_(other.size_),
      mapped_bytes_(other.mapped_bytes_),
      resident_(other.resident_) {
    other.ptr_ = nullptr;
    other.size_ = 0U;
    other.mapped_bytes_ = 0U;
    other.resident_ = false;
}

TransientPageSlab& TransientPageSlab::operator=(TransientPageSlab&& other) noexcept {
    if (this != &other) {
        Release();
        ptr_ = other.ptr_;
        size_ = other.size_;
        mapped_bytes_ = other.mapped_bytes_;
        resident_ = other.resident_;
        other.ptr_ = nullptr;
        other.size_ = 0U;
        other.mapped_bytes_ = 0U;
        other.resident_ = false;
    }
    return *this;
}

bool TransientPageSlab::Reserve(size_t bytes) noexcept {
    if (bytes == 0U) {
        return true;
    }
    if (ptr_ != nullptr && bytes <= mapped_bytes_) {
        return true;
    }
    const size_t pg = GetPageSizeBytes();
    if (bytes > (static_cast<size_t>(-1) - pg)) {
        return false;
    }
    const size_t aligned = (bytes + pg - 1U) & ~(pg - 1U);
    void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED || mapped == nullptr) {
        return false;
    }
    Release();
    ptr_ = static_cast<uint8_t*>(mapped);
    mapped_bytes_ = aligned;
    size_ = 0U;
    resident_ = false;
    return true;
}

bool TransientPageSlab::resize(size_t bytes) noexcept {
    if (bytes == 0U) {
        size_ = 0U;
        return true;
    }
    if (ptr_ != nullptr && bytes <= mapped_bytes_) {
        size_ = bytes;
        resident_ = true;
        return true;
    }
    const size_t pg = GetPageSizeBytes();
    if (bytes > (static_cast<size_t>(-1) - pg)) {
        return false;
    }
    const size_t aligned = (bytes + pg - 1U) & ~(pg - 1U);
    void* mapped = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED || mapped == nullptr) {
        return false;
    }
    Release();
    ptr_ = static_cast<uint8_t*>(mapped);
    mapped_bytes_ = aligned;
    size_ = bytes;
    resident_ = true;
    return true;
}

bool TransientPageSlab::DontNeed() noexcept {
    if (ptr_ == nullptr || mapped_bytes_ == 0U) {
        resident_ = false;
        return true;
    }
    const int rc = ::madvise(ptr_, mapped_bytes_, MADV_DONTNEED);
    if (rc == 0) {
        resident_ = false;
        return true;
    }
    return false;
}

void TransientPageSlab::Release() noexcept {
    if (ptr_ != nullptr && mapped_bytes_ > 0U) {
        (void)::munmap(ptr_, mapped_bytes_);
    }
    ptr_ = nullptr;
    size_ = 0U;
    mapped_bytes_ = 0U;
    resident_ = false;
}

size_t TransientPageSlab::CountResidentPages(const void* addr, size_t bytes) noexcept {
    if (!addr || bytes == 0U) {
        return 0U;
    }
    const size_t pg = GetPageSizeBytes();
    const uintptr_t start = reinterpret_cast<uintptr_t>(addr) & ~(static_cast<uintptr_t>(pg) - 1U);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(addr) + bytes + pg - 1U) &
                          ~(static_cast<uintptr_t>(pg) - 1U);
    if (end <= start) {
        return 0U;
    }
    const size_t len = static_cast<size_t>(end - start);
    const size_t n_pages = len / pg;
    std::vector<unsigned char> vec(n_pages, 0U);
    if (::mincore(reinterpret_cast<void*>(start), len, vec.data()) != 0) {
        return 0U;
    }
    size_t resident_cnt = 0U;
    for (unsigned char b : vec) {
        if ((b & 1U) != 0U) {
            ++resident_cnt;
        }
    }
    return resident_cnt;
}

}  // namespace cam::core
