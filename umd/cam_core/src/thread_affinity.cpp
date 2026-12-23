#include "cam_core/thread_affinity.hpp"

#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

ThreadSchedResult ElevateCurrentThreadPriority(const char* thread_name,
                                               int fifo_priority,
                                               int fallback_nice) noexcept {
    const char* name = (thread_name && thread_name[0] != '\0') ? thread_name : "CAM_Thread";
    // Clamp to moderate low-RT range [1..30] so camera threads outrank SCHED_OTHER CPU stress
    // without ever preempting kernel IRQ/migration/watchdog threads or pinning CPU clocks.
    const int clamped_prio = (fifo_priority < 1) ? 1 : ((fifo_priority > 30) ? 30 : fifo_priority);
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

size_t EnforceProcessNonKmdAffinity() noexcept {
    cpu_set_t cpuset;
    if (!BuildNonSensorCpuSet(cpuset)) {
        return 0U;
    }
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
        if (::sched_setaffinity(static_cast<pid_t>(tid_l), sizeof(cpuset), &cpuset) == 0) {
            ++pinned;
        }
    }
    ::closedir(dir);
    return pinned;
}

}  // namespace cam::core
