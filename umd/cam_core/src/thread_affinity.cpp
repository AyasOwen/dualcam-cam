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

bool DemoteCurrentThreadPriority(const char* thread_name,
                                 int nice_val,
                                 bool use_batch_policy) noexcept {
    const char* name = (thread_name && thread_name[0] != '\0') ? thread_name : "CAM_BgThread";
    const int target_nice = (nice_val < 1) ? 1 : ((nice_val > 19) ? 19 : nice_val);
    bool batch_applied = false;
    if (use_batch_policy) {
        struct sched_param sp{};
        sp.sched_priority = 0;
        batch_applied = (::pthread_setschedparam(::pthread_self(), SCHED_BATCH, &sp) == 0);
    }
    errno = 0;
    const bool nice_applied = (::setpriority(PRIO_PROCESS, 0, target_nice) == 0);
    UMD_LOG(UMD_LOG_PERF,
            "thread=%s sched=%s nice=%d (applied=%d)",
            name,
            batch_applied ? "SCHED_BATCH" : "SCHED_OTHER",
            target_nice,
            (batch_applied || nice_applied) ? 1 : 0);
    return batch_applied || nice_applied;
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

}  // namespace cam::core
