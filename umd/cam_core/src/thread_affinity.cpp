#include "cam_core/thread_affinity.hpp"

#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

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
