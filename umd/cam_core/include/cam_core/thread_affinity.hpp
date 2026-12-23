#pragma once

#include <cstddef>

namespace cam::core {

enum class ThreadSchedResult {
    kRtFifoApplied = 0,
    kNiceFallbackApplied = 1,
    kUnchangedNoPermission = 2,
};

// Pin calling thread to non-sensor cores ({0, 1, 4, 5} on 6-core Orin Nano, keeping Cores 2/3
// strictly isolated for CAM0_Wide_KMD and CAM1_Tele_KMD). Optionally sets pthread name (<=15 chars).
bool PinCurrentThreadToNonSensorCores(const char* thread_name = nullptr) noexcept;

// Elevate scheduling priority for latency-critical, event-driven camera threads:
// tries SCHED_FIFO with moderate RT priority [1..30], and on EPERM/no CAP_SYS_NICE gracefully
// falls back to setpriority(PRIO_PROCESS, 0, fallback_nice) with one concise info log (never errors).
ThreadSchedResult ElevateCurrentThreadPriority(const char* thread_name,
                                               int fifo_priority,
                                               int fallback_nice = -20) noexcept;

// Demote best-effort background/preview threads (e.g. CHI_PrevRender, CHI_PrevRec) to
// SCHED_BATCH + positive nice [1..19] so they NEVER preempt ResultDispatchLoop, DRQ_Worker,
// KMD capture threads, or nvargus-daemon even under 5-core CPU stress or unprivileged execution.
bool DemoteCurrentThreadPriority(const char* thread_name,
                                 int nice_val = 10,
                                 bool use_batch_policy = true) noexcept;

// Sweep /proc/self/task and pin every non-KMD thread (skipping CAM0_Wide_KMD and CAM1_Tele_KMD)
// to non-sensor cores {0, 1, 4, 5}. Ensures dynamically spawned helper/client threads never
// spill onto Core 2/3 under heavy CPU stress. Returns count of threads pinned.
size_t EnforceProcessNonKmdAffinity() noexcept;

// Opportunistically boost all threads of a co-operating camera daemon (e.g. "nvargus-daemon")
// to a moderate CFS nice priority (clamped [-15..0], default -10) without RT throttling or clock
// pinning. Gracefully logs one info line and returns 0 when lacking permission (never errors).
size_t BoostProcessNiceByName(const char* process_name, int nice_val = -10) noexcept;

}  // namespace cam::core
