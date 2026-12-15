#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "cam_core/cam_node.hpp"
#include "cam_core/sync_primitives.hpp"
#include "cam_result.h"

namespace cam::core {

/**
 * @brief Per-node DRQ execution & dependency-wait telemetry for one CaptureRequest.
 * Clearly separates dependency wait time (and WHICH fence blocked it) from actual
 * worker scheduling delay and node execution time.
 */
struct DrqNodeProfile {
    uint64_t request_id{0};
    std::string node_name;
    uint64_t enqueue_ts_us{0};
    uint64_t deps_ready_ts_us{0};
    uint64_t exec_start_ts_us{0};
    uint64_t exec_end_ts_us{0};
    uint64_t wait_dep_us{0};     // deps_ready_ts_us - enqueue_ts_us
    uint64_t sched_delay_us{0};  // exec_start_ts_us - deps_ready_ts_us
    uint64_t exec_us{0};         // exec_end_ts_us - exec_start_ts_us
    uint64_t total_us{0};        // exec_end_ts_us - enqueue_ts_us
    std::string blocker_dep_name{"NONE"};
    CamResult status{CAM_RESULT_SUCCESS};
};

/**
 * @brief HAL3 / CamX Request-to-Result KPI summary aggregating all DRQ nodes in a DAG.
 * Identifies the dominant bottleneck node and whether it spent time in EXEC or WAIT_DEP.
 */
struct Hal3RequestProfile {
    uint64_t request_id{0};
    uint64_t submit_ts_us{0};
    uint64_t complete_ts_us{0};
    uint64_t total_latency_us{0};
    std::vector<DrqNodeProfile> nodes;

    std::string bottleneck_node{"NONE"};
    std::string bottleneck_phase{"EXEC"};
    std::string bottleneck_blocker{"NONE"};
    uint64_t bottleneck_us{0};

    void Finalize(uint64_t done_ts_us);
    std::string FormatHal3KpiLine() const;
};

struct DrqNodeAggregateStats {
    std::string node_name;
    uint64_t count{0};
    double avg_wait_dep_us{0.0};
    uint64_t max_wait_dep_us{0};
    double avg_sched_us{0.0};
    double avg_exec_us{0.0};
    uint64_t max_exec_us{0};
    std::string last_blocker{"NONE"};
};

struct DrqStallInfo {
    uint64_t request_id{0};
    std::string node_name;
    uint64_t waited_us{0};
    std::vector<std::string> unsignaled_deps;
};

struct DrqSnapshotStats {
    size_t pending_count{0};
    uint64_t total_submitted{0};
    uint64_t total_completed{0};
    uint64_t total_stalls{0};
    std::string last_bottleneck_node{"NONE"};
    std::string last_bottleneck_reason{"NONE"};
    uint64_t last_hal3_latency_us{0};
    std::string last_hal3_kpi_line;
    std::vector<DrqNodeAggregateStats> nodes;
    std::vector<DrqStallInfo> active_stalls;
};

/**
 * @brief Work descriptor submitted to DeferredRequestQueue (CamX DRQ 2.0).
 * Supports priority scheduling, TFE-style two-stage early_fence, PropertyBus dependency
 * gating (CheckDependenciesMet), and detached asynchronous side-branches.
 */
struct DrqWorkItem {
    uint64_t request_id{0};
    std::string node_name;
    std::vector<std::shared_ptr<CamFence>> wait_fences;
    std::shared_ptr<CamFence> signal_fence;  // Terminal completion fence
    std::function<CamResult()> work_fn;
    std::function<void(const DrqNodeProfile&)> on_complete;
    bool run_on_dep_error{false};
    // CamX DRQ 2.0 extensions (trailing defaults preserve positional aggregate compatibility)
    NodePriority priority{NodePriority::NORMAL};
    std::vector<PropertyId> required_properties;
    const PropertyBus* prop_bus{nullptr};
    std::shared_ptr<CamFence> early_fence;   // Optional TFE-style early callback fence
    bool detached{false};  // True for async side-branches (excluded from HAL3 stall alarms)
};

/**
 * @brief Qualcomm CamX-style Event-Driven Deferred Request Queue (DRQ).
 *
 * Nodes are submitted with explicit CamFence dependencies. DRQ holds pending items
 * with zero polling; the instant the LAST blocking fence signals, DRQ records exact
 * wait_dep_us and blocker_dep_name, closes the cross-thread Perfetto WaitDep async
 * slice, and dispatches the node onto a DRQ worker pool where Exec time is measured.
 */
class DeferredRequestQueue {
public:
    explicit DeferredRequestQueue(std::string name = "CamX_DRQ",
                                  size_t num_workers = 4,
                                  size_t max_concurrent_background = 1);
    ~DeferredRequestQueue();

    CamResult Start();
    CamResult Stop();

    CamResult Submit(DrqWorkItem item);

    // Re-evaluate pending items waiting on a PropertyBus key (called when a property is published)
    void NotifyPropertyPublished(PropertyId id);

    // Record a finalized HAL3 request profile (emits HAL3 KPI log + Perfetto counters)
    void RecordHal3Profile(const Hal3RequestProfile& profile, uint64_t log_every_n = 60);

    // Qualcomm DRQ::DumpPendingDependencies() equivalent: lists every non-detached node stuck > threshold_us
    std::vector<DrqStallInfo> DumpPendingStalls(uint64_t threshold_us = 10000ULL, bool emit_log = true);

    DrqSnapshotStats GetSnapshotStats() const;
    size_t ActiveBackgroundCount() const noexcept {
        return active_bg_count_.load(std::memory_order_relaxed);
    }

    static uint64_t SteadyNowUs();

private:
    struct PendingEntry;
    bool CheckDependenciesMetLocked(const PendingEntry& entry, std::string* out_missing_prop = nullptr) const;
    void TryDispatchEntry(const std::shared_ptr<PendingEntry>& entry);
    void OnDependencySignaled(const std::shared_ptr<PendingEntry>& entry,
                              const std::string& fence_tag,
                              uint64_t signal_ts_us,
                              CamResult dep_status);
    void EnqueueReady(const std::shared_ptr<PendingEntry>& entry);
    void WorkerLoop(size_t worker_idx);
    void UpdateNodeAggregate(const DrqNodeProfile& prof);

    std::string name_;
    size_t num_workers_;
    size_t max_concurrent_background_{1};
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> next_entry_id_{1};
    std::atomic<uint64_t> total_submitted_{0};
    std::atomic<uint64_t> total_completed_{0};
    std::atomic<uint64_t> total_stalls_{0};
    std::atomic<size_t> active_bg_count_{0};

    mutable std::mutex pending_mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<PendingEntry>> pending_map_;

    mutable std::mutex ready_mtx_;
    std::condition_variable ready_cv_;
    std::array<std::deque<std::shared_ptr<PendingEntry>>, 3> ready_q_;  // CRITICAL, NORMAL, BACKGROUND

    mutable std::mutex stats_mtx_;
    struct RollingNodeAcc {
        uint64_t count{0};
        uint64_t sum_wait_dep_us{0};
        uint64_t max_wait_dep_us{0};
        uint64_t sum_sched_us{0};
        uint64_t sum_exec_us{0};
        uint64_t max_exec_us{0};
        std::string last_blocker{"NONE"};
    };
    std::unordered_map<std::string, RollingNodeAcc> node_stats_;
    std::string last_bottleneck_node_{"NONE"};
    std::string last_bottleneck_reason_{"NONE"};
    uint64_t last_hal3_latency_us_{0};
    Hal3RequestProfile last_hal3_profile_{};

    std::vector<std::thread> workers_;
};

}  // namespace cam::core
