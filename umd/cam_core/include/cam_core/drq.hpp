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
    std::string seq_name{"Seq1"};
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

    std::string QualifiedName() const {
        if (node_name.find("::") != std::string::npos || seq_name.empty()) {
            return node_name;
        }
        return node_name + "::" + seq_name;
    }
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
    std::string seq_name{"Seq1"};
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
 * @brief One execution sequence stage inside a multi-stage CamX DRQ work item (Seq1 -> Seq2 -> ...).
 * When Seq(k) completes, DRQ immediately signals Seq(k)'s signal_fence so same-frame downstream
 * consumers execute in parallel, then re-enqueues Seq(k+1) at its (typically lower) priority.
 */
struct DrqStage {
    std::string seq_name{"Seq1"};
    NodePriority priority{NodePriority::NORMAL};
    std::vector<std::shared_ptr<CamFence>> wait_fences;
    std::shared_ptr<CamFence> signal_fence;
    std::function<CamResult()> work_fn;
    bool detached{false};
};

/**
 * @brief Work descriptor submitted to DeferredRequestQueue (CamX DRQ 3.0).
 * Supports priority scheduling, legacy single-stage early_fence, general multi-stage Seq1/Seq2
 * re-enqueueing, cross-frame stateful serialization (req(N-1)::SeqLast -> req(N)::Seq1),
 * PropertyBus dependency gating (CheckDependenciesMet), and detached asynchronous side-branches.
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
    std::shared_ptr<CamFence> early_fence;   // Optional legacy TFE-style early callback fence
    bool detached{false};  // True for async side-branches (excluded from HAL3 stall alarms)
    // CamX DRQ 3.0 Multi-Stage Seq & Cross-Frame Stateful Guard extensions
    std::vector<DrqStage> stages;  // Non-empty => executes Seq1 -> Seq2 -> ... in order
    bool stateful{false};          // Enforces req(N)::Seq1 waits for req(N-1)::SeqLast Fence
    std::string stateful_key;      // Optional stateful serialization key (defaults to node_name)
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
    void ActivateStageEntry(const std::shared_ptr<PendingEntry>& entry);
    void SignalChainAbort(const std::shared_ptr<PendingEntry>& entry, CamResult status);
    void TryDispatchEntry(const std::shared_ptr<PendingEntry>& entry);
    void OnDependencySignaled(const std::shared_ptr<PendingEntry>& entry,
                              const std::string& fence_tag,
                              uint64_t signal_ts_us,
                              CamResult dep_status,
                              bool ignore_dep_error);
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

    mutable std::mutex stateful_mtx_;
    std::unordered_map<std::string, std::shared_ptr<CamFence>> last_stateful_fence_;

    mutable std::mutex pending_mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<PendingEntry>> pending_map_;

    mutable std::mutex ready_mtx_;
    std::condition_variable ready_cv_;
    std::array<std::deque<std::shared_ptr<PendingEntry>>, 4> ready_q_;  // CRITICAL, NORMAL, LOW, BACKGROUND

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

/**
 * @brief Declarative node wiring descriptor inside a CamX PipelineTopology.
 * Built once during initialization; dynamic predicates prune inactive nodes per frame
 * (e.g. dual-cam 3A/SAT nodes on single-cam frames) while preserving Submit-Before-Signal.
 */
struct TopologyNodeSpec {
    std::string node_type;
    std::vector<std::string> wait_fence_keys;
    std::vector<PropertyId> required_properties;
    std::string seq1_fence_key;
    std::string done_fence_key;
    bool run_on_dep_error{false};
    bool use_complete_fence{false};
    std::function<bool(const NodeBuildContext&)> enabled_fn;
};

/**
 * @brief CamX-style declarative PipelineTopology constructed once and reused every frame.
 * Instantiates active ICamNodes via NodeFactory, resolves Seq1/Seq2 fence wiring, enforces
 * Submit-Before-Signal, and dispatches multi-stage DrqWorkItems into DeferredRequestQueue.
 */
class PipelineTopology {
public:
    explicit PipelineTopology(std::string name = "CamX_Topology") : name_(std::move(name)) {}

    void Clear() { specs_.clear(); }
    void AddNode(TopologyNodeSpec spec) { specs_.push_back(std::move(spec)); }
    size_t NodeCount() const noexcept { return specs_.size(); }
    const std::string& Name() const noexcept { return name_; }

    CamResult SubmitRequest(
        DeferredRequestQueue& drq,
        const NodeFactory& factory,
        const NodeBuildContext& build_ctx,
        PropertyBus* req_props,
        PropertyBus* sticky_props,
        std::shared_ptr<CamFence> root_fence,
        const std::string& root_fence_key,
        std::shared_ptr<CamFence> complete_fence,
        const std::function<void(const DrqNodeProfile&)>& on_stage_complete = nullptr,
        const std::function<void(const std::string&, const DrqNodeProfile&)>& on_node_done = nullptr) const;

private:
    std::string name_;
    std::vector<TopologyNodeSpec> specs_;
};

}  // namespace cam::core
