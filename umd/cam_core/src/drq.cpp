#include "cam_core/drq.hpp"
#include "cam_core/thread_affinity.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <sstream>

#include "cam_logger.hpp"

namespace cam::core {

void Hal3RequestProfile::Finalize(uint64_t done_ts_us) {
    complete_ts_us = done_ts_us;
    total_latency_us = (done_ts_us >= submit_ts_us) ? (done_ts_us - submit_ts_us) : 0;

    bottleneck_node = "NONE";
    bottleneck_phase = "EXEC";
    bottleneck_blocker = "NONE";
    bottleneck_us = 0;

    // Identify dominant bottleneck across all nodes: check both actual EXEC cost
    // and WAIT_DEP time so callers immediately see whether compute or a dependency stalled.
    for (const auto& n : nodes) {
        if (n.exec_us >= bottleneck_us) {
            bottleneck_us = n.exec_us;
            bottleneck_node = n.node_name;
            bottleneck_phase = "EXEC";
            bottleneck_blocker = n.blocker_dep_name;
        }
        if (n.wait_dep_us > bottleneck_us) {
            bottleneck_us = n.wait_dep_us;
            bottleneck_node = n.node_name;
            bottleneck_phase = "WAIT_DEP";
            bottleneck_blocker = n.blocker_dep_name;
        }
    }
}

std::string Hal3RequestProfile::FormatHal3KpiLine() const {
    char head[160];
    std::snprintf(head, sizeof(head), "req=#%llu total=%.2fms |",
                  static_cast<unsigned long long>(request_id),
                  static_cast<double>(total_latency_us) / 1000.0);
    std::string out(head);
    for (const auto& n : nodes) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), " %s[wait=%.2fms(dep=%s) sched=%.2fms exec=%.2fms]",
                      n.node_name.c_str(),
                      static_cast<double>(n.wait_dep_us) / 1000.0,
                      n.blocker_dep_name.c_str(),
                      static_cast<double>(n.sched_delay_us) / 1000.0,
                      static_cast<double>(n.exec_us) / 1000.0);
        out += buf;
    }
    char tail[192];
    if (bottleneck_phase == "WAIT_DEP") {
        std::snprintf(tail, sizeof(tail), " | bottleneck=%s(WAIT_DEP:%s %.2fms)",
                      bottleneck_node.c_str(), bottleneck_blocker.c_str(),
                      static_cast<double>(bottleneck_us) / 1000.0);
    } else {
        std::snprintf(tail, sizeof(tail), " | bottleneck=%s(EXEC %.2fms)",
                      bottleneck_node.c_str(),
                      static_cast<double>(bottleneck_us) / 1000.0);
    }
    out += tail;
    return out;
}

struct DeferredRequestQueue::PendingEntry {
    uint64_t entry_id{0};
    DrqWorkItem item;
    uint64_t enqueue_ts_us{0};
    std::string wait_track_name;
    bool wait_trace_active{false};

    std::mutex dep_mtx;
    size_t remaining_deps{0};
    uint64_t deps_ready_ts_us{0};
    std::string last_blocker{"NONE"};
    CamResult dep_error{CAM_RESULT_SUCCESS};
    bool dispatched{false};
};

uint64_t DeferredRequestQueue::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

DeferredRequestQueue::DeferredRequestQueue(std::string name,
                                           size_t num_workers,
                                           size_t max_concurrent_background)
    : name_(std::move(name)),
      num_workers_(num_workers > 0 ? num_workers : 2),
      max_concurrent_background_(max_concurrent_background > 0 ? max_concurrent_background : 1) {}

DeferredRequestQueue::~DeferredRequestQueue() {
    (void)Stop();
}

CamResult DeferredRequestQueue::Start() {
    if (running_.exchange(true)) {
        return CAM_RESULT_SUCCESS;
    }
    workers_.reserve(num_workers_);
    for (size_t i = 0; i < num_workers_; ++i) {
        workers_.emplace_back(&DeferredRequestQueue::WorkerLoop, this, i);
    }
    UMD_LOG(UMD_LOG_DRQ, "[%s] started with %zu worker thread(s)", name_.c_str(), num_workers_);
    return CAM_RESULT_SUCCESS;
}

CamResult DeferredRequestQueue::Stop() {
    if (!running_.exchange(false)) {
        return CAM_RESULT_SUCCESS;
    }
    ready_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();

    // Unblock any lingering pending or ready items so no fence waits forever on shutdown
    std::vector<std::shared_ptr<PendingEntry>> leftovers;
    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        for (auto& kv : pending_map_) {
            leftovers.push_back(std::move(kv.second));
        }
        pending_map_.clear();
    }
    {
        std::lock_guard<std::mutex> lock(ready_mtx_);
        for (auto& q : ready_q_) {
            while (!q.empty()) {
                leftovers.push_back(std::move(q.front()));
                q.pop_front();
            }
        }
    }
    for (auto& e : leftovers) {
        if (!e) continue;
        if (e->item.early_fence && !e->item.early_fence->IsSignaled()) {
            (void)e->item.early_fence->Signal(CAM_RESULT_E_NOT_READY);
        }
        if (e->item.signal_fence && !e->item.signal_fence->IsSignaled()) {
            (void)e->item.signal_fence->Signal(CAM_RESULT_E_NOT_READY);
        }
    }
    UMD_LOG(UMD_LOG_DRQ, "[%s] stopped (submitted=%llu completed=%llu)",
            name_.c_str(),
            static_cast<unsigned long long>(total_submitted_.load()),
            static_cast<unsigned long long>(total_completed_.load()));
    return CAM_RESULT_SUCCESS;
}

bool DeferredRequestQueue::CheckDependenciesMetLocked(const PendingEntry& entry,
                                                      std::string* out_missing_prop) const {
    if (entry.remaining_deps > 0) {
        return false;
    }
    if (!entry.item.required_properties.empty() && entry.item.prop_bus) {
        for (PropertyId pid : entry.item.required_properties) {
            if (!entry.item.prop_bus->Has(pid)) {
                if (out_missing_prop) *out_missing_prop = PropertyIdToStr(pid);
                return false;
            }
        }
    }
    return true;
}

void DeferredRequestQueue::TryDispatchEntry(const std::shared_ptr<PendingEntry>& entry) {
    bool should_dispatch = false;
    bool close_wait_trace = false;
    {
        std::lock_guard<std::mutex> lock(entry->dep_mtx);
        if (entry->dispatched) return;
        std::string missing_prop;
        if (CheckDependenciesMetLocked(*entry, &missing_prop)) {
            entry->deps_ready_ts_us = SteadyNowUs();
            entry->dispatched = true;
            should_dispatch = true;
            close_wait_trace = entry->wait_trace_active;
            entry->wait_trace_active = false;
        } else if (!missing_prop.empty()) {
            entry->last_blocker = missing_prop;
        }
    }
    if (!should_dispatch) return;

    if (close_wait_trace) {
        CAM_TRACE_ASYNC_END(TRACE_MASK_DRQ, entry->wait_track_name.c_str(), entry->entry_id);
    }
    size_t pending_depth = 0;
    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        pending_map_.erase(entry->entry_id);
        pending_depth = pending_map_.size();
    }
    CAM_TRACE_COUNTER(TRACE_MASK_DRQ, "DRQ_PendingDepth", pending_depth);
    EnqueueReady(entry);
}

void DeferredRequestQueue::NotifyPropertyPublished(PropertyId /*id*/) {
    std::vector<std::shared_ptr<PendingEntry>> candidates;
    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        candidates.reserve(pending_map_.size());
        for (const auto& kv : pending_map_) {
            if (kv.second && !kv.second->item.required_properties.empty()) {
                candidates.push_back(kv.second);
            }
        }
    }
    for (const auto& e : candidates) {
        TryDispatchEntry(e);
    }
}

CamResult DeferredRequestQueue::Submit(DrqWorkItem item) {
    if (!running_.load(std::memory_order_relaxed)) {
        if (item.early_fence && !item.early_fence->IsSignaled()) {
            (void)item.early_fence->Signal(CAM_RESULT_E_NOT_READY);
        }
        if (item.signal_fence) {
            (void)item.signal_fence->Signal(CAM_RESULT_E_NOT_READY);
        }
        return CAM_RESULT_E_NOT_READY;
    }

    auto entry = std::make_shared<PendingEntry>();
    entry->entry_id = next_entry_id_.fetch_add(1, std::memory_order_relaxed);
    entry->item = std::move(item);
    entry->enqueue_ts_us = SteadyNowUs();
    total_submitted_.fetch_add(1, std::memory_order_relaxed);

    // Filter out null fences
    std::vector<std::shared_ptr<CamFence>> valid_fences;
    valid_fences.reserve(entry->item.wait_fences.size());
    for (const auto& f : entry->item.wait_fences) {
        if (f) valid_fences.push_back(f);
    }

    entry->remaining_deps = valid_fences.size();
    if (valid_fences.empty() && CheckDependenciesMetLocked(*entry)) {
        entry->deps_ready_ts_us = entry->enqueue_ts_us;
        entry->last_blocker = "NONE";
        entry->dispatched = true;
        EnqueueReady(entry);
        return CAM_RESULT_SUCCESS;
    }

    size_t pending_depth = 0;
    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        pending_map_[entry->entry_id] = entry;
        pending_depth = pending_map_.size();
    }
    CAM_TRACE_COUNTER(TRACE_MASK_DRQ, "DRQ_PendingDepth", pending_depth);

    if (LogManager::Instance().IsTraceEnabled(TRACE_MASK_DRQ)) {
        entry->wait_track_name = "DRQ_WaitDep::" + entry->item.node_name;
        entry->wait_trace_active = true;
        CAM_TRACE_ASYNC_BEGIN(TRACE_MASK_DRQ, entry->wait_track_name.c_str(), entry->entry_id);
    }

    // Register event-driven callbacks on all wait fences.
    for (const auto& fence : valid_fences) {
        fence->RegisterCallback(
            [this, entry](const std::string& tag, uint64_t ts_us, CamResult st) {
                OnDependencySignaled(entry, tag, ts_us, st);
            });
    }
    // If no fences were needed (property-only wait), re-check once after inserting into pending_map_
    if (valid_fences.empty()) {
        TryDispatchEntry(entry);
    }
    return CAM_RESULT_SUCCESS;
}

void DeferredRequestQueue::OnDependencySignaled(const std::shared_ptr<PendingEntry>& entry,
                                                const std::string& fence_tag,
                                                uint64_t /*signal_ts_us*/,
                                                CamResult dep_status) {
    {
        std::lock_guard<std::mutex> lock(entry->dep_mtx);
        if (entry->dispatched) return;
        if (CAM_FAILED(dep_status) && CAM_SUCCEEDED(entry->dep_error)) {
            entry->dep_error = dep_status;
        }
        entry->last_blocker = fence_tag;
        if (entry->remaining_deps > 0) {
            --entry->remaining_deps;
        }
    }
    TryDispatchEntry(entry);
}

void DeferredRequestQueue::EnqueueReady(const std::shared_ptr<PendingEntry>& entry) {
    const size_t prio = std::min<size_t>(static_cast<size_t>(entry->item.priority), 2U);
    {
        std::lock_guard<std::mutex> lock(ready_mtx_);
        ready_q_[prio].push_back(entry);
    }
    ready_cv_.notify_one();
}

void DeferredRequestQueue::WorkerLoop(size_t worker_idx) {
    char tname[16];
    std::snprintf(tname, sizeof(tname), "DRQ_Worker%zu", worker_idx);
    // Isolate DRQ workers off dedicated 60fps sensor cores (Core 2=CAM0, Core 3=CAM1)
    (void)PinCurrentThreadToNonSensorCores(tname);
    // Elevate DRQ workers above SCHED_OTHER CPU stress (below KMD=10 and CHI_ResultPipe=8,
    // above CHI_PrevRender=4). Heavy BACKGROUND jobs (e.g. ZoomSatAlign ORB) temporarily yield
    // out of SCHED_FIFO so they NEVER preempt nvargus-daemon or delay capture/ISP delivery!
    constexpr int kDrqFifoPrio = kDrqWorkerFifoPrio;
    const bool is_rt_worker =
        (ElevateCurrentThreadPriority(tname, kDrqFifoPrio, -12) == ThreadSchedResult::kRtFifoApplied);

    while (running_.load(std::memory_order_relaxed)) {
        std::shared_ptr<PendingEntry> entry;
        bool is_bg = false;
        {
            std::unique_lock<std::mutex> lock(ready_mtx_);
            auto has_runnable = [this]() {
                if (!ready_q_[0].empty() || !ready_q_[1].empty()) return true;
                return !ready_q_[2].empty() &&
                       (active_bg_count_.load(std::memory_order_relaxed) < max_concurrent_background_);
            };
            ready_cv_.wait(lock, [this, &has_runnable]() {
                return has_runnable() || !running_.load();
            });
            if (!running_.load() && !has_runnable()) break;
            if (!ready_q_[0].empty()) {
                entry = std::move(ready_q_[0].front());
                ready_q_[0].pop_front();
            } else if (!ready_q_[1].empty()) {
                entry = std::move(ready_q_[1].front());
                ready_q_[1].pop_front();
            } else if (!ready_q_[2].empty() &&
                       active_bg_count_.load(std::memory_order_relaxed) < max_concurrent_background_) {
                entry = std::move(ready_q_[2].front());
                ready_q_[2].pop_front();
                active_bg_count_.fetch_add(1, std::memory_order_relaxed);
                is_bg = true;
            } else {
                continue;
            }
        }
        if (!entry) continue;

        const uint64_t exec_start = SteadyNowUs();
        CamResult res = CAM_RESULT_SUCCESS;

        {
            CAM_TRACE_SCOPE_FMT(TRACE_MASK_DRQ, "DRQ::Exec[%s]", entry->item.node_name.c_str());
            struct ScopedBgSchedYield {
                bool active{false};
                int restore_prio{0};
                ScopedBgSchedYield(bool enable, int prio) : active(enable), restore_prio(prio) {
                    if (active) {
                        struct sched_param sp{};
                        sp.sched_priority = 0;
                        (void)::pthread_setschedparam(::pthread_self(), SCHED_OTHER, &sp);
                    }
                }
                ~ScopedBgSchedYield() {
                    if (active) {
                        struct sched_param sp{};
                        sp.sched_priority = restore_prio;
                        (void)::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp);
                    }
                }
            } bg_yield(is_bg && is_rt_worker, kDrqFifoPrio);
            if (CAM_FAILED(entry->dep_error) && !entry->item.run_on_dep_error) {
                res = entry->dep_error;
            } else if (entry->item.work_fn) {
                res = entry->item.work_fn();
            }
        }

        const uint64_t exec_end = SteadyNowUs();

        DrqNodeProfile prof{};
        prof.request_id = entry->item.request_id;
        prof.node_name = entry->item.node_name;
        prof.enqueue_ts_us = entry->enqueue_ts_us;
        prof.deps_ready_ts_us = entry->deps_ready_ts_us;
        prof.exec_start_ts_us = exec_start;
        prof.exec_end_ts_us = exec_end;
        prof.wait_dep_us = (prof.deps_ready_ts_us >= prof.enqueue_ts_us)
                               ? (prof.deps_ready_ts_us - prof.enqueue_ts_us)
                               : 0;
        prof.sched_delay_us = (prof.exec_start_ts_us >= prof.deps_ready_ts_us)
                                  ? (prof.exec_start_ts_us - prof.deps_ready_ts_us)
                                  : 0;
        prof.exec_us = (prof.exec_end_ts_us >= prof.exec_start_ts_us)
                           ? (prof.exec_end_ts_us - prof.exec_start_ts_us)
                           : 0;
        prof.total_us = (prof.exec_end_ts_us >= prof.enqueue_ts_us)
                            ? (prof.exec_end_ts_us - prof.enqueue_ts_us)
                            : 0;
        prof.blocker_dep_name = entry->last_blocker;
        prof.status = res;

        UpdateNodeAggregate(prof);
        total_completed_.fetch_add(1, std::memory_order_relaxed);

        // Emit per-node wait_dep and exec Perfetto counters when TRACE_MASK_DRQ is active
        if (LogManager::Instance().IsTraceEnabled(TRACE_MASK_DRQ)) {
            char c_wait[96];
            char c_exec[96];
            std::snprintf(c_wait, sizeof(c_wait), "DRQ_Wait_%s_us", prof.node_name.c_str());
            std::snprintf(c_exec, sizeof(c_exec), "DRQ_Exec_%s_us", prof.node_name.c_str());
            CAM_TRACE_COUNTER(TRACE_MASK_DRQ, c_wait, prof.wait_dep_us);
            CAM_TRACE_COUNTER(TRACE_MASK_DRQ, c_exec, prof.exec_us);
        }

        // Log detailed DRQ node breakdown if UMD_LOG_DRQ is enabled OR on abnormal slow node (>8ms)
        if (LogManager::Instance().IsUmdEnabled(UMD_LOG_DRQ) ||
            prof.wait_dep_us > 8000ULL || prof.exec_us > 8000ULL) {
            UMD_LOG(UMD_LOG_DRQ,
                    "req=#%llu node=%s wait_dep=%.2fms(blocker=%s) sched=%.2fms exec=%.2fms status=%s",
                    static_cast<unsigned long long>(prof.request_id),
                    prof.node_name.c_str(),
                    static_cast<double>(prof.wait_dep_us) / 1000.0,
                    prof.blocker_dep_name.c_str(),
                    static_cast<double>(prof.sched_delay_us) / 1000.0,
                    static_cast<double>(prof.exec_us) / 1000.0,
                    CamResultToStr(prof.status));
        }

        if (entry->item.early_fence && !entry->item.early_fence->IsSignaled()) {
            (void)entry->item.early_fence->Signal(res);
        }
        if (entry->item.on_complete) {
            entry->item.on_complete(prof);
        }
        if (entry->item.signal_fence && !entry->item.signal_fence->IsSignaled()) {
            (void)entry->item.signal_fence->Signal(res);
        }
        if (is_bg) {
            active_bg_count_.fetch_sub(1, std::memory_order_relaxed);
            ready_cv_.notify_one();
        }
    }
}

void DeferredRequestQueue::UpdateNodeAggregate(const DrqNodeProfile& prof) {
    std::lock_guard<std::mutex> lock(stats_mtx_);
    auto& acc = node_stats_[prof.node_name];
    ++acc.count;
    acc.sum_wait_dep_us += prof.wait_dep_us;
    if (prof.wait_dep_us > acc.max_wait_dep_us) acc.max_wait_dep_us = prof.wait_dep_us;
    acc.sum_sched_us += prof.sched_delay_us;
    acc.sum_exec_us += prof.exec_us;
    if (prof.exec_us > acc.max_exec_us) acc.max_exec_us = prof.exec_us;
    acc.last_blocker = prof.blocker_dep_name;
}

void DeferredRequestQueue::RecordHal3Profile(const Hal3RequestProfile& profile, uint64_t log_every_n) {
    {
        std::lock_guard<std::mutex> lock(stats_mtx_);
        last_bottleneck_node_ = profile.bottleneck_node;
        last_bottleneck_reason_ = (profile.bottleneck_phase == "WAIT_DEP")
                                      ? ("WAIT_DEP:" + profile.bottleneck_blocker)
                                      : "EXEC";
        last_hal3_latency_us_ = profile.total_latency_us;
        last_hal3_profile_ = profile;
    }

    CAM_TRACE_COUNTER(TRACE_MASK_HAL3, "HAL3_ReqLatency_us", profile.total_latency_us);
    CAM_TRACE_COUNTER(TRACE_MASK_HAL3, "HAL3_Bottleneck_us", profile.bottleneck_us);

    // Genuine stall warning (>25ms) always logs at INFO; detailed per-node breakdown logs under umdVerboseMask=HAL3.
    // Lazily format KPI line only when actually emitting a log (saves 60Hz snprintf overhead on normal frames).
    const bool genuine_stall = (profile.total_latency_us > 25000ULL);
    if (genuine_stall) {
        const std::string line = profile.FormatHal3KpiLine();
        UMD_LOG(UMD_LOG_HAL3, "SLOW_PIPE %s", line.c_str());
    } else if (LogManager::Instance().IsUmdVerboseEnabled(UMD_LOG_HAL3) &&
               (log_every_n <= 1 || (profile.request_id % log_every_n) == 0)) {
        const std::string line = profile.FormatHal3KpiLine();
        UMD_LOG_VERBOSE(UMD_LOG_HAL3, "%s", line.c_str());
    }
}

std::vector<DrqStallInfo> DeferredRequestQueue::DumpPendingStalls(uint64_t threshold_us, bool emit_log) {
    const uint64_t now = SteadyNowUs();
    std::vector<DrqStallInfo> stalls;

    std::lock_guard<std::mutex> lock(pending_mtx_);
    for (const auto& kv : pending_map_) {
        const auto& e = kv.second;
        if (!e || e->item.detached || now < e->enqueue_ts_us) continue;
        const uint64_t waited = now - e->enqueue_ts_us;
        if (waited < threshold_us) continue;

        DrqStallInfo info{};
        info.request_id = e->item.request_id;
        info.node_name = e->item.node_name;
        info.waited_us = waited;
        for (const auto& f : e->item.wait_fences) {
            if (f && !f->IsSignaled()) {
                info.unsignaled_deps.push_back(f->Tag());
            }
        }
        if (!e->item.required_properties.empty() && e->item.prop_bus) {
            for (PropertyId pid : e->item.required_properties) {
                if (!e->item.prop_bus->Has(pid)) {
                    info.unsignaled_deps.push_back(PropertyIdToStr(pid));
                }
            }
        }
        if (emit_log) {
            std::string dep_list;
            for (size_t i = 0; i < info.unsignaled_deps.size(); ++i) {
                if (i > 0) dep_list += ",";
                dep_list += info.unsignaled_deps[i];
            }
            UMD_LOG(UMD_LOG_DRQ,
                    "[STALL] req=#%llu node=%s stuck=%.2fms waiting_on=[%s]",
                    static_cast<unsigned long long>(info.request_id),
                    info.node_name.c_str(),
                    static_cast<double>(info.waited_us) / 1000.0,
                    dep_list.empty() ? "UNKNOWN" : dep_list.c_str());
        }
        stalls.push_back(std::move(info));
    }
    if (!stalls.empty()) {
        total_stalls_.fetch_add(stalls.size(), std::memory_order_relaxed);
    }
    return stalls;
}

DrqSnapshotStats DeferredRequestQueue::GetSnapshotStats() const {
    DrqSnapshotStats snap{};
    snap.total_submitted = total_submitted_.load(std::memory_order_relaxed);
    snap.total_completed = total_completed_.load(std::memory_order_relaxed);
    snap.total_stalls = total_stalls_.load(std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        snap.pending_count = pending_map_.size();
    }
    Hal3RequestProfile last_profile_copy{};
    {
        std::lock_guard<std::mutex> lock(stats_mtx_);
        snap.last_bottleneck_node = last_bottleneck_node_;
        snap.last_bottleneck_reason = last_bottleneck_reason_;
        snap.last_hal3_latency_us = last_hal3_latency_us_;
        last_profile_copy = last_hal3_profile_;
        for (const auto& kv : node_stats_) {
            DrqNodeAggregateStats agg{};
            agg.node_name = kv.first;
            agg.count = kv.second.count;
            if (kv.second.count > 0) {
                agg.avg_wait_dep_us = static_cast<double>(kv.second.sum_wait_dep_us) /
                                      static_cast<double>(kv.second.count);
                agg.avg_sched_us = static_cast<double>(kv.second.sum_sched_us) /
                                   static_cast<double>(kv.second.count);
                agg.avg_exec_us = static_cast<double>(kv.second.sum_exec_us) /
                                  static_cast<double>(kv.second.count);
            }
            agg.max_wait_dep_us = kv.second.max_wait_dep_us;
            agg.max_exec_us = kv.second.max_exec_us;
            agg.last_blocker = kv.second.last_blocker;
            snap.nodes.push_back(std::move(agg));
        }
    }
    if (last_profile_copy.request_id > 0) {
        snap.last_hal3_kpi_line = last_profile_copy.FormatHal3KpiLine();
    }
    return snap;
}

}  // namespace cam::core
