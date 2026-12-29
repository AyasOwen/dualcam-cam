#include "cam_core/drq.hpp"
#include "cam_core/thread_affinity.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <sstream>
#include <unordered_map>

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
        char buf[224];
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
    uint64_t request_id{0};
    std::string node_name;
    std::string seq_name{"Seq1"};
    std::string qualified_name;
    bool is_multi_stage{false};
    NodePriority priority{NodePriority::NORMAL};
    std::vector<std::shared_ptr<CamFence>> wait_fences;
    std::vector<bool> wait_ignore_err;
    std::vector<PropertyId> required_properties;
    const PropertyBus* prop_bus{nullptr};
    std::shared_ptr<CamFence> early_fence;
    std::shared_ptr<CamFence> signal_fence;
    std::function<CamResult()> work_fn;
    std::function<void(const DrqNodeProfile&)> on_complete;
    bool run_on_dep_error{false};
    bool detached{false};
    std::shared_ptr<PendingEntry> next_stage;

    uint64_t enqueue_ts_us{0};
    std::string wait_track_name;
    bool wait_trace_active{false};
    std::string sched_track_name;
    bool sched_trace_active{false};

    std::mutex dep_mtx;
    size_t remaining_deps{0};
    uint64_t deps_ready_ts_us{0};
    std::string last_blocker{"NONE"};
    CamResult dep_error{CAM_RESULT_SUCCESS};
    bool dispatched{false};
};

namespace {

std::string FormatDrqSpan(const char* phase,
                          const std::string& qualified_name,
                          uint64_t req_id,
                          const std::string& blocker) {
    char buf[192];
    // Never use '|' inside atrace slice names (Android atrace S|pid|name|cookie delimiter!)
    std::snprintf(buf, sizeof(buf), "DRQ::%s[%s;req=%llu;blocker=%s]",
                  phase, qualified_name.c_str(),
                  static_cast<unsigned long long>(req_id),
                  blocker.empty() ? "NONE" : blocker.c_str());
    return std::string(buf);
}

std::string SummarizeInitialBlocker(const std::vector<std::shared_ptr<CamFence>>& fences,
                                    const std::vector<PropertyId>& req_props,
                                    const PropertyBus* bus) {
    std::string out;
    size_t added = 0;
    for (const auto& f : fences) {
        if (!f || f->IsSignaled()) continue;
        if (added > 0) out += "+";
        out += f->Tag();
        if (++added >= 2U) break;
    }
    if (added == 0 && bus) {
        for (PropertyId pid : req_props) {
            if (!bus->Has(pid)) {
                out = PropertyIdToStr(pid);
                ++added;
                break;
            }
        }
    }
    if (added == 0 && !fences.empty() && fences.back()) {
        out = fences.back()->Tag();
    }
    return out.empty() ? "NONE" : out;
}

}  // namespace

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

void DeferredRequestQueue::SignalChainAbort(const std::shared_ptr<PendingEntry>& entry,
                                            CamResult status) {
    auto cur = entry;
    while (cur) {
        if (cur->wait_trace_active) {
            CAM_TRACE_ASYNC_END(TRACE_MASK_DRQ, cur->wait_track_name.c_str(), cur->entry_id);
            cur->wait_trace_active = false;
        }
        if (cur->sched_trace_active) {
            CAM_TRACE_ASYNC_END(TRACE_MASK_DRQ, cur->sched_track_name.c_str(), cur->entry_id);
            cur->sched_trace_active = false;
        }
        if (cur->early_fence && !cur->early_fence->IsSignaled()) {
            (void)cur->early_fence->Signal(status);
        }
        if (cur->signal_fence && !cur->signal_fence->IsSignaled()) {
            (void)cur->signal_fence->Signal(status);
        }
        cur = cur->next_stage;
    }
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

    // Unblock any lingering pending or ready items (including chained Seq2 stages)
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
        SignalChainAbort(e, CAM_RESULT_E_NOT_READY);
    }
    {
        std::lock_guard<std::mutex> lock(stateful_mtx_);
        last_stateful_fence_.clear();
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
    if (!entry.required_properties.empty() && entry.prop_bus) {
        for (PropertyId pid : entry.required_properties) {
            if (!entry.prop_bus->Has(pid)) {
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
    bool open_sched_trace = false;
    std::string wait_name;
    std::string sched_name;
    {
        std::lock_guard<std::mutex> lock(entry->dep_mtx);
        if (entry->dispatched) return;
        std::string missing_prop;
        if (CheckDependenciesMetLocked(*entry, &missing_prop)) {
            entry->deps_ready_ts_us = SteadyNowUs();
            entry->dispatched = true;
            should_dispatch = true;
            close_wait_trace = entry->wait_trace_active;
            wait_name = entry->wait_track_name;
            entry->wait_trace_active = false;
            if (LogManager::Instance().IsTraceEnabled(TRACE_MASK_DRQ)) {
                entry->sched_track_name = FormatDrqSpan(
                    "SchedDelay", entry->qualified_name, entry->request_id, entry->last_blocker);
                entry->sched_trace_active = true;
                open_sched_trace = true;
                sched_name = entry->sched_track_name;
            }
        } else if (!missing_prop.empty()) {
            entry->last_blocker = missing_prop;
        }
    }
    if (!should_dispatch) return;

    if (close_wait_trace) {
        CAM_TRACE_ASYNC_END(TRACE_MASK_DRQ, wait_name.c_str(), entry->entry_id);
    }
    if (open_sched_trace) {
        CAM_TRACE_ASYNC_BEGIN(TRACE_MASK_DRQ, sched_name.c_str(), entry->entry_id);
    }
    size_t pending_depth = 0;
    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        pending_map_.erase(entry->entry_id);
        pending_depth = pending_map_.size();
    }
    CAM_TRACE_COUNTER(TRACE_MASK_DRQ_DETAIL, "DRQ_PendingDepth", pending_depth);
    EnqueueReady(entry);
}

void DeferredRequestQueue::NotifyPropertyPublished(PropertyId /*id*/) {
    std::vector<std::shared_ptr<PendingEntry>> candidates;
    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        candidates.reserve(pending_map_.size());
        for (const auto& kv : pending_map_) {
            if (kv.second && !kv.second->required_properties.empty()) {
                candidates.push_back(kv.second);
            }
        }
    }
    for (const auto& e : candidates) {
        TryDispatchEntry(e);
    }
}

void DeferredRequestQueue::ActivateStageEntry(const std::shared_ptr<PendingEntry>& entry) {
    entry->entry_id = next_entry_id_.fetch_add(1, std::memory_order_relaxed);
    entry->enqueue_ts_us = SteadyNowUs();
    total_submitted_.fetch_add(1, std::memory_order_relaxed);

    // Filter out null fences while keeping parallel ignore-error flags
    std::vector<std::shared_ptr<CamFence>> valid_fences;
    std::vector<bool> valid_ignore_err;
    valid_fences.reserve(entry->wait_fences.size());
    valid_ignore_err.reserve(entry->wait_fences.size());
    for (size_t i = 0; i < entry->wait_fences.size(); ++i) {
        if (entry->wait_fences[i]) {
            valid_fences.push_back(entry->wait_fences[i]);
            const bool ign = (i < entry->wait_ignore_err.size()) ? entry->wait_ignore_err[i] : false;
            valid_ignore_err.push_back(ign);
        }
    }
    entry->wait_fences = valid_fences;
    entry->wait_ignore_err = valid_ignore_err;

    entry->remaining_deps = valid_fences.size();
    if (valid_fences.empty() && CheckDependenciesMetLocked(*entry)) {
        entry->deps_ready_ts_us = entry->enqueue_ts_us;
        entry->dispatched = true;
        if (LogManager::Instance().IsTraceEnabled(TRACE_MASK_DRQ)) {
            entry->sched_track_name = FormatDrqSpan(
                "SchedDelay", entry->qualified_name, entry->request_id, entry->last_blocker);
            entry->sched_trace_active = true;
            CAM_TRACE_ASYNC_BEGIN(TRACE_MASK_DRQ, entry->sched_track_name.c_str(), entry->entry_id);
        }
        EnqueueReady(entry);
        return;
    }

    size_t pending_depth = 0;
    {
        std::lock_guard<std::mutex> lock(pending_mtx_);
        pending_map_[entry->entry_id] = entry;
        pending_depth = pending_map_.size();
    }
    CAM_TRACE_COUNTER(TRACE_MASK_DRQ_DETAIL, "DRQ_PendingDepth", pending_depth);

    if (LogManager::Instance().IsTraceEnabled(TRACE_MASK_DRQ)) {
        const std::string init_blocker = SummarizeInitialBlocker(
            valid_fences, entry->required_properties, entry->prop_bus);
        entry->wait_track_name = FormatDrqSpan(
            "WaitDep", entry->qualified_name, entry->request_id, init_blocker);
        entry->wait_trace_active = true;
        CAM_TRACE_ASYNC_BEGIN(TRACE_MASK_DRQ, entry->wait_track_name.c_str(), entry->entry_id);
    }

    // Register event-driven callbacks on all wait fences (zero polling).
    for (size_t i = 0; i < valid_fences.size(); ++i) {
        const bool ignore_err = valid_ignore_err[i];
        valid_fences[i]->RegisterCallback(
            [this, entry, ignore_err](const std::string& tag, uint64_t ts_us, CamResult st) {
                OnDependencySignaled(entry, tag, ts_us, st, ignore_err);
            });
    }
    if (valid_fences.empty()) {
        TryDispatchEntry(entry);
    }
}

CamResult DeferredRequestQueue::Submit(DrqWorkItem item) {
    if (!running_.load(std::memory_order_relaxed)) {
        if (item.early_fence && !item.early_fence->IsSignaled()) {
            (void)item.early_fence->Signal(CAM_RESULT_E_NOT_READY);
        }
        for (auto& st : item.stages) {
            if (st.signal_fence && !st.signal_fence->IsSignaled()) {
                (void)st.signal_fence->Signal(CAM_RESULT_E_NOT_READY);
            }
        }
        if (item.signal_fence && !item.signal_fence->IsSignaled()) {
            (void)item.signal_fence->Signal(CAM_RESULT_E_NOT_READY);
        }
        return CAM_RESULT_E_NOT_READY;
    }

    std::vector<std::shared_ptr<PendingEntry>> stage_entries;
    if (item.stages.empty()) {
        auto e = std::make_shared<PendingEntry>();
        e->request_id = item.request_id;
        e->node_name = item.node_name;
        e->seq_name = "Seq1";
        e->qualified_name = item.node_name + "::Seq1";
        e->is_multi_stage = false;
        e->priority = item.priority;
        e->wait_fences = std::move(item.wait_fences);
        e->wait_ignore_err.assign(e->wait_fences.size(), false);
        e->required_properties = std::move(item.required_properties);
        e->prop_bus = item.prop_bus;
        e->early_fence = std::move(item.early_fence);
        e->signal_fence = std::move(item.signal_fence);
        e->work_fn = std::move(item.work_fn);
        e->on_complete = std::move(item.on_complete);
        e->run_on_dep_error = item.run_on_dep_error;
        e->detached = item.detached;
        stage_entries.push_back(std::move(e));
    } else {
        const size_t n = item.stages.size();
        const bool is_multi = (n > 1U);
        stage_entries.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            auto& st = item.stages[i];
            auto e = std::make_shared<PendingEntry>();
            e->request_id = item.request_id;
            e->node_name = item.node_name;
            e->seq_name = st.seq_name.empty() ? ("Seq" + std::to_string(i + 1U)) : st.seq_name;
            e->qualified_name = item.node_name + "::" + e->seq_name;
            e->is_multi_stage = is_multi;
            e->priority = st.priority;
            if (i == 0) {
                e->wait_fences = std::move(item.wait_fences);
                e->required_properties = std::move(item.required_properties);
                e->early_fence = std::move(item.early_fence);
            }
            for (auto& wf : st.wait_fences) {
                if (wf) e->wait_fences.push_back(std::move(wf));
            }
            e->wait_ignore_err.assign(e->wait_fences.size(), false);
            e->prop_bus = item.prop_bus;
            e->signal_fence = std::move(st.signal_fence);
            if (i + 1U == n && !e->signal_fence) {
                e->signal_fence = std::move(item.signal_fence);
            }
            e->work_fn = std::move(st.work_fn);
            e->on_complete = item.on_complete;
            e->run_on_dep_error = item.run_on_dep_error;
            e->detached = st.detached || (i == 0 && item.detached);
            stage_entries.push_back(std::move(e));
        }
        for (size_t i = 0; i + 1U < n; ++i) {
            stage_entries[i]->next_stage = stage_entries[i + 1U];
        }
    }

    // Cross-frame stateful serialization guard:
    // req(N)::Seq1 MUST wait for req(N-1)::SeqLast Fence to signal before executing!
    // Treated as an ordering-only barrier (ignore_err=true) so a transient failure on
    // Frame N-1 never poisons Frame N once Frame N-1 releases the stateful node.
    if (item.stateful && !stage_entries.empty()) {
        const std::string key = item.stateful_key.empty() ? item.node_name : item.stateful_key;
        auto& tail = stage_entries.back();
        if (!tail->signal_fence) {
            tail->signal_fence = std::make_shared<CamFence>(item.request_id, tail->qualified_name);
        }
        std::shared_ptr<CamFence> prev_fence;
        {
            std::lock_guard<std::mutex> lock(stateful_mtx_);
            auto it = last_stateful_fence_.find(key);
            if (it != last_stateful_fence_.end()) {
                prev_fence = it->second;
            }
            last_stateful_fence_[key] = tail->signal_fence;
        }
        if (prev_fence) {
            stage_entries[0]->wait_fences.push_back(std::move(prev_fence));
            stage_entries[0]->wait_ignore_err.push_back(true);
        }
    }

    ActivateStageEntry(stage_entries[0]);
    return CAM_RESULT_SUCCESS;
}

void DeferredRequestQueue::OnDependencySignaled(const std::shared_ptr<PendingEntry>& entry,
                                                const std::string& fence_tag,
                                                uint64_t /*signal_ts_us*/,
                                                CamResult dep_status,
                                                bool ignore_dep_error) {
    {
        std::lock_guard<std::mutex> lock(entry->dep_mtx);
        if (entry->dispatched) return;
        if (!ignore_dep_error && CAM_FAILED(dep_status) && CAM_SUCCEEDED(entry->dep_error)) {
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
    const size_t prio = std::min<size_t>(static_cast<size_t>(entry->priority), 3U);
    {
        std::lock_guard<std::mutex> lock(ready_mtx_);
        ready_q_[prio].push_back(entry);
    }
    ready_cv_.notify_one();
}

void DeferredRequestQueue::WorkerLoop(size_t worker_idx) {
    char tname[16];
    std::snprintf(tname, sizeof(tname), "DRQ_Worker%zu", worker_idx);
    // Isolate DRQ workers off dedicated 60fps sensor cores (Core 2=CAM0, Core 3=CAM1) AND
    // off dedicated preview render Core 1 (CHI_PrevRender), leaving {0, 4, 5} on 6-core Orin Nano.
    const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu >= 6) {
        constexpr int kDrqCores[3] = {0, 4, 5};
        (void)PinCurrentThreadToCores(kDrqCores, 3U, tname);
    } else {
        (void)PinCurrentThreadToNonSensorCores(tname);
    }
    // Elevate DRQ workers above SCHED_OTHER CPU stress (below KMD=10 and CHI_ResultPipe=8,
    // above CHI_PrevRender=4). Heavy BACKGROUND jobs (e.g. ZoomSatAlign::Seq2 ORB) dynamically
    // check live policy and yield out of SCHED_FIFO + narrow to {4, 5} so they NEVER preempt
    // CHI_PrevRender (Core 1), nvmap-bz/Argus (Core 0), or KMD capture (Cores 2/3)!
    constexpr int kDrqFifoPrio = kDrqWorkerFifoPrio;
    (void)ElevateCurrentThreadPriority(tname, kDrqFifoPrio, -12);

    while (running_.load(std::memory_order_relaxed)) {
        std::shared_ptr<PendingEntry> entry;
        bool is_bg = false;
        {
            std::unique_lock<std::mutex> lock(ready_mtx_);
            auto has_runnable = [this]() {
                if (!ready_q_[0].empty() || !ready_q_[1].empty() || !ready_q_[2].empty()) {
                    return true;
                }
                return !ready_q_[3].empty() &&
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
            } else if (!ready_q_[2].empty()) {
                entry = std::move(ready_q_[2].front());
                ready_q_[2].pop_front();
            } else if (!ready_q_[3].empty() &&
                       active_bg_count_.load(std::memory_order_relaxed) < max_concurrent_background_) {
                entry = std::move(ready_q_[3].front());
                ready_q_[3].pop_front();
                active_bg_count_.fetch_add(1, std::memory_order_relaxed);
                is_bg = true;
            } else {
                continue;
            }
        }
        if (!entry) continue;

        const uint64_t exec_start = SteadyNowUs();
        if (entry->sched_trace_active) {
            CAM_TRACE_ASYNC_END(TRACE_MASK_DRQ, entry->sched_track_name.c_str(), entry->entry_id);
            entry->sched_trace_active = false;
        }

        CamResult res = CAM_RESULT_SUCCESS;
        {
            CAM_TRACE_SCOPE_FMT(TRACE_MASK_DRQ, "DRQ::Exec[%s;req=%llu;blocker=%s]",
                                entry->qualified_name.c_str(),
                                static_cast<unsigned long long>(entry->request_id),
                                entry->last_blocker.c_str());
            struct ScopedBgSchedYield {
                bool sched_yielded{false};
                int saved_pol{SCHED_OTHER};
                struct sched_param saved_sp{};
                bool affinity_narrowed{false};
                cpu_set_t saved_cpuset{};
                explicit ScopedBgSchedYield(bool enable_bg, bool six_plus_cores) {
                    if (!enable_bg) return;
                    // Dynamically inspect live scheduling policy so threads promoted externally
                    // (e.g. CameraRtGuard SCHED_FIFO=6) still yield cleanly for BACKGROUND ORB work.
                    if (::pthread_getschedparam(::pthread_self(), &saved_pol, &saved_sp) == 0 &&
                        (saved_pol == SCHED_FIFO || saved_pol == SCHED_RR)) {
                        struct sched_param other_sp{};
                        other_sp.sched_priority = 0;
                        if (::pthread_setschedparam(::pthread_self(), SCHED_OTHER, &other_sp) == 0) {
                            sched_yielded = true;
                        }
                    }
                    // Narrow heavy BACKGROUND compute (ZoomSatAlign::Seq2) onto {4, 5} so Core 0
                    // stays clear for nvmap-bz/Argus, Core 1 stays exclusive to CHI_PrevRender,
                    // and Cores 2/3 stay isolated for CAM0/CAM1.
                    if (six_plus_cores) {
                        CPU_ZERO(&saved_cpuset);
                        if (::pthread_getaffinity_np(::pthread_self(), sizeof(saved_cpuset), &saved_cpuset) == 0) {
                            cpu_set_t bg_set;
                            CPU_ZERO(&bg_set);
                            CPU_SET(4, &bg_set);
                            CPU_SET(5, &bg_set);
                            if (::pthread_setaffinity_np(::pthread_self(), sizeof(bg_set), &bg_set) == 0) {
                                affinity_narrowed = true;
                            }
                        }
                    }
                }
                ~ScopedBgSchedYield() {
                    if (affinity_narrowed) {
                        (void)::pthread_setaffinity_np(::pthread_self(), sizeof(saved_cpuset), &saved_cpuset);
                    }
                    if (sched_yielded) {
                        (void)::pthread_setschedparam(::pthread_self(), saved_pol, &saved_sp);
                    }
                }
            } bg_yield(is_bg, ncpu >= 6);
            if (CAM_FAILED(entry->dep_error) && !entry->run_on_dep_error) {
                res = entry->dep_error;
            } else if (entry->work_fn) {
                res = entry->work_fn();
            }
        }

        const uint64_t exec_end = SteadyNowUs();

        DrqNodeProfile prof{};
        prof.request_id = entry->request_id;
        prof.node_name = entry->is_multi_stage ? entry->qualified_name : entry->node_name;
        prof.seq_name = entry->seq_name;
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

        // High-frequency per-stage counters gated behind opt-in TRACE_MASK_DRQ_DETAIL
        // so default lightweight SKELETON trace never spams trace_marker at 60fps.
        if (LogManager::Instance().IsTraceEnabled(TRACE_MASK_DRQ_DETAIL)) {
            char c_wait[112];
            char c_sched[112];
            char c_exec[112];
            std::snprintf(c_wait, sizeof(c_wait), "DRQ_Wait_%s_us", prof.node_name.c_str());
            std::snprintf(c_sched, sizeof(c_sched), "DRQ_Sched_%s_us", prof.node_name.c_str());
            std::snprintf(c_exec, sizeof(c_exec), "DRQ_Exec_%s_us", prof.node_name.c_str());
            CAM_TRACE_COUNTER(TRACE_MASK_DRQ_DETAIL, c_wait, prof.wait_dep_us);
            CAM_TRACE_COUNTER(TRACE_MASK_DRQ_DETAIL, c_sched, prof.sched_delay_us);
            CAM_TRACE_COUNTER(TRACE_MASK_DRQ_DETAIL, c_exec, prof.exec_us);
        }

        // Abnormal slow-node alarm (>8ms wait/sched/exec on real-time non-detached stages) uses
        // mask-independent UMD_LOG_WARN + immediate flush (fixes silent alarms when UMD_LOG_DRQ=0).
        const bool slow_node = (!entry->detached) &&
                               (prof.wait_dep_us > 8000ULL ||
                                prof.sched_delay_us > 8000ULL ||
                                prof.exec_us > 8000ULL);
        if (slow_node) {
            UMD_LOG_WARN(UMD_LOG_DRQ,
                         "[SLOW_NODE] req_id=#%llu node=%s blocker=%s wait_dep_us=%llu sched_delay_us=%llu exec_us=%llu status=%s",
                         static_cast<unsigned long long>(prof.request_id),
                         entry->qualified_name.c_str(),
                         prof.blocker_dep_name.c_str(),
                         static_cast<unsigned long long>(prof.wait_dep_us),
                         static_cast<unsigned long long>(prof.sched_delay_us),
                         static_cast<unsigned long long>(prof.exec_us),
                         CamResultToStr(prof.status));
        } else if (LogManager::Instance().IsUmdEnabled(UMD_LOG_DRQ)) {
            UMD_LOG(UMD_LOG_DRQ,
                    "req_id=#%llu node=%s blocker=%s wait_dep_us=%llu sched_delay_us=%llu exec_us=%llu status=%s",
                    static_cast<unsigned long long>(prof.request_id),
                    entry->qualified_name.c_str(),
                    prof.blocker_dep_name.c_str(),
                    static_cast<unsigned long long>(prof.wait_dep_us),
                    static_cast<unsigned long long>(prof.sched_delay_us),
                    static_cast<unsigned long long>(prof.exec_us),
                    CamResultToStr(prof.status));
        }

        if (entry->early_fence && !entry->early_fence->IsSignaled()) {
            (void)entry->early_fence->Signal(res);
        }
        if (entry->on_complete) {
            entry->on_complete(prof);
        }
        // Release this stage's fence FIRST so same-frame downstream consumers enter ready_q_
        // immediately and run in parallel with Seq2!
        if (entry->signal_fence && !entry->signal_fence->IsSignaled()) {
            (void)entry->signal_fence->Signal(res);
        }

        // Re-enqueue next stage (e.g. Seq2) at its lower priority, yielding this worker cleanly
        if (entry->next_stage) {
            auto next = entry->next_stage;
            next->last_blocker = entry->qualified_name;
            if (CAM_FAILED(res) && !next->run_on_dep_error) {
                next->dep_error = res;
            }
            if (running_.load(std::memory_order_relaxed)) {
                ActivateStageEntry(next);
            } else {
                SignalChainAbort(next, CAM_RESULT_E_NOT_READY);
            }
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

    // Genuine stall warning (>25ms) always emits via mask-independent UMD_LOG_WARN + immediate flush;
    // detailed per-node breakdown logs under umdVerboseMask=HAL3.
    const bool genuine_stall = (profile.total_latency_us > 25000ULL);
    if (genuine_stall) {
        const std::string line = profile.FormatHal3KpiLine();
        UMD_LOG_WARN(UMD_LOG_HAL3, "SLOW_PIPE %s", line.c_str());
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
        if (!e || e->detached || now < e->enqueue_ts_us) continue;
        const uint64_t waited = now - e->enqueue_ts_us;
        if (waited < threshold_us) continue;

        DrqStallInfo info{};
        info.request_id = e->request_id;
        info.node_name = e->is_multi_stage ? e->qualified_name : e->node_name;
        info.seq_name = e->seq_name;
        info.waited_us = waited;
        for (const auto& f : e->wait_fences) {
            if (f && !f->IsSignaled()) {
                info.unsignaled_deps.push_back(f->Tag());
            }
        }
        if (!e->required_properties.empty() && e->prop_bus) {
            for (PropertyId pid : e->required_properties) {
                if (!e->prop_bus->Has(pid)) {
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
            const char* primary_blocker =
                info.unsignaled_deps.empty() ? "UNKNOWN" : info.unsignaled_deps[0].c_str();
            UMD_LOG_WARN(UMD_LOG_DRQ,
                         "[STALL] req_id=#%llu node=%s blocker=%s waited_us=%llu sched_delay_us=0 exec_us=0 waiting_on=[%s]",
                         static_cast<unsigned long long>(info.request_id),
                         e->qualified_name.c_str(),
                         primary_blocker,
                         static_cast<unsigned long long>(info.waited_us),
                         dep_list.empty() ? "UNKNOWN" : dep_list.c_str());
            if (IsBufqDiagLogEnabled()) {
                UMD_LOG(UMD_LOG_BUFQ_DIAG,
                        "[BUFQ_LOCK_TIMEOUT] pool=CamX_DRQ node=%s lock=WaitDep[%s] owner=%s timeout_ms=%llu waited_us=%llu reason=DRQ_DEP_WAIT_TIMEOUT",
                        e->qualified_name.c_str(),
                        dep_list.empty() ? "UNKNOWN" : dep_list.c_str(),
                        primary_blocker,
                        static_cast<unsigned long long>(threshold_us / 1000ULL),
                        static_cast<unsigned long long>(info.waited_us));
            }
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

// ============================================================================
// PipelineTopology: Declarative One-Time DAG Builder + Per-Request Submission
// ============================================================================
CamResult PipelineTopology::SubmitRequest(
    DeferredRequestQueue& drq,
    const NodeFactory& factory,
    const NodeBuildContext& build_ctx,
    PropertyBus* req_props,
    PropertyBus* sticky_props,
    std::shared_ptr<CamFence> root_fence,
    const std::string& root_fence_key,
    std::shared_ptr<CamFence> complete_fence,
    const std::function<void(const DrqNodeProfile&)>& on_stage_complete,
    const std::function<void(const std::string&, const DrqNodeProfile&)>& on_node_done) const {
    const uint64_t req_id = build_ctx.request_id;
    auto f_root = root_fence ? root_fence : std::make_shared<CamFence>(req_id, root_fence_key);

    // 1. Prune topology dynamically & pre-allocate all fences (Submit-Before-Signal)
    struct ActiveNode {
        const TopologyNodeSpec* spec{nullptr};
        std::shared_ptr<ICamNode> node;
        std::shared_ptr<CamFence> seq1_fence;
        std::shared_ptr<CamFence> done_fence;
    };
    std::vector<ActiveNode> active;
    active.reserve(specs_.size());

    std::unordered_map<std::string, std::shared_ptr<CamFence>> fences;
    fences.reserve(specs_.size() * 2U + 2U);
    fences[root_fence_key] = f_root;

    for (const auto& spec : specs_) {
        if (spec.enabled_fn && !spec.enabled_fn(build_ctx)) {
            continue;
        }
        auto node = factory.Create(spec.node_type, build_ctx);
        if (!node) {
            UMD_LOG_ERR(UMD_LOG_DRQ, CAM_RESULT_E_NOT_READY,
                        "PipelineTopology[%s] NodeFactory missing type '%s'",
                        name_.c_str(), spec.node_type.c_str());
            continue;
        }

        ActiveNode an{};
        an.spec = &spec;
        an.node = std::move(node);
        const bool multi = an.node->HasSeq2();

        if (multi && !spec.seq1_fence_key.empty()) {
            an.seq1_fence = std::make_shared<CamFence>(req_id, spec.seq1_fence_key);
            fences[spec.seq1_fence_key] = an.seq1_fence;
        }
        if (spec.use_complete_fence) {
            an.done_fence = complete_fence
                                ? complete_fence
                                : std::make_shared<CamFence>(req_id, "HAL3_ResultDone_Fence");
            if (!spec.done_fence_key.empty()) {
                fences[spec.done_fence_key] = an.done_fence;
            }
        } else if (!spec.done_fence_key.empty()) {
            an.done_fence = std::make_shared<CamFence>(req_id, spec.done_fence_key);
            fences[spec.done_fence_key] = an.done_fence;
            if (!multi && !spec.seq1_fence_key.empty()) {
                fences[spec.seq1_fence_key] = an.done_fence;
            }
        }
        active.push_back(std::move(an));
    }

    // 2. Submit every active node (single-stage or multi-stage Seq1->Seq2) before signaling root
    for (auto& an : active) {
        const auto& spec = *an.spec;
        auto node = an.node;

        DrqWorkItem item{};
        item.request_id = req_id;
        item.node_name = node->Name();
        item.priority = node->Priority();
        item.required_properties = spec.required_properties;
        item.prop_bus = req_props;
        item.run_on_dep_error = spec.run_on_dep_error;
        item.detached = node->IsDetached();
        item.stateful = node->IsStateful();

        item.wait_fences.reserve(spec.wait_fence_keys.size());
        for (const auto& wkey : spec.wait_fence_keys) {
            auto it = fences.find(wkey);
            if (it != fences.end() && it->second) {
                item.wait_fences.push_back(it->second);
            }
        }

        const bool multi = node->HasSeq2();
        const std::string ntype = spec.node_type;
        if (multi) {
            const bool seq2_det = node->IsSeq2Detached();
            DrqStage s1{};
            s1.seq_name = node->Seq1Name();
            s1.priority = node->Priority();
            s1.signal_fence = an.seq1_fence;
            s1.detached = false;
            s1.work_fn = [node, req_id, req_props, sticky_props, early = an.seq1_fence]() -> CamResult {
                NodeExecContext nctx{};
                nctx.request_id = req_id;
                nctx.req_props = req_props;
                nctx.sticky_props = sticky_props;
                nctx.early_fence = early;
                return node->Execute(nctx);
            };

            DrqStage s2{};
            s2.seq_name = node->Seq2Name();
            s2.priority = node->Seq2Priority();
            s2.signal_fence = an.done_fence;
            s2.detached = seq2_det;
            s2.work_fn = [node, req_id, req_props, sticky_props]() -> CamResult {
                NodeExecContext nctx{};
                nctx.request_id = req_id;
                nctx.req_props = req_props;
                nctx.sticky_props = sticky_props;
                return node->ExecuteSeq2(nctx);
            };

            item.stages.push_back(std::move(s1));
            item.stages.push_back(std::move(s2));

            const std::string seq2_name = node->Seq2Name();
            item.on_complete = [on_stage_complete, on_node_done, ntype, seq2_det, seq2_name](
                                   const DrqNodeProfile& prof) {
                const bool is_seq2 = (prof.seq_name == seq2_name);
                if (!(is_seq2 && seq2_det) && on_stage_complete) {
                    on_stage_complete(prof);
                }
                if (is_seq2 && on_node_done) {
                    on_node_done(ntype, prof);
                }
            };
        } else {
            item.signal_fence = an.done_fence;
            item.work_fn = [node, req_id, req_props, sticky_props]() -> CamResult {
                NodeExecContext nctx{};
                nctx.request_id = req_id;
                nctx.req_props = req_props;
                nctx.sticky_props = sticky_props;
                return node->Execute(nctx);
            };
            const bool det = node->IsDetached();
            item.on_complete = [on_stage_complete, on_node_done, ntype, det](
                                   const DrqNodeProfile& prof) {
                if (!det && on_stage_complete) {
                    on_stage_complete(prof);
                }
                if (on_node_done) {
                    on_node_done(ntype, prof);
                }
            };
        }

        (void)drq.Submit(std::move(item));
    }

    // 3. Submit-Before-Signal: fire root SyncFrame_Fence only after every node is armed!
    (void)f_root->Signal(build_ctx.sync_status);
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::core
