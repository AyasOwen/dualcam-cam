#include "eis_runtime_adapter.hpp"

#include <atomic>
#include <mutex>
#include <utility>

#if defined(CAM_ENABLE_EIS)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

#include "adapters/vpi_vic/vpi_vic_warp_backend.hpp"
#include "cam_core/adapters/nvbuf_preview_ring.hpp"
#include "cam_core/thread_affinity.hpp"
#include "domain/eis/eis_filter.hpp"
#include "domain/eis/math_so3.hpp"
#include "domain/eis/rolling_shutter.hpp"
#include "ports/motion_source.hpp"

namespace cam::sdk {
namespace {

// Explicit test/QA loop-replaying CSV gyro adapter (never wired by default in production).
class ReplayGyroMotionSource final : public dvc::IMotionSource {
public:
    bool LoadFromCsv(const std::string& path) {
        samples_.clear();
        first_ns_ = 0;
        last_ns_ = 0;
        period_ns_ = 0;

        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            return false;
        }

        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            if (line[0] == '#' || line.rfind("timestamp", 0) == 0) continue;

            std::replace(line.begin(), line.end(), ',', ' ');
            std::istringstream iss(line);
            int64_t ts_ns = 0;
            double gx = 0.0;
            double gy = 0.0;
            double gz = 0.0;
            if (!(iss >> ts_ns >> gx >> gy >> gz)) {
                continue;
            }
            if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz)) {
                continue;
            }
            if (!samples_.empty() && ts_ns <= samples_.back().timestamp_ns) {
                continue;
            }
            dvc::ImuSample s{};
            s.timestamp_ns = ts_ns;
            s.gyro_rad_s = {gx, gy, gz};
            samples_.push_back(s);
        }

        if (samples_.size() < 2U) {
            samples_.clear();
            return false;
        }
        first_ns_ = samples_.front().timestamp_ns;
        last_ns_ = samples_.back().timestamp_ns;
        const int64_t dt_tail =
            samples_[samples_.size() - 1U].timestamp_ns -
            samples_[samples_.size() - 2U].timestamp_ns;
        period_ns_ = (last_ns_ - first_ns_) + (dt_tail > 0 ? dt_tail : 1000000LL);
        return period_ns_ > 0;
    }

    bool IsLoaded() const noexcept { return samples_.size() >= 2U && period_ns_ > 0; }
    size_t SampleCount() const noexcept { return samples_.size(); }

    dvc::Result GetTimeBounds(int64_t& out_first_ns, int64_t& out_last_ns) const override {
        if (!IsLoaded()) {
            return dvc::Result::kErrNotInitialized;
        }
        out_first_ns = first_ns_;
        out_last_ns = last_ns_;
        return dvc::Result::kOk;
    }

    dvc::Result GetSamplesInRange(int64_t start_ns,
                                  int64_t end_ns,
                                  std::vector<dvc::ImuSample>& out_samples) const override {
        out_samples.clear();
        if (!IsLoaded()) {
            return dvc::Result::kErrNotInitialized;
        }
        if (end_ns < start_ns) {
            return dvc::Result::kErrInvalidArg;
        }

        auto floor_mod = [](int64_t a, int64_t m) -> int64_t {
            int64_t r = a % m;
            return (r < 0) ? (r + m) : r;
        };

        const int64_t span_ns = end_ns - start_ns;
        const int64_t rel_start = floor_mod(start_ns - first_ns_, period_ns_);
        int64_t cycle_base = start_ns - rel_start;

        const int64_t target_rel = first_ns_ + rel_start;
        auto it = std::lower_bound(
            samples_.begin(), samples_.end(), target_rel,
            [](const dvc::ImuSample& s, int64_t t) { return s.timestamp_ns < t; });
        size_t idx = (it == samples_.begin())
                         ? 0U
                         : static_cast<size_t>((it - samples_.begin()) - 1);

        int64_t last_emitted_ns = INT64_MIN;
        constexpr size_t kMaxWindowSamples = 2048U;
        while (out_samples.size() < kMaxWindowSamples) {
            const dvc::ImuSample& src = samples_[idx];
            const int64_t mapped_ns = cycle_base + (src.timestamp_ns - first_ns_);
            if (mapped_ns > last_emitted_ns) {
                dvc::ImuSample s = src;
                s.timestamp_ns = mapped_ns;
                out_samples.push_back(s);
                last_emitted_ns = mapped_ns;
            }
            if (mapped_ns > start_ns + span_ns && out_samples.size() >= 2U) {
                break;
            }
            ++idx;
            if (idx >= samples_.size()) {
                idx = 0U;
                cycle_base += period_ns_;
            }
        }

        return out_samples.size() >= 2U ? dvc::Result::kOk : dvc::Result::kErrOutOfRange;
    }

private:
    std::vector<dvc::ImuSample> samples_;
    int64_t first_ns_{0};
    int64_t last_ns_{0};
    int64_t period_ns_{0};
};

// Default 60fps IMX219-like rolling-shutter readout duration (~16.67ms)
constexpr uint64_t kDefaultReadoutTimeNs = 16666667ULL;
constexpr uint32_t kDefaultGridCols = 17U;
constexpr uint32_t kDefaultGridRows = 11U;
constexpr uint32_t kDefaultInterval = 32U;
constexpr size_t kEisDstRingSlots = 2U;

uint32_t ComputeAlignedWarpInterval(uint32_t image_dim, uint32_t grid_count, uint32_t fallback) noexcept {
    if (grid_count < 2U || image_dim < 2U) {
        return fallback;
    }
    const uint32_t raw_step = static_cast<uint32_t>(
        std::lround(static_cast<double>(image_dim - 1U) / static_cast<double>(grid_count - 1U)));
    uint32_t aligned = fallback;
    if (dvc::FAILED(dvc::vpi_vic::AlignPowerOfTwoInterval(raw_step == 0U ? 1U : raw_step, aligned))) {
        return fallback;
    }
    return aligned;
}

dvc::CameraIntrinsics MakeDefaultIntrinsics(uint32_t width, uint32_t height) noexcept {
    dvc::CameraIntrinsics k{};
    k.width = width;
    k.height = height;
    k.fx = static_cast<double>(width) * 0.72;
    k.fy = static_cast<double>(width) * 0.72;
    k.cx = static_cast<double>(width) * 0.5;
    k.cy = static_cast<double>(height) * 0.5;
    k.dist_model = dvc::DistortionModel::kPinhole;
    return k;
}

struct ReplayWarpScratch {
    std::vector<cam::domain::GyroSample> shared_window;
    std::vector<dvc::ImuSample> imu_window;
    std::vector<dvc::AttitudeSample> raw_att;
    std::vector<dvc::AttitudeSample> stab_att;
};

bool ComputeWarpGridFromSharedGyro(const std::shared_ptr<cam::domain::SharedGyroRingService>& shared_gyro,
                                   uint32_t width,
                                   uint32_t height,
                                   uint64_t frame_seq,
                                   int64_t tsc_sof_ns,
                                   float zoom_factor,
                                   ReplayWarpScratch& scratch,
                                   dvc::WarpGrid& out_grid,
                                   dvc::EisControlParams& out_params,
                                   double& out_cutoff_hz,
                                   int64_t& out_rs_ref_ns) {
    if (!shared_gyro || width < 2U || height < 2U) {
        return false;
    }

    // CENTER Rolling Shutter anchor (verified 59-seq baseline default)
    const int64_t t_ref_ns = dvc::eis::ComputeRsReferenceTimestampNs(
        tsc_sof_ns, kDefaultReadoutTimeNs, dvc::eis::kBaselineRsAnchor);
    out_rs_ref_ns = t_ref_ns;

    constexpr int64_t kHalfWindowNs = 40000000LL;  // +-40ms
    const int64_t win_start = t_ref_ns - kHalfWindowNs;
    const int64_t win_end = t_ref_ns + static_cast<int64_t>(kDefaultReadoutTimeNs) + kHalfWindowNs;

    scratch.shared_window.clear();
    if (!shared_gyro->GetSamplesInRange(win_start, win_end, scratch.shared_window) ||
        scratch.shared_window.size() < 2U) {
        return false;
    }

    scratch.imu_window.clear();
    scratch.imu_window.reserve(scratch.shared_window.size());
    double peak_rate = 0.0;
    for (const auto& gs : scratch.shared_window) {
        dvc::ImuSample s{};
        s.timestamp_ns = gs.timestamp_ns;
        s.gyro_rad_s = {gs.gx, gs.gy, gs.gz};
        peak_rate = std::max(peak_rate, dvc::eis::VecNorm(s.gyro_rad_s));
        scratch.imu_window.push_back(s);
    }

    const double cutoff_hz = dvc::eis::SelectSceneCutoffHz(
        peak_rate,
        dvc::eis::kBaselineSceneRateThresholdRadS,
        dvc::eis::kBaselineLowDynamicCutoffHz,
        dvc::eis::kBaselineHighDynamicCutoffHz);
    out_cutoff_hz = cutoff_hz;

    scratch.raw_att.clear();
    const dvc::ImuCameraExtrinsics ext{};
    if (dvc::FAILED(dvc::eis::IntegrateGyroTrapezoid(
            scratch.imu_window, ext, dvc::Quat{1.0, 0.0, 0.0, 0.0}, scratch.raw_att))) {
        return false;
    }

    out_params = dvc::EisControlParams{};
    out_params.zoom_factor = std::max(dvc::eis::kBaselineZoomFactor, static_cast<double>(zoom_factor));
    out_params.blend_alpha = 1.0;
    out_params.wide_cutoff_hz = cutoff_hz;
    out_params.tele_cutoff_hz = cutoff_hz;
    out_params.min_crop_ratio = dvc::kDefaultMinCropRatio;

    scratch.stab_att.clear();
    if (dvc::FAILED(dvc::eis::FilterAttitudeZoomAware(scratch.raw_att, out_params, scratch.stab_att))) {
        return false;
    }

    dvc::FrameMeta frame{};
    frame.frame_id = frame_seq;
    frame.timestamp_ns = t_ref_ns;
    frame.readout_time_ns = kDefaultReadoutTimeNs;
    frame.readout_direction = 0U;
    frame.width = width;
    frame.height = height;

    const dvc::CameraIntrinsics intrinsics = MakeDefaultIntrinsics(width, height);
    const dvc::Result grc = dvc::eis::GenerateInverseWarpGrid(
        frame, intrinsics, scratch.raw_att, scratch.stab_att, out_params,
        kDefaultGridCols, kDefaultGridRows, out_grid);
    return dvc::SUCCEEDED(grc);
}

class CamSdkEisNode final : public cam::core::ICamNode {
public:
    CamSdkEisNode(uint64_t request_id,
                  std::function<bool(uint64_t, dvc::WarpGrid&, double&, int64_t&)> compute_fn)
        : request_id_(request_id), compute_fn_(std::move(compute_fn)) {}

    const char* Name() const noexcept override { return "EisNode"; }
    cam::core::NodePriority Priority() const noexcept override {
        return cam::core::NodePriority::CRITICAL;
    }
    bool IsDetached() const noexcept override { return true; }

    CamResult Execute(cam::core::NodeExecContext& ctx) override {
        dvc::WarpGrid grid{};
        double cutoff_hz = 0.0;
        int64_t rs_ref_ns = 0;
        if (!compute_fn_ || !compute_fn_(request_id_, grid, cutoff_hz, rs_ref_ns)) {
            return CAM_RESULT_SCENE_NOT_MATCHED;
        }
        if (ctx.req_props) {
            ctx.req_props->Publish(cam::core::PropertyId::kPropEisWarpMatrix, grid);
        }
        if (ctx.sticky_props) {
            ctx.sticky_props->Publish(cam::core::PropertyId::kPropEisWarpMatrix, grid);
        }
        return CAM_RESULT_SUCCESS;
    }

private:
    uint64_t request_id_{0};
    std::function<bool(uint64_t, dvc::WarpGrid&, double&, int64_t&)> compute_fn_;
};

class CamSdkEisNoopNode final : public cam::core::ICamNode {
public:
    const char* Name() const noexcept override { return "EisNode"; }
    cam::core::NodePriority Priority() const noexcept override {
        return cam::core::NodePriority::CRITICAL;
    }
    bool IsDetached() const noexcept override { return true; }
    CamResult Execute(cam::core::NodeExecContext& /*ctx*/) override {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
};

}  // namespace

struct EisRuntimeAdapter::Impl {
    // Separate locks so DRQ EisNode never contends with CHI_PrevRender VPI warp submission.
    mutable std::mutex gyro_mtx;
    mutable std::mutex backend_mtx;
    std::atomic<bool> active{false};
    std::atomic<bool> backend_ready{false};
    std::atomic<bool> streams_prewarmed{false};
    std::atomic<bool> pipeline_prewarmed{false};
    std::atomic<bool> affinity_refreshed_post_submit{false};
    std::atomic<uint32_t> frame_width{1280U};
    std::atomic<uint32_t> frame_height{720U};
    std::atomic<size_t> prewarmed_dst_slots{0U};

    // Shared gyro service owned by DualCameraService (fallback local instance only for unit tests).
    std::shared_ptr<cam::domain::SharedGyroRingService> shared_gyro{
        std::make_shared<cam::domain::SharedGyroRingService>()};
    // Optional explicit replay source (populated ONLY when EnableReplayGyroFromCsv() is called).
    std::shared_ptr<ReplayGyroMotionSource> replay_source;
    ReplayWarpScratch node_scratch;
    ReplayWarpScratch warp_scratch;

    std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend> backend;
    std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing> dst_ring;

    // Background async init/teardown worker (lazily spawned ONLY on first SetActive(true)).
    std::mutex worker_mtx;
    std::condition_variable worker_cv;
    std::thread worker_thread;
    bool worker_stop{false};
    bool init_requested{false};
    bool affinity_sweep_requested{false};
    uint64_t target_gen{0};
    std::deque<std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend>> retire_backends;
    std::deque<std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing>> retire_rings;

    std::atomic<uint64_t> create_count{0};
    std::atomic<uint64_t> destroy_count{0};
    std::atomic<uint64_t> processed_frames{0};
    std::atomic<uint64_t> node_exec_count{0};
    std::atomic<uint64_t> retired_payloads{0};
    std::atomic<uint64_t> retired_rotations{0};
    std::atomic<double> last_cutoff_hz{0.0};
    std::atomic<int64_t> last_rs_ref_ns{0};

    Impl() = default;
    ~Impl() { ShutdownWorkerAndDrain(); }

    void BindReplayProviderLocked(const std::shared_ptr<cam::domain::SharedGyroRingService>& target,
                                  const std::shared_ptr<ReplayGyroMotionSource>& src) {
        if (!target || !src || !src->IsLoaded()) {
            return;
        }
        target->SetExternalProvider(
            [src](int64_t start_ns, int64_t end_ns,
                  std::vector<cam::domain::GyroSample>& out) -> bool {
                out.clear();
                std::vector<dvc::ImuSample> tmp;
                if (dvc::FAILED(src->GetSamplesInRange(start_ns, end_ns, tmp)) || tmp.empty()) {
                    return false;
                }
                out.reserve(tmp.size());
                for (const auto& s : tmp) {
                    cam::domain::GyroSample gs{};
                    gs.timestamp_ns = s.timestamp_ns;
                    gs.gx = s.gyro_rad_s.x;
                    gs.gy = s.gyro_rad_s.y;
                    gs.gz = s.gyro_rad_s.z;
                    out.push_back(gs);
                }
                return true;
            },
            [src](int64_t& out_first_ns, int64_t& out_last_ns) -> bool {
                return dvc::SUCCEEDED(src->GetTimeBounds(out_first_ns, out_last_ns));
            });
    }

    void StartWorkerLocked() {
        if (!worker_thread.joinable()) {
            worker_stop = false;
            worker_thread = std::thread([this]() { WorkerLoop(); });
        }
    }

    void DestroyRetired(std::deque<std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend>>& backends,
                        std::deque<std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing>>& rings) {
        for (auto& b : backends) {
            if (b) {
                retired_payloads.fetch_add(b->total_payloads(), std::memory_order_relaxed);
                retired_rotations.fetch_add(b->total_rotations(), std::memory_order_relaxed);
                b.reset();
                destroy_count.fetch_add(1ULL, std::memory_order_release);
            }
        }
        backends.clear();
        for (auto& r : rings) {
            if (r) {
                r->Shutdown();
                r.reset();
            }
        }
        rings.clear();
    }

    void WorkerLoop() {
        // Strictly isolate EIS_Worker + EIS_VpiRot + all VPI internal "Work queue" threads
        // onto {0, 4, 5}, keeping Core 1 exclusive to CHI_PrevRender and Cores 2/3 exclusive
        // to CAM0/CAM1 KMD capture threads (zero priority escalation).
        constexpr int kEisCores[3] = {0, 4, 5};
        (void)cam::core::PinCurrentThreadToCores(kEisCores, 3U, "EIS_Worker");
        for (;;) {
            bool do_init = false;
            bool do_affinity_sweep = false;
            uint64_t init_gen = 0;
            std::deque<std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend>> dead_backends;
            std::deque<std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing>> dead_rings;
            {
                std::unique_lock<std::mutex> lk(worker_mtx);
                worker_cv.wait(lk, [this]() {
                    return worker_stop || init_requested || affinity_sweep_requested ||
                           !retire_backends.empty() || !retire_rings.empty();
                });
                if (!retire_backends.empty()) {
                    dead_backends.swap(retire_backends);
                }
                if (!retire_rings.empty()) {
                    dead_rings.swap(retire_rings);
                }
                if (!worker_stop && init_requested) {
                    do_init = true;
                    init_gen = target_gen;
                    init_requested = false;
                }
                if (!worker_stop && affinity_sweep_requested) {
                    do_affinity_sweep = true;
                    affinity_sweep_requested = false;
                }
                if (worker_stop && dead_backends.empty() && dead_rings.empty()) {
                    return;
                }
            }

            // 1. Always drain async teardown off the hot path first.
            DestroyRetired(dead_backends, dead_rings);

            // 1b. Async post-first-submit affinity sweep (never holds backend_mtx).
            if (do_affinity_sweep && !do_init) {
                (void)cam::core::EnforceProcessNonKmdAffinity();
            }

            // 2. Async cold-init of VPI VIC streams + 2-slot NvBufPreviewRing + full pipeline prewarm.
            if (do_init) {
                bool already_ready = false;
                {
                    std::lock_guard<std::mutex> blk(backend_mtx);
                    already_ready = (backend != nullptr && dst_ring != nullptr);
                }

                std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend> new_backend;
                std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing> new_ring;
                bool streams_ok = false;
                bool pipe_ok = false;
                size_t warmed_slots = 0U;

                if (!already_ready) {
                    const uint32_t w = frame_width.load(std::memory_order_acquire) & ~1U;
                    const uint32_t h = frame_height.load(std::memory_order_acquire) & ~1U;
                    auto init_still_valid = [this, init_gen]() {
                        std::lock_guard<std::mutex> wlk(worker_mtx);
                        return !worker_stop && target_gen == init_gen &&
                               active.load(std::memory_order_acquire);
                    };
                    // Stagger cold-init across separate 60fps frame windows (~18ms yield) so
                    // dlopen(libnvvpi), NvBufSurfaceCreate x2, vpiStreamCreate x2, and first
                    // VIC remap never burst-block live ReadFrame (zero UMD_DEADLINE_EXCEEDED).
                    constexpr auto kStaggerGap = std::chrono::milliseconds(18);

                    // Stage 1: Construct backend + lazy dlopen(libnvvpi.so.3) + prewarm streams
                    dvc::vpi_vic::VpiVicConfig cfg{};
                    cfg.default_interval = kDefaultInterval;
                    cfg.stream_rotate_interval = 512U;
                    cfg.allow_nv12_block_linear = true;
                    new_backend = std::make_unique<dvc::vpi_vic::VpiVicWarpBackend>(cfg);
                    create_count.fetch_add(1ULL, std::memory_order_release);
                    streams_ok = dvc::SUCCEEDED(new_backend->PrewarmStreams());

                    // Stage 2: Yield then allocate NvBufPreviewRing slot 0
                    cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot s0{};
                    cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot s1{};
                    bool got_s0 = false;
                    bool got_s1 = false;
                    if (streams_ok && init_still_valid()) {
                        std::this_thread::sleep_for(kStaggerGap);
                    }
                    if (streams_ok && init_still_valid()) {
                        new_ring = std::make_shared<cam::adapters::outbound::NvBufPreviewRing>(kEisDstRingSlots);
                        got_s0 = (w >= 2U && h >= 2U) && new_ring->Acquire(w, h, s0);
                        warmed_slots = got_s0 ? 1U : 0U;
                    }

                    // Stage 3: Yield then allocate NvBufPreviewRing slot 1
                    if (streams_ok && got_s0 && init_still_valid()) {
                        std::this_thread::sleep_for(kStaggerGap);
                    }
                    if (streams_ok && got_s0 && init_still_valid()) {
                        got_s1 = (w >= 2U && h >= 2U) && new_ring->Acquire(w, h, s1);
                        warmed_slots += got_s1 ? 1U : 0U;
                    }

                    // Stage 4: Yield then prewarm vpiImageCreateWrapper x2, WarpMap & first VIC pass
                    if (streams_ok && got_s0 && got_s1 && init_still_valid()) {
                        std::this_thread::sleep_for(kStaggerGap);
                    }
                    if (streams_ok && got_s0 && got_s1 && init_still_valid()) {
                        const uint32_t hi = ComputeAlignedWarpInterval(w, kDefaultGridCols, kDefaultInterval);
                        const uint32_t vi = ComputeAlignedWarpInterval(h, kDefaultGridRows, kDefaultInterval);
                        pipe_ok = dvc::SUCCEEDED(new_backend->PrewarmPipeline(
                            s0.dmabuf_fd, s1.dmabuf_fd, w, h, hi, vi));
                    }
                    // Release pre-allocated slots back to idle pool (DMA-BUFs stay warm).
                    s1 = {};
                    s0 = {};
                } else {
                    streams_ok = streams_prewarmed.load(std::memory_order_acquire);
                    pipe_ok = pipeline_prewarmed.load(std::memory_order_acquire);
                    warmed_slots = prewarmed_dst_slots.load(std::memory_order_acquire);
                }

                bool still_valid = false;
                {
                    std::lock_guard<std::mutex> wlk(worker_mtx);
                    still_valid = (!worker_stop && target_gen == init_gen &&
                                   active.load(std::memory_order_acquire));
                }

                bool became_ready = false;
                if (still_valid) {
                    {
                        std::lock_guard<std::mutex> blk(backend_mtx);
                        if (!backend && new_backend) {
                            backend = std::move(new_backend);
                        }
                        if (!dst_ring && new_ring) {
                            dst_ring = std::move(new_ring);
                        }
                        affinity_refreshed_post_submit.store(false, std::memory_order_release);
                        streams_prewarmed.store(streams_ok, std::memory_order_release);
                        pipeline_prewarmed.store(pipe_ok, std::memory_order_release);
                        prewarmed_dst_slots.store(warmed_slots, std::memory_order_release);
                        became_ready = (backend != nullptr && dst_ring != nullptr && streams_ok);
                        backend_ready.store(became_ready, std::memory_order_release);
                    }
                    // Sweep newly created VPI internal threads AFTER releasing backend_mtx
                    // so CHI_PrevRender's first warped frame is never blocked on /proc scan.
                    if (became_ready) {
                        (void)cam::core::EnforceProcessNonKmdAffinity();
                    }
                }

                // If superseded by SetActive(false), clean up right here on the worker thread.
                if (new_backend) {
                    retired_payloads.fetch_add(new_backend->total_payloads(), std::memory_order_relaxed);
                    retired_rotations.fetch_add(new_backend->total_rotations(), std::memory_order_relaxed);
                    new_backend.reset();
                    destroy_count.fetch_add(1ULL, std::memory_order_release);
                }
                if (new_ring) {
                    new_ring->Shutdown();
                    new_ring.reset();
                }
            }
        }
    }

    void ShutdownWorkerAndDrain() noexcept {
        active.store(false, std::memory_order_release);
        backend_ready.store(false, std::memory_order_release);
        streams_prewarmed.store(false, std::memory_order_release);
        pipeline_prewarmed.store(false, std::memory_order_release);
        prewarmed_dst_slots.store(0U, std::memory_order_release);

        std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend> cur_backend;
        std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing> cur_ring;
        {
            std::lock_guard<std::mutex> blk(backend_mtx);
            cur_backend = std::move(backend);
            cur_ring = std::move(dst_ring);
        }
        {
            std::lock_guard<std::mutex> wlk(worker_mtx);
            ++target_gen;
            init_requested = false;
            affinity_sweep_requested = false;
            worker_stop = true;
            if (cur_backend) retire_backends.push_back(std::move(cur_backend));
            if (cur_ring) retire_rings.push_back(std::move(cur_ring));
        }
        worker_cv.notify_all();
        if (worker_thread.joinable()) {
            worker_thread.join();
        }
        std::deque<std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend>> dead_backends;
        std::deque<std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing>> dead_rings;
        {
            std::lock_guard<std::mutex> wlk(worker_mtx);
            dead_backends.swap(retire_backends);
            dead_rings.swap(retire_rings);
        }
        DestroyRetired(dead_backends, dead_rings);
    }
};

EisRuntimeAdapter::EisRuntimeAdapter() : impl_(std::make_unique<Impl>()) {}
EisRuntimeAdapter::~EisRuntimeAdapter() = default;

bool EisRuntimeAdapter::IsCompiledWithEis() noexcept {
    return true;
}

void EisRuntimeAdapter::SetSharedGyroService(
    std::shared_ptr<cam::domain::SharedGyroRingService> gyro_svc) {
    std::lock_guard<std::mutex> lk(impl_->gyro_mtx);
    impl_->shared_gyro = gyro_svc ? std::move(gyro_svc)
                                  : std::make_shared<cam::domain::SharedGyroRingService>();
    if (impl_->replay_source && impl_->replay_source->IsLoaded()) {
        impl_->BindReplayProviderLocked(impl_->shared_gyro, impl_->replay_source);
    }
}

bool EisRuntimeAdapter::EnableReplayGyroFromCsv(const std::string& csv_path) {
    if (csv_path.empty()) {
        return false;
    }
    auto src = std::make_shared<ReplayGyroMotionSource>();
    if (!src->LoadFromCsv(csv_path)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->gyro_mtx);
    impl_->replay_source = src;
    impl_->BindReplayProviderLocked(impl_->shared_gyro, impl_->replay_source);
    return true;
}

void EisRuntimeAdapter::SetFrameGeometry(uint32_t width, uint32_t height) noexcept {
    if (width >= 2U && height >= 2U) {
        impl_->frame_width.store(width & ~1U, std::memory_order_release);
        impl_->frame_height.store(height & ~1U, std::memory_order_release);
    }
}

void EisRuntimeAdapter::SetActive(bool active) {
    if (active) {
        impl_->active.store(true, std::memory_order_release);
        if (impl_->backend_ready.load(std::memory_order_acquire)) {
            return;
        }
        {
            std::lock_guard<std::mutex> wlk(impl_->worker_mtx);
            ++impl_->target_gen;
            impl_->init_requested = true;
            impl_->StartWorkerLocked();
        }
        impl_->worker_cv.notify_one();
    } else {
        impl_->active.store(false, std::memory_order_release);
        impl_->backend_ready.store(false, std::memory_order_release);
        impl_->streams_prewarmed.store(false, std::memory_order_release);
        impl_->pipeline_prewarmed.store(false, std::memory_order_release);
        impl_->prewarmed_dst_slots.store(0U, std::memory_order_release);

        std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend> retiring_backend;
        std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing> retiring_ring;
        {
            std::lock_guard<std::mutex> blk(impl_->backend_mtx);
            retiring_backend = std::move(impl_->backend);
            retiring_ring = std::move(impl_->dst_ring);
        }
        if (retiring_backend || retiring_ring || impl_->worker_thread.joinable()) {
            constexpr size_t kMaxRetireQueueDepth = 4U;
            std::deque<std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend>> overflow_backends;
            std::deque<std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing>> overflow_rings;
            {
                std::lock_guard<std::mutex> wlk(impl_->worker_mtx);
                ++impl_->target_gen;
                impl_->init_requested = false;
                if (retiring_backend) {
                    impl_->retire_backends.push_back(std::move(retiring_backend));
                    while (impl_->retire_backends.size() > kMaxRetireQueueDepth) {
                        overflow_backends.push_back(std::move(impl_->retire_backends.front()));
                        impl_->retire_backends.pop_front();
                    }
                }
                if (retiring_ring) {
                    impl_->retire_rings.push_back(std::move(retiring_ring));
                    while (impl_->retire_rings.size() > kMaxRetireQueueDepth) {
                        overflow_rings.push_back(std::move(impl_->retire_rings.front()));
                        impl_->retire_rings.pop_front();
                    }
                }
                if (impl_->worker_thread.joinable()) {
                    impl_->worker_cv.notify_one();
                } else {
                    overflow_backends.swap(impl_->retire_backends);
                    overflow_rings.swap(impl_->retire_rings);
                }
            }
            if (!overflow_backends.empty() || !overflow_rings.empty()) {
                impl_->DestroyRetired(overflow_backends, overflow_rings);
            }
        }
    }
}

bool EisRuntimeAdapter::IsActive() const noexcept {
    return impl_->active.load(std::memory_order_acquire);
}

std::shared_ptr<cam::core::ICamNode> EisRuntimeAdapter::CreateTopologyNode(
    const cam::core::NodeBuildContext& bc) {
    // Always return a valid ICamNode (noop pass-through when warming up or disabled)
    // so DRQ NodeFactory never logs "missing type EisNode" during 0->1 async transitions.
    if (!IsActive() || !impl_->backend_ready.load(std::memory_order_acquire)) {
        return std::make_shared<CamSdkEisNoopNode>();
    }
    return std::make_shared<CamSdkEisNode>(
        bc.request_id,
        [this](uint64_t req_id, dvc::WarpGrid& out_grid, double& out_cutoff, int64_t& out_ref_ns) {
            if (!impl_->active.load(std::memory_order_acquire)) {
                return false;
            }
            // Only acquires gyro_mtx (never contends with CHI_PrevRender backend_mtx!)
            std::lock_guard<std::mutex> glk(impl_->gyro_mtx);
            if (!impl_->shared_gyro || !impl_->shared_gyro->HasDataSource()) {
                return false;
            }
            dvc::EisControlParams params{};
            const int64_t synthetic_ts =
                static_cast<int64_t>(req_id) * static_cast<int64_t>(kDefaultReadoutTimeNs);
            const uint32_t w = impl_->frame_width.load(std::memory_order_acquire);
            const uint32_t h = impl_->frame_height.load(std::memory_order_acquire);
            const bool ok = ComputeWarpGridFromSharedGyro(
                impl_->shared_gyro, w, h, req_id, synthetic_ts, 1.0f,
                impl_->node_scratch, out_grid, params, out_cutoff, out_ref_ns);
            if (ok) {
                impl_->node_exec_count.fetch_add(1ULL, std::memory_order_relaxed);
                impl_->last_cutoff_hz.store(out_cutoff, std::memory_order_relaxed);
                impl_->last_rs_ref_ns.store(out_ref_ns, std::memory_order_relaxed);
            }
            return ok;
        });
}

bool EisRuntimeAdapter::ApplyWarpIfEnabled(int32_t src_dmabuf_fd,
                                           uint32_t width,
                                           uint32_t height,
                                           uint64_t frame_seq,
                                           int64_t tsc_sof_ns,
                                           float zoom_factor,
                                           EisWarpedSlot& out_slot) {
    out_slot = EisWarpedSlot{};
    // Lock-free fast bypass while inactive or during async cold init (zero drops, zero stall).
    if (!impl_->active.load(std::memory_order_acquire) ||
        !impl_->backend_ready.load(std::memory_order_acquire) ||
        src_dmabuf_fd < 0 || width < 2U || height < 2U ||
        ((width & 1U) != 0U) || ((height & 1U) != 0U)) {
        return false;
    }

    dvc::WarpGrid grid{};
    dvc::EisControlParams params{};
    double cutoff_hz = 0.0;
    int64_t rs_ref_ns = 0;
    {
        std::lock_guard<std::mutex> glk(impl_->gyro_mtx);
        if (!impl_->shared_gyro || !impl_->shared_gyro->HasDataSource()) {
            return false;
        }
        if (!ComputeWarpGridFromSharedGyro(
                impl_->shared_gyro, width, height, frame_seq, tsc_sof_ns, zoom_factor,
                impl_->warp_scratch, grid, params, cutoff_hz, rs_ref_ns)) {
            return false;
        }
    }

    std::lock_guard<std::mutex> blk(impl_->backend_mtx);
    if (!impl_->active.load(std::memory_order_acquire) || !impl_->backend || !impl_->dst_ring) {
        return false;
    }

    cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot dst{};
    if (!impl_->dst_ring->Acquire(width, height, dst)) {
        return false;
    }

    dvc::FrameMeta src_meta{};
    src_meta.frame_id = frame_seq;
    src_meta.timestamp_ns = rs_ref_ns;
    src_meta.readout_time_ns = kDefaultReadoutTimeNs;
    src_meta.width = width;
    src_meta.height = height;
    src_meta.dmabuf_fd = src_dmabuf_fd;

    dvc::FrameMeta dst_meta = src_meta;
    dst_meta.dmabuf_fd = dst.dmabuf_fd;

    const dvc::Result rc = impl_->backend->SubmitInverseWarp(src_meta, dst_meta, grid, params);
    if (dvc::FAILED(rc)) {
        return false;
    }

    // VPI 3.2.4 may spawn internal VIC "Work queue" threads on first submit; offload the
    // /proc affinity sweep to EIS_Worker so CHI_PrevRender never stalls on first frame.
    if (!impl_->affinity_refreshed_post_submit.exchange(true, std::memory_order_acq_rel)) {
        {
            std::lock_guard<std::mutex> wlk(impl_->worker_mtx);
            impl_->affinity_sweep_requested = true;
        }
        impl_->worker_cv.notify_one();
    }

    out_slot.dmabuf_fd = dst.dmabuf_fd;
    out_slot.width = dst.width;
    out_slot.height = dst.height;
    out_slot.y_stride = dst.y_stride;
    out_slot.uv_stride = dst.uv_stride;
    out_slot.y_plane = dst.y_plane;
    out_slot.uv_plane = dst.uv_plane;
    out_slot.owner = std::move(dst.owner);

    impl_->processed_frames.fetch_add(1ULL, std::memory_order_relaxed);
    impl_->last_cutoff_hz.store(cutoff_hz, std::memory_order_relaxed);
    impl_->last_rs_ref_ns.store(rs_ref_ns, std::memory_order_relaxed);
    return true;
}

EisRuntimeStats EisRuntimeAdapter::GetStats() const {
    EisRuntimeStats s{};
    s.compile_enabled = true;
    s.active = impl_->active.load(std::memory_order_acquire);
    s.backend_ready = impl_->backend_ready.load(std::memory_order_acquire);
    s.streams_prewarmed = impl_->streams_prewarmed.load(std::memory_order_acquire);
    s.pipeline_prewarmed = impl_->pipeline_prewarmed.load(std::memory_order_acquire);
    s.prewarmed_dst_slots = impl_->prewarmed_dst_slots.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> glk(impl_->gyro_mtx);
        if (impl_->replay_source && impl_->replay_source->IsLoaded()) {
            s.gyro_loaded = true;
            s.gyro_sample_count = impl_->replay_source->SampleCount();
        } else if (impl_->shared_gyro) {
            s.gyro_loaded = impl_->shared_gyro->HasDataSource();
            s.gyro_sample_count = impl_->shared_gyro->Size();
        }
    }
    {
        std::lock_guard<std::mutex> blk(impl_->backend_mtx);
        s.backend_constructed = (impl_->backend != nullptr);
        s.backend_total_payloads =
            impl_->retired_payloads.load(std::memory_order_relaxed) +
            (impl_->backend ? impl_->backend->total_payloads() : 0ULL);
        s.backend_total_rotations =
            impl_->retired_rotations.load(std::memory_order_relaxed) +
            (impl_->backend ? impl_->backend->total_rotations() : 0ULL);
        s.dst_ring_allocated = impl_->dst_ring ? impl_->dst_ring->AllocatedCount() : 0U;
        s.dst_ring_idle = impl_->dst_ring ? impl_->dst_ring->IdleCount() : 0U;
    }
    s.create_count = impl_->create_count.load(std::memory_order_acquire);
    s.destroy_count = impl_->destroy_count.load(std::memory_order_acquire);
    s.processed_frames = impl_->processed_frames.load(std::memory_order_relaxed);
    s.node_exec_count = impl_->node_exec_count.load(std::memory_order_relaxed);
    s.last_cutoff_hz = impl_->last_cutoff_hz.load(std::memory_order_relaxed);
    s.last_rs_ref_ns = impl_->last_rs_ref_ns.load(std::memory_order_relaxed);
    return s;
}

}  // namespace cam::sdk

#else  // !defined(CAM_ENABLE_EIS)

namespace cam::sdk {

struct EisRuntimeAdapter::Impl {
    std::atomic<bool> active{false};
    std::shared_ptr<cam::domain::SharedGyroRingService> shared_gyro;
};

EisRuntimeAdapter::EisRuntimeAdapter() : impl_(std::make_unique<Impl>()) {}
EisRuntimeAdapter::~EisRuntimeAdapter() = default;

bool EisRuntimeAdapter::IsCompiledWithEis() noexcept {
    return false;
}

void EisRuntimeAdapter::SetSharedGyroService(
    std::shared_ptr<cam::domain::SharedGyroRingService> gyro_svc) {
    impl_->shared_gyro = std::move(gyro_svc);
}

bool EisRuntimeAdapter::EnableReplayGyroFromCsv(const std::string& /*csv_path*/) {
    return false;
}

void EisRuntimeAdapter::SetFrameGeometry(uint32_t /*width*/, uint32_t /*height*/) noexcept {}

void EisRuntimeAdapter::SetActive(bool active) {
    impl_->active.store(active, std::memory_order_release);
}

bool EisRuntimeAdapter::IsActive() const noexcept {
    return impl_->active.load(std::memory_order_acquire);
}

std::shared_ptr<cam::core::ICamNode> EisRuntimeAdapter::CreateTopologyNode(
    const cam::core::NodeBuildContext& /*bc*/) {
    return nullptr;
}

bool EisRuntimeAdapter::ApplyWarpIfEnabled(int32_t /*src_dmabuf_fd*/,
                                           uint32_t /*width*/,
                                           uint32_t /*height*/,
                                           uint64_t /*frame_seq*/,
                                           int64_t /*tsc_sof_ns*/,
                                           float /*zoom_factor*/,
                                           EisWarpedSlot& out_slot) {
    out_slot = EisWarpedSlot{};
    return false;
}

EisRuntimeStats EisRuntimeAdapter::GetStats() const {
    EisRuntimeStats s{};
    s.compile_enabled = false;
    s.active = impl_->active.load(std::memory_order_acquire);
    return s;
}

}  // namespace cam::sdk

#endif  // defined(CAM_ENABLE_EIS)
