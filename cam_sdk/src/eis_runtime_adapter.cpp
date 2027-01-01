#include "eis_runtime_adapter.hpp"

#include <atomic>
#include <mutex>
#include <utility>

#if defined(CAM_ENABLE_EIS)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

#include "adapters/vpi_vic/vpi_vic_warp_backend.hpp"
#include "cam_core/adapters/nvbuf_preview_ring.hpp"
#include "domain/eis/eis_filter.hpp"
#include "domain/eis/math_so3.hpp"
#include "domain/eis/rolling_shutter.hpp"
#include "ports/motion_source.hpp"

namespace cam::sdk {
namespace {

// Minimal loop-replaying CSV gyro source implementing dvc::IMotionSource.
// Expected format: header line "timestamp_ns,gx,gy,gz" followed by monotonic rows.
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

        // Map arbitrary monotonic timestamps into [first_ns_, first_ns_ + period_ns_)
        // and emit a strictly monotonic looped window covering [start_ns, end_ns].
        auto floor_mod = [](int64_t a, int64_t m) -> int64_t {
            int64_t r = a % m;
            return (r < 0) ? (r + m) : r;
        };

        const int64_t span_ns = end_ns - start_ns;
        const int64_t rel_start = floor_mod(start_ns - first_ns_, period_ns_);
        int64_t cycle_base = start_ns - rel_start;

        // Start from one sample before rel_start so linear interpolation is always interior.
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
constexpr size_t kEisDstRingSlots = 2U;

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

bool ComputeReplayWarpGrid(const ReplayGyroMotionSource& gyro,
                           uint32_t width,
                           uint32_t height,
                           uint64_t frame_seq,
                           int64_t tsc_sof_ns,
                           float zoom_factor,
                           dvc::WarpGrid& out_grid,
                           dvc::EisControlParams& out_params,
                           double& out_cutoff_hz,
                           int64_t& out_rs_ref_ns) {
    if (!gyro.IsLoaded() || width < 2U || height < 2U) {
        return false;
    }

    // CENTER Rolling Shutter anchor (verified 59-seq baseline default)
    const int64_t t_ref_ns = dvc::eis::ComputeRsReferenceTimestampNs(
        tsc_sof_ns, kDefaultReadoutTimeNs, dvc::eis::kBaselineRsAnchor);
    out_rs_ref_ns = t_ref_ns;

    // Fetch a short window around the frame for causal/zero-phase attitude smoothing.
    constexpr int64_t kHalfWindowNs = 40000000LL;  // +-40ms
    const int64_t win_start = t_ref_ns - kHalfWindowNs;
    const int64_t win_end = t_ref_ns + static_cast<int64_t>(kDefaultReadoutTimeNs) + kHalfWindowNs;

    std::vector<dvc::ImuSample> imu_window;
    if (dvc::FAILED(gyro.GetSamplesInRange(win_start, win_end, imu_window)) ||
        imu_window.size() < 2U) {
        return false;
    }

    // Measure peak/mean angular rate for 0.51 rad/s two-tier SceneState cutoff (1.5Hz / 2.0Hz)
    double peak_rate = 0.0;
    for (const auto& s : imu_window) {
        peak_rate = std::max(peak_rate, dvc::eis::VecNorm(s.gyro_rad_s));
    }
    const double cutoff_hz = dvc::eis::SelectSceneCutoffHz(
        peak_rate,
        dvc::eis::kBaselineSceneRateThresholdRadS,
        dvc::eis::kBaselineLowDynamicCutoffHz,
        dvc::eis::kBaselineHighDynamicCutoffHz);
    out_cutoff_hz = cutoff_hz;

    std::vector<dvc::AttitudeSample> raw_att;
    const dvc::ImuCameraExtrinsics ext{};
    if (dvc::FAILED(dvc::eis::IntegrateGyroTrapezoid(
            imu_window, ext, dvc::Quat{1.0, 0.0, 0.0, 0.0}, raw_att))) {
        return false;
    }

    out_params = dvc::EisControlParams{};
    out_params.zoom_factor = std::max(dvc::eis::kBaselineZoomFactor, static_cast<double>(zoom_factor));
    out_params.blend_alpha = 1.0;
    out_params.wide_cutoff_hz = cutoff_hz;
    out_params.tele_cutoff_hz = cutoff_hz;
    out_params.min_crop_ratio = dvc::kDefaultMinCropRatio;

    std::vector<dvc::AttitudeSample> stab_att;
    if (dvc::FAILED(dvc::eis::FilterAttitudeZoomAware(raw_att, out_params, stab_att))) {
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
        frame, intrinsics, raw_att, stab_att, out_params,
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

}  // namespace

struct EisRuntimeAdapter::Impl {
    std::string gyro_csv_path;
    mutable std::mutex mtx;
    std::atomic<bool> active{false};

    ReplayGyroMotionSource gyro_source;
    bool gyro_load_attempted{false};

    // Strictly lazily created ONLY when active==true and a valid frame arrives.
    std::unique_ptr<dvc::vpi_vic::VpiVicWarpBackend> backend;
    std::shared_ptr<cam::adapters::outbound::NvBufPreviewRing> dst_ring;

    uint64_t create_count{0};
    uint64_t destroy_count{0};
    uint64_t processed_frames{0};
    uint64_t node_exec_count{0};
    uint64_t last_payloads_before_destroy{0};
    uint64_t last_rotations_before_destroy{0};
    double last_cutoff_hz{0.0};
    int64_t last_rs_ref_ns{0};

    explicit Impl(std::string path) : gyro_csv_path(std::move(path)) {}

    ~Impl() { TearDownLocked(); }

    void EnsureGyroLoadedLocked() {
        if (gyro_load_attempted) return;
        gyro_load_attempted = true;
        (void)gyro_source.LoadFromCsv(gyro_csv_path);
    }

    void EnsureBackendLocked() {
        if (!backend) {
            dvc::vpi_vic::VpiVicConfig cfg{};
            cfg.default_interval = 32U;
            cfg.stream_rotate_interval = 512U;
            cfg.allow_nv12_block_linear = true;
            backend = std::make_unique<dvc::vpi_vic::VpiVicWarpBackend>(cfg);
            ++create_count;
        }
        if (!dst_ring) {
            dst_ring = std::make_shared<cam::adapters::outbound::NvBufPreviewRing>(kEisDstRingSlots);
        }
    }

    void TearDownLocked() {
        if (backend) {
            last_payloads_before_destroy += backend->total_payloads();
            last_rotations_before_destroy += backend->total_rotations();
            backend.reset();
            ++destroy_count;
        }
        if (dst_ring) {
            dst_ring->Shutdown();
            dst_ring.reset();
        }
    }
};

EisRuntimeAdapter::EisRuntimeAdapter(std::string gyro_csv_path)
    : impl_(std::make_unique<Impl>(std::move(gyro_csv_path))) {}

EisRuntimeAdapter::~EisRuntimeAdapter() = default;

bool EisRuntimeAdapter::IsCompiledWithEis() noexcept {
    return true;
}

void EisRuntimeAdapter::SetActive(bool active) {
    impl_->active.store(active, std::memory_order_release);
    if (!active) {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        impl_->TearDownLocked();
    }
}

bool EisRuntimeAdapter::IsActive() const noexcept {
    return impl_->active.load(std::memory_order_acquire);
}

std::shared_ptr<cam::core::ICamNode> EisRuntimeAdapter::CreateTopologyNode(
    const cam::core::NodeBuildContext& bc) {
    if (!IsActive()) {
        return nullptr;
    }
    return std::make_shared<CamSdkEisNode>(
        bc.request_id,
        [this](uint64_t req_id, dvc::WarpGrid& out_grid, double& out_cutoff, int64_t& out_ref_ns) {
            std::lock_guard<std::mutex> lk(impl_->mtx);
            if (!impl_->active.load(std::memory_order_acquire)) {
                return false;
            }
            impl_->EnsureGyroLoadedLocked();
            dvc::EisControlParams params{};
            const int64_t synthetic_ts = static_cast<int64_t>(req_id) * static_cast<int64_t>(kDefaultReadoutTimeNs);
            const bool ok = ComputeReplayWarpGrid(
                impl_->gyro_source, 1280U, 720U, req_id, synthetic_ts, 1.0f,
                out_grid, params, out_cutoff, out_ref_ns);
            if (ok) {
                ++impl_->node_exec_count;
                impl_->last_cutoff_hz = out_cutoff;
                impl_->last_rs_ref_ns = out_ref_ns;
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
    if (!IsActive() || src_dmabuf_fd < 0 || width < 2U || height < 2U ||
        ((width & 1U) != 0U) || ((height & 1U) != 0U)) {
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mtx);
    if (!impl_->active.load(std::memory_order_acquire)) {
        return false;
    }

    impl_->EnsureGyroLoadedLocked();
    if (!impl_->gyro_source.IsLoaded()) {
        return false;
    }

    dvc::WarpGrid grid{};
    dvc::EisControlParams params{};
    double cutoff_hz = 0.0;
    int64_t rs_ref_ns = 0;
    if (!ComputeReplayWarpGrid(
            impl_->gyro_source, width, height, frame_seq, tsc_sof_ns, zoom_factor,
            grid, params, cutoff_hz, rs_ref_ns)) {
        return false;
    }

    impl_->EnsureBackendLocked();
    if (!impl_->backend || !impl_->dst_ring) {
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

    out_slot.dmabuf_fd = dst.dmabuf_fd;
    out_slot.width = dst.width;
    out_slot.height = dst.height;
    out_slot.y_stride = dst.y_stride;
    out_slot.uv_stride = dst.uv_stride;
    out_slot.y_plane = dst.y_plane;
    out_slot.uv_plane = dst.uv_plane;
    out_slot.owner = std::move(dst.owner);

    ++impl_->processed_frames;
    impl_->last_cutoff_hz = cutoff_hz;
    impl_->last_rs_ref_ns = rs_ref_ns;
    return true;
}

EisRuntimeStats EisRuntimeAdapter::GetStats() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    EisRuntimeStats s{};
    s.compile_enabled = true;
    s.active = impl_->active.load(std::memory_order_acquire);
    s.backend_constructed = (impl_->backend != nullptr);
    s.gyro_loaded = impl_->gyro_source.IsLoaded();
    s.gyro_sample_count = impl_->gyro_source.SampleCount();
    s.create_count = impl_->create_count;
    s.destroy_count = impl_->destroy_count;
    s.processed_frames = impl_->processed_frames;
    s.node_exec_count = impl_->node_exec_count;
    s.backend_total_payloads =
        impl_->last_payloads_before_destroy + (impl_->backend ? impl_->backend->total_payloads() : 0ULL);
    s.backend_total_rotations =
        impl_->last_rotations_before_destroy + (impl_->backend ? impl_->backend->total_rotations() : 0ULL);
    s.last_cutoff_hz = impl_->last_cutoff_hz;
    s.last_rs_ref_ns = impl_->last_rs_ref_ns;
    s.dst_ring_allocated = impl_->dst_ring ? impl_->dst_ring->AllocatedCount() : 0U;
    s.dst_ring_idle = impl_->dst_ring ? impl_->dst_ring->IdleCount() : 0U;
    return s;
}

}  // namespace cam::sdk

#else  // !defined(CAM_ENABLE_EIS)

namespace cam::sdk {

struct EisRuntimeAdapter::Impl {
    std::atomic<bool> active{false};
};

EisRuntimeAdapter::EisRuntimeAdapter(std::string /*gyro_csv_path*/)
    : impl_(std::make_unique<Impl>()) {}

EisRuntimeAdapter::~EisRuntimeAdapter() = default;

bool EisRuntimeAdapter::IsCompiledWithEis() noexcept {
    return false;
}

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
