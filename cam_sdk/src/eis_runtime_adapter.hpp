#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "cam_core/cam_node.hpp"

namespace cam::sdk {

struct EisWarpedSlot {
    int32_t dmabuf_fd{-1};
    uint32_t width{0};
    uint32_t height{0};
    uint32_t y_stride{0};
    uint32_t uv_stride{0};
    uint8_t* y_plane{nullptr};
    uint8_t* uv_plane{nullptr};
    std::shared_ptr<void> owner;
};

struct EisRuntimeStats {
    bool compile_enabled{false};
    bool active{false};
    bool backend_ready{false};
    bool streams_prewarmed{false};
    bool backend_constructed{false};
    bool gyro_loaded{false};
    uint64_t gyro_sample_count{0};
    uint64_t create_count{0};
    uint64_t destroy_count{0};
    uint64_t processed_frames{0};
    uint64_t node_exec_count{0};
    uint64_t backend_total_payloads{0};
    uint64_t backend_total_rotations{0};
    double last_cutoff_hz{0.0};
    int64_t last_rs_ref_ns{0};
    size_t dst_ring_allocated{0};
    size_t dst_ring_idle{0};
};

/**
 * @brief Lazy-initialized runtime adapter wrapping DroneVisionCore EisNode + VPI 3.2.4 VIC.
 *
 * Guarantees:
 *   - Constructor does NOT construct VpiVicWarpBackend, allocate NvBufSurface, or call
 *     vpiStreamCreate(). Zero VPI context and zero extra PSS when EIS is disabled.
 *   - SetActive(false) destroys VpiVicWarpBackend (RAII sync+destroy) and shuts down the
 *     bounded 2-slot output NvBufPreviewRing, preventing leaks across 1->0->1 toggles.
 *   - Strictly hides VPI and NvBufSurface headers behind pimpl so callers stay clean.
 */
class EisRuntimeAdapter {
public:
    static constexpr const char* kDefaultReplayGyroPath =
        "/tmp/cam_handoff/replay_gyro_sample.csv";

    explicit EisRuntimeAdapter(std::string gyro_csv_path = kDefaultReplayGyroPath);
    ~EisRuntimeAdapter();

    EisRuntimeAdapter(const EisRuntimeAdapter&) = delete;
    EisRuntimeAdapter& operator=(const EisRuntimeAdapter&) = delete;

    // Synchronize runtime activation with DualCameraService::IsEisEnabled().
    // When false, tears down any constructed VPI backend and output DMA-BUF ring immediately.
    void SetActive(bool active);
    bool IsActive() const noexcept;

    // Build an ICamNode ("EisNode") for CamX PipelineTopology / DRQ execution.
    std::shared_ptr<cam::core::ICamNode> CreateTopologyNode(
        const cam::core::NodeBuildContext& bc);

    // Zero-copy dmabuf_fd -> VPI VIC warp -> dst dmabuf_fd.
    // Returns false when inactive, compiled without CAM_ENABLE_EIS, or on non-fatal fallback
    // (caller safely delivers the unwarped input frame).
    bool ApplyWarpIfEnabled(int32_t src_dmabuf_fd,
                            uint32_t width,
                            uint32_t height,
                            uint64_t frame_seq,
                            int64_t tsc_sof_ns,
                            float zoom_factor,
                            EisWarpedSlot& out_slot);

    EisRuntimeStats GetStats() const;

    // Exposed for unit tests to verify ReplayGyroMotionSource & two-tier cutoff logic.
    static bool IsCompiledWithEis() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cam::sdk
