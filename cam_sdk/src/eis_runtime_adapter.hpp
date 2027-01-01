#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

#include "cam_core/cam_node.hpp"
#include "cam_core/domain/gyro_ring_service.hpp"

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
    bool pipeline_prewarmed{false};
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
    size_t prewarmed_dst_slots{0};
};

/**
 * @brief Lazy-initialized runtime adapter wrapping DroneVisionCore EisNode + VPI 3.2.4 VIC.
 *
 * Production architecture:
 *   - Does NOT hardcode any replay CSV path; reads IMU windows from the shared
 *     DualCameraService::GetSharedGyroService() (works independently even when eisEnable=0).
 *   - Explicit offline/QA replay is opt-in via EnableReplayGyroFromCsv().
 *   - Constructor does NOT create VpiVicWarpBackend, allocate NvBufSurface, or call
 *     vpiStreamCreate(). Zero VPI context and zero extra PSS when eisEnable=0.
 *   - When active, EIS_Worker (pinned to {0,4,5}) pre-allocates both 2-slot NvBufPreviewRing
 *     DMA-BUFs and prewarms VPI streams, wrappers, WarpMap, and initial VIC pipeline pass
 *     before flipping backend_ready=true, so CHI_PrevRender incurs zero lazy cold init.
 *   - SetActive(false) swaps backend/ring out non-blocking and destroys asynchronously.
 */
class EisRuntimeAdapter {
public:
    EisRuntimeAdapter();
    ~EisRuntimeAdapter();

    EisRuntimeAdapter(const EisRuntimeAdapter&) = delete;
    EisRuntimeAdapter& operator=(const EisRuntimeAdapter&) = delete;

    // Bind the shared read-only gyro ring owned by DualCameraService (decoupled from VPI).
    void SetSharedGyroService(std::shared_ptr<cam::domain::SharedGyroRingService> gyro_svc);

    // Explicit opt-in test/QA replay adapter (never invoked automatically in production).
    // Loads a monotonic CSV (timestamp_ns,gx,gy,gz) and registers it as the external provider
    // on the attached SharedGyroRingService (or locally if none is attached).
    bool EnableReplayGyroFromCsv(const std::string& csv_path);

    // Hint stream geometry so EIS_Worker pre-allocates NvBufPreviewRing & WarpMap at exact size.
    void SetFrameGeometry(uint32_t width, uint32_t height) noexcept;

    // Synchronize runtime activation with DualCameraService::IsEisEnabled().
    // When false, tears down any constructed VPI backend and output DMA-BUF ring asynchronously.
    void SetActive(bool active);
    bool IsActive() const noexcept;

    // Build an ICamNode ("EisNode") for CamX PipelineTopology / DRQ execution.
    std::shared_ptr<cam::core::ICamNode> CreateTopologyNode(
        const cam::core::NodeBuildContext& bc);

    // Zero-copy dmabuf_fd -> VPI VIC warp -> dst dmabuf_fd.
    // Returns false when inactive, warming up, missing gyro data, or on non-fatal fallback
    // (caller safely delivers the unwarped input frame).
    bool ApplyWarpIfEnabled(int32_t src_dmabuf_fd,
                            uint32_t width,
                            uint32_t height,
                            uint64_t frame_seq,
                            int64_t tsc_sof_ns,
                            float zoom_factor,
                            EisWarpedSlot& out_slot);

    EisRuntimeStats GetStats() const;

    static bool IsCompiledWithEis() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cam::sdk
