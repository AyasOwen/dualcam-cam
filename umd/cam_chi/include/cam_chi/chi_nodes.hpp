#pragma once

#include <atomic>
#include <functional>
#include <memory>

#include "cam_chi/color_shading_corrector.hpp"
#include "cam_chi/scene_analyzer.hpp"
#include "cam_chi/three_a_sync_node.hpp"
#include "cam_chi/zoom_sat_controller.hpp"
#include "cam_core/bufq_diag.hpp"
#include "cam_core/cam_node.hpp"
#include "cam_core/domain/camera_types.hpp"
#include "cam_core/pipeline.hpp"

namespace cam::application {

/**
 * @brief Lightweight property payload split for modular 3A CamX Nodes (AE vs AWB).
 * Future EIS / OIS nodes follow this exact PropertyBus + ICamNode contract.
 */
struct AeSyncProperty {
    bool valid{false};
    bool awb_ccm_finalized{false};
    ThreeASyncDecision full_decision{};
};

struct AwbSyncProperty {
    bool active{false};
    bool manual_awb{false};
    bool apply_ccm{false};
    float awb_gains[4]{1.0f, 1.0f, 1.0f, 1.0f};
    float ccm[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float cb_delta{0.0f};
    float cr_delta{0.0f};
};

/**
 * @brief [CRITICAL -> NORMAL, Multi-Stage Seq1/Seq2, Stateful] SceneAnalysisNode:
 *   - Seq1 (CRITICAL): Ultra-fast 32x18 core luma/backlight/night screen + SnapshotFrameOverlay
 *     -> releases SceneAnalysis::Seq1 fence immediately so StreamDispatch runs in parallel!
 *   - Seq2 (NORMAL)  : Full 160x90 histogram P05/P98, glare BFS & hysteresis FSM -> EV action.
 */
class SceneAnalysisNode final : public core::ICamNode {
public:
    SceneAnalysisNode(SceneAnalyzer* analyzer,
                      std::shared_ptr<domain::SyncedDualFrame> frame,
                      core::BufferPoolDiagTracker* holder_diag = nullptr);
    const char* Name() const noexcept override { return "SceneAnalysis"; }
    core::NodePriority Priority() const noexcept override { return core::NodePriority::CRITICAL; }
    bool IsStateful() const noexcept override { return true; }
    bool HasSeq2() const noexcept override { return true; }
    core::NodePriority Seq2Priority() const noexcept override { return core::NodePriority::NORMAL; }
    CamResult Execute(core::NodeExecContext& ctx) override;
    CamResult ExecuteSeq2(core::NodeExecContext& ctx) override;

private:
    SceneAnalyzer* analyzer_;
    std::shared_ptr<domain::SyncedDualFrame> frame_;
    SceneFastScreenState fast_state_{};
    core::BufferPoolDiagTracker::ScopedHold frame_hold_;
};

/**
 * @brief [NORMAL -> LOW, Multi-Stage Seq1/Seq2, Stateful, Dual-Cam only] AeSyncNode:
 *   - Seq1 (NORMAL): Fast overlap YUV + AE exposure/gain/slew decision -> publishes preliminary
 *     kPropAeDecision (awb_ccm_finalized=false) and signals AeSync::Seq1.
 *   - Seq2 (LOW)   : AWB/CCM coupling, closed-loop chroma trim & damping smoothing -> republishes
 *     finalized kPropAeDecision (awb_ccm_finalized=true) and signals AeSync::Seq2 for AwbSync.
 */
class AeSyncNode final : public core::ICamNode {
public:
    AeSyncNode(ThreeASyncController* ctrl,
               const ColorShadingCorrector* tele_lsc,
               std::shared_ptr<domain::SyncedDualFrame> frame,
               core::BufferPoolDiagTracker* holder_diag = nullptr);
    const char* Name() const noexcept override { return "AeSync"; }
    core::NodePriority Priority() const noexcept override { return core::NodePriority::NORMAL; }
    bool IsStateful() const noexcept override { return true; }
    bool HasSeq2() const noexcept override { return true; }
    core::NodePriority Seq2Priority() const noexcept override { return core::NodePriority::LOW; }
    CamResult Execute(core::NodeExecContext& ctx) override;
    CamResult ExecuteSeq2(core::NodeExecContext& ctx) override;

private:
    ThreeASyncController* ctrl_;
    const ColorShadingCorrector* tele_lsc_;
    std::shared_ptr<domain::SyncedDualFrame> frame_;
    ThreeAAeStageState ae_stage_{};
    AeSyncProperty ae_prop_{};
    core::BufferPoolDiagTracker::ScopedHold frame_hold_;
};

/**
 * @brief [NORMAL, Dual-Cam only] AwbSyncNode: validates & publishes Slave AWB/CCM controls.
 * Returns CAM_RESULT_SCENE_NOT_MATCHED in AE_ONLY/OFF modes while keeping downstream fences intact.
 */
class AwbSyncNode final : public core::ICamNode {
public:
    explicit AwbSyncNode(ThreeASyncController* ctrl);
    const char* Name() const noexcept override { return "AwbSync"; }
    core::NodePriority Priority() const noexcept override { return core::NodePriority::NORMAL; }
    CamResult Execute(core::NodeExecContext& ctx) override;

private:
    ThreeASyncController* ctrl_;
};

/**
 * @brief [NORMAL] Slave3AIpcNode: executes Master Highlight-AE EV IPC and (in Dual-Cam)
 * Slave 3A hardware IPC strictly off the preview critical path.
 */
class Slave3AIpcNode final : public core::ICamNode {
public:
    using MasterEvFn = std::function<CamResult(float)>;
    using PostIpcFn = std::function<void()>;
    using SceneActionFn = std::function<void(const SceneEvalAction&)>;
    Slave3AIpcNode(ThreeASyncController* ctrl,
                   MasterEvFn master_ev_fn,
                   bool dual_active,
                   CamResult sync_status,
                   PostIpcFn post_ipc_fn = nullptr,
                   SceneActionFn scene_action_fn = nullptr);
    const char* Name() const noexcept override { return "Slave3AIpc"; }
    core::NodePriority Priority() const noexcept override { return core::NodePriority::NORMAL; }
    bool IsStateful() const noexcept override { return true; }
    CamResult Execute(core::NodeExecContext& ctx) override;

private:
    ThreeASyncController* ctrl_;
    MasterEvFn master_ev_fn_;
    bool dual_active_;
    CamResult sync_status_;
    PostIpcFn post_ipc_fn_;
    SceneActionFn scene_action_fn_;
};

/**
 * @brief [NORMAL -> BACKGROUND(detached), Multi-Stage Seq1/Seq2, Stateful, Dual-Cam only]
 * ZoomSatAlignNode:
 *   - Seq1 (NORMAL): Publishes locked alignment/fusion params + copies 36KB gray ROI (<0.25ms)
 *     and immediately releases Wide/Tele NvBuf DMA-BUF ring slots.
 *   - Seq2 (BACKGROUND, detached): Runs heavy ORB+KNN+RANSAC similarity/homography update and
 *     commits updated matrix to sticky PropertyBus without blocking 60Hz Hal3ResultJoin.
 */
class ZoomSatAlignNode final : public core::ICamNode {
public:
    ZoomSatAlignNode(ZoomSatController* zoom_sat,
                     std::shared_ptr<domain::SyncedDualFrame> frame,
                     core::BufferPoolDiagTracker* holder_diag = nullptr);
    const char* Name() const noexcept override { return "ZoomSatAlign"; }
    core::NodePriority Priority() const noexcept override { return core::NodePriority::NORMAL; }
    bool IsDetached() const noexcept override { return false; }
    bool IsStateful() const noexcept override { return true; }
    bool HasSeq2() const noexcept override { return true; }
    core::NodePriority Seq2Priority() const noexcept override { return core::NodePriority::BACKGROUND; }
    bool IsSeq2Detached() const noexcept override { return true; }
    CamResult Execute(core::NodeExecContext& ctx) override;
    CamResult ExecuteSeq2(core::NodeExecContext& ctx) override;

private:
    ZoomSatController* zoom_sat_;
    std::shared_ptr<domain::SyncedDualFrame> frame_;
    OnlineSpatialAligner::PreparedAlignJob align_job_{};
    core::BufferPoolDiagTracker::ScopedHold frame_hold_;
};

/**
 * @brief [NORMAL] Hal3ResultJoinNode: standard CamX ICamNode converging active in-frame
 * DRQ branches (StreamDispatch + Slave3AIpc) and releasing HAL3_ResultDone_Fence.
 */
class Hal3ResultJoinNode final : public core::ICamNode {
public:
    explicit Hal3ResultJoinNode(CamResult sync_status);
    const char* Name() const noexcept override { return "Hal3ResultJoin"; }
    core::NodePriority Priority() const noexcept override { return core::NodePriority::NORMAL; }
    CamResult Execute(core::NodeExecContext& ctx) override;

private:
    CamResult sync_status_;
};

/**
 * @brief [CRITICAL] StreamDispatchNode: waits ONLY on Scene_EarlyFence (and future Eis_WarpFence).
 * Emits monotonic MasterCam_Frame + MasterCam_Source + SlaveCam_Active Perfetto tracks and
 * dispatches zero-copy NV12 frames into CamPipeline.
 */
class StreamDispatchNode final : public core::ICamNode {
public:
    StreamDispatchNode(core::CamPipeline* pipeline,
                       const ZoomSatController* zoom_sat,
                       std::atomic<uint64_t>* master_seq,
                       domain::SensorPowerMode power_mode,
                       CamResult sync_status,
                       std::shared_ptr<domain::SyncedDualFrame> frame,
                       core::BufferPoolDiagTracker* holder_diag = nullptr);
    const char* Name() const noexcept override { return "StreamDispatch"; }
    core::NodePriority Priority() const noexcept override { return core::NodePriority::CRITICAL; }
    CamResult Execute(core::NodeExecContext& ctx) override;

private:
    core::CamPipeline* pipeline_;
    const ZoomSatController* zoom_sat_;
    std::atomic<uint64_t>* master_seq_;
    domain::SensorPowerMode power_mode_;
    CamResult sync_status_;
    std::shared_ptr<domain::SyncedDualFrame> frame_;
    core::BufferPoolDiagTracker::ScopedHold frame_hold_;
};

}  // namespace cam::application
