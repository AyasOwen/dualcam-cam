#include "cam_chi/chi_nodes.hpp"

#include "chi_pixel_utils.hpp"
#include "cam_logger.hpp"

namespace cam::application {

// ============================================================================
// SceneAnalysisNode (Seq1: CRITICAL fast screen -> Seq2: NORMAL histogram/FSM)
// ============================================================================
SceneAnalysisNode::SceneAnalysisNode(SceneAnalyzer* analyzer,
                                     std::shared_ptr<domain::SyncedDualFrame> frame,
                                     core::BufferPoolDiagTracker* holder_diag)
    : analyzer_(analyzer),
      frame_(std::move(frame)),
      frame_hold_(frame_ ? holder_diag : nullptr, "SceneAnalysis") {}

CamResult SceneAnalysisNode::Execute(core::NodeExecContext& ctx) {
    if (!analyzer_ || !frame_) {
        ctx.SignalEarlyFence(CAM_RESULT_SUCCESS);
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    const domain::FrameBuffer& primary =
        frame_->wide.HasValidPixels() ? frame_->wide : frame_->tele;
    if (!primary.HasValidPixels() || !detail::IsSupportedColorFormat(primary.format)) {
        ctx.SignalEarlyFence(CAM_RESULT_SUCCESS);
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    CamResult r = analyzer_->EvaluateFastScreen(primary, fast_state_, false);
    analyzer_->SnapshotFrameOverlay(
        frame_->glare_rois, frame_->light_rois,
        frame_->glare_overlay, frame_->scene_decision);

    if (ctx.req_props) {
        ctx.req_props->Publish(core::PropertyId::kPropSceneOverlay, true);
    }
    ctx.SignalEarlyFence(CAM_RESULT_SUCCESS);
    return CAM_IS_SCENE_NOT_MATCHED(r) ? CAM_RESULT_SUCCESS : r;
}

CamResult SceneAnalysisNode::ExecuteSeq2(core::NodeExecContext& ctx) {
    if (!analyzer_ || !frame_) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    const domain::FrameBuffer& primary =
        frame_->wide.HasValidPixels() ? frame_->wide : frame_->tele;
    if (!primary.HasValidPixels() || !detail::IsSupportedColorFormat(primary.format)) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    SceneEvalAction action{};
    CamResult r = analyzer_->EvaluateDetailStats(primary, fast_state_, &action, false);
    if (ctx.req_props) {
        ctx.req_props->Publish(core::PropertyId::kPropSceneEvAction, action);
    }
    return CAM_IS_SCENE_NOT_MATCHED(r) ? CAM_RESULT_SUCCESS : r;
}

// ============================================================================
// AeSyncNode (Seq1: NORMAL fast AE -> Seq2: LOW AWB/CCM coupling & damping)
// ============================================================================
AeSyncNode::AeSyncNode(ThreeASyncController* ctrl,
                       const ColorShadingCorrector* tele_lsc,
                       std::shared_ptr<domain::SyncedDualFrame> frame,
                       core::BufferPoolDiagTracker* holder_diag)
    : ctrl_(ctrl),
      tele_lsc_(tele_lsc),
      frame_(std::move(frame)),
      frame_hold_(frame_ ? holder_diag : nullptr, "AeSync") {}

CamResult AeSyncNode::Execute(core::NodeExecContext& ctx) {
    if (!ctrl_ || !frame_ || !frame_->wide.HasValidPixels() || !frame_->tele.HasValidPixels()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    domain::SpatialAlignment al{};
    const bool has_al =
        ctx.sticky_props && ctx.sticky_props->Get(core::PropertyId::kPropSpatialAlignment, al) && al.valid;

    ae_prop_ = AeSyncProperty{};
    CamResult r = ctrl_->ComputeMasterAeFast(*frame_, ae_prop_.full_decision, ae_stage_,
                                             has_al ? &al : nullptr, tele_lsc_);
    ae_prop_.valid = CAM_SUCCEEDED(r);
    ae_prop_.awb_ccm_finalized = false;
    if (ctx.req_props) {
        ctx.req_props->Publish(core::PropertyId::kPropAeDecision, ae_prop_);
    }
    return r;
}

CamResult AeSyncNode::ExecuteSeq2(core::NodeExecContext& ctx) {
    if (!ctrl_ || !ae_stage_.valid) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    CamResult r = ctrl_->ComputeMasterAwbCcmCoupling(ae_stage_, ae_prop_.full_decision);
    ae_prop_.valid = CAM_SUCCEEDED(r);
    ae_prop_.awb_ccm_finalized = true;
    if (ctx.req_props) {
        ctx.req_props->Publish(core::PropertyId::kPropAeDecision, ae_prop_);
    }
    return r;
}

// ============================================================================
// AwbSyncNode (NORMAL, Dual-Cam only)
// ============================================================================
AwbSyncNode::AwbSyncNode(ThreeASyncController* ctrl) : ctrl_(ctrl) {}

CamResult AwbSyncNode::Execute(core::NodeExecContext& ctx) {
    CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "AwbSync::Apply");
    AwbSyncProperty awb{};
    if (!ctrl_ || ctrl_->GetMode() != domain::ThreeASyncMode::MASTER_SLAVE_ALL) {
        if (ctx.req_props) {
            ctx.req_props->Publish(core::PropertyId::kPropAwbDecision, awb);
        }
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    AeSyncProperty ae{};
    if (ctx.req_props && ctx.req_props->Get(core::PropertyId::kPropAeDecision, ae) &&
        ae.valid && ae.awb_ccm_finalized) {
        awb.active = true;
        awb.manual_awb = ae.full_decision.target_ctrl.manual_awb;
        awb.apply_ccm = ae.full_decision.target_ctrl.apply_ccm;
        for (int i = 0; i < 4; ++i) awb.awb_gains[i] = ae.full_decision.target_ctrl.awb_gains[i];
        for (int i = 0; i < 9; ++i) awb.ccm[i] = ae.full_decision.target_ctrl.ccm[i];
        awb.cb_delta = ae.full_decision.cb_delta;
        awb.cr_delta = ae.full_decision.cr_delta;
    }
    if (ctx.req_props) {
        ctx.req_props->Publish(core::PropertyId::kPropAwbDecision, awb);
    }
    return CAM_RESULT_SUCCESS;
}

// ============================================================================
// Slave3AIpcNode (NORMAL)
// ============================================================================
Slave3AIpcNode::Slave3AIpcNode(ThreeASyncController* ctrl,
                               MasterEvFn master_ev_fn,
                               bool dual_active,
                               CamResult sync_status,
                               PostIpcFn post_ipc_fn,
                               SceneActionFn scene_action_fn)
    : ctrl_(ctrl),
      master_ev_fn_(std::move(master_ev_fn)),
      dual_active_(dual_active),
      sync_status_(sync_status),
      post_ipc_fn_(std::move(post_ipc_fn)),
      scene_action_fn_(std::move(scene_action_fn)) {}

CamResult Slave3AIpcNode::Execute(core::NodeExecContext& ctx) {
    if (CAM_FAILED(sync_status_)) return sync_status_;

    SceneEvalAction ev_action{};
    if (ctx.req_props && ctx.req_props->Get(core::PropertyId::kPropSceneEvAction, ev_action)) {
        if (ev_action.should_apply_ev && master_ev_fn_) {
            CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "Slave3AIpc::MasterEvIpc");
            (void)master_ev_fn_(ev_action.target_ev);
        }
        if (scene_action_fn_ &&
            (ev_action.decision == domain::SceneDecision::BACKLIGHT ||
             ev_action.decision == domain::SceneDecision::NIGHT)) {
            CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "Slave3AIpc::SceneActionHooks");
            scene_action_fn_(ev_action);
        }
    }

    if (post_ipc_fn_) {
        CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "Slave3AIpc::PostIpcCb");
        post_ipc_fn_();
    }

    if (!dual_active_ || !ctrl_) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    AeSyncProperty ae{};
    if (!ctx.req_props || !ctx.req_props->Get(core::PropertyId::kPropAeDecision, ae) || !ae.valid) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    AwbSyncProperty awb{};
    if (ctx.req_props->Get(core::PropertyId::kPropAwbDecision, awb)) {
        if (!awb.active) {
            ae.full_decision.target_ctrl.manual_awb = false;
            ae.full_decision.target_ctrl.apply_ccm = false;
        } else if (!ae.awb_ccm_finalized) {
            ae.full_decision.target_ctrl.manual_awb = awb.manual_awb;
            ae.full_decision.target_ctrl.apply_ccm = awb.apply_ccm;
            for (int i = 0; i < 4; ++i) ae.full_decision.target_ctrl.awb_gains[i] = awb.awb_gains[i];
            for (int i = 0; i < 9; ++i) ae.full_decision.target_ctrl.ccm[i] = awb.ccm[i];
        }
    }

    CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "Slave3AIpc::ApplySlaveHw");
    CamResult r = ctrl_->ApplySlaveControl(ae.full_decision);
    return (r == CAM_RESULT_E_NOT_SUPPORTED) ? CAM_RESULT_SUCCESS : r;
}

// ============================================================================
// ZoomSatAlignNode (Seq1: NORMAL matrix ready + ROI copy -> Seq2: BACKGROUND ORB)
// ============================================================================
ZoomSatAlignNode::ZoomSatAlignNode(ZoomSatController* zoom_sat,
                                   std::shared_ptr<domain::SyncedDualFrame> frame,
                                   core::BufferPoolDiagTracker* holder_diag)
    : zoom_sat_(zoom_sat),
      frame_(std::move(frame)),
      frame_hold_(frame_ ? holder_diag : nullptr, "ZoomSatAlign") {}

CamResult ZoomSatAlignNode::Execute(core::NodeExecContext& ctx) {
    CAM_TRACE_SCOPE(TRACE_MASK_SAT_DETAIL, "SAT::LockMatrixReady");
    if (!zoom_sat_) {
        frame_.reset();
        frame_hold_.Reset();
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    // 1. Publish current locked spatial alignment & fusion parameters immediately in Seq1
    const auto locked_al = zoom_sat_->GetAlignment();
    if (locked_al.valid) {
        if (ctx.req_props) {
            ctx.req_props->Publish(core::PropertyId::kPropSpatialAlignment, locked_al);
        }
        if (ctx.sticky_props) {
            ctx.sticky_props->Publish(core::PropertyId::kPropSpatialAlignment, locked_al);
        }
    }

    if (!frame_ || !frame_->wide.HasValidPixels() || !frame_->tele.HasValidPixels()) {
        frame_.reset();
        frame_hold_.Reset();
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    // 2. Copy tiny 36KB gray ROIs (<0.25ms) and release SyncedDualFrame (Wide/Tele NvBuf DMA-BUF
    //    ring slots) IMMEDIATELY before Seq2 enters the BACKGROUND queue!
    auto local_frame = std::move(frame_);
    CamResult r = zoom_sat_->PrepareSpatialAlignSeq1(*local_frame, align_job_, false);
    local_frame.reset();
    frame_hold_.Reset();
    return CAM_IS_DEGRADED(r) ? CAM_RESULT_SUCCESS : r;
}

CamResult ZoomSatAlignNode::ExecuteSeq2(core::NodeExecContext& ctx) {
    if (!zoom_sat_ || !align_job_.ready) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    CamResult r = zoom_sat_->RunSpatialAlignSeq2(align_job_);
    if (ctx.sticky_props) {
        const auto al = zoom_sat_->GetAlignment();
        if (al.valid) {
            ctx.sticky_props->Publish(core::PropertyId::kPropSpatialAlignment, al);
        }
    }
    return CAM_IS_DEGRADED(r) ? CAM_RESULT_SUCCESS : r;
}

// ============================================================================
// Hal3ResultJoinNode (NORMAL)
// ============================================================================
Hal3ResultJoinNode::Hal3ResultJoinNode(CamResult sync_status) : sync_status_(sync_status) {}

CamResult Hal3ResultJoinNode::Execute(core::NodeExecContext& /*ctx*/) {
    CAM_TRACE_SCOPE(TRACE_MASK_HAL3, "Hal3ResultJoin::Finalize");
    return sync_status_;
}

// ============================================================================
// StreamDispatchNode (CRITICAL)
// ============================================================================
StreamDispatchNode::StreamDispatchNode(core::CamPipeline* pipeline,
                                       const ZoomSatController* zoom_sat,
                                       std::atomic<uint64_t>* master_seq,
                                       domain::SensorPowerMode power_mode,
                                       CamResult sync_status,
                                       std::shared_ptr<domain::SyncedDualFrame> frame,
                                       core::BufferPoolDiagTracker* holder_diag)
    : pipeline_(pipeline),
      zoom_sat_(zoom_sat),
      master_seq_(master_seq),
      power_mode_(power_mode),
      sync_status_(sync_status),
      frame_(std::move(frame)),
      frame_hold_(frame_ ? holder_diag : nullptr, "StreamDispatch") {}

CamResult StreamDispatchNode::Execute(core::NodeExecContext& ctx) {
    if (CAM_FAILED(sync_status_) || !frame_ || !pipeline_) return sync_status_;

    CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE, "UMD_FrameOut", ctx.request_id);

    // Emit monotonic logical MasterCam_Frame (fixes physical seq scale drop on WIDE->TELE switch!)
    // alongside MasterCam_Source (0=WIDE, 1=FUSION, 2=TELE) & SlaveCam_Active (0=OFF, 1=WARMUP, 2=SYNCED)
    if (zoom_sat_) {
        (void)zoom_sat_->StepFrameTransition(*frame_);
    }
    const auto zstats = zoom_sat_ ? zoom_sat_->GetStats(power_mode_) : domain::ZoomSatStats{};
    const bool has_w = frame_->wide.HasValidPixels();
    const bool has_t = frame_->tele.HasValidPixels();

    int64_t master_src = 0;  // 0=WIDE, 1=FUSION, 2=TELE
    if (has_w && has_t && zstats.blend_alpha > 0.001f && zstats.blend_alpha < 0.999f) {
        master_src = 1;
    } else if (has_t && (!has_w || zstats.active_camera == domain::CameraId::TELE)) {
        master_src = 2;
    }

    int64_t slave_state = 0;  // 0=OFF, 1=WARMUP, 2=SYNCED
    if (power_mode_ == domain::SensorPowerMode::WARMUP_TELE ||
        power_mode_ == domain::SensorPowerMode::WARMUP_WIDE) {
        slave_state = 1;
    } else if (has_w && has_t) {
        slave_state = 2;
    }

    if (has_w || has_t) {
        const uint64_t mseq = master_seq_ ? master_seq_->fetch_add(1, std::memory_order_relaxed) : ctx.request_id;
        CAM_TRACE_FRAME_PULSE(TRACE_MASK_FRAME_PIPE, "MasterCam_Frame", mseq);
    }
    CAM_TRACE_COUNTER(TRACE_MASK_FRAME_PIPE, "MasterCam_Source", master_src);
    CAM_TRACE_COUNTER(TRACE_MASK_FRAME_PIPE, "SlaveCam_Active", slave_state);
    CAM_TRACE_COUNTER(TRACE_MASK_SYNC, "SensorPowerMode", static_cast<int64_t>(power_mode_));

    return pipeline_->Dispatch(frame_);
}

}  // namespace cam::application
