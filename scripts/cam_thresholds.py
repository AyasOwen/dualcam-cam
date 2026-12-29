#!/usr/bin/env python3
"""Unified Camera CTS & QA Thresholds (SSOT aligned with docs/PERF_BASELINE.md).

All QA scripts, stage modules, and the CTS runner read thresholds and shared defaults
from this pure-stdlib module rather than scattering magic numbers across scripts.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class CtsThresholds:
    # Real-time 60fps & frame-interval gates (docs/PERF_BASELINE.md Section 1-2)
    target_fps: float = 60.0
    frame_period_ms: float = 16.67
    min_steady_fps: float = 58.0
    gap_thresh_ms: float = 22.0
    umd_gap_warn_ms: float = 25.0
    crm_drop_deadline_ms: float = 55.0
    process_request_max_ms: float = 0.1
    stream_dispatch_max_ms: float = 1.0

    # Memory gates (sudo dual-process smaps_rollup; docs/PERF_BASELINE.md Section 1)
    single_wide_rss_max_mb: float = 180.0
    single_wide_pss_max_mb: float = 160.0
    dual_sync_rss_max_mb: float = 205.0
    dual_sync_pss_max_mb: float = 185.0
    ci_pss_budget_mb: float = 200.0
    mem_rebound_delta_max_mb: float = 15.0

    # Zoom / SAT / 3A sync gates (docs/PERF_BASELINE.md Section 1 & 3)
    zoom_http_max_ms: float = 30.0
    standby_switch_max_ms: float = 250.0
    zoom_hot_standby_cooldown_s: float = 5.5
    zoom_settle_timeout_s: float = 7.5
    fusion_frames_expected: int = 4
    three_a_y_delta_max: float = 8.0
    three_a_chroma_delta_max: float = 5.0

    # Low-light exposure-capped FPS awareness (exp >= 25ms physically caps IMX219 at <= 30-40fps)
    exposure_cap_ms: float = 25.0
    exposure_capped_min_fps: float = 28.0

    # Recording & async stop gates (PR1 --record-verify)
    max_stop_ms: float = 30.0
    max_finalize_wait_ms: float = 5000.0

    # Zero-tolerance health counters
    max_drops: int = 0
    max_drq_stalls: int = 0
    max_req_id_neg1: int = 0
    max_umd_errors: int = 0
    max_tsc_disabled: int = 0

    # Graded Perfetto trace masks (AGENTS.md Section 5)
    trace_mask_skeleton: str = "0x01D4"
    trace_mask_zoom: str = "0x05D4"
    trace_mask_load_test: str = "0x81D4"

    # Offline NV12 IQ gates (verify_native_iq.py & cam_iq_video_analyzer.py)
    iq_min_pair_frames: int = 10
    iq_dual_fov_scale: float = 2.45
    iq_tele_center_roi_frac: float = 0.70
    iq_matched_y_diff_max: float = 5.0
    iq_cast_rg_max: float = 0.12
    iq_cast_bg_max: float = 0.12
    iq_cast_ab_max: float = 9.5

    # Shared QA / CTS runner & harness defaults
    default_port: int = 8080
    default_stress_cores: int = 3
    default_record_mode: str = "finished"
    record_pre_sec: float = 2.0
    record_duration_sec: float = 4.0
    record_post_sec: float = 2.0
    record_phase_margin_ms: float = 200.0
    timing_duration_sec: int = 4
    zoom_cycles: int = 2
    stress_duration_sec: float = 4.0
    zoom_settle_margin_s: float = 1.5
    qa_gate_app_ready_timeout_s: float = 15.0
    qa_gate_step_timeout_s: int = 300
    qa_gate_load_3core: int = 3
    qa_gate_load_5core: int = 5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def for_stage(self, stage_name: str) -> Dict[str, Any]:
        """Return the focused threshold subset relevant to a given CTS stage."""
        mapping = {
            "lifecycle": {
                "max_stop_ms": self.max_stop_ms,
                "max_finalize_wait_ms": self.max_finalize_wait_ms,
                "max_req_id_neg1": self.max_req_id_neg1,
                "max_umd_errors": self.max_umd_errors,
                "max_drops": self.max_drops,
            },
            "timing": {
                "target_fps": self.target_fps,
                "frame_period_ms": self.frame_period_ms,
                "min_steady_fps": self.min_steady_fps,
                "gap_thresh_ms": self.gap_thresh_ms,
                "umd_gap_warn_ms": self.umd_gap_warn_ms,
                "crm_drop_deadline_ms": self.crm_drop_deadline_ms,
                "process_request_max_ms": self.process_request_max_ms,
                "stream_dispatch_max_ms": self.stream_dispatch_max_ms,
                "max_drops": self.max_drops,
                "max_drq_stalls": self.max_drq_stalls,
                "max_req_id_neg1": self.max_req_id_neg1,
                "max_umd_errors": self.max_umd_errors,
                "max_tsc_disabled": self.max_tsc_disabled,
                "trace_mask": self.trace_mask_skeleton,
            },
            "zoom_sync": {
                "zoom_http_max_ms": self.zoom_http_max_ms,
                "standby_switch_max_ms": self.standby_switch_max_ms,
                "zoom_hot_standby_cooldown_s": self.zoom_hot_standby_cooldown_s,
                "zoom_settle_timeout_s": self.zoom_settle_timeout_s,
                "fusion_frames_expected": self.fusion_frames_expected,
                "min_steady_fps": self.min_steady_fps,
                "three_a_y_delta_max": self.three_a_y_delta_max,
                "three_a_chroma_delta_max": self.three_a_chroma_delta_max,
                "max_drops": self.max_drops,
                "max_drq_stalls": self.max_drq_stalls,
                "max_req_id_neg1": self.max_req_id_neg1,
                "max_umd_errors": self.max_umd_errors,
                "trace_mask": self.trace_mask_zoom,
            },
            "recording": {
                "frame_period_ms": self.frame_period_ms,
                "gap_thresh_ms": self.gap_thresh_ms,
                "umd_gap_warn_ms": self.umd_gap_warn_ms,
                "ci_pss_budget_mb": self.ci_pss_budget_mb,
                "max_stop_ms": self.max_stop_ms,
                "max_finalize_wait_ms": self.max_finalize_wait_ms,
                "max_drops": self.max_drops,
                "max_drq_stalls": self.max_drq_stalls,
                "max_req_id_neg1": self.max_req_id_neg1,
                "max_umd_errors": self.max_umd_errors,
                "trace_mask": self.trace_mask_skeleton,
            },
            "stress_mem": {
                "single_wide_rss_max_mb": self.single_wide_rss_max_mb,
                "single_wide_pss_max_mb": self.single_wide_pss_max_mb,
                "dual_sync_rss_max_mb": self.dual_sync_rss_max_mb,
                "dual_sync_pss_max_mb": self.dual_sync_pss_max_mb,
                "ci_pss_budget_mb": self.ci_pss_budget_mb,
                "mem_rebound_delta_max_mb": self.mem_rebound_delta_max_mb,
                "min_steady_fps": self.min_steady_fps,
                "exposure_cap_ms": self.exposure_cap_ms,
                "exposure_capped_min_fps": self.exposure_capped_min_fps,
                "zoom_hot_standby_cooldown_s": self.zoom_hot_standby_cooldown_s,
                "zoom_settle_timeout_s": self.zoom_settle_timeout_s,
                "max_drops": self.max_drops,
                "max_drq_stalls": self.max_drq_stalls,
                "max_req_id_neg1": self.max_req_id_neg1,
                "max_umd_errors": self.max_umd_errors,
            },
            "iq_offline": {
                "iq_min_pair_frames": self.iq_min_pair_frames,
                "iq_dual_fov_scale": self.iq_dual_fov_scale,
                "iq_tele_center_roi_frac": self.iq_tele_center_roi_frac,
                "iq_matched_y_diff_max": self.iq_matched_y_diff_max,
                "iq_cast_rg_max": self.iq_cast_rg_max,
                "iq_cast_bg_max": self.iq_cast_bg_max,
                "iq_cast_ab_max": self.iq_cast_ab_max,
            },
        }
        return dict(mapping.get(stage_name, self.to_dict()))


DEFAULT_THRESHOLDS = CtsThresholds()


def load_thresholds(
    json_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> CtsThresholds:
    """Build CtsThresholds from defaults + optional JSON file + CLI overrides."""
    merged = DEFAULT_THRESHOLDS.to_dict()
    valid_keys = set(merged.keys())

    if json_path:
        with open(json_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"thresholds JSON must be an object: {json_path}")
        unknown = sorted(set(loaded.keys()) - valid_keys)
        if unknown:
            raise ValueError(f"unknown threshold keys in {json_path}: {', '.join(unknown)}")
        merged.update(loaded)

    if overrides:
        for k, v in overrides.items():
            if v is None:
                continue
            if k not in valid_keys:
                raise ValueError(f"unknown threshold override key: {k}")
            merged[k] = v

    return CtsThresholds(**merged)
