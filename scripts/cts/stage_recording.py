#!/usr/bin/env python3
"""CTS Stage 4: recording — reuses PR1 cam_load_test --record-verify (5-phase + async stop)."""

import argparse
import os
import sys
from typing import Any, Dict, List

from cts import harness as H

CASE_NAME = "recording"
DESCRIPTION = "PR1 segmented 60fps recording (5 phases, async stop latency, finished|dual-raw|both)"
VALID_RECORD_MODES = ("finished", "dual-raw", "both")
EXPECTED_PHASES = (
    "pre_record",
    "start_window_pm200ms",
    "sustained_record",
    "stop_window_pm200ms",
    "post_record",
)


def extract_recorded_nv12_outputs(metrics_or_report: Dict[str, Any]) -> Dict[str, Any]:
    """Extract finished .nv12, dual-raw prefix/paths, and cleanup targets from a recording report."""
    src = metrics_or_report or {}
    explicit = src.get("recorded_outputs") or {}
    finished_nv12 = str(explicit.get("finished_nv12") or "")
    dual_raw_prefix = str(explicit.get("dual_raw_prefix") or "")
    wide_nv12 = str(explicit.get("wide_nv12") or "")
    tele_nv12 = str(explicit.get("tele_nv12") or "")
    cleanup_targets: List[str] = []

    def _add_target(item: str):
        if item and item not in cleanup_targets:
            cleanup_targets.append(item)

    for t in explicit.get("targets") or []:
        _add_target(str(t))

    for rec in src.get("recorded_files") or []:
        p = str(rec.get("path") or "")
        if not p:
            continue
        _add_target(p)
        if p.endswith("_cam0_wide.nv12"):
            if not wide_nv12:
                wide_nv12 = p
            if not dual_raw_prefix:
                dual_raw_prefix = p[: -len("_cam0_wide.nv12")]
        elif p.endswith("_cam1_tele.nv12"):
            if not tele_nv12:
                tele_nv12 = p
            if not dual_raw_prefix:
                dual_raw_prefix = p[: -len("_cam1_tele.nv12")]
        elif p.endswith(".nv12") and not finished_nv12:
            finished_nv12 = p

    _add_target(finished_nv12)
    _add_target(dual_raw_prefix)
    _add_target(wide_nv12)
    _add_target(tele_nv12)
    return {
        "finished_nv12": finished_nv12,
        "dual_raw_prefix": dual_raw_prefix,
        "wide_nv12": wide_nv12,
        "tele_nv12": tele_nv12,
        "cleanup_targets": cleanup_targets,
    }


def normalize_record_verify_report(
    report: Dict[str, Any],
    th: Dict[str, Any],
    report_path: str = "",
) -> Dict[str, Any]:
    """Normalize a cam_load_test --record-verify report into the unified CTS schema."""
    events = report.get("events") or {}
    checks = dict(report.get("checks") or {})
    mem = report.get("memory_summary") or {}
    log_audit = report.get("umd_log_audit") or {}
    ta = report.get("tracks_analysis") or {}
    lw = report.get("lightweight_timing") or {}
    ps = report.get("perfetto_strict") or {}

    stop_ms = float((events.get("record_stop") or {}).get("latency_ms", 9999.0))
    start_ms = float((events.get("record_start") or {}).get("latency_ms", 0.0))
    phase_windows = report.get("phase_windows_ms") or {}

    # Ensure unified threshold checks remain consistent even if called offline on a saved JSON
    checks.setdefault("stop_non_blocking_lt_thresh", stop_ms < float(th["max_stop_ms"]))
    checks.setdefault("ram_pss_under_budget", float(mem.get("peak_pss_mb", 0.0)) < float(th["ci_pss_budget_mb"]))
    checks.setdefault("zero_umd_req_id_neg1", int(log_audit.get("req_id_neg1_count", 0)) <= int(th["max_req_id_neg1"]))
    checks.setdefault("zero_umd_errors", int(log_audit.get("err_count", 0)) <= int(th["max_umd_errors"]))

    artifacts: List[str] = []
    if report_path:
        artifacts.append(report_path)
    tf = report.get("trace_file", "")
    if tf:
        artifacts.append(tf)
    for rec in report.get("recorded_files") or []:
        p = rec.get("path", "")
        if p and not rec.get("cleaned", False):
            artifacts.append(p)

    passed = bool(checks) and all(bool(v) for v in checks.values())
    rec_outputs = extract_recorded_nv12_outputs(report)
    trace_enabled = bool(report.get("trace_enabled", bool(tf or ps)))
    timing_blk = ta if ta else lw
    metrics = {
        "record_mode": report.get("record_mode", H.DEFAULT_THRESHOLDS.default_record_mode),
        "trace_enabled": trace_enabled,
        "timing_source": "perfetto_tracebox" if ta else "lightweight",
        "start_latency_ms": round(start_ms, 2),
        "stop_latency_ms": round(stop_ms, 2),
        "record_finalized": events.get("record_finalized") or {},
        "phases": list(phase_windows.keys()) if phase_windows else list(EXPECTED_PHASES),
        "max_gap_ms": timing_blk.get("max_gap_ms", 0.0),
        "p99_ms": timing_blk.get("p99_ms", 0.0),
        "gt_22ms": timing_blk.get("gt_22ms", 0),
        "thresh_violations": timing_blk.get("thresh_violations", 0),
        "lightweight_timing": lw,
        "perfetto_strict_passed": ps.get("passed") if ps else None,
        "memory_summary": mem,
        "delta_drops": report.get("delta_drops") or {},
        "umd_log_audit": log_audit,
        "recorded_files": report.get("recorded_files") or [],
        "recorded_outputs": rec_outputs,
        "checks": checks,
    }
    return H.make_case_result(
        case=CASE_NAME,
        verdict="PASS" if passed else "FAIL",
        metrics=metrics,
        thresholds=th,
        artifacts=artifacts,
    )


def run(ctx: H.CtsContext) -> Dict[str, Any]:
    th = ctx.thresholds.for_stage(CASE_NAME)
    if ctx.record_mode not in VALID_RECORD_MODES:
        return H.make_case_result(
            case=CASE_NAME,
            verdict="FAIL",
            metrics={
                "error": f"invalid record_mode={ctx.record_mode!r}; expected one of {VALID_RECORD_MODES}",
                "checks": {"valid_record_mode": False},
            },
            thresholds=th,
            artifacts=[],
        )

    if ctx.dry_run:
        return H.make_case_result(
            case=CASE_NAME,
            verdict="DRY_RUN",
            metrics={
                "dry_run": True,
                "delegates_to": "cam_load_test.execute_record_verify (--record-verify)",
                "record_mode": ctx.record_mode,
                "phases": list(EXPECTED_PHASES),
                "durations_sec": {
                    "pre": ctx.record_pre_sec,
                    "active": ctx.record_duration_sec,
                    "post": ctx.record_post_sec,
                },
                "stress_cores": ctx.stress_cores,
                "with_trace": bool(ctx.with_trace),
                "trace_mode": "perfetto_tracebox" if ctx.with_trace else "lightweight",
                "tracebox_cpus": ctx.tracebox_cpus if ctx.with_trace else "",
                "skip_perfetto": ctx.skip_perfetto,
                "keep_recording": ctx.keep_temp,
            },
            thresholds=th,
            artifacts=[],
        )

    if H.SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, H.SCRIPTS_DIR)
    import cam_load_test as load_test  # noqa: E402

    ns = argparse.Namespace(
        record_mode=ctx.record_mode,
        stress_cores=ctx.stress_cores,
        ram_budget_mb=float(th["ci_pss_budget_mb"]),
        with_http_mjpeg=ctx.with_http_mjpeg,
        record_trace_mask=str(th["trace_mask"]),
        record_pre_sec=ctx.record_pre_sec,
        record_duration_sec=ctx.record_duration_sec,
        record_post_sec=ctx.record_post_sec,
        with_trace=bool(ctx.with_trace),
        skip_perfetto=ctx.skip_perfetto,
        tracebox_cpus=ctx.tracebox_cpus,
        gap_thresh_ms=float(th["gap_thresh_ms"]),
        max_stop_ms=float(th["max_stop_ms"]),
        keep_recording=ctx.keep_temp,
        output=(
            H.make_unique_artifact_path(ctx.output_dir, f"cts_recording_{ctx.record_mode}")
            if ctx.output_dir
            else ""
        ),
        base_url=ctx.resolved_base_url(),
    )
    _, report, out_path = load_test.execute_record_verify(ns)
    return normalize_record_verify_report(report, th, report_path=out_path)
