#!/usr/bin/env python3
"""CTS Stage 2: timing — steady 60fps, per-frame intervals, HW TSC SOF monotonicity, zero req_id=-1."""

import os
import time
from typing import Any, Dict, List, Optional, Tuple

from cts import harness as H

CASE_NAME = "timing"
DESCRIPTION = "Steady-state 60fps, per-frame interval jitter, HW TSC SOF monotonicity, and zero req_id=-1"


def evaluate_timing_offline(
    counters: List[Tuple[float, str, int]],
    log_lines: List[str],
    th: Dict[str, Any],
    slices: Optional[Dict[str, Dict[str, Any]]] = None,
    strict_report: Optional[Dict[str, Any]] = None,
    stats_delta: Optional[Dict[str, Any]] = None,
    lightweight_timing: Optional[Dict[str, Any]] = None,
    require_trace: Optional[bool] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Pure offline evaluator for timing metrics (lightweight timestamps/logs by default, or Perfetto trace)."""
    gap_thresh_ms = float(th["gap_thresh_ms"])
    min_fps = float(th["min_steady_fps"])
    use_trace_tracks = bool(counters) if require_trace is None else bool(require_trace)
    intervals = H.analyze_frame_intervals(counters or [], gap_thresh_ms=gap_thresh_ms) if use_trace_tracks else {}
    lw = (
        lightweight_timing
        if lightweight_timing is not None
        else H.analyze_lightweight_frame_timestamps(log_lines=log_lines or [], gap_thresh_ms=gap_thresh_ms)
    )
    tsc_mono = H.check_tsc_sof_monotonicity(log_lines or [], counters or [])
    log_audit = H.scan_umd_log_lines(log_lines or [])
    lc = log_audit["counts"]

    tracks_overall = {
        name: blk.get("overall", {}) for name, blk in (intervals.get("tracks") or {}).items()
    }
    primary_fps: Optional[float] = None
    if use_trace_tracks:
        primary_fps = 0.0
        for track in ("MasterCam_Frame", "UMD_FrameOut", "CAM0_Wide_Frame", "LocalPreview_Frame"):
            if track in tracks_overall and tracks_overall[track].get("frames", 0) >= 2:
                primary_fps = float(tracks_overall[track].get("fps", 0.0))
                break
        max_gap_ms = float(intervals.get("max_gap_ms", 0.0))
        p99_ms = float(intervals.get("p99_ms", 0.0))
        gt_22ms = int(intervals.get("gt_22ms", 0))
        thresh_violations = int(intervals.get("thresh_violations", 0))
        timing_source = "perfetto_tracebox"
    else:
        primary_fps = lw.get("primary_fps")
        max_gap_ms = float(lw.get("max_gap_ms", 0.0))
        p99_ms = float(lw.get("p99_ms", 0.0))
        gt_22ms = int(lw.get("gt_22ms", 0))
        thresh_violations = int(lw.get("thresh_violations", 0))
        tracks_overall = dict(lw.get("tracks") or {})
        timing_source = "lightweight"

    checks: Dict[str, bool] = {}
    if use_trace_tracks:
        checks["has_frame_tracks"] = bool(tracks_overall)
        checks["steady_fps_ge_min"] = float(primary_fps or 0.0) >= min_fps
        checks["frame_gaps_within_thresh"] = bool(intervals.get("passed", False))
    else:
        if primary_fps is not None:
            checks["steady_fps_ge_min"] = float(primary_fps) >= min_fps
        checks["frame_gaps_within_thresh"] = bool(lw.get("passed", True))

    checks.update(
        {
            "tsc_sof_monotonic_and_enabled": bool(tsc_mono.get("passed", False))
            and int(tsc_mono.get("tsc_disabled_count", 0)) <= int(th["max_tsc_disabled"]),
            "zero_req_id_neg1": int(lc.get("req_id_neg1", 0)) <= int(th["max_req_id_neg1"]),
            "zero_umd_errors": int(lc.get("err", 0)) <= int(th["max_umd_errors"]),
            "zero_deadline_exceeded": int(lc.get("deadline_exceeded", 0)) == 0,
            "zero_libargus_gap_gt_25ms": int(lc.get("gap_gt_25ms", 0)) == 0,
        }
    )

    if strict_report is not None:
        checks["perfetto_strict_passed"] = bool(strict_report.get("passed", False))

    if stats_delta is not None:
        checks["zero_new_drops"] = (
            int(stats_delta.get("wide", 0)) <= int(th["max_drops"])
            and int(stats_delta.get("tele", 0)) <= int(th["max_drops"])
            and int(stats_delta.get("umd", 0)) <= int(th["max_drops"])
            and int(stats_delta.get("drq_stalls", 0)) <= int(th["max_drq_stalls"])
        )

    slice_checks = {}
    if slices:
        pr = slices.get("CHI::ProcessRequest")
        if pr and "avg_ms" in pr:
            slice_checks["process_request_avg_lt_thresh"] = float(pr["avg_ms"]) < float(
                th["process_request_max_ms"]
            )
        sd = slices.get("CamPipeline::Dispatch")
        if sd and "avg_ms" in sd:
            slice_checks["stream_dispatch_avg_lt_thresh"] = float(sd["avg_ms"]) < float(
                th["stream_dispatch_max_ms"]
            )
        checks.update(slice_checks)

    metrics = {
        "timing_source": timing_source,
        "trace_enabled": use_trace_tracks,
        "nominal_period_ms": float(th["frame_period_ms"]),
        "primary_fps": round(float(primary_fps), 2) if primary_fps is not None else None,
        "max_gap_ms": round(max_gap_ms, 3),
        "p99_ms": round(p99_ms, 3),
        "gt_22ms": gt_22ms,
        "thresh_violations": thresh_violations,
        "tracks": tracks_overall,
        "lightweight_timing": lw,
        "tsc_sof_monotonicity": tsc_mono,
        "umd_log_audit": log_audit,
        "slices": slices or {},
        "perfetto_strict": strict_report,
        "delta_drops": stats_delta,
        "checks": checks,
    }
    return all(checks.values()), metrics


def run(ctx: H.CtsContext) -> Dict[str, Any]:
    th = ctx.thresholds.for_stage(CASE_NAME)
    if ctx.dry_run:
        planned = [
            f"steady-state >= {th['min_steady_fps']:.1f} fps (nominal {th['frame_period_ms']:.2f}ms period)",
            f"lightweight per-frame timestamps & log gap audit (MaxGap / P99 / >{th['gap_thresh_ms']:g}ms <= 0)",
            "HW TSC SOF monotonicity (tsc=1, zero tsc=0, zero timestamp/seq regressions)",
            f"UMD log zero req_id=-1, zero ERR, zero DEADLINE_EXCEEDED, zero >{th['umd_gap_warn_ms']:g}ms gaps, zero drops",
        ]
        if ctx.with_trace:
            planned.append(
                f"optional Perfetto/tracebox --strict zero violations (pinned CPUs {ctx.tracebox_cpus})"
            )
        return H.make_case_result(
            case=CASE_NAME,
            verdict="DRY_RUN",
            metrics={
                "dry_run": True,
                "mode": "offline" if (ctx.trace_file or ctx.umd_log_file) else "live",
                "with_trace": bool(ctx.with_trace),
                "trace_mode": "perfetto_tracebox" if ctx.with_trace else "lightweight",
                "tracebox_cpus": ctx.tracebox_cpus if ctx.with_trace else "",
                "trace_file": ctx.trace_file,
                "umd_log_file": ctx.umd_log_file,
                "duration_sec": ctx.timing_duration_sec,
                "planned_checks": planned,
            },
            thresholds=th,
            artifacts=[],
        )

    artifacts: List[str] = []

    # Offline trace/log evaluation path (zero hardware/port side effects)
    if ctx.trace_file or ctx.umd_log_file:
        counters: List[Tuple[float, str, int]] = []
        strict_rep = None
        if ctx.trace_file:
            if not os.path.isfile(ctx.trace_file):
                return H.make_case_result(
                    case=CASE_NAME,
                    verdict="FAIL",
                    metrics={"error": f"trace_file_not_found: {ctx.trace_file}", "checks": {"trace_exists": False}},
                    thresholds=th,
                    artifacts=[],
                )
            counters, _ = H.parse_trace_atrace(ctx.trace_file)
            artifacts.append(ctx.trace_file)
        log_lines: List[str] = []
        if ctx.umd_log_file:
            if not os.path.isfile(ctx.umd_log_file):
                return H.make_case_result(
                    case=CASE_NAME,
                    verdict="FAIL",
                    metrics={"error": f"umd_log_not_found: {ctx.umd_log_file}", "checks": {"log_exists": False}},
                    thresholds=th,
                    artifacts=artifacts,
                )
            with open(ctx.umd_log_file, "r", encoding="utf-8", errors="replace") as f:
                log_lines = f.read().splitlines()
            artifacts.append(ctx.umd_log_file)
        passed, metrics = evaluate_timing_offline(
            counters=counters,
            log_lines=log_lines,
            th=th,
            strict_report=strict_rep,
            require_trace=bool(ctx.trace_file),
        )
        return H.make_case_result(
            case=CASE_NAME,
            verdict="PASS" if passed else "FAIL",
            metrics=metrics,
            thresholds=th,
            artifacts=artifacts,
        )

    # Live timing capture path (default: lightweight timestamps & logs; optional: --with-trace)
    http = ctx.make_http(timeout=6.0)
    stats_samples: List[Dict[str, Any]] = []
    with H.UmdLogWindow() as log_win:
        st0 = http.stats()
        drq0 = http.drq_stats()
        w0, t0, u0 = int(st0.get("wideDrops", 0)), int(st0.get("teleDrops", 0)), int(st0.get("umdDrops", 0))
        s0 = int(drq0.get("stalls", 0))

        counters = []
        slices = {}
        strict_rep = None
        http.local_preview({"demand": "1"})
        try:
            time.sleep(0.25)
            if ctx.with_trace:
                perf = H.capture_perfetto_summary(
                    duration_sec=ctx.timing_duration_sec,
                    trace_mask=str(th["trace_mask"]),
                    tracebox_cpus=ctx.tracebox_cpus,
                )
                slices = perf.get("slices") or {}
                tf = perf.get("trace_file", "")
                if tf:
                    artifacts.append(tf)
                if perf.get("ok") and tf and os.path.isfile(tf):
                    counters, _ = H.parse_trace_atrace(tf)
                    strict_rep = H.run_perfetto_strict_gate(tf, gap_thresh_ms=float(th["gap_thresh_ms"]))
                else:
                    strict_rep = {
                        "rc": perf.get("rc", -1),
                        "passed": False,
                        "error": perf.get("error") or perf.get("note", "perfetto capture failed"),
                    }
            else:
                win_sec = max(1.0, float(ctx.timing_duration_sec))
                t_end = time.monotonic() + win_sec
                while True:
                    snap = http.stats()
                    stats_samples.append(
                        {
                            "boottime_ms": round(H.boottime_ms(), 3),
                            "wideFps": snap.get("wideFps"),
                            "localPreviewFps": snap.get("localPreviewFps"),
                            "localPreviewFrames": snap.get("localPreviewFrames"),
                            "localPreviewRenderMs": snap.get("localPreviewRenderMs"),
                            "deltaMs": snap.get("deltaMs"),
                        }
                    )
                    rem = t_end - time.monotonic()
                    if rem <= 0.0:
                        break
                    time.sleep(min(0.2, rem))
        finally:
            try:
                http.local_preview({"demand": "0"})
            except Exception:
                pass

        st1 = http.stats()
        drq1 = http.drq_stats()
        if not ctx.with_trace:
            stats_samples.append(
                {
                    "boottime_ms": round(H.boottime_ms(), 3),
                    "wideFps": st1.get("wideFps"),
                    "localPreviewFps": st1.get("localPreviewFps"),
                    "localPreviewFrames": st1.get("localPreviewFrames"),
                    "localPreviewRenderMs": st1.get("localPreviewRenderMs"),
                    "deltaMs": st1.get("deltaMs"),
                }
            )
        delta_drops = {
            "wide": int(st1.get("wideDrops", 0)) - w0,
            "tele": int(st1.get("teleDrops", 0)) - t0,
            "umd": int(st1.get("umdDrops", 0)) - u0,
            "drq_stalls": int(drq1.get("stalls", 0)) - s0,
        }

    lw_timing = (
        None
        if ctx.with_trace
        else H.analyze_lightweight_frame_timestamps(
            log_lines=log_win.lines,
            stats_samples=stats_samples,
            gap_thresh_ms=float(th["gap_thresh_ms"]),
        )
    )
    passed, metrics = evaluate_timing_offline(
        counters=counters,
        log_lines=log_win.lines,
        th=th,
        slices=slices,
        strict_report=strict_rep,
        stats_delta=delta_drops,
        lightweight_timing=lw_timing,
        require_trace=bool(ctx.with_trace),
    )
    metrics["tracebox_cpus"] = ctx.tracebox_cpus if ctx.with_trace else ""

    return H.make_case_result(
        case=CASE_NAME,
        verdict="PASS" if passed else "FAIL",
        metrics=metrics,
        thresholds=th,
        artifacts=artifacts,
    )
