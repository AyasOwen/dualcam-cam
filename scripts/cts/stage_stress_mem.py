#!/usr/bin/env python3
"""CTS Stage 5: stress_mem — multi-core CPU storm and PSS/RSS baseline -> peak -> rebound."""

import os
import time
from typing import Any, Dict, List, Optional, Tuple

from cts import harness as H

CASE_NAME = "stress_mem"
DESCRIPTION = "Multi-core CPU stress with dual-process smaps_rollup PSS/RSS baseline->peak->rebound"


def evaluate_stress_mem(
    memory_samples: List[Dict[str, Any]],
    th: Dict[str, Any],
    delta_drops: Optional[Dict[str, Any]] = None,
    umd_log_audit: Optional[Dict[str, Any]] = None,
    steady_fps: Optional[float] = None,
    require_smaps_rollup: bool = False,
    wide_lux: Optional[float] = None,
    exposure_ms: Optional[float] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Pure offline evaluator for baseline -> peak -> rebound memory & stress health."""
    summary = H.summarize_memory_samples(memory_samples or [])
    has_series = len(memory_samples or []) >= 3 and bool(summary)

    checks: Dict[str, bool] = {
        "has_baseline_peak_rebound": has_series,
        "baseline_pss_under_single_wide": (
            has_series and float(summary.get("baseline_pss_mb", 9999.0)) < float(th["single_wide_pss_max_mb"])
        ),
        "peak_pss_under_budget": (
            has_series and float(summary.get("peak_pss_mb", 9999.0)) < float(th["ci_pss_budget_mb"])
        ),
        "post_pss_under_budget": (
            has_series and float(summary.get("post_pss_mb", 9999.0)) < float(th["ci_pss_budget_mb"])
        ),
        "rebound_delta_within_thresh": (
            has_series
            and float(summary.get("rebound_delta_pss_mb", 9999.0)) <= float(th["mem_rebound_delta_max_mb"])
        ),
    }

    if require_smaps_rollup:
        checks["smaps_rollup_verified"] = bool(summary.get("smaps_rollup_verified", False))

    exp_cap_ms = float(th.get("exposure_cap_ms", H.DEFAULT_THRESHOLDS.exposure_cap_ms))
    exp_capped_floor = float(th.get("exposure_capped_min_fps", H.DEFAULT_THRESHOLDS.exposure_capped_min_fps))
    min_steady_fps = float(th["min_steady_fps"])
    exposure_capped = False
    fps_cap_reason = ""
    physical_max_fps: Optional[float] = None
    effective_min_fps = min_steady_fps

    if exposure_ms is not None and float(exposure_ms) > 0.0:
        physical_max_fps = round(1000.0 / float(exposure_ms), 2)

    if steady_fps is not None:
        fps_val = float(steady_fps)
        if (
            exposure_ms is not None
            and float(exposure_ms) >= exp_cap_ms
            and fps_val < min_steady_fps
        ):
            exposure_capped = True
            phys_cap = physical_max_fps if physical_max_fps is not None else 30.0
            effective_min_fps = round(min(exp_capped_floor, phys_cap * 0.90), 2)
            lux_str = f"{float(wide_lux):.1f}" if wide_lux is not None else "N/A"
            fps_cap_reason = (
                f"exposure-capped (exposure_ms={float(exposure_ms):.2f}ms >= {exp_cap_ms:.1f}ms, "
                f"wideLux={lux_str}, physical_max_fps={phys_cap:.1f}, steady_fps={fps_val:.1f})"
            )
            checks["post_cooldown_fps_ge_min"] = fps_val >= effective_min_fps
        else:
            checks["post_cooldown_fps_ge_min"] = fps_val >= min_steady_fps

    if delta_drops is not None:
        checks["zero_new_drops"] = (
            int(delta_drops.get("wide", 0)) <= int(th["max_drops"])
            and int(delta_drops.get("tele", 0)) <= int(th["max_drops"])
            and int(delta_drops.get("umd", 0)) <= int(th["max_drops"])
            and int(delta_drops.get("drq_stalls", 0)) <= int(th["max_drq_stalls"])
        )

    if umd_log_audit is not None:
        lc = umd_log_audit.get("counts") or {}
        checks["zero_umd_errors"] = int(lc.get("err", 0)) <= int(th["max_umd_errors"])
        checks["zero_req_id_neg1"] = int(lc.get("req_id_neg1", 0)) <= int(th["max_req_id_neg1"])

    lighting = {
        "wideLux": round(float(wide_lux), 1) if wide_lux is not None else None,
        "exposure_ms": round(float(exposure_ms), 2) if exposure_ms is not None else None,
        "physical_max_fps": physical_max_fps,
        "exposure_capped": exposure_capped,
        "effective_min_fps": effective_min_fps,
        "reason": fps_cap_reason,
    }
    metrics = {
        "memory_summary": summary,
        "memory_samples": list(memory_samples or []),
        "steady_fps": steady_fps,
        "wideLux": lighting["wideLux"],
        "exposure_ms": lighting["exposure_ms"],
        "exposure_capped": exposure_capped,
        "fps_cap_reason": fps_cap_reason,
        "lighting": lighting,
        "delta_drops": delta_drops,
        "umd_log_audit": umd_log_audit,
        "checks": checks,
    }
    return all(checks.values()), metrics


def run(ctx: H.CtsContext) -> Dict[str, Any]:
    th = ctx.thresholds.for_stage(CASE_NAME)
    if ctx.dry_run:
        return H.make_case_result(
            case=CASE_NAME,
            verdict="DRY_RUN",
            metrics={
                "dry_run": True,
                "target_url": ctx.resolved_base_url(),
                "stress_cores": ctx.stress_cores,
                "stress_duration_sec": ctx.stress_duration_sec,
                "planned_phases": [
                    "baseline (SINGLE_WIDE smaps_rollup RSS/PSS)",
                    f"stress_active ({ctx.stress_cores}-core CpuStorm + DUAL_SYNC + LocalPreview)",
                    "peak (smaps_rollup RSS/PSS sampling under load)",
                    "post_cooldown (SINGLE_WIDE recovery + rebound delta check)",
                ],
            },
            thresholds=th,
            artifacts=[],
        )

    http = ctx.make_http(timeout=8.0)
    memory_samples: List[Dict[str, Any]] = []
    settle_timeout_s = round(
        max(
            float(th.get("zoom_settle_timeout_s", H.DEFAULT_THRESHOLDS.zoom_settle_timeout_s)),
            float(th.get("zoom_hot_standby_cooldown_s", H.DEFAULT_THRESHOLDS.zoom_hot_standby_cooldown_s)) + H.DEFAULT_THRESHOLDS.zoom_settle_margin_s,
        ),
        2,
    )
    argus_guard = H.ArgusNiceGuard(process_name="nvargus-daemon", target_nice=-5)
    cam_rt_guard = H.CameraRtGuard(process_name="camera_preview_app")

    with argus_guard, cam_rt_guard, H.CpuStorm(ctx.stress_cores), H.TegrastatsMonitor(500) as tm, H.UmdLogWindow() as log_win:
        try:
            # 1. Baseline SINGLE_WIDE
            http.local_preview({"demand": "0"})
            http.main_cam("auto")
            http.zoom({"ratio": "1.0", "power_save": "1"})
            H.wait_for_power_mode(http, "SINGLE_WIDE", timeout_s=settle_timeout_s)
            time.sleep(0.8)

            st0 = http.stats()
            drq0 = http.drq_stats()
            w0, t0, u0 = int(st0.get("wideDrops", 0)), int(st0.get("teleDrops", 0)), int(st0.get("umdDrops", 0))
            s0 = int(drq0.get("stalls", 0))
            memory_samples.append(H.sample_memory_snapshot("baseline_single_wide"))

            # 2. Active dual-cam + local-preview stress window
            http.local_preview({"demand": "1"})
            http.zoom({"ratio": "1.0", "power_save": "0"})
            http.mode("dual")
            argus_guard.refresh()
            cam_rt_guard.refresh()
            time.sleep(0.6)
            memory_samples.append(H.sample_memory_snapshot("stress_dual_start"))

            half_s = max(0.5, float(ctx.stress_duration_sec) / 2.0)
            time.sleep(half_s)
            memory_samples.append(H.sample_memory_snapshot("stress_dual_mid"))
            time.sleep(half_s)
            memory_samples.append(H.sample_memory_snapshot("stress_dual_peak"))

            # 3. Cooldown recovery back to SINGLE_WIDE
            http.local_preview({"demand": "0"})
            http.main_cam("auto")
            http.zoom({"ratio": "1.0", "power_save": "1"})
            H.wait_for_power_mode(http, "SINGLE_WIDE", timeout_s=settle_timeout_s)
            time.sleep(1.5)
            memory_samples.append(H.sample_memory_snapshot("post_cooldown_single_wide"))

            st1 = http.stats()
            drq1 = http.drq_stats()
            delta_drops = {
                "wide": int(st1.get("wideDrops", 0)) - w0,
                "tele": int(st1.get("teleDrops", 0)) - t0,
                "umd": int(st1.get("umdDrops", 0)) - u0,
                "drq_stalls": int(drq1.get("stalls", 0)) - s0,
            }
            post_fps = float(st1.get("wideFps", 0.0))
            raw_lux = st1.get("wideLux", st0.get("wideLux"))
            raw_exp = st1.get("wideExpMs", st0.get("wideExpMs"))
            post_wide_lux = float(raw_lux) if raw_lux is not None else None
            post_exposure_ms = float(raw_exp) if raw_exp is not None else None
        finally:
            try:
                http.local_preview({"demand": "0"})
                http.main_cam("auto")
                http.zoom({"ratio": "1.0", "power_save": "1"})
            except Exception:
                pass

    log_audit = H.scan_umd_log_lines(log_win.lines)
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    passed, metrics = evaluate_stress_mem(
        memory_samples=memory_samples,
        th=th,
        delta_drops=delta_drops,
        umd_log_audit=log_audit,
        steady_fps=post_fps,
        require_smaps_rollup=is_root,
        wide_lux=post_wide_lux,
        exposure_ms=post_exposure_ms,
    )
    metrics["stress_cores"] = ctx.stress_cores
    metrics["power_mw"] = tm.summary()
    metrics["argus_protection"] = argus_guard.summary()
    metrics["camera_rt_protection"] = cam_rt_guard.summary()
    if not is_root:
        metrics["warning"] = (
            "non-root run: /proc/<nvargus_pid>/smaps_rollup unreadable; "
            "run with sudo for authoritative PSS baseline gate"
        )

    return H.make_case_result(
        case=CASE_NAME,
        verdict="PASS" if passed else "FAIL",
        metrics=metrics,
        thresholds=th,
        artifacts=[],
    )
