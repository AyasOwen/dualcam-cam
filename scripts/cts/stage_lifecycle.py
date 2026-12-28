#!/usr/bin/env python3
"""CTS Stage 1: lifecycle — start/stop contract, repeated start/stop, illegal params, release check."""

import os
import time
from typing import Any, Dict, Tuple

from cts import harness as H

CASE_NAME = "lifecycle"
DESCRIPTION = "Start/stop contract, repeated start/stop idempotency, illegal parameters, and resource release"


def evaluate_lifecycle_metrics(metrics: Dict[str, Any], th: Dict[str, Any]) -> Tuple[bool, Dict[str, bool]]:
    """Pure evaluation of lifecycle contract metrics against unified thresholds."""
    dd = metrics.get("delta_drops") or {}
    log_counts = (metrics.get("umd_log_audit") or {}).get("counts") or {}
    repeat = metrics.get("repeat_start_stop") or {}
    illegal = metrics.get("illegal_params") or {}
    release = metrics.get("release_check") or {}

    checks = {
        "process_and_api_alive": bool((metrics.get("contract") or {}).get("stats_ok", False))
        and bool((metrics.get("contract") or {}).get("streams_ok", False)),
        "repeat_preview_demand_ok": bool(repeat.get("preview_demand_ok", False)),
        "repeat_recording_cycles_ok": bool(repeat.get("recording_cycles_ok", False)),
        "repeat_stop_latency_ok": float(repeat.get("max_stop_ms", 9999.0)) < float(th["max_stop_ms"]),
        "idempotent_idle_stop_ok": bool(repeat.get("idle_stop_ok", False)),
        "illegal_format_rejected": bool(illegal.get("invalid_format_rejected", False)),
        "unknown_endpoint_404": int(illegal.get("unknown_endpoint_status", 0)) == 404,
        "negative_zoom_guarded": bool(illegal.get("negative_zoom_guarded", False)),
        "server_responsive_after_illegal": bool(illegal.get("post_illegal_stats_ok", False)),
        "release_idle_and_cleaned": bool(release.get("demand_off", False))
        and bool(release.get("recording_idle", False))
        and bool(release.get("temp_files_cleaned", False))
        and bool(release.get("config_clean", False)),
        "zero_new_drops": (
            int(dd.get("wide", 0)) <= int(th["max_drops"])
            and int(dd.get("tele", 0)) <= int(th["max_drops"])
            and int(dd.get("umd", 0)) <= int(th["max_drops"])
            and int(dd.get("drq_stalls", 0)) <= int(th["max_drops"])
        ),
        "zero_umd_errors": int(log_counts.get("err", 0)) <= int(th["max_umd_errors"]),
        "zero_req_id_neg1": int(log_counts.get("req_id_neg1", 0)) <= int(th["max_req_id_neg1"]),
    }
    return all(checks.values()), checks


def run(ctx: H.CtsContext) -> Dict[str, Any]:
    th = ctx.thresholds.for_stage(CASE_NAME)
    if ctx.dry_run:
        return H.make_case_result(
            case=CASE_NAME,
            verdict="DRY_RUN",
            metrics={
                "dry_run": True,
                "target_url": ctx.resolved_base_url(),
                "planned_steps": [
                    "probe_processes + /stats & /streams contract check",
                    "repeat /local-preview?demand=1/0 idempotent toggle",
                    "2x repeat /local-preview?record=start/stop + async finalize + idle stop",
                    "illegal params: /format?fmt=INVALID_CTS_FMT, /cts_404_probe, /zoom?ratio=-5.0",
                    "release check: demand=0, recordingState=IDLE, temp cleanup, override config clean",
                ],
            },
            thresholds=th,
            artifacts=[],
        )

    http = ctx.make_http(timeout=6.0)
    artifacts = []
    metrics: Dict[str, Any] = {
        "processes": H.probe_processes(),
        "contract": {},
        "repeat_start_stop": {},
        "illegal_params": {},
        "release_check": {},
        "delta_drops": {},
        "umd_log_audit": {},
    }

    with H.UmdLogWindow() as log_win, ctx.make_cleaner() as cleaner:
        try:
            st0 = http.stats()
            drq0 = http.drq_stats()
            streams_resp = http.streams()
            metrics["contract"] = {
                "stats_ok": bool(st0.get("mode")),
                "streams_ok": isinstance(streams_resp.get("streams"), list) and len(streams_resp["streams"]) > 0,
                "initial_mode": st0.get("mode", ""),
                "stream_count": len(streams_resp.get("streams") or []),
            }
            w0 = int(st0.get("wideDrops", 0))
            t0 = int(st0.get("teleDrops", 0))
            u0 = int(st0.get("umdDrops", 0))
            s0 = int(drq0.get("stalls", 0))

            # 1. Repeated local-preview demand start/stop idempotency
            d_on1, _ = http.local_preview({"demand": "1"})
            d_on2, _ = http.local_preview({"demand": "1"})
            time.sleep(0.2)
            d_off1, _ = http.local_preview({"demand": "0"})
            d_off2, _ = http.local_preview({"demand": "0"})
            preview_demand_ok = (
                bool(d_on1.get("localDemand"))
                and bool(d_on2.get("localDemand"))
                and (not bool(d_off1.get("localDemand")))
                and (not bool(d_off2.get("localDemand")))
            )

            # 2. Repeated recording start/stop cycles + idle stop idempotency
            http.local_preview({"demand": "1"})
            time.sleep(0.25)
            cycle_ok = True
            stop_lats = []
            for _ in range(2):
                r_start, _ = http.local_preview({"record": "start"})
                rec_path = r_start.get("recordingPath", "")
                if rec_path:
                    cleaner.track(rec_path)
                time.sleep(0.35)
                r_stop, stop_ms = http.local_preview({"record": "stop"})
                stop_lats.append(round(stop_ms, 2))
                fin_ok, _, _ = H.wait_recording_finalized(
                    http, "finished", timeout_sec=float(th["max_finalize_wait_ms"]) / 1000.0
                )
                if (
                    r_start.get("result") not in ("SUCCESS", "CAM_RESULT_SUCCESS")
                    or r_stop.get("result") not in ("SUCCESS", "CAM_RESULT_SUCCESS")
                    or not fin_ok
                ):
                    cycle_ok = False

            # Idempotent stop while already IDLE (finished + dual-raw)
            idle_lp_stop, _ = http.local_preview({"record": "stop"})
            idle_vid_stop, _ = http.video("stop")
            idle_stop_ok = (
                str(idle_lp_stop.get("recordingState", "IDLE")).upper() in ("", "IDLE")
                and str(idle_vid_stop.get("recordingState", "IDLE")).upper() in ("", "IDLE")
            )
            metrics["repeat_start_stop"] = {
                "preview_demand_ok": preview_demand_ok,
                "recording_cycles_ok": cycle_ok,
                "stop_latencies_ms": stop_lats,
                "max_stop_ms": max(stop_lats) if stop_lats else 9999.0,
                "idle_stop_ok": idle_stop_ok,
            }

            # 3. Illegal parameter handling (server must reject cleanly and stay healthy)
            fmt_status, _, fmt_json, _ = http.format_query({"fmt": "INVALID_CTS_FMT"})
            fmt_rejected = (fmt_status in (400, 404, 501)) or (
                isinstance(fmt_json, dict)
                and fmt_json.get("result") not in ("SUCCESS", "CAM_RESULT_SUCCESS", None)
            )
            nf_status, _, _, _ = http.request_raw("/cts_nonexistent_endpoint")
            z_neg, _ = http.zoom({"ratio": "-5.0"})
            neg_zoom_ok = float(z_neg.get("zoomRatio", 0.0)) >= 0.5
            st_post_illegal = http.stats()
            metrics["illegal_params"] = {
                "invalid_format_status": fmt_status,
                "invalid_format_rejected": fmt_rejected,
                "unknown_endpoint_status": nf_status,
                "negative_zoom_ratio_after": z_neg.get("zoomRatio"),
                "negative_zoom_guarded": neg_zoom_ok,
                "post_illegal_stats_ok": bool(st_post_illegal.get("mode")),
            }

            # 4. Release check
            lp_final, _ = http.local_preview({"demand": "0"})
            st1 = http.stats()
            drq1 = http.drq_stats()
            metrics["delta_drops"] = {
                "wide": int(st1.get("wideDrops", 0)) - w0,
                "tele": int(st1.get("teleDrops", 0)) - t0,
                "umd": int(st1.get("umdDrops", 0)) - u0,
                "drq_stalls": int(drq1.get("stalls", 0)) - s0,
            }
            cleaned_now = cleaner.cleanup_now()
            cfg_file = H.resolve_cfg_file()
            cfg_clean = True
            cfg_issues = []
            if os.path.isfile(cfg_file):
                with open(cfg_file, "r", encoding="utf-8", errors="replace") as f:
                    cfg_clean, cfg_issues = H.verify_override_config_clean(f.read())
            metrics["release_check"] = {
                "demand_off": not bool(lp_final.get("localDemand", True)),
                "recording_idle": str(lp_final.get("recordingState", "IDLE")).upper() in ("", "IDLE"),
                "temp_files_cleaned": all(not os.path.exists(p) for p in cleaned_now),
                "cleaned_count": len(cleaned_now),
                "cfg_file": cfg_file,
                "config_clean": cfg_clean,
                "config_issues": cfg_issues,
            }
        finally:
            try:
                http.local_preview({"demand": "0"})
            except Exception:
                pass

    metrics["umd_log_audit"] = H.scan_umd_log_lines(log_win.lines)
    passed, checks = evaluate_lifecycle_metrics(metrics, th)
    metrics["checks"] = checks
    return H.make_case_result(
        case=CASE_NAME,
        verdict="PASS" if passed else "FAIL",
        metrics=metrics,
        thresholds=th,
        artifacts=artifacts,
    )
