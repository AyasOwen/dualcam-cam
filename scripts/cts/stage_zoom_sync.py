#!/usr/bin/env python3
"""CTS Stage 3: zoom_sync — 1x<->8x SAT zoom transitions, dual-cam sync, and 3A-Sync matrix."""

import time
from typing import Any, Dict, List, Tuple

from cts import harness as H

CASE_NAME = "zoom_sync"
DESCRIPTION = "1x<->8x SAT zoom sweep & rapid switch, dual-cam sync lock, and 3A-Sync matrix"


def evaluate_zoom_sync_metrics(metrics: Dict[str, Any], th: Dict[str, Any]) -> Tuple[bool, Dict[str, bool]]:
    """Pure evaluation of zoom/sync/3A metrics against unified thresholds."""
    dd = metrics.get("delta_drops") or {}
    log_counts = (metrics.get("umd_log_audit") or {}).get("counts") or {}
    sw = metrics.get("zoom_switch") or {}
    sync_blk = metrics.get("dual_sync") or {}
    a3 = metrics.get("three_a_matrix") or {}

    checks = {
        "zoom_http_non_blocking": float(sw.get("zoom_http_max_ms", 9999.0)) < float(th["zoom_http_max_ms"]),
        "settle_single_tele_ok": bool(sw.get("settled_single_tele", False))
        and sw.get("tele_active_cam") == "TELE",
        "settle_single_wide_ok": bool(sw.get("settled_single_wide", False))
        and sw.get("wide_active_cam") == "WIDE",
        "dual_sync_mode_ok": sync_blk.get("mode") == "DUAL_SYNC",
        "dual_sync_locked": bool(sync_blk.get("sync_locked", False)),
        "three_a_matrix_ok": bool(a3.get("matrix_transitions_ok", False)),
        "three_a_deltas_within_thresh": (
            abs(float(a3.get("y_delta", 0.0))) <= float(th["three_a_y_delta_max"])
            and abs(float(a3.get("cb_delta", 0.0))) <= float(th["three_a_chroma_delta_max"])
            and abs(float(a3.get("cr_delta", 0.0))) <= float(th["three_a_chroma_delta_max"])
        ),
        "zero_new_drops": (
            int(dd.get("wide", 0)) <= int(th["max_drops"])
            and int(dd.get("tele", 0)) <= int(th["max_drops"])
            and int(dd.get("umd", 0)) <= int(th["max_drops"])
            and int(dd.get("drq_stalls", 0)) <= int(th["max_drq_stalls"])
        ),
        "zero_umd_errors": int(log_counts.get("err", 0)) <= int(th["max_umd_errors"]),
        "zero_req_id_neg1": int(log_counts.get("req_id_neg1", 0)) <= int(th["max_req_id_neg1"]),
    }
    return all(checks.values()), checks


def resolve_settle_timeout_s(th: Dict[str, Any]) -> float:
    """Compute power-mode settle timeout strictly exceeding the 5.5s hot-standby cooldown."""
    cooldown_s = float(th.get("zoom_hot_standby_cooldown_s", H.DEFAULT_THRESHOLDS.zoom_hot_standby_cooldown_s))
    configured_s = float(th.get("zoom_settle_timeout_s", H.DEFAULT_THRESHOLDS.zoom_settle_timeout_s))
    return round(max(configured_s, cooldown_s + H.DEFAULT_THRESHOLDS.zoom_settle_margin_s), 2)


def run(ctx: H.CtsContext) -> Dict[str, Any]:
    th = ctx.thresholds.for_stage(CASE_NAME)
    settle_timeout_s = resolve_settle_timeout_s(th)
    if ctx.dry_run:
        return H.make_case_result(
            case=CASE_NAME,
            verdict="DRY_RUN",
            metrics={
                "dry_run": True,
                "target_url": ctx.resolved_base_url(),
                "zoom_cycles": ctx.zoom_cycles,
                "settle_timeout_s": settle_timeout_s,
                "planned_steps": [
                    "baseline 1.0x SINGLE_WIDE",
                    "progressive sweep 1.0x -> 2.3x -> 2.65x -> 4.0x -> 8.0x",
                    f"{ctx.zoom_cycles}x rapid 1x<->8x switch cycles + settle SINGLE_TELE / SINGLE_WIDE",
                    "explicit DUAL_SYNC sync_locked + 3A-Sync matrix (all -> ae_only -> off -> all)",
                    "restore 1.0x power_save=1 & audit UMD logs/drops",
                ],
            },
            thresholds=th,
            artifacts=[],
        )

    http = ctx.make_http(timeout=8.0)
    artifacts: List[str] = []
    zoom_lats: List[float] = []
    modes_seen: List[str] = []

    with H.UmdLogWindow() as log_win:
        try:
            http.main_cam("auto")
            http.zoom({"ratio": "1.0", "power_save": "1"})
            H.wait_for_power_mode(http, "SINGLE_WIDE", timeout_s=settle_timeout_s)

            st0 = http.stats()
            drq0 = http.drq_stats()
            w0, t0, u0 = int(st0.get("wideDrops", 0)), int(st0.get("teleDrops", 0)), int(st0.get("umdDrops", 0))
            s0 = int(drq0.get("stalls", 0))

            z_info, _ = http.zoom()
            max_z = min(8.0, float(z_info.get("maxZoom", 8.0)))

            # 1. Progressive 1x -> 8x sweep
            for r in (1.5, 2.3, 2.65, 4.0, 6.0, max_z):
                zres, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
                zoom_lats.append(round(lat_ms, 2))
                modes_seen.append(str(zres.get("powerMode", "")))
                time.sleep(0.3)

            # 2. Rapid 1x <-> 8x cycles
            up_steps = [1.5, 2.6, 4.5, max_z]
            dn_steps = [5.0, 2.8, 1.5, 1.0]
            for _ in range(max(1, ctx.zoom_cycles)):
                for r in dn_steps:
                    zres, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
                    zoom_lats.append(round(lat_ms, 2))
                    time.sleep(0.03)
                for r in up_steps:
                    zres, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
                    zoom_lats.append(round(lat_ms, 2))
                    time.sleep(0.03)

            ok_tele, t_tele_ms, _ = H.wait_for_power_mode(http, "SINGLE_TELE", timeout_s=settle_timeout_s)
            z_tele, _ = http.zoom()

            for r in dn_steps:
                _, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
                zoom_lats.append(round(lat_ms, 2))
                time.sleep(0.03)
            ok_wide, t_wide_ms, _ = H.wait_for_power_mode(http, "SINGLE_WIDE", timeout_s=settle_timeout_s)
            z_wide, _ = http.zoom()

            # 3. Dual-cam sync & 3A-Sync matrix
            http.zoom({"ratio": "1.0", "power_save": "0"})
            m_dual, _ = http.mode("dual")
            time.sleep(0.8)
            st_dual = http.stats()

            r_ae, _ = http.three_a_sync("ae_only")
            time.sleep(0.3)
            r_off, _ = http.three_a_sync("off")
            time.sleep(0.3)
            r_all, _ = http.three_a_sync("all")
            time.sleep(0.6)
            a3_final, _ = http.three_a_sync()

            st1 = http.stats()
            drq1 = http.drq_stats()
            delta_drops = {
                "wide": int(st1.get("wideDrops", 0)) - w0,
                "tele": int(st1.get("teleDrops", 0)) - t0,
                "umd": int(st1.get("umdDrops", 0)) - u0,
                "drq_stalls": int(drq1.get("stalls", 0)) - s0,
            }
        finally:
            try:
                http.three_a_sync("all")
                http.main_cam("auto")
                http.zoom({"ratio": "1.0", "power_save": "1"})
            except Exception:
                pass

    metrics: Dict[str, Any] = {
        "zoom_switch": {
            "max_zoom_tested": max_z,
            "settle_timeout_s": settle_timeout_s,
            "zoom_http_max_ms": max(zoom_lats) if zoom_lats else 0.0,
            "modes_seen": modes_seen,
            "settled_single_tele": ok_tele,
            "settle_tele_ms": t_tele_ms,
            "tele_active_cam": z_tele.get("activeCamera", ""),
            "settled_single_wide": ok_wide,
            "settle_wide_ms": t_wide_ms,
            "wide_active_cam": z_wide.get("activeCamera", ""),
        },
        "dual_sync": {
            "mode": m_dual.get("mode", ""),
            "sync_locked": bool(st_dual.get("syncLocked", False)),
            "phase_delta_ms": float(st_dual.get("deltaMs", 0.0)),
            "wide_fps": float(st_dual.get("wideFps", 0.0)),
            "tele_fps": float(st_dual.get("teleFps", 0.0)),
        },
        "three_a_matrix": {
            "matrix_transitions_ok": (
                r_ae.get("mode") == "MASTER_SLAVE_AE"
                and r_off.get("mode") == "OFF"
                and r_all.get("mode") == "MASTER_SLAVE_ALL"
            ),
            "converged": bool(a3_final.get("converged", False)),
            "y_delta": float(a3_final.get("yDelta", 0.0)),
            "cb_delta": float(a3_final.get("cbDelta", 0.0)),
            "cr_delta": float(a3_final.get("crDelta", 0.0)),
            "sens_ratio": float(a3_final.get("sensRatio", 0.0)),
        },
        "delta_drops": delta_drops,
        "umd_log_audit": H.scan_umd_log_lines(log_win.lines),
    }

    passed, checks = evaluate_zoom_sync_metrics(metrics, th)
    metrics["checks"] = checks
    return H.make_case_result(
        case=CASE_NAME,
        verdict="PASS" if passed else "FAIL",
        metrics=metrics,
        thresholds=th,
        artifacts=artifacts,
    )
