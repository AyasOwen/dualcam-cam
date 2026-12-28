#!/usr/bin/env python3
"""CTS Stage 6: iq_offline — offline .nv12 IQ screening for finished stream + dual-sensor raw."""

import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

from cts import harness as H

CASE_NAME = "iq_offline"
DESCRIPTION = "Offline native NV12 IQ analysis (finished stream + dual-sensor raw via existing analyzers)"


def _compute_first_frame_pair_diff(wide_path: str, tele_path: str) -> Dict[str, Any]:
    """Compute first-frame Wide vs Tele NV12 color/luma deltas via cam_color_snapshot_diff."""
    if H.SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, H.SCRIPTS_DIR)
    import cam_color_snapshot_diff as color_diff  # noqa: E402
    import cam_iq_video_analyzer as iq_an  # noqa: E402

    ww, wh, _ = iq_an.infer_nv12_geometry(wide_path, 0, 0, 60.0)
    tw, th, _ = iq_an.infer_nv12_geometry(tele_path, 0, 0, 60.0)
    w_bytes = ww * wh * 3 // 2
    t_bytes = tw * th * 3 // 2

    with open(wide_path, "rb") as fw:
        w_raw = np.frombuffer(fw.read(w_bytes), dtype=np.uint8)
    with open(tele_path, "rb") as ft:
        t_raw = np.frombuffer(ft.read(t_bytes), dtype=np.uint8)
    if w_raw.size < w_bytes or t_raw.size < t_bytes:
        raise ValueError(f"incomplete NV12 frame in pair ({wide_path}, {tele_path})")

    wm = color_diff.compute_nv12_color_metrics(w_raw, ww, wh)
    tm = color_diff.compute_nv12_color_metrics(t_raw, tw, th)
    return {
        "wide": wm,
        "tele": tm,
        "d_mean_y": round(float(tm["mean_y"]) - float(wm["mean_y"]), 3),
        "d_rg": round(float(tm["rg"]) - float(wm["rg"]), 4),
        "d_bg": round(float(tm["bg"]) - float(wm["bg"]), 4),
        "d_cr": round(float(tm["cr"]) - float(wm["cr"]), 3),
        "d_cb": round(float(tm["cb"]) - float(wm["cb"]), 3),
    }


def _resolve_dual_raw_inputs(
    dual_raw_prefix: str = "",
    wide_nv12: str = "",
    tele_nv12: str = "",
) -> Tuple[str, str]:
    """Resolve (wide_path, tele_path) from either --dual-raw-prefix or explicit paths."""
    if dual_raw_prefix:
        if H.SCRIPTS_DIR not in sys.path:
            sys.path.insert(0, H.SCRIPTS_DIR)
        import cam_iq_video_analyzer as iq_an  # noqa: E402

        inp, wref = iq_an.resolve_prefix_paths(dual_raw_prefix)
        if wref:
            return wref, inp
        return inp, ""
    return wide_nv12, tele_nv12


def run_offline_nv12_analysis(
    th: Dict[str, Any],
    finished_nv12: str = "",
    dual_raw_prefix: str = "",
    wide_nv12: str = "",
    tele_nv12: str = "",
    keyframe_dir: str = "",
) -> Dict[str, Any]:
    """Pure offline entry point evaluating finished and/or dual-raw NV12 streams."""
    if H.SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, H.SCRIPTS_DIR)
    import cam_iq_video_analyzer as iq_an  # noqa: E402

    if not any([finished_nv12, dual_raw_prefix, wide_nv12, tele_nv12]):
        return H.make_case_result(
            case=CASE_NAME,
            verdict="FAIL",
            metrics={
                "error": "no_nv12_inputs_provided",
                "checks": {"inputs_provided": False},
            },
            thresholds=th,
            artifacts=[],
        )

    cfg = iq_an.AnalyzerConfig(
        max_keyframes=3,
        cast_rg_thresh=float(th["iq_cast_rg_max"]),
        cast_bg_thresh=float(th["iq_cast_bg_max"]),
        cast_ab_thresh=float(th["iq_cast_ab_max"]),
    )

    streams_report: Dict[str, Any] = {}
    checks: Dict[str, bool] = {}
    artifacts: List[str] = []

    # 1. Finished stream (.nv12)
    if finished_nv12:
        if not os.path.isfile(finished_nv12):
            streams_report["finished"] = {"status": "FAIL", "error": f"file_not_found: {finished_nv12}"}
            checks["finished_stream_clean"] = False
        else:
            kf = os.path.join(keyframe_dir, "finished") if keyframe_dir else ""
            rep = iq_an.analyze_stream(finished_nv12, cfg, wide_ref_path="", keyframe_dir=kf)
            streams_report["finished"] = {
                "path": finished_nv12,
                "status": rep["status"],
                "analyzed_frames": rep["analyzed_frames"],
                "summary": rep["summary"],
                "attributions": rep.get("attributions") or [],
            }
            checks["finished_stream_clean"] = (rep["status"] == "PASS")
            artifacts.append(finished_nv12)
            for item in rep.get("exported_keyframes") or []:
                if item.get("png_path"):
                    artifacts.append(item["png_path"])

    # 2. Dual-sensor raw (.nv12): prefix or explicit wide + tele
    pair_diff = None
    if dual_raw_prefix or wide_nv12 or tele_nv12:
        try:
            w_path, t_path = _resolve_dual_raw_inputs(dual_raw_prefix, wide_nv12, tele_nv12)
        except Exception as exc:
            streams_report["dual_raw"] = {"status": "FAIL", "error": str(exc)}
            checks["dual_raw_resolved"] = False
            w_path, t_path = "", ""

        if w_path:
            if not os.path.isfile(w_path):
                streams_report["dual_raw_wide"] = {"status": "FAIL", "error": f"file_not_found: {w_path}"}
                checks["dual_raw_wide_clean"] = False
            else:
                kf = os.path.join(keyframe_dir, "dual_raw_wide") if keyframe_dir else ""
                rep_w = iq_an.analyze_stream(w_path, cfg, wide_ref_path="", keyframe_dir=kf)
                streams_report["dual_raw_wide"] = {
                    "path": w_path,
                    "status": rep_w["status"],
                    "analyzed_frames": rep_w["analyzed_frames"],
                    "summary": rep_w["summary"],
                    "attributions": rep_w.get("attributions") or [],
                }
                checks["dual_raw_wide_clean"] = (rep_w["status"] == "PASS")
                artifacts.append(w_path)
                for item in rep_w.get("exported_keyframes") or []:
                    if item.get("png_path"):
                        artifacts.append(item["png_path"])

        if t_path:
            if not os.path.isfile(t_path):
                streams_report["dual_raw_tele"] = {"status": "FAIL", "error": f"file_not_found: {t_path}"}
                checks["dual_raw_tele_clean"] = False
            else:
                kf = os.path.join(keyframe_dir, "dual_raw_tele") if keyframe_dir else ""
                wref = w_path if (w_path and os.path.isfile(w_path)) else ""
                rep_t = iq_an.analyze_stream(t_path, cfg, wide_ref_path=wref, keyframe_dir=kf)
                streams_report["dual_raw_tele"] = {
                    "path": t_path,
                    "wide_ref_path": wref,
                    "status": rep_t["status"],
                    "analyzed_frames": rep_t["analyzed_frames"],
                    "summary": rep_t["summary"],
                    "attributions": rep_t.get("attributions") or [],
                }
                checks["dual_raw_tele_clean"] = (rep_t["status"] == "PASS")
                artifacts.append(t_path)
                for item in rep_t.get("exported_keyframes") or []:
                    if item.get("png_path"):
                        artifacts.append(item["png_path"])

        if w_path and t_path and os.path.isfile(w_path) and os.path.isfile(t_path):
            pair_diff = _compute_first_frame_pair_diff(w_path, t_path)
            checks["dual_pair_luma_within_thresh"] = abs(pair_diff["d_mean_y"]) <= float(
                th["iq_matched_y_diff_max"]
            )
            checks["dual_pair_rg_within_thresh"] = abs(pair_diff["d_rg"]) <= float(th["iq_cast_rg_max"])
            checks["dual_pair_bg_within_thresh"] = abs(pair_diff["d_bg"]) <= float(th["iq_cast_bg_max"])

    passed = bool(checks) and all(checks.values())
    metrics: Dict[str, Any] = {
        "streams": streams_report,
        "pair_color_diff": pair_diff,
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
    if ctx.dry_run:
        return H.make_case_result(
            case=CASE_NAME,
            verdict="DRY_RUN",
            metrics={
                "dry_run": True,
                "offline_only": True,
                "inputs": {
                    "finished_nv12": ctx.finished_nv12,
                    "dual_raw_prefix": ctx.dual_raw_prefix,
                    "wide_nv12": ctx.wide_nv12,
                    "tele_nv12": ctx.tele_nv12,
                },
                "analyzers": [
                    "scripts/cam_iq_video_analyzer.py (analyze_stream + resolve_prefix_paths)",
                    "scripts/cam_color_snapshot_diff.py (compute_nv12_color_metrics)",
                ],
            },
            thresholds=th,
            artifacts=[],
        )

    return run_offline_nv12_analysis(
        th=th,
        finished_nv12=ctx.finished_nv12,
        dual_raw_prefix=ctx.dual_raw_prefix,
        wide_nv12=ctx.wide_nv12,
        tele_nv12=ctx.tele_nv12,
        keyframe_dir=ctx.iq_keyframe_dir,
    )
