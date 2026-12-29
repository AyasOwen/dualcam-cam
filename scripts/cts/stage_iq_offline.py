#!/usr/bin/env python3
"""CTS Stage 6: iq_offline — offline .nv12 IQ screening for finished stream + dual-sensor raw."""

import os
import sys
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from cts import harness as H

CASE_NAME = "iq_offline"
DESCRIPTION = "Offline native NV12 IQ analysis (finished stream + dual-sensor raw via existing analyzers)"


def _count_nv12_frames(path: str) -> int:
    """Count complete NV12 frames in a file using inferred geometry."""
    if not path or not os.path.isfile(path):
        return 0
    size_b = os.path.getsize(path)
    if size_b <= 0:
        return 0
    if H.SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, H.SCRIPTS_DIR)
    import cam_iq_video_analyzer as iq_an  # noqa: E402

    w, h, _ = iq_an.infer_nv12_geometry(path, 0, 0, H.DEFAULT_THRESHOLDS.target_fps)
    frame_bytes = w * h * 3 // 2
    return size_b // frame_bytes if frame_bytes > 0 else 0


def _compute_nv12_roi_color_metrics(
    raw_nv12: np.ndarray,
    width: int,
    height: int,
    roi_frac: float = 1.0,
) -> Dict[str, Any]:
    """Compute mean Y, R/G, B/G, Cb, Cr inside a centered ROI covering roi_frac of width/height."""
    expected = width * height * 3 // 2
    if raw_nv12.size != expected:
        raise ValueError(f"NV12 buffer size {raw_nv12.size} != expected {expected} ({width}x{height})")
    nv12 = raw_nv12.reshape((height * 3 // 2, width))
    bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    y_plane = nv12[:height, :]
    uv = nv12[height:, :].reshape((height // 2, width // 2, 2))

    frac = max(0.05, min(1.0, float(roi_frac)))
    rw = max(2, int(round(width * frac)))
    rh = max(2, int(round(height * frac)))
    x0 = max(0, (width - rw) // 2)
    y0 = max(0, (height - rh) // 2)
    x1 = min(width, x0 + rw)
    y1 = min(height, y0 + rh)

    roi_bgr = bgr[y0:y1, x0:x1]
    roi_y = y_plane[y0:y1, x0:x1].astype(np.float32)
    b = float(roi_bgr[:, :, 0].astype(np.float32).mean())
    g = float(roi_bgr[:, :, 1].astype(np.float32).mean())
    r = float(roi_bgr[:, :, 2].astype(np.float32).mean())

    uy0, uy1 = y0 // 2, max(y1 // 2, y0 // 2 + 1)
    ux0, ux1 = x0 // 2, max(x1 // 2, x0 // 2 + 1)
    cb = float(uv[uy0:uy1, ux0:ux1, 0].astype(np.float32).mean())
    cr = float(uv[uy0:uy1, ux0:ux1, 1].astype(np.float32).mean())

    return {
        "mean_y": round(float(roi_y.mean()), 2),
        "rg": round(r / max(1.0, g), 4),
        "bg": round(b / max(1.0, g), 4),
        "cb": round(cb, 2),
        "cr": round(cr, 2),
        "roi_frac": round(frac, 4),
        "roi_box": [int(x0), int(y0), int(x1), int(y1)],
    }


def _try_orb_aligned_overlap_diff(
    w_raw: np.ndarray,
    ww: int,
    wh: int,
    t_raw: np.ndarray,
    tw: int,
    th: int,
    fov_scale: float,
    tele_roi_frac: float,
) -> Dict[str, Any]:
    """Attempt ORB partial-affine Wide->Tele alignment inside Tele's central ROI.

    Matches OnlineSpatialAligner & verify_native_iq.py so physical stereo/optical-axis
    offsets (dx, dy, rot) do not introduce artificial scene-content luma bias.
    Returns empty dict when texture is insufficient (e.g., uniform synthetic test frames),
    letting callers cleanly fall back to geometric center_fov_roi.
    """
    w_nv12 = w_raw.reshape((wh * 3 // 2, ww))
    t_nv12 = t_raw.reshape((th * 3 // 2, tw))
    wy = w_nv12[:wh, :]
    ty = t_nv12[:th, :]

    # Crop Wide around center to ~1.6x Tele FOV so ORB keypoints share comparable pixel scale
    # (matching OnlineSpatialAligner's 38% tier for ~2.45x M12 Tele lenses).
    crop_frac = max(0.25, min(1.0, 1.6 / max(1.0, float(fov_scale))))
    cw = max(64, int(round(ww * crop_frac)))
    ch = max(64, int(round(wh * crop_frac)))
    cx0 = max(0, (ww - cw) // 2)
    cy0 = max(0, (wh - ch) // 2)
    wy_crop = wy[cy0 : cy0 + ch, cx0 : cx0 + cw]

    orb = cv2.ORB_create(800)
    kp_w, des_w = orb.detectAndCompute(wy_crop, None)
    kp_t, des_t = orb.detectAndCompute(ty, None)
    if des_w is None or des_t is None or len(kp_w) < 15 or len(kp_t) < 15:
        return {}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(des_w, des_t, k=2)
    pts_w = []
    pts_t = []
    for pair in knn:
        if len(pair) >= 2 and pair[0].distance < 0.78 * pair[1].distance:
            pw = kp_w[pair[0].queryIdx].pt
            pt = kp_t[pair[0].trainIdx].pt
            pts_w.append((pw[0] + cx0, pw[1] + cy0))
            pts_t.append((pt[0], pt[1]))
    if len(pts_w) < 15:
        return {}

    M, inliers = cv2.estimateAffinePartial2D(
        np.float32(pts_w),
        np.float32(pts_t),
        method=cv2.RANSAC,
        ransacReprojThreshold=8.0,
        maxIters=400,
        confidence=0.99,
    )
    if M is None or inliers is None:
        return {}
    n_inliers = int(inliers.sum())
    inlier_ratio = float(n_inliers) / float(len(pts_w))
    if n_inliers < 15 or inlier_ratio < 0.25:
        return {}

    a = float(M[0, 0])
    b_rot = float(M[1, 0])
    tx = float(M[0, 2])
    ty_off = float(M[1, 2])
    est_scale = float(np.hypot(a, b_rot))
    est_rot = float(np.degrees(np.arctan2(b_rot, a)))
    scale_lo = max(1.05, float(fov_scale) * 0.60)
    scale_hi = min(9.5, float(fov_scale) * 1.60)
    est_dx = float((a * (ww * 0.5) - b_rot * (wh * 0.5) + tx) - (tw * 0.5))
    est_dy = float((b_rot * (ww * 0.5) + a * (wh * 0.5) + ty_off) - (th * 0.5))
    if (
        not (scale_lo <= est_scale <= scale_hi)
        or abs(est_rot) > 25.0
        or abs(est_dx) > tw * 0.50
        or abs(est_dy) > th * 0.50
    ):
        return {}

    t_frac = max(0.10, min(1.0, float(tele_roi_frac)))
    rw = max(2, int(round(tw * t_frac)))
    rh = max(2, int(round(th * t_frac)))
    rx0 = max(0, (tw - rw) // 2)
    ry0 = max(0, (th - rh) // 2)
    rx1 = min(tw, rx0 + rw)
    ry1 = min(th, ry0 + rh)

    w_bgr = cv2.cvtColor(w_nv12, cv2.COLOR_YUV2BGR_NV12)
    t_bgr = cv2.cvtColor(t_nv12, cv2.COLOR_YUV2BGR_NV12)
    w_uv = w_nv12[wh:, :].reshape((wh // 2, ww // 2, 2))
    t_uv = t_nv12[th:, :].reshape((th // 2, tw // 2, 2))
    w_cb_full = cv2.resize(w_uv[:, :, 0], (ww, wh), interpolation=cv2.INTER_NEAREST)
    w_cr_full = cv2.resize(w_uv[:, :, 1], (ww, wh), interpolation=cv2.INTER_NEAREST)
    t_cb_full = cv2.resize(t_uv[:, :, 0], (tw, th), interpolation=cv2.INTER_NEAREST)
    t_cr_full = cv2.resize(t_uv[:, :, 1], (tw, th), interpolation=cv2.INTER_NEAREST)

    warped_wy = cv2.warpAffine(wy, M, (tw, th), flags=cv2.INTER_LINEAR)
    warped_wbgr = cv2.warpAffine(w_bgr, M, (tw, th), flags=cv2.INTER_LINEAR)
    warped_wcb = cv2.warpAffine(w_cb_full, M, (tw, th), flags=cv2.INTER_NEAREST)
    warped_wcr = cv2.warpAffine(w_cr_full, M, (tw, th), flags=cv2.INTER_NEAREST)
    valid_mask = cv2.warpAffine(np.full((wh, ww), 255, dtype=np.uint8), M, (tw, th), flags=cv2.INTER_NEAREST) > 250

    roi_mask = valid_mask[ry0:ry1, rx0:rx1]
    if int(roi_mask.sum()) < max(64, int(0.40 * rw * rh)):
        return {}

    wy_vals = warped_wy[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)
    ty_vals = ty[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)
    wbgr_vals = warped_wbgr[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)
    tbgr_vals = t_bgr[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)
    wcb_vals = warped_wcb[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)
    wcr_vals = warped_wcr[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)
    tcb_vals = t_cb_full[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)
    tcr_vals = t_cr_full[ry0:ry1, rx0:rx1][roi_mask].astype(np.float32)

    wb, wg, wr = float(wbgr_vals[:, 0].mean()), float(wbgr_vals[:, 1].mean()), float(wbgr_vals[:, 2].mean())
    tb, tg, tr = float(tbgr_vals[:, 0].mean()), float(tbgr_vals[:, 1].mean()), float(tbgr_vals[:, 2].mean())

    # Inverse-map the 4 corners of Tele's ROI back to Wide coordinates for diagnostic reporting
    M_inv = cv2.invertAffineTransform(M)
    corners_t = np.array([[rx0, ry0, 1.0], [rx1, ry0, 1.0], [rx0, ry1, 1.0], [rx1, ry1, 1.0]], dtype=np.float64)
    corners_w = corners_t @ M_inv.T
    wx0 = max(0, int(round(float(corners_w[:, 0].min()))))
    wy0_b = max(0, int(round(float(corners_w[:, 1].min()))))
    wx1 = min(ww, int(round(float(corners_w[:, 0].max()))))
    wy1_b = min(wh, int(round(float(corners_w[:, 1].max()))))

    wm_aligned = {
        "mean_y": round(float(wy_vals.mean()), 2),
        "rg": round(wr / max(1.0, wg), 4),
        "bg": round(wb / max(1.0, wg), 4),
        "cb": round(float(wcb_vals.mean()), 2),
        "cr": round(float(wcr_vals.mean()), 2),
        "roi_frac": round(t_frac / max(1.0, est_scale), 4),
        "roi_box": [wx0, wy0_b, wx1, wy1_b],
    }
    tm_aligned = {
        "mean_y": round(float(ty_vals.mean()), 2),
        "rg": round(tr / max(1.0, tg), 4),
        "bg": round(tb / max(1.0, tg), 4),
        "cb": round(float(tcb_vals.mean()), 2),
        "cr": round(float(tcr_vals.mean()), 2),
        "roi_frac": round(t_frac, 4),
        "roi_box": [int(rx0), int(ry0), int(rx1), int(ry1)],
    }
    return {
        "alignment_mode": "orb_aligned_overlap",
        "orb_alignment": {
            "inliers": n_inliers,
            "inlier_ratio": round(inlier_ratio, 3),
            "scale": round(est_scale, 3),
            "dx": round(est_dx, 2),
            "dy": round(est_dy, 2),
            "rot_deg": round(est_rot, 2),
            "valid_pixels": int(roi_mask.sum()),
        },
        "wide": wm_aligned,
        "tele": tm_aligned,
        "d_mean_y": round(float(tm_aligned["mean_y"]) - float(wm_aligned["mean_y"]), 3),
        "d_rg": round(float(tm_aligned["rg"]) - float(wm_aligned["rg"]), 4),
        "d_bg": round(float(tm_aligned["bg"]) - float(wm_aligned["bg"]), 4),
        "d_cr": round(float(tm_aligned["cr"]) - float(wm_aligned["cr"]), 3),
        "d_cb": round(float(tm_aligned["cb"]) - float(wm_aligned["cb"]), 3),
    }


def _compute_pair_frame_diff(
    wide_path: str,
    tele_path: str,
    frame_idx: int = 0,
    fov_scale: float = H.DEFAULT_THRESHOLDS.iq_dual_fov_scale,
    tele_roi_frac: float = H.DEFAULT_THRESHOLDS.iq_tele_center_roi_frac,
) -> Dict[str, Any]:
    """Compute Wide vs Tele NV12 color/luma deltas on physically aligned central ROIs.

    First attempts ORB partial-affine alignment (matching OnlineSpatialAligner &
    verify_native_iq.py) to compensate for physical stereo/optical-axis offsets (dx, dy, rot).
    Falls back cleanly to geometric center-FOV ROI (tele_roi_frac / fov_scale) when texture
    is insufficient (e.g., uniform synthetic frames); geometric center & full-frame metrics
    are always preserved as reference fields.
    """
    if H.SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, H.SCRIPTS_DIR)
    import cam_iq_video_analyzer as iq_an  # noqa: E402

    ww, wh, _ = iq_an.infer_nv12_geometry(wide_path, 0, 0, H.DEFAULT_THRESHOLDS.target_fps)
    tw, th, _ = iq_an.infer_nv12_geometry(tele_path, 0, 0, H.DEFAULT_THRESHOLDS.target_fps)
    w_bytes = ww * wh * 3 // 2
    t_bytes = tw * th * 3 // 2

    w_frames = os.path.getsize(wide_path) // w_bytes if w_bytes > 0 else 0
    t_frames = os.path.getsize(tele_path) // t_bytes if t_bytes > 0 else 0
    max_idx = min(w_frames, t_frames) - 1
    if max_idx < 0:
        raise ValueError(f"incomplete NV12 frame in pair ({wide_path}, {tele_path})")
    idx = max(0, min(int(frame_idx), max_idx))

    with open(wide_path, "rb") as fw:
        fw.seek(idx * w_bytes)
        w_raw = np.frombuffer(fw.read(w_bytes), dtype=np.uint8)
    with open(tele_path, "rb") as ft:
        ft.seek(idx * t_bytes)
        t_raw = np.frombuffer(ft.read(t_bytes), dtype=np.uint8)
    if w_raw.size < w_bytes or t_raw.size < t_bytes:
        raise ValueError(f"incomplete NV12 frame in pair ({wide_path}, {tele_path})")

    scale = max(1.0, float(fov_scale))
    t_frac = max(0.10, min(1.0, float(tele_roi_frac)))
    w_frac = max(0.05, min(1.0, t_frac / scale))

    wm_roi = _compute_nv12_roi_color_metrics(w_raw, ww, wh, roi_frac=w_frac)
    tm_roi = _compute_nv12_roi_color_metrics(t_raw, tw, th, roi_frac=t_frac)
    wm_full = _compute_nv12_roi_color_metrics(w_raw, ww, wh, roi_frac=1.0)
    tm_full = _compute_nv12_roi_color_metrics(t_raw, tw, th, roi_frac=1.0)

    orb_res = _try_orb_aligned_overlap_diff(w_raw, ww, wh, t_raw, tw, th, scale, t_frac)
    full_ref = {
        "wide_mean_y": wm_full["mean_y"],
        "tele_mean_y": tm_full["mean_y"],
        "d_mean_y": round(float(tm_full["mean_y"]) - float(wm_full["mean_y"]), 3),
        "wide_rg": wm_full["rg"],
        "tele_rg": tm_full["rg"],
        "d_rg": round(float(tm_full["rg"]) - float(wm_full["rg"]), 4),
        "wide_bg": wm_full["bg"],
        "tele_bg": tm_full["bg"],
        "d_bg": round(float(tm_full["bg"]) - float(wm_full["bg"]), 4),
    }

    if orb_res:
        return {
            "compared_frame_idx": idx,
            "alignment_mode": orb_res["alignment_mode"],
            "fov_scale": round(scale, 3),
            "orb_alignment": orb_res["orb_alignment"],
            "wide": orb_res["wide"],
            "tele": orb_res["tele"],
            "d_mean_y": orb_res["d_mean_y"],
            "d_rg": orb_res["d_rg"],
            "d_bg": orb_res["d_bg"],
            "d_cr": orb_res["d_cr"],
            "d_cb": orb_res["d_cb"],
            "center_fov_roi_ref": {
                "wide_mean_y": wm_roi["mean_y"],
                "tele_mean_y": tm_roi["mean_y"],
                "d_mean_y": round(float(tm_roi["mean_y"]) - float(wm_roi["mean_y"]), 3),
                "wide_roi_box": wm_roi["roi_box"],
                "tele_roi_box": tm_roi["roi_box"],
            },
            "full_frame_ref": full_ref,
        }

    return {
        "compared_frame_idx": idx,
        "alignment_mode": "center_fov_roi",
        "fov_scale": round(scale, 3),
        "wide": wm_roi,
        "tele": tm_roi,
        "d_mean_y": round(float(tm_roi["mean_y"]) - float(wm_roi["mean_y"]), 3),
        "d_rg": round(float(tm_roi["rg"]) - float(wm_roi["rg"]), 4),
        "d_bg": round(float(tm_roi["bg"]) - float(wm_roi["bg"]), 4),
        "d_cr": round(float(tm_roi["cr"]) - float(wm_roi["cr"]), 3),
        "d_cb": round(float(tm_roi["cb"]) - float(wm_roi["cb"]), 3),
        "full_frame_ref": full_ref,
    }


def _compute_first_frame_pair_diff(
    wide_path: str,
    tele_path: str,
    fov_scale: float = H.DEFAULT_THRESHOLDS.iq_dual_fov_scale,
    tele_roi_frac: float = H.DEFAULT_THRESHOLDS.iq_tele_center_roi_frac,
) -> Dict[str, Any]:
    """Backward-compatible wrapper computing frame-0 Wide vs Tele center-FOV ROI deltas."""
    return _compute_pair_frame_diff(
        wide_path,
        tele_path,
        frame_idx=0,
        fov_scale=fov_scale,
        tele_roi_frac=tele_roi_frac,
    )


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
    min_pair_frames = max(1, int(th.get("iq_min_pair_frames", H.DEFAULT_THRESHOLDS.iq_min_pair_frames)))
    pair_diff = None
    pair_compare_skipped = False
    skip_reason = ""
    if dual_raw_prefix or wide_nv12 or tele_nv12:
        try:
            w_path, t_path = _resolve_dual_raw_inputs(dual_raw_prefix, wide_nv12, tele_nv12)
        except Exception as exc:
            streams_report["dual_raw"] = {"status": "FAIL", "error": str(exc)}
            checks["dual_raw_resolved"] = False
            w_path, t_path = "", ""

        wide_frames = _count_nv12_frames(w_path) if w_path else 0
        tele_frames = _count_nv12_frames(t_path) if t_path else 0
        dual_pair_requested = bool(dual_raw_prefix) or (bool(wide_nv12) and bool(tele_nv12))
        has_enough_pair_frames = (
            bool(w_path)
            and bool(t_path)
            and os.path.isfile(w_path)
            and os.path.isfile(t_path)
            and wide_frames >= min_pair_frames
            and tele_frames >= min_pair_frames
        )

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
                # Only cross-reference Wide when both streams captured enough converged dual-cam frames
                wref = w_path if has_enough_pair_frames else ""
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

        if has_enough_pair_frames:
            mid_idx = min(wide_frames, tele_frames) // 2
            fov_scale = float(th.get("iq_dual_fov_scale", H.DEFAULT_THRESHOLDS.iq_dual_fov_scale))
            tele_roi_frac = float(th.get("iq_tele_center_roi_frac", H.DEFAULT_THRESHOLDS.iq_tele_center_roi_frac))
            pair_diff = _compute_pair_frame_diff(
                w_path,
                t_path,
                frame_idx=mid_idx,
                fov_scale=fov_scale,
                tele_roi_frac=tele_roi_frac,
            )
            pair_diff["status"] = "EVALUATED"
            pair_diff["wide_frames"] = wide_frames
            pair_diff["tele_frames"] = tele_frames
            pair_diff["min_pair_frames"] = min_pair_frames
            checks["dual_pair_luma_within_thresh"] = abs(pair_diff["d_mean_y"]) <= float(
                th["iq_matched_y_diff_max"]
            )
            checks["dual_pair_rg_within_thresh"] = abs(pair_diff["d_rg"]) <= float(th["iq_cast_rg_max"])
            checks["dual_pair_bg_within_thresh"] = abs(pair_diff["d_bg"]) <= float(th["iq_cast_bg_max"])
        elif dual_pair_requested and checks.get("dual_raw_resolved", True) and (
            (not w_path or os.path.isfile(w_path)) and (not t_path or os.path.isfile(t_path))
        ):
            pair_compare_skipped = True
            skip_reason = "insufficient_dual_frames"
            pair_diff = {
                "status": "SKIP",
                "reason": skip_reason,
                "wide_frames": wide_frames,
                "tele_frames": tele_frames,
                "min_pair_frames": min_pair_frames,
                "detail": (
                    f"insufficient paired frames for Wide/Tele comparison "
                    f"(wide={wide_frames}, tele={tele_frames}, min_required={min_pair_frames}; "
                    f"ensure DUAL_SYNC is active before dual-raw capture)"
                ),
            }

    checks_ok = bool(checks) and all(checks.values())
    if not checks_ok:
        verdict = "FAIL"
    elif pair_compare_skipped:
        verdict = "SKIP"
    else:
        verdict = "PASS"

    metrics: Dict[str, Any] = {
        "streams": streams_report,
        "pair_color_diff": pair_diff,
        "pair_compare_skipped": pair_compare_skipped,
        "checks": checks,
    }
    if skip_reason:
        metrics["skip_reason"] = skip_reason
    return H.make_case_result(
        case=CASE_NAME,
        verdict=verdict,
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
