#!/usr/bin/env python3
"""
Zero-Token Offline Video / Lossless NV12 Stream IQ Anomaly Analyzer.

Designed for Jetson Orin Nano dual-IMX219 regression & CI without burning LLM tokens
inspecting raw video frame-by-frame. Streams frames in O(1) memory and detects 4 anomaly classes:
  1. purple_pulse : Purple/magenta flashes (R+B-2G) and sudden frame-to-frame dCb/dCr spikes
  2. color_cast   : Chromatic drift vs paired Wide reference frame (R/G, B/G, CIE Lab a*/b*)
  3. luma_jump    : Abrupt exposure/brightness jumps (dY, dp05, dp98)
  4. seam_tearing : Horizontal row-wise frame tearing / seam discontinuity

Outputs a structured JSON report and exports ONLY the worst 1-3 anomaly keyframe PNGs
with aligned timestamps (0 PNGs exported when clean).

Supported inputs:
  - Native lossless 1280x720 NV12 multi-frame stream (.nv12) or directory/glob of .nv12 frames
  - Nv12VideoRecorder prefix (--prefix <path> -> auto-pairs _cam1_tele.nv12 & _cam0_wide.nv12)
  - Local video files (.mp4, .avi, .mkv, .mov, .mjpeg, .mjpg)
  - Optional paired Wide reference frame / stream (--wide-ref <path>)

Usage:
  python3 scripts/cam_iq_video_analyzer.py --input tele.nv12 --wide-ref wide.nv12 --output-json report.json --keyframe-dir /tmp/iq_kf
  python3 scripts/cam_iq_video_analyzer.py --prefix captures/video/video_20260101_120000_1280x720_60fps --output-json report.json
  python3 scripts/cam_iq_video_analyzer.py --input preview.avi --output-json report.json
"""

import argparse
from dataclasses import dataclass
import glob
import json
import math
import os
import re
import sys
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

_NV12_NAME_RE = re.compile(r"(\d+)x(\d+)(?:_(\d+)fps)?")


@dataclass
class AnalyzerConfig:
    width: int = 1280
    height: int = 720
    fps: float = 60.0
    max_frames: int = 0
    stride: int = 1
    max_keyframes: int = 3
    # 1. Purple frame / color pulse thresholds
    purple_mag_thresh: float = 22.0
    purple_delta_thresh: float = 16.0
    chroma_pulse_thresh: float = 8.0
    # 2. Color cast vs Wide reference thresholds
    cast_rg_thresh: float = 0.10
    cast_bg_thresh: float = 0.12
    cast_ab_thresh: float = 9.0
    # 3. Exposure / luma jump thresholds
    luma_jump_thresh: float = 12.0
    p05_jump_thresh: float = 15.0
    p98_jump_thresh: float = 18.0
    # Scene/FOV zoom framing transition guard (distinguishes zoom sweeping dark foreground from AE flash)
    luma_scene_change_ncc_max: float = 0.65
    luma_scene_change_mae_min: float = 16.0
    luma_scene_change_min_std: float = 6.0
    # Smooth zoom ramp across high-contrast textured foreground/background (NCC~0.66..0.985):
    # Pure zoom shifts textured edges symmetrically (|signed median(cur - prev)| ~ 0..2 even when
    # unsigned raw_med is 11..17 on detailed rooms), whereas pure AE flashes have NCC >= 0.997,
    # aligned_mae <= 5.2, aligned_p95 <= 11, and zoom+AE flashes shift the majority of pixels
    # monotonically (|signed_med| >= 10 when |dY|>=12, >= 18 when |dY|<12). For quantile-tail-only
    # triggers (|dY| < luma_jump_thresh, e.g. bright wall entering p98 during foreground zoom sweep),
    # allow up to luma_scene_change_tail_signed_med_max (11.0).
    luma_scene_change_localized_ncc_max: float = 0.985
    luma_scene_change_localized_mae_min: float = 7.0
    luma_scene_change_localized_p95_min: float = 28.0
    luma_scene_change_localized_raw_med_max: float = 10.0
    luma_scene_change_localized_signed_med_max: float = 9.0
    luma_scene_change_tail_signed_med_max: float = 11.0
    # Pure quantile-tail (p98/p05) edge-highlight zoom shift: when a ~2% bright edge spot enters or
    # exits the cropped FOV during zoom, mean_y stays rock-steady (|dY|<=3.0) while NCC drops below
    # 0.985 with moderate geometric MAE (>=3.5) and small |signed_med| (<=5.0).
    luma_scene_change_edge_tail_dy_max: float = 3.0
    luma_scene_change_edge_tail_mae_min: float = 3.5
    luma_scene_change_edge_tail_signed_med_max: float = 5.0
    # Rapid zoom-out FOV sweep across bimodal scenes (e.g. dark center expanding into bright room
    # wall: 0.65 <= NCC < 0.72, aligned_mae >= 28.0): endpoints p05/p98 stay below jump thresholds
    # and median pixel shift stays bounded (<=12.0 and <=50% of |dY|), whereas real AE & zoom+AE
    # flashes push |dP05|/|dP98| >= 18 and |smed| >= 18.
    luma_scene_change_strong_fov_ncc_max: float = 0.72
    luma_scene_change_strong_fov_mae_min: float = 28.0
    luma_scene_change_strong_fov_signed_med_max: float = 12.0
    luma_scene_change_strong_fov_signed_med_dy_ratio: float = 0.50
    # 4. Seam / tearing row-wise discontinuity thresholds
    seam_diff_thresh: float = 14.0
    seam_ratio_thresh: float = 3.5
    seam_mean_step_thresh: float = 18.0
    seam_coherent_col_ratio: float = 0.50


def read_sidecar_meta(nv12_path: str) -> Dict[str, str]:
    meta_path = nv12_path + ".meta.txt"
    meta: Dict[str, str] = {}
    if not os.path.exists(meta_path):
        return meta
    with open(meta_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def infer_nv12_geometry(path: str, default_w: int, default_h: int, default_fps: float) -> Tuple[int, int, float]:
    meta = read_sidecar_meta(path)
    w = int(meta["width"]) if "width" in meta else 0
    h = int(meta["height"]) if "height" in meta else 0
    fps = default_fps
    m = _NV12_NAME_RE.search(os.path.basename(path))
    if m:
        if w <= 0:
            w = int(m.group(1))
        if h <= 0:
            h = int(m.group(2))
        if m.group(3):
            fps = float(m.group(3))
    if w <= 0:
        w = default_w
    if h <= 0:
        h = default_h
    return w, h, max(1.0, fps)


def _decode_nv12_bytes(raw: bytes, w: int, h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arr = np.frombuffer(raw, dtype=np.uint8)
    nv12 = arr.reshape((h * 3 // 2, w))
    bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    y = nv12[:h, :]
    uv = nv12[h:, :].reshape((h // 2, w // 2, 2))
    cb = uv[:, :, 0]
    cr = uv[:, :, 1]
    return bgr, y, cb, cr


def _bgr_to_ycrcb_planes(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    return y, cb, cr


def _iter_raw_mjpeg_frames(path: str, fps: float) -> Generator[Tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None]:
    """Pure-Python SOI/EOI fallback parser for raw concatenated/multipart MJPEG streams."""
    idx = 0
    buf = bytearray()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(262144)
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                soi = buf.find(b"\xff\xd8")
                if soi < 0:
                    if len(buf) > 2:
                        del buf[:-2]
                    break
                eoi = buf.find(b"\xff\xd9", soi + 2)
                if eoi < 0:
                    if soi > 0:
                        del buf[:soi]
                    break
                jpg_bytes = bytes(buf[soi : eoi + 2])
                del buf[: eoi + 2]
                arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    y, cb, cr = _bgr_to_ycrcb_planes(bgr)
                    yield idx, (idx * 1000.0 / max(1.0, fps)), bgr, y, cb, cr
                    idx += 1


def iter_input_frames(
    input_path: str,
    cfg: AnalyzerConfig,
) -> Generator[Tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None, None]:
    """Yield (frame_index, timestamp_ms, bgr, y, cb, cr) in O(1) memory."""
    if os.path.isdir(input_path):
        nv12_files = sorted(glob.glob(os.path.join(input_path, "*.nv12")))
        if not nv12_files:
            raise FileNotFoundError(f"No .nv12 files found in directory: {input_path}")
        t0_us: Optional[int] = None
        for idx, fp in enumerate(nv12_files):
            if cfg.stride > 1 and (idx % cfg.stride) != 0:
                continue
            w, h, fps = infer_nv12_geometry(fp, cfg.width, cfg.height, cfg.fps)
            frame_bytes = w * h * 3 // 2
            with open(fp, "rb") as f:
                raw = f.read(frame_bytes)
            if len(raw) < frame_bytes:
                continue
            meta = read_sidecar_meta(fp)
            if "sof_ts_us" in meta:
                ts_us = int(meta["sof_ts_us"])
                if t0_us is None:
                    t0_us = ts_us
                ts_ms = max(0.0, (ts_us - t0_us) / 1000.0)
            else:
                ts_ms = idx * 1000.0 / fps
            bgr, y, cb, cr = _decode_nv12_bytes(raw, w, h)
            yield idx, ts_ms, bgr, y, cb, cr
        return

    low = input_path.lower()
    if low.endswith(".nv12"):
        w, h, fps = infer_nv12_geometry(input_path, cfg.width, cfg.height, cfg.fps)
        frame_bytes = w * h * 3 // 2
        if frame_bytes <= 0:
            raise ValueError(f"Invalid NV12 geometry {w}x{h}")
        with open(input_path, "rb") as f:
            idx = 0
            while True:
                raw = f.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                if cfg.stride <= 1 or (idx % cfg.stride) == 0:
                    bgr, y, cb, cr = _decode_nv12_bytes(raw, w, h)
                    yield idx, (idx * 1000.0 / fps), bgr, y, cb, cr
                idx += 1
        return

    if low.endswith((".png", ".jpg", ".jpeg", ".bmp")):
        bgr = cv2.imread(input_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {input_path}")
        y, cb, cr = _bgr_to_ycrcb_planes(bgr)
        yield 0, 0.0, bgr, y, cb, cr
        return

    # Local video (.mp4, .avi, .mkv, .mov, .mjpeg, .mjpg)
    cap = cv2.VideoCapture(input_path)
    if cap.isOpened():
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0.0 or math.isnan(fps):
            fps = cfg.fps
        idx = 0
        yielded = 0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                if cfg.stride <= 1 or (idx % cfg.stride) == 0:
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    ts_ms = pos_ms if (pos_ms and pos_ms > 0.0 and not math.isnan(pos_ms)) else (idx * 1000.0 / fps)
                    y, cb, cr = _bgr_to_ycrcb_planes(bgr)
                    yield idx, ts_ms, bgr, y, cb, cr
                    yielded += 1
                idx += 1
        finally:
            cap.release()
        if yielded > 0:
            return

    if low.endswith((".mjpeg", ".mjpg")):
        for idx, ts_ms, bgr, y, cb, cr in _iter_raw_mjpeg_frames(input_path, cfg.fps):
            if cfg.stride <= 1 or (idx % cfg.stride) == 0:
                yield idx, ts_ms, bgr, y, cb, cr
        return

    raise RuntimeError(f"Unable to open video/stream input: {input_path}")


def compute_color_stats(bgr: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute central-ROI neutral-preferring R/G, B/G, Lab a*/b*, magenta index, and luma quantiles."""
    h, w = bgr.shape[:2]
    y0, y1 = int(h * 0.15), max(int(h * 0.85), int(h * 0.15) + 1)
    x0, x1 = int(w * 0.15), max(int(w * 0.85), int(w * 0.15) + 1)
    roi_bgr = bgr[y0:y1:2, x0:x1:2]
    roi_y = y[y0:y1:2, x0:x1:2]

    b = roi_bgr[:, :, 0].astype(np.float32)
    g = roi_bgr[:, :, 1].astype(np.float32)
    r = roi_bgr[:, :, 2].astype(np.float32)

    mag_map = r + b - 2.0 * g
    magenta_index = float(mag_map.mean())
    magenta_ratio = float((mag_map > 28.0).mean())

    mid_mask = (roi_y >= 40) & (roi_y <= 230)
    use_mask = mid_mask if (mid_mask.mean() >= 0.15) else None

    if use_mask is not None:
        mean_r = float(r[use_mask].mean())
        mean_g = float(g[use_mask].mean())
        mean_b = float(b[use_mask].mean())
    else:
        mean_r = float(r.mean())
        mean_g = float(g.mean())
        mean_b = float(b.mean())

    rg = mean_r / max(1.0, mean_g)
    bg = mean_b / max(1.0, mean_g)

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2Lab)
    a_ch = lab[:, :, 1].astype(np.float32) - 128.0
    b_ch = lab[:, :, 2].astype(np.float32) - 128.0
    if use_mask is not None:
        lab_a = float(a_ch[use_mask].mean())
        lab_b = float(b_ch[use_mask].mean())
    else:
        lab_a = float(a_ch.mean())
        lab_b = float(b_ch.mean())

    y_sub = y[::2, ::2]
    mean_y = float(y_sub.mean())
    p05_y, p98_y = [float(v) for v in np.percentile(y_sub, [5, 98])]

    return {
        "mean_y": mean_y,
        "p05_y": p05_y,
        "p98_y": p98_y,
        "rg": rg,
        "bg": bg,
        "lab_a": lab_a,
        "lab_b": lab_b,
        "magenta_index": magenta_index,
        "magenta_ratio": magenta_ratio,
    }


def compute_chroma_means(cb: np.ndarray, cr: np.ndarray) -> Tuple[float, float]:
    h, w = cb.shape[:2]
    y0, y1 = int(h * 0.15), max(int(h * 0.85), int(h * 0.15) + 1)
    x0, x1 = int(w * 0.15), max(int(w * 0.85), int(w * 0.15) + 1)
    return float(cb[y0:y1, x0:x1].mean()), float(cr[y0:y1, x0:x1].mean())


def _compute_luma_thumb(y: np.ndarray) -> np.ndarray:
    return cv2.resize(y, (80, 45), interpolation=cv2.INTER_AREA).astype(np.float32)


def _compute_scene_change_metrics(
    prev_thumb: np.ndarray, cur_thumb: np.ndarray
) -> Tuple[float, float, float, float, float, float]:
    """Return (ncc, aligned_mae, min_std, aligned_p95, raw_med, signed_med) to separate AE jumps from FOV/zoom shifts."""
    p_mean = float(prev_thumb.mean())
    c_mean = float(cur_thumb.mean())
    p0 = prev_thumb - p_mean
    c0 = cur_thumb - c_mean
    p_std = float(p0.std())
    c_std = float(c0.std())
    min_std = min(p_std, c_std)
    if p_std < 1e-3 or c_std < 1e-3:
        ncc = 1.0
    else:
        ncc = float((p0 * c0).mean() / (p_std * c_std))
    diff_shift = np.abs(c0 - p0)
    mae_shift = float(diff_shift.mean())
    # Evaluate gain-matched MAE in the higher-luma frame's scale so shrinking a bright
    # frame down to a dark frame's mean never artificially compresses structural differences.
    best_diff = diff_shift
    aligned_mae = mae_shift
    if c_mean >= p_mean and p_mean >= 4.0:
        diff_gain = np.abs(np.clip(prev_thumb * (c_mean / p_mean), 0.0, 255.0) - cur_thumb)
        mae_gain = float(diff_gain.mean())
        if mae_gain < aligned_mae:
            aligned_mae = mae_gain
            best_diff = diff_gain
    elif p_mean > c_mean and c_mean >= 4.0:
        diff_gain = np.abs(np.clip(cur_thumb * (p_mean / c_mean), 0.0, 255.0) - prev_thumb)
        mae_gain = float(diff_gain.mean())
        if mae_gain < aligned_mae:
            aligned_mae = mae_gain
            best_diff = diff_gain
    aligned_p95 = float(np.percentile(best_diff, 95))
    signed_diff = cur_thumb - prev_thumb
    raw_med = float(np.median(np.abs(signed_diff)))
    signed_med = float(np.median(signed_diff))
    return ncc, aligned_mae, min_std, aligned_p95, raw_med, signed_med


def detect_seam_tearing(y: np.ndarray, cb: np.ndarray, cr: np.ndarray, cfg: AnalyzerConfig) -> Dict[str, float]:
    """Detect row-wise frame tearing / horizontal seam discontinuity."""
    h, w = y.shape[:2]
    if h < 20 or w < 16:
        return {"detected": 0.0, "seam_row": -1, "excess_dy": 0.0, "spike_ratio": 1.0, "row_mean_step": 0.0, "coherent_col_ratio": 0.0}

    # Subsample columns by 2 for speed while preserving full row resolution
    yf = y[:, ::2].astype(np.float32)
    diff_y = np.abs(yf[1:, :] - yf[:-1, :])  # shape (H-1, W/2)
    row_dy = diff_y.mean(axis=1)
    row_y_mean = yf.mean(axis=1)
    row_y_step = np.abs(row_y_mean[1:] - row_y_mean[:-1])

    # Align Cb/Cr shape to yf (H, W_sub) for both NV12 (H/2, W/2) and full-res YCrCb (H, W)
    w_sub = yf.shape[1]
    if cb.shape[0] == h and cb.shape[1] == w:
        cbf = cb[:, ::2].astype(np.float32)
        crf = cr[:, ::2].astype(np.float32)
    else:
        cbf = cb.astype(np.float32)
        crf = cr.astype(np.float32)
        if cbf.shape[0] != h:
            cbf = np.repeat(cbf, 2, axis=0)[:h, :]
            crf = np.repeat(crf, 2, axis=0)[:h, :]
        if cbf.shape[1] != w_sub:
            cbf = cv2.resize(cbf, (w_sub, h), interpolation=cv2.INTER_NEAREST)
            crf = cv2.resize(crf, (w_sub, h), interpolation=cv2.INTER_NEAREST)
    row_cb_step = np.abs(cbf.mean(axis=1)[1:] - cbf.mean(axis=1)[:-1])
    row_cr_step = np.abs(crf.mean(axis=1)[1:] - crf.mean(axis=1)[:-1])
    row_mean_step = row_y_step + row_cb_step + row_cr_step

    # Exclude 4px border padding
    margin = 4
    valid_dy = row_dy[margin : h - 1 - margin]
    valid_step = row_mean_step[margin : h - 1 - margin]
    if valid_dy.size < 8:
        return {"detected": 0.0, "seam_row": -1, "excess_dy": 0.0, "spike_ratio": 1.0, "row_mean_step": 0.0, "coherent_col_ratio": 0.0}

    # Global robust floor + local neighborhood baseline around top candidate rows
    global_med = max(2.0, float(np.median(valid_dy)))
    score_vec = (valid_dy - global_med) + 0.6 * valid_step
    local_idx = int(np.argmax(score_vec))
    peak_y = local_idx + margin

    lo = max(margin, peak_y - 12)
    hi = min(h - 1 - margin, peak_y + 13)
    nbr = np.concatenate([row_dy[lo : max(lo, peak_y - 1)], row_dy[min(hi, peak_y + 2) : hi]])
    local_bg = max(2.0, float(np.median(nbr))) if nbr.size >= 4 else global_med

    peak_dy = float(row_dy[peak_y])
    excess_dy = peak_dy - local_bg
    spike_ratio = peak_dy / local_bg
    peak_step = float(row_mean_step[peak_y])

    # Coherent horizontal span check: genuine tearing/seam jumps across >=50% of columns on that scanline
    col_y_jump = diff_y[peak_y, :] >= 12.0
    col_cb_jump = np.abs(cbf[peak_y + 1, : col_y_jump.shape[0]] - cbf[peak_y, : col_y_jump.shape[0]]) >= 8.0
    col_cr_jump = np.abs(crf[peak_y + 1, : col_y_jump.shape[0]] - crf[peak_y, : col_y_jump.shape[0]]) >= 8.0
    coherent_ratio = float((col_y_jump | col_cb_jump | col_cr_jump).mean())

    detected = (
        (excess_dy >= cfg.seam_diff_thresh and spike_ratio >= cfg.seam_ratio_thresh and coherent_ratio >= cfg.seam_coherent_col_ratio)
        or (peak_step >= cfg.seam_mean_step_thresh and spike_ratio >= 2.5 and coherent_ratio >= cfg.seam_coherent_col_ratio)
    )
    return {
        "detected": 1.0 if detected else 0.0,
        "seam_row": int(peak_y),
        "excess_dy": round(excess_dy, 2),
        "spike_ratio": round(spike_ratio, 2),
        "row_mean_step": round(peak_step, 2),
        "coherent_col_ratio": round(coherent_ratio, 3),
    }


def classify_cast_direction(d_rg: float, d_bg: float, da: float, db: float) -> str:
    tags = []
    if d_rg <= -0.06 and d_bg <= -0.06:
        tags.append("green_cyan")
    elif da <= -5.0:
        tags.append("green")
    elif da >= 5.0:
        tags.append("magenta")
    if db <= -5.0:
        tags.append("cool_blue")
    elif db >= 5.0:
        tags.append("warm_yellow")
    if not tags:
        if d_rg < -0.06:
            tags.append("low_red")
        elif d_rg > 0.06:
            tags.append("high_red")
        if d_bg < -0.06:
            tags.append("low_blue")
        elif d_bg > 0.06:
            tags.append("high_blue")
    return "+".join(tags) if tags else "neutral"


def _annotate_keyframe(bgr: np.ndarray, rec: dict) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]
    # Draw subtle dark banner at top-left for immediate visual inspection
    types_str = ",".join(rec["types"])
    m = rec["metrics"]
    banner = (
        f"F#{rec['frame_index']} t={rec['timestamp_ms']:.1f}ms [{types_str}] "
        f"Y={m['mean_y']:.1f} mag={m['magenta_index']:.1f} dY={m['d_y']:+.1f} "
        f"dCb={m['d_cb']:+.1f} dCr={m['d_cr']:+.1f}"
    )
    if "d_rg" in m:
        banner += f" dRG={m['d_rg']:+.3f} dBG={m['d_bg']:+.3f} dAB={m['delta_ab']:.1f}"
    if "luma_jump" in rec["types"] and "scene_ncc" in m:
        banner += (
            f" dP05={m['d_p05']:+.0f} dP98={m['d_p98']:+.0f}"
            f" ncc={m['scene_ncc']:.2f} mae={m['scene_aligned_mae']:.1f}"
            f" smed={m['scene_signed_med']:+.1f}"
        )
    cv2.rectangle(out, (0, 0), (w, 28), (18, 18, 18), -1)
    cv2.putText(out, banner[:140], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 230, 255), 1, cv2.LINE_AA)
    if "seam_tearing" in rec["types"]:
        row = int(m.get("seam_row", -1))
        if 0 <= row < h:
            cv2.line(out, (0, row), (min(48, w - 1), row), (0, 0, 255), 2)
            cv2.line(out, (max(0, w - 48), row), (w - 1, row), (0, 0, 255), 2)
    return out


def analyze_stream(
    input_path: str,
    cfg: AnalyzerConfig,
    wide_ref_path: str = "",
    keyframe_dir: str = "",
) -> dict:
    """Stream-analyze video/NV12 input, return structured JSON dict, export <=3 anomaly PNGs."""
    max_kf = max(0, min(3, int(cfg.max_keyframes)))

    # Prepare paired Wide reference iterator (single frame cached or frame-by-frame stream)
    wide_iter = None
    wide_cached_stats: Optional[Dict[str, float]] = None
    if wide_ref_path:
        wide_gen = iter_input_frames(wide_ref_path, cfg)
        first_wide = next(wide_gen, None)
        if first_wide is not None:
            _, _, wbgr0, wy0, _, _ = first_wide
            wide_cached_stats = compute_color_stats(wbgr0, wy0)
            # Peek if Wide ref is a multi-frame stream
            second_wide = next(wide_gen, None)
            if second_wide is not None:
                def _paired_wide_gen():
                    yield first_wide
                    yield second_wide
                    yield from wide_gen
                wide_iter = _paired_wide_gen()

    counts = {
        "purple_pulse": 0,
        "color_cast": 0,
        "luma_jump": 0,
        "seam_tearing": 0,
    }
    anomalies: List[dict] = []
    # Keep at most 1 best frame per anomaly type + top 3 overall in RAM (O(1) bounded memory!)
    best_by_type: Dict[str, Tuple[float, dict, np.ndarray]] = {}
    top_overall: List[Tuple[float, dict, np.ndarray]] = []

    prev_stats: Optional[Dict[str, float]] = None
    prev_y_thumb: Optional[np.ndarray] = None
    prev_cb: Optional[float] = None
    prev_cr: Optional[float] = None
    mag_window: List[float] = []
    luma_scene_change_suppressed = 0

    mean_y_list: List[float] = []
    mag_max = -999.0
    wide_y_deltas: List[float] = []
    wide_rg_deltas: List[float] = []
    wide_bg_deltas: List[float] = []
    wide_ab_deltas: List[float] = []

    analyzed = 0
    for fidx, ts_ms, bgr, y, cb, cr in iter_input_frames(input_path, cfg):
        if cfg.max_frames > 0 and analyzed >= cfg.max_frames:
            break
        analyzed += 1

        st = compute_color_stats(bgr, y)
        y_thumb = _compute_luma_thumb(y)
        cb_mean, cr_mean = compute_chroma_means(cb, cr)
        mean_y_list.append(st["mean_y"])
        if st["magenta_index"] > mag_max:
            mag_max = st["magenta_index"]

        # Rolling baseline magenta from prior 5 frames
        baseline_mag = float(np.median(mag_window)) if mag_window else st["magenta_index"]
        d_mag = st["magenta_index"] - baseline_mag
        d_cb = (cb_mean - prev_cb) if prev_cb is not None else 0.0
        d_cr = (cr_mean - prev_cr) if prev_cr is not None else 0.0
        d_y = (st["mean_y"] - prev_stats["mean_y"]) if prev_stats is not None else 0.0
        d_p05 = (st["p05_y"] - prev_stats["p05_y"]) if prev_stats is not None else 0.0
        d_p98 = (st["p98_y"] - prev_stats["p98_y"]) if prev_stats is not None else 0.0

        # Resolve paired Wide stats for this frame
        w_st = wide_cached_stats
        if wide_iter is not None:
            w_item = next(wide_iter, None)
            if w_item is not None:
                w_st = compute_color_stats(w_item[2], w_item[3])
                wide_cached_stats = w_st

        frame_types: List[str] = []
        severity = 0.0
        metrics: Dict[str, object] = {
            "mean_y": round(st["mean_y"], 2),
            "p05_y": round(st["p05_y"], 2),
            "p98_y": round(st["p98_y"], 2),
            "cb_mean": round(cb_mean, 2),
            "cr_mean": round(cr_mean, 2),
            "magenta_index": round(st["magenta_index"], 2),
            "magenta_ratio": round(st["magenta_ratio"], 4),
            "d_mag": round(d_mag, 2),
            "d_cb": round(d_cb, 2),
            "d_cr": round(d_cr, 2),
            "d_y": round(d_y, 2),
            "d_p05": round(d_p05, 2),
            "d_p98": round(d_p98, 2),
            "rg": round(st["rg"], 4),
            "bg": round(st["bg"], 4),
            "lab_a": round(st["lab_a"], 2),
            "lab_b": round(st["lab_b"], 2),
        }

        # 1. Purple frame / color pulse (avoid double-flagging a neutral recovery frame right after a spike)
        abs_purple = (
            st["magenta_index"] >= cfg.purple_mag_thresh
            and (cr_mean - 128.0) >= 6.0
            and (cb_mean - 128.0) >= 4.0
        )
        away_from_neutral = (abs(cb_mean - 128.0) >= 6.0) or (abs(cr_mean - 128.0) >= 6.0)
        pulse_chroma = (
            (prev_cb is not None)
            and away_from_neutral
            and (abs(d_cb) >= cfg.chroma_pulse_thresh or abs(d_cr) >= cfg.chroma_pulse_thresh)
        )
        pulse_mag = (len(mag_window) >= 1) and (
            d_mag >= cfg.purple_delta_thresh and st["magenta_index"] >= 14.0
        )
        if abs_purple or pulse_chroma or pulse_mag:
            frame_types.append("purple_pulse")
            counts["purple_pulse"] += 1
            severity += max(
                st["magenta_index"] / max(1.0, cfg.purple_mag_thresh),
                max(abs(d_cb), abs(d_cr)) / max(1.0, cfg.chroma_pulse_thresh),
                d_mag / max(1.0, cfg.purple_delta_thresh),
            )

        # 2. Color cast relative to Wide reference frame
        if w_st is not None:
            d_rg = st["rg"] - w_st["rg"]
            d_bg = st["bg"] - w_st["bg"]
            da = st["lab_a"] - w_st["lab_a"]
            db = st["lab_b"] - w_st["lab_b"]
            delta_ab = math.hypot(da, db)
            wide_y_deltas.append(st["mean_y"] - w_st["mean_y"])
            wide_rg_deltas.append(d_rg)
            wide_bg_deltas.append(d_bg)
            wide_ab_deltas.append(delta_ab)
            metrics["d_rg"] = round(d_rg, 4)
            metrics["d_bg"] = round(d_bg, 4)
            metrics["delta_a"] = round(da, 2)
            metrics["delta_b"] = round(db, 2)
            metrics["delta_ab"] = round(delta_ab, 2)
            metrics["wide_y_delta"] = round(st["mean_y"] - w_st["mean_y"], 2)
            if (
                abs(d_rg) >= cfg.cast_rg_thresh
                or abs(d_bg) >= cfg.cast_bg_thresh
                or delta_ab >= cfg.cast_ab_thresh
            ):
                frame_types.append("color_cast")
                counts["color_cast"] += 1
                metrics["cast_direction"] = classify_cast_direction(d_rg, d_bg, da, db)
                severity += max(
                    abs(d_rg) / max(1e-3, cfg.cast_rg_thresh),
                    abs(d_bg) / max(1e-3, cfg.cast_bg_thresh),
                    delta_ab / max(1.0, cfg.cast_ab_thresh),
                )

        # 3. Exposure / luma jump (suppress genuine rapid-zoom/FOV framing sweeps across
        #    high-contrast foregrounds while catching uniform/textured AE flashes & dropouts)
        if prev_stats is not None and (
            abs(d_y) >= cfg.luma_jump_thresh
            or abs(d_p05) >= cfg.p05_jump_thresh
            or abs(d_p98) >= cfg.p98_jump_thresh
        ):
            is_scene_fov_change = False
            if prev_y_thumb is not None:
                ncc, aligned_mae, min_std, aligned_p95, raw_med, signed_med = _compute_scene_change_metrics(
                    prev_y_thumb, y_thumb
                )
                metrics["scene_ncc"] = round(ncc, 3)
                metrics["scene_aligned_mae"] = round(aligned_mae, 2)
                metrics["scene_aligned_p95"] = round(aligned_p95, 2)
                metrics["scene_raw_med"] = round(raw_med, 2)
                metrics["scene_signed_med"] = round(signed_med, 2)
                valid_scene_bounds = (
                    min_std >= cfg.luma_scene_change_min_std
                    and 12.0 <= st["mean_y"] <= 245.0
                    and 12.0 <= prev_stats["mean_y"] <= 245.0
                )
                large_fov_cut = (
                    ncc < cfg.luma_scene_change_ncc_max
                    and aligned_mae >= cfg.luma_scene_change_mae_min
                )
                tail_only_jump = (abs(d_y) < cfg.luma_jump_thresh)
                signed_med_cap = (
                    cfg.luma_scene_change_tail_signed_med_max
                    if tail_only_jump
                    else cfg.luma_scene_change_localized_signed_med_max
                )
                localized_zoom_sweep = (
                    ncc < cfg.luma_scene_change_localized_ncc_max
                    and aligned_mae >= cfg.luma_scene_change_localized_mae_min
                    and aligned_p95 >= cfg.luma_scene_change_localized_p95_min
                    and abs(signed_med) <= signed_med_cap
                )
                edge_tail_zoom_shift = (
                    abs(d_y) <= cfg.luma_scene_change_edge_tail_dy_max
                    and ncc < cfg.luma_scene_change_localized_ncc_max
                    and aligned_mae >= cfg.luma_scene_change_edge_tail_mae_min
                    and abs(signed_med) <= cfg.luma_scene_change_edge_tail_signed_med_max
                )
                strong_fov_sweep = (
                    ncc < cfg.luma_scene_change_strong_fov_ncc_max
                    and aligned_mae >= cfg.luma_scene_change_strong_fov_mae_min
                    and abs(d_p05) < cfg.p05_jump_thresh
                    and abs(d_p98) < cfg.p98_jump_thresh
                    and abs(signed_med) <= cfg.luma_scene_change_strong_fov_signed_med_max
                    and abs(signed_med)
                    <= cfg.luma_scene_change_strong_fov_signed_med_dy_ratio * max(1.0, abs(d_y))
                )
                is_scene_fov_change = valid_scene_bounds and (
                    large_fov_cut or localized_zoom_sweep or edge_tail_zoom_shift or strong_fov_sweep
                )
            if is_scene_fov_change:
                luma_scene_change_suppressed += 1
            else:
                frame_types.append("luma_jump")
                counts["luma_jump"] += 1
                severity += max(
                    abs(d_y) / max(1.0, cfg.luma_jump_thresh),
                    abs(d_p05) / max(1.0, cfg.p05_jump_thresh),
                    abs(d_p98) / max(1.0, cfg.p98_jump_thresh),
                )

        # 4. Frame tearing / row-wise seam discontinuity
        seam = detect_seam_tearing(y, cb, cr, cfg)
        if seam["detected"] > 0.5:
            frame_types.append("seam_tearing")
            counts["seam_tearing"] += 1
            metrics["seam_row"] = seam["seam_row"]
            metrics["seam_excess_dy"] = seam["excess_dy"]
            metrics["seam_spike_ratio"] = seam["spike_ratio"]
            metrics["seam_row_mean_step"] = seam["row_mean_step"]
            metrics["seam_coherent_col_ratio"] = seam["coherent_col_ratio"]
            severity += max(
                seam["excess_dy"] / max(1.0, cfg.seam_diff_thresh),
                seam["row_mean_step"] / max(1.0, cfg.seam_mean_step_thresh),
            )

        if frame_types:
            rec = {
                "frame_index": int(fidx),
                "timestamp_ms": round(float(ts_ms), 2),
                "types": frame_types,
                "severity": round(float(severity), 3),
                "metrics": metrics,
            }
            anomalies.append(rec)

            if keyframe_dir and max_kf > 0:
                bgr_copy = bgr.copy()
                for t in frame_types:
                    prev_best = best_by_type.get(t)
                    if prev_best is None or severity > prev_best[0]:
                        best_by_type[t] = (severity, rec, bgr_copy)
                top_overall.append((severity, rec, bgr_copy))
                top_overall.sort(key=lambda x: x[0], reverse=True)
                if len(top_overall) > max_kf:
                    top_overall = top_overall[:max_kf]

        prev_stats = st
        prev_y_thumb = y_thumb
        prev_cb = cb_mean
        prev_cr = cr_mean
        # Exclude obvious purple spikes from baseline window so consecutive spikes still show high d_mag
        if not abs_purple:
            mag_window.append(st["magenta_index"])
            if len(mag_window) > 5:
                mag_window.pop(0)

    # Export strictly 1..3 representative keyframes ONLY when anomalies exist
    exported_keyframes: List[dict] = []
    if anomalies and keyframe_dir and max_kf > 0:
        os.makedirs(keyframe_dir, exist_ok=True)
        chosen: List[Tuple[float, dict, np.ndarray]] = []
        seen_frames = set()
        # First pick highest-severity representative per distinct anomaly type
        for _, item in sorted(best_by_type.items(), key=lambda kv: kv[1][0], reverse=True):
            if len(chosen) >= max_kf:
                break
            fi = item[1]["frame_index"]
            if fi not in seen_frames:
                chosen.append(item)
                seen_frames.add(fi)
        # Fill remaining slots (up to max_kf <= 3) with highest-severity overall frames
        for item in top_overall:
            if len(chosen) >= max_kf:
                break
            fi = item[1]["frame_index"]
            if fi not in seen_frames:
                chosen.append(item)
                seen_frames.add(fi)

        for _, rec, frame_bgr in chosen:
            tag = "_".join(rec["types"])
            fname = f"anomaly_f{rec['frame_index']:05d}_t{int(round(rec['timestamp_ms'])):06d}ms_{tag}.png"
            out_png = os.path.join(keyframe_dir, fname)
            ann = _annotate_keyframe(frame_bgr, rec)
            cv2.imwrite(out_png, ann)
            exported_keyframes.append(
                {
                    "frame_index": rec["frame_index"],
                    "timestamp_ms": rec["timestamp_ms"],
                    "types": rec["types"],
                    "severity": rec["severity"],
                    "png_path": out_png,
                }
            )

    summary: Dict[str, object] = {
        "total_anomalies": len(anomalies),
        "counts_by_type": counts,
        "luma_scene_change_suppressed": luma_scene_change_suppressed,
        "mean_y_min": round(min(mean_y_list), 2) if mean_y_list else 0.0,
        "mean_y_max": round(max(mean_y_list), 2) if mean_y_list else 0.0,
        "magenta_max": round(mag_max, 2) if analyzed > 0 else 0.0,
    }
    if wide_y_deltas:
        summary["wide_delta"] = {
            "mean_y_delta": round(float(np.mean(wide_y_deltas)), 2),
            "mean_rg_delta": round(float(np.mean(wide_rg_deltas)), 4),
            "mean_bg_delta": round(float(np.mean(wide_bg_deltas)), 4),
            "max_delta_ab": round(float(np.max(wide_ab_deltas)), 2),
        }

    return {
        "status": "PASS" if len(anomalies) == 0 else "FAIL",
        "input": input_path,
        "wide_ref": wide_ref_path,
        "analyzed_frames": analyzed,
        "summary": summary,
        "anomalies": anomalies,
        "exported_keyframes": exported_keyframes,
    }


def resolve_prefix_paths(prefix: str) -> Tuple[str, str]:
    tele_path = prefix + "_cam1_tele.nv12"
    wide_path = prefix + "_cam0_wide.nv12"
    if os.path.exists(tele_path) and os.path.getsize(tele_path) > 0:
        return tele_path, (wide_path if (os.path.exists(wide_path) and os.path.getsize(wide_path) > 0) else "")
    if os.path.exists(wide_path) and os.path.getsize(wide_path) > 0:
        return wide_path, ""
    raise FileNotFoundError(f"No non-empty NV12 streams found for prefix: {prefix}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-Token Lossless NV12 & Video IQ Anomaly Analyzer")
    ap.add_argument("--input", default="", help="Input .nv12 stream, directory of .nv12, or video (.mp4/.avi/.mjpg)")
    ap.add_argument("--prefix", default="", help="Nv12VideoRecorder prefix (auto-pairs _cam1_tele.nv12 & _cam0_wide.nv12)")
    ap.add_argument("--wide-ref", default="", help="Optional paired Wide reference (.nv12, video, or image)")
    ap.add_argument("--width", type=int, default=1280, help="NV12 width when not inferable from filename/meta")
    ap.add_argument("--height", type=int, default=720, help="NV12 height when not inferable from filename/meta")
    ap.add_argument("--fps", type=float, default=60.0, help="Nominal FPS for NV12 timestamps")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional cap on analyzed frames (0 = all)")
    ap.add_argument("--stride", type=int, default=1, help="Analyze every Nth frame (default 1 = every frame)")
    ap.add_argument("--output-json", default="", help="Write structured JSON report to this path")
    ap.add_argument("--keyframe-dir", default="", help="Directory to export 1-3 anomaly keyframe PNGs (only on failure)")
    ap.add_argument("--max-keyframes", type=int, default=3, help="Max anomaly keyframes to export (capped at 3)")
    ap.add_argument("--no-fail-exit", action="store_true", help="Always exit 0 even when anomalies are detected")
    args = ap.parse_args(argv)

    input_path = args.input
    wide_ref = args.wide_ref
    if args.prefix:
        input_path, inferred_wide = resolve_prefix_paths(args.prefix)
        if not wide_ref:
            wide_ref = inferred_wide
    if not input_path:
        ap.error("Specify either --input or --prefix")

    cfg = AnalyzerConfig(
        width=args.width,
        height=args.height,
        fps=args.fps,
        max_frames=args.max_frames,
        stride=max(1, args.stride),
        max_keyframes=max(0, min(3, args.max_keyframes)),
    )

    report = analyze_stream(
        input_path=input_path,
        cfg=cfg,
        wide_ref_path=wide_ref,
        keyframe_dir=args.keyframe_dir,
    )

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    s = report["summary"]
    print(
        f"[cam_iq_video_analyzer] status={report['status']} frames={report['analyzed_frames']} "
        f"anomalies={s['total_anomalies']} counts={s['counts_by_type']} "
        f"exported_kf={len(report['exported_keyframes'])}"
    )
    if args.output_json:
        print(f"[cam_iq_video_analyzer] json={args.output_json}")
    for kf in report["exported_keyframes"]:
        print(
            f"  KF frame={kf['frame_index']} t={kf['timestamp_ms']:.1f}ms "
            f"types={kf['types']} png={kf['png_path']}"
        )

    if report["status"] != "PASS" and not args.no_fail_exit:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
