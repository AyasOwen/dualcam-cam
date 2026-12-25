#!/usr/bin/env python3
"""
3A-Sync ON/OFF x 1.0x Wide / 3.0x Tele Native Color Snapshot Diff Tool.

Captures native uncompressed 1280x720 NV12 pairs via `/capture-yuv` together with
`/3a-sync` and `/lsc` telemetry across the 2x2 matrix:
  - 3A-Sync ON  (mode=all) x 1.0x Wide / 3.0x Tele
  - 3A-Sync OFF (mode=off) x 1.0x Wide / 3.0x Tele

Computes 15%-85% central ROI luma & chromaticity ratios and prints a compact comparison
table: dY | dR/G | dB/G | wbTrim(R/B) | exp(W/T ms) | gain(W/T) | LSC.
"""

import argparse
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np


def _http_get_json(port: int, path: str, timeout: float = 10.0) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_sidecar_meta(nv12_path: str) -> dict:
    meta = {}
    meta_path = nv12_path + ".meta.txt"
    if not os.path.isfile(meta_path):
        return meta
    with open(meta_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def compute_nv12_color_metrics(raw_nv12: np.ndarray, width: int, height: int) -> dict:
    """Compute central 15%-85% ROI mean Y, R/G, B/G, Cb, Cr from raw NV12 bytes."""
    expected = width * height * 3 // 2
    if raw_nv12.size != expected:
        raise ValueError(f"NV12 buffer size {raw_nv12.size} != expected {expected} ({width}x{height})")
    nv12 = raw_nv12.reshape((height * 3 // 2, width))
    bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
    y_plane = nv12[:height, :]
    uv = nv12[height:, :].reshape((height // 2, width // 2, 2))

    y0, y1 = int(height * 0.15), max(int(height * 0.85), int(height * 0.15) + 1)
    x0, x1 = int(width * 0.15), max(int(width * 0.85), int(width * 0.15) + 1)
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
    }


def load_nv12_metrics(nv12_path: str) -> tuple:
    meta = read_sidecar_meta(nv12_path)
    w = int(meta.get("width", 1280))
    h = int(meta.get("height", 720))
    raw = np.fromfile(nv12_path, dtype=np.uint8)
    return compute_nv12_color_metrics(raw, w, h), meta


def compute_pair_diff(
    label: str,
    wide_metrics: dict,
    tele_metrics: dict,
    wide_meta: dict,
    tele_meta: dict,
    sync_telemetry: dict,
    lsc_telemetry: dict,
) -> dict:
    """Combine Wide/Tele NV12 metrics and 3A-Sync/LSC telemetry into a single diff row."""
    w_exp_ms = float(wide_meta.get("exposure_ns", 0.0)) / 1e6
    t_exp_ms = float(tele_meta.get("exposure_ns", 0.0)) / 1e6
    w_gain = float(wide_meta.get("analog_gain", 0.0))
    t_gain = float(tele_meta.get("analog_gain", 0.0))
    w_isp = float(wide_meta.get("isp_digital_gain", 1.0))
    t_isp = float(tele_meta.get("isp_digital_gain", 1.0))

    return {
        "case": label,
        "dY": round(tele_metrics["mean_y"] - wide_metrics["mean_y"], 2),
        "dRG": round(tele_metrics["rg"] - wide_metrics["rg"], 4),
        "dBG": round(tele_metrics["bg"] - wide_metrics["bg"], 4),
        "wide_y": wide_metrics["mean_y"],
        "tele_y": tele_metrics["mean_y"],
        "wide_rg": wide_metrics["rg"],
        "tele_rg": tele_metrics["rg"],
        "wide_bg": wide_metrics["bg"],
        "tele_bg": tele_metrics["bg"],
        "wbTrimR": round(float(sync_telemetry.get("wbTrimR", 1.0)), 3),
        "wbTrimB": round(float(sync_telemetry.get("wbTrimB", 1.0)), 3),
        "sensRatio": round(float(sync_telemetry.get("sensRatio", 1.0)), 3),
        "syncMode": str(sync_telemetry.get("mode", "")),
        "wide_exp_ms": round(w_exp_ms, 2),
        "tele_exp_ms": round(t_exp_ms, 2),
        "wide_gain": round(w_gain, 2),
        "tele_gain": round(t_gain, 2),
        "wide_isp_gain": round(w_isp, 2),
        "tele_isp_gain": round(t_isp, 2),
        "lsc_enabled": bool(lsc_telemetry.get("enabled", False)),
        "lsc_calibrated": bool(lsc_telemetry.get("calibrated", False)),
    }


def format_comparison_table(rows: list) -> str:
    """Format compact aligned table of dY / dR/G / dB/G / wbTrim / exp / gain / LSC."""
    header = (
        f"{'Case':<22} {'dY':>7} {'dR/G':>8} {'dB/G':>8} "
        f"{'wbTrim(R/B)':>13} {'exp(W/T ms)':>14} {'gain(W/T)':>12} {'LSC':>5}"
    )
    sep = "-" * len(header)
    out = [header, sep]
    for r in rows:
        wb_s = f"{r['wbTrimR']:.2f}/{r['wbTrimB']:.2f}"
        exp_s = f"{r['wide_exp_ms']:.2f}/{r['tele_exp_ms']:.2f}"
        gain_s = f"{r['wide_gain']:.2f}/{r['tele_gain']:.2f}"
        lsc_s = "ON" if (r["lsc_enabled"] and r["lsc_calibrated"]) else "OFF"
        out.append(
            f"{r['case']:<22} {r['dY']:+7.2f} {r['dRG']:+8.4f} {r['dBG']:+8.4f} "
            f"{wb_s:>13} {exp_s:>14} {gain_s:>12} {lsc_s:>5}"
        )
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="3A-Sync ON/OFF x 1.0x/3.0x Native Color Diff Snapshot")
    ap.add_argument("--port", type=int, default=8080, help="HTTP server port (default: 8080)")
    ap.add_argument("--settle-sec", type=float, default=1.5, help="Settle delay per matrix cell (default: 1.5s)")
    ap.add_argument("--keep-captures", action="store_true", help="Keep temporary /capture-yuv files")
    ap.add_argument("--json", dest="json_out", default="", help="Optional JSON output path")
    args = ap.parse_args(argv)

    matrix = [
        ("3A_ON_1.0x_Wide", "all", "1.00"),
        ("3A_ON_3.0x_Tele", "all", "3.00"),
        ("3A_OFF_1.0x_Wide", "off", "1.00"),
        ("3A_OFF_3.0x_Tele", "off", "3.00"),
    ]
    cleanup_files = []
    rows = []
    orig_sync_mode = "all"
    try:
        cur_sync = _http_get_json(args.port, "/3a-sync")
        mode_map = {"MASTER_SLAVE_ALL": "all", "MASTER_SLAVE_AE": "ae_only", "OFF": "off"}
        orig_sync_mode = mode_map.get(cur_sync.get("mode", ""), "all")
    except Exception:
        pass

    try:
        for label, sync_mode, zoom_ratio in matrix:
            _http_get_json(args.port, f"/3a-sync?mode={sync_mode}")
            _http_get_json(args.port, f"/zoom?ratio={zoom_ratio}&power_save=0")
            time.sleep(max(0.2, args.settle_sec))

            cap = _http_get_json(args.port, "/capture-yuv", timeout=12.0)
            if cap.get("result") not in ("SUCCESS", "CAM_RESULT_SUCCESS"):
                raise RuntimeError(f"[{label}] /capture-yuv failed: {cap}")
            w_nv12 = cap.get("wideNv12", "")
            t_nv12 = cap.get("teleNv12", "")
            d_jpg = cap.get("dualJpg", "")
            if not w_nv12 or not t_nv12:
                raise RuntimeError(f"[{label}] incomplete native NV12 pair: {cap}")
            cleanup_files.extend([w_nv12, w_nv12 + ".meta.txt", t_nv12, t_nv12 + ".meta.txt", d_jpg])

            w_m, w_meta = load_nv12_metrics(w_nv12)
            t_m, t_meta = load_nv12_metrics(t_nv12)
            s3a = _http_get_json(args.port, "/3a-sync")
            lsc = _http_get_json(args.port, "/lsc")
            rows.append(compute_pair_diff(label, w_m, t_m, w_meta, t_meta, s3a, lsc))
    finally:
        try:
            _http_get_json(args.port, f"/3a-sync?mode={orig_sync_mode}")
            _http_get_json(args.port, "/zoom?ratio=1.00&power_save=1")
        except Exception:
            pass
        if not args.keep_captures:
            for p in cleanup_files:
                try:
                    if p and os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass

    print("\n=== Native 1280x720 NV12 Color Snapshot Diff (3A-Sync ON/OFF x 1.0x/3.0x) ===")
    print(format_comparison_table(rows))

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows}, f, indent=2)
        print(f"Saved JSON: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
