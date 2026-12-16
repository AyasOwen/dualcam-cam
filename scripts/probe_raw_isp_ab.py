#!/usr/bin/env python3
"""Stage 0 & Regression A/B Hardware Probe for Tegra ISP5 RAW-domain Denoise,
Photon-First Exposure (50Hz Flicker Audit), Optical Black, DeFog, and 7.65x Zoom IQ.

Non-destructive: backs up config/cam_override_settings.txt and always restores it on exit.
"""

import argparse
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cam_debug_lib import CamHttpClient

CFG_PATH = Path("/home/aa/Camera/config/cam_override_settings.txt")


def update_cfg_keys(base_text: str, overrides: dict) -> str:
    lines = base_text.splitlines()
    seen = set()
    out = []
    for line in lines:
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*=", line)
        if m and m.group(1) in overrides:
            k = m.group(1)
            out.append(f"{k}={overrides[k]};")
            seen.add(k)
        else:
            out.append(line)
    for k, v in overrides.items():
        if k not in seen:
            out.append(f"{k}={v};")
    return "\n".join(out) + "\n"


def fetch_snapshot_bgr(port: int, path: str = "/snapshot") -> np.ndarray:
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=8) as r:
        arr = np.frombuffer(r.read(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def measure_image_iq(bgr: np.ndarray) -> dict:
    # Exclude top 36px HUD bar
    roi = bgr[36:, :, :] if bgr.shape[0] > 72 else bgr
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)
    cr = ycrcb[:, :, 1].astype(np.float32)
    cb = ycrcb[:, :, 2].astype(np.float32)

    p01, p05, p50, p95 = np.percentile(y, [1, 5, 50, 95])
    # Flat-patch local noise (median of 16x16 block stddevs in lowest 25% texture blocks)
    h, w = y.shape
    stds_y, stds_c = [], []
    for yy in range(0, h - 16, 16):
        for xx in range(0, w - 16, 16):
            stds_y.append(float(np.std(y[yy:yy + 16, xx:xx + 16])))
            stds_c.append(0.5 * (float(np.std(cr[yy:yy + 16, xx:xx + 16])) +
                                 float(np.std(cb[yy:yy + 16, xx:xx + 16]))))
    stds_y.sort()
    stds_c.sort()
    q = max(1, len(stds_y) // 4)
    flat_y = float(np.median(stds_y[:q]))
    flat_c = float(np.median(stds_c[:q]))
    sharp = float(cv2.Laplacian(y, cv2.CV_32F).var())
    return {
        "mean_y": float(np.mean(y)),
        "p01": float(p01),
        "p05": float(p05),
        "p95": float(p95),
        "dr": float(p95 - p05),
        "flat_y": flat_y,
        "flat_c": flat_c,
        "sharp": sharp,
    }


def measure_flicker_pct(port: int, frames: int = 24, interval_s: float = 0.035) -> float:
    means = []
    for _ in range(frames):
        img = fetch_snapshot_bgr(port)
        if img is not None:
            roi = img[36:, :, :] if img.shape[0] > 72 else img
            means.append(float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))))
        time.sleep(interval_s)
    if len(means) < 5:
        return 0.0
    arr = np.array(means, dtype=np.float64)
    return float(100.0 * np.std(arr) / max(1.0, np.mean(arr)))


def measure_native_nv12_tele(http: CamHttpClient) -> dict:
    res, _ = http.get_json("/capture-yuv", timeout=10)
    tele_path = res.get("teleNv12") or ""
    wide_path = res.get("wideNv12") or ""
    if not tele_path or not os.path.exists(tele_path):
        return {}
    raw = np.fromfile(tele_path, dtype=np.uint8)
    w, h = 1280, 720
    if raw.size < w * h * 3 // 2:
        return {}
    y = raw[:w * h].reshape((h, w)).astype(np.float32)
    uv = raw[w * h:w * h * 3 // 2].reshape((h // 2, w))
    cb = uv[:, 0::2].astype(np.float32)
    cr = uv[:, 1::2].astype(np.float32)

    # Also measure Wide center-equivalent crop (1/2.45 FOV) for true Wide-vs-Tele shadow reference
    w_p05, w_dr = 0.0, 0.0
    if wide_path and os.path.exists(wide_path):
        wraw = np.fromfile(wide_path, dtype=np.uint8)
        if wraw.size >= w * h:
            wy = wraw[:w * h].reshape((h, w)).astype(np.float32)
            cw, ch = int(w / 2.45), int(h / 2.45)
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            wc = wy[y0:y0 + ch, x0:x0 + cw]
            wp05, wp95 = np.percentile(wc, [5, 95])
            w_p05, w_dr = float(wp05), float(wp95 - wp05)

    # High-pass noise sigma estimate (Immerkaer Laplacian / sqrt(36))
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    sig_y = float(np.mean(np.abs(cv2.filter2D(y, cv2.CV_32F, k))) * np.sqrt(np.pi / 2.0) / 6.0)
    sig_cb = float(np.mean(np.abs(cv2.filter2D(cb, cv2.CV_32F, k))) * np.sqrt(np.pi / 2.0) / 6.0)
    sig_cr = float(np.mean(np.abs(cv2.filter2D(cr, cv2.CV_32F, k))) * np.sqrt(np.pi / 2.0) / 6.0)
    p01, p05, p95 = np.percentile(y, [1, 5, 95])
    sharp = float(cv2.Laplacian(y, cv2.CV_32F).var())
    # Clean up temporary probe snapshot files so disk stays tidy
    for suf in ("", ".meta.txt"):
        for p in (wide_path, tele_path):
            if p and os.path.exists(p + suf):
                try:
                    os.remove(p + suf)
                except OSError:
                    pass
    jp = res.get("dualJpg")
    if jp and os.path.exists(jp):
        try:
            os.remove(jp)
        except OSError:
            pass
    return {
        "sig_y": sig_y,
        "sig_cb": sig_cb,
        "sig_cr": sig_cr,
        "p01": float(p01),
        "p05": float(p05),
        "dr": float(p95 - p05),
        "sharp": sharp,
        "w_p05": w_p05,
        "w_dr": w_dr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--zoom", type=float, default=7.65)
    args = ap.parse_args()

    http = CamHttpClient(base_url=f"http://127.0.0.1:{args.port}")
    orig_cfg = CFG_PATH.read_text()

    scenarios = [
        ("A_Legacy_FAST_10ms", {
            "ispDenoiseMode": "fast",
            "threeASyncPreferExpOverIspGain": "0",
            "ispDefogAmount": "0.0",
        }),
        ("B_HQ_10ms_NoDeFog", {
            "ispDenoiseMode": "hq",
            "threeASyncPreferExpOverIspGain": "0",
            "ispDefogAmount": "0.0",
        }),
        ("C_HQ_16ms_PhotonFirst", {
            "ispDenoiseMode": "hq",
            "threeASyncPreferExpOverIspGain": "1",
            "ispDefogAmount": "0.0",
        }),
        ("D_HQ_16ms_DeFog0.15", {
            "ispDenoiseMode": "hq",
            "threeASyncPreferExpOverIspGain": "1",
            "ispDefogAmount": "0.15",
        }),
        ("E_HQ_16ms_DeFog0.30", {
            "ispDenoiseMode": "hq",
            "threeASyncPreferExpOverIspGain": "1",
            "ispDefogAmount": "0.30",
        }),
    ]

    try:
        # Hold DUAL_SYNC briefly so both Wide & Tele run 3A Sync cleanly during A/B
        http.mode("zoom")
        http.zoom({"ratio": "3.0", "power_save": "0"})
        time.sleep(2.0)

        print(f"\n=== Stage 0 Live Hardware RAW-ISP A/B Probe (Tele Native + {args.zoom:.2f}x Zoom) ===")
        print(f"{'Scenario':24s} | {'T_FPS':5s} | {'T_exp':6s} | {'T_g':5s} | {'Drops':7s} | "
              f"{'NV12 sig(Y/C)':13s} {'p05':4s} {'DR':5s} {'Sharp':6s} | "
              f"{'7.65x p05/DR':12s} {'flatY':5s} {'Flk%':5s}")
        print("-" * 118)

        for name, ov in scenarios:
            CFG_PATH.write_text(update_cfg_keys(orig_cfg, ov))
            http.reload_config()
            # Stay at 3.0x (DUAL_SYNC) to settle 3A Sync & ISP adaptation (~2.2s)
            http.zoom({"ratio": "3.0", "power_save": "0"})
            time.sleep(2.3)

            st0 = http.stats()
            d0 = (st0.get("wideDrops", 0), st0.get("teleDrops", 0), st0.get("umdDrops", 0))
            nv = measure_native_nv12_tele(http)

            # Now zoom to 7.65x to evaluate stretched Tele crop + flicker
            http.zoom({"ratio": f"{args.zoom:.2f}", "power_save": "0"})
            time.sleep(1.2)
            flk = measure_flicker_pct(args.port, frames=18, interval_s=0.03)
            img = fetch_snapshot_bgr(args.port)
            ziq = measure_image_iq(img) if img is not None else {}

            st1 = http.stats()
            d1 = (st1.get("wideDrops", 0), st1.get("teleDrops", 0), st1.get("umdDrops", 0))
            dd = f"{d1[0]-d0[0]}/{d1[1]-d0[1]}/{d1[2]-d0[2]}"
            tfps = float(st1.get("teleFps", 0.0))
            texp = float(st1.get("teleExpMs", 0.0))
            tgain = float(st1.get("teleGain", 0.0))
            sig_str = f"{nv.get('sig_y', 0):.2f}/{0.5*(nv.get('sig_cb',0)+nv.get('sig_cr',0)):.2f}"
            print(f"{name:24s} | {tfps:5.1f} | {texp:5.2f}ms | {tgain:5.2f} | {dd:7s} | "
                  f"{sig_str:13s} {nv.get('p05',0):4.1f}(W{nv.get('w_p05',0):4.1f}) {nv.get('dr',0):5.1f} {nv.get('sharp',0):6.1f} | "
                  f"{ziq.get('p05',0):4.1f}/{ziq.get('dr',0):5.1f}   {ziq.get('flat_y',0):5.2f} {flk:4.2f}%")
    finally:
        CFG_PATH.write_text(orig_cfg)
        try:
            http.zoom({"ratio": "1.0", "power_save": "1"})
            http.reload_config()
        except Exception:
            pass


if __name__ == "__main__":
    main()
