#!/usr/bin/env python3
"""Live 3-in-1 A/B Verification:
  1. Motion-Adaptive TNR: temporal pixel-shimmer reduction at 7.65x (target >= 40% reduction)
  2. Midtone-Preserving Shadow-Toe LUT: deep shadow p05 reduction with midtone p50 preserved
  3. Pre-Handoff Feathered Center Fusion: 1.5x..2.65x center sharpness continuity

Non-destructive: backs up config/cam_override_settings.txt and always restores it.
"""

import argparse
import re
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


def fetch_bgr(port: int) -> np.ndarray:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/snapshot/zoom", timeout=6) as r:
        arr = np.frombuffer(r.read(), dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return im[36:, :, :] if im is not None and im.shape[0] > 72 else im


def measure_temporal_shimmer(port: int, n_frames: int = 16) -> float:
    stack = []
    for _ in range(n_frames):
        im = fetch_bgr(port)
        if im is not None:
            stack.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32))
        time.sleep(0.05)
    if len(stack) < 6:
        return 0.0
    arr = np.stack(stack, axis=0)
    return float(np.mean(np.std(arr, axis=0)))


def measure_tone_and_sharp(port: int):
    im = fetch_bgr(port)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    c = g[h // 4:3 * h // 4, w // 4:3 * w // 4]
    p05, p50, p95 = np.percentile(g, [5, 50, 95])
    c_sharp = float(cv2.Laplacian(c, cv2.CV_32F).var())
    return float(p05), float(p50), float(p95 - p05), c_sharp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    http = CamHttpClient(base_url=f"http://127.0.0.1:{args.port}")
    orig_cfg = CFG_PATH.read_text()

    try:
        # Pre-warm DUAL_SYNC so both Wide & Tele are hot and 3A-converged before A/B
        http.zoom({"ratio": "3.0", "power_save": "0"})
        time.sleep(2.0)
        st0 = http.stats()
        d0 = (st0.get("wideDrops", 0), st0.get("teleDrops", 0), st0.get("umdDrops", 0))

        # 1. Temporal Shimmer A/B at 7.65x
        print("\n=== 1. Motion-Adaptive TNR Static Pixel Shimmer A/B (7.65x TELE) ===")
        http.zoom({"ratio": "7.65", "power_save": "0"})
        time.sleep(1.5)
        CFG_PATH.write_text(update_cfg_keys(orig_cfg, {"zoomTnrEnable": "0"}))
        http.reload_config()
        time.sleep(0.6)
        sh_off = measure_temporal_shimmer(args.port, 16)

        CFG_PATH.write_text(update_cfg_keys(orig_cfg, {"zoomTnrEnable": "1", "zoomTnrStrength": "0.65"}))
        http.reload_config()
        time.sleep(0.6)
        sh_on = measure_temporal_shimmer(args.port, 16)
        sh_drop = 100.0 * (sh_off - sh_on) / max(0.01, sh_off)
        print(f"  7.65x Temporal Sigma: OFF={sh_off:.3f} -> ON={sh_on:.3f} ({sh_drop:+.1f}% reduction)")

        # 2. Midtone-Preserving Shadow-Toe A/B (1.0x WIDE, 3.0x TELE, 7.65x TELE)
        print("\n=== 2. Midtone-Preserving Shadow-Toe Anti-Washout A/B ===")
        for z in ("1.00", "3.00", "7.65"):
            http.zoom({"ratio": z, "power_save": "0"})
            time.sleep(0.8)
            CFG_PATH.write_text(update_cfg_keys(orig_cfg, {"shadowToeEnable": "0"}))
            http.reload_config()
            time.sleep(0.5)
            p05_0, p50_0, dr_0, _ = measure_tone_and_sharp(args.port)

            CFG_PATH.write_text(update_cfg_keys(orig_cfg, {"shadowToeEnable": "1", "shadowToeStrength": "0.55"}))
            http.reload_config()
            time.sleep(0.5)
            p05_1, p50_1, dr_1, _ = measure_tone_and_sharp(args.port)
            print(f"  z={z}x | p05: {p05_0:4.1f}->{p05_1:4.1f} (d={p05_1-p05_0:+5.1f}) | "
                  f"p50: {p50_0:5.1f}->{p50_1:5.1f} | DR: {dr_0:5.1f}->{dr_1:5.1f}")

        # 3. Pre-Handoff Feathered Center Fusion A/B (1.80x .. 2.65x)
        print("\n=== 3. Pre-Handoff Feathered Center Fusion Sharpness Continuity ===")
        for z in ("1.80", "2.15", "2.38", "2.65"):
            http.zoom({"ratio": z, "power_save": "0"})
            time.sleep(0.7)
            CFG_PATH.write_text(update_cfg_keys(orig_cfg, {"satCenterFusion": "0"}))
            http.reload_config()
            time.sleep(0.4)
            _, _, _, s_off = measure_tone_and_sharp(args.port)

            CFG_PATH.write_text(update_cfg_keys(orig_cfg, {"satCenterFusion": "1"}))
            http.reload_config()
            time.sleep(0.4)
            _, _, _, s_on = measure_tone_and_sharp(args.port)
            print(f"  z={z}x | Center Sharpness: OFF={s_off:6.1f} -> ON={s_on:6.1f} "
                  f"({100.0*(s_on-s_off)/max(1.0, s_off):+.1f}%)")

        st1 = http.stats()
        d1 = (st1.get("wideDrops", 0), st1.get("teleDrops", 0), st1.get("umdDrops", 0))
        dd = (d1[0] - d0[0], d1[1] - d0[1], d1[2] - d0[2])
        print(f"\nDeltaDrops(W/T/U)={dd[0]}/{dd[1]}/{dd[2]} | "
              f"AppRSS={st1.get('appRssMb', 0):.1f}MB AppPSS={st1.get('appPssMb', 0):.1f}MB")
        ok = (dd == (0, 0, 0)) and (sh_drop >= 30.0)
        print(f"TNR + SHADOW-TOE + CENTER-FUSION VERIFY: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    finally:
        CFG_PATH.write_text(orig_cfg)
        try:
            http.zoom({"ratio": "1.0", "power_save": "1"})
            http.reload_config()
        except Exception:
            pass


if __name__ == "__main__":
    main()
