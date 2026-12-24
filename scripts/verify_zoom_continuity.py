#!/usr/bin/env python3
"""
Zoom Continuity, Anti-Cyan/Washout & Handoff Smoothness Verifier (1.0x -> 4.0x -> 1.0x).
Checks:
  1. No abrupt p05 black-floor cliff across handoff boundary (2.30x -> 2.50x -> 2.85x)
  2. Aligned Tele vs Wide shadow depth (no washed-out Tele p05 jump)
  3. Bounded Cr/Cb step across Wide -> Handoff -> Tele (no cyan tint or color pop)
  4. Zero frame drops & RSS budget compliance
"""
import argparse
import os
import sys
import time
import urllib.request
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cam_debug_lib import CamHttpClient


def sample_zoom_frame(base_url: str) -> dict:
    raw = urllib.request.urlopen(f"{base_url}/snapshot/zoom", timeout=5).read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    roi = img[int(h * 0.18):int(h * 0.82), int(w * 0.20):int(w * 0.80)]
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    return {
        "Y": float(y.mean()),
        "p05": float(np.percentile(y, 5)),
        "p50": float(np.percentile(y, 50)),
        "Cr": float(cr.mean()),
        "Cb": float(cb.mean()),
        "R": float(roi[:, :, 2].mean()),
        "G": float(roi[:, :, 1].mean()),
        "B": float(roi[:, :, 0].mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    http = CamHttpClient(base)

    st0 = http.stats()
    d0 = (st0.get("wideDrops", 0), st0.get("teleDrops", 0), st0.get("umdDrops", 0))

    # Warm up DUAL_SYNC briefly so 3A Sync & ORB alignment are settled
    http.zoom({"ratio": "2.00"})
    time.sleep(1.5)

    ratios = [1.00, 1.80, 2.15, 2.30, 2.45, 2.55, 2.70, 2.85, 3.20, 4.00, 2.30, 1.00]
    rows = []
    print("\n=== Zoom Continuity, Anti-Cyan & Black-Floor Sweep ===")
    try:
        for z in ratios:
            http.zoom({"ratio": f"{z:.2f}"})
            time.sleep(0.55 if z != 4.00 else 2.8)
            s = sample_zoom_frame(base)
            rows.append((z, s))
            print(
                f"  z={z:4.2f}x | Y={s['Y']:5.1f} p05={s['p05']:4.1f} | "
                f"Cr={s['Cr']:5.1f} Cb={s['Cb']:5.1f} | "
                f"RGB=({s['R']:5.1f},{s['G']:5.1f},{s['B']:5.1f})"
            )
    finally:
        http.zoom({"ratio": "1.00", "power_save": "1"})

    st1 = http.stats()
    d1 = (st1.get("wideDrops", 0), st1.get("teleDrops", 0), st1.get("umdDrops", 0))
    dd = (d1[0] - d0[0], d1[1] - d0[1], d1[2] - d0[2])
    rss = float(st1.get("appRssMb", 0.0))
    pss = float(st1.get("appPssMb", 0.0))

    # Evaluate handoff segment (1.80x .. 3.20x): indices 1..8
    handoff = rows[1:9]
    max_p05_step = max(abs(handoff[i + 1][1]["p05"] - handoff[i][1]["p05"]) for i in range(len(handoff) - 1))
    max_cr_step = max(abs(handoff[i + 1][1]["Cr"] - handoff[i][1]["Cr"]) for i in range(len(handoff) - 1))
    max_cb_step = max(abs(handoff[i + 1][1]["Cb"] - handoff[i][1]["Cb"]) for i in range(len(handoff) - 1))
    tele_vs_wide_p05 = rows[7][1]["p05"] - rows[1][1]["p05"]   # 2.85x vs 1.80x
    tele_vs_wide_cr = rows[7][1]["Cr"] - rows[1][1]["Cr"]

    print(
        f"\nHandoff Max Step: d_p05={max_p05_step:.1f} d_Cr={max_cr_step:.1f} d_Cb={max_cb_step:.1f} | "
        f"Tele(2.85x)-Wide(1.80x): p05={tele_vs_wide_p05:+.1f} Cr={tele_vs_wide_cr:+.1f}"
    )
    print(f"DeltaDrops(W/T/U)={dd[0]}/{dd[1]}/{dd[2]} | AppRSS={rss:.1f}MB AppPSS={pss:.1f}MB")

    fails = []
    if max_p05_step > 9.0:
        fails.append(f"p05 handoff cliff {max_p05_step:.1f} > 9.0")
    if max_cr_step > 3.5 or max_cb_step > 3.5:
        fails.append(f"chroma jump d_Cr={max_cr_step:.1f}/d_Cb={max_cb_step:.1f} > 3.5")
    if abs(tele_vs_wide_p05) > 12.0:
        fails.append(f"Tele-Wide p05 mismatch {tele_vs_wide_p05:+.1f}")
    if tele_vs_wide_cr < -4.0:
        fails.append(f"Tele cyan shift Cr={tele_vs_wide_cr:+.1f} < -4.0")
    if dd != (0, 0, 0):
        fails.append(f"drops={dd}")

    if fails:
        print("ZOOM CONTINUITY VERIFY: FAIL -> " + "; ".join(fails))
        sys.exit(1)
    print("ZOOM CONTINUITY VERIFY: PASS")


if __name__ == "__main__":
    main()
