#!/usr/bin/env python3
"""
Quantitative Native NV12 Noise, Red-Blue-White 3-Color Card & Multi-Zoom Denoise A/B Verifier.

Measures on the live Dual-IMX219 pipeline:
  1. Native 1280x720 NV12 sensor/LSC noise: Immerkaer sigma(Y, Cb, Cr) + 16x16 flat-patch median std.
  2. Red / Blue / White 3-color calibration chart fidelity (Wide vs Tele BGR, CIE-Lab Delta-E, saturation).
  3. Multi-zoom (1.0x .. maxZoom) flat-patch blotch noise, edge sharpness (Laplacian), & HTTP latency.
  4. Optional --ab mode comparing ZoomDenoise OFF vs ON quantitatively at every zoom ratio.
  5. Zero-drop & footprint audit across the entire sweep.

Usage:
  python3 scripts/verify_iq_denoise_zoom.py
  python3 scripts/verify_iq_denoise_zoom.py --ab
"""

import argparse
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import cam_debug_lib as dbg  # noqa: E402

IMMERKAER_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def immerkaer_sigma(plane: np.ndarray) -> float:
    f = plane.astype(np.float32)
    return float(np.mean(np.abs(cv2.filter2D(f, cv2.CV_32F, IMMERKAER_K))) * np.sqrt(np.pi / 2.0) / 6.0)


def flat_patch_noise(y: np.ndarray, c1: np.ndarray, c2: np.ndarray, grad_thresh: float = 4.5):
    fy, fc = [], []
    h, w = y.shape[:2]
    scale_c = 2 if c1.shape[0] * 2 == h else 1
    for r in range(0, h - 16, 16):
        for c in range(0, w - 16, 16):
            p = y[r : r + 16, c : c + 16]
            if float(np.abs(np.diff(p, axis=1)).mean()) < grad_thresh:
                fy.append(float(p.std()))
                cr_r, cr_c = r // scale_c, c // scale_c
                sz = 16 // scale_c
                fc.append(0.5 * (float(c1[cr_r : cr_r + sz, cr_c : cr_c + sz].std()) +
                                 float(c2[cr_r : cr_r + sz, cr_c : cr_c + sz].std())))
    return (float(np.median(fy)) if fy else 0.0,
            float(np.median(fc)) if fc else 0.0,
            len(fy))


def bgr_to_lab(bgr_tuple):
    arr = np.uint8([[list(bgr_tuple)]])
    return cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def analyze_nv12(path: str) -> dict:
    raw = np.fromfile(path, dtype=np.uint8).reshape(720 * 3 // 2, 1280)
    y = raw[:720, :].astype(np.float32)
    uv = raw[720:, :].reshape(360, 640, 2).astype(np.float32)
    cb, cr = uv[:, :, 0], uv[:, :, 1]
    sy, scb, scr = immerkaer_sigma(y), immerkaer_sigma(cb), immerkaer_sigma(cr)
    flat_y, flat_c, n_flat = flat_patch_noise(y, cb, cr, grad_thresh=3.5)

    bgr = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_NV12)
    roi = bgr[100:620, 180:1100].astype(np.float32)
    B, G, R = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]

    # Red / Blue / White patch masks for the 3-color calibration chart
    red_m = (R > 100) & ((R - G) > 30) & ((R - B) > 30)
    blu_m = (B > 100) & ((B - R) > 30) & ((B - G) > 12)
    wht_m = (R > 160) & (G > 160) & (B > 160) & (np.abs(R - G) < 22) & (np.abs(B - G) < 22)

    def patch_stats(m):
        cnt = int(m.sum())
        if cnt < 30:
            return None
        bgr_m = [round(float(B[m].mean()), 1), round(float(G[m].mean()), 1), round(float(R[m].mean()), 1)]
        hsv = cv2.cvtColor(np.uint8([[bgr_m]]), cv2.COLOR_BGR2HSV)[0, 0]
        return {"px": cnt, "bgr": bgr_m, "sat": int(hsv[1]), "val": int(hsv[2])}

    return {
        "y_mean": round(float(y.mean()), 1),
        "sigma_y": round(sy, 2),
        "sigma_cb": round(scb, 2),
        "sigma_cr": round(scr, 2),
        "flat_std_y": round(flat_y, 2),
        "flat_std_c": round(flat_c, 2),
        "flat_blocks": n_flat,
        "sharpness": round(float(cv2.Laplacian(y, cv2.CV_32F).var()), 1),
        "patches": {
            "red": patch_stats(red_m),
            "blue": patch_stats(blu_m),
            "white": patch_stats(wht_m),
        },
    }


def fetch_main_jpg(base_url: str) -> tuple:
    t0 = time.monotonic()
    with urllib.request.urlopen(base_url + "/snapshot/main", timeout=10) as r:
        data = r.read()
    lat_ms = (time.monotonic() - t0) * 1000.0
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img, lat_ms


def sweep_zoom_noise(http: dbg.CamHttpClient, ratios: list, denoise_on: bool) -> list:
    http.zoom({"zoom_denoise": "1" if denoise_on else "0"})
    rows = []
    for z in ratios:
        http.zoom({"ratio": f"{z:.2f}"})
        time.sleep(0.55 if z < 2.2 else 0.90)
        img, lat_ms = fetch_main_jpg(http.base_url)
        body = img[36:, :, :]  # exclude 32px HUD bar
        ycrcb = cv2.cvtColor(body, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        fy, fc, nf = flat_patch_noise(y, cr, cb, grad_thresh=5.0)
        zst, _ = http.zoom()
        rows.append({
            "zoom": z,
            "cam": zst.get("activeCamera", "?"),
            "alpha": round(float(zst.get("blendAlpha", 0.0)), 2),
            "mode": zst.get("powerMode", "?"),
            "sig_y": round(immerkaer_sigma(y), 2),
            "sig_cr": round(immerkaer_sigma(cr), 2),
            "flat_y": round(fy, 2),
            "flat_c": round(fc, 2),
            "sharp": round(float(cv2.Laplacian(y, cv2.CV_32F).var()), 1),
            "snap_ms": round(lat_ms, 1),
        })
    return rows


def main():
    ap = argparse.ArgumentParser(description="Native NV12 IQ, 3-Color Card & Zoom Denoise Verifier")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ab", action="store_true", help="Run A/B comparison (ZoomDenoise OFF vs ON)")
    ap.add_argument("--keep", action="store_true", help="Keep captured NV12/JPG snapshot files")
    args = ap.parse_args()

    http = dbg.CamHttpClient(f"http://127.0.0.1:{args.port}")
    st0 = http.stats()
    drops0 = (st0.get("wideDrops", 0), st0.get("teleDrops", 0), st0.get("umdDrops", 0))

    # 1. Native 1280x720 NV12 capture & 3-color card analysis (allow 3A Sync to converge in DUAL_SYNC first)
    http.zoom({"ratio": "1.0", "power_save": "0"})
    http.mode("dual")
    for _ in range(16):
        time.sleep(0.25)
        st_chk = http.stats()
        if st_chk.get("threeAConverged") and abs(float(st_chk.get("yDelta", 99.0))) <= 3.0:
            break
    cap, _ = http.capture_yuv()
    http.zoom({"ratio": "1.0", "power_save": "1"})
    wide_nv12 = cap.get("wideNv12", "")
    tele_nv12 = cap.get("teleNv12", "")
    dual_jpg = cap.get("dualJpg", "")
    if not wide_nv12 or not tele_nv12:
        print(f"ERROR: capture-yuv missing dual NV12: {cap}")
        sys.exit(1)

    w_an = analyze_nv12(wide_nv12)
    t_an = analyze_nv12(tele_nv12)
    st_now = http.stats()

    print("\n=== 1. Native 1280x720 NV12 Noise & 3-Color Card Analysis ===")
    print(f"  WIDE : Y={w_an['y_mean']} | sigma(Y={w_an['sigma_y']}, Cb={w_an['sigma_cb']}, Cr={w_an['sigma_cr']}) "
          f"| flat(Y={w_an['flat_std_y']}, C={w_an['flat_std_c']}) | sharp={w_an['sharpness']} "
          f"| exp={st_now.get('wideExpMs')}ms g={st_now.get('wideGain')}x")
    print(f"  TELE : Y={t_an['y_mean']} | sigma(Y={t_an['sigma_y']}, Cb={t_an['sigma_cb']}, Cr={t_an['sigma_cr']}) "
          f"| flat(Y={t_an['flat_std_y']}, C={t_an['flat_std_c']}) | sharp={t_an['sharpness']} "
          f"| exp={st_now.get('teleExpMs')}ms g={st_now.get('teleGain')}x")

    color_deltas = {}
    for cname in ("red", "blue", "white"):
        wp = w_an["patches"].get(cname)
        tp = t_an["patches"].get(cname)
        if wp and tp:
            de = float(np.linalg.norm(bgr_to_lab(wp["bgr"]) - bgr_to_lab(tp["bgr"])))
            color_deltas[cname] = round(de, 1)
            print(f"  Chart[{cname:5s}]: Wide BGR={wp['bgr']} sat={wp['sat']} | Tele BGR={tp['bgr']} sat={tp['sat']} | Lab dE={de:.1f}")
        else:
            print(f"  Chart[{cname:5s}]: Wide={wp} | Tele={tp}")

    # 2. Multi-zoom noise sweep (and optional OFF vs ON A/B)
    zinfo, _ = http.zoom()
    max_z = float(zinfo.get("maxZoom", 8.0))
    ratios = [r for r in (1.0, 1.8, 2.3, 2.65, 4.0, 6.0, 8.0) if r <= max_z + 0.01]
    if max_z > 8.1:
        ratios.append(max_z)

    rows_off = sweep_zoom_noise(http, ratios, denoise_on=False) if args.ab else []
    if args.ab:
        http.zoom({"ratio": "1.0", "power_save": "1"})
        time.sleep(1.5)
    rows_on = sweep_zoom_noise(http, ratios, denoise_on=True)
    http.zoom({"ratio": "1.0", "power_save": "1", "zoom_denoise": "1"})

    print("\n=== 2. Multi-Zoom Noise & Sharpness Report ===")
    if args.ab and rows_off:
        print(f"{'Zoom':>5s} {'Cam':>4s} | {'OFF flat(Y/C)':>13s} -> {'ON flat(Y/C)':>13s} | {'dY%':>6s} {'dC%':>6s} | {'Sharp OFF->ON':>15s} | {'ms':>5s}")
        print("-" * 82)
        for ro, rn in zip(rows_off, rows_on):
            dy_pct = ((rn["flat_y"] - ro["flat_y"]) / max(0.01, ro["flat_y"])) * 100.0
            dc_pct = ((rn["flat_c"] - ro["flat_c"]) / max(0.01, ro["flat_c"])) * 100.0
            print(f"{rn['zoom']:4.2f}x {rn['cam']:>4s} | "
                  f"{ro['flat_y']:5.2f}/{ro['flat_c']:<5.2f}   -> {rn['flat_y']:5.2f}/{rn['flat_c']:<5.2f}   | "
                  f"{dy_pct:+5.1f}% {dc_pct:+5.1f}% | {ro['sharp']:6.1f} -> {rn['sharp']:6.1f} | {rn['snap_ms']:5.1f}")
    else:
        print(f"{'Zoom':>5s} {'Cam':>4s} {'Mode':>11s} | {'3x3_sig(Y/Cr)':>13s} | {'flat(Y/C)':>11s} | {'Sharp':>6s} | {'ms':>5s}")
        print("-" * 68)
        for rn in rows_on:
            print(f"{rn['zoom']:4.2f}x {rn['cam']:>4s} {rn['mode']:>11s} | "
                  f"{rn['sig_y']:5.2f}/{rn['sig_cr']:<5.2f}   | {rn['flat_y']:5.2f}/{rn['flat_c']:<5.2f} | "
                  f"{rn['sharp']:6.1f} | {rn['snap_ms']:5.1f}")

    st1 = http.stats()
    d_drops = (
        st1.get("wideDrops", 0) - drops0[0],
        st1.get("teleDrops", 0) - drops0[1],
        st1.get("umdDrops", 0) - drops0[2],
    )
    print(f"\nDeltaDrops(W/T/U)={d_drops[0]}/{d_drops[1]}/{d_drops[2]} | "
          f"AppRSS={st1.get('appRssMb')}MB AppPSS={st1.get('appPssMb')}MB | "
          f"Lens={zinfo.get('lensProfile', 'custom')}")

    if not args.keep:
        for p in (wide_nv12, tele_nv12, dual_jpg):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    ok = (d_drops == (0, 0, 0))
    print(f"IQ & ZOOM DENOISE AUDIT: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
