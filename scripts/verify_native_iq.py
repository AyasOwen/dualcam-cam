#!/usr/bin/env python3
"""
Native-Resolution Dual-Camera IQ & 3A Verification Tool.

Always evaluates real, uncompressed native sensor NV12 frames captured via `/capture-yuv`
(`captures/snapshot/snap_*_cam0_wide.nv12` & `snap_*_cam1_tele.nv12` + `.meta.txt`, plus
native 2560x720 `snap_*_dual.jpg` and native 1280x720 `captures/photo/*.jpg`), NEVER the
downscaled 640x360 HTTP preview `/snapshot` stream.

Usage:
  python3 scripts/verify_native_iq.py
  python3 scripts/verify_native_iq.py --keep-captures --save-qa /tmp/native_dual_qa.jpg
"""

import argparse
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np


def http_get_json(port: int, path: str, timeout: float = 6.0) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_meta(meta_path: str) -> dict:
    meta = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = v.strip()
    return meta


def load_native_nv12(nv12_path: str):
    meta = read_meta(nv12_path + ".meta.txt")
    w = int(meta["width"])
    h = int(meta["height"])
    expected_bytes = w * h * 3 // 2
    raw = np.fromfile(nv12_path, dtype=np.uint8)
    if raw.size != expected_bytes:
        raise RuntimeError(f"{nv12_path}: size {raw.size} != expected {expected_bytes} ({w}x{h} NV12)")
    y = raw[: w * h].reshape(h, w)
    uv = raw[w * h :].reshape(h // 2, w // 2, 2)
    cb = uv[:, :, 0]
    cr = uv[:, :, 1]
    return y, cb, cr, meta


def evaluate_native_pair(port: int, label: str, save_qa_path: str = "", cleanup_files: list = None):
    rep = http_get_json(port, "/capture-yuv", timeout=10.0)
    if rep.get("result") != "SUCCESS":
        raise RuntimeError(f"/capture-yuv failed: {rep}")

    w_nv12 = rep.get("wideNv12", "")
    t_nv12 = rep.get("teleNv12", "")
    d_jpg = rep.get("dualJpg", "")
    if not w_nv12 or not t_nv12:
        raise RuntimeError(f"[{label}] /capture-yuv returned incomplete dual paths: {rep}")
    if cleanup_files is not None:
        cleanup_files.extend([w_nv12, w_nv12 + ".meta.txt", t_nv12, t_nv12 + ".meta.txt", d_jpg])

    wy, wcb, wcr, wmeta = load_native_nv12(w_nv12)
    ty, tcb, tcr, tmeta = load_native_nv12(t_nv12)

    # Verify companion dual.jpg is truly native full resolution (2*W x H, no preview downscale)
    dual_im = cv2.imread(d_jpg)
    if dual_im is None:
        raise RuntimeError(f"Failed to read {d_jpg}")
    dh, dw = dual_im.shape[:2]
    exp_dw, exp_dh = wy.shape[1] * 2, wy.shape[0]
    if dw != exp_dw or dh != exp_dh:
        raise RuntimeError(f"dual.jpg is {dw}x{dh}, expected native {exp_dw}x{exp_dh}")

    if save_qa_path:
        cv2.imwrite(save_qa_path, dual_im, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # ORB affine Wide -> Tele directly on native 1280x720 uncompressed Y planes
    ch, cw = wy.shape
    orb = cv2.ORB_create(1500)
    kp1, des1 = orb.detectAndCompute(wy, None)
    kp2, des2 = orb.detectAndCompute(ty, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:300]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    M, inliers = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or inliers is None or int(inliers.sum()) < 15:
        raise RuntimeError(f"[{label}] ORB alignment failed on native NV12")

    warped_wy = cv2.warpAffine(wy, M, (cw, ch))
    mask = cv2.warpAffine(np.ones_like(wy) * 255, M, (cw, ch)) > 250
    valid = (
        mask
        & (warped_wy > 24)
        & (warped_wy < 235)
        & (ty > 24)
        & (ty < 235)
        & (np.abs(ty.astype(np.int16) - warped_wy.astype(np.int16)) < 65)
    )
    y_diff = ty[valid].astype(np.float32) - warped_wy[valid].astype(np.float32)

    # Full-res upsampled Cb/Cr comparison on exact same matched pixels
    wcb_full = cv2.resize(wcb, (cw, ch), interpolation=cv2.INTER_NEAREST)
    wcr_full = cv2.resize(wcr, (cw, ch), interpolation=cv2.INTER_NEAREST)
    tcb_full = cv2.resize(tcb, (cw, ch), interpolation=cv2.INTER_NEAREST)
    tcr_full = cv2.resize(tcr, (cw, ch), interpolation=cv2.INTER_NEAREST)
    warped_wcb = cv2.warpAffine(wcb_full, M, (cw, ch), flags=cv2.INTER_NEAREST)
    warped_wcr = cv2.warpAffine(wcr_full, M, (cw, ch), flags=cv2.INTER_NEAREST)
    cb_diff = float((tcb_full[valid].astype(np.float32) - warped_wcb[valid].astype(np.float32)).mean())
    cr_diff = float((tcr_full[valid].astype(np.float32) - warped_wcr[valid].astype(np.float32)).mean())

    s3a = http_get_json(port, "/3a-sync")
    print(
        f"[{label}] NATIVE NV12 {cw}x{ch} (dual.jpg {dw}x{dh}) | "
        f"inliers={int(inliers.sum())} matched_px={int(valid.sum())} | "
        f"W_exp={float(wmeta['exposure_ns'])/1e6:.2f}ms/g={float(wmeta['analog_gain']):.2f}x "
        f"T_exp={float(tmeta['exposure_ns'])/1e6:.2f}ms/g={float(tmeta['analog_gain']):.2f}x"
    )
    print(
        f"  Native Matched Y : Wide={warped_wy[valid].mean():.2f} Tele={ty[valid].mean():.2f} "
        f"| Tele-Wide mean={y_diff.mean():+.2f} median={np.median(y_diff):+.2f} "
        f"| dCb={cb_diff:+.2f} dCr={cr_diff:+.2f}"
    )
    print(
        f"  3A-Sync Telemetry: sensRatio={s3a.get('sensRatio', 0.0):.3f} "
        f"yDelta={s3a.get('yDelta', 0.0):+.2f} cbDelta={s3a.get('cbDelta', 0.0):+.2f} "
        f"crDelta={s3a.get('crDelta', 0.0):+.2f} converged={s3a.get('converged')}"
    )
    return {
        "y_mean_diff": float(y_diff.mean()),
        "y_median_diff": float(np.median(y_diff)),
        "cb_diff": cb_diff,
        "cr_diff": cr_diff,
        "dual_jpg_size": (dw, dh),
        "nv12_size": (cw, ch),
    }


def main():
    parser = argparse.ArgumentParser(description="Native 1280x720 NV12 Dual-Cam IQ & 3A Verifier")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--save-qa", default="", help="Optional path to copy native 2560x720 dual JPEG for visual QA")
    parser.add_argument("--keep-captures", action="store_true", help="Keep temporary capture-yuv dumps in captures/snapshot/")
    parser.add_argument("--check-photo", action="store_true", help="Also verify /capture/photo ZSL native resolution")
    args = parser.parse_args()

    # Wait briefly for 3A Sync convergence
    for i in range(12):
        s3a = http_get_json(args.port, "/3a-sync")
        if i >= 2 and s3a.get("converged"):
            break
        time.sleep(0.5)

    temp_files = []
    results = {}
    try:
        results["AUTO_DEFAULT"] = evaluate_native_pair(
            args.port, "AUTO_DEFAULT", save_qa_path=args.save_qa, cleanup_files=temp_files
        )

        http_get_json(args.port, "/ae-roi?x=0.55&y=0.20&cam=wide")
        time.sleep(2.5)
        results["TAP_BRIGHT_WIDE"] = evaluate_native_pair(
            args.port, "TAP_BRIGHT_WIDE", cleanup_files=temp_files
        )

        http_get_json(args.port, "/ae-roi?x=0.50&y=0.75&cam=tele")
        time.sleep(2.5)
        results["TAP_DARK_TELE"] = evaluate_native_pair(
            args.port, "TAP_DARK_TELE", cleanup_files=temp_files
        )

        http_get_json(args.port, "/ae-roi?reset=1")
        time.sleep(2.5)
        results["RESET_AUTO"] = evaluate_native_pair(
            args.port, "RESET_AUTO", cleanup_files=temp_files
        )

        if args.check_photo:
            pz = http_get_json(args.port, "/capture/photo?mode=zsl")
            p_path = pz.get("jpegPath", "")
            pim = cv2.imread(p_path) if p_path else None
            if pim is None or pim.shape[1] < 1280 or pim.shape[0] < 720:
                raise RuntimeError(f"Photo ZSL not native 1280x720: {pz}")
            print(f"[PHOTO_ZSL] NATIVE JPEG {pim.shape[1]}x{pim.shape[0]} ({os.path.getsize(p_path)/1024:.1f} KB) -> {p_path}")
            if not args.keep_captures and p_path and os.path.exists(p_path):
                temp_files.append(p_path)
    finally:
        if not args.keep_captures:
            for f in temp_files:
                try:
                    if f and os.path.exists(f):
                        os.remove(f)
                except OSError:
                    pass

    failures = []
    for k, r in results.items():
        if abs(r["y_mean_diff"]) > 5.0:
            failures.append(f"{k}: |y_mean_diff|={abs(r['y_mean_diff']):.2f} > 5.0")
    if failures:
        print("NATIVE IQ RESULT: FAIL -> " + "; ".join(failures))
        return 1
    print("NATIVE IQ RESULT: PASS (All native 1280x720 NV12 matched-object brightness within +-5.0 Y)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
