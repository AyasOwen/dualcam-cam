#!/usr/bin/env python3
"""
Automated Continuous SAT Zoom Sweep, Transition Smoothness, and Trace/Log Auditor.

Simulates real-world continuous zoom slider sweeps (1.0x -> 12.0x -> 1.0x) and rapid
random scrub stress while streaming /stream/main, recording ZOOM/DRQ/HAL3 Perfetto
trace + UMD_LOG_ZOOM logs, and checking for frame drops, stalls, geometric jumps,
and sharpness discontinuities across the Wide <-> Tele handoff.

Usage:
  python3 scripts/test_zoom_sweep.py --save-strip /tmp/zoom_sweep_strip.jpg
"""
import argparse
import glob
import json
import os
import random
import re
import threading
import time
import urllib.request

import cv2
import numpy as np

CFG_PATH = "/home/aa/Camera/config/cam_override_settings.txt"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get_json(port: int, path: str, timeout: float = 6.0) -> dict:
    with OPENER.open(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_get_bytes(port: int, path: str, timeout: float = 6.0) -> bytes:
    with OPENER.open(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.read()


class MjpegStreamConsumer(threading.Thread):
    def __init__(self, port: int, path: str = "/stream/main"):
        super().__init__(daemon=True)
        self.port = port
        self.path = path
        self.stop_evt = threading.Event()
        self.frames = 0
        self.errors = 0
        self.bytes_total = 0

    def run(self):
        try:
            with OPENER.open(f"http://127.0.0.1:{self.port}{self.path}", timeout=8) as r:
                buf = b""
                while not self.stop_evt.is_set():
                    chunk = r.read(8192)
                    if not chunk:
                        break
                    buf += chunk
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi < 0:
                            buf = buf[-2:]
                            break
                        eoi = buf.find(b"\xff\xd9", soi + 2)
                        if eoi < 0:
                            buf = buf[soi:]
                            break
                        frame = buf[soi : eoi + 2]
                        buf = buf[eoi + 2 :]
                        self.frames += 1
                        self.bytes_total += len(frame)
        except Exception:
            if not self.stop_evt.is_set():
                self.errors += 1


def sharpness_score(bgr: np.ndarray) -> float:
    # Exclude top 36px HUD bar
    gray = cv2.cvtColor(bgr[40:, :], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.std(cv2.Laplacian(gray, cv2.CV_32F)))


def main():
    parser = argparse.ArgumentParser(description="Continuous SAT Zoom Sweep & Trace/Log Verifier")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--save-strip", default="", help="Optional contact-sheet path across handoff")
    args = parser.parse_args()

    with open(CFG_PATH, "r", encoding="utf-8") as f:
        orig_cfg = f.read()

    # Record initial UMD log offset & stats
    logs = sorted(glob.glob("/home/aa/Camera/logs/umd/cam_umd_*.log"))
    log_path = logs[-1] if logs else ""
    log_start_size = os.path.getsize(log_path) if log_path and os.path.exists(log_path) else 0

    st0 = http_get_json(args.port, "/stats")
    drq0 = http_get_json(args.port, "/drq-stats")
    z0 = http_get_json(args.port, "/zoom")

    consumer = MjpegStreamConsumer(args.port, "/stream/main")
    strip_tiles = []
    sweep_metrics = []

    try:
        # Enable targeted ZOOM + PIPELINE + DRQ + HAL3 trace & UMD_LOG_ZOOM verbose
        mod = re.sub(r"traceMask=[^;\n]+", "traceMask=0x05DC", orig_cfg)
        mod = re.sub(r"umdVerboseMask=[^;\n]+", "umdVerboseMask=0x00010", mod)
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            f.write(mod)
        http_get_json(args.port, "/reload-config")

        http_get_json(args.port, "/main-cam?src=auto")
        http_get_json(args.port, "/zoom?ratio=1.0&smooth_ms=120")
        time.sleep(0.3)

        consumer.start()
        t_start = time.time()

        # Phase 1: Smooth sweep 1.0x -> 12.0x -> 1.0x, sampling key zoom points for strip & continuity
        handoff = float(z0.get("handoffZoom", 7.75))
        sample_points = sorted(set([
            1.0, 2.5, 4.5,
            round(max(1.2, handoff * 0.68), 2),
            round(max(1.3, handoff * 0.78), 2),
            round(max(1.4, handoff * 0.88), 2),
            round(max(1.5, handoff * 0.96), 2),
            round(min(11.5, handoff * 1.06), 2),
            10.0, 12.0,
        ]))

        prev_im = None
        for z in sample_points:
            rz = http_get_json(args.port, f"/zoom?ratio={z:.2f}&smooth_ms=0")
            time.sleep(0.12)
            jpg = http_get_bytes(args.port, "/snapshot/main")
            im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            sh = sharpness_score(im)
            mad = float(np.mean(np.abs(im[40:].astype(np.float32) - prev_im[40:].astype(np.float32)))) if prev_im is not None else 0.0
            prev_im = im
            sweep_metrics.append((z, rz["activeCamera"], rz["blendAlpha"], rz["alignLocked"], sh, mad))
            if args.save_strip:
                tile = cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, f"{z:.2f}x a={rz['blendAlpha']:.2f} sh={sh:.1f}", (6, 172),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
                strip_tiles.append(tile)

        # Phase 2: Continuous rapid slider scrub (simulate frantic user dragging 1.0x <-> 12.0x)
        http_get_json(args.port, "/zoom?smooth_ms=150")
        rng = random.Random(42)
        for i in range(45):
            if i < 20:
                z = 1.0 + (11.0 * i / 19.0)
            elif i < 35:
                z = 12.0 - (11.0 * (i - 20) / 14.0)
            else:
                z = rng.uniform(1.0, 12.0)
            http_get_json(args.port, f"/zoom?ratio={z:.2f}")
            time.sleep(0.065)

        elapsed = time.time() - t_start
        consumer.stop_evt.set()
        consumer.join(timeout=2.0)

        st1 = http_get_json(args.port, "/stats")
        drq1 = http_get_json(args.port, "/drq-stats")
        z1 = http_get_json(args.port, "/zoom")
    finally:
        with open(CFG_PATH, "w", encoding="utf-8") as f:
            f.write(orig_cfg)
        try:
            http_get_json(args.port, "/reload-config")
            http_get_json(args.port, "/zoom?ratio=1.0&smooth_ms=180")
        except Exception as e:
            print("Restore error:", e)

    if args.save_strip and strip_tiles:
        cols = 5
        rows = (len(strip_tiles) + cols - 1) // cols
        while len(strip_tiles) < rows * cols:
            strip_tiles.append(np.zeros_like(strip_tiles[0]))
        grid = np.vstack([np.hstack(strip_tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(args.save_strip, grid, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Audit new UMD log lines for ERR
    err_lines = []
    if log_path and os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(log_start_size)
            for ln in f:
                if "[ERR]" in ln:
                    err_lines.append(ln.strip())

    w_drops = st1["wideDrops"] - st0["wideDrops"]
    t_drops = st1["teleDrops"] - st0["teleDrops"]
    stalls_delta = drq1["stalls"] - drq0["stalls"]
    stream_fps = consumer.frames / max(0.1, elapsed)

    print("================ Continuous SAT Zoom Sweep Report ================")
    print(f"Duration: {elapsed:.2f}s | /stream/main received: {consumer.frames} frames ({stream_fps:.1f} fps, errs={consumer.errors})")
    print(f"Sensor FPS: Wide={st1['wideFps']:.1f} Tele={st1['teleFps']:.1f} | Drops: Wide=+{w_drops} Tele=+{t_drops} | DRQ stalls=+{stalls_delta} | UMD ERR={len(err_lines)}")
    print(f"Alignment : locked={z1['alignLocked']} valid={z1['alignValid']} scale={z1['scale']:.2f}x dx={z1['dx']:+.1f} dy={z1['dy']:+.1f} rot={z1['rotDeg']:+.2f}deg inliers={z1['inliers']}")
    print("Handoff Step Metrics:")
    for z, cam, a, lck, sh, mad in sweep_metrics:
        print(f"  z={z:5.2f}x | cam={cam:4s} a={a:.2f} lock={str(lck):5s} | sharp(LapStd)={sh:5.2f} | stepMAD={mad:5.2f}")
    if err_lines:
        print("UMD ERR lines:")
        for ln in err_lines[:5]:
            print(" ", ln)

    ok = (st1["wideFps"] >= 58.0 and st1["teleFps"] >= 58.0 and w_drops == 0 and t_drops == 0 and
          consumer.errors == 0 and len(err_lines) == 0 and stalls_delta <= 1)
    print(f"ZOOM SWEEP RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
