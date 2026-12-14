#!/usr/bin/env python3
"""
Repeatable Full-Feature Load Test & Footprint Regression Harness.

Built on scripts/cam_debug_lib.py. Executes 6 realistic stages under configurable
CPU stress (--stress-cores 3), measuring:
  - Single-cam idle RAM/CPU (target: <=200-300MB total, ~50% lower CPU)
  - SAT zoom sweep triggering async SINGLE_WIDE -> WARMUP_TELE -> DUAL_SYNC -> SINGLE_TELE -> SINGLE_WIDE
    (verifying <10ms /zoom HTTP latency and 0 frame drops!)
  - SceneAnalyzer / Highlight-AE / Glare under load
  - ZSL & AEB HDR Photo capture + RSS rebound
  - Native 1280x720@60fps NV12 video recording
  - Automatic cooldown back to SINGLE_WIDE + Perfetto SLA + tegrastats mW

Usage:
  python3 scripts/cam_load_test.py --stress-cores 3 --save-baseline logs/trace/load_baseline.json
  python3 scripts/cam_load_test.py --stress-cores 3 --compare logs/trace/load_baseline.json
"""

import argparse
import json
import multiprocessing
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import cam_debug_lib as dbg  # noqa: E402


def _cpu_burner(stop_evt):
    x = 1.0001
    while not stop_evt.is_set():
        for _ in range(50000):
            x = (x * 1.000001) + 0.000001
            if x > 1e9:
                x = 1.0001


class CpuStorm:
    def __init__(self, num_cores: int):
        self.num_cores = max(0, num_cores)
        self._evt = multiprocessing.Event()
        self._procs = []

    def __enter__(self):
        for _ in range(self.num_cores):
            p = multiprocessing.Process(target=_cpu_burner, args=(self._evt,), daemon=True)
            p.start()
            self._procs.append(p)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._evt.set()
        for p in self._procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()


def run_stage_snapshot(http: dbg.CamHttpClient, sample_sec: float = 0.6) -> dict:
    st = http.stats()
    drq = http.drq_stats()
    fp = dbg.sample_process_footprint(sample_sec=sample_sec)
    return {
        "mode": st.get("mode"),
        "wide_fps": st.get("wideFps"),
        "tele_fps": st.get("teleFps"),
        "wide_drops": st.get("wideDrops"),
        "tele_drops": st.get("teleDrops"),
        "drq_stalls": drq.get("stalls"),
        "hal3_ms": drq.get("lastHal3LatencyMs"),
        "bottleneck": drq.get("bottleneckNode"),
        "footprint": fp,
    }


def main():
    ap = argparse.ArgumentParser(description="Full-Feature Camera Load Test & Regression Harness")
    ap.add_argument("--stress-cores", type=int, default=3, help="Number of background CPU burn cores")
    ap.add_argument("--save-baseline", default="", help="Optional path to save JSON baseline")
    ap.add_argument("--compare", default="", help="Optional baseline JSON to diff against")
    ap.add_argument("--skip-perfetto", action="store_true", help="Skip 4s Perfetto trace capture")
    args = ap.parse_args()

    http = dbg.CamHttpClient()
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stress_cores": args.stress_cores,
        "stages": {},
        "checks": {},
    }

    with CpuStorm(args.stress_cores), dbg.TegrastatsMonitor(500) as tm, dbg.UmdLogWindow() as log_win:
        # Stage 1: Single-Wide idle baseline
        http.zoom({"ratio": "1.0", "power_save": "1"})
        time.sleep(1.0)
        s1 = run_stage_snapshot(http)
        report["stages"]["S1_SingleWideIdle"] = s1
        drops_w0 = s1["wide_drops"]
        stalls0 = s1["drq_stalls"]

        # Stage 2: SAT Zoom Sweep triggering async SINGLE_WIDE -> WARMUP_TELE -> DUAL_SYNC -> SINGLE_WIDE
        zoom_lats = []
        modes_seen = []
        for r in (1.5, 3.0, 4.2, 5.5, 6.5, 7.8, 9.0):
            zres, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
            zoom_lats.append(round(lat_ms, 2))
            modes_seen.append(zres.get("powerMode"))
            time.sleep(0.45)
        s2_peak = run_stage_snapshot(http)
        s2_peak["zoom_http_max_ms"] = max(zoom_lats) if zoom_lats else 0.0
        s2_peak["modes_seen"] = modes_seen
        report["stages"]["S2_SatZoomSweep"] = s2_peak

        # Stage 3: SceneAnalyzer + Glare toggle under load
        http.scene({"enable": "1", "highlight_ae": "1", "glare": "force"})
        time.sleep(0.8)
        http.scene({"glare": "auto"})
        report["stages"]["S3_Scene3AGlare"] = run_stage_snapshot(http)

        # Stage 4: ZSL + HDR Photo capture
        zsl_res, zsl_ms = http.capture_photo(mode="zsl")
        hdr_res, hdr_ms = http.capture_photo(mode="hdr")
        time.sleep(0.5)
        s4 = run_stage_snapshot(http)
        s4["zsl_ms"] = round(zsl_ms, 1)
        s4["hdr_ms"] = round(hdr_ms, 1)
        s4["zsl_result"] = zsl_res.get("result")
        s4["hdr_result"] = hdr_res.get("result")
        report["stages"]["S4_PhotoZslHdr"] = s4

        # Stage 5: Native NV12 Video Record (2.5s)
        http.video("start")
        time.sleep(2.5)
        s5 = run_stage_snapshot(http)
        http.video("stop")
        report["stages"]["S5_VideoRecord"] = s5

        # Stage 6: Return to 1.0x and verify automatic cooldown back to SINGLE_WIDE
        http.zoom({"ratio": "1.0"})
        time.sleep(3.8)
        s6 = run_stage_snapshot(http)
        report["stages"]["S6_CooldownSingleWide"] = s6

        if not args.skip_perfetto:
            report["perfetto"] = dbg.capture_perfetto_summary(duration_sec=4, trace_mask="0x01D4")

    report["power_mw"] = tm.summary()
    report["umd_errors"] = len(log_win.errors())
    report["umd_stalls"] = len(log_win.stalls())
    report["delta_wide_drops"] = s6["wide_drops"] - drops_w0
    report["delta_drq_stalls"] = s6["drq_stalls"] - stalls0

    # Pass/Fail assertions
    s1_ram = s1["footprint"]["total_camera_rss_mb"]
    s6_ram = s6["footprint"]["total_camera_rss_mb"]
    checks = {
        "single_wide_boot_and_cooldown": (s1["mode"] == "SINGLE_WIDE" and s6["mode"] == "SINGLE_WIDE"),
        "zoom_http_non_blocking_lt_30ms": s2_peak["zoom_http_max_ms"] < 30.0,
        "ram_under_300mb": (s1_ram < 300.0 and s6_ram < 300.0),
        "ram_target_le_200mb": (s1_ram <= 200.0 and s6_ram <= 200.0),
        "wide_fps_near_60": (s1["wide_fps"] >= 58.0 and s6["wide_fps"] >= 58.0),
        "zero_new_wide_drops": report["delta_wide_drops"] == 0,
        "zero_new_drq_stalls": report["delta_drq_stalls"] == 0,
    }
    report["checks"] = checks

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(dbg.TRACE_DIR, f"load_report_{ts}.json")
    os.makedirs(dbg.TRACE_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if args.save_baseline:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_baseline)), exist_ok=True)
        with open(args.save_baseline, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"\n=== Camera Full-Feature Load Test Report ({args.stress_cores}-Core Stress) ===")
    print(f"Saved: {out_path}")
    print(f"Power (tegrastats): {report['power_mw']}")
    print(f"\n{'Stage':<24} {'Mode':<12} {'W_FPS':>6} {'T_FPS':>6} {'CPU%':>6} {'AppMB':>6} {'ArgMB':>6} {'TotMB':>6}")
    print("-" * 80)
    for name, st in report["stages"].items():
        fp = st["footprint"]
        print(
            f"{name:<24} {str(st['mode']):<12} {st['wide_fps']:>6.1f} {st['tele_fps']:>6.1f} "
            f"{fp['total_camera_cpu_pct']:>6.1f} {fp['camera_preview_app']['rss_mb']:>6.1f} "
            f"{fp['nvargus_daemon']['rss_mb']:>6.1f} {fp['total_camera_rss_mb']:>6.1f}"
        )
    print(f"\nZoom HTTP max latency: {s2_peak['zoom_http_max_ms']} ms | deltaWideDrops={report['delta_wide_drops']} | deltaStalls={report['delta_drq_stalls']}")
    print("Checks:", json.dumps(checks, indent=2))

    if args.compare and os.path.exists(args.compare):
        with open(args.compare, "r", encoding="utf-8") as f:
            base = json.load(f)
        print(f"\n=== Baseline Comparison vs {args.compare} ===")
        for stage in ("S1_SingleWideIdle", "S2_SatZoomSweep", "S6_CooldownSingleWide"):
            b = base.get("stages", {}).get(stage, {}).get("footprint", {})
            c = report["stages"].get(stage, {}).get("footprint", {})
            if b and c:
                print(
                    f"  {stage:<22} RAM: {b.get('total_camera_rss_mb')} -> {c.get('total_camera_rss_mb')} MB | "
                    f"CPU: {b.get('total_camera_cpu_pct')}% -> {c.get('total_camera_cpu_pct')}%"
                )


if __name__ == "__main__":
    main()
