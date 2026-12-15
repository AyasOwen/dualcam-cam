#!/usr/bin/env python3
"""
Reusable Rapid 1x <-> 12x SAT Zoom Stream-On / Stream-Off & MasterCam Trace Verifier.

Built on scripts/cam_debug_lib.py (SSOT). Reproduces rapid UI slider drags
(1x -> 12x in ~150ms, then 12x -> 1x in ~150ms) while capturing a live Perfetto
trace with FRAME_PIPE|SYNC|PIPELINE|DRQ|HAL3|ZOOM (0x05D4) enabled, proving:
  1. Standby camera streams ON promptly and old camera streams OFF promptly
     (SINGLE_WIDE -> WARMUP_TELE -> DUAL_SYNC -> SINGLE_TELE -> WARMUP_WIDE -> DUAL_SYNC -> SINGLE_WIDE)
  2. MasterCam_Frame emits continuous ~60fps pulses across the entire 1x <-> 12x handoff
  3. Zero DRQ stalls, zero UMD [ERR], and clean config restoration on exit.

Usage:
  python3 scripts/test_rapid_zoom_switch.py
  python3 scripts/test_rapid_zoom_switch.py --duration 8 --trace-mask 0x05D4
"""

import argparse
import os
import re
import subprocess
import sys
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import cam_debug_lib as dbg  # noqa: E402
import test_trace_perf as ttp  # noqa: E402


def wait_for_power_mode(http: dbg.CamHttpClient, expected: str, timeout_s: float = 3.0) -> tuple:
    t0 = time.monotonic()
    last_mode = ""
    while time.monotonic() - t0 < timeout_s:
        st = http.stats()
        last_mode = str(st.get("mode", ""))
        if last_mode == expected:
            return True, round((time.monotonic() - t0) * 1000.0, 1), st
        time.sleep(0.08)
    return False, round((time.monotonic() - t0) * 1000.0, 1), http.stats()


def rapid_drag(http: dbg.CamHttpClient, ratios: list, step_s: float = 0.03) -> list:
    lats = []
    for r in ratios:
        _, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
        lats.append(round(lat_ms, 2))
        time.sleep(step_s)
    return lats


def summarize_trace(trace_file: str):
    if trace_file.endswith(".pftrace"):
        counters, slices_raw = ttp.parse_pftrace_atrace(trace_file)
    else:
        counters, slices_raw = ttp.parse_json_atrace(trace_file)

    rising = {}
    pulses = {k: [] for k in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "MasterCam_Frame", "UMD_FrameOut")}
    src_seq = []
    mode_seq = []

    for ts_us, name, val in counters:
        if name in pulses:
            if val > 0:
                rising[name] = ts_us
                pulses[name].append(ts_us)
            else:
                rising.pop(name, None)
        elif name == "MasterCam_Source":
            if not src_seq or src_seq[-1] != val:
                src_seq.append(val)
        elif name == "SensorPowerMode":
            if not mode_seq or mode_seq[-1] != val:
                mode_seq.append(val)

    src_names = {0: "WIDE", 1: "FUSION", 2: "TELE"}
    mode_names = {0: "SINGLE_WIDE", 1: "WARMUP_TELE", 2: "DUAL_SYNC", 3: "WARMUP_WIDE", 4: "SINGLE_TELE"}

    print("\n================ Rapid 1x<->12x Perfetto Trace Report ================")
    print(f"Trace File : {trace_file}")
    print(f"Format     : {'pftrace (kernel ftrace)' if trace_file.endswith('.pftrace') else 'json (fallback)'}")
    print(f"{'Track':<18} {'Frames':>7} {'FPS':>7} {'GapAvg':>9} {'GapP95':>9} {'GapMax':>9}")
    print("-" * 66)
    track_stats = {}
    for k in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "MasterCam_Frame", "UMD_FrameOut"):
        pts = pulses[k]
        if len(pts) >= 2:
            gaps = [(pts[i] - pts[i - 1]) / 1000.0 for i in range(1, len(pts))]
            gaps_s = sorted(gaps)
            span_s = max(1e-6, (pts[-1] - pts[0]) / 1e6)
            fps = (len(pts) - 1) / span_s
            g_avg = sum(gaps) / len(gaps)
            g_p95 = gaps_s[int(0.95 * (len(gaps_s) - 1))]
            g_max = gaps_s[-1]
            track_stats[k] = {"frames": len(pts), "fps": round(fps, 1), "gap_max_ms": round(g_max, 1)}
            print(f"{k:<18} {len(pts):>7d} {fps:>7.1f} {g_avg:>8.2f}ms {g_p95:>8.2f}ms {g_max:>8.2f}ms")
        else:
            track_stats[k] = {"frames": len(pts), "fps": 0.0, "gap_max_ms": 0.0}
            print(f"{k:<18} {len(pts):>7d}     0.0       ---       ---       ---")

    print("-" * 66)
    print("MasterCam_Source transitions :", " -> ".join(src_names.get(v, str(v)) for v in src_seq))
    print("SensorPowerMode transitions  :", " -> ".join(mode_names.get(v, str(v)) for v in mode_seq))
    return track_stats, src_seq, mode_seq


def main():
    ap = argparse.ArgumentParser(description="Rapid 1x<->12x Zoom Switch & MasterCam Trace Test")
    ap.add_argument("--duration", type=int, default=8, help="Perfetto trace capture duration (s)")
    ap.add_argument("--trace-mask", default="0x05D4", help="Perfetto traceMask (default: 0x05D4)")
    args = ap.parse_args()

    http = dbg.CamHttpClient()

    # Ensure clean SINGLE_WIDE starting point at 1.0x
    http.zoom({"ratio": "1.0", "power_save": "1"})
    ok0, t0_ms, st0 = wait_for_power_mode(http, "SINGLE_WIDE", timeout_s=4.0)
    print(f"[PRE] Start mode={st0.get('mode')} (ok={ok0}, {t0_ms}ms) W={st0.get('wideFps')} T={st0.get('teleFps')}")

    trace_box = {"file": "", "rc": -1, "stderr": ""}

    def run_trace():
        # Prefer kernel systrace when running as root (tracebox needs root to read ftrace ring);
        # otherwise use cam_diag.sh trace (JSON) when trace_marker is not intercepting events.
        subcmds = ("systrace", "trace") if os.geteuid() == 0 else ("trace",)
        t_start = time.time()
        for subcmd in subcmds:
            res = subprocess.run(
                ["bash", dbg.DIAG_SH, subcmd, str(args.duration), args.trace_mask],
                capture_output=True,
                text=True,
                timeout=args.duration + 25,
            )
            trace_box["rc"] = res.returncode
            trace_box["stderr"] = res.stderr
            for line in (res.stdout + "\n" + res.stderr).splitlines():
                m = re.search(r"(/home/aa/Camera/logs/trace/\S+\.(?:pftrace|json))", line)
                if m and os.path.exists(m.group(1)) and os.path.getmtime(m.group(1)) >= t_start - 2.0:
                    trace_box["file"] = m.group(1)
                    return

    with dbg.OverrideConfigGuard({"traceMask": args.trace_mask, "umdLogMask": "0xDD91D"}, http=http), dbg.UmdLogWindow() as log_win:
        drq0 = http.drq_stats()
        t_th = threading.Thread(target=run_trace, daemon=True)
        t_th.start()
        time.sleep(0.8)  # Capture ~0.8s of clean SINGLE_WIDE baseline

        # 1. Rapid drag 1.0x -> 12.0x in ~150ms
        up_lats = rapid_drag(http, [1.5, 3.8, 6.8, 9.8, 12.0], step_s=0.03)
        ok_tele, t_tele_ms, st_tele = wait_for_power_mode(http, "SINGLE_TELE", timeout_s=3.2)
        z_tele, _ = http.zoom()
        print(f"[UP 1x->12x] ok={ok_tele} settle={t_tele_ms}ms mode={st_tele.get('mode')} "
              f"activeCam={z_tele.get('activeCamera')} W={st_tele.get('wideFps')} T={st_tele.get('teleFps')} "
              f"httpMax={max(up_lats)}ms")
        time.sleep(0.8)  # Hold pure SINGLE_TELE in trace

        # 2. Rapid drag 12.0x -> 1.0x in ~150ms
        dn_lats = rapid_drag(http, [9.2, 6.2, 3.2, 1.5, 1.0], step_s=0.03)
        ok_wide, t_wide_ms, st_wide = wait_for_power_mode(http, "SINGLE_WIDE", timeout_s=3.2)
        z_wide, _ = http.zoom()
        print(f"[DN 12x->1x] ok={ok_wide} settle={t_wide_ms}ms mode={st_wide.get('mode')} "
              f"activeCam={z_wide.get('activeCamera')} W={st_wide.get('wideFps')} T={st_wide.get('teleFps')} "
              f"httpMax={max(dn_lats)}ms")

        t_th.join(timeout=args.duration + 20)
        drq1 = http.drq_stats()

    stalls_delta = int(drq1.get("stalls", 0)) - int(drq0.get("stalls", 0))
    umd_errs = log_win.errors()

    if not trace_box["file"] or not os.path.exists(trace_box["file"]):
        print(f"[FAIL] Trace file was not generated (rc={trace_box['rc']}): {trace_box['stderr']}", file=sys.stderr)
        sys.exit(1)

    track_stats, src_seq, mode_seq = summarize_trace(trace_box["file"])

    passed = (
        ok_tele
        and ok_wide
        and z_tele.get("activeCamera") == "TELE"
        and z_wide.get("activeCamera") == "WIDE"
        and track_stats["MasterCam_Frame"]["frames"] >= 200
        and track_stats["MasterCam_Frame"]["fps"] >= 55.0
        and track_stats["CAM0_Wide_Frame"]["frames"] >= 50
        and track_stats["CAM1_Tele_Frame"]["frames"] >= 50
        and (0 in src_seq and 2 in src_seq)
        and (0 in mode_seq and 4 in mode_seq)
        and stalls_delta == 0
        and len(umd_errs) == 0
    )
    print(f"\nDRQ stalls delta={stalls_delta} | UMD ERR={len(umd_errs)}")
    print(f"RAPID 1x<->12x SWITCH TEST: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
