#!/usr/bin/env python3
"""
Automated Perfetto (.pftrace / .json) Capture & Performance SLA Test Script.

Zero external dependencies: includes a lightweight Perfetto protobuf wire decoder
that extracts nanosecond-accurate `atrace` counter pulses (`CAM0_Wide_Frame`,
`CAM1_Tele_Frame`, `UMD_FrameOut`, `Sync_Delta_us`) directly from official `.pftrace`
files (as well as `.json` traces), and samples process CPU% during capture.

Usage:
  ./scripts/test_trace_perf.py --capture 5          # Capture 5s .pftrace + analyze + SLA check
  ./scripts/test_trace_perf.py --file <path>        # Analyze an existing .pftrace or .json file
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from collections import defaultdict


# ---------------------------------------------------------------------------
# Lightweight Perfetto Protobuf Wire Decoder (FtraceEventBundle -> Print)
#   Trace.packet(1) -> TracePacket.ftrace_events(1) ->
#   FtraceEventBundle.event(2) -> FtraceEvent{ timestamp(1), print(32) } ->
#   PrintFtraceEvent.buf(2)
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int):
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    return result, pos


def _iter_fields(buf: bytes, start: int, end: int):
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos)
            yield field_num, 0, val, 0
        elif wire_type == 1:  # 64-bit
            yield field_num, 1, pos, pos + 8
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos)
            yield field_num, 2, pos, pos + length
            pos += length
        elif wire_type == 5:  # 32-bit
            yield field_num, 5, pos, pos + 4
            pos += 4
        else:
            break


def parse_pftrace_atrace(path: str):
    """Extract atrace counter events AND B/E slices directly from official .pftrace."""
    with open(path, "rb") as f:
        data = f.read()

    counters = []
    slices_raw = []  # (ts_us, tid, ph, name)
    # Trace.packet = 1
    for fnum, wt, s, e in _iter_fields(data, 0, len(data)):
        if fnum != 1 or wt != 2:
            continue
        # TracePacket.ftrace_events = 1
        for pf, pwt, ps, pe in _iter_fields(data, s, e):
            if pf != 1 or pwt != 2:
                continue
            # FtraceEventBundle.event = 2
            for bf, bwt, bs, be in _iter_fields(data, ps, pe):
                if bf != 2 or bwt != 2:
                    continue
                ts_ns = None
                pid = 0
                print_buf = None
                for ef, ewt, es, ee in _iter_fields(data, bs, be):
                    if ef == 1 and ewt == 0:
                        ts_ns = es
                    elif ef == 2 and ewt == 0:
                        pid = es
                    elif ef == 3 and ewt == 2:
                        for prf, prwt, prs, pre in _iter_fields(data, es, ee):
                            if prf == 2 and prwt == 2:
                                print_buf = data[prs:pre].decode("utf-8", errors="ignore").strip()
                if ts_ns is None or not print_buf:
                    continue
                ts_us = ts_ns / 1000.0
                if print_buf.startswith("C|"):
                    parts = print_buf.split("|")
                    if len(parts) >= 4:
                        try:
                            counters.append((ts_us, parts[2], int(parts[3])))
                        except ValueError:
                            pass
                elif print_buf.startswith("B|"):
                    parts = print_buf.split("|", 2)
                    if len(parts) == 3:
                        slices_raw.append((ts_us, pid, "B", parts[2]))
                elif print_buf.startswith("E|"):
                    slices_raw.append((ts_us, pid, "E", ""))
                elif print_buf.startswith("S|"):
                    parts = print_buf.split("|", 3)
                    if len(parts) == 4:
                        slices_raw.append((ts_us, parts[3], "S", parts[2]))
                elif print_buf.startswith("F|"):
                    parts = print_buf.split("|", 3)
                    if len(parts) == 4:
                        slices_raw.append((ts_us, parts[3], "F", parts[2]))

    counters.sort(key=lambda x: x[0])
    slices_raw.sort(key=lambda x: x[0])
    return counters, slices_raw


def parse_json_atrace(path: str):
    with open(path, "r", encoding="utf-8") as f:
        evs = json.load(f).get("traceEvents", [])
    counters = []
    slices_raw = []
    for e in evs:
        ph = e.get("ph")
        if ph == "C":
            val = e.get("args", {}).get("val")
            if isinstance(val, int):
                counters.append((float(e["ts"]), e["name"], val))
        elif ph in ("B", "E"):
            slices_raw.append((float(e["ts"]), int(e.get("tid", 0)), ph, e.get("name", "")))
    counters.sort(key=lambda x: x[0])
    slices_raw.sort(key=lambda x: x[0])
    return counters, slices_raw


def sample_cpu_usage(duration_s: float):
    """Sample CPU% of camera_preview_app and nvargus-daemon via ps."""
    samples = defaultdict(list)
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        try:
            out = subprocess.check_output(
                ["ps", "-eo", "comm,%cpu,rss", "--no-headers"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0] in ("camera_preview_", "camera_preview_app", "nvargus-daemon"):
                    name = "camera_preview_app" if parts[0].startswith("camera_preview") else parts[0]
                    samples[name].append((float(parts[1]), int(parts[2]) / 1024.0))
        except Exception:
            pass
        time.sleep(0.5)
    return samples


def percentile(sorted_vals, pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(pct * (len(sorted_vals) - 1))
    return sorted_vals[idx]


def analyze_counters(counters, slices_raw, target_fps: float = 60.0):
    rising_ts = {}
    pulse_starts = defaultdict(list)
    pulse_widths_ms = defaultdict(list)
    sync_deltas_ms = []
    inflight_depths = []
    drq_wait_counters = defaultdict(list)
    drq_exec_counters = defaultdict(list)
    hal3_latencies_ms = []
    three_a_exp_deltas_us = []
    three_a_gain_deltas = []
    three_a_cct_deltas = []

    for ts_us, name, val in counters:
        if name == "Sync_Delta_us":
            sync_deltas_ms.append(val / 1000.0)
            continue
        if name == "InFlight_Req_Depth":
            inflight_depths.append(val)
            continue
        if name == "HAL3_ReqLatency_us":
            hal3_latencies_ms.append(val / 1000.0)
            continue
        if name == "3A_Delta_Exp_us":
            three_a_exp_deltas_us.append(val)
            continue
        if name == "3A_Delta_Gain_x100":
            three_a_gain_deltas.append(val / 100.0)
            continue
        if name == "3A_Delta_Cct":
            three_a_cct_deltas.append(val)
            continue
        if name.startswith("DRQ_Wait_") and name.endswith("_us"):
            node = name[len("DRQ_Wait_"):-len("_us")]
            drq_wait_counters[node].append(val / 1000.0)
            continue
        if name.startswith("DRQ_Exec_") and name.endswith("_us"):
            node = name[len("DRQ_Exec_"):-len("_us")]
            drq_exec_counters[node].append(val / 1000.0)
            continue
        if name in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "MasterCam_Frame", "UMD_FrameOut"):
            if val > 0:
                rising_ts[name] = ts_us
                pulse_starts[name].append((ts_us, val))
            elif val == 0 and name in rising_ts:
                w_ms = (ts_us - rising_ts.pop(name)) / 1000.0
                if 0.0 <= w_ms < 100.0:
                    pulse_widths_ms[name].append(w_ms)

    # Reconstruct B/E slice durations per thread stack + S/F cross-thread async spans
    stacks = defaultdict(list)
    async_starts = {}
    slice_durs = defaultdict(list)
    for ts_us, tid, ph, name in slices_raw:
        if ph == "B":
            stacks[tid].append((name, ts_us))
        elif ph == "E" and stacks[tid]:
            sname, start_us = stacks[tid].pop()
            dur_ms = (ts_us - start_us) / 1000.0
            if 0.0 <= dur_ms < 500.0:
                slice_durs[sname].append(dur_ms)
        elif ph == "S":
            async_starts[(name, tid)] = ts_us
        elif ph == "F":
            start_us = async_starts.pop((name, tid), None)
            if start_us is not None:
                dur_ms = (ts_us - start_us) / 1000.0
                if 0.0 <= dur_ms < 500.0:
                    slice_durs[name].append(dur_ms)

    print("\n================ Perfetto Trace Quantitative Analysis ================")
    print(f"{'Track':<18} {'Frames':>6} {'FPS':>6} {'GapAvg':>8} {'GapP95':>8} {'GapMax':>8} {'PulseAvg':>9} {'PulseMax':>9}")
    print("-" * 82)

    all_pass = True
    counts = {}

    for track in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "MasterCam_Frame", "UMD_FrameOut"):
        pts = pulse_starts[track]
        n = len(pts)
        counts[track] = n
        if n < 2:
            print(f"{track:<18} {n:>6}  (insufficient samples)")
            all_pass = False
            continue
        span_s = (pts[-1][0] - pts[0][0]) / 1e6
        fps = (n - 1) / span_s if span_s > 0 else 0.0
        gaps = sorted((pts[i][0] - pts[i - 1][0]) / 1000.0 for i in range(1, n))
        widths = sorted(pulse_widths_ms[track]) if pulse_widths_ms[track] else [0.0]

        g_avg = sum(gaps) / len(gaps)
        g_p95 = percentile(gaps, 0.95)
        g_max = gaps[-1]
        w_avg = sum(widths) / len(widths)
        w_max = widths[-1]

        print(f"{track:<18} {n:>6} {fps:>6.1f} {g_avg:>7.2f}ms {g_p95:>7.2f}ms {g_max:>7.2f}ms {w_avg:>8.3f}ms {w_max:>8.3f}ms")

        # SLA checks
        if fps < target_fps * 0.96:
            print(f"  [SLA FAIL] {track} FPS {fps:.1f} < {target_fps * 0.96:.1f}")
            all_pass = False
        if percentile(widths, 0.95) > 0.5:
            print(f"  [SLA FAIL] {track} P95 pulse width {percentile(widths, 0.95):.3f}ms > 0.500ms (lock stall!)")
            all_pass = False
        if g_max > (1000.0 / target_fps) * 1.9:
            print(f"  [SLA WARN] {track} max inter-frame gap {g_max:.2f}ms indicates a dropped/delayed frame")

    if sync_deltas_ms:
        abs_d = sorted(abs(x) for x in sync_deltas_ms)
        avg_d = sum(sync_deltas_ms) / len(sync_deltas_ms)
        print("-" * 82)
        print(
            f"Hardware PTS Sync_Delta_us: samples={len(sync_deltas_ms)} | "
            f"signed_avg={avg_d:+.2f}ms | |dt| p50={percentile(abs_d, 0.5):.2f}ms | "
            f"|dt| p95={percentile(abs_d, 0.95):.2f}ms | |dt| max={abs_d[-1]:.2f}ms"
        )
        if percentile(abs_d, 0.95) > 10.0:
            print("  [SLA FAIL] |Sync_Delta| P95 > 10.0ms")
            all_pass = False

    if counts.get("CAM0_Wide_Frame", 0) > 0:
        ratio = counts.get("UMD_FrameOut", 0) / counts["CAM0_Wide_Frame"]
        print(f"UMD Delivery Ratio (UMD_FrameOut / CAM0_Wide_Frame): {ratio * 100:.1f}%")
        if ratio < 0.97:
            print("  [SLA FAIL] UMD delivery ratio < 97%")
            all_pass = False

    if inflight_depths:
        print(f"CamX InFlight_Req_Depth: min={min(inflight_depths)} max={max(inflight_depths)} avg={sum(inflight_depths)/len(inflight_depths):.2f}")

    # CamX Async Request/Result & LibArgus/Composer Sub-Stage Breakdown
    camx_slices = [
        "FrameSync::Evaluate",
        "CHI::ProcessRequest",
        "CHI::ProcessResult",
        "CamPipeline::Dispatch",
        "Argus::ReadMetadata",
        "Argus::VicDetileToRing",
        "Argus::SyncForCpu",
        "Preview::EncodeJpegOnDemand",
        "Composer::Nv12Downscale",
        "Composer::CvtColor",
        "Composer::Resize",
        "Composer::JpegEncode",
        "SAT::OnlineSpatialAlign",
        "SAT::RenderZoomJpeg",
        "SAT::AntiGhostBlend",
        "SceneAnalyzer::Evaluate",
        "Glare::RemoveRoi",
    ]
    found_any = any(slice_durs.get(k) for k in camx_slices)
    if found_any:
        print("-" * 82)
        print(f"{'CamX Async Slice':<28} {'Count':>6} {'Avg(ms)':>9} {'P95(ms)':>9} {'Max(ms)':>9}")
        for k in camx_slices:
            vals = sorted(slice_durs.get(k, []))
            if not vals:
                continue
            avg_v = sum(vals) / len(vals)
            p95_v = percentile(vals, 0.95)
            max_v = vals[-1]
            print(f"{k:<28} {len(vals):>6} {avg_v:>8.3f}ms {p95_v:>8.3f}ms {max_v:>8.3f}ms")
            if k in ("FrameSync::Evaluate", "CHI::ProcessRequest", "CHI::ProcessResult") and p95_v > 0.500:
                print(f"  [SLA FAIL] {k} P95 {p95_v:.3f}ms > 0.500ms (must be instant non-blocking!)")
                all_pass = False

    # CamX DRQ & HAL3 Per-Node Dependency Wait vs Exec Breakdown
    all_drq_nodes = sorted(set(drq_wait_counters.keys()) | set(drq_exec_counters.keys()))
    if all_drq_nodes or hal3_latencies_ms:
        print("-" * 82)
        print(f"{'DRQ Node':<18} {'Samples':>7} {'WaitAvg':>8} {'WaitP95':>8} {'ExecAvg':>8} {'ExecP95':>8} {'ExecMax':>8}")
        for node in all_drq_nodes:
            ws = sorted(drq_wait_counters.get(node, [0.0]))
            es = sorted(drq_exec_counters.get(node, [0.0]))
            print(
                f"{node:<18} {len(es):>7} "
                f"{sum(ws)/len(ws):>7.3f}ms {percentile(ws, 0.95):>7.3f}ms "
                f"{sum(es)/len(es):>7.3f}ms {percentile(es, 0.95):>7.3f}ms {es[-1]:>7.3f}ms"
            )
        if hal3_latencies_ms:
            hl = sorted(hal3_latencies_ms)
            print(
                f"HAL3 Pipeline Latency: samples={len(hl)} | avg={sum(hl)/len(hl):.3f}ms | "
                f"p95={percentile(hl, 0.95):.3f}ms | max={hl[-1]:.3f}ms"
            )
        if three_a_exp_deltas_us:
            abs_e = sorted(abs(x) for x in three_a_exp_deltas_us)
            abs_g = sorted(abs(x) for x in three_a_gain_deltas) if three_a_gain_deltas else [0.0]
            print(
                f"Dual-Cam 3A Sync Delta: samples={len(abs_e)} | "
                f"|exp_dt| p50={percentile(abs_e, 0.5):.0f}us p95={percentile(abs_e, 0.95):.0f}us | "
                f"|gain_dt| p95={percentile(abs_g, 0.95):.2f}x"
            )

    print("======================================================================")
    print(f"OVERALL SLA RESULT: {'PASS' if all_pass else 'FAIL'}")
    return all_pass


def main():
    parser = argparse.ArgumentParser(description="Automated Perfetto Trace Capture & SLA Test")
    parser.add_argument("--capture", type=int, default=0, help="Capture N seconds via cam_diag.sh before analyzing")
    parser.add_argument("--file", type=str, default="", help="Existing .pftrace or .json file to analyze")
    parser.add_argument("--target-fps", type=float, default=60.0, help="Expected FPS for SLA checks")
    args = parser.parse_args()

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    diag_sh = os.path.join(root_dir, "scripts", "cam_diag.sh")
    trace_dir = os.path.join(root_dir, "logs", "trace")
    target_file = args.file

    cpu_samples = {}
    if args.capture > 0:
        use_systrace = os.access("/sys/kernel/tracing/trace_marker", os.W_OK)
        subcmd = "systrace" if use_systrace else "trace"
        print(f"[test_trace_perf] Capturing {args.capture}s via `cam_diag.sh {subcmd}` (pure NV12 60fps)...")
        proc = subprocess.Popen(
            [diag_sh, subcmd, str(args.capture), "0x3FFE"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        cpu_samples = sample_cpu_usage(args.capture + 1.0)
        out, _ = proc.communicate(timeout=args.capture + 30)
        if proc.returncode != 0:
            print(out)
            print("[test_trace_perf][ERROR] Capture failed.", file=sys.stderr)
            sys.exit(1)

        pattern = "cam_perfetto_*.pftrace" if use_systrace else "cam_trace_*.json"
        files = sorted(glob.glob(os.path.join(trace_dir, pattern)), key=os.path.getmtime)
        if not files:
            print("[test_trace_perf][ERROR] No trace file found after capture.", file=sys.stderr)
            sys.exit(1)
        target_file = files[-1]
        print(f"[test_trace_perf] Captured: {target_file} ({os.path.getsize(target_file) / 1024:.1f} KB)")

    if not target_file:
        files = sorted(
            glob.glob(os.path.join(trace_dir, "cam_perfetto_*.pftrace"))
            + glob.glob(os.path.join(trace_dir, "cam_trace_*.json")),
            key=os.path.getmtime,
        )
        if not files:
            print("No trace file found. Pass --capture 5 or --file <path>.", file=sys.stderr)
            sys.exit(2)
        target_file = files[-1]

    print(f"[test_trace_perf] Parsing: {target_file}")
    if target_file.endswith(".pftrace"):
        counters, slices_raw = parse_pftrace_atrace(target_file)
    else:
        counters, slices_raw = parse_json_atrace(target_file)

    print(f"[test_trace_perf] Extracted {len(counters)} counter events, {len(slices_raw)} B/E slice markers.")
    ok = analyze_counters(counters, slices_raw, target_fps=args.target_fps)

    if cpu_samples:
        print("\n=== Process CPU & RSS During Pure-NV12 60fps Capture ===")
        for proc_name, vals in sorted(cpu_samples.items()):
            avg_cpu = sum(v[0] for v in vals) / len(vals)
            max_cpu = max(v[0] for v in vals)
            avg_rss = sum(v[1] for v in vals) / len(vals)
            print(f"  {proc_name:<20} avg_CPU={avg_cpu:5.1f}%  max_CPU={max_cpu:5.1f}%  RSS={avg_rss:6.1f} MB")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
