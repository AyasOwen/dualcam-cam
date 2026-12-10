#!/usr/bin/env python3
"""
Tiered CamX/CHI LogMask & Perfetto Trace Verification Tool.

Purpose:
  Avoids enabling all verbose log & trace masks simultaneously (which floods disk I/O
  and causes 60fps frame drops). Instead, executes 4 isolated, low-overhead diagnostic
  tiers, triggers each tier's live HTTP workload during capture, slices the exact UMD
  log window and Perfetto .pftrace/.json output, checks for anomalies (drops, stalls,
  [ERR], AEB exposure mismatch, ROI latency spikes), and always restores
  `config/cam_override_settings.txt` cleanly.

Usage:
  python3 scripts/cam_tiered_verify.py --tier all --duration 4
  python3 scripts/cam_tiered_verify.py --tier t4 --duration 4
  python3 scripts/cam_tiered_verify.py --dry-run
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CFG_FILE = os.path.join(ROOT_DIR, "config", "cam_override_settings.txt")
UMD_LOG_DIR = os.path.join(ROOT_DIR, "logs", "umd")
TRACE_DIR = os.path.join(ROOT_DIR, "logs", "trace")
DIAG_SH = os.path.join(SCRIPT_DIR, "cam_diag.sh")

sys.path.insert(0, SCRIPT_DIR)
import test_trace_perf as perf  # noqa: E402


# ---------------------------------------------------------------------------
# Tier Definitions (Strict orthogonal isolation — NEVER turn all bits on!)
# ---------------------------------------------------------------------------
TIERS = {
    "t1": {
        "name": "Tier 1: Pipeline Baseline + HAL3 Per-Frame Summary",
        "umd_log_mask": "0x04001",      # STATUS | HAL3
        "umd_verbose_mask": "0x00000",  # ZERO verbose noise
        "hal3_every_n": 1,              # 1 concise summary line per frame (60 lines/s)
        "trace_mask": "0x01D4",         # FRAME_PIPE | SYNC | PIPELINE | DRQ | HAL3
        "expected_log_groups": ["HAL3"],
        "slices": [
            "FrameSync::Evaluate",
            "CHI::ProcessRequest",
            "CHI::ProcessResult",
            "CamPipeline::Dispatch",
        ],
        "workload": "baseline",
    },
    "t2": {
        "name": "Tier 2: SceneAnalyzer + Highlight AE + Tap-to-AE + 3A Slew Damping",
        "umd_log_mask": "0x1C003",      # STATUS | AE | HAL3 | 3A_SYNC | SCENE
        "umd_verbose_mask": "0x18000",  # ONLY 3A_SYNC | SCENE verbose
        "hal3_every_n": 60,
        "trace_mask": "0x0A14",         # FRAME_PIPE | SYNC | 3A | SCENE
        "expected_log_groups": ["SCENE", "3A_SYNC"],
        "slices": [
            "SceneAnalyzer::Evaluate",
            "LibArgusSource::SetAeRegion",
            "LibArgusSource::ResetAeRegion",
            "3ASyncMaster::Compute",
        ],
        "workload": "scene_ae",
    },
    "t3": {
        "name": "Tier 3: Sparse ROI Glare Removal + SAT Anti-Ghost & S-Curve Zoom",
        "umd_log_mask": "0x24011",      # STATUS | ZOOM | HAL3 | GLARE
        "umd_verbose_mask": "0x20010",  # ONLY GLARE | ZOOM verbose
        "hal3_every_n": 60,
        "trace_mask": "0x141C",         # FRAME_PIPE | HTTP_IO | SYNC | ZOOM | GLARE
        "expected_log_groups": ["GLARE", "ZOOM"],
        "slices": [
            "Glare::ClusterRois",
            "Glare::RemoveRoi",
            "SAT::RenderZoomJpeg",
            "SAT::AntiGhostBlend",
        ],
        "workload": "glare_zoom",
    },
    "t4": {
        "name": "Tier 4: Dual-Stream ZSL + AEB 3-Frame Mertens HDR",
        "umd_log_mask": "0x44001",      # STATUS | HAL3 | CAPTURE
        "umd_verbose_mask": "0x40000",  # ONLY CAPTURE verbose
        "hal3_every_n": 60,
        "trace_mask": "0x2014",         # FRAME_PIPE | SYNC | CAPTURE
        "expected_log_groups": ["CAPTURE"],
        "slices": [
            "Photo::ZslSelect",
            "Photo::AebMertens",
            "LibArgusSource::CaptureAebBurst",
            "Photo::ExecuteJob",
        ],
        "workload": "photo_hdr",
    },
}


def http_get(port: int, path: str, timeout: float = 5.0):
    url = f"http://127.0.0.1:{port}{path}"
    req = urllib.request.Request(url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def latest_file(pattern: str):
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    return files[-1] if files else ""


def apply_override_keys(cfg_path: str, updates: dict):
    with open(cfg_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    remaining = {k.lower(): (k, str(v)) for k, v in updates.items()}
    out_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out_lines.append(line)
            continue
        matched = False
        for low_k, (orig_k, val) in list(remaining.items()):
            pat = re.compile(rf"^(\s*{re.escape(orig_k)}\s*=\s*)([^;#\r\n]*)(.*)$", re.IGNORECASE)
            m = pat.match(line)
            if m:
                out_lines.append(f"{m.group(1)}{val}{m.group(3)}\n")
                del remaining[low_k]
                matched = True
                break
        if not matched:
            out_lines.append(line)

    for _, (orig_k, val) in remaining.items():
        out_lines.append(f"{orig_k}={val};\n")

    with open(cfg_path, "w", encoding="utf-8") as f:
        f.writelines(out_lines)


def run_tier_workload(kind: str, port: int, results: dict):
    """Run targeted HTTP requests mid-capture so verbose logs & traces exercise real paths."""
    time.sleep(0.6)
    try:
        if kind == "baseline":
            _, body = http_get(port, "/stats")
            results["stats"] = json.loads(body.decode("utf-8"))
        elif kind == "scene_ae":
            _, r1 = http_get(port, "/ae-roi?x=0.35&y=0.45&size=0.20&weight=1.0")
            results["tap_ae"] = json.loads(r1.decode("utf-8"))
            time.sleep(1.0)
            _, sc1 = http_get(port, "/scene")
            results["scene_mid"] = json.loads(sc1.decode("utf-8"))
            _, r2 = http_get(port, "/ae-roi?reset=1")
            results["reset_ae"] = json.loads(r2.decode("utf-8"))
            time.sleep(0.6)
            _, a3 = http_get(port, "/3a-sync")
            results["three_a"] = json.loads(a3.decode("utf-8"))
        elif kind == "glare_zoom":
            http_get(port, "/scene?glare=auto&overlay=0")
            http_get(port, "/zoom?ratio=1.80&smooth_ms=180&anti_ghost=1")
            time.sleep(0.35)
            _, snap1 = http_get(port, "/snapshot")
            _, snapz = http_get(port, "/snapshot/zoom")
            results["snap_bytes"] = len(snap1)
            results["zoom_snap_bytes"] = len(snapz)
            _, zj = http_get(port, "/zoom")
            results["zoom_180"] = json.loads(zj.decode("utf-8"))
            time.sleep(0.4)
            http_get(port, "/zoom?ratio=2.50")
            time.sleep(0.35)
            http_get(port, "/zoom?ratio=1.00")
        elif kind == "photo_hdr":
            _, cy = http_get(port, "/capture-yuv", timeout=5.0)
            results["capture_yuv"] = json.loads(cy.decode("utf-8"))
            time.sleep(0.3)
            _, pz = http_get(port, "/capture/photo?mode=zsl", timeout=5.0)
            results["zsl"] = json.loads(pz.decode("utf-8"))
            time.sleep(0.5)
            _, ph = http_get(port, "/capture/photo?mode=hdr", timeout=6.0)
            results["hdr"] = json.loads(ph.decode("utf-8"))
            time.sleep(0.5)
            _, st = http_get(port, "/stats")
            results["post_stats"] = json.loads(st.decode("utf-8"))
    except Exception as exc:
        results["workload_error"] = str(exc)


def summarize_trace(trace_path: str, tier_slices: list):
    if trace_path.endswith(".pftrace"):
        counters, slices_raw = perf.parse_pftrace_atrace(trace_path)
    else:
        counters, slices_raw = perf.parse_json_atrace(trace_path)

    pulse_starts = defaultdict(list)
    sync_deltas_ms = []
    glare_remove_us = []
    for ts_us, name, val in counters:
        if name in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "UMD_FrameOut") and val > 0:
            pulse_starts[name].append(ts_us)
        elif name == "Sync_Delta_us":
            sync_deltas_ms.append(abs(val) / 1000.0)
        elif name == "Glare_Remove_us":
            glare_remove_us.append(val)

    fps_map = {}
    for tr in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "UMD_FrameOut"):
        pts = pulse_starts[tr]
        if len(pts) >= 2:
            span = (pts[-1] - pts[0]) / 1e6
            fps_map[tr] = (len(pts) - 1) / span if span > 0 else 0.0
        else:
            fps_map[tr] = 0.0

    delivery = (
        len(pulse_starts["UMD_FrameOut"]) / len(pulse_starts["CAM0_Wide_Frame"]) * 100.0
        if pulse_starts["CAM0_Wide_Frame"]
        else 0.0
    )
    sync_deltas_ms.sort()
    sync_p95 = perf.percentile(sync_deltas_ms, 0.95) if sync_deltas_ms else 0.0

    stacks = defaultdict(list)
    slice_durs = defaultdict(list)
    for ts_us, tid, ph, name in slices_raw:
        if ph == "B":
            stacks[tid].append((name, ts_us))
        elif ph == "E" and stacks[tid]:
            sname, start_us = stacks[tid].pop()
            dur_ms = (ts_us - start_us) / 1000.0
            if 0.0 <= dur_ms < 2000.0:
                slice_durs[sname].append(dur_ms)

    slice_summary = {}
    for sname in tier_slices:
        vals = sorted(slice_durs.get(sname, []))
        if vals:
            slice_summary[sname] = {
                "count": len(vals),
                "avg_ms": sum(vals) / len(vals),
                "p95_ms": perf.percentile(vals, 0.95),
                "max_ms": vals[-1],
            }

    return {
        "fps": fps_map,
        "delivery_pct": delivery,
        "sync_p95_ms": sync_p95,
        "glare_remove_us": glare_remove_us,
        "slices": slice_summary,
    }


def analyze_umd_slice(lines: list, tier_id: str):
    errs = [l for l in lines if "[ERR]" in l]
    stalls = [l for l in lines if "STALL" in l or "stall" in l.lower()]
    overflows = [l for l in lines if "overflow=" in l and "overflow=0" not in l]
    highlights = []
    if tier_id == "t1":
        highlights = [l for l in lines if "[HAL3][INFO]" in l and "req#" in l][:3]
    elif tier_id == "t2":
        highlights = (
            [l for l in lines if "[SCENE][VERB]" in l][:2]
            + [l for l in lines if "[3A_SYNC][VERB]" in l][:2]
            + [l for l in lines if "Tap-to-AE" in l][:2]
        )
    elif tier_id == "t3":
        highlights = (
            [l for l in lines if "[GLARE][VERB]" in l][:3]
            + [l for l in lines if "[ZOOM]" in l][:3]
        )
    elif tier_id == "t4":
        highlights = (
            [l for l in lines if "StillStream AEB got[" in l][:4]
            + [l for l in lines if "AEB req[" in l][:4]
            + [l for l in lines if "[CAPTURE][INFO]" in l][:4]
        )

    # Automated AEB actual EV accuracy audit (verifies hardware applied requested EV steps)
    aeb_ev_err = []
    if tier_id == "t4":
        got_pat = re.compile(
            r"StillStream AEB got\[(\d+)\].*actual exp=([0-9.]+)ms gain=([0-9.]+)x isp=([0-9.]+)x \(target ev=([+-]?[0-9.]+)\)"
        )
        got_list = []
        for l in lines:
            m = got_pat.search(l)
            if m:
                et = float(m.group(2)) * float(m.group(3)) * float(m.group(4))
                got_list.append((int(m.group(1)), et, float(m.group(5))))
        base_et = next((et for _, et, ev in got_list if abs(ev) < 0.05), None)
        if base_et and base_et > 0:
            for idx, et, tgt_ev in got_list:
                actual_ev = math.log2(et / base_et)
                if abs(actual_ev - tgt_ev) > 0.25:
                    aeb_ev_err.append(f"AEB[{idx}] actual_ev={actual_ev:+.2f} vs target={tgt_ev:+.2f}")

    return {
        "total_lines": len(lines),
        "err_count": len(errs),
        "errs": errs[:5],
        "stall_count": len(stalls),
        "overflow_count": len(overflows),
        "aeb_ev_err": aeb_ev_err,
        "highlights": highlights,
    }


def run_single_tier(tier_id: str, duration: int, port: int, target_fps: float):
    spec = TIERS[tier_id]
    print(f"\n==================== {spec['name']} ====================")
    print(
        f"  Masks: umdLogMask={spec['umd_log_mask']} umdVerboseMask={spec['umd_verbose_mask']} "
        f"hal3EveryN={spec['hal3_every_n']} traceMask={spec['trace_mask']} ({duration}s)"
    )

    umd_log = latest_file(os.path.join(UMD_LOG_DIR, "cam_umd_*.log"))
    start_offset = os.path.getsize(umd_log) if umd_log and os.path.exists(umd_log) else 0

    # Apply this tier's UMD log & verbose masks (traceMask left 0 until cam_diag.sh enables it)
    apply_override_keys(
        CFG_FILE,
        {
            "traceMask": "0x0000",
            "umdLogMask": spec["umd_log_mask"],
            "umdVerboseMask": spec["umd_verbose_mask"],
            "hal3SummaryEveryN": spec["hal3_every_n"],
        },
    )
    http_get(port, "/reload-config")

    use_systrace = os.access("/sys/kernel/tracing/trace_marker", os.W_OK)
    subcmd = "systrace" if use_systrace else "trace"

    workload_res = {}
    wt = threading.Thread(
        target=run_tier_workload, args=(spec["workload"], port, workload_res), daemon=True
    )

    proc = subprocess.Popen(
        [DIAG_SH, subcmd, str(duration), spec["trace_mask"]],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    wt.start()
    cpu_samples = perf.sample_cpu_usage(duration + 0.8)
    diag_out, _ = proc.communicate(timeout=duration + 30)
    wt.join(timeout=8.0)

    if proc.returncode != 0:
        print(f"  [ANOMALY] cam_diag.sh failed:\n{diag_out}")
        return False

    pattern = "cam_perfetto_*.pftrace" if use_systrace else "cam_trace_*.json"
    trace_file = latest_file(os.path.join(TRACE_DIR, pattern))
    t_res = summarize_trace(trace_file, spec["slices"])

    # Read exact UMD log slice generated during this tier
    log_lines = []
    if umd_log and os.path.exists(umd_log):
        with open(umd_log, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(start_offset)
            log_lines = [ln.rstrip("\n") for ln in f.readlines() if ln.strip()]
    l_res = analyze_umd_slice(log_lines, tier_id)

    fps = t_res["fps"]
    anomalies = []
    # Note: Tier 4 executes a 3-frame AEB burst (~50ms pause on CAM0 preview while StillStream captures),
    # so allow a slightly softer min FPS (56.0) on T4 while still enforcing 58.0+ on T1-T3.
    min_fps = target_fps * (0.93 if tier_id == "t4" else 0.96)
    for tr in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "UMD_FrameOut"):
        if fps[tr] < min_fps:
            anomalies.append(f"{tr} FPS={fps[tr]:.1f} < {min_fps:.1f}")
    if t_res["delivery_pct"] < (95.0 if tier_id == "t4" else 98.0):
        anomalies.append(f"UMD delivery={t_res['delivery_pct']:.1f}%")
    if t_res["sync_p95_ms"] > 8.5:
        anomalies.append(f"Sync_Delta p95={t_res['sync_p95_ms']:.2f}ms")
    if l_res["err_count"] > 0:
        anomalies.append(f"UMD [ERR] count={l_res['err_count']}")
    if l_res["stall_count"] > 0:
        anomalies.append(f"DRQ stalls={l_res['stall_count']}")
    if l_res["aeb_ev_err"]:
        anomalies.extend(l_res["aeb_ev_err"])
    if "workload_error" in workload_res:
        anomalies.append(f"Workload HTTP error: {workload_res['workload_error']}")
    if tier_id == "t3" and t_res["glare_remove_us"]:
        max_glare_ms = max(t_res["glare_remove_us"]) / 1000.0
        if max_glare_ms > 2.5:
            anomalies.append(f"Glare::RemoveRoi max={max_glare_ms:.2f}ms > 2.5ms")
    if tier_id == "t4":
        cy = workload_res.get("capture_yuv", {})
        wnv = cy.get("wideNv12", "")
        tnv = cy.get("teleNv12", "")
        if not wnv or not os.path.exists(wnv) or os.path.getsize(wnv) < 1280 * 720 * 3 // 2:
            anomalies.append(f"Native Wide NV12 missing/undersized: {wnv}")
        if not tnv or not os.path.exists(tnv) or os.path.getsize(tnv) < 1280 * 720 * 3 // 2:
            anomalies.append(f"Native Tele NV12 missing/undersized: {tnv}")
        for key in ("zsl", "hdr"):
            info = workload_res.get(key, {})
            if info.get("width", 0) < 1280 or info.get("height", 0) < 720:
                anomalies.append(f"Photo {key} not native res: {info.get('width')}x{info.get('height')}")

    app_cpu = cpu_samples.get("camera_preview_app", [])
    avg_cpu = sum(x[0] for x in app_cpu) / len(app_cpu) if app_cpu else 0.0
    avg_rss = sum(x[1] for x in app_cpu) / len(app_cpu) if app_cpu else 0.0

    print(
        f"  FPS: CAM0={fps['CAM0_Wide_Frame']:.1f} CAM1={fps['CAM1_Tele_Frame']:.1f} "
        f"UMD={fps['UMD_FrameOut']:.1f} (delivery={t_res['delivery_pct']:.1f}%) | "
        f"Sync_p95={t_res['sync_p95_ms']:.2f}ms | CPU={avg_cpu:.1f}% RSS={avg_rss:.1f}MB"
    )
    print(
        f"  UMD Log: {l_res['total_lines']} lines ({l_res['total_lines']/max(1,duration):.1f}/s) | "
        f"ERR={l_res['err_count']} Stalls={l_res['stall_count']}"
    )
    if t_res["slices"]:
        for sname, sd in t_res["slices"].items():
            print(
                f"    Slice {sname:<32} n={sd['count']:>3} "
                f"avg={sd['avg_ms']:.3f}ms p95={sd['p95_ms']:.3f}ms max={sd['max_ms']:.3f}ms"
            )
    if t_res["glare_remove_us"]:
        g_avg = sum(t_res["glare_remove_us"]) / len(t_res["glare_remove_us"])
        print(f"    Counter Glare_Remove_us: n={len(t_res['glare_remove_us'])} avg={g_avg:.0f}us max={max(t_res['glare_remove_us'])}us")
    if l_res["highlights"]:
        print("  Sample Diagnostic Log Lines:")
        for hl in l_res["highlights"]:
            print(f"    {hl}")
    if l_res["errs"]:
        print("  Errors Captured:")
        for er in l_res["errs"]:
            print(f"    ! {er}")

    passed = len(anomalies) == 0
    print(f"  TIER RESULT: {'PASS' if passed else 'ANOMALY DETECTED -> ' + '; '.join(anomalies)}")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Tiered CamX/CHI LogMask & Perfetto Trace Verifier")
    parser.add_argument("--tier", default="all", choices=["all", "t1", "t2", "t3", "t4"],
                        help="Tier to run (default: all)")
    parser.add_argument("--duration", type=int, default=4, help="Capture seconds per tier (default: 4)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port (default: 8080)")
    parser.add_argument("--target-fps", type=float, default=60.0, help="Expected FPS (default: 60.0)")
    parser.add_argument("--dry-run", action="store_true", help="Print tier matrix without modifying config")
    args = parser.parse_args()

    selected = ["t1", "t2", "t3", "t4"] if args.tier == "all" else [args.tier]
    if args.dry_run:
        print("=== Tiered Verification Plan (dry-run) ===")
        for tid in selected:
            s = TIERS[tid]
            print(
                f"  [{tid}] {s['name']}\n"
                f"       umdLogMask={s['umd_log_mask']} umdVerboseMask={s['umd_verbose_mask']} "
                f"hal3EveryN={s['hal3_every_n']} traceMask={s['trace_mask']}"
            )
        return 0

    # Verify app is reachable upfront
    try:
        http_get(args.port, "/stats", timeout=2.0)
    except Exception as exc:
        print(f"[ERROR] camera_preview_app not reachable on 127.0.0.1:{args.port}: {exc}", file=sys.stderr)
        return 2

    backup_fd, backup_path = tempfile.mkstemp(prefix="cam_override_bak_")
    os.close(backup_fd)
    shutil.copy2(CFG_FILE, backup_path)

    all_ok = True
    try:
        for tid in selected:
            ok = run_single_tier(tid, args.duration, args.port, args.target_fps)
            all_ok = all_ok and ok
            time.sleep(0.5)
    finally:
        # Always restore original config & hot-reload so verbose/trace masks never stay on
        shutil.copy2(backup_path, CFG_FILE)
        os.remove(backup_path)
        try:
            http_get(args.port, "/reload-config", timeout=2.0)
        except Exception:
            pass

    print("\n======================================================================")
    print(f"OVERALL TIERED VERIFICATION RESULT: {'PASS (0 ANOMALIES)' if all_ok else 'ANOMALIES FOUND'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
