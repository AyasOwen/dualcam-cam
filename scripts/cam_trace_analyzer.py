#!/usr/bin/env python3
"""Deep Zero-Dependency Perfetto (.pftrace / .json) Camera Trace Analyzer.

Bridges Google's Perfetto trace-analysis methodology (Chain-of-Evidence, thread-state
Running/Runnable/D-state breakdown, waker->wakee causality, anomaly window slicing)
with Jetson Orin Nano CamX/CHI invariants (60fps needle pulses, Core 2/3 affinity,
DRQ/Fence slices, PowerTransition_Active, UMD_FrameDrop, Argus/VI kernel threads).

Supports:
  - Native .pftrace binary protobuf (ftrace/print + CompactSched sched_switch &
    sched_waking + cpu_idle + process_tree) with zero external dependencies (~1s, <35MB RAM)
  - Chrome Trace .json fallback (atrace slices & counters)
  - Optional PerfettoSQL passthrough via `trace_processor_shell` when installed (`--sql`)

Usage:
  python3 scripts/cam_trace_analyzer.py --file logs/trace/cam_perfetto_*.pftrace
  python3 scripts/cam_trace_analyzer.py --latest --anomalies 5
  python3 scripts/cam_trace_analyzer.py --latest --window 1200:1350 --thread CHI_PowerCtrl
  python3 scripts/cam_trace_analyzer.py --latest --compare logs/trace/prev.pftrace
  python3 scripts/cam_trace_analyzer.py --latest --json
"""

import argparse
import bisect
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
TRACE_DIR = ROOT_DIR / "logs" / "trace"
UMD_LOG_DIR = ROOT_DIR / "logs" / "umd"
KMD_LOG_DIR = ROOT_DIR / "logs" / "kmd"

# New format:  2026-12-16 16:05:12.345 [B:2575072.198] [T:29825] [UMD][SYNC][WARN] file.cpp:705(Func) - msg
# Legacy fmt:  2026-12-16 15:34:08.316 [UMD][STREAM][INFO] Open:351 - msg
UMD_LINE_RE = re.compile(
    r"^(?P<wall>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3})\s+"
    r"(?:\[B:(?P<boot>[0-9.]+)\]\s+)?"
    r"(?:\[T:(?P<tid>\d+)\]\s+)?"
    r"\[(?P<dom>[A-Z]+)\]\[(?P<grp>[A-Z0-9_]+)\]\[(?P<lvl>[A-Z]+)\]\s+"
    r"(?P<loc>[^\s]+)\s+-\s+(?P<msg>.*)$"
)
# dmesg -T format: [Tue Dec 16 15:34:08 2026] [KMD]...
KMD_LINE_RE = re.compile(r"^\[(?P<wall>[A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\d{4})\]\s+(?P<msg>.*)$")

# Camera, Argus, and Tegra VI/CSI thread name patterns of interest
CAM_THREAD_RE = re.compile(
    r"(CAM[01]|CHI_|DRQ_|HTTP_|camera_preview|nvargus|CaptureSchedule|IspHw|"
    r"SCF Execution|PS handle|EglStrm|capture-control|vi-output|nvcsi|nvmap|"
    r"kworker.*vi|irq/.*host1x|irq/.*nvhost|irq/.*isp|irq/.*vi)",
    re.IGNORECASE,
)

# Expected Jetson Orin Nano 6-core affinity rules
SENSOR_CORE_RULES = {
    "CAM0_Wide_KMD": {2},
    "CAM1_Tele_KMD": {3},
}
WORKER_FORBIDDEN_CORES = {2, 3}
WORKER_PREFIXES = (
    "CHI_", "DRQ_", "HTTP_", "camera_preview",
)

FRAME_TRACKS = [
    "CAM0_Wide_Frame",
    "CAM1_Tele_Frame",
    "MasterCam_Frame",
    "UMD_FrameOut",
    "LocalPreview_Frame",
]

# CamX DRQ 3.0 multi-stage Seq span patterns (semicolon-delimited for Android atrace S|pid|name|cookie safety):
#   DRQ::Exec[AeSync::Seq1;req=42;blocker=SyncFrame_Fence]
#   DRQ::SchedDelay[AeSync::Seq2;req=42;blocker=AeSync::Seq1]
#   DRQ::WaitDep[StreamDispatch::Seq1;req=42;blocker=SceneAnalysis::Seq1]
# Plus backward-compatible legacy DRQ::Exec[Node] / DRQ_WaitDep::Node patterns.
DRQ_SPAN_RE = re.compile(
    r"^DRQ::(?P<phase>Exec|SchedDelay|WaitDep)\[(?P<body>[^\]]+)\]$"
)
DRQ_LEGACY_WAIT_RE = re.compile(r"^DRQ_WaitDep::(?P<node>.+)$")


def parse_drq_span(name: str):
    """Parse DRQ::(Exec|SchedDelay|WaitDep)[Node::Seq;req=...;blocker=...] metadata."""
    m = DRQ_SPAN_RE.match(name)
    if m:
        phase = m.group("phase")
        parts = re.split(r"[;|]", m.group("body"))
        node_seq = parts[0].strip()
        if "::" not in node_seq:
            node_seq = f"{node_seq}::Seq1"
        req_id = None
        blocker = "NONE"
        for p in parts[1:]:
            if p.startswith("req="):
                try:
                    req_id = int(p[4:])
                except ValueError:
                    pass
            elif p.startswith("blocker="):
                blocker = p[8:].strip() or "NONE"
        return {"phase": phase, "node_seq": node_seq, "req_id": req_id, "blocker": blocker}
    m_leg = DRQ_LEGACY_WAIT_RE.match(name)
    if m_leg:
        node = m_leg.group("node").strip()
        node_seq = node if "::" in node else f"{node}::Seq1"
        return {"phase": "WaitDep", "node_seq": node_seq, "req_id": None, "blocker": "UNKNOWN"}
    return None


def analyze_drq_seq_slices(rel_slices: list) -> dict:
    """Aggregate CamX DRQ Node::Seq Exec, SchedDelay, WaitDep blockers, and blocker chains."""
    exec_durs = defaultdict(list)
    exec_blockers = defaultdict(lambda: defaultdict(int))
    sched_durs = defaultdict(list)
    wait_durs = defaultdict(list)         # (node_seq, blocker) -> [ms]
    node_wait_by_blocker = defaultdict(lambda: defaultdict(list))  # node_seq -> blocker -> [ms]

    for _st, _en, d_us, _k, nm in rel_slices:
        info = parse_drq_span(nm)
        if not info:
            continue
        d_ms = d_us / 1000.0
        phase = info["phase"]
        ns = info["node_seq"]
        blk = info["blocker"]
        if phase == "Exec":
            exec_durs[ns].append(d_ms)
            if blk and blk != "NONE":
                exec_blockers[ns][blk] += 1
        elif phase == "SchedDelay":
            sched_durs[ns].append(d_ms)
        elif phase == "WaitDep":
            wait_durs[(ns, blk)].append(d_ms)
            node_wait_by_blocker[ns][blk].append(d_ms)

    exec_top = []
    for ns, durs in exec_durs.items():
        top_blk = "NONE"
        if exec_blockers[ns]:
            top_blk = max(exec_blockers[ns].items(), key=lambda kv: kv[1])[0]
        exec_top.append({
            "node_seq": ns,
            "count": len(durs),
            "avg_ms": round(sum(durs) / len(durs), 3),
            "p95_ms": round(percentile(durs, 0.95), 3),
            "max_ms": round(max(durs), 3),
            "total_ms": round(sum(durs), 3),
            "top_blocker": top_blk,
        })
    exec_top.sort(key=lambda x: (-x["max_ms"], -x["total_ms"], x["node_seq"]))

    sched_summary = []
    for ns, durs in sched_durs.items():
        sched_summary.append({
            "node_seq": ns,
            "count": len(durs),
            "avg_ms": round(sum(durs) / len(durs), 3),
            "p95_ms": round(percentile(durs, 0.95), 3),
            "max_ms": round(max(durs), 3),
        })
    sched_summary.sort(key=lambda x: (-x["max_ms"], -x["avg_ms"], x["node_seq"]))

    wait_summary = []
    dominant_blocker = {}  # node_seq -> (blocker, max_ms)
    for (ns, blk), durs in wait_durs.items():
        mx = max(durs)
        wait_summary.append({
            "node_seq": ns,
            "blocker": blk,
            "count": len(durs),
            "avg_ms": round(sum(durs) / len(durs), 3),
            "p95_ms": round(percentile(durs, 0.95), 3),
            "max_ms": round(mx, 3),
            "total_ms": round(sum(durs), 3),
        })
        prev = dominant_blocker.get(ns)
        if prev is None or mx > prev[1]:
            dominant_blocker[ns] = (blk, mx)
    wait_summary.sort(key=lambda x: (-x["max_ms"], -x["total_ms"], x["node_seq"]))

    # Also fold Exec top_blocker as fallback edge when WaitDep was 0 (e.g. Seq2 <- Seq1)
    for item in exec_top:
        ns = item["node_seq"]
        blk = item["top_blocker"]
        if ns not in dominant_blocker and blk and blk != "NONE":
            dominant_blocker[ns] = (blk, 0.0)

    # Reconstruct multi-hop blocker chains (starting from highest-wait sinks)
    blocker_chains = []
    seen_chains = set()
    for w in wait_summary[:10]:
        start_ns = w["node_seq"]
        chain = [start_ns]
        visited = {start_ns}
        cur = w["blocker"]
        while cur and cur != "NONE" and cur != "UNKNOWN":
            # Split compound initial blockers ("A+B") on first hop only
            first_hop = cur.split("+", 1)[0]
            chain.append(first_hop)
            if first_hop in visited:
                break
            visited.add(first_hop)
            nxt = dominant_blocker.get(first_hop)
            cur = nxt[0] if nxt else ""
        chain_str = " <- ".join(chain)
        if chain_str in seen_chains:
            continue
        seen_chains.add(chain_str)
        blocker_chains.append({
            "node_seq": start_ns,
            "blocker": w["blocker"],
            "wait_max_ms": w["max_ms"],
            "wait_avg_ms": w["avg_ms"],
            "hops": len(chain) - 1,
            "chain": chain_str,
        })

    return {
        "exec_top": exec_top,
        "sched_delay": sched_summary,
        "wait_dep_blockers": wait_summary,
        "blocker_chains": blocker_chains,
    }

# Linux task prev_state bitmask decoding
def decode_prev_state(state: int) -> str:
    low = state & 0xFF
    if low == 0:
        return "R"   # Preempted -> still Runnable!
    if low & 0x02:
        return "D"   # Uninterruptible sleep (kernel/HW/I/O/mutex wait)
    if low & 0x80:
        return "I"   # Kernel idle thread
    if low & 0x01:
        return "S"   # Interruptible sleep
    if low & 0x10 or low & 0x20:
        return "X"   # Dead/Exit
    return "S"


# ---------------------------------------------------------------------------
# Fast Zero-Dependency Perfetto Protobuf Wire Decoder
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
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, 0, val, 0
        elif wire_type == 1:
            yield field_num, 1, pos, pos + 8
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            yield field_num, 2, pos, pos + length
            pos += length
        elif wire_type == 5:
            yield field_num, 5, pos, pos + 4
            pos += 4
        else:
            break


def _decode_packed_varints(buf: bytes, start: int, end: int):
    out = []
    pos = start
    while pos < end:
        v, pos = _read_varint(buf, pos)
        out.append(v)
    return out


def percentile(vals, p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return float(s[idx])


def parse_pftrace(path: str):
    """Parse ftrace/print (counters & slices) + CompactSched (sched_switch & sched_waking)."""
    with open(path, "rb") as f:
        data = f.read()

    counters = []           # (ts_us, name, val)
    slices_raw = []         # (ts_us, key, ph, name)
    switches_by_cpu = defaultdict(list)  # cpu -> [(ts_ns, prev_state, next_pid, next_comm)]
    wakings_by_cpu = defaultdict(list)   # cpu -> [(ts_ns, wakee_pid, target_cpu, wakee_comm)]
    tid_names = {}          # tid -> name
    clock_offset_us = None  # realtime_us - boottime_us (from ClockSnapshot pf=6)

    for fnum, wt, s, e in _iter_fields(data, 0, len(data)):
        if fnum != 1 or wt != 2:
            continue
        for pf, pwt, ps, pe in _iter_fields(data, s, e):
            if pf == 6 and pwt == 2 and clock_offset_us is None:
                # TracePacket.clock_snapshot: clock_id 1=REALTIME, 6=BOOTTIME
                rt_ns = bt_ns = None
                for cf, cwt, cs, ce in _iter_fields(data, ps, pe):
                    if cf == 1 and cwt == 2:
                        cid = ts_v = 0
                        for kf, kwt, ks, ke in _iter_fields(data, cs, ce):
                            if kf == 1 and kwt == 0:
                                cid = ks
                            elif kf == 2 and kwt == 0:
                                ts_v = ks
                        if cid == 1:
                            rt_ns = ts_v
                        elif cid == 6:
                            bt_ns = ts_v
                if rt_ns is not None and bt_ns is not None:
                    clock_offset_us = (rt_ns - bt_ns) / 1000.0
            elif pf == 1 and pwt == 2:
                # FtraceEventBundle
                cpu = 0
                for bf, bwt, bs, be in _iter_fields(data, ps, pe):
                    if bf == 1 and bwt == 0:
                        cpu = bs
                    elif bf == 2 and bwt == 2:
                        # FtraceEvent (atrace print)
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
                        if ts_ns is not None and print_buf:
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
                    elif bf == 4 and bwt == 2:
                        # CompactSched
                        intern = []
                        sw_ts = sw_st = sw_pid = sw_ci = None
                        wk_ts = wk_pid = wk_cpu = wk_ci = None
                        for cf, cwt, cs, ce in _iter_fields(data, bs, be):
                            if cf == 5 and cwt == 2:
                                intern.append(data[cs:ce].decode("utf-8", errors="ignore"))
                            elif cf == 1 and cwt == 2:
                                sw_ts = _decode_packed_varints(data, cs, ce)
                            elif cf == 2 and cwt == 2:
                                sw_st = _decode_packed_varints(data, cs, ce)
                            elif cf == 3 and cwt == 2:
                                sw_pid = _decode_packed_varints(data, cs, ce)
                            elif cf == 6 and cwt == 2:
                                sw_ci = _decode_packed_varints(data, cs, ce)
                            elif cf == 7 and cwt == 2:
                                wk_ts = _decode_packed_varints(data, cs, ce)
                            elif cf == 8 and cwt == 2:
                                wk_pid = _decode_packed_varints(data, cs, ce)
                            elif cf == 9 and cwt == 2:
                                wk_cpu = _decode_packed_varints(data, cs, ce)
                            elif cf == 11 and cwt == 2:
                                wk_ci = _decode_packed_varints(data, cs, ce)
                        if sw_ts and sw_st and sw_pid and sw_ci:
                            n = min(len(sw_ts), len(sw_st), len(sw_pid), len(sw_ci))
                            acc = 0
                            sw_list = switches_by_cpu[cpu]
                            ilen = len(intern)
                            for i in range(n):
                                acc += sw_ts[i]
                                pid_i = sw_pid[i]
                                ci = sw_ci[i]
                                comm = intern[ci] if ci < ilen else f"tid_{pid_i}"
                                if pid_i > 0 and comm:
                                    tid_names[pid_i] = comm
                                sw_list.append((acc, sw_st[i], pid_i, comm))
                        if wk_ts and wk_pid and wk_cpu and wk_ci:
                            n = min(len(wk_ts), len(wk_pid), len(wk_cpu), len(wk_ci))
                            acc = 0
                            wk_list = wakings_by_cpu[cpu]
                            ilen = len(intern)
                            for i in range(n):
                                acc += wk_ts[i]
                                pid_i = wk_pid[i]
                                ci = wk_ci[i]
                                comm = intern[ci] if ci < ilen else f"tid_{pid_i}"
                                if pid_i > 0 and comm:
                                    tid_names[pid_i] = comm
                                wk_list.append((acc, pid_i, wk_cpu[i], comm))

    return {
        "format": "pftrace",
        "counters": counters,
        "slices_raw": slices_raw,
        "switches_by_cpu": switches_by_cpu,
        "wakings_by_cpu": wakings_by_cpu,
        "tid_names": tid_names,
        "clock_offset_us": clock_offset_us,
    }


def parse_json_trace(path: str):
    """Parse fallback Chrome JSON trace (X, B/E, b/e slices + C counters; no kernel sched_switch)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = json.load(f)
    events = raw.get("traceEvents", raw) if isinstance(raw, dict) else raw
    counters = []
    slices = []
    slices_raw = []
    tid_names = {}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ph = ev.get("ph")
        ts = float(ev.get("ts", 0.0))
        name = ev.get("name", "")
        tid = ev.get("tid", 0)
        if ph == "M" and name == "thread_name":
            tname = (ev.get("args") or {}).get("name", "")
            if tname:
                tid_names[tid] = tname
        elif ph == "C":
            args = ev.get("args") or {}
            if args:
                val = next(iter(args.values()))
                try:
                    counters.append((ts, name, int(val)))
                except (ValueError, TypeError):
                    pass
        elif ph == "X":
            dur = float(ev.get("dur", 0.0))
            slices.append((ts, ts + dur, dur, tid, name))
        elif ph == "B":
            slices_raw.append((ts, tid, "B", name))
        elif ph == "E":
            slices_raw.append((ts, tid, "E", name))
        elif ph == "b":
            slices_raw.append((ts, str(ev.get("id", tid)), "S", name))
        elif ph == "e":
            slices_raw.append((ts, str(ev.get("id", tid)), "F", name))
    return {
        "format": "json",
        "counters": counters,
        "slices_precomputed": slices,
        "slices_raw": slices_raw,
        "switches_by_cpu": {},
        "wakings_by_cpu": {},
        "tid_names": tid_names,
        "clock_offset_us": None,
    }


def _build_source_index():
    """Map source file basenames -> workspace-relative paths for instant code pointers."""
    idx = {}
    for sub in ("common", "driver", "umd", "apps"):
        base = ROOT_DIR / sub
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.suffix in (".cpp", ".hpp", ".h", ".c"):
                idx[p.name] = str(p.relative_to(ROOT_DIR))
    return idx


def _parse_wall_epoch_us(wall_str: str) -> float:
    dt = datetime.datetime.strptime(wall_str, "%Y-%m-%d %H:%M:%S.%f")
    return dt.timestamp() * 1e6


def _resolve_code_pointer(loc: str, src_index: dict) -> str:
    # New format: file.cpp:123(Func)  |  Legacy format: Func:123
    m = re.match(r"^([A-Za-z0-9_.-]+\.(?:cpp|hpp|h|c)):(\d+)", loc)
    if m:
        fname, line = m.group(1), m.group(2)
        rel = src_index.get(fname, fname)
        return f"{rel}:{line}"
    return loc


def find_matching_umd_log(trace_path: str, t0_wall_s: float = None, t1_wall_s: float = None) -> str:
    """Pick the UMD log whose time span best covers the trace (zero manual guessing)."""
    search_dirs = []
    env_umd = os.environ.get("CAM_UMD_LOG_DIR", "").strip()
    env_root = os.environ.get("CAM_APP_ROOT", "").strip()
    if env_umd:
        search_dirs.append(Path(env_umd))
    if env_root:
        search_dirs.append(Path(env_root) / "logs" / "umd")
    search_dirs.append(UMD_LOG_DIR)
    search_dirs.append(Path("/home/aa/Camera/logs/umd"))

    seen = set()
    logs = []
    for d in search_dirs:
        key = str(d)
        if key in seen:
            continue
        seen.add(key)
        logs.extend(glob.glob(str(d / "cam_umd_*.log")))
    logs = sorted(set(logs), key=os.path.getmtime, reverse=True)
    if not logs:
        return ""
    if t0_wall_s is not None and t1_wall_s is not None:
        for lp in logs:
            try:
                st = os.stat(lp)
                # Quick filename timestamp parse: cam_umd_YYYYMMDD_HHMMSS.log
                m = re.search(r"cam_umd_(\d{8}_\d{6})\.log$", lp)
                if m:
                    start_s = datetime.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S").timestamp()
                    end_s = st.st_mtime + 2.0
                    if start_s <= t1_wall_s + 2.0 and end_s >= t0_wall_s - 2.0:
                        return lp
            except Exception:
                continue
    # Fallback: closest mtime to trace file
    tr_mt = os.path.getmtime(trace_path)
    best = min(logs, key=lambda p: abs(os.path.getmtime(p) - tr_mt))
    if abs(os.path.getmtime(best) - tr_mt) < 3600.0:
        return best
    return ""


def load_correlated_logs(log_path: str,
                         kmd_path: str,
                         t0_us: float,
                         t1_us: float,
                         clock_offset_us,
                         src_index: dict):
    """Load ONLY log lines inside [trace_start - 500ms .. trace_end + 500ms] aligned to trace rel_us."""
    entries = []
    align_mode = "NONE"
    pad_us = 500000.0

    if log_path and os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                m = UMD_LINE_RE.match(ln.rstrip("\r\n"))
                if not m:
                    continue
                boot_s = m.group("boot")
                rel_us = None
                if boot_s is not None:
                    # Exact zero-drift CLOCK_BOOTTIME alignment!
                    abs_us = float(boot_s) * 1000.0
                    rel_us = abs_us - t0_us
                    align_mode = "BOOTTIME_EXACT"
                elif clock_offset_us is not None:
                    # Legacy log backward-compatible alignment via .pftrace ClockSnapshot
                    wall_us = _parse_wall_epoch_us(m.group("wall"))
                    abs_boot_us = wall_us - clock_offset_us
                    rel_us = abs_boot_us - t0_us
                    if align_mode == "NONE":
                        align_mode = "CLOCK_SNAPSHOT"
                if rel_us is None:
                    continue
                if rel_us < -pad_us or rel_us > (t1_us - t0_us) + pad_us:
                    continue
                tid = int(m.group("tid")) if m.group("tid") else 0
                loc = m.group("loc")
                entries.append({
                    "rel_us": rel_us,
                    "source": "UMD",
                    "group": m.group("grp"),
                    "level": m.group("lvl"),
                    "tid": tid,
                    "loc": loc,
                    "code_ptr": _resolve_code_pointer(loc, src_index),
                    "msg": m.group("msg"),
                })

    if kmd_path and os.path.exists(kmd_path) and clock_offset_us is not None:
        with open(kmd_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                m = KMD_LINE_RE.match(ln.rstrip("\r\n"))
                if not m:
                    continue
                try:
                    dt = datetime.datetime.strptime(m.group("wall"), "%a %b %d %H:%M:%S %Y")
                    rel_us = (dt.timestamp() * 1e6 - clock_offset_us) - t0_us
                except Exception:
                    continue
                if rel_us < -1500000.0 or rel_us > (t1_us - t0_us) + 1500000.0:
                    continue
                msg = m.group("msg")
                lvl = "ERR" if ("err" in msg.lower() or "fail" in msg.lower()) else (
                      "WARN" if ("warn" in msg.lower() or "drop" in msg.lower()) else "INFO")
                entries.append({
                    "rel_us": rel_us,
                    "source": "KMD",
                    "group": "KMD",
                    "level": lvl,
                    "tid": 0,
                    "loc": "nv_imx219.c",
                    "code_ptr": "driver/nv_imx219.c",
                    "msg": msg,
                })

    entries.sort(key=lambda x: x["rel_us"])
    return entries, align_mode


def build_slices(parsed: dict):
    """Pair B/E and S/F events into (start_us, end_us, dur_us, key, name), plus precomputed X."""
    out = list(parsed.get("slices_precomputed", []))
    raw = parsed.get("slices_raw") or []
    if not raw:
        return out
    slices_raw = sorted(raw, key=lambda x: x[0])
    stacks = defaultdict(list)
    async_open = {}
    for ts_us, key, ph, name in slices_raw:
        if ph == "B":
            stacks[key].append((ts_us, name))
        elif ph == "E":
            if stacks[key]:
                st, nm = stacks[key].pop()
                if ts_us >= st:
                    out.append((st, ts_us, ts_us - st, key, nm))
        elif ph == "S":
            async_open[(key, name)] = ts_us
        elif ph == "F":
            st = async_open.pop((key, name), None)
            if st is not None and ts_us >= st:
                out.append((st, ts_us, ts_us - st, key, name))
    return out


def analyze_sched(parsed: dict, t0_ns: int):
    """Reconstruct per-thread Running/Runnable/D-state/Sleeping intervals, CPU affinity & wakers."""
    switches_by_cpu = parsed["switches_by_cpu"]
    wakings_by_cpu = parsed["wakings_by_cpu"]
    if not switches_by_cpu:
        return None

    # Sort per-CPU switches & build timestamp index for instant waker lookup
    cpu_ts = {}
    cpu_sw = {}
    all_events = []  # (ts_ns, kind, cpu, a, b, c)  kind: 0=waking, 1=switch
    for cpu, lst in switches_by_cpu.items():
        lst.sort(key=lambda x: x[0])
        cpu_sw[cpu] = lst
        cpu_ts[cpu] = [x[0] for x in lst]
        for ts_ns, prev_st, next_pid, next_comm in lst:
            all_events.append((ts_ns, 1, cpu, prev_st, next_pid, next_comm))

    for cpu, lst in wakings_by_cpu.items():
        lst.sort(key=lambda x: x[0])
        sw_ts = cpu_ts.get(cpu, [])
        sw_ev = cpu_sw.get(cpu, [])
        for ts_ns, wakee_pid, tgt_cpu, wakee_comm in lst:
            # Find who was running on `cpu` at `ts_ns` -> that's the waker!
            idx = bisect.bisect_right(sw_ts, ts_ns) - 1
            waker_comm = sw_ev[idx][3] if idx >= 0 else "unknown"
            all_events.append((ts_ns, 0, cpu, wakee_pid, waker_comm, wakee_comm))

    all_events.sort(key=lambda x: (x[0], x[1]))

    # State machine per CPU (current running pid) and per TID (state, state_since_ns, last_waker)
    cpu_running = {}     # cpu -> (pid, comm, start_ns)
    tid_state = {}       # pid -> (state_char, since_ns, waker_comm)
    tid_comm = dict(parsed["tid_names"])

    # Per-TID accumulators (only store intervals for camera/Argus/VI threads or long stalls >2ms)
    stats = defaultdict(lambda: {
        "comm": "",
        "run_us": 0.0, "run_cnt": 0, "run_max_us": 0.0,
        "runnable_us": 0.0, "runnable_cnt": 0, "runnable_max_us": 0.0,
        "d_us": 0.0, "d_cnt": 0, "d_max_us": 0.0,
        "s_us": 0.0,
        "cpu_us": defaultdict(float),
        "top_wakers": defaultdict(int),
    })
    notable_stalls = []  # (start_us, end_us, dur_us, pid, comm, state, cpu, waker, preemptor)
    affinity_violations = []  # (comm, pid, bad_core_pct, bad_us, core_breakdown)

    def find_top_preemptor(c_id: int, win_s_ns: int, win_e_ns: int, victim_pid: int) -> str:
        sw_ts_list = cpu_ts.get(c_id, [])
        sw_ev_list = cpu_sw.get(c_id, [])
        if not sw_ts_list:
            return ""
        idx = max(0, bisect.bisect_right(sw_ts_list, win_s_ns) - 1)
        occ = defaultdict(float)
        n_sw = len(sw_ev_list)
        while idx < n_sw:
            cur_ts, _, cur_pid, cur_comm = sw_ev_list[idx]
            if cur_ts >= win_e_ns:
                break
            nxt_ts = sw_ev_list[idx + 1][0] if idx + 1 < n_sw else win_e_ns
            ov_s = max(cur_ts, win_s_ns)
            ov_e = min(nxt_ts, win_e_ns)
            if ov_e > ov_s and cur_pid > 0 and cur_pid != victim_pid:
                occ[f"{cur_comm}({cur_pid})"] += (ov_e - ov_s) / 1e6
            idx += 1
        if not occ:
            return ""
        top_nm, top_ms = max(occ.items(), key=lambda kv: kv[1])
        return f"{top_nm}:{top_ms:.2f}ms"

    for ts_ns, kind, cpu, a, b, c in all_events:
        if kind == 0:
            # sched_waking: wakee_pid=a, waker_comm=b, wakee_comm=c
            wakee_pid, waker_comm, wakee_comm = a, b, c
            if wakee_pid <= 0:
                continue
            if wakee_comm:
                tid_comm[wakee_pid] = wakee_comm
            prev = tid_state.get(wakee_pid)
            if prev is not None:
                p_st, p_since, _ = prev
                if ts_ns >= p_since:
                    dur_us = (ts_ns - p_since) / 1000.0
                    st = stats[wakee_pid]
                    st["comm"] = tid_comm.get(wakee_pid, wakee_comm)
                    if p_st == "D":
                        st["d_us"] += dur_us
                        st["d_cnt"] += 1
                        if dur_us > st["d_max_us"]:
                            st["d_max_us"] = dur_us
                        d_thresh = 10000.0 if "IspHw" in st["comm"] else 2000.0
                        if dur_us >= d_thresh and CAM_THREAD_RE.search(st["comm"]):
                            notable_stalls.append((
                                (p_since - t0_ns) / 1000.0,
                                (ts_ns - t0_ns) / 1000.0,
                                dur_us, wakee_pid, st["comm"], "D-state", cpu, waker_comm, ""
                            ))
                    elif p_st == "S":
                        st["s_us"] += dur_us
            tid_state[wakee_pid] = ("R", ts_ns, waker_comm)
            stats[wakee_pid]["top_wakers"][waker_comm] += 1
        else:
            # sched_switch on `cpu`: prev_state=a, next_pid=b, next_comm=c
            prev_st_raw, next_pid, next_comm = a, b, c
            # 1. Close previous running thread on this CPU
            cur = cpu_running.get(cpu)
            if cur is not None:
                prev_pid, prev_comm, run_start = cur
                if prev_pid > 0 and ts_ns >= run_start:
                    run_us = (ts_ns - run_start) / 1000.0
                    st = stats[prev_pid]
                    st["comm"] = tid_comm.get(prev_pid, prev_comm)
                    st["run_us"] += run_us
                    st["run_cnt"] += 1
                    if run_us > st["run_max_us"]:
                        st["run_max_us"] = run_us
                    st["cpu_us"][cpu] += run_us
                    new_st = decode_prev_state(prev_st_raw)
                    tid_state[prev_pid] = (new_st, ts_ns, "preempt" if new_st == "R" else "")

            # 2. Start next_pid running on this CPU
            if next_pid > 0:
                if next_comm:
                    tid_comm[next_pid] = next_comm
                prev = tid_state.get(next_pid)
                if prev is not None:
                    p_st, p_since, p_waker = prev
                    if ts_ns >= p_since:
                        dur_us = (ts_ns - p_since) / 1000.0
                        st = stats[next_pid]
                        st["comm"] = tid_comm.get(next_pid, next_comm)
                        if p_st == "R":
                            st["runnable_us"] += dur_us
                            st["runnable_cnt"] += 1
                            if dur_us > st["runnable_max_us"]:
                                st["runnable_max_us"] = dur_us
                            if dur_us >= 2000.0 and CAM_THREAD_RE.search(st["comm"]):
                                prem = find_top_preemptor(cpu, p_since, ts_ns, next_pid)
                                notable_stalls.append((
                                    (p_since - t0_ns) / 1000.0,
                                    (ts_ns - t0_ns) / 1000.0,
                                    dur_us, next_pid, st["comm"], "Runnable", cpu, p_waker, prem
                                ))
                        elif p_st == "D":
                            st["d_us"] += dur_us
                            st["d_cnt"] += 1
                            if dur_us > st["d_max_us"]:
                                st["d_max_us"] = dur_us
                            d_thresh = 10000.0 if "IspHw" in st["comm"] else 2000.0
                            if dur_us >= d_thresh and CAM_THREAD_RE.search(st["comm"]):
                                notable_stalls.append((
                                    (p_since - t0_ns) / 1000.0,
                                    (ts_ns - t0_ns) / 1000.0,
                                    dur_us, next_pid, st["comm"], "D-state", cpu, p_waker, ""
                                ))
                        elif p_st == "S":
                            st["s_us"] += dur_us
                tid_state[next_pid] = ("Running", ts_ns, "")
            cpu_running[cpu] = (next_pid, next_comm, ts_ns)

    # Check Orin Nano 6-core affinity invariants
    core_totals_us = defaultdict(float)
    core_occupants = defaultdict(lambda: defaultdict(float))
    for pid, st in stats.items():
        comm = st["comm"] or tid_comm.get(pid, f"tid_{pid}")
        st["comm"] = comm
        tot_run = st["run_us"]
        for c_id, u in st["cpu_us"].items():
            core_totals_us[c_id] += u
            core_occupants[c_id][comm] += u
        if tot_run < 500.0:
            continue
        if comm in SENSOR_CORE_RULES:
            allowed = SENSOR_CORE_RULES[comm]
            bad_us = sum(u for c_id, u in st["cpu_us"].items() if c_id not in allowed)
            if bad_us / tot_run > 0.05:
                affinity_violations.append((
                    comm, pid, 100.0 * bad_us / tot_run, bad_us / 1000.0,
                    dict(sorted(st["cpu_us"].items()))
                ))
        elif comm.startswith(WORKER_PREFIXES):
            bad_us = sum(u for c_id, u in st["cpu_us"].items() if c_id in WORKER_FORBIDDEN_CORES)
            if bad_us / tot_run > 0.05:
                affinity_violations.append((
                    comm, pid, 100.0 * bad_us / tot_run, bad_us / 1000.0,
                    dict(sorted(st["cpu_us"].items()))
                ))

    notable_stalls.sort(key=lambda x: -x[2])
    return {
        "thread_stats": stats,
        "notable_stalls": notable_stalls,
        "affinity_violations": affinity_violations,
        "core_totals_us": dict(sorted(core_totals_us.items())),
        "core_occupants": {
            c: sorted(occ.items(), key=lambda kv: -kv[1])[:5]
            for c, occ in sorted(core_occupants.items())
        },
    }


def analyze_trace(path: str,
                  gap_thresh_ms: float = 22.0,
                  max_anomalies: int = 5,
                  log_spec: str = "auto",
                  kmd_path: str = ""):
    if path.endswith(".json"):
        parsed = parse_json_trace(path)
    else:
        parsed = parse_pftrace(path)

    counters = sorted(parsed["counters"], key=lambda x: x[0])
    slices = build_slices(parsed)

    # Determine global trace start/end in us
    ts_all = [c[0] for c in counters] + [s[0] for s in slices]
    for sw_list in parsed["switches_by_cpu"].values():
        if sw_list:
            ts_all.append(sw_list[0][0] / 1000.0)
            ts_all.append(sw_list[-1][0] / 1000.0)
    if not ts_all:
        raise RuntimeError(f"No trace events decoded from {path}")
    t0_us = min(ts_all)
    t1_us = max(ts_all)
    dur_s = max(0.001, (t1_us - t0_us) / 1e6)

    clock_offset_us = parsed.get("clock_offset_us")
    src_index = _build_source_index()
    resolved_log = ""
    if log_spec and log_spec.lower() != "none":
        if log_spec.lower() == "auto":
            t0_w = (t0_us + clock_offset_us) / 1e6 if clock_offset_us is not None else None
            t1_w = (t1_us + clock_offset_us) / 1e6 if clock_offset_us is not None else None
            resolved_log = find_matching_umd_log(path, t0_w, t1_w)
        else:
            resolved_log = log_spec
    corr_logs, log_align_mode = load_correlated_logs(
        resolved_log, kmd_path, t0_us, t1_us, clock_offset_us, src_index
    )

    # Group counters
    by_counter = defaultdict(list)
    for ts_us, name, val in counters:
        by_counter[name].append((ts_us - t0_us, val))

    # Build PowerTransition_Active intervals [(start_us, end_us)]
    pwr_intervals = []
    pwr_active_since = None
    for rel_us, val in by_counter.get("PowerTransition_Active", []):
        if val > 0 and pwr_active_since is None:
            pwr_active_since = rel_us
        elif val == 0 and pwr_active_since is not None:
            pwr_intervals.append((pwr_active_since, rel_us))
            pwr_active_since = None
    if pwr_active_since is not None:
        pwr_intervals.append((pwr_active_since, t1_us - t0_us))

    def in_power_transition(t_us: float) -> bool:
        for s_us, e_us in pwr_intervals:
            if s_us - 20000.0 <= t_us <= e_us + 25000.0:
                return True
        return False

    def overlaps_power_transition(t_prev_us: float, t_cur_us: float) -> bool:
        for s_us, e_us in pwr_intervals:
            if s_us <= t_cur_us and e_us >= t_prev_us:
                return True
        return False

    # Analyze frame tracks (needle pulses: val > 0)
    frame_reports = {}
    anomalies = []  # (severity_ms, kind, rel_ts_us, detail, in_pwr)
    strict_raw_violations = []  # (g_ms, trk, t_prev_us, t_cur_us, seq_prev, seq_cur, in_pwr)
    for trk in FRAME_TRACKS:
        ev = by_counter.get(trk, [])
        # Extract rising edges (val > 0) and needle pulse widths (val>0 -> val==0)
        pulses_ts = []
        pulse_widths_us = []
        open_ts = None
        for rel_us, val in ev:
            if val > 0:
                pulses_ts.append((rel_us, val))
                open_ts = rel_us
            elif val == 0 and open_ts is not None:
                if rel_us >= open_ts:
                    pulse_widths_us.append(rel_us - open_ts)
                open_ts = None
        if len(pulses_ts) < 2:
            continue
        gaps_ms = []
        active_gaps_ms = []
        inactive_boundaries = 0
        for i in range(1, len(pulses_ts)):
            t_prev, seq_prev = pulses_ts[i - 1]
            t_cur, seq_cur = pulses_ts[i]
            g_ms = (t_cur - t_prev) / 1000.0
            gaps_ms.append(g_ms)
            # CAM1_Tele_Frame may power down and reopen under satPowerSave; only check active sessions
            tele_inactive_boundary = (
                trk == "CAM1_Tele_Frame"
                and (
                    seq_cur <= seq_prev
                    or (g_ms > gap_thresh_ms and overlaps_power_transition(t_prev, t_cur))
                )
            )
            if tele_inactive_boundary:
                inactive_boundaries += 1
                continue
            active_gaps_ms.append(g_ms)
            if g_ms > gap_thresh_ms:
                ip = in_power_transition(t_cur)
                anomalies.append((
                    g_ms, f"FrameGap[{trk}]", t_cur,
                    f"gap={g_ms:.2f}ms (seq {seq_prev}->{seq_cur})", ip
                ))
                strict_raw_violations.append((g_ms, trk, t_prev, t_cur, seq_prev, seq_cur, ip))
        span_s = max(0.001, (pulses_ts[-1][0] - pulses_ts[0][0]) / 1e6)
        steady_gaps = [g for g in active_gaps_ms if g < 200.0]
        frame_reports[trk] = {
            "frames": len(pulses_ts),
            "fps": (len(pulses_ts) - 1) / span_s,
            "gap_avg_ms": sum(steady_gaps) / len(steady_gaps) if steady_gaps else 0.0,
            "gap_p95_ms": percentile(steady_gaps, 0.95),
            "gap_p99_ms": percentile(steady_gaps, 0.99),
            "gap_max_ms": max(active_gaps_ms) if active_gaps_ms else (max(gaps_ms) if gaps_ms else 0.0),
            "pulse_max_us": max(pulse_widths_us) if pulse_widths_us else 0.0,
            "gaps_over_thresh": sum(1 for g in active_gaps_ms if g > gap_thresh_ms),
            "inactive_boundaries": inactive_boundaries,
        }

    # Explicit UMD_FrameDrop pulses
    umd_drops = [(rel_us, val) for rel_us, val in by_counter.get("UMD_FrameDrop", []) if val > 0]
    for rel_us, val in umd_drops:
        anomalies.append((
            50.0, "UMD_FrameDrop", rel_us,
            f"UMD deadline drop req#{val} (frame=-1 signaled to KMD)",
            in_power_transition(rel_us),
        ))

    # Relative slices & per-slice summary (group DRQ::*[Node::Seq|req=...|blocker=...] cleanly)
    rel_slices = [(s - t0_us, e - t0_us, d, k, nm) for s, e, d, k, nm in slices]
    by_slice = defaultdict(list)
    for st, en, d_us, _, nm in rel_slices:
        drq_info = parse_drq_span(nm)
        if drq_info:
            agg_nm = f"DRQ::{drq_info['phase']}[{drq_info['node_seq']}]"
        else:
            agg_nm = nm
        by_slice[agg_nm].append(d_us / 1000.0)
    slice_summary = []
    for nm, durs in by_slice.items():
        slice_summary.append({
            "name": nm,
            "count": len(durs),
            "avg_ms": sum(durs) / len(durs),
            "p95_ms": percentile(durs, 0.95),
            "max_ms": max(durs),
            "total_ms": sum(durs),
        })
    slice_summary.sort(key=lambda x: -x["max_ms"])
    drq_seq_summary = analyze_drq_seq_slices(rel_slices)

    # Kernel scheduling / thread-state analysis (.pftrace only)
    sched = analyze_sched(parsed, int(t0_us * 1000.0))

    # Deduplicate same-frame mirrors across tracks (<6ms) while preserving back-to-back 60fps anomalies!
    anomalies.sort(key=lambda x: (-x[0], 0 if "Master" in x[1] or "UMD" in x[1] else 1))
    picked_anomalies = []
    for a in anomalies:
        if any(abs(a[2] - p[2]) < 6000.0 for p in picked_anomalies):
            continue
        picked_anomalies.append(a)
        if len(picked_anomalies) >= max_anomalies:
            break

    # Build causal context for each picked anomaly window [t - 50ms, t + 20ms]
    anomaly_windows = []
    for sev_ms, kind, rel_us, detail, ip in picked_anomalies:
        w0 = rel_us - 50000.0
        w1 = rel_us + 20000.0
        conc_slices = [
            (nm, d / 1000.0, st / 1000.0)
            for st, en, d, _, nm in rel_slices
            if en >= w0 and st <= w1 and d >= 500.0
        ]
        conc_slices.sort(key=lambda x: -x[1])
        conc_stalls = []
        if sched:
            for st_u, en_u, d_u, pid, comm, st_kind, cpu, waker, prem in sched["notable_stalls"]:
                if en_u >= w0 and st_u <= w1:
                    conc_stalls.append({
                        "comm": comm, "pid": pid, "state": st_kind,
                        "dur_ms": d_u / 1000.0, "cpu": cpu, "waker": waker,
                        "preemptor": prem,
                        "at_ms": st_u / 1000.0,
                    })
            conc_stalls.sort(key=lambda x: -x["dur_ms"])
        # Correlate UMD/KMD logs within [t - 50ms .. t + 20ms] and tag exact TID matches!
        stall_tids = {s["pid"] for s in conc_stalls if s["pid"] > 0}
        conc_logs = []
        for lg in corr_logs:
            if w0 <= lg["rel_us"] <= w1:
                lg_copy = dict(lg)
                lg_copy["dt_ms"] = (lg["rel_us"] - rel_us) / 1000.0
                lg_copy["tid_match"] = (lg["tid"] > 0 and lg["tid"] in stall_tids)
                lg_copy["tid_name"] = parsed["tid_names"].get(lg["tid"], "")
                conc_logs.append(lg_copy)
        # Prioritize ERR/WARN/TID-matched logs first
        conc_logs.sort(key=lambda x: (
            0 if x["level"] == "ERR" else (1 if x["level"] == "WARN" else (2 if x["tid_match"] else 3)),
            abs(x["dt_ms"]),
        ))
        anomaly_windows.append({
            "kind": kind,
            "at_ms": rel_us / 1000.0,
            "severity_ms": sev_ms,
            "detail": detail,
            "in_power_transition": ip,
            "top_slices": conc_slices[:6],
            "top_stalls": conc_stalls[:6],
            "corr_logs": conc_logs[:6],
        })

    # Relevant camera/Argus/VI threads ranked by (D-state + Runnable + Running)
    cam_threads = []
    if sched:
        for pid, st in sched["thread_stats"].items():
            comm = st["comm"]
            if not CAM_THREAD_RE.search(comm):
                continue
            if st["run_us"] + st["d_us"] + st["runnable_us"] < 500.0:
                continue
            top_cores = sorted(st["cpu_us"].items(), key=lambda kv: -kv[1])[:3]
            core_str = ",".join(f"C{c}:{100.0*u/max(1.0, st['run_us']):.0f}%" for c, u in top_cores)
            top_wk = sorted(st["top_wakers"].items(), key=lambda kv: -kv[1])[:2]
            wk_str = ",".join(f"{w}({n})" for w, n in top_wk)
            cam_threads.append({
                "pid": pid, "comm": comm,
                "run_ms": st["run_us"] / 1000.0,
                "runnable_ms": st["runnable_us"] / 1000.0,
                "runnable_max_ms": st["runnable_max_us"] / 1000.0,
                "d_ms": st["d_us"] / 1000.0,
                "d_max_ms": st["d_max_us"] / 1000.0,
                "cores": core_str,
                "wakers": wk_str,
            })
        cam_threads.sort(key=lambda x: -(x["d_max_ms"] * 10.0 + x["runnable_max_ms"] * 5.0 + x["run_ms"]))

    # Collect ERR/WARN logs across the entire trace window + unique code pointers to verify
    err_warn_logs = [lg for lg in corr_logs if lg["level"] in ("ERR", "WARN")]
    code_pointers = []
    seen_ptrs = set()
    for lg in err_warn_logs:
        ptr = lg["code_ptr"]
        if ptr and ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            code_pointers.append((ptr, lg["level"], lg["group"]))
    for aw in anomaly_windows:
        for lg in aw.get("corr_logs", []):
            ptr = lg["code_ptr"]
            if ptr and ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                code_pointers.append((ptr, lg["level"], lg["group"]))

    # Build full zero-tolerance strict violation table with window & preemption attribution
    strict_raw_violations.sort(key=lambda x: -x[0])
    strict_violations = []
    for g_ms, trk, t_prev_us, t_cur_us, seq_prev, seq_cur, ip in strict_raw_violations:
        w0 = min(t_prev_us, t_cur_us - 50000.0) - 10000.0
        w1 = t_cur_us + 20000.0
        v_stalls = []
        preemptors = []
        if sched:
            for st_u, en_u, d_u, pid, comm, st_kind, cpu, waker, prem in sched["notable_stalls"]:
                if en_u >= w0 and st_u <= w1:
                    v_stalls.append({
                        "comm": comm, "pid": pid, "state": st_kind,
                        "dur_ms": round(d_u / 1000.0, 2), "cpu": cpu,
                        "waker": waker, "preemptor": prem,
                        "at_ms": round(st_u / 1000.0, 2),
                    })
                    if prem and prem not in preemptors:
                        preemptors.append(prem)
            v_stalls.sort(key=lambda x: -x["dur_ms"])
        v_slices = [
            {"name": nm, "dur_ms": round(d / 1000.0, 3), "at_ms": round(st / 1000.0, 2)}
            for st, en, d, _, nm in rel_slices
            if en >= w0 and st <= w1 and d >= 500.0
        ]
        v_slices.sort(key=lambda x: -x["dur_ms"])
        strict_violations.append({
            "track": trk,
            "window_start_ms": round(t_prev_us / 1000.0, 2),
            "window_end_ms": round(t_cur_us / 1000.0, 2),
            "gap_ms": round(g_ms, 2),
            "seq_prev": seq_prev,
            "seq_cur": seq_cur,
            "in_power_transition": ip,
            "preemptors": preemptors[:4],
            "top_stalls": v_stalls[:4],
            "top_slices": v_slices[:4],
        })
    strict_passed = (len(strict_violations) == 0 and len(umd_drops) == 0)
    strict_summary = {
        "passed": strict_passed,
        "gap_thresh_ms": gap_thresh_ms,
        "violation_count": len(strict_violations),
        "umd_frame_drops": len(umd_drops),
        "max_gap_ms": round(max((v["gap_ms"] for v in strict_violations), default=0.0), 2),
        "violated_tracks": sorted({v["track"] for v in strict_violations}),
        "violations": strict_violations,
    }

    return {
        "file": str(path),
        "format": parsed["format"],
        "duration_s": dur_s,
        "gap_thresh_ms": gap_thresh_ms,
        "counters_count": len(counters),
        "slices_count": len(rel_slices),
        "power_transitions": len(pwr_intervals),
        "umd_frame_drops": len(umd_drops),
        "frames": frame_reports,
        "strict": strict_summary,
        "top_slices": slice_summary[:15],
        "drq_seq": drq_seq_summary,
        "cam_threads": cam_threads[:20],
        "affinity_violations": sched["affinity_violations"] if sched else [],
        "core_occupants": sched["core_occupants"] if sched else {},
        "anomalies": anomaly_windows,
        "log_file": resolved_log,
        "log_align_mode": log_align_mode,
        "corr_logs_count": len(corr_logs),
        "err_warn_logs": err_warn_logs[:20],
        "code_pointers": code_pointers[:12],
        "corr_logs": corr_logs,
        "tid_names": parsed["tid_names"],
        "rel_slices": rel_slices,
        "sched": sched,
    }


def print_window_dump(rep: dict, start_ms: float, end_ms: float, thread_filter: str = ""):
    print(f"\n=== Custom Window Dump [{start_ms:.1f}ms .. {end_ms:.1f}ms] (filter='{thread_filter}') ===")
    w0, w1 = start_ms * 1000.0, end_ms * 1000.0
    hits = [
        (st / 1000.0, d / 1000.0, nm)
        for st, en, d, _, nm in rep["rel_slices"]
        if en >= w0 and st <= w1 and (not thread_filter or thread_filter.lower() in nm.lower())
    ]
    hits.sort(key=lambda x: x[0])
    print(f"Slices in window ({len(hits)}, showing top 25 by duration):")
    for st_m, d_m, nm in sorted(hits, key=lambda x: -x[1])[:25]:
        print(f"  t={st_m:8.2f}ms | dur={d_m:7.3f}ms | {nm}")

    sched = rep.get("sched")
    if sched:
        stalls = [
            s for s in sched["notable_stalls"]
            if s[1] >= w0 and s[0] <= w1 and (not thread_filter or thread_filter.lower() in s[4].lower())
        ]
        stalls.sort(key=lambda x: x[0])
        print(f"Notable Thread Stalls (>=2ms Runnable/D-state, count={len(stalls)}):")
        for st_u, en_u, d_u, pid, comm, st_kind, cpu, waker, prem in stalls[:25]:
            ps = f" preempted_by={prem}" if prem else ""
            print(f"  t={st_u/1000.0:8.2f}ms | {st_kind:8s} {d_u/1000.0:7.2f}ms | "
                  f"{comm}({pid}) C{cpu} | waker={waker}{ps}")

    w_logs = [
        lg for lg in rep.get("corr_logs", [])
        if w0 <= lg["rel_us"] <= w1 and (
            not thread_filter or
            thread_filter.lower() in lg["msg"].lower() or
            thread_filter.lower() in lg["group"].lower() or
            thread_filter.lower() in rep.get("tid_names", {}).get(lg["tid"], "").lower()
        )
    ]
    if w_logs:
        print(f"Correlated Logs in Window ({len(w_logs)}, align={rep.get('log_align_mode')}):")
        for lg in w_logs[:20]:
            t_nm = rep.get("tid_names", {}).get(lg["tid"], "")
            tid_s = f"T:{lg['tid']}({t_nm})" if lg["tid"] else "T:?"
            print(f"  t={lg['rel_us']/1000.0:8.2f}ms | [{lg['level']:4s}][{lg['group']}] {tid_s} "
                  f"{lg['code_ptr']} - {lg['msg'][:110]}")


def print_report(rep: dict):
    print("=" * 94)
    print(f"CamX/CHI Deep Perfetto Trace Analysis | {os.path.basename(rep['file'])}")
    print(f"Format: {rep['format']} | Duration: {rep['duration_s']:.2f}s | "
          f"Counters: {rep['counters_count']} | Slices: {rep['slices_count']} | "
          f"PowerTransitions: {rep['power_transitions']} | UMD_FrameDrops: {rep['umd_frame_drops']}")
    if rep["format"] == "json":
        print("[WARN] JSON fallback trace has NO kernel sched_switch/D-state/affinity data! "
              "Run `sudo scripts/setup_perfetto.sh` + `sudo scripts/cam_diag.sh systrace` for .pftrace.")
    print("=" * 94)

    gap_thresh_ms = float(rep.get("gap_thresh_ms", 22.0))
    thresh_col = f">{gap_thresh_ms:g}ms"
    print("\n1. Frame Cadence & Tail Gap SLA (60fps target = 16.67ms, PulseMax < 500us)")
    print(f"  {'Track':18s} {'Frames':>7s} {'FPS':>6s} {'GapAvg':>8s} {'GapP95':>8s} "
          f"{'GapP99':>8s} {'GapMax':>9s} {'PulseMax':>9s} {thresh_col:>7s}")
    print("  " + "-" * 87)
    for trk, fr in rep["frames"].items():
        print(f"  {trk:18s} {fr['frames']:7d} {fr['fps']:6.1f} "
              f"{fr['gap_avg_ms']:7.2f}ms {fr['gap_p95_ms']:7.2f}ms "
              f"{fr['gap_p99_ms']:7.2f}ms {fr['gap_max_ms']:8.2f}ms "
              f"{fr['pulse_max_us']:7.0f}us {fr['gaps_over_thresh']:7d}")

    print("\n2. Top Camera/CHI Slices (Sorted by Max Tail Latency)")
    print(f"  {'Slice Name':38s} {'Cnt':>6s} {'Avg':>8s} {'P95':>8s} {'Max':>9s} {'Total':>9s}")
    print("  " + "-" * 84)
    for s in rep["top_slices"][:12]:
        print(f"  {s['name'][:38]:38s} {s['count']:6d} {s['avg_ms']:7.3f}ms "
              f"{s['p95_ms']:7.3f}ms {s['max_ms']:8.3f}ms {s['total_ms']:8.1f}ms")

    drq_seq = rep.get("drq_seq") or {}
    if drq_seq.get("exec_top") or drq_seq.get("sched_delay") or drq_seq.get("wait_dep_blockers"):
        print("\n2b. CamX DRQ Node::Seq Latency, SchedDelay & WaitDep Blocker Chains")
        if drq_seq.get("exec_top"):
            print(f"  {'Node::Seq (Exec)':28s} {'Cnt':>6s} {'Avg':>8s} {'P95':>8s} {'Max':>9s} {'TopBlocker'}")
            print("  " + "-" * 84)
            for item in drq_seq["exec_top"][:12]:
                print(f"  {item['node_seq'][:28]:28s} {item['count']:6d} {item['avg_ms']:7.3f}ms "
                      f"{item['p95_ms']:7.3f}ms {item['max_ms']:8.3f}ms  {item['top_blocker']}")
        if drq_seq.get("sched_delay"):
            print(f"  {'Node::Seq (SchedDelay)':28s} {'Cnt':>6s} {'Avg':>8s} {'P95':>8s} {'Max':>9s}")
            print("  " + "-" * 64)
            for item in drq_seq["sched_delay"][:10]:
                print(f"  {item['node_seq'][:28]:28s} {item['count']:6d} {item['avg_ms']:7.3f}ms "
                      f"{item['p95_ms']:7.3f}ms {item['max_ms']:8.3f}ms")
        if drq_seq.get("blocker_chains"):
            print("  WaitDep Blocker Chains (Sorted by Max Wait):")
            for ch in drq_seq["blocker_chains"][:8]:
                print(f"    - wait_max={ch['wait_max_ms']:6.3f}ms (avg={ch['wait_avg_ms']:6.3f}ms) | "
                      f"{ch['chain']}")

    if rep["cam_threads"]:
        print("\n3. Kernel Thread-State & 6-Core Affinity Audit (Running / Runnable / D-State)")
        print(f"  {'Thread (TID)':24s} {'RunMs':>7s} {'RblMs':>7s} {'RblMax':>8s} "
              f"{'D-Ms':>7s} {'D-Max':>8s}  {'Cores':18s} {'Top Wakers'}")
        print("  " + "-" * 102)
        for t in rep["cam_threads"][:15]:
            lbl = f"{t['comm']}({t['pid']})"[:24]
            print(f"  {lbl:24s} {t['run_ms']:7.1f} {t['runnable_ms']:7.1f} "
                  f"{t['runnable_max_ms']:7.2f}ms {t['d_ms']:7.1f} {t['d_max_ms']:7.2f}ms  "
                  f"{t['cores'][:18]:18s} {t['wakers']}")

    print("\n4. Orin Nano Core 2/3 Affinity Integrity Check")
    if rep["format"] == "json":
        print("  N/A (JSON fallback lacks sched_switch)")
    elif not rep["affinity_violations"]:
        print("  PASS: Zero affinity violations (CAM0->Core2, CAM1->Core3, workers->{0,1,4,5}).")
    else:
        for comm, pid, pct, bad_ms, cores in rep["affinity_violations"]:
            print(f"  [VIOLATION] {comm}({pid}) spent {pct:.1f}% ({bad_ms:.1f}ms) on forbidden cores: {cores}")
    if rep["core_occupants"]:
        for c in (2, 3):
            if c in rep["core_occupants"]:
                top = ", ".join(f"{nm}:{u/1000.0:.1f}ms" for nm, u in rep["core_occupants"][c][:4])
                print(f"  Core {c} Top CPU Occupants: {top}")

    print("\n5. Causal Anomaly Windows ([t-50ms .. t+20ms] around Frame Gaps >22ms / Drops)")
    if not rep["anomalies"]:
        print("  NONE: Zero frame gaps >22ms and zero UMD_FrameDrops!")
    for idx, a in enumerate(rep["anomalies"], 1):
        tag = "POWER_TRANSITION" if a["in_power_transition"] else "STEADY_STATE"
        print(f"  [{idx}] t={a['at_ms']:.1f}ms | {a['kind']} | {a['detail']} | Context={tag}")
        if a["top_stalls"]:
            def fmt_st(x):
                ps = f",by={x['preemptor']}" if x.get("preemptor") else ""
                return f"{x['comm']} {x['state']}={x['dur_ms']:.1f}ms(C{x['cpu']},waker={x['waker']}{ps})"
            st_s = "; ".join(fmt_st(x) for x in a["top_stalls"][:3])
            print(f"      Kernel Stalls: {st_s}")
        if a["top_slices"]:
            sl_s = "; ".join(f"{nm}={d:.2f}ms" for nm, d, _ in a["top_slices"][:4])
            print(f"      Active Slices: {sl_s}")
        if a.get("corr_logs"):
            for lg in a["corr_logs"][:3]:
                tm = " [TID_MATCH]" if lg.get("tid_match") else ""
                tn = f"({lg['tid_name']})" if lg.get("tid_name") else ""
                tid_s = f"T:{lg['tid']}{tn}" if lg["tid"] else ""
                print(f"      Correlated Log ({lg['dt_ms']:+.1f}ms): [{lg['level']}][{lg['group']}] "
                      f"{tid_s}{tm} {lg['code_ptr']} - {lg['msg'][:95]}")

    print("\n6. Correlated Log Summary & Code Pointers (Triangulation Anchors)")
    if not rep.get("log_file"):
        print("  Single-Stream Mode: no UMD log loaded (pass --log auto or --log <path> for Dual-Stream).")
    else:
        ew = rep.get("err_warn_logs", [])
        n_err = sum(1 for x in ew if x["level"] == "ERR")
        n_warn = sum(1 for x in ew if x["level"] == "WARN")
        print(f"  UMD Log: {os.path.basename(rep['log_file'])} | Align: {rep['log_align_mode']} | "
              f"Window Lines: {rep['corr_logs_count']} | ERR: {n_err} | WARN: {n_warn}")
        for lg in ew[:10]:
            tn = rep.get("tid_names", {}).get(lg["tid"], "")
            tid_s = f"T:{lg['tid']}({tn})" if lg["tid"] else ""
            print(f"  [{lg['level']:4s}] t={lg['rel_us']/1000.0:7.1f}ms | [{lg['group']}] {tid_s} "
                  f"{lg['code_ptr']} - {lg['msg'][:100]}")
        ptrs = rep.get("code_pointers", [])
        if ptrs:
            print("  Code Pointers to Verify via read_file:")
            for ptr, lvl, grp in ptrs[:8]:
                print(f"    - {ptr}  ([{lvl}][{grp}])")


def print_compare(cur: dict, base: dict):
    print("\n=== Before -> After Trace Delta Comparison ===")
    print(f"  Baseline: {os.path.basename(base['file'])}  -->  Current: {os.path.basename(cur['file'])}")
    for trk in FRAME_TRACKS:
        if trk in cur["frames"] and trk in base["frames"]:
            c, b = cur["frames"][trk], base["frames"][trk]
            print(f"  {trk:18s}: FPS {b['fps']:.1f}->{c['fps']:.1f} | "
                  f"GapP95 {b['gap_p95_ms']:.2f}->{c['gap_p95_ms']:.2f}ms | "
                  f"GapMax {b['gap_max_ms']:.2f}->{c['gap_max_ms']:.2f}ms | "
                  f">22ms {b['gaps_over_thresh']}->{c['gaps_over_thresh']}")


def run_sql_passthrough(trace_path: str, sql: str) -> int:
    tp = shutil.which("trace_processor_shell")
    if not tp:
        print("[ERROR] `trace_processor_shell` not installed on PATH. "
              "Use built-in zero-dependency analysis (omit --sql) or install trace_processor_shell.",
              file=sys.stderr)
        return 2
    cmd = [tp, "-Q", sql, trace_path]
    return subprocess.call(cmd)


def find_latest_trace() -> str:
    files = sorted(
        glob.glob(str(TRACE_DIR / "cam_perfetto_*.pftrace")) +
        glob.glob(str(TRACE_DIR / "cam_trace_*.json")),
        key=os.path.getmtime,
        reverse=True,
    )
    if not files:
        raise FileNotFoundError(f"No .pftrace or .json trace files found in {TRACE_DIR}")
    return files[0]


def print_strict_summary(rep: dict):
    st = rep.get("strict", {})
    thresh = st.get("gap_thresh_ms", rep.get("gap_thresh_ms", 22.0))
    if st.get("passed", False):
        max_seen = max((fr["gap_max_ms"] for fr in rep.get("frames", {}).values()), default=0.0)
        print(f"\n[STRICT GATE PASS] Zero active frame gaps >{thresh:g}ms and zero UMD_FrameDrops "
              f"(max_active_gap={max_seen:.2f}ms).")
        return

    print(f"\n[STRICT GATE FAIL] Violated tracks={st.get('violated_tracks', [])} | "
          f"violations={st.get('violation_count', 0)} | max_gap={st.get('max_gap_ms', 0.0):.2f}ms "
          f"(thresh={thresh:g}ms) | UMD_FrameDrops={st.get('umd_frame_drops', 0)}")
    for idx, v in enumerate(st.get("violations", [])[:15], 1):
        tag = "POWER_TRANSITION" if v["in_power_transition"] else "STEADY_STATE"
        print(f"  [{idx}] track={v['track']} | window=[{v['window_start_ms']:.2f}ms .. "
              f"{v['window_end_ms']:.2f}ms] | gap={v['gap_ms']:.2f}ms "
              f"(seq {v['seq_prev']}->{v['seq_cur']}) | {tag}")
        if v.get("preemptors"):
            print(f"      Preempted By: {', '.join(v['preemptors'])}")
        if v.get("top_stalls"):
            st_s = "; ".join(
                f"{s['comm']}({s['pid']}) {s['state']}={s['dur_ms']:.2f}ms(C{s['cpu']},waker={s['waker']}"
                + (f",by={s['preemptor']}" if s.get("preemptor") else "")
                + ")"
                for s in v["top_stalls"][:3]
            )
            print(f"      Kernel Stalls: {st_s}")
        elif not v.get("preemptors"):
            print("      Preemption Attribution: none recorded (no kernel sched_switch stall >=2ms in window)")
        if v.get("top_slices"):
            sl_s = "; ".join(f"{s['name']}={s['dur_ms']:.2f}ms" for s in v["top_slices"][:3])
            print(f"      Active Slices: {sl_s}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deep CamX/CHI Perfetto Trace Analyzer")
    ap.add_argument("--file", default="", help="Path to .pftrace or .json trace")
    ap.add_argument("--latest", action="store_true", help="Analyze latest trace in logs/trace/")
    ap.add_argument("--gap-thresh-ms", type=float, default=22.0, help="Frame gap anomaly threshold (ms)")
    ap.add_argument("--anomalies", type=int, default=5, help="Max anomaly windows to detail")
    ap.add_argument("--window", default="", help="Custom window dump start_ms:end_ms (e.g. 1200:1350)")
    ap.add_argument("--thread", default="", help="Optional thread/slice substring filter for --window")
    ap.add_argument("--log", default="auto",
                    help="UMD log correlation: 'auto' (match overlapping log), 'none' (single-stream), or file path")
    ap.add_argument("--kmd", default="", help="Optional KMD dmesg -T log file for kernel correlation")
    ap.add_argument("--compare", default="", help="Optional baseline .pftrace/.json to diff against")
    ap.add_argument("--sql", default="", help="Optional PerfettoSQL query (requires trace_processor_shell)")
    ap.add_argument("--strict", action="store_true",
                    help="Zero-tolerance gate: fail non-zero if any active frame track gap > --gap-thresh-ms or UMD_FrameDrop > 0")
    ap.add_argument("--json", action="store_true", help="Output compact JSON summary")
    args = ap.parse_args(argv)

    trace_path = args.file if args.file else (find_latest_trace() if args.latest else find_latest_trace())
    if args.sql:
        return run_sql_passthrough(trace_path, args.sql)

    rep = analyze_trace(trace_path, gap_thresh_ms=args.gap_thresh_ms,
                        max_anomalies=args.anomalies, log_spec=args.log, kmd_path=args.kmd)
    strict_failed = bool(args.strict and not rep.get("strict", {}).get("passed", False))
    if args.json:
        out = {k: v for k, v in rep.items() if k not in ("rel_slices", "sched", "corr_logs", "tid_names")}
        print(json.dumps(out, indent=2))
        return 1 if strict_failed else 0

    print_report(rep)
    if args.strict:
        print_strict_summary(rep)
    if args.window and ":" in args.window:
        s_str, e_str = args.window.split(":", 1)
        print_window_dump(rep, float(s_str), float(e_str), args.thread)
    if args.compare:
        base = analyze_trace(args.compare, gap_thresh_ms=args.gap_thresh_ms,
                             max_anomalies=args.anomalies, log_spec="none")
        print_compare(rep, base)
    return 1 if strict_failed else 0


if __name__ == "__main__":
    sys.exit(main())
