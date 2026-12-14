#!/usr/bin/env python3
"""
CPU Instruction-Count & Power Hotspot Flame Graph Profiler.

Uses Linux `perf` hardware PMU counters (`instructions:u`, `cycles:u`) to
identify which functions burn the most CPU instructions (direct proxy for
dynamic CPU power on Jetson Orin Cortex-A78AE), correlates with live
`tegrastats` rail power (mW), and renders a standalone interactive SVG Flame
Graph with ZERO external Perl/GitHub dependencies.

Usage:
  python3 scripts/cam_flamegraph.py --target camera_preview_app --duration 5
  python3 scripts/cam_flamegraph.py --target nvargus-daemon --duration 5
"""

import argparse
import glob
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import cam_debug_lib as dbg  # noqa: E402


def find_perf_binary() -> str:
    # Prefer versioned real perf binary directly; Ubuntu's /usr/bin/perf wrapper fails on -tegra kernels
    for cand in sorted(glob.glob("/usr/lib/linux-tools*/perf"), reverse=True):
        if os.access(cand, os.X_OK):
            return cand
    p = shutil.which("perf")
    if p:
        return p
    return ""


def parse_perf_script(script_text: str) -> tuple:
    """Collapse perf script stacks into {stack_str: count} for instructions and cycles."""
    instr_stacks = defaultdict(int)
    cycle_stacks = defaultdict(int)
    fn_instr = defaultdict(int)
    fn_cycles = defaultdict(int)

    cur_event = None
    cur_period = 1
    cur_frames = []

    def flush():
        if not cur_event or not cur_frames:
            return
        # Reverse so root is first, leaf is last
        frames = list(reversed(cur_frames))
        key = ";".join(frames)
        leaf = frames[-1]
        if "instruction" in cur_event:
            instr_stacks[key] += cur_period
            fn_instr[leaf] += cur_period
        elif "cycle" in cur_event:
            cycle_stacks[key] += cur_period
            fn_cycles[leaf] += cur_period

    for raw in script_text.splitlines():
        if not raw.strip():
            flush()
            cur_event = None
            cur_frames = []
            continue
        if not raw[0].isspace():
            flush()
            cur_frames = []
            # Header line: comm pid [cpu] time: period event:
            parts = raw.split()
            cur_event = parts[-1].rstrip(":") if parts else ""
            cur_period = 1
            for tok in reversed(parts[:-1]):
                if tok.isdigit():
                    cur_period = int(tok)
                    break
        else:
            # Stack frame: "\taddr symbol+offset (dso)"
            toks = raw.strip().split(None, 2)
            sym = toks[1] if len(toks) >= 2 else "[unknown]"
            if "+" in sym:
                sym = sym.split("+", 1)[0]
            if sym and sym != "[unknown]":
                cur_frames.append(sym)
    flush()
    return instr_stacks, cycle_stacks, fn_instr, fn_cycles


def render_svg_flamegraph(stacks: dict, title: str, out_svg: str, width: int = 1280):
    """Pure-Python interactive SVG Flame Graph (warm power-heat palette)."""
    total = sum(stacks.values())
    if total <= 0:
        return False

    # Build trie of frames
    class Node:
        __slots__ = ("name", "val", "children")
        def __init__(self, name):
            self.name = name
            self.val = 0
            self.children = {}

    root = Node("all")
    for stack_str, weight in stacks.items():
        cur = root
        cur.val += weight
        for frame in stack_str.split(";"):
            nxt = cur.children.get(frame)
            if nxt is None:
                nxt = Node(frame)
                cur.children[frame] = nxt
            nxt.val += weight
            cur = nxt

    rects = []
    max_depth = 0

    def walk(node, depth, x0):
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        w = (node.val / total) * (width - 20)
        if w >= 1.5:
            pct = (node.val / total) * 100.0
            rects.append((depth, x0, w, node.name, node.val, pct))
        cx = x0
        for child in sorted(node.children.values(), key=lambda c: c.name):
            walk(child, depth + 1, cx)
            cx += (child.val / total) * (width - 20)

    walk(root, 0, 10.0)
    row_h = 18
    height = (max_depth + 4) * row_h + 40

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:monospace;font-size:11px;fill:#111} .title{font-size:15px;font-weight:bold;fill:#111} rect:hover{stroke:#000;stroke-width:1}</style>',
        f'<rect width="{width}" height="{height}" fill="#f8f9fa"/>',
        f'<text class="title" x="{width // 2}" y="24" text-anchor="middle">{html.escape(title)}</text>',
    ]
    for depth, x0, w, name, val, pct in rects:
        y = height - 24 - (depth + 1) * row_h
        h = hash(name) & 0xFF
        r = 220 + (h % 35)
        g = 90 + ((h * 3) % 130)
        b = 45 + ((h * 7) % 45)
        label = name if w > 60 else ""
        if label and len(label) * 6.5 > w - 6:
            max_chars = max(3, int((w - 8) / 6.5))
            label = label[: max_chars - 1] + "…"
        tip = f"{name} ({pct:.2f}%, {val:,} instructions)"
        svg_lines.append(
            f'<g><title>{html.escape(tip)}</title>'
            f'<rect x="{x0:.1f}" y="{y}" width="{w:.1f}" height="{row_h - 1}" rx="2" fill="rgb({r},{g},{b})"/>'
            + (f'<text x="{x0 + 3:.1f}" y="{y + 13}">{html.escape(label)}</text>' if label else "")
            + "</g>"
        )
    svg_lines.append("</svg>")
    os.makedirs(os.path.dirname(out_svg), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write("\n".join(svg_lines))
    return True


def main():
    ap = argparse.ArgumentParser(description="CPU Instruction-Count & Power Flame Graph Profiler")
    ap.add_argument("--target", default="camera_preview_app", choices=["camera_preview_app", "nvargus-daemon"])
    ap.add_argument("--duration", type=int, default=5, help="Capture duration in seconds")
    ap.add_argument("--freq", type=int, default=999, help="Sampling frequency (Hz)")
    ap.add_argument("--out", default="", help="Output SVG path (default: logs/trace/flame_*.svg)")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_svg = args.out or os.path.join(dbg.TRACE_DIR, f"flame_{args.target}_instructions_{ts}.svg")
    out_json = os.path.splitext(out_svg)[0] + ".json"

    pid = dbg._find_pid("/bin/camera_preview_app", exact=False) if args.target == "camera_preview_app" else dbg._find_pid("nvargus-daemon", exact=True)
    if not pid:
        print(f"[ERR] Target process '{args.target}' is not running.", file=sys.stderr)
        sys.exit(1)

    perf_bin = find_perf_binary()
    if not perf_bin:
        print("[WARN] `perf` binary not found on this Jetson (5.15.199-tegra).")
        print("       Install with: sudo apt-get update && sudo apt-get install -y linux-tools-common linux-tools-generic")
        print("       Falling back to tegrastats power + per-thread CPU footprint...")
        with dbg.TegrastatsMonitor(500) as tm:
            fp = dbg.sample_process_footprint(sample_sec=min(3.0, float(args.duration)))
        ps_out = subprocess.run(
            ["ps", "-L", "-p", str(pid), "-o", "tid,comm,%cpu,psr", "--sort=-%cpu"],
            capture_output=True, text=True,
        ).stdout
        report = {
            "mode": "tegrastats_fallback",
            "target": args.target,
            "pid": pid,
            "footprint": fp,
            "power_mw": tm.summary(),
        }
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        print("\nTop Threads:\n" + "\n".join(ps_out.splitlines()[:12]))
        return

    with tempfile.TemporaryDirectory() as tmpd:
        perf_data = os.path.join(tmpd, "perf.data")
        cmd = [
            perf_bin, "record",
            "-e", "instructions:u,cycles:u",
            "-F", str(args.freq),
            "-g", "--call-graph", "dwarf",
            "-p", str(pid),
            "-o", perf_data,
            "--", "sleep", str(args.duration),
        ]
        print(f"[INFO] Capturing PMU instructions/cycles on {args.target} (PID={pid}) for {args.duration}s...")
        with dbg.TegrastatsMonitor(500) as tm:
            rec = subprocess.run(cmd, capture_output=True, text=True)
            fp = dbg.sample_process_footprint(sample_sec=0.5)
        if rec.returncode != 0:
            print(f"[ERR] perf record failed (rc={rec.returncode}): {rec.stderr.strip()}", file=sys.stderr)
            print("      Hint: try `sudo sysctl -w kernel.perf_event_paranoid=-1` or run with sudo.", file=sys.stderr)
            sys.exit(rec.returncode)

        scr = subprocess.run([perf_bin, "script", "-i", perf_data], capture_output=True, text=True)
        instr_stacks, cycle_stacks, fn_instr, fn_cycles = parse_perf_script(scr.stdout)
        tot_i = sum(fn_instr.values())
        tot_c = sum(fn_cycles.values())

        ok_svg = render_svg_flamegraph(
            instr_stacks,
            f"{args.target} CPU Instructions FlameGraph ({args.duration}s, {tot_i:,} instr)",
            out_svg,
        )
        top_fns = []
        for fn, icnt in sorted(fn_instr.items(), key=lambda kv: kv[1], reverse=True)[:15]:
            ccnt = fn_cycles.get(fn, 0)
            top_fns.append({
                "function": fn,
                "instructions": icnt,
                "instructions_pct": round(icnt / tot_i * 100.0, 2) if tot_i else 0.0,
                "cycles_pct": round(ccnt / tot_c * 100.0, 2) if tot_c else 0.0,
                "ipc": round(icnt / ccnt, 2) if ccnt > 0 else 0.0,
            })

        report = {
            "mode": "perf_pmu_instructions",
            "target": args.target,
            "pid": pid,
            "duration_sec": args.duration,
            "svg_path": out_svg if ok_svg else "",
            "total_instructions": tot_i,
            "total_cycles": tot_c,
            "overall_ipc": round(tot_i / tot_c, 2) if tot_c else 0.0,
            "power_mw": tm.summary(),
            "footprint": fp,
            "top_functions": top_fns,
        }
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"\n[OK] FlameGraph SVG: {out_svg}")
        print(f"     Power (tegrastats): {report['power_mw']}")
        print(f"     Overall IPC: {report['overall_ipc']} ({tot_i:,} instr / {tot_c:,} cycles)")
        print(f"\n{'Function':<44} {'Instr%':>7} {'Cyc%':>7} {'IPC':>6}")
        print("-" * 68)
        for row in top_fns:
            print(f"{row['function'][:44]:<44} {row['instructions_pct']:>6.2f}% {row['cycles_pct']:>6.2f}% {row['ipc']:>6.2f}")


if __name__ == "__main__":
    main()
