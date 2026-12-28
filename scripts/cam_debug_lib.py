#!/usr/bin/env python3
"""
Shared CamX/CHI Debug, Trace, Log, Footprint & Power Library (SSOT).

Consolidates common utilities so cam_load_test.py, cam_flamegraph.py,
cam_tiered_verify.py, and future diagnostic tools never reinvent the wheel:
  - CamHttpClient: typed HTTP JSON/text access to camera_preview_app (:8080)
  - OverrideConfigGuard: safe backup/apply/reload/restore of cam_override_settings.txt
  - sample_process_footprint(): instantaneous CPU% + RSS/PSS/Private_Dirty/VmData
    for both camera_preview_app and nvargus-daemon
  - TegrastatsMonitor: background Jetson Orin power (VDD_IN / VDD_CPU_GPU_CV mW)
  - UmdLogWindow: exact UMD log window slicing & [ERR]/stall detection
  - capture_perfetto_summary(): unified Perfetto .pftrace/.json capture & parse
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CFG_FILE = os.path.join(ROOT_DIR, "config", "cam_override_settings.txt")
UMD_LOG_DIR = os.path.join(ROOT_DIR, "logs", "umd")
TRACE_DIR = os.path.join(ROOT_DIR, "logs", "trace")
DIAG_SH = os.path.join(SCRIPT_DIR, "cam_diag.sh")
FALLBACK_CAMERA_ROOT = "/home/aa/Camera"


def find_tracebox(
    repo_root: str = ROOT_DIR,
    fallback_root: str = FALLBACK_CAMERA_ROOT,
    search_path: bool = True,
) -> str:
    """Resolve Perfetto tracebox binary with automatic fallback:
    1. <repo_root>/tools/tracebox
    2. <fallback_root>/tools/tracebox (default /home/aa/Camera/tools/tracebox)
    3. tracebox on PATH
    """
    candidates = []
    if repo_root:
        candidates.append(os.path.join(os.path.abspath(repo_root), "tools", "tracebox"))
    if fallback_root:
        fb_cand = os.path.join(os.path.abspath(fallback_root), "tools", "tracebox")
        if fb_cand not in candidates:
            candidates.append(fb_cand)
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    if search_path:
        which_bin = shutil.which("tracebox")
        if which_bin and os.path.isfile(which_bin) and os.access(which_bin, os.X_OK):
            return which_bin
    return ""


class CamHttpClient:
    """Thin HTTP client for camera_preview_app (:8080)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get_text(self, path: str, timeout: float = None) -> tuple:
        t0 = time.monotonic()
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        return text, (time.monotonic() - t0) * 1000.0

    def get_json(self, path: str, timeout: float = None) -> tuple:
        text, lat_ms = self.get_text(path, timeout=timeout)
        return json.loads(text), lat_ms

    def stats(self) -> dict:
        data, _ = self.get_json("/stats")
        return data

    def drq_stats(self) -> dict:
        data, _ = self.get_json("/drq-stats")
        return data

    def zoom(self, params: dict = None) -> tuple:
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self.get_json(f"/zoom{q}")

    def mode(self, m: str) -> tuple:
        return self.get_json(f"/mode?m={m}", timeout=8.0)

    def scene(self, params: dict = None) -> tuple:
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self.get_json(f"/scene{q}")

    def reload_config(self) -> dict:
        data, _ = self.get_json("/reload-config")
        return data

    def capture_photo(self, mode: str = "auto", save_nv12: int = 0, async_mode: int = 0) -> tuple:
        return self.get_json(
            f"/capture/photo?mode={mode}&save_nv12={save_nv12}&async={async_mode}",
            timeout=15.0,
        )

    def video(self, action: str) -> tuple:
        return self.get_json(f"/video?action={action}", timeout=8.0)

    def video_status(self) -> tuple:
        return self.get_json("/video?action=status", timeout=5.0)

    def main_cam(self, src: str) -> tuple:
        return self.get_json(f"/main-cam?src={src}")

    def three_a_sync(self, mode: str = "") -> tuple:
        q = f"?mode={mode}" if mode else ""
        return self.get_json(f"/3a-sync{q}")

    def ae_roi(self, params: dict = None) -> tuple:
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self.get_json(f"/ae-roi{q}")

    def lsc(self, params: dict = None) -> tuple:
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self.get_json(f"/lsc{q}")

    def capture_yuv(self) -> tuple:
        return self.get_json("/capture-yuv", timeout=10.0)

    def streams(self) -> dict:
        data, _ = self.get_json("/streams")
        return data

    def local_preview(self, params: dict = None) -> tuple:
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self.get_json(f"/local-preview{q}", timeout=8.0)


class MjpegStreamClient:
    """Background MJPEG stream reader to simulate live UI preview during load tests."""

    def __init__(self, url: str = "http://127.0.0.1:8080/stream/main"):
        self.url = url
        self._stop = threading.Event()
        self._thread = None
        self.frames = 0
        self.bytes_rx = 0
        self.error = ""

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        try:
            req = urllib.request.Request(self.url, method="GET")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                while not self._stop.is_set():
                    chunk = resp.read(8192)
                    if not chunk:
                        break
                    self.bytes_rx += len(chunk)
                    self.frames += chunk.count(b"--frame")
        except Exception as e:
            if not self._stop.is_set():
                self.error = str(e)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


class OverrideConfigGuard:
    """Context manager to patch config/cam_override_settings.txt and ALWAYS restore it."""

    def __init__(self, updates: dict, http: CamHttpClient = None, cfg_path: str = CFG_FILE):
        self.updates = updates or {}
        self.http = http or CamHttpClient()
        self.cfg_path = cfg_path
        self._orig_content = None

    def __enter__(self):
        with open(self.cfg_path, "r", encoding="utf-8") as f:
            self._orig_content = f.read()
        if self.updates:
            self._apply(self.updates)
            try:
                self.http.reload_config()
            except Exception:
                pass
        return self

    def _apply(self, updates: dict):
        lines = self._orig_content.splitlines()
        remaining = {k.lower(): (k, str(v)) for k, v in updates.items()}
        out = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key_raw = stripped.split("=", 1)[0].strip()
                k_low = key_raw.lower()
                if k_low in remaining:
                    orig_k, val = remaining.pop(k_low)
                    out.append(f"{orig_k}={val};")
                    continue
            out.append(line)
        for _, (orig_k, val) in remaining.items():
            out.append(f"{orig_k}={val};")
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._orig_content is not None:
            with open(self.cfg_path, "w", encoding="utf-8") as f:
                f.write(self._orig_content)
            try:
                self.http.reload_config()
            except Exception:
                pass


def _read_proc_cmdline(pid: int) -> list:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
        if not raw:
            return []
        return [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]
    except OSError:
        return []


def _find_pid(pattern: str, exact: bool = False) -> int:
    self_pid = os.getpid()
    parent_pid = os.getppid() if hasattr(os, "getppid") else 0

    def _pgrep_pids(cmd: list) -> list:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not res.stdout.strip():
            return []
        out = []
        for line in res.stdout.strip().splitlines():
            s = line.strip()
            if s.isdigit():
                pid = int(s)
                if pid != self_pid:
                    out.append(pid)
        return out

    if exact:
        if len(pattern) <= 15:
            pids = _pgrep_pids(["pgrep", "-x", pattern])
            return pids[0] if pids else 0
        # Linux /proc/<pid>/comm truncates process names to 15 chars (TASK_COMM_LEN - 1):
        # match truncated comm first and validate argv[0] basename against full pattern, then
        # fall back to pgrep -f with strict argv[0] basename validation (never matching scripts).
        comm_prefix = pattern[:15]
        for pid in _pgrep_pids(["pgrep", "-x", comm_prefix]):
            cmdline = _read_proc_cmdline(pid)
            if cmdline and os.path.basename(cmdline[0]) == pattern:
                return pid
        for pid in _pgrep_pids(["pgrep", "-f", pattern]):
            if pid == parent_pid:
                continue
            cmdline = _read_proc_cmdline(pid)
            if cmdline and os.path.basename(cmdline[0]) == pattern:
                return pid
        return 0

    pids = _pgrep_pids(["pgrep", "-f", pattern])
    if not pids:
        return 0
    for pid in pids:
        if pid == parent_pid:
            continue
        cmdline = _read_proc_cmdline(pid)
        if cmdline and pattern in cmdline[0]:
            return pid
    for pid in pids:
        if pid != parent_pid:
            return pid
    return 0


def _read_proc_cpu_ticks(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
            raw = f.read()
        rparen = raw.rfind(")")
        fields = raw[rparen + 2 :].split()
        # utime (idx 11) + stime (idx 12) after state field
        return int(fields[11]) + int(fields[12])
    except Exception:
        return 0


def _read_proc_status_kb(pid: int) -> dict:
    out = {}
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                if k in ("VmRSS", "RssAnon", "RssFile", "VmData", "VmSwap", "VmHWM", "Threads"):
                    parts = v.strip().split()
                    if parts:
                        out[k] = int(parts[0])
    except Exception:
        pass
    return out


def _read_smaps_rollup_kb(pid: int) -> dict:
    out = {}
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                if k in ("Rss", "Pss", "Private_Dirty", "Shared_Clean", "Swap"):
                    parts = v.strip().split()
                    if parts:
                        out[k] = int(parts[0])
    except Exception:
        pass
    return out


def boottime_ms() -> float:
    """Return Linux CLOCK_BOOTTIME in milliseconds (aligns directly with Perfetto ftrace timestamps)."""
    if hasattr(time, "clock_gettime") and hasattr(time, "CLOCK_BOOTTIME"):
        return time.clock_gettime(time.CLOCK_BOOTTIME) * 1000.0
    return time.monotonic() * 1000.0


def sample_memory_snapshot(phase: str = "") -> dict:
    """Zero-sleep instantaneous RSS/PSS snapshot for camera_preview_app & nvargus-daemon.

    Prefers /proc/<pid>/smaps_rollup (requires root for nvargus-daemon) and records the exact
    measurement source per process so non-sudo VmRSS inflation is never silently mislabeled.
    """
    app_pid = _find_pid("/bin/camera_preview_app", exact=False)
    argus_pid = _find_pid("nvargus-daemon", exact=True)

    def _read_one(pid: int) -> dict:
        if not pid:
            return {"pid": 0, "rss_mb": 0.0, "pss_mb": 0.0, "source": "not_running"}
        smaps = _read_smaps_rollup_kb(pid)
        if "Rss" in smaps or "Pss" in smaps:
            return {
                "pid": pid,
                "rss_mb": round(smaps.get("Rss", 0) / 1024.0, 2),
                "pss_mb": round(smaps.get("Pss", 0) / 1024.0, 2),
                "source": "smaps_rollup",
            }
        stat = _read_proc_status_kb(pid)
        rss_mb = round(stat.get("VmRSS", 0) / 1024.0, 2)
        return {
            "pid": pid,
            "rss_mb": rss_mb,
            "pss_mb": rss_mb,
            "source": "status_VmRSS",
        }

    app = _read_one(app_pid)
    argus = _read_one(argus_pid)
    return {
        "phase": phase,
        "boottime_ms": round(boottime_ms(), 3),
        "wall": time.strftime("%H:%M:%S") + f".{int((time.time() % 1.0) * 1000):03d}",
        "app": app,
        "argus": argus,
        "tot_rss_mb": round(app["rss_mb"] + argus["rss_mb"], 2),
        "tot_pss_mb": round(app["pss_mb"] + argus["pss_mb"], 2),
    }


def _pct_sorted(sorted_vals: list, pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(pct * (len(sorted_vals) - 1))
    return sorted_vals[idx]


def analyze_recording_phase_gaps(
    counters: list,
    phase_windows: dict,
    tracks: tuple = (
        "CAM0_Wide_Frame",
        "CAM1_Tele_Frame",
        "MasterCam_Frame",
        "UMD_FrameOut",
        "LocalPreview_Frame",
    ),
    gap_thresh_ms: float = 22.0,
) -> dict:
    """Compute per-track, per-phase frame-interval statistics from Perfetto atrace counters.

    Args:
        counters: iterable of (ts_us, name, val) tuples (from parse_pftrace_atrace / parse_json_atrace).
        phase_windows: mapping of phase_name -> (start_ms, end_ms) in CLOCK_BOOTTIME ms
                       (e.g. pre_record, start_window_pm200ms, sustained_record,
                       stop_window_pm200ms, post_record).
        tracks: counter track names whose rising pulses (val > 0) represent frame ticks.
        gap_thresh_ms: strict inter-frame gap threshold in ms (default 22.0ms for 60fps).
    """
    track_set = set(tracks)
    pulses_by_track = {t: [] for t in tracks}
    for ts_us, name, val in counters:
        if name in track_set and val > 0:
            pulses_by_track[name].append((ts_us / 1000.0, int(val)))

    def _summarize_pulses(pts: list, t_origin_ms: float) -> dict:
        n = len(pts)
        if n < 2:
            return {
                "frames": n,
                "gap_count": 0,
                "avg_ms": 0.0,
                "fps": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "max_ms": 0.0,
                "gt_18p5ms": 0,
                "gt_20ms": 0,
                "gt_22ms": 0,
                "gt_25ms": 0,
                "gt_thresh_ms": 0,
                "top_gaps": [],
            }
        gaps = []
        for i in range(1, n):
            t_prev, s_prev = pts[i - 1]
            t_cur, s_cur = pts[i]
            g_ms = t_cur - t_prev
            gaps.append((g_ms, t_cur, t_cur - t_origin_ms, s_prev, s_cur))
        sorted_g = sorted(g[0] for g in gaps)
        avg_ms = sum(sorted_g) / len(sorted_g)
        span_s = max(1e-6, (pts[-1][0] - pts[0][0]) / 1000.0)
        top = sorted(gaps, key=lambda x: x[0], reverse=True)[:8]
        return {
            "frames": n,
            "gap_count": len(gaps),
            "avg_ms": round(avg_ms, 3),
            "fps": round((n - 1) / span_s, 2),
            "p50_ms": round(_pct_sorted(sorted_g, 0.50), 3),
            "p95_ms": round(_pct_sorted(sorted_g, 0.95), 3),
            "p99_ms": round(_pct_sorted(sorted_g, 0.99), 3),
            "max_ms": round(sorted_g[-1], 3),
            "gt_18p5ms": sum(1 for v in sorted_g if v > 18.5),
            "gt_20ms": sum(1 for v in sorted_g if v > 20.0),
            "gt_22ms": sum(1 for v in sorted_g if v > 22.0),
            "gt_25ms": sum(1 for v in sorted_g if v > 25.0),
            "gt_thresh_ms": sum(1 for v in sorted_g if v > gap_thresh_ms),
            "top_gaps": [
                {
                    "t_ms": round(t_cur, 3),
                    "rel_ms": round(rel_ms, 3),
                    "seq_prev": s_prev,
                    "seq": s_cur,
                    "gap_ms": round(g_ms, 3),
                }
                for g_ms, t_cur, rel_ms, s_prev, s_cur in top
            ],
        }

    result = {}
    max_gap_overall = 0.0
    total_thresh_violations = 0
    for track in tracks:
        pts = pulses_by_track.get(track, [])
        if not pts:
            continue
        pts.sort(key=lambda x: x[0])
        origin = pts[0][0]
        t_out = {"overall": _summarize_pulses(pts, origin)}
        max_gap_overall = max(max_gap_overall, t_out["overall"]["max_ms"])
        total_thresh_violations += t_out["overall"]["gt_thresh_ms"]
        for pname, (w0, w1) in (phase_windows or {}).items():
            sub = [p for p in pts if (w0 is None or p[0] >= w0) and (w1 is None or p[0] <= w1)]
            t_out[pname] = _summarize_pulses(sub, origin)
        result[track] = t_out

    return {
        "tracks": result,
        "gap_thresh_ms": gap_thresh_ms,
        "max_gap_ms": round(max_gap_overall, 3),
        "thresh_violations": total_thresh_violations,
        "passed": (bool(result) and total_thresh_violations == 0),
    }


class PerfettoSystraceSession:
    """Async background wrapper around `cam_diag.sh systrace` spanning multi-phase tests."""

    def __init__(self, duration_sec: int, trace_mask: str = "0x01D4"):
        self.duration_sec = max(1, int(duration_sec))
        self.trace_mask = str(trace_mask)
        self._proc = None
        self.trace_file = ""
        self.rc = -1
        self.ok = False
        self.error = ""

    def start(self) -> bool:
        if hasattr(os, "geteuid") and os.geteuid() != 0 and not os.access("/sys/kernel/tracing/trace_marker", os.W_OK):
            self.error = "Kernel ftrace .pftrace requires root (or writable /sys/kernel/tracing/trace_marker)"
            return False
        tracebox_bin = find_tracebox(ROOT_DIR)
        if not tracebox_bin:
            self.error = (
                f"tracebox not found in {os.path.join(ROOT_DIR, 'tools', 'tracebox')}, "
                f"{os.path.join(FALLBACK_CAMERA_ROOT, 'tools', 'tracebox')}, or PATH"
            )
            return False
        env = os.environ.copy()
        env["CAM_TRACEBOX_BIN"] = tracebox_bin
        self._proc = subprocess.Popen(
            ["bash", DIAG_SH, "systrace", str(self.duration_sec), self.trace_mask],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        return True

    def finish(self, timeout_extra: int = 30) -> dict:
        if self._proc is None:
            return {"ok": False, "rc": self.rc, "trace_file": "", "error": self.error}
        try:
            stdout, stderr = self._proc.communicate(timeout=self.duration_sec + timeout_extra)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            stdout, stderr = self._proc.communicate()
            self.error = "systrace timeout"
            self.rc = -1
            return {"ok": False, "rc": -1, "trace_file": "", "error": self.error}
        self.rc = self._proc.returncode
        trace_pat = re.compile(r"(/\S+/logs/trace/\S+\.(?:pftrace|json))")
        for line in ((stdout or "") + "\n" + (stderr or "")).splitlines():
            m = trace_pat.search(line)
            if m:
                self.trace_file = m.group(1)
        if self.rc == 0 and self.trace_file and os.path.isfile(self.trace_file) and os.path.getsize(self.trace_file) > 0:
            self.ok = True
        else:
            self.error = f"systrace rc={self.rc}" + (f": {(stderr or '')[-300:]}" if stderr else "")
        return {
            "ok": self.ok,
            "rc": self.rc,
            "trace_file": self.trace_file,
            "error": self.error,
        }


def sample_process_footprint(sample_sec: float = 0.5) -> dict:
    """Measure instantaneous CPU% and RSS/PSS/VmData for camera_preview_app & nvargus-daemon."""
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    app_pid = _find_pid("/bin/camera_preview_app", exact=False)
    argus_pid = _find_pid("nvargus-daemon", exact=True)

    t0 = time.monotonic()
    app_c0 = _read_proc_cpu_ticks(app_pid) if app_pid else 0
    argus_c0 = _read_proc_cpu_ticks(argus_pid) if argus_pid else 0
    time.sleep(max(0.1, sample_sec))
    dt = max(1e-3, time.monotonic() - t0)
    app_c1 = _read_proc_cpu_ticks(app_pid) if app_pid else 0
    argus_c1 = _read_proc_cpu_ticks(argus_pid) if argus_pid else 0

    app_cpu = ((app_c1 - app_c0) / clk_tck) / dt * 100.0 if app_pid else 0.0
    argus_cpu = ((argus_c1 - argus_c0) / clk_tck) / dt * 100.0 if argus_pid else 0.0

    app_smaps = _read_smaps_rollup_kb(app_pid) if app_pid else {}
    app_stat = _read_proc_status_kb(app_pid) if app_pid else {}
    argus_smaps = _read_smaps_rollup_kb(argus_pid) if argus_pid else {}
    argus_stat = _read_proc_status_kb(argus_pid) if argus_pid else {}

    app_rss_mb = round(app_smaps.get("Rss", app_stat.get("VmRSS", 0)) / 1024.0, 1)
    app_pss_mb = round(app_smaps.get("Pss", 0) / 1024.0, 1)
    app_priv_mb = round(app_smaps.get("Private_Dirty", 0) / 1024.0, 1)
    argus_rss_mb = round(argus_smaps.get("Rss", argus_stat.get("VmRSS", 0)) / 1024.0, 1)
    argus_pss_mb = round(argus_smaps.get("Pss", 0) / 1024.0, 1)

    return {
        "camera_preview_app": {
            "pid": app_pid,
            "cpu_pct": round(app_cpu, 1),
            "rss_mb": app_rss_mb,
            "pss_mb": app_pss_mb,
            "private_dirty_mb": app_priv_mb,
            "threads": app_stat.get("Threads", 0),
        },
        "nvargus_daemon": {
            "pid": argus_pid,
            "cpu_pct": round(argus_cpu, 1),
            "rss_mb": argus_rss_mb,
            "pss_mb": argus_pss_mb,
            "rss_anon_mb": round(argus_stat.get("RssAnon", 0) / 1024.0, 1),
            "vm_data_mb": round(argus_stat.get("VmData", 0) / 1024.0, 1),
            "swap_mb": round(argus_stat.get("VmSwap", 0) / 1024.0, 1),
            "threads": argus_stat.get("Threads", 0),
        },
        "total_camera_cpu_pct": round(app_cpu + argus_cpu, 1),
        "total_camera_rss_mb": round(app_rss_mb + argus_rss_mb, 1),
        "total_camera_pss_est_mb": round((app_pss_mb or app_rss_mb) + (argus_pss_mb or argus_rss_mb), 1),
    }


class TegrastatsMonitor:
    """Background Jetson Orin power monitor parsing tegrastats mW rails."""

    _RAIL_RE = re.compile(r"(VDD_IN|VDD_CPU_GPU_CV|VDD_SOC)\s+(\d+)mW/(\d+)mW")

    def __init__(self, interval_ms: int = 500):
        self.interval_ms = interval_ms
        self._proc = None
        self._thread = None
        self._samples = {"VDD_IN": [], "VDD_CPU_GPU_CV": [], "VDD_SOC": []}

    def __enter__(self):
        if shutil.which("tegrastats") is None:
            return self
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        return self

    def _reader(self):
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            for m in self._RAIL_RE.finditer(line):
                self._samples[m.group(1)].append(int(m.group(2)))

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=1)

    def summary(self) -> dict:
        out = {}
        for rail, vals in self._samples.items():
            if vals:
                out[rail] = {
                    "avg_mw": round(sum(vals) / len(vals), 1),
                    "max_mw": max(vals),
                    "samples": len(vals),
                }
        return out


class UmdLogWindow:
    """Captures only UMD log lines appended during a test window."""

    def __init__(self, log_dir: str = UMD_LOG_DIR):
        self.log_dir = log_dir
        self._path = None
        self._offset = 0
        self.lines = []

    def _latest_log(self):
        files = sorted(glob.glob(os.path.join(self.log_dir, "cam_umd_*.log")), key=os.path.getmtime)
        return files[-1] if files else None

    def __enter__(self):
        self._path = self._latest_log()
        if self._path and os.path.exists(self._path):
            self._offset = os.path.getsize(self._path)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        path = self._latest_log()
        if not path or not os.path.exists(path):
            return
        start = self._offset if path == self._path else 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            f.seek(start)
            self.lines = f.read().splitlines()

    def errors(self) -> list:
        return [ln for ln in self.lines if "[ERR]" in ln]

    def stalls(self) -> list:
        return [ln for ln in self.lines if "STALL" in ln or "unsignaled_deps" in ln]

    def drops(self) -> list:
        return [ln for ln in self.lines if "frame=-1 [DROP]" in ln]

    def req_id_neg1(self) -> list:
        pat = re.compile(r"\breq_?id\s*=\s*-1\b", re.IGNORECASE)
        return [ln for ln in self.lines if pat.search(ln)]

    def libargus_frame_gaps(self) -> list:
        return [ln for ln in self.lines if "LibArgus frame gap >25ms" in ln]


def capture_perfetto_summary(duration_sec: int = 4, trace_mask: str = "0x01D4") -> dict:
    """Run cam_diag.sh systrace and parse FPS & slice stats via test_trace_perf.py."""
    sys.path.insert(0, SCRIPT_DIR)
    import test_trace_perf as ttp  # noqa: E402

    if os.geteuid() != 0:
        return {
            "ok": False,
            "rc": -1,
            "note": "Kernel ftrace .pftrace requires root; run with sudo for full Perfetto capture",
        }
    tracebox_bin = find_tracebox(ROOT_DIR)
    if not tracebox_bin:
        return {
            "ok": False,
            "rc": -1,
            "error": (
                f"tracebox not found in {os.path.join(ROOT_DIR, 'tools', 'tracebox')}, "
                f"{os.path.join(FALLBACK_CAMERA_ROOT, 'tools', 'tracebox')}, or PATH"
            ),
        }
    env = os.environ.copy()
    env["CAM_TRACEBOX_BIN"] = tracebox_bin
    res = subprocess.run(
        ["bash", DIAG_SH, "systrace", str(duration_sec), trace_mask],
        capture_output=True,
        text=True,
        env=env,
        timeout=duration_sec + 25,
    )
    trace_file = None
    trace_pat = re.compile(r"(/\S+/logs/trace/\S+\.(?:pftrace|json))")
    for line in (res.stdout + "\n" + res.stderr).splitlines():
        m = trace_pat.search(line)
        if m:
            trace_file = m.group(1)
    if res.returncode != 0:
        return {
            "ok": False,
            "rc": res.returncode,
            "trace_file": trace_file or "",
            "error": f"cam_diag.sh systrace exited with rc={res.returncode}",
            "stderr": (res.stderr or "")[-400:],
        }
    if not trace_file or not os.path.exists(trace_file) or os.path.getsize(trace_file) == 0:
        return {
            "ok": False,
            "rc": res.returncode,
            "trace_file": trace_file or "",
            "error": "trace file not produced or empty",
        }
    if not trace_file.endswith(".pftrace"):
        return {
            "ok": False,
            "rc": res.returncode,
            "trace_file": trace_file,
            "format": "json",
            "error": "expected binary .pftrace trace, got non-pftrace fallback",
        }

    raw_counters, raw_slices = ttp.parse_pftrace_atrace(trace_file)

    counters = {}
    for ts_us, name, val in raw_counters:
        counters.setdefault(name, []).append((ts_us, val))
    slices = {}
    open_s = {}
    for ts_us, tid, ph, name in raw_slices:
        if ph == "B":
            open_s.setdefault(tid, []).append((name, ts_us))
        elif ph == "E" and open_s.get(tid):
            sname, t0 = open_s[tid].pop()
            slices.setdefault(sname, []).append(ts_us - t0)
    fps_summary = {}
    for name in (
        "CAM0_Wide_Frame",
        "CAM1_Tele_Frame",
        "MasterCam_Frame",
        "UMD_FrameOut",
        "LocalPreview_Frame",
    ):
        pts = counters.get(name, [])
        # Count rising needle pulses (val > 0)
        pulses = [ts for ts, val in pts if val > 0]
        if len(pulses) >= 2:
            span_s = max(1e-6, (pulses[-1] - pulses[0]) / 1e6)
            fps_summary[name] = round((len(pulses) - 1) / span_s, 1)
        else:
            fps_summary[name] = 0.0

    slice_summary = {}
    for sname in ("CHI::ProcessRequest", "CHI::ProcessResult", "CamPipeline::Dispatch", "FrameSync::Evaluate"):
        durs = sorted(slices.get(sname, []))
        if durs:
            p95 = durs[int(0.95 * (len(durs) - 1))]
            slice_summary[sname] = {
                "count": len(durs),
                "avg_ms": round(sum(durs) / len(durs) / 1000.0, 3),
                "p95_ms": round(p95 / 1000.0, 3),
                "max_ms": round(durs[-1] / 1000.0, 3),
            }

    return {
        "ok": True,
        "rc": res.returncode,
        "trace_file": trace_file,
        "format": "pftrace",
        "fps": fps_summary,
        "slices": slice_summary,
    }
