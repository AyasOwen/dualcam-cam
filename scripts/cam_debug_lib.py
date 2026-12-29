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
import multiprocessing
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_CAMERA_ROOT = "/home/aa/Camera"
FALLBACK_CAMERA_ROOT = DEFAULT_CAMERA_ROOT
TRACE_DIR = os.path.join(ROOT_DIR, "logs", "trace")
DIAG_SH = os.path.join(SCRIPT_DIR, "cam_diag.sh")
# Pin optional Perfetto/tracebox onto non-render, non-sensor cores {0,4,5} on 6-core Orin Nano
# (keeping Core 1 dedicated to CHI_PrevRender and Cores 2/3 dedicated to CAM0/1 KMD capture).
DEFAULT_TRACEBOX_CPUS = "0,4,5"


def _read_proc_cwd(pid: int) -> str:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return ""


def _parse_app_cmdline_paths(cmdline: list, cwd: str = "") -> tuple:
    """Extract (--config, --log-dir) overrides from a camera_preview_app argv list."""
    cfg_path = ""
    log_dir = ""
    i = 1
    while i < len(cmdline or []):
        arg = str(cmdline[i])
        if arg == "--config" and i + 1 < len(cmdline):
            cfg_path = str(cmdline[i + 1])
            i += 2
            continue
        if arg.startswith("--config="):
            cfg_path = arg.split("=", 1)[1]
        elif arg == "--log-dir" and i + 1 < len(cmdline):
            log_dir = str(cmdline[i + 1])
            i += 2
            continue
        elif arg.startswith("--log-dir="):
            log_dir = arg.split("=", 1)[1]
        i += 1
    if cfg_path and not os.path.isabs(cfg_path) and cwd:
        cfg_path = os.path.abspath(os.path.join(cwd, cfg_path))
    if log_dir and not os.path.isabs(log_dir) and cwd:
        log_dir = os.path.abspath(os.path.join(cwd, log_dir))
    return cfg_path, log_dir


def resolve_app_runtime_paths(
    env: dict = None,
    cmdline: list = None,
    proc_cwd: str = "",
    probe_proc: bool = True,
    fallback_root: str = FALLBACK_CAMERA_ROOT,
    repo_root: str = ROOT_DIR,
) -> dict:
    """Resolve the active camera_preview_app config file and UMD log directory.

    Precedence (config / UMD log dir independently):
      1. Explicit env override: CAM_CFG_FILE / CAM_UMD_LOG_DIR
      2. Explicit env app root: CAM_APP_ROOT
      3. Running camera_preview_app argv: --config / --log-dir
      4. Default app root (/home/aa/Camera) when present (matches app C++ defaults)
      5. Local repo/worktree root fallback
    """
    env_map = os.environ if env is None else env
    env_cfg = str(env_map.get("CAM_CFG_FILE", "") or "").strip()
    env_umd = str(env_map.get("CAM_UMD_LOG_DIR", "") or "").strip()
    env_root = str(env_map.get("CAM_APP_ROOT", "") or "").strip()

    proc_cmdline = cmdline
    cwd = proc_cwd
    if proc_cmdline is None and probe_proc and not env_root and (not env_cfg or not env_umd):
        pid = _find_pid("camera_preview_app", exact=True) or _find_pid("/bin/camera_preview_app", exact=False)
        if pid:
            proc_cmdline = _read_proc_cmdline(pid)
            if not cwd:
                cwd = _read_proc_cwd(pid)

    proc_cfg, proc_log_dir = _parse_app_cmdline_paths(proc_cmdline or [], cwd)

    fb_abs = os.path.abspath(fallback_root) if fallback_root else ""
    repo_abs = os.path.abspath(repo_root) if repo_root else ROOT_DIR
    fb_cfg = os.path.join(fb_abs, "config", "cam_override_settings.txt") if fb_abs else ""
    fb_umd = os.path.join(fb_abs, "logs", "umd") if fb_abs else ""

    if env_cfg:
        cfg_file = os.path.abspath(env_cfg)
        cfg_src = "env:CAM_CFG_FILE"
    elif env_root:
        cfg_file = os.path.join(os.path.abspath(env_root), "config", "cam_override_settings.txt")
        cfg_src = "env:CAM_APP_ROOT"
    elif proc_cfg:
        cfg_file = os.path.abspath(proc_cfg)
        cfg_src = "proc:--config"
    elif fb_cfg and os.path.isfile(fb_cfg):
        cfg_file = fb_cfg
        cfg_src = "default_app_root"
    else:
        cfg_file = os.path.join(repo_abs, "config", "cam_override_settings.txt")
        cfg_src = "repo_root"

    if env_umd:
        umd_log_dir = os.path.abspath(env_umd)
        umd_src = "env:CAM_UMD_LOG_DIR"
    elif env_root:
        umd_log_dir = os.path.join(os.path.abspath(env_root), "logs", "umd")
        umd_src = "env:CAM_APP_ROOT"
    elif proc_log_dir:
        norm_ld = os.path.abspath(proc_log_dir)
        umd_log_dir = norm_ld if os.path.basename(norm_ld) == "umd" else os.path.join(norm_ld, "umd")
        umd_src = "proc:--log-dir"
    elif fb_umd and (os.path.isdir(fb_umd) or (fb_cfg and os.path.isfile(fb_cfg))):
        umd_log_dir = fb_umd
        umd_src = "default_app_root"
    else:
        umd_log_dir = os.path.join(repo_abs, "logs", "umd")
        umd_src = "repo_root"

    app_root = (
        os.path.abspath(env_root)
        if env_root
        else (fb_abs if (cfg_src == "default_app_root" or umd_src == "default_app_root") else repo_abs)
    )
    return {
        "app_root": app_root,
        "cfg_file": cfg_file,
        "umd_log_dir": umd_log_dir,
        "cfg_source": cfg_src,
        "umd_log_source": umd_src,
    }


def resolve_cfg_file(**kwargs) -> str:
    return resolve_app_runtime_paths(**kwargs)["cfg_file"]


def resolve_umd_log_dir(**kwargs) -> str:
    return resolve_app_runtime_paths(**kwargs)["umd_log_dir"]


_INIT_RUNTIME_PATHS = resolve_app_runtime_paths(probe_proc=False)
CFG_FILE = _INIT_RUNTIME_PATHS["cfg_file"]
UMD_LOG_DIR = _INIT_RUNTIME_PATHS["umd_log_dir"]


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


def build_tracebox_command(
    cmd: list,
    cpus: str = DEFAULT_TRACEBOX_CPUS,
    taskset_bin: str = None,
) -> list:
    """Wrap a tracebox / systrace command with `taskset -c <cpus>` (default: 0,4,5)
    to avoid Core 1 (CHI_PrevRender) and Cores 2/3 (CAM0_Wide_KMD / CAM1_Tele_KMD).
    """
    argv = [str(x) for x in (cmd or [])]
    if not argv:
        return argv
    cpu_list = str(cpus or "").strip()
    if not cpu_list:
        return argv
    ts_bin = shutil.which("taskset") if taskset_bin is None else taskset_bin
    if not ts_bin:
        return argv
    return [ts_bin, "-c", cpu_list] + argv


def build_systrace_cmd(
    duration_sec: int,
    trace_mask: str = "0x01D4",
    cpus: str = DEFAULT_TRACEBOX_CPUS,
    taskset_bin: str = None,
) -> list:
    """Build the `cam_diag.sh systrace` invocation pinned to `cpus` (default: 0,4,5)."""
    base_cmd = ["bash", DIAG_SH, "systrace", str(max(1, int(duration_sec))), str(trace_mask)]
    return build_tracebox_command(base_cmd, cpus=cpus, taskset_bin=taskset_bin)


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

    def request_raw(self, path: str, timeout: float = None) -> tuple:
        """Issue GET and return (status_code, body_text, parsed_json_or_none, lat_ms) without raising on 4xx/5xx."""
        t0 = time.monotonic()
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                status = int(getattr(resp, "status", 200))
                text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            status = int(err.code)
            try:
                text = err.read().decode("utf-8", errors="replace")
            except Exception:
                text = str(err)
        lat_ms = (time.monotonic() - t0) * 1000.0
        parsed = None
        if text.strip():
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
        return status, text, parsed, lat_ms

    def format_query(self, params: dict = None) -> tuple:
        q = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self.request_raw(f"/format{q}")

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

    def __init__(self, updates: dict, http: CamHttpClient = None, cfg_path: str = None):
        self.updates = updates or {}
        self.http = http or CamHttpClient()
        self.cfg_path = cfg_path if cfg_path else resolve_cfg_file()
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
    max_p99_overall = 0.0
    total_gt_22ms = 0
    total_thresh_violations = 0
    for track in tracks:
        pts = pulses_by_track.get(track, [])
        if not pts:
            continue
        pts.sort(key=lambda x: x[0])
        origin = pts[0][0]
        t_out = {"overall": _summarize_pulses(pts, origin)}
        max_gap_overall = max(max_gap_overall, t_out["overall"]["max_ms"])
        max_p99_overall = max(max_p99_overall, t_out["overall"]["p99_ms"])
        total_gt_22ms += t_out["overall"]["gt_22ms"]
        total_thresh_violations += t_out["overall"]["gt_thresh_ms"]
        for pname, (w0, w1) in (phase_windows or {}).items():
            sub = [p for p in pts if (w0 is None or p[0] >= w0) and (w1 is None or p[0] <= w1)]
            t_out[pname] = _summarize_pulses(sub, origin)
        result[track] = t_out

    return {
        "tracks": result,
        "gap_thresh_ms": gap_thresh_ms,
        "max_gap_ms": round(max_gap_overall, 3),
        "p99_ms": round(max_p99_overall, 3),
        "gt_22ms": total_gt_22ms,
        "thresh_violations": total_thresh_violations,
        "passed": (bool(result) and total_thresh_violations == 0),
    }


class PerfettoSystraceSession:
    """Async background wrapper around `cam_diag.sh systrace` spanning multi-phase tests."""

    def __init__(
        self,
        duration_sec: int,
        trace_mask: str = "0x01D4",
        tracebox_cpus: str = DEFAULT_TRACEBOX_CPUS,
    ):
        self.duration_sec = max(1, int(duration_sec))
        self.trace_mask = str(trace_mask)
        self.tracebox_cpus = str(tracebox_cpus or "").strip()
        self.command = []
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
        runtime_paths = resolve_app_runtime_paths()
        env = os.environ.copy()
        env["CAM_TRACEBOX_BIN"] = tracebox_bin
        env["CAM_CFG_FILE"] = runtime_paths["cfg_file"]
        env["CAM_UMD_LOG_DIR"] = runtime_paths["umd_log_dir"]
        if self.tracebox_cpus:
            env["CAM_TRACEBOX_CPUS"] = self.tracebox_cpus
        self.command = build_systrace_cmd(
            duration_sec=self.duration_sec,
            trace_mask=self.trace_mask,
            cpus=self.tracebox_cpus,
        )
        self._proc = subprocess.Popen(
            self.command,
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

    def __init__(self, log_dir: str = None):
        self.log_dir = log_dir if log_dir else resolve_umd_log_dir()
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


def capture_perfetto_summary(
    duration_sec: int = 4,
    trace_mask: str = "0x01D4",
    tracebox_cpus: str = DEFAULT_TRACEBOX_CPUS,
) -> dict:
    """Run cam_diag.sh systrace (pinned to tracebox_cpus) and parse FPS & slice stats via test_trace_perf.py."""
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
    runtime_paths = resolve_app_runtime_paths()
    env = os.environ.copy()
    env["CAM_TRACEBOX_BIN"] = tracebox_bin
    env["CAM_CFG_FILE"] = runtime_paths["cfg_file"]
    env["CAM_UMD_LOG_DIR"] = runtime_paths["umd_log_dir"]
    cpu_list = str(tracebox_cpus or "").strip()
    if cpu_list:
        env["CAM_TRACEBOX_CPUS"] = cpu_list
    cmd = build_systrace_cmd(duration_sec=duration_sec, trace_mask=trace_mask, cpus=cpu_list)
    res = subprocess.run(
        cmd,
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
        "tracebox_cpus": cpu_list,
        "fps": fps_summary,
        "slices": slice_summary,
    }


# ---------------------------------------------------------------------------
# Consolidated Harness Primitives (shared by cam_load_test.py & scripts/cts/)
# ---------------------------------------------------------------------------

DEFAULT_FRAME_TRACKS = (
    "CAM0_Wide_Frame",
    "CAM1_Tele_Frame",
    "MasterCam_Frame",
    "UMD_FrameOut",
    "LocalPreview_Frame",
)

_REQ_ID_NEG1_RE = re.compile(r"\breq_?id\s*=\s*-1\b", re.IGNORECASE)
_GAP_GT_25MS_RE = re.compile(
    r"(?:LibArgus frame gap >25ms|\bdt_ms\s*=\s*(?:2[5-9]|[3-9]\d|\d{3,}))",
    re.IGNORECASE,
)
_CFG_TRACE_RE = re.compile(r"^\s*traceMask\s*=\s*([^;#\s]+)", re.IGNORECASE | re.MULTILINE)
_CFG_VERB_RE = re.compile(r"^\s*umdVerboseMask\s*=\s*([^;#\s]+)", re.IGNORECASE | re.MULTILINE)
_TSC_FLAG_RE = re.compile(r"\btsc\s*=\s*([01])\b", re.IGNORECASE)
_SOF_TS_RE = re.compile(
    r"(?:sensor[_-]?id\s*=\s*(\d+))?.*?\b(?:tsc_)?sof_(ns|us)\s*=\s*(\d+)\b",
    re.IGNORECASE,
)
_LOG_DT_MS_RE = re.compile(r"\bdt_ms\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def find_camera_app_pids() -> list:
    """Return running camera_preview_app PIDs (excluding current process)."""
    pids = []
    self_pid = os.getpid()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return pids
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid:
            continue
        cmdline = _read_proc_cmdline(pid)
        argv0 = os.path.basename(cmdline[0]) if cmdline else ""
        if argv0 == "camera_preview_app":
            pids.append(pid)
    return pids


def probe_camera_processes() -> dict:
    """Probe running camera_preview_app and nvargus-daemon PIDs without mutating state."""
    app_pid = _find_pid("camera_preview_app", exact=True) or _find_pid("/bin/camera_preview_app", exact=False)
    argus_pid = _find_pid("nvargus-daemon", exact=True)
    return {
        "camera_preview_app": {"pid": app_pid, "running": app_pid > 0},
        "nvargus_daemon": {"pid": argus_pid, "running": argus_pid > 0},
    }


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
    """Return True if TCP host:port accepts connections."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        return s.connect_ex((host, int(port))) == 0


def verify_override_config_clean(cfg_text: str) -> tuple:
    """Verify traceMask and umdVerboseMask are both zero in cam_override_settings.txt."""
    issues = []
    m_tr = _CFG_TRACE_RE.search(cfg_text)
    if m_tr:
        try:
            if int(m_tr.group(1), 0) != 0:
                issues.append(f"traceMask={m_tr.group(1)}")
        except ValueError:
            issues.append(f"traceMask={m_tr.group(1)}")
    m_vb = _CFG_VERB_RE.search(cfg_text)
    if m_vb:
        try:
            if int(m_vb.group(1), 0) != 0:
                issues.append(f"umdVerboseMask={m_vb.group(1)}")
        except ValueError:
            issues.append(f"umdVerboseMask={m_vb.group(1)}")
    return (len(issues) == 0), issues


def scan_umd_log_lines(lines: list) -> dict:
    """Scan UMD log lines for errors, warnings, req_id=-1, drops, stalls, gaps, and TSC flags."""
    buckets = {
        "err": [],
        "warn": [],
        "req_id_neg1": [],
        "timeout_continue": [],
        "deadline_exceeded": [],
        "gap_gt_25ms": [],
        "stalls": [],
        "drops": [],
    }
    tsc_enabled = 0
    tsc_disabled = 0
    for ln in lines or []:
        if "[ERR]" in ln:
            buckets["err"].append(ln)
        if "[WARN]" in ln:
            buckets["warn"].append(ln)
        if _REQ_ID_NEG1_RE.search(ln):
            buckets["req_id_neg1"].append(ln)
        if "TIMEOUT_CONTINUE" in ln:
            buckets["timeout_continue"].append(ln)
        if "DEADLINE_EXCEEDED" in ln:
            buckets["deadline_exceeded"].append(ln)
        if _GAP_GT_25MS_RE.search(ln):
            buckets["gap_gt_25ms"].append(ln)
        if "STALL" in ln or "unsignaled_deps" in ln:
            buckets["stalls"].append(ln)
        if "frame=-1 [DROP]" in ln:
            buckets["drops"].append(ln)
        for m in _TSC_FLAG_RE.finditer(ln):
            if m.group(1) == "1":
                tsc_enabled += 1
            else:
                tsc_disabled += 1
    counts = {k: len(v) for k, v in buckets.items()}
    counts["tsc_enabled"] = tsc_enabled
    counts["tsc_disabled"] = tsc_disabled
    return {
        "total_lines": len(lines or []),
        "counts": counts,
        "samples": {k: v[:5] for k, v in buckets.items() if v},
    }


def check_tsc_sof_monotonicity(
    log_lines: list = None,
    trace_counters: list = None,
    tracks: tuple = DEFAULT_FRAME_TRACKS,
) -> dict:
    """Verify HW TSC SOF enablement (tsc=1, zero tsc=0) and timestamp/sequence monotonicity."""
    tsc_enabled = 0
    tsc_disabled = 0
    last_sof_by_sensor = {}
    sof_regressions = []

    for idx, ln in enumerate(log_lines or [], start=1):
        for m in _TSC_FLAG_RE.finditer(ln):
            if m.group(1) == "1":
                tsc_enabled += 1
            else:
                tsc_disabled += 1
        m_sof = _SOF_TS_RE.search(ln)
        if m_sof:
            sensor_key = m_sof.group(1) or "default"
            unit = m_sof.group(2).lower()
            raw_val = int(m_sof.group(3))
            val_ns = raw_val * 1000 if unit == "us" else raw_val
            prev_ns = last_sof_by_sensor.get(sensor_key)
            if prev_ns is not None and val_ns <= prev_ns:
                sof_regressions.append(
                    {"line": idx, "sensor": sensor_key, "prev_ns": prev_ns, "cur_ns": val_ns}
                )
            last_sof_by_sensor[sensor_key] = val_ns

    track_set = set(tracks)
    track_regressions = {}
    last_ts = {}
    last_seq = {}
    for ts_us, name, val in trace_counters or []:
        if name not in track_set or val <= 0:
            continue
        ts_val = float(ts_us)
        seq_val = int(val)
        if name in last_ts and ts_val < last_ts[name]:
            track_regressions.setdefault(name, []).append(
                {"kind": "ts_regression", "prev_us": last_ts[name], "cur_us": ts_val}
            )
        if name in last_seq and seq_val <= last_seq[name]:
            track_regressions.setdefault(name, []).append(
                {"kind": "seq_non_monotonic", "prev_seq": last_seq[name], "cur_seq": seq_val}
            )
        last_ts[name] = ts_val
        last_seq[name] = seq_val

    track_monotonic_ok = (len(track_regressions) == 0)
    passed = (tsc_disabled == 0) and (len(sof_regressions) == 0) and track_monotonic_ok
    return {
        "passed": passed,
        "tsc_enabled_count": tsc_enabled,
        "tsc_disabled_count": tsc_disabled,
        "sof_regression_count": len(sof_regressions),
        "sof_regressions": sof_regressions[:10],
        "track_monotonic_ok": track_monotonic_ok,
        "track_regressions": {k: v[:5] for k, v in track_regressions.items()},
    }


def parse_trace_atrace(trace_file: str) -> tuple:
    """Parse Perfetto .pftrace or fallback .json atrace counters and slices."""
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    import test_trace_perf as ttp  # noqa: E402

    if trace_file.endswith(".pftrace"):
        return ttp.parse_pftrace_atrace(trace_file)
    return ttp.parse_json_atrace(trace_file)


def analyze_frame_intervals(
    counters: list,
    tracks: tuple = DEFAULT_FRAME_TRACKS,
    gap_thresh_ms: float = 22.0,
) -> dict:
    """Analyze overall per-track frame intervals and timestamp/sequence monotonicity."""
    gap_report = analyze_recording_phase_gaps(
        counters, phase_windows={}, tracks=tracks, gap_thresh_ms=gap_thresh_ms
    )
    mono = check_tsc_sof_monotonicity(log_lines=[], trace_counters=counters, tracks=tracks)
    gap_report["monotonic"] = mono
    gap_report["passed"] = bool(gap_report.get("passed", False) and mono["track_monotonic_ok"])
    return gap_report


def analyze_lightweight_frame_timestamps(
    log_lines: list = None,
    timestamps_ms: dict = None,
    stats_samples: list = None,
    gap_thresh_ms: float = 22.0,
) -> dict:
    """Lightweight trace-free frame-interval & log-gap analyzer (Android Camera CTS style).

    Evaluates MaxGap / P99 / >22ms / >gap_thresh_ms without launching Perfetto/tracebox by combining:
      1. Explicit per-frame timestamp arrays (`timestamps_ms`: track -> [t_ms, ...])
      2. UMD log HW TSC SOF timestamps (`sof_ns=...` / `sof_us=...`) per sensor
      3. UMD log frame-gap warnings (`LibArgus frame gap >25ms` / `dt_ms=<float>`)
      4. Optional live `/stats` polling snapshots (`wideFps`, `localPreviewFps`, `localPreviewFrames`)
    """
    series_by_track = {}
    for name, vals in (timestamps_ms or {}).items():
        pts = [float(v) for v in (vals or [])]
        if pts:
            series_by_track[str(name)] = pts

    sof_by_sensor = {}
    logged_gaps_ms = []
    untagged_argus_gaps = 0
    for ln in log_lines or []:
        m_sof = _SOF_TS_RE.search(ln)
        if m_sof:
            sensor_key = m_sof.group(1) or "default"
            unit = m_sof.group(2).lower()
            raw_val = int(m_sof.group(3))
            ts_ms = raw_val / 1e6 if unit == "ns" else raw_val / 1e3
            sof_by_sensor.setdefault(sensor_key, []).append(ts_ms)
        dt_matches = [float(m.group(1)) for m in _LOG_DT_MS_RE.finditer(ln)]
        if dt_matches:
            logged_gaps_ms.extend(dt_matches)
        elif "LibArgus frame gap >25ms" in ln:
            untagged_argus_gaps += 1

    for sensor_key, pts in sof_by_sensor.items():
        track_name = f"sensor_{sensor_key}_sof"
        if track_name not in series_by_track:
            series_by_track[track_name] = pts

    track_stats = {}
    max_gap_ms = 0.0
    max_p99_ms = 0.0
    total_gt_22ms = 0
    total_gt_thresh = 0
    best_track_fps = None

    for track_name, pts in series_by_track.items():
        n = len(pts)
        if n < 2:
            continue
        gaps = [pts[i] - pts[i - 1] for i in range(1, n)]
        pos_gaps = sorted(g for g in gaps if g >= 0.0)
        if not pos_gaps:
            continue
        span_s = max(1e-6, (pts[-1] - pts[0]) / 1000.0)
        avg_ms = sum(pos_gaps) / len(pos_gaps)
        p50 = _pct_sorted(pos_gaps, 0.50)
        p95 = _pct_sorted(pos_gaps, 0.95)
        p99 = _pct_sorted(pos_gaps, 0.99)
        tmax = pos_gaps[-1]
        gt_22 = sum(1 for v in pos_gaps if v > 22.0)
        gt_th = sum(1 for v in pos_gaps if v > gap_thresh_ms)
        fps = round((n - 1) / span_s, 2)
        track_stats[track_name] = {
            "frames": n,
            "gap_count": len(pos_gaps),
            "avg_ms": round(avg_ms, 3),
            "fps": fps,
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "max_ms": round(tmax, 3),
            "gt_18p5ms": sum(1 for v in pos_gaps if v > 18.5),
            "gt_20ms": sum(1 for v in pos_gaps if v > 20.0),
            "gt_22ms": gt_22,
            "gt_25ms": sum(1 for v in pos_gaps if v > 25.0),
            "gt_thresh_ms": gt_th,
        }
        max_gap_ms = max(max_gap_ms, tmax)
        max_p99_ms = max(max_p99_ms, p99)
        total_gt_22ms += gt_22
        total_gt_thresh += gt_th
        if best_track_fps is None:
            best_track_fps = fps

    logged_gt_22ms = sum(1 for v in logged_gaps_ms if v > 22.0) + untagged_argus_gaps
    logged_gt_thresh = sum(1 for v in logged_gaps_ms if v > gap_thresh_ms) + untagged_argus_gaps
    if logged_gaps_ms:
        sorted_logged = sorted(logged_gaps_ms)
        max_gap_ms = max(max_gap_ms, sorted_logged[-1])
        if max_p99_ms == 0.0:
            max_p99_ms = _pct_sorted(sorted_logged, 0.99)
    total_gt_22ms += logged_gt_22ms
    total_gt_thresh += logged_gt_thresh

    stats_summary = {}
    if stats_samples:
        wide_fps_vals = [float(s["wideFps"]) for s in stats_samples if s.get("wideFps") is not None]
        lp_fps_vals = [float(s["localPreviewFps"]) for s in stats_samples if s.get("localPreviewFps") is not None]
        poll_periods_ms = []
        for i in range(1, len(stats_samples)):
            prev_s = stats_samples[i - 1]
            cur_s = stats_samples[i]
            if (
                prev_s.get("boottime_ms") is not None
                and cur_s.get("boottime_ms") is not None
                and prev_s.get("localPreviewFrames") is not None
                and cur_s.get("localPreviewFrames") is not None
            ):
                dt = float(cur_s["boottime_ms"]) - float(prev_s["boottime_ms"])
                df = int(cur_s["localPreviewFrames"]) - int(prev_s["localPreviewFrames"])
                if dt > 0.0 and df > 0:
                    poll_periods_ms.append(dt / df)
        sorted_pp = sorted(poll_periods_ms)
        primary_stats_fps = None
        if wide_fps_vals:
            primary_stats_fps = round(wide_fps_vals[-1], 2)
        elif lp_fps_vals:
            primary_stats_fps = round(lp_fps_vals[-1], 2)
        stats_summary = {
            "samples": len(stats_samples),
            "primary_fps": primary_stats_fps,
            "avg_wide_fps": round(sum(wide_fps_vals) / len(wide_fps_vals), 2) if wide_fps_vals else None,
            "min_wide_fps": round(min(wide_fps_vals), 2) if wide_fps_vals else None,
            "avg_local_preview_fps": round(sum(lp_fps_vals) / len(lp_fps_vals), 2) if lp_fps_vals else None,
            "poll_period_avg_ms": round(sum(sorted_pp) / len(sorted_pp), 3) if sorted_pp else 0.0,
            "poll_period_p99_ms": round(_pct_sorted(sorted_pp, 0.99), 3) if sorted_pp else 0.0,
            "poll_period_max_ms": round(sorted_pp[-1], 3) if sorted_pp else 0.0,
        }
        if max_p99_ms == 0.0 and sorted_pp:
            max_p99_ms = stats_summary["poll_period_p99_ms"]
        if max_gap_ms == 0.0 and sorted_pp:
            max_gap_ms = stats_summary["poll_period_max_ms"]

    primary_fps = (
        stats_summary.get("primary_fps")
        if stats_summary.get("primary_fps") is not None
        else best_track_fps
    )
    return {
        "source": "lightweight",
        "gap_thresh_ms": float(gap_thresh_ms),
        "primary_fps": primary_fps,
        "max_gap_ms": round(max_gap_ms, 3),
        "p99_ms": round(max_p99_ms, 3),
        "gt_22ms": total_gt_22ms,
        "thresh_violations": total_gt_thresh,
        "tracks": track_stats,
        "logged_gaps_ms": [round(v, 3) for v in logged_gaps_ms[:10]],
        "stats_summary": stats_summary,
        "passed": (total_gt_thresh == 0),
    }


def run_perfetto_strict_gate(trace_file: str, gap_thresh_ms: float = 22.0) -> dict:
    """Invoke cam_trace_analyzer.py --strict on a captured .pftrace/.json trace file."""
    analyzer = os.path.join(SCRIPT_DIR, "cam_trace_analyzer.py")
    env = os.environ.copy()
    env["CAM_UMD_LOG_DIR"] = resolve_umd_log_dir()
    res = subprocess.run(
        [
            sys.executable,
            analyzer,
            "--file",
            trace_file,
            "--strict",
            "--gap-thresh-ms",
            str(gap_thresh_ms),
            "--log",
            "auto",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    parsed = {}
    if res.stdout.strip():
        try:
            parsed = json.loads(res.stdout)
        except json.JSONDecodeError:
            parsed = {"raw_stdout": res.stdout[-600:]}
    strict_blk = parsed.get("strict", {}) if isinstance(parsed, dict) else {}
    return {
        "rc": res.returncode,
        "passed": (res.returncode == 0 and bool(strict_blk.get("passed", False))),
        "gap_thresh_ms": gap_thresh_ms,
        "violation_count": strict_blk.get("violation_count", -1),
        "max_gap_ms": strict_blk.get("max_gap_ms", 0.0),
        "violated_tracks": strict_blk.get("violated_tracks", []),
        "violations": strict_blk.get("violations", [])[:10],
        "frames": parsed.get("frames", {}) if isinstance(parsed, dict) else {},
        "stderr": (res.stderr or "")[-400:],
    }


def summarize_memory_samples(samples: list) -> dict:
    """Summarize baseline -> peak -> post RSS/PSS series and verify smaps_rollup provenance."""
    if not samples:
        return {}
    base_m = samples[0]
    post_m = samples[-1]
    peak_rss = max(float(m.get("tot_rss_mb", 0.0)) for m in samples)
    peak_pss = max(float(m.get("tot_pss_mb", 0.0)) for m in samples)
    base_pss = float(base_m.get("tot_pss_mb", 0.0))
    post_pss = float(post_m.get("tot_pss_mb", 0.0))

    sources = set()
    smaps_ok = True
    for m in samples:
        for proc_key in ("app", "argus"):
            info = m.get(proc_key) or {}
            src = info.get("source", "not_running")
            sources.add(src)
            if info.get("pid", 0) and src != "smaps_rollup":
                smaps_ok = False

    return {
        "samples": len(samples),
        "baseline_rss_mb": round(float(base_m.get("tot_rss_mb", 0.0)), 2),
        "baseline_pss_mb": round(base_pss, 2),
        "peak_rss_mb": round(peak_rss, 2),
        "peak_pss_mb": round(peak_pss, 2),
        "post_rss_mb": round(float(post_m.get("tot_rss_mb", 0.0)), 2),
        "post_pss_mb": round(post_pss, 2),
        "peak_delta_pss_mb": round(peak_pss - base_pss, 2),
        "rebound_delta_pss_mb": round(post_pss - base_pss, 2),
        "sources": sorted(sources),
        "smaps_rollup_verified": smaps_ok,
    }


def wait_for_power_mode(http: CamHttpClient, expected: str, timeout_s: float = 3.0) -> tuple:
    """Poll /stats until SensorPowerMode matches expected or timeout expires."""
    t0 = time.monotonic()
    last_st = {}
    while time.monotonic() - t0 < timeout_s:
        last_st = http.stats()
        if str(last_st.get("mode", "")) == expected:
            return True, round((time.monotonic() - t0) * 1000.0, 1), last_st
        time.sleep(0.08)
    return False, round((time.monotonic() - t0) * 1000.0, 1), last_st


def wait_recording_finalized(http: CamHttpClient, mode: str, timeout_sec: float = 5.0) -> tuple:
    """Poll recording state until async DropPageCache/fclose finalization reaches IDLE."""
    t0 = time.monotonic()
    deadline = t0 + max(0.2, timeout_sec)
    last_resp = {}
    while time.monotonic() < deadline:
        try:
            if mode == "finished":
                resp, _ = http.local_preview()
                last_resp = resp
                state = str(resp.get("recordingState", "")).upper()
                finalizing = bool(resp.get("finalizing", False))
                recording = bool(resp.get("recording", False))
                if not finalizing and not recording and state in ("", "IDLE"):
                    return True, round((time.monotonic() - t0) * 1000.0, 2), last_resp
            else:
                resp, _ = http.video_status()
                last_resp = resp
                state = str(resp.get("recordingState", "")).upper()
                finalizing = bool(resp.get("finalizing", False))
                if not finalizing and state in ("", "IDLE"):
                    return True, round((time.monotonic() - t0) * 1000.0, 2), last_resp
        except Exception:
            pass
        time.sleep(0.025)
    return False, round((time.monotonic() - t0) * 1000.0, 2), last_resp


def extract_video_prefix(resp: dict) -> str:
    return (resp or {}).get("outputPrefix") or (resp or {}).get("prefix") or ""


def cleanup_video_files(prefix: str) -> list:
    """Remove all files matching prefix* and return list of removed paths."""
    removed = []
    if not prefix:
        return removed
    for p in glob.glob(prefix + "*"):
        try:
            if os.path.isfile(p) or os.path.islink(p):
                os.remove(p)
                removed.append(p)
        except OSError:
            pass
    return removed


def restore_sudo_ownership(path: str) -> bool:
    """When running under sudo (SUDO_UID/SUDO_GID set), chown path back to the invoking user."""
    if not path or not os.path.exists(path) or not hasattr(os, "chown"):
        return False
    uid_raw = os.environ.get("SUDO_UID", "").strip()
    gid_raw = os.environ.get("SUDO_GID", "").strip()
    if not uid_raw or not gid_raw:
        return False
    try:
        uid = int(uid_raw)
        gid = int(gid_raw)
        if uid < 0 or gid < 0:
            return False
        os.chown(path, uid, gid)
        return True
    except (ValueError, OSError):
        return False


def make_unique_artifact_path(output_dir: str, stem: str, ext: str = ".json") -> str:
    """Build a collision-free artifact path (<stem>_<YYYYMMDD_HHMMSS>_pid<pid><ext>)."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    suffix = ext if ext.startswith(".") else f".{ext}"
    fname = f"{stem}_{ts}_pid{os.getpid()}{suffix}"
    return os.path.join(output_dir, fname)


def _atomic_write_json(target_path: str, payload: dict) -> str:
    abs_path = os.path.abspath(target_path)
    parent = os.path.dirname(abs_path)
    created_parent = not os.path.isdir(parent)
    os.makedirs(parent, exist_ok=True)
    if created_parent:
        restore_sudo_ownership(parent)

    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(abs_path)}.",
        suffix=".tmp",
        dir=parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, abs_path)
        restore_sudo_ownership(abs_path)
        return abs_path
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def save_json_file_safe(path: str, payload: dict, fallback_dir: str = "") -> str:
    """Safely write JSON avoiding root-owned PermissionError, restoring sudo ownership,
    and falling back to /tmp when the requested directory/path is not writable.
    """
    try:
        return _atomic_write_json(path, payload)
    except PermissionError:
        fb_root = fallback_dir or os.path.join(tempfile.gettempdir(), "cam_cts_artifacts")
        base = os.path.basename(os.path.abspath(path)) or "cts_artifact.json"
        stem, ext = os.path.splitext(base)
        fb_path = make_unique_artifact_path(fb_root, stem, ext or ".json")
        return _atomic_write_json(fb_path, payload)


def audit_recorded_files(paths_or_prefixes: list, cleanup: bool = True) -> list:
    """Measure size & approximate 1280x720 NV12 frame count for recorded artifacts and optionally clean."""
    frame_bytes_720p = 1280 * 720 * 3 // 2
    out = []
    for item in paths_or_prefixes or []:
        if not item:
            continue
        if item.endswith(".nv12"):
            candidates = [item]
            meta_exists = os.path.isfile(item + ".meta.txt")
        else:
            candidates = sorted(glob.glob(item + "*.nv12"))
            meta_exists = False
        for p in candidates:
            size_b = os.path.getsize(p) if os.path.isfile(p) else 0
            out.append(
                {
                    "path": p,
                    "exists": os.path.isfile(p),
                    "size_mb": round(size_b / (1024.0 * 1024.0), 2),
                    "approx_frames": size_b // frame_bytes_720p if size_b > 0 else 0,
                    "meta_exists": meta_exists if p.endswith(".nv12") and item.endswith(".nv12") else None,
                    "cleaned": False,
                }
            )
        if cleanup:
            cleanup_video_files(item)
            for rec in out:
                if rec["path"].startswith(item) and not os.path.exists(rec["path"]):
                    rec["cleaned"] = True
    return out


class TempFileCleaner:
    """Context manager tracking temporary files or prefixes and cleaning them on exit."""

    def __init__(self, keep: bool = False):
        self.keep = bool(keep)
        self._targets = []
        self.cleaned_paths = []

    def track(self, path_or_prefix: str):
        if path_or_prefix and path_or_prefix not in self._targets:
            self._targets.append(path_or_prefix)

    def cleanup_now(self) -> list:
        removed = []
        for item in list(self._targets):
            if os.path.isfile(item) or os.path.islink(item):
                try:
                    os.remove(item)
                    removed.append(item)
                except OSError:
                    pass
                meta = item + ".meta.txt"
                if os.path.isfile(meta):
                    try:
                        os.remove(meta)
                        removed.append(meta)
                    except OSError:
                        pass
            else:
                removed.extend(cleanup_video_files(item))
        self._targets.clear()
        self.cleaned_paths.extend(removed)
        return removed

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.keep:
            self.cleanup_now()


def _cpu_burner(stop_evt):
    x = 1.0001
    while not stop_evt.is_set():
        for _ in range(50000):
            x = (x * 1.000001) + 0.000001
            if x > 1e9:
                x = 1.0001


class CpuStorm:
    """Multi-core background CPU load generator (reused by load test and CTS stress_mem)."""

    def __init__(self, num_cores: int):
        self.num_cores = max(0, int(num_cores))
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


class ArgusNiceGuard:
    """Moderately protects nvargus-daemon (CFS nice -5 under root, auto-restored on exit).

    Never touches CPU/EMC clocks, jetson_clocks, or RT priorities so normal DVFS/Power stays intact.
    """

    def __init__(self, process_name: str = "nvargus-daemon", target_nice: int = -5):
        self.process_name = process_name
        self.target_nice = max(-10, min(0, int(target_nice)))
        self.pid = 0
        self.applied = False
        self.restored = False
        self.reason = ""
        self._orig_nice = {}

    def _collect_tids(self, pid: int) -> list:
        task_dir = f"/proc/{pid}/task"
        try:
            tids = [int(name) for name in os.listdir(task_dir) if name.isdigit()]
            return tids or [pid]
        except OSError:
            return [pid]

    def _apply_for_pid(self) -> int:
        if self.pid <= 0:
            self.pid = _find_pid(self.process_name, exact=True)
        if self.pid <= 0:
            self.reason = "process-not-found"
            return 0
        added = 0
        for tid in self._collect_tids(self.pid):
            if tid in self._orig_nice:
                continue
            try:
                cur_nice = os.getpriority(os.PRIO_PROCESS, tid)
                if cur_nice > self.target_nice:
                    os.setpriority(os.PRIO_PROCESS, tid, self.target_nice)
                    self._orig_nice[tid] = cur_nice
                    added += 1
            except OSError:
                continue
        if len(self._orig_nice) > 0:
            self.applied = True
            self.reason = "applied"
        elif not self.reason:
            self.reason = "already-protected"
        return added

    def refresh(self) -> int:
        """Re-scan nvargus-daemon threads (e.g. after TELE power-on spawns new ISP/capture threads)."""
        if not hasattr(os, "geteuid") or os.geteuid() != 0:
            return 0
        return self._apply_for_pid()

    def __enter__(self):
        if not hasattr(os, "geteuid") or os.geteuid() != 0:
            self.reason = "non-root"
            return self
        self._apply_for_pid()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        restored_cnt = 0
        for tid, orig_nice in list(self._orig_nice.items()):
            try:
                os.setpriority(os.PRIO_PROCESS, tid, orig_nice)
                restored_cnt += 1
            except OSError:
                continue
        self.restored = (len(self._orig_nice) == 0) or (restored_cnt > 0)

    def summary(self) -> dict:
        return {
            "process": self.process_name,
            "pid": self.pid,
            "target_nice": self.target_nice,
            "applied": self.applied,
            "threads_adjusted": len(self._orig_nice),
            "restored": self.restored,
            "reason": self.reason,
        }


class CameraRtGuard:
    """Opportunistically applies moderate SCHED_FIFO (<=10) to camera KMD/RT threads under sudo."""

    DEFAULT_THREAD_PRIOS = {
        "CAM0_Wide_KMD": 10,
        "CAM1_Tele_KMD": 10,
        "EglStrmComm": 9,
        "CHI_ResultPipe": 8,
        "CHI_ReqSubmit": 7,
        "DRQ_Worker": 6,
        "CHI_PrevRender": 4,
    }

    def __init__(self, process_name: str = "camera_preview_app", thread_prios: dict = None):
        self.process_name = process_name
        raw_map = dict(self.DEFAULT_THREAD_PRIOS if thread_prios is None else thread_prios)
        self.thread_prios = {str(k): max(1, min(10, int(v))) for k, v in raw_map.items()}
        self.pid = 0
        self.applied = False
        self.restored = False
        self.reason = ""
        self._orig_sched = {}

    @staticmethod
    def _scan_thread_comms(pid: int) -> dict:
        out = {}
        task_dir = f"/proc/{pid}/task"
        try:
            for name in os.listdir(task_dir):
                if not name.isdigit():
                    continue
                tid = int(name)
                try:
                    with open(os.path.join(task_dir, name, "comm"), "r", encoding="utf-8", errors="replace") as f:
                        out[tid] = f.read().strip()
                except OSError:
                    continue
        except OSError:
            pass
        return out

    def _match_thread_prio(self, comm: str):
        prio = self.thread_prios.get(comm)
        if prio is not None:
            return prio
        for prefix, p in self.thread_prios.items():
            if prefix == "EglStrmComm" and comm.startswith(prefix):
                return p
            if comm.startswith(prefix) and comm[len(prefix) :].isdigit():
                return p
        return None

    def _apply_for_pid(self) -> int:
        if not hasattr(os, "sched_setscheduler") or not hasattr(os, "SCHED_FIFO"):
            self.reason = "unsupported-os"
            return 0
        if self.pid <= 0:
            self.pid = _find_pid(self.process_name, exact=True)
        if self.pid <= 0:
            self.reason = "process-not-found"
            return 0
        added = 0
        for tid, comm in self._scan_thread_comms(self.pid).items():
            if tid in self._orig_sched:
                continue
            target_prio = self._match_thread_prio(comm)
            if target_prio is None:
                continue
            try:
                cur_pol = os.sched_getscheduler(tid)
                cur_param = os.sched_getparam(tid)
                cur_prio = int(cur_param.sched_priority)
                if cur_pol == os.SCHED_FIFO and cur_prio >= target_prio:
                    continue
                os.sched_setscheduler(tid, os.SCHED_FIFO, os.sched_param(target_prio))
                self._orig_sched[tid] = (cur_pol, cur_prio, comm)
                added += 1
            except OSError:
                continue
        if len(self._orig_sched) > 0:
            self.applied = True
            self.reason = "applied"
        elif not self.reason:
            self.reason = "already-protected"
        return added

    def refresh(self) -> int:
        if not hasattr(os, "geteuid") or os.geteuid() != 0:
            return 0
        return self._apply_for_pid()

    def __enter__(self):
        if not hasattr(os, "geteuid") or os.geteuid() != 0:
            self.reason = "non-root"
            return self
        self._apply_for_pid()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        restored_cnt = 0
        for tid, (orig_pol, orig_prio, _comm) in list(self._orig_sched.items()):
            try:
                os.sched_setscheduler(tid, orig_pol, os.sched_param(orig_prio))
                restored_cnt += 1
            except OSError:
                continue
        self.restored = (len(self._orig_sched) == 0) or (restored_cnt > 0)

    def summary(self) -> dict:
        return {
            "process": self.process_name,
            "pid": self.pid,
            "thread_prios": dict(self.thread_prios),
            "applied": self.applied,
            "threads_adjusted": len(self._orig_sched),
            "adjusted_comms": sorted({v[2] for v in self._orig_sched.values()}),
            "restored": self.restored,
            "reason": self.reason,
        }
