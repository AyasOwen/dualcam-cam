#!/usr/bin/env python3
"""
Repeatable 10-Stage Full-Feature Load Test & Footprint Regression Harness.

Built on scripts/cam_debug_lib.py. Executes ALL camera features under configurable
CPU stress (--stress-cores 3) + live concurrent MJPEG preview (/stream/main):
  S1  Single-Wide idle baseline (60fps, <250MB RAM, 0 drops)
  S2  Concurrent MJPEG stream + /reload-config hot-reload
  S3  SAT Zoom progressive sweep (1x->12x) + rapid 12x<->1x drag
  S4  Main Camera pinning (/main-cam) & explicit /mode switches
  S5  Dual-Cam 3A Sync matrix (all -> ae_only -> off -> all)
  S6  SceneAnalyzer, Highlight-AE, Tap-to-AE ROI (Wide+Tele+Reset) & Glare modes
  S7  CAM1 Tele inverse LSC toggle & status check
  S8  Photo Capture (ZSL, Lazy-StillStream AEB HDR, AUTO) + RSS rebound
  S9  Native /capture-yuv (1280x720 NV12) + Native 60fps NV12 Video Record (auto-pruned)
  S10 Automatic cooldown to SINGLE_WIDE + Perfetto SLA + UMD Log Drop/Error Audit

Also provides single-command segmented 60fps zero-drop recording verification (--record-verify):
  Pre-record / Start(±200ms) / Sustained / Stop(±200ms) / Post-record per-frame gap analysis
  + UMD req_id=-1 audit + PSS/RSS snapshots + start/stop latency + async finalization wait.
  Design note: debug builds may record dual-sensor raw NV12 streams alongside or on demand with
  the finished 1280x720 NV12 stream (--record-mode finished|dual-raw|both); all modes share the
  same asynchronous disk-write & non-blocking finalization backend (RECORDING -> FINALIZING -> IDLE).

Usage:
  python3 scripts/cam_load_test.py --stress-cores 3 --save-baseline logs/trace/load_baseline.json
  python3 scripts/cam_load_test.py --stress-cores 3 --compare logs/trace/load_baseline.json
  sudo python3 scripts/cam_load_test.py --record-verify --record-mode finished --stress-cores 0 --budget-mb 200
"""

import argparse
import glob
import json
import math
import multiprocessing
import os
import subprocess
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


class ArgusNiceGuard:
    """Moderately protects nvargus-daemon (CFS nice -5 under root, auto-restored on exit).

    Never touches CPU/EMC clocks, jetson_clocks, or RT priorities so normal DVFS/Power stays intact.
    """

    def __init__(self, process_name: str = "nvargus-daemon", target_nice: int = -5):
        self.process_name = process_name
        # Strictly clamp to moderate CFS range [-10..0]
        self.target_nice = max(-10, min(0, int(target_nice)))
        self.pid = 0
        self.applied = False
        self.restored = False
        self.reason = ""
        self._orig_nice = {}  # tid -> original nice

    def _collect_tids(self, pid: int) -> list:
        task_dir = f"/proc/{pid}/task"
        try:
            tids = [int(name) for name in os.listdir(task_dir) if name.isdigit()]
            return tids or [pid]
        except OSError:
            return [pid]

    def _apply_for_pid(self) -> int:
        if self.pid <= 0:
            self.pid = dbg._find_pid(self.process_name, exact=True)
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
    """Opportunistically applies moderate SCHED_FIFO (<=10) to camera KMD/RT threads under sudo.

    When camera_preview_app runs unprivileged (no CAP_SYS_NICE), its internal pthread_setschedparam
    falls back to SCHED_OTHER nice -10, allowing kernel threads such as kcompactd0 / kworker to
    preempt CAM0_Wide_KMD / CAM1_Tele_KMD on Cores 2/3 under memory pressure. Under root, this guard
    applies the exact tiered FIFO priorities (<=10, strictly below IRQ/watchdog kernel RT threads)
    and cleanly restores every thread on exit. Never touches CPU/EMC clocks or jetson_clocks.
    """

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
        # Strictly clamp every RT priority into moderate [1..10] range
        self.thread_prios = {str(k): max(1, min(10, int(v))) for k, v in raw_map.items()}
        self.pid = 0
        self.applied = False
        self.restored = False
        self.reason = ""
        self._orig_sched = {}  # tid -> (policy, prio, comm)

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
        # Support numbered worker thread pools (DRQ_Worker0..3) and libargus EGLStream IPC relays (EglStrmComm*)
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
            self.pid = dbg._find_pid(self.process_name, exact=True)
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
        """Re-scan threads (e.g. after entering DUAL_SYNC spawns CAM1_Tele_KMD) and protect new ones."""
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


def _run_perfetto_strict_gate(trace_file: str, gap_thresh_ms: float = 22.0) -> dict:
    """Invoke cam_trace_analyzer.py --strict on a captured .pftrace file."""
    analyzer = os.path.join(SCRIPT_DIR, "cam_trace_analyzer.py")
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


def _check_local_preview_all_stages(stages: dict, min_fps: float = 58.0) -> tuple:
    """Verify LocalPreview stays at ~60fps with strictly advancing frame count across S2..S9."""
    active_stage_names = [
        "S2_LocalPreviewAndReload",
        "S3_SatZoomAndRapid",
        "S4_MainCamAndMode",
        "S5_ThreeASyncMatrix",
        "S6_SceneTapAeGlare",
        "S7_TeleLscControl",
        "S8_PhotoZslHdrAuto",
        "S9_NativeYuvAndVideo",
    ]
    details = {}
    prev_frames = -1
    all_ok = True
    for name in active_stage_names:
        st = stages.get(name)
        if not st:
            details[name] = {"ok": False, "reason": "missing"}
            all_ok = False
            continue
        fps = float(st.get("local_preview_fps", 0.0))
        frames = int(st.get("local_preview_frames", 0))
        ok = (fps >= min_fps) and (frames > prev_frames)
        details[name] = {"fps": round(fps, 1), "frames": frames, "ok": ok}
        if not ok:
            all_ok = False
        prev_frames = frames
    return all_ok, details


def run_stage_snapshot(http: dbg.CamHttpClient, sample_sec: float = 0.6) -> dict:
    st = http.stats()
    drq = http.drq_stats()
    fp = dbg.sample_process_footprint(sample_sec=sample_sec)
    return {
        "mode": st.get("mode"),
        "wide_fps": st.get("wideFps", 0.0),
        "tele_fps": st.get("teleFps", 0.0),
        "wide_drops": st.get("wideDrops", 0),
        "tele_drops": st.get("teleDrops", 0),
        "umd_drops": st.get("umdDrops", 0),
        "burst_flushed": st.get("burstFlushed", 0),
        "pool_hits": st.get("framePoolHits", 0),
        "pool_misses": st.get("framePoolMisses", 0),
        "drq_stalls": drq.get("stalls", 0),
        "hal3_ms": drq.get("lastHal3LatencyMs", 0.0),
        "bottleneck": drq.get("bottleneckNode", ""),
        "local_preview_fps": st.get("localPreviewFps", 0.0),
        "local_preview_render_ms": st.get("localPreviewRenderMs", 0.0),
        "local_preview_frames": st.get("localPreviewFrames", 0),
        "footprint": fp,
    }


def _cleanup_video_files(prefix: str):
    if not prefix:
        return
    for p in glob.glob(prefix + "*"):
        try:
            os.remove(p)
        except OSError:
            pass


def _extract_video_prefix(resp: dict) -> str:
    return resp.get("outputPrefix") or resp.get("prefix") or ""


def _wait_recording_finalized(http: dbg.CamHttpClient, mode: str, timeout_sec: float = 5.0) -> tuple:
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


def _audit_recorded_files(paths_or_prefixes: list, cleanup: bool = True) -> list:
    """Measure size & approximate 1280x720 NV12 frame count for recorded artifacts and optionally clean."""
    frame_bytes_720p = 1280 * 720 * 3 // 2
    out = []
    for item in paths_or_prefixes:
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
            _cleanup_video_files(item)
            for rec in out:
                if rec["path"].startswith(item) and not os.path.exists(rec["path"]):
                    rec["cleaned"] = True
    return out


def run_record_verify(args) -> int:
    """Single-command segmented 60fps zero-drop concurrent recording verification.

    Verifies pre_record / start(±200ms) / sustained_record / stop(±200ms) / post_record
    inter-frame gaps, UMD req_id=-1 & errors, PSS/RSS footprint, non-blocking start/stop
    HTTP latency, and async finalization completion across recording modes:
      - finished : single finished 1280x720 NV12 stream (/local-preview?record=start|stop)
      - dual-raw : dual-sensor independent raw NV12 streams (/video?action=start|stop)
      - both     : debug mode recording finished + dual-sensor raw concurrently
                   (sharing the same async disk-write & non-blocking finalization backend)
    """
    import test_trace_perf as ttp  # noqa: E402

    http = dbg.CamHttpClient()
    rec_mode = args.record_mode
    use_finished = rec_mode in ("finished", "both")
    use_dual_raw = rec_mode in ("dual-raw", "both")

    report = {
        "test": f"recording_60fps_concurrent_{rec_mode}",
        "record_mode": rec_mode,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stress_cores": args.stress_cores,
        "ram_budget_mb": args.ram_budget_mb,
        "http_stream_enabled": bool(args.with_http_mjpeg),
        "trace_mask": args.record_trace_mask,
        "memory_samples": [],
        "events": {},
        "stats_snapshots": {},
        "warnings": [],
        "checks": {},
    }

    mjpeg_ctx = dbg.MjpegStreamClient() if args.with_http_mjpeg else None
    argus_guard = ArgusNiceGuard(process_name="nvargus-daemon", target_nice=-5)
    cam_rt_guard = CameraRtGuard(process_name="camera_preview_app")

    total_trace_sec = int(math.ceil(args.record_pre_sec + args.record_duration_sec + args.record_post_sec + 2.5))
    trace_sess = (
        None
        if args.skip_perfetto
        else dbg.PerfettoSystraceSession(duration_sec=total_trace_sec, trace_mask=args.record_trace_mask)
    )

    recorded_targets = []
    switched_dual = False

    with argus_guard, cam_rt_guard, CpuStorm(args.stress_cores), dbg.TegrastatsMonitor(500) as tm, dbg.UmdLogWindow() as log_win:
        try:
            if use_dual_raw:
                http.zoom({"ratio": "1.0", "power_save": "0"})
                m_resp, m_lat = http.mode("dual")
                switched_dual = True
                report["events"]["mode_dual"] = {
                    "boottime_ms": round(dbg.boottime_ms(), 3),
                    "latency_ms": round(m_lat, 2),
                    "resp": m_resp,
                }
                argus_guard.refresh()
                cam_rt_guard.refresh()
                time.sleep(0.5)
            if use_finished:
                lp_on, lp_lat = http.local_preview({"demand": "1"})
                report["events"]["local_preview_on"] = {
                    "boottime_ms": round(dbg.boottime_ms(), 3),
                    "latency_ms": round(lp_lat, 2),
                    "resp": lp_on,
                }
                cam_rt_guard.refresh()
                time.sleep(0.4)

            if mjpeg_ctx is not None:
                mjpeg_ctx.__enter__()

            if trace_sess is not None:
                if not trace_sess.start():
                    report["warnings"].append(f"perfetto_start_failed: {trace_sess.error}")
                else:
                    # Wait briefly so tracebox arms ftrace before pre_record baseline begins
                    time.sleep(0.5)

            pre_st = http.stats()
            pre_drq = http.drq_stats()
            report["stats_snapshots"]["pre_record"] = pre_st
            report["memory_samples"].append(dbg.sample_memory_snapshot("pre_record_baseline"))
            w0 = pre_st.get("wideDrops", 0)
            t0 = pre_st.get("teleDrops", 0)
            u0 = pre_st.get("umdDrops", 0)
            stalls0 = pre_drq.get("stalls", 0)

            time.sleep(max(0.2, args.record_pre_sec))

            # --- Start recording ---
            t_start_before = dbg.boottime_ms()
            start_resps = {}
            start_latencies = []
            if use_finished:
                r_fin, lat_fin = http.local_preview({"record": "start"})
                start_resps["finished"] = {"latency_ms": round(lat_fin, 2), "resp": r_fin}
                start_latencies.append(lat_fin)
                p = r_fin.get("recordingPath", "")
                if p:
                    recorded_targets.append(p)
            if use_dual_raw:
                r_raw, lat_raw = http.video("start")
                start_resps["dual_raw"] = {"latency_ms": round(lat_raw, 2), "resp": r_raw}
                start_latencies.append(lat_raw)
                pfx = _extract_video_prefix(r_raw)
                if pfx:
                    recorded_targets.append(pfx)
            t_start_after = dbg.boottime_ms()
            report["events"]["record_start"] = {
                "t_before_ms": round(t_start_before, 3),
                "t_after_ms": round(t_start_after, 3),
                "latency_ms": round(max(start_latencies) if start_latencies else 0.0, 2),
                "streams": start_resps,
            }
            report["memory_samples"].append(dbg.sample_memory_snapshot("record_started"))

            # --- Sustained recording ---
            half_dur = max(0.2, args.record_duration_sec / 2.0)
            time.sleep(half_dur)
            report["memory_samples"].append(dbg.sample_memory_snapshot("record_mid"))
            report["stats_snapshots"]["during_record"] = http.stats()
            time.sleep(half_dur)
            report["memory_samples"].append(dbg.sample_memory_snapshot("record_end"))

            # --- Stop recording (verify non-blocking async stop + poll finalization) ---
            t_stop_before = dbg.boottime_ms()
            stop_resps = {}
            stop_latencies = []
            if use_finished:
                r_fin, lat_fin = http.local_preview({"record": "stop"})
                stop_resps["finished"] = {"latency_ms": round(lat_fin, 2), "resp": r_fin}
                stop_latencies.append(lat_fin)
            if use_dual_raw:
                r_raw, lat_raw = http.video("stop")
                stop_resps["dual_raw"] = {"latency_ms": round(lat_raw, 2), "resp": r_raw}
                stop_latencies.append(lat_raw)
            t_stop_after = dbg.boottime_ms()
            report["events"]["record_stop"] = {
                "t_before_ms": round(t_stop_before, 3),
                "t_after_ms": round(t_stop_after, 3),
                "latency_ms": round(max(stop_latencies) if stop_latencies else 0.0, 2),
                "streams": stop_resps,
            }

            finalize_info = {}
            if use_finished:
                fin_ok, fin_ms, fin_st = _wait_recording_finalized(http, "finished", timeout_sec=5.0)
                finalize_info["finished"] = {"ok": fin_ok, "wait_ms": fin_ms, "state": fin_st.get("recordingState", "IDLE")}
            if use_dual_raw:
                fin_ok, fin_ms, fin_st = _wait_recording_finalized(http, "dual-raw", timeout_sec=5.0)
                finalize_info["dual_raw"] = {"ok": fin_ok, "wait_ms": fin_ms, "state": fin_st.get("recordingState", "IDLE")}
            report["events"]["record_finalized"] = finalize_info
            report["memory_samples"].append(dbg.sample_memory_snapshot("record_stopped"))

            # --- Post-record recovery ---
            time.sleep(max(0.2, args.record_post_sec))
            post_st = http.stats()
            post_drq = http.drq_stats()
            report["stats_snapshots"]["post_record"] = post_st
            report["memory_samples"].append(dbg.sample_memory_snapshot("post_record"))

            report["delta_drops"] = {
                "wide": post_st.get("wideDrops", 0) - w0,
                "tele": post_st.get("teleDrops", 0) - t0,
                "umd": post_st.get("umdDrops", 0) - u0,
                "drq_stalls": post_drq.get("stalls", 0) - stalls0,
            }

            # Wait for Perfetto trace to finish cleanly
            if trace_sess is not None:
                tr_res = trace_sess.finish(timeout_extra=30)
                report["trace_rc"] = tr_res.get("rc", -1)
                report["trace_file"] = tr_res.get("trace_file", "")
                if tr_res.get("ok") and tr_res.get("trace_file", "").endswith(".pftrace"):
                    counters, _ = ttp.parse_pftrace_atrace(tr_res["trace_file"])
                    phase_windows = {
                        "pre_record": (None, t_start_before - 200.0),
                        "start_window_pm200ms": (t_start_before - 200.0, t_start_after + 200.0),
                        "sustained_record": (t_start_after + 200.0, t_stop_before - 200.0),
                        "stop_window_pm200ms": (t_stop_before - 200.0, t_stop_after + 200.0),
                        "post_record": (t_stop_after + 200.0, None),
                    }
                    report["phase_windows_ms"] = phase_windows
                    report["tracks_analysis"] = dbg.analyze_recording_phase_gaps(
                        counters,
                        phase_windows,
                        gap_thresh_ms=args.gap_thresh_ms,
                    )
                    report["perfetto_strict"] = _run_perfetto_strict_gate(
                        tr_res["trace_file"], gap_thresh_ms=args.gap_thresh_ms
                    )
                else:
                    report["perfetto_strict"] = {
                        "rc": tr_res.get("rc", -1),
                        "passed": False,
                        "error": tr_res.get("error", "pftrace failed"),
                    }
        finally:
            if mjpeg_ctx is not None:
                mjpeg_ctx.__exit__(None, None, None)
            if use_finished:
                try:
                    http.local_preview({"demand": "0"})
                except Exception:
                    pass
            if switched_dual:
                try:
                    http.zoom({"ratio": "1.0", "power_save": "1"})
                except Exception:
                    pass

    report["recorded_files"] = _audit_recorded_files(recorded_targets, cleanup=not args.keep_recording)
    report["argus_protection"] = argus_guard.summary()
    report["camera_rt_protection"] = cam_rt_guard.summary()
    report["power_mw"] = tm.summary()

    rec_ev_lines = [
        ln for ln in log_win.lines
        if ("recording STARTED" in ln or "recording STOPPED" in ln or "Nv12VideoRecorder" in ln)
    ]
    report["umd_log_audit"] = {
        "total_lines": len(log_win.lines),
        "req_id_neg1_count": len(log_win.req_id_neg1()),
        "err_count": len(log_win.errors()),
        "warn_count": len([ln for ln in log_win.lines if "[WARN]" in ln]),
        "gap_gt_25ms_count": len(log_win.libargus_frame_gaps()),
        "rec_events": rec_ev_lines[:10],
    }

    mems = report["memory_samples"]
    if mems:
        base_m = mems[0]
        post_m = mems[-1]
        peak_rss = max(m["tot_rss_mb"] for m in mems)
        peak_pss = max(m["tot_pss_mb"] for m in mems)
        report["memory_summary"] = {
            "baseline_rss_mb": base_m["tot_rss_mb"],
            "baseline_pss_mb": base_m["tot_pss_mb"],
            "peak_rss_mb": peak_rss,
            "peak_pss_mb": peak_pss,
            "post_rss_mb": post_m["tot_rss_mb"],
            "post_pss_mb": post_m["tot_pss_mb"],
            "peak_delta_pss_mb": round(peak_pss - base_m["tot_pss_mb"], 2),
        }
    else:
        report["memory_summary"] = {}

    dd = report.get("delta_drops", {"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0})
    stop_ms = report.get("events", {}).get("record_stop", {}).get("latency_ms", 9999.0)
    fin_all_ok = all(v.get("ok", False) for v in report.get("events", {}).get("record_finalized", {}).values())
    rec_files = report.get("recorded_files", [])
    checks = {
        "start_succeeded": all(
            v.get("resp", {}).get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS")
            for v in report.get("events", {}).get("record_start", {}).get("streams", {}).values()
        ),
        "stop_succeeded": all(
            v.get("resp", {}).get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS")
            for v in report.get("events", {}).get("record_stop", {}).get("streams", {}).values()
        ),
        "stop_non_blocking_lt_thresh": (stop_ms < args.max_stop_ms),
        "async_finalized_ok": fin_all_ok,
        "recorded_files_non_empty": (bool(rec_files) and all(f.get("approx_frames", 0) > 0 for f in rec_files)),
        "zero_new_drops": (dd["wide"] == 0 and dd["tele"] == 0 and dd["umd"] == 0 and dd["drq_stalls"] == 0),
        "zero_umd_req_id_neg1": (report["umd_log_audit"]["req_id_neg1_count"] == 0),
        "zero_umd_errors": (report["umd_log_audit"]["err_count"] == 0),
        "zero_libargus_gap_gt_25ms": (report["umd_log_audit"]["gap_gt_25ms_count"] == 0),
        "ram_pss_under_budget": (report["memory_summary"].get("peak_pss_mb", 0.0) < args.ram_budget_mb),
    }
    if not args.skip_perfetto:
        ta = report.get("tracks_analysis", {})
        ps = report.get("perfetto_strict", {})
        checks["phase_gaps_within_thresh"] = bool(ta.get("passed", False))
        checks["perfetto_strict_zero_gap"] = bool(ps.get("passed", False))
    report["checks"] = checks

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = args.output or os.path.join(dbg.TRACE_DIR, f"record_verify_{rec_mode}_{ts}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    ms = report["memory_summary"]
    start_ms = report.get("events", {}).get("record_start", {}).get("latency_ms", 0.0)
    ta_max = report.get("tracks_analysis", {}).get("max_gap_ms", 0.0)
    print(f"\n=== Segmented 60fps Recording Verify (mode={rec_mode}, stress={args.stress_cores}, budget<{args.ram_budget_mb:.0f}MB) ===")
    print(f"Saved: {out_path}")
    print(
        f"Start={start_ms:.2f}ms | Stop={stop_ms:.2f}ms (thresh<{args.max_stop_ms:.1f}ms) | "
        f"Finalize={report.get('events', {}).get('record_finalized', {})}"
    )
    print(
        f"Memory: BasePSS={ms.get('baseline_pss_mb', 0):.1f}MB PeakPSS={ms.get('peak_pss_mb', 0):.1f}MB "
        f"PostPSS={ms.get('post_pss_mb', 0):.1f}MB (dPSS={ms.get('peak_delta_pss_mb', 0):+.2f}MB)"
    )
    print(
        f"Drops(W/T/U/Stall)={dd['wide']}/{dd['tele']}/{dd['umd']}/{dd['drq_stalls']} | "
        f"ReqIdNeg1={report['umd_log_audit']['req_id_neg1_count']} | UmdErr={report['umd_log_audit']['err_count']} | "
        f"MaxGap={ta_max:.3f}ms (thresh<={args.gap_thresh_ms:.1f}ms)"
    )
    print("Checks:", json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


class _IqClipGuard:
    """Tracks recorded NV12 clip prefixes and auto-cleans them on exception or post-audit."""

    def __init__(self):
        self.clips = []

    def add(self, label: str, prefix: str):
        if prefix:
            self.clips.append((label, prefix))

    def cleanup(self):
        for _, pfx in self.clips:
            _cleanup_video_files(pfx)
        self.clips.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.cleanup()


def _run_video_iq_audit(recorded_clips: list, keyframe_root: str) -> dict:
    """Invoke cam_iq_video_analyzer on recorded NV12 prefixes (zero-token post-run screening)."""
    import cam_iq_video_analyzer as iq_an  # noqa: E402

    clip_reports = {}
    all_clean = True
    for label, prefix in recorded_clips:
        if not prefix:
            continue
        kf_dir = os.path.join(keyframe_root, label) if keyframe_root else ""
        try:
            if prefix.endswith(".nv12") and os.path.exists(prefix):
                inp, wref = prefix, ""
            else:
                inp, wref = iq_an.resolve_prefix_paths(prefix)
            if label == "S5_ThreeASyncToggle":
                # S5 deliberately toggles 3A-Sync through ae_only and off (60% of clip with
                # independent Tele Auto-AWB on a narrower FOV); allow symmetric mild R/G & B/G
                # divergence during standalone Auto-AWB while keeping purple_pulse, luma_jump,
                # seam_tearing & CIE Lab cast strict.
                cfg = iq_an.AnalyzerConfig(
                    max_keyframes=3,
                    cast_rg_thresh=0.14,
                    cast_bg_thresh=0.14,
                    cast_ab_thresh=9.5,
                )
            else:
                cfg = iq_an.AnalyzerConfig(max_keyframes=3)
            rep = iq_an.analyze_stream(inp, cfg, wide_ref_path=wref, keyframe_dir=kf_dir)
            clip_reports[label] = {
                "status": rep["status"],
                "analyzed_frames": rep["analyzed_frames"],
                "summary": rep["summary"],
                "exported_keyframes": rep["exported_keyframes"],
            }
            if rep["status"] != "PASS":
                all_clean = False
        except Exception as exc:
            clip_reports[label] = {"status": "ERROR", "error": str(exc)}
            all_clean = False
    return {
        "enabled": True,
        "status": "PASS" if (clip_reports and all_clean) else ("SKIPPED" if not clip_reports else "FAIL"),
        "clips": clip_reports,
    }


def main():
    ap = argparse.ArgumentParser(description="10-Stage Full-Feature Camera Load Test Harness")
    ap.add_argument("--stress-cores", type=int, default=3, help="Background CPU burn cores")
    ap.add_argument("--ram-budget-mb", "--budget-mb", dest="ram_budget_mb", type=float, default=250.0,
                    help="Total Camera RSS/PSS SLA (MB)")
    ap.add_argument("--no-mjpeg", action="store_true", help="Deprecated no-op (HTTP MJPEG is now off by default)")
    ap.add_argument("--with-http-mjpeg", action="store_true", help="Enable optional concurrent HTTP /stream/main MJPEG client")
    ap.add_argument("--save-baseline", default="", help="Optional path to save JSON baseline")
    ap.add_argument("--compare", default="", help="Optional baseline JSON to diff against")
    ap.add_argument("--skip-perfetto", action="store_true", help="Skip 4s Perfetto trace capture")
    ap.add_argument(
        "--check-video-iq",
        action="store_true",
        help="Record native NV12 clips during 3A-Sync/video stages and screen for purple frames, color cast, luma jumps & tearing via cam_iq_video_analyzer.py",
    )
    ap.add_argument(
        "--iq-keyframe-dir",
        default="",
        help="Optional directory for anomaly keyframe PNGs (1-3 frames max, only written on IQ failure)",
    )
    # Segmented 60fps concurrent recording verification (reuses this harness & cam_debug_lib.py)
    ap.add_argument(
        "--record-verify",
        action="store_true",
        help="Run segmented 60fps zero-drop recording verification (pre/start/sustained/stop/post gaps + req_id=-1 + PSS/RSS + start/stop latency)",
    )
    ap.add_argument(
        "--record-mode",
        choices=("finished", "dual-raw", "both"),
        default="finished",
        help="Recording stream mode for --record-verify: finished (1280x720 SAT stream), dual-raw (CAM0+CAM1 independent streams), or both (debug concurrent)",
    )
    ap.add_argument("--record-pre-sec", type=float, default=2.0, help="Pre-record baseline duration in seconds (--record-verify)")
    ap.add_argument("--record-duration-sec", type=float, default=4.0, help="Active recording duration in seconds (--record-verify)")
    ap.add_argument("--record-post-sec", type=float, default=2.0, help="Post-record recovery duration in seconds (--record-verify)")
    ap.add_argument("--record-trace-mask", default="0x01D4", help="Perfetto traceMask for --record-verify (default: 0x01D4 TRACE_MASK_SKELETON)")
    ap.add_argument("--max-stop-ms", type=float, default=30.0, help="Max allowed non-blocking stop HTTP latency in ms (--record-verify)")
    ap.add_argument("--gap-thresh-ms", type=float, default=22.0, help="Strict per-frame gap threshold in ms (--record-verify)")
    ap.add_argument("--keep-recording", action="store_true", help="Keep recorded NV12 files after --record-verify instead of auto-cleaning")
    ap.add_argument("--output", default="", help="Optional JSON report output path (--record-verify)")
    args = ap.parse_args()

    if args.record_verify:
        sys.exit(run_record_verify(args))

    http = dbg.CamHttpClient()
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stress_cores": args.stress_cores,
        "ram_budget_mb": args.ram_budget_mb,
        "stages": {},
        "feature_checks": {},
        "checks": {},
    }

    mjpeg_ctx = dbg.MjpegStreamClient() if args.with_http_mjpeg else None
    argus_guard = ArgusNiceGuard(process_name="nvargus-daemon", target_nice=-5)
    cam_rt_guard = CameraRtGuard(process_name="camera_preview_app")

    with argus_guard, cam_rt_guard, CpuStorm(args.stress_cores), dbg.TegrastatsMonitor(500) as tm, dbg.UmdLogWindow() as log_win, _IqClipGuard() as iq_guard:
        # S1: Single-Wide idle baseline (ensure local preview demand is OFF at S1)
        http.local_preview({"demand": "0"})
        http.main_cam("auto")
        http.zoom({"ratio": "1.0", "power_save": "1"})
        time.sleep(1.5)
        s1 = run_stage_snapshot(http)
        report["stages"]["S1_SingleWideIdle"] = s1
        w0 = s1["wide_drops"]
        t0 = s1["tele_drops"]
        u0 = s1["umd_drops"]
        stalls0 = s1["drq_stalls"]

        # S2: Activate local 1280x720 full-res preview (+ optional HTTP MJPEG) + hot-reload config
        lp_on, _ = http.local_preview({"demand": "1"})
        report["feature_checks"]["local_preview_demand_on"] = bool(lp_on.get("localDemand"))
        if mjpeg_ctx is not None:
            mjpeg_ctx.__enter__()
        try:
            time.sleep(0.65)
            rel = http.reload_config()
            report["feature_checks"]["reload_config"] = (rel.get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS"))
            report["stages"]["S2_LocalPreviewAndReload"] = run_stage_snapshot(http)

            # S3: Progressive SAT Zoom Sweep (1x->maxZoom, exercising 1280x720 ZoomDenoise + ColorMatch) + Rapid Drag
            s3_prev_path = ""
            if args.check_video_iq:
                s3_rec, _ = http.local_preview({"record": "start"})
                s3_prev_path = s3_rec.get("recordingPath", "")
            zinfo, _ = http.zoom()
            max_z = float(zinfo.get("maxZoom", 8.0))
            sweep_pts = [r for r in (1.5, 2.3, 2.65, 4.0, 6.0, 8.0, 10.0, 12.0) if r <= max_z + 0.01]
            if not sweep_pts or abs(sweep_pts[-1] - max_z) > 0.2:
                sweep_pts.append(max_z)
            zoom_lats = []
            modes_seen = []
            s3_guards_refreshed = False
            for r in sweep_pts:
                zres, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
                zoom_lats.append(round(lat_ms, 2))
                pm = zres.get("powerMode")
                modes_seen.append(pm)
                if not s3_guards_refreshed and pm in ("WARMUP_TELE", "DUAL_SYNC"):
                    argus_guard.refresh()
                    cam_rt_guard.refresh()
                    if pm == "DUAL_SYNC":
                        s3_guards_refreshed = True
                time.sleep(0.35)
            # Rapid drag back to 1x and up to maxZoom and back to 1x
            for r in (1.0, max_z, 1.0):
                zres, lat_ms = http.zoom({"ratio": f"{r:.2f}"})
                zoom_lats.append(round(lat_ms, 2))
                modes_seen.append(zres.get("powerMode"))
                time.sleep(0.25)
            if args.check_video_iq and s3_prev_path:
                _, _ = http.local_preview({"record": "stop"})
                _wait_recording_finalized(http, "finished", timeout_sec=5.0)
                iq_guard.add("S3_LocalPreviewSatZoom", s3_prev_path)
            s3 = run_stage_snapshot(http)
            s3["zoom_http_max_ms"] = max(zoom_lats) if zoom_lats else 0.0
            s3["modes_seen"] = modes_seen
            report["stages"]["S3_SatZoomAndRapid"] = s3

            # S4: Main Camera source pinning + hold DUAL_SYNC (power_save=0) for S5..S7 dual-cam tests
            mc_w, _ = http.main_cam("wide")
            time.sleep(0.3)
            mc_t, _ = http.main_cam("tele")
            time.sleep(0.8)
            mc_a, _ = http.main_cam("auto")
            http.zoom({"ratio": "1.0", "power_save": "0"})
            m_dual, _ = http.mode("dual")
            argus_guard.refresh()
            cam_rt_guard.refresh()
            time.sleep(0.6)
            report["feature_checks"]["main_cam_pin"] = (
                mc_w.get("mainSource") == "WIDE"
                and mc_t.get("mainSource") == "TELE"
                and mc_a.get("mainSource") == "AUTO_SAT"
            )
            report["feature_checks"]["mode_dual"] = (m_dual.get("mode") == "DUAL_SYNC")
            report["stages"]["S4_MainCamAndMode"] = run_stage_snapshot(http)

            # S5: Dual-Cam 3A Sync matrix (all -> ae_only -> off -> all)
            s5_vid_prefix = ""
            if args.check_video_iq:
                s5_vstart, _ = http.video("start")
                s5_vid_prefix = _extract_video_prefix(s5_vstart)
            r3_ae, _ = http.three_a_sync("ae_only")
            time.sleep(0.3)
            r3_off, _ = http.three_a_sync("off")
            time.sleep(0.3)
            r3_all, _ = http.three_a_sync("all")
            time.sleep(0.4)
            if args.check_video_iq and s5_vid_prefix:
                _, _ = http.video("stop")
                _wait_recording_finalized(http, "dual-raw", timeout_sec=5.0)
                iq_guard.add("S5_ThreeASyncToggle", s5_vid_prefix)
            report["feature_checks"]["three_a_matrix"] = (
                r3_ae.get("mode") == "MASTER_SLAVE_AE"
                and r3_off.get("mode") == "OFF"
                and r3_all.get("mode") == "MASTER_SLAVE_ALL"
            )
            report["stages"]["S5_ThreeASyncMatrix"] = run_stage_snapshot(http)

            # S6: SceneAnalyzer + Highlight-AE + Tap-to-AE ROI (Wide/Tele/Reset) + Glare
            http.scene({"enable": "1", "highlight_ae": "1", "glare": "force", "overlay": "1"})
            ae_w, _ = http.ae_roi({"cam": "wide", "x": "0.50", "y": "0.50", "size": "0.20", "weight": "1.0"})
            ae_t, _ = http.ae_roi({"cam": "tele", "x": "0.50", "y": "0.50", "size": "0.20", "weight": "1.0"})
            time.sleep(0.4)
            ae_rst, _ = http.ae_roi({"reset": "1"})
            http.scene({"glare": "off"})
            time.sleep(0.2)
            http.scene({"glare": "auto", "overlay": "0"})
            report["feature_checks"]["tap_ae_roi"] = all(
                x.get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS") for x in (ae_w, ae_t, ae_rst)
            )
            report["stages"]["S6_SceneTapAeGlare"] = run_stage_snapshot(http)

            # S7: CAM1 Tele inverse LSC control (active in DUAL_SYNC)
            lsc_off, _ = http.lsc({"enable": "0"})
            time.sleep(0.15)
            lsc_on, _ = http.lsc({"enable": "1"})
            report["feature_checks"]["tele_lsc_toggle"] = (
                lsc_off.get("enabled") is False and lsc_on.get("enabled") is True
            )
            report["stages"]["S7_TeleLscControl"] = run_stage_snapshot(http)

            # S8: Photo Capture (ZSL + Lazy-StillStream AEB HDR + AUTO) after returning to power_save=1
            http.zoom({"ratio": "1.0", "power_save": "1"})
            time.sleep(1.2)
            zsl_res, zsl_ms = http.capture_photo(mode="zsl")
            hdr_res, hdr_ms = http.capture_photo(mode="hdr")
            auto_res, auto_ms = http.capture_photo(mode="auto")
            time.sleep(0.65)
            s8 = run_stage_snapshot(http)
            s8["zsl_ms"] = round(zsl_ms, 1)
            s8["hdr_ms"] = round(hdr_ms, 1)
            s8["auto_ms"] = round(auto_ms, 1)
            s8["zsl_mode"] = zsl_res.get("executedMode")
            s8["hdr_mode"] = hdr_res.get("executedMode")
            report["feature_checks"]["photo_zsl"] = (zsl_res.get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS"))
            report["feature_checks"]["photo_hdr"] = (
                hdr_res.get("result") in ("SUCCESS", "DEGRADED", "CAM_RESULT_SUCCESS", "CAM_RESULT_E_DEGRADED")
                and str(hdr_res.get("executedMode", "")).startswith("HDR_AEB")
            )
            report["feature_checks"]["photo_auto"] = (auto_res.get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS"))
            report["stages"]["S8_PhotoZslHdrAuto"] = s8

            # S9: Native /capture-yuv + Native 60fps NV12 Video Recording
            yuv_res, _ = http.capture_yuv()
            report["feature_checks"]["capture_yuv"] = (yuv_res.get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS"))
            vid_start, _ = http.video("start")
            vid_prefix = _extract_video_prefix(vid_start)
            time.sleep(2.5)
            s9 = run_stage_snapshot(http)
            vid_stop, _ = http.video("stop")
            _wait_recording_finalized(http, "dual-raw", timeout_sec=5.0)
            if args.check_video_iq and vid_prefix:
                iq_guard.add("S9_NativeVideo", vid_prefix)
            else:
                _cleanup_video_files(vid_prefix)
            report["feature_checks"]["video_nv12"] = (
                vid_start.get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS")
                and vid_stop.get("result") in ("SUCCESS", "CAM_RESULT_SUCCESS")
            )
            report["stages"]["S9_NativeYuvAndVideo"] = s9
        finally:
            if mjpeg_ctx is not None:
                mjpeg_ctx.__exit__(None, None, None)

        lp_stats, _ = http.local_preview({"demand": "0"})
        report["local_preview"] = lp_stats

        # S10: Automatic cooldown back to SINGLE_WIDE + Perfetto SLA
        http.main_cam("auto")
        http.zoom({"ratio": "1.0", "power_save": "1"})
        time.sleep(3.5)
        s10 = run_stage_snapshot(http)
        report["stages"]["S10_CooldownSingleWide"] = s10

        if not args.skip_perfetto:
            # Keep LocalPreview active during Perfetto capture so LocalPreview_Frame is verified under --strict
            cam_rt_guard.refresh()
            report["tracebox_path"] = dbg.find_tracebox(dbg.ROOT_DIR)
            http.local_preview({"demand": "1"})
            try:
                time.sleep(0.25)
                perf = dbg.capture_perfetto_summary(duration_sec=4, trace_mask="0x81D4")
                report["perfetto"] = perf
                if perf.get("ok") and perf.get("rc") == 0 and perf.get("trace_file"):
                    report["perfetto_strict"] = _run_perfetto_strict_gate(perf["trace_file"], gap_thresh_ms=22.0)
                else:
                    report["perfetto_strict"] = {
                        "rc": perf.get("rc", -1),
                        "passed": False,
                        "error": perf.get("error") or perf.get("note", "pftrace generation failed"),
                    }
            finally:
                http.local_preview({"demand": "0"})

    report["argus_protection"] = argus_guard.summary()
    report["camera_rt_protection"] = cam_rt_guard.summary()
    report["power_mw"] = tm.summary()
    report["mjpeg_frames"] = mjpeg_ctx.frames if mjpeg_ctx else 0
    report["mjpeg_error"] = mjpeg_ctx.error if mjpeg_ctx else ""
    report["umd_errors"] = len(log_win.errors())
    report["umd_stalls"] = len(log_win.stalls())
    report["umd_drop_lines"] = len(log_win.drops())
    report["umd_req_id_neg1"] = len(log_win.req_id_neg1())
    report["umd_libargus_frame_gaps"] = len(log_win.libargus_frame_gaps())
    report["delta_wide_drops"] = s10["wide_drops"] - w0
    report["delta_tele_drops"] = s10["tele_drops"] - t0
    report["delta_umd_drops"] = s10["umd_drops"] - u0
    report["delta_drq_stalls"] = s10["drq_stalls"] - stalls0

    lp_all_ok, lp_stage_details = _check_local_preview_all_stages(report["stages"], min_fps=58.0)
    report["local_preview_stage_audit"] = lp_stage_details

    s1_ram = s1["footprint"]["total_camera_rss_mb"]
    s10_ram = s10["footprint"]["total_camera_rss_mb"]
    s1_pss = s1["footprint"]["total_camera_pss_est_mb"]
    s10_pss = s10["footprint"]["total_camera_pss_est_mb"]
    peak_ram = max(st["footprint"]["total_camera_rss_mb"] for st in report["stages"].values())
    peak_pss = max(st["footprint"]["total_camera_pss_est_mb"] for st in report["stages"].values())
    report["peak_camera_rss_mb"] = peak_ram
    report["peak_camera_pss_mb"] = peak_pss

    ts = time.strftime("%Y%m%d_%H%M%S")
    if args.check_video_iq:
        kf_dir = args.iq_keyframe_dir or os.path.join(dbg.TRACE_DIR, f"iq_keyframes_{ts}")
        try:
            report["video_iq"] = _run_video_iq_audit(iq_guard.clips, kf_dir)
        finally:
            iq_guard.cleanup()

    checks = {
        "single_wide_boot_and_cooldown": (s1["mode"] == "SINGLE_WIDE" and s10["mode"] == "SINGLE_WIDE"),
        "zoom_http_non_blocking_lt_30ms": s3["zoom_http_max_ms"] < 30.0,
        "ram_rss_under_budget": (s1_ram < args.ram_budget_mb and s10_ram < args.ram_budget_mb),
        "ram_pss_under_budget": (s1_pss < args.ram_budget_mb and s10_pss < args.ram_budget_mb),
        "wide_fps_near_60": (s1["wide_fps"] >= 58.0 and s10["wide_fps"] >= 58.0),
        "zero_new_wide_drops": report["delta_wide_drops"] == 0,
        "zero_new_tele_drops": report["delta_tele_drops"] == 0,
        "zero_new_umd_drops": report["delta_umd_drops"] == 0,
        "zero_new_drq_stalls": report["delta_drq_stalls"] == 0,
        "zero_umd_errors": report["umd_errors"] == 0,
        "zero_umd_req_id_neg1": report["umd_req_id_neg1"] == 0,
        "zero_libargus_frame_gap_gt_25ms": report["umd_libargus_frame_gaps"] == 0,
        "concurrent_mjpeg_ok": ((not args.with_http_mjpeg) or (report["mjpeg_frames"] > 10 and not report["mjpeg_error"])),
        "local_preview_active_ok": (report.get("local_preview", {}).get("renderedFrames", 0) > 10),
        "local_preview_60fps_all_stages": lp_all_ok,
        "all_features_ok": all(report["feature_checks"].values()),
        "object_pool_active": (s10["pool_hits"] > s1["pool_hits"]),
    }
    if not args.skip_perfetto:
        perf = report.get("perfetto", {})
        pstrict = report.get("perfetto_strict", {})
        checks["perfetto_pftrace_ok"] = (
            perf.get("ok") is True and perf.get("rc") == 0 and perf.get("format") == "pftrace"
        )
        checks["perfetto_strict_zero_gap"] = (pstrict.get("passed") is True)
        checks["perfetto_local_preview_60fps"] = (perf.get("fps", {}).get("LocalPreview_Frame", 0.0) >= 58.0)
    if args.check_video_iq:
        checks["video_iq_clean"] = (report.get("video_iq", {}).get("status") == "PASS")
    report["checks"] = checks

    out_path = os.path.join(dbg.TRACE_DIR, f"load_report_{ts}.json")
    os.makedirs(dbg.TRACE_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if args.save_baseline:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_baseline)), exist_ok=True)
        with open(args.save_baseline, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"\n=== 10-Stage Full-Feature Camera Load Test ({args.stress_cores}-Core Stress, Budget<{args.ram_budget_mb:.0f}MB) ===")
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        print("[WARN] Running without sudo: /proc/<nvargus_pid>/smaps_rollup is unreadable -> falling back to VmRSS (+90~140MB Tegra NvMap inflation). Run with 'sudo python3 ...' for exact RSS/PSS!")
    print(f"Saved: {out_path}")
    print(f"Power (tegrastats): {report['power_mw']}")
    print(f"\n{'Stage':<24} {'Mode':<12} {'W_FPS':>5} {'T_FPS':>5} {'CPU%':>5} {'AppMB':>5} {'ArgMB':>5} {'TotRSS':>6} {'TotPSS':>6} {'Drops(W/T/U)':>13}")
    print("-" * 99)
    for name, st in report["stages"].items():
        fp = st["footprint"]
        drops_s = f"{st['wide_drops']}/{st['tele_drops']}/{st['umd_drops']}"
        print(
            f"{name:<24} {str(st['mode']):<12} {st['wide_fps']:>5.1f} {st['tele_fps']:>5.1f} "
            f"{fp['total_camera_cpu_pct']:>5.1f} {fp['camera_preview_app']['rss_mb']:>5.1f} "
            f"{fp['nvargus_daemon']['rss_mb']:>5.1f} {fp['total_camera_rss_mb']:>6.1f} "
            f"{fp['total_camera_pss_est_mb']:>6.1f} {drops_s:>13}"
        )
    lp_rep = report.get("local_preview", {})
    print(
        f"\nPeak RSS={peak_ram:.1f} MB (PSS={peak_pss:.1f} MB) | "
        f"LocalPreview={lp_rep.get('renderedFrames', 0)}f ({lp_rep.get('previewFps', 0.0):.1f}fps, "
        f"avg={lp_rep.get('avgRenderMs', 0.0):.2f}ms, max={lp_rep.get('maxRenderMs', 0.0):.2f}ms) | "
        f"MJPEG frames={report['mjpeg_frames']} | "
        f"Zoom max={s3['zoom_http_max_ms']} ms | "
        f"DeltaDrops(W/T/U)={report['delta_wide_drops']}/{report['delta_tele_drops']}/{report['delta_umd_drops']} | "
        f"Stalls={report['delta_drq_stalls']} | UmdErr={report['umd_errors']} | "
        f"ReqIdNeg1={report['umd_req_id_neg1']} | ArgusGap>25ms={report['umd_libargus_frame_gaps']}"
    )
    if "perfetto_strict" in report:
        ps = report["perfetto_strict"]
        print(
            f"Perfetto Strict Gate: passed={ps.get('passed')} rc={ps.get('rc')} "
            f"violations={ps.get('violation_count')} max_gap={ps.get('max_gap_ms', 0.0)}ms "
            f"tracks={ps.get('violated_tracks', [])}"
        )
    print("Feature Checks:", json.dumps(report["feature_checks"], indent=2))
    print("SLA Checks:", json.dumps(checks, indent=2))

    if args.compare and os.path.exists(args.compare):
        with open(args.compare, "r", encoding="utf-8") as f:
            base = json.load(f)
        print(f"\n=== Baseline Comparison vs {args.compare} ===")
        b_s1 = base.get("stages", {}).get("S1_SingleWideIdle", {}).get("footprint", {})
        c_s1 = s1["footprint"]
        b_end = (base.get("stages", {}).get("S10_CooldownSingleWide")
                 or base.get("stages", {}).get("S6_CooldownSingleWide") or {}).get("footprint", {})
        c_end = s10["footprint"]
        if b_s1:
            print(f"  S1_Idle      RAM: {b_s1.get('total_camera_rss_mb')} -> {c_s1.get('total_camera_rss_mb')} MB | CPU: {b_s1.get('total_camera_cpu_pct')}% -> {c_s1.get('total_camera_cpu_pct')}%")
        if b_end:
            print(f"  Cooldown     RAM: {b_end.get('total_camera_rss_mb')} -> {c_end.get('total_camera_rss_mb')} MB | CPU: {b_end.get('total_camera_cpu_pct')}% -> {c_end.get('total_camera_cpu_pct')}%")

    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
