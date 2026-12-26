#!/usr/bin/env python3
"""
Synthetic Unit Test Suite for scripts/cam_trace_analyzer.py (--strict & LocalPreview_Frame),
scripts/cam_debug_lib.py (UmdLogWindow drop/gap checks), and scripts/cam_load_test.py helpers.
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
sys.path.insert(0, SCRIPTS_DIR)

import cam_debug_lib as dbg  # noqa: E402
import cam_load_test as load_test  # noqa: E402
import cam_trace_analyzer as ta  # noqa: E402


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _pb_packed_varints(field_num: int, vals: list) -> bytes:
    body = b"".join(_encode_varint(v) for v in vals)
    return _pb_bytes(field_num, body)


def _make_json_trace(counter_tracks: dict, slices: list = None) -> dict:
    """Create a synthetic Chrome JSON trace from {track_name: [(ts_us, val), ...]}."""
    events = []
    for name, pts in counter_tracks.items():
        for ts_us, val in pts:
            events.append({
                "ph": "C",
                "ts": ts_us,
                "pid": 1000,
                "tid": 1001,
                "name": name,
                "args": {"val": val},
            })
    for ts_us, dur_us, sname in (slices or []):
        events.append({
            "ph": "X",
            "ts": ts_us,
            "dur": dur_us,
            "pid": 1000,
            "tid": 1001,
            "name": sname,
        })
    return {"traceEvents": events}


def _pulse_series(start_us: float, intervals_ms: list, start_seq: int = 1) -> list:
    """Build 0->seq->0 needle pulses for the given list of inter-frame intervals (ms)."""
    t = start_us
    seq = start_seq
    pts = [(t, seq), (t + 50.0, 0)]
    for dt_ms in intervals_ms:
        t += dt_ms * 1000.0
        seq += 1
        pts.append((t, seq))
        pts.append((t + 50.0, 0))
    return pts


def _make_synthetic_pftrace_with_preemption() -> bytes:
    """Build a minimal valid .pftrace with LocalPreview_Frame 29ms gap + CompactSched preemption."""
    # Ftrace print events (field 1=cpu, field 2=FtraceEvent {1:ts_ns, 2:pid, 3:Print{2:buf}})
    t0_ns = 1_000_000_000
    ftrace_events = []

    def add_counter(rel_ms: float, name: str, val: int, pid: int = 2001):
        ts_ns = t0_ns + int(rel_ms * 1_000_000)
        buf = f"C|2000|{name}|{val}\n".encode("utf-8")
        pr = _pb_bytes(2, buf)
        ev = _pb_varint(1, ts_ns) + _pb_varint(2, pid) + _pb_bytes(3, pr)
        ftrace_events.append(_pb_bytes(2, ev))

    # Steady 60fps CAM0_Wide_Frame & UMD_FrameOut, but LocalPreview_Frame stalls 29ms between frame 2 and 3
    for i in range(6):
        t_ms = i * 16.67
        add_counter(t_ms, "CAM0_Wide_Frame", i + 1, pid=2010)
        add_counter(t_ms + 0.05, "CAM0_Wide_Frame", 0, pid=2010)
        add_counter(t_ms + 0.5, "UMD_FrameOut", i + 1, pid=2011)
        add_counter(t_ms + 0.55, "UMD_FrameOut", 0, pid=2011)

    lp_times = [1.0, 17.67, 46.67, 63.34, 80.01]  # 29.0ms gap between 17.67ms and 46.67ms!
    for idx, t_ms in enumerate(lp_times, 1):
        add_counter(t_ms, "LocalPreview_Frame", idx, pid=2020)
        add_counter(t_ms + 0.05, "LocalPreview_Frame", 0, pid=2020)

    # CompactSched on CPU 0: python3 (pid 3001) preempts CHI_PrevRender (pid 2020) for 14ms inside [20ms..34ms]
    intern = ["swapper/0", "CHI_PrevRender", "python3"]
    # sched_waking: CHI_PrevRender woken at t=20ms by DRQ_Worker (while python3 is running on CPU 0)
    sw_abs = [
        (t0_ns + 19_000_000, 1, 3001, 2),   # python3 starts running at 19ms
        (t0_ns + 34_000_000, 0, 2020, 1),   # CHI_PrevRender finally gets CPU at 34ms (14ms Runnable!)
        (t0_ns + 47_000_000, 1, 0, 0),      # CHI_PrevRender finishes frame and sleeps at 47ms
    ]
    sw_ts_deltas = []
    prev_t = 0
    for ts_ns, _, _, _ in sw_abs:
        sw_ts_deltas.append(ts_ns - prev_t)
        prev_t = ts_ns
    wk_ts_deltas = [t0_ns + 20_000_000]  # CHI_PrevRender woken at 20ms

    compact = b"".join(_pb_bytes(5, s.encode("utf-8")) for s in intern)
    compact += _pb_packed_varints(1, sw_ts_deltas)
    compact += _pb_packed_varints(2, [x[1] for x in sw_abs])
    compact += _pb_packed_varints(3, [x[2] for x in sw_abs])
    compact += _pb_packed_varints(6, [x[3] for x in sw_abs])
    compact += _pb_packed_varints(7, wk_ts_deltas)
    compact += _pb_packed_varints(8, [2020])
    compact += _pb_packed_varints(9, [0])
    compact += _pb_packed_varints(11, [1])

    bundle = _pb_varint(1, 0) + b"".join(ftrace_events) + _pb_bytes(4, compact)
    packet = _pb_bytes(1, bundle)
    return _pb_bytes(1, packet)


class TestCamTraceAnalyzerStrict(unittest.TestCase):
    def test_frame_tracks_includes_local_preview_frame(self):
        self.assertIn("LocalPreview_Frame", ta.FRAME_TRACKS)
        for req_trk in ("CAM0_Wide_Frame", "CAM1_Tele_Frame", "MasterCam_Frame", "UMD_FrameOut"):
            self.assertIn(req_trk, ta.FRAME_TRACKS)

    def test_strict_passes_clean_60fps_all_tracks(self):
        with tempfile.TemporaryDirectory() as td:
            tr_path = os.path.join(td, "clean_60fps.json")
            steady = [16.67] * 12
            payload = _make_json_trace({
                "CAM0_Wide_Frame": _pulse_series(100_000.0, steady),
                "CAM1_Tele_Frame": _pulse_series(100_100.0, steady),
                "MasterCam_Frame": _pulse_series(100_200.0, steady),
                "UMD_FrameOut": _pulse_series(100_300.0, steady),
                "LocalPreview_Frame": _pulse_series(104_000.0, steady),
            })
            with open(tr_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ta.main(["--file", tr_path, "--strict", "--log", "none"])
            self.assertEqual(rc, 0)
            self.assertIn("LocalPreview_Frame", buf.getvalue())
            self.assertIn("[STRICT GATE PASS]", buf.getvalue())

    def test_strict_fails_nonzero_on_local_preview_gap_over_22ms(self):
        with tempfile.TemporaryDirectory() as td:
            tr_path = os.path.join(td, "lp_gap.json")
            steady = [16.67] * 10
            lp_with_gap = [16.67, 16.67, 26.50, 16.67, 16.67]
            payload = _make_json_trace({
                "CAM0_Wide_Frame": _pulse_series(100_000.0, steady),
                "MasterCam_Frame": _pulse_series(100_100.0, steady),
                "UMD_FrameOut": _pulse_series(100_200.0, steady),
                "LocalPreview_Frame": _pulse_series(103_000.0, lp_with_gap),
            })
            with open(tr_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            res = subprocess.run(
                [sys.executable, os.path.join(SCRIPTS_DIR, "cam_trace_analyzer.py"),
                 "--file", tr_path, "--strict", "--log", "none"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("[STRICT GATE FAIL]", res.stdout)
            self.assertIn("LocalPreview_Frame", res.stdout)
            self.assertIn("26.50ms", res.stdout)

            # JSON + --strict must also return non-zero while emitting structured violation details
            res_json = subprocess.run(
                [sys.executable, os.path.join(SCRIPTS_DIR, "cam_trace_analyzer.py"),
                 "--file", tr_path, "--strict", "--json", "--log", "none"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(res_json.returncode, 0)
            parsed = json.loads(res_json.stdout)
            self.assertFalse(parsed["strict"]["passed"])
            self.assertEqual(parsed["strict"]["violated_tracks"], ["LocalPreview_Frame"])
            self.assertGreaterEqual(parsed["strict"]["max_gap_ms"], 26.4)

    def test_strict_tele_active_period_vs_power_off_reopen(self):
        with tempfile.TemporaryDirectory() as td:
            # Session 1 (seq 1..4) -> PowerTransition_Active + 500ms power-off -> Session 2 (seq 1..4)
            tr_ok = os.path.join(td, "tele_power_reopen.json")
            s1 = _pulse_series(100_000.0, [16.67, 16.67, 16.67], start_seq=1)
            s2 = _pulse_series(700_000.0, [16.67, 16.67, 16.67], start_seq=1)
            payload_ok = _make_json_trace({
                "CAM0_Wide_Frame": _pulse_series(100_000.0, [16.67] * 40),
                "CAM1_Tele_Frame": s1 + s2,
                "PowerTransition_Active": [(160_000.0, 1), (680_000.0, 0)],
            })
            with open(tr_ok, "w", encoding="utf-8") as f:
                json.dump(payload_ok, f)
            rep_ok = ta.analyze_trace(tr_ok, gap_thresh_ms=22.0, log_spec="none")
            self.assertTrue(rep_ok["strict"]["passed"])
            self.assertEqual(rep_ok["frames"]["CAM1_Tele_Frame"]["inactive_boundaries"], 1)

            # Active Tele session with a real 28.5ms drop MUST fail --strict
            tr_bad = os.path.join(td, "tele_active_drop.json")
            payload_bad = _make_json_trace({
                "CAM0_Wide_Frame": _pulse_series(100_000.0, [16.67] * 10),
                "CAM1_Tele_Frame": _pulse_series(100_100.0, [16.67, 28.50, 16.67, 16.67], start_seq=1),
            })
            with open(tr_bad, "w", encoding="utf-8") as f:
                json.dump(payload_bad, f)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ta.main(["--file", tr_bad, "--strict", "--log", "none"])
            self.assertNotEqual(rc, 0)
            self.assertIn("CAM1_Tele_Frame", buf.getvalue())

    def test_strict_pftrace_preemption_attribution(self):
        with tempfile.TemporaryDirectory() as td:
            pf_path = os.path.join(td, "preempt.pftrace")
            with open(pf_path, "wb") as f:
                f.write(_make_synthetic_pftrace_with_preemption())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ta.main(["--file", pf_path, "--strict", "--log", "none"])
            out = buf.getvalue()
            self.assertEqual(rc, 1)
            self.assertIn("[STRICT GATE FAIL]", out)
            self.assertIn("LocalPreview_Frame", out)
            self.assertIn("29.00ms", out)
            self.assertIn("python3(3001)", out)

    def test_umd_log_window_and_load_test_helpers(self):
        win = dbg.UmdLogWindow()
        win.lines = [
            "2026-12-23 19:00:00.001 [UMD][HAL3][INFO] ok req_id=42",
            "2026-12-23 19:00:00.010 [UMD][SYNC][WARN] stall req_id=-1 frame drop",
            "2026-12-23 19:00:00.020 [UMD][SYNC][WARN] legacy reqid=-1 fallback",
            "2026-12-23 19:00:00.030 [UMD][STREAM][WARN] LibArgus frame gap >25ms: sensor_id=0 dt_ms=29.40 (seq=120)",
        ]
        self.assertEqual(len(win.req_id_neg1()), 2)
        self.assertEqual(len(win.libargus_frame_gaps()), 1)

        stages_ok = {
            name: {"local_preview_fps": 60.0, "local_preview_frames": (idx + 1) * 40}
            for idx, name in enumerate([
                "S2_LocalPreviewAndReload",
                "S3_SatZoomAndRapid",
                "S4_MainCamAndMode",
                "S5_ThreeASyncMatrix",
                "S6_SceneTapAeGlare",
                "S7_TeleLscControl",
                "S8_PhotoZslHdrAuto",
                "S9_NativeYuvAndVideo",
            ])
        }
        ok, _ = load_test._check_local_preview_all_stages(stages_ok, min_fps=58.0)
        self.assertTrue(ok)

        stages_drop = dict(stages_ok)
        stages_drop["S8_PhotoZslHdrAuto"] = {"local_preview_fps": 42.0, "local_preview_frames": 280}
        ok2, details2 = load_test._check_local_preview_all_stages(stages_drop, min_fps=58.0)
        self.assertFalse(ok2)
        self.assertFalse(details2["S8_PhotoZslHdrAuto"]["ok"])

        # ArgusNiceGuard clamps target_nice strictly into [-10..0] and never errors under non-root
        guard = load_test.ArgusNiceGuard(target_nice=-20)
        self.assertEqual(guard.target_nice, -10)
        with guard:
            pass
        if hasattr(os, "geteuid") and os.geteuid() != 0:
            self.assertFalse(guard.applied)
            self.assertEqual(guard.reason, "non-root")

    def test_camera_rt_guard_clamp_apply_refresh_restore(self):
        from unittest import mock

        # Priority clamping strictly <= 10 and default KMD=10 / EglStrmComm=9 mapping
        rt_default = load_test.CameraRtGuard()
        self.assertEqual(rt_default.thread_prios.get("CAM0_Wide_KMD"), 10)
        self.assertEqual(rt_default.thread_prios.get("CAM1_Tele_KMD"), 10)
        self.assertEqual(rt_default.thread_prios.get("EglStrmComm"), 9)
        self.assertLessEqual(max(rt_default.thread_prios.values()), 10)

        rt_clamped = load_test.CameraRtGuard(thread_prios={"CAM0_Wide_KMD": 55, "CHI_PrevRender": 0})
        self.assertEqual(rt_clamped.thread_prios["CAM0_Wide_KMD"], 10)
        self.assertEqual(rt_clamped.thread_prios["CHI_PrevRender"], 1)

        # Non-root graceful skip
        with mock.patch.object(os, "geteuid", return_value=1000):
            g_nr = load_test.CameraRtGuard()
            with g_nr:
                pass
            self.assertFalse(g_nr.applied)
            self.assertEqual(g_nr.reason, "non-root")

        # Root apply + refresh (late CAM1_Tele_KMD + numbered DRQ_Worker0..3 + EglStrmComm*) + clean restore
        fake_threads = {
            101: "CAM0_Wide_KMD",
            102: "CHI_ResultPipe",
            103: "CHI_PrevRender",
            104: "HTTP_Server",
            106: "DRQ_Worker0",
            107: "DRQ_Worker2",
            108: "EglStrmComm*021",
        }
        cur_sched = {tid: (os.SCHED_OTHER, 0) for tid in (101, 102, 103, 104, 105, 106, 107, 108, 109)}
        set_calls = []

        def fake_getsched(tid):
            return cur_sched[tid][0]

        def fake_getparam(tid):
            return os.sched_param(cur_sched[tid][1])

        def fake_setsched(tid, policy, param):
            set_calls.append((tid, policy, param.sched_priority))
            cur_sched[tid] = (policy, param.sched_priority)

        with mock.patch.object(os, "geteuid", return_value=0), \
             mock.patch.object(dbg, "_find_pid", return_value=999), \
             mock.patch.object(load_test.CameraRtGuard, "_scan_thread_comms",
                               side_effect=lambda _pid: dict(fake_threads)), \
             mock.patch.object(os, "sched_getscheduler", side_effect=fake_getsched), \
             mock.patch.object(os, "sched_getparam", side_effect=fake_getparam), \
             mock.patch.object(os, "sched_setscheduler", side_effect=fake_setsched):
            g = load_test.CameraRtGuard()
            with g:
                self.assertTrue(g.applied)
                self.assertEqual(cur_sched[101], (os.SCHED_FIFO, 10))
                self.assertEqual(cur_sched[102], (os.SCHED_FIFO, 8))
                self.assertEqual(cur_sched[103], (os.SCHED_FIFO, 4))
                self.assertEqual(cur_sched[104], (os.SCHED_OTHER, 0))
                self.assertEqual(cur_sched[106], (os.SCHED_FIFO, 6))
                self.assertEqual(cur_sched[107], (os.SCHED_FIFO, 6))
                self.assertEqual(cur_sched[108], (os.SCHED_FIFO, 9))
                # Lazily spawned CAM1_Tele_KMD & EglStrmComm*A81 on DUAL_SYNC / StillStream entry
                fake_threads[105] = "CAM1_Tele_KMD"
                fake_threads[109] = "EglStrmComm*A81"
                g.refresh()
                self.assertEqual(cur_sched[105], (os.SCHED_FIFO, 10))
                self.assertEqual(cur_sched[109], (os.SCHED_FIFO, 9))
            # All elevated threads cleanly restored on exit
            self.assertTrue(g.restored)
            for tid in (101, 102, 103, 105, 106, 107, 108, 109):
                self.assertEqual(cur_sched[tid], (os.SCHED_OTHER, 0))
            summ = g.summary()
            self.assertEqual(summ["threads_adjusted"], 8)
            self.assertTrue(summ["restored"])

    def test_find_pid_handles_over_15_char_linux_comm_truncation_without_self_match(self):
        from unittest import mock

        self_pid = os.getpid()
        calls = []

        def fake_run(cmd, capture_output=True, text=True):
            calls.append(cmd)
            if cmd == ["pgrep", "-x", "camera_preview_"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{self_pid}\n42424\n51515\n", stderr="")
            if cmd == ["pgrep", "-f", "camera_preview_app"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{self_pid}\n42424\n61616\n", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        fake_cmdlines = {
            self_pid: ["python3", "scripts/cam_load_test.py", "camera_preview_app"],
            42424: ["python3", "/tmp/helper.py", "camera_preview_app"],
            51515: ["/home/aa/Camera/build/bin/camera_preview_app", "--port", "8080"],
            61616: ["/home/aa/Camera/build/bin/camera_preview_app", "--port", "8080"],
        }

        with mock.patch.object(subprocess, "run", side_effect=fake_run), \
             mock.patch.object(dbg, "_read_proc_cmdline", side_effect=lambda p: fake_cmdlines.get(p, [])):
            # Exact match for 18-char process name matches truncated 15-char comm + cmdline basename
            self.assertEqual(dbg._find_pid("camera_preview_app", exact=True), 51515)
            self.assertIn(["pgrep", "-x", "camera_preview_"], calls)

        # Fallback to pgrep -f when comm was renamed, still strictly rejecting python wrapper scripts
        def fake_run_fallback(cmd, capture_output=True, text=True):
            if cmd == ["pgrep", "-x", "camera_preview_"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
            if cmd == ["pgrep", "-f", "camera_preview_app"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{self_pid}\n42424\n61616\n", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

        with mock.patch.object(subprocess, "run", side_effect=fake_run_fallback), \
             mock.patch.object(dbg, "_read_proc_cmdline", side_effect=lambda p: fake_cmdlines.get(p, [])):
            self.assertEqual(dbg._find_pid("camera_preview_app", exact=True), 61616)

    def test_argus_nice_guard_refresh_protects_newly_spawned_threads(self):
        from unittest import mock

        cur_nice = {201: 0, 202: -10, 203: 0}
        active_tids = [201, 202]

        def fake_getprio(_which, tid):
            return cur_nice[tid]

        def fake_setprio(_which, tid, prio):
            cur_nice[tid] = prio

        with mock.patch.object(os, "geteuid", return_value=0), \
             mock.patch.object(dbg, "_find_pid", return_value=800), \
             mock.patch.object(load_test.ArgusNiceGuard, "_collect_tids",
                               side_effect=lambda _pid: list(active_tids)), \
             mock.patch.object(os, "getpriority", side_effect=fake_getprio), \
             mock.patch.object(os, "setpriority", side_effect=fake_setprio):
            g = load_test.ArgusNiceGuard(target_nice=-5)
            with g:
                self.assertEqual(cur_nice[201], -5)
                self.assertEqual(cur_nice[202], -10)  # already better than -5, untouched
                # Simulate TELE power-on spawning new nvargus-daemon thread at nice 0
                active_tids.append(203)
                added = g.refresh()
                self.assertEqual(added, 1)
                self.assertEqual(cur_nice[203], -5)
            self.assertTrue(g.restored)
            self.assertEqual(cur_nice[201], 0)
            self.assertEqual(cur_nice[202], -10)
            self.assertEqual(cur_nice[203], 0)

    def test_drq_node_seq_exec_sched_and_blocker_chain_json(self):
        with tempfile.TemporaryDirectory() as td:
            tr_path = os.path.join(td, "drq_seq.json")
            steady = [16.67] * 8
            events = []
            # Clean 60fps tracks to verify --strict still passes
            for name in ("CAM0_Wide_Frame", "MasterCam_Frame", "UMD_FrameOut", "LocalPreview_Frame"):
                for ts_us, val in _pulse_series(100_000.0, steady):
                    events.append({"ph": "C", "ts": ts_us, "pid": 1000, "tid": 1001,
                                   "name": name, "args": {"val": val}})
            # DRQ multi-stage B/E + b/e events for req=10
            t0 = 100_500.0
            # AeSync::Seq1 (Exec=1.2ms) -> AeSync::Seq2 (SchedDelay=0.4ms, Exec=2.5ms) -> Slave3AIpc (WaitDep=2.9ms) -> Hal3ResultJoin (WaitDep=3.8ms)
            events += [
                {"ph": "b", "ts": t0, "pid": 1000, "id": 1, "name": "DRQ::WaitDep[AeSync::Seq1;req=10;blocker=SyncFrame_Fence]"},
                {"ph": "e", "ts": t0 + 100.0, "pid": 1000, "id": 1, "name": "DRQ::WaitDep[AeSync::Seq1;req=10;blocker=SyncFrame_Fence]"},
                {"ph": "b", "ts": t0 + 100.0, "pid": 1000, "id": 1, "name": "DRQ::SchedDelay[AeSync::Seq1;req=10;blocker=SyncFrame_Fence]"},
                {"ph": "e", "ts": t0 + 250.0, "pid": 1000, "id": 1, "name": "DRQ::SchedDelay[AeSync::Seq1;req=10;blocker=SyncFrame_Fence]"},
                {"ph": "B", "ts": t0 + 250.0, "pid": 1000, "tid": 101, "name": "DRQ::Exec[AeSync::Seq1;req=10;blocker=SyncFrame_Fence]"},
                {"ph": "E", "ts": t0 + 1450.0, "pid": 1000, "tid": 101, "name": "DRQ::Exec[AeSync::Seq1;req=10;blocker=SyncFrame_Fence]"},
                {"ph": "b", "ts": t0 + 1450.0, "pid": 1000, "id": 2, "name": "DRQ::SchedDelay[AeSync::Seq2;req=10;blocker=AeSync::Seq1]"},
                {"ph": "e", "ts": t0 + 1850.0, "pid": 1000, "id": 2, "name": "DRQ::SchedDelay[AeSync::Seq2;req=10;blocker=AeSync::Seq1]"},
                {"ph": "B", "ts": t0 + 1850.0, "pid": 1000, "tid": 102, "name": "DRQ::Exec[AeSync::Seq2;req=10;blocker=AeSync::Seq1]"},
                {"ph": "E", "ts": t0 + 4350.0, "pid": 1000, "tid": 102, "name": "DRQ::Exec[AeSync::Seq2;req=10;blocker=AeSync::Seq1]"},
                {"ph": "b", "ts": t0 + 1450.0, "pid": 1000, "id": 3, "name": "DRQ::WaitDep[Slave3AIpc::Seq1;req=10;blocker=AeSync::Seq2]"},
                {"ph": "e", "ts": t0 + 4350.0, "pid": 1000, "id": 3, "name": "DRQ::WaitDep[Slave3AIpc::Seq1;req=10;blocker=AeSync::Seq2]"},
                {"ph": "B", "ts": t0 + 4400.0, "pid": 1000, "tid": 103, "name": "DRQ::Exec[Slave3AIpc::Seq1;req=10;blocker=AeSync::Seq2]"},
                {"ph": "E", "ts": t0 + 5200.0, "pid": 1000, "tid": 103, "name": "DRQ::Exec[Slave3AIpc::Seq1;req=10;blocker=AeSync::Seq2]"},
                {"ph": "b", "ts": t0 + 1400.0, "pid": 1000, "id": 4, "name": "DRQ::WaitDep[Hal3ResultJoin::Seq1;req=10;blocker=Slave3AIpc::Seq1]"},
                {"ph": "e", "ts": t0 + 5200.0, "pid": 1000, "id": 4, "name": "DRQ::WaitDep[Hal3ResultJoin::Seq1;req=10;blocker=Slave3AIpc::Seq1]"},
                {"ph": "B", "ts": t0 + 5220.0, "pid": 1000, "tid": 104, "name": "DRQ::Exec[Hal3ResultJoin::Seq1;req=10;blocker=Slave3AIpc::Seq1]"},
                {"ph": "E", "ts": t0 + 5300.0, "pid": 1000, "tid": 104, "name": "DRQ::Exec[Hal3ResultJoin::Seq1;req=10;blocker=Slave3AIpc::Seq1]"},
            ]
            with open(tr_path, "w", encoding="utf-8") as f:
                json.dump({"traceEvents": events}, f)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ta.main(["--file", tr_path, "--strict", "--log", "none"])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("[STRICT GATE PASS]", out)
            self.assertIn("2b. CamX DRQ Node::Seq Latency, SchedDelay & WaitDep Blocker Chains", out)
            self.assertIn("AeSync::Seq2", out)
            self.assertIn("Hal3ResultJoin::Seq1 <- Slave3AIpc::Seq1 <- AeSync::Seq2 <- AeSync::Seq1 <- SyncFrame_Fence", out)

            rep = ta.analyze_trace(tr_path, log_spec="none")
            drq_seq = rep["drq_seq"]
            self.assertEqual(drq_seq["exec_top"][0]["node_seq"], "AeSync::Seq2")
            self.assertAlmostEqual(drq_seq["exec_top"][0]["max_ms"], 2.5, places=2)
            self.assertEqual(drq_seq["sched_delay"][0]["node_seq"], "AeSync::Seq2")
            self.assertAlmostEqual(drq_seq["sched_delay"][0]["max_ms"], 0.4, places=2)
            self.assertEqual(
                drq_seq["blocker_chains"][0]["chain"],
                "Hal3ResultJoin::Seq1 <- Slave3AIpc::Seq1 <- AeSync::Seq2 <- AeSync::Seq1 <- SyncFrame_Fence",
            )

    def test_drq_node_seq_pftrace_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            pf_path = os.path.join(td, "drq_seq.pftrace")
            t0_ns = 2_000_000_000
            evs = []

            def add_print(rel_ms: float, text: str, pid: int = 2100):
                ts_ns = t0_ns + int(rel_ms * 1_000_000)
                pr = _pb_bytes(2, (text + "\n").encode("utf-8"))
                ev = _pb_varint(1, ts_ns) + _pb_varint(2, pid) + _pb_bytes(3, pr)
                evs.append(_pb_bytes(2, ev))

            add_print(0.0, "S|2000|DRQ::WaitDep[StreamDispatch::Seq1;req=7;blocker=SceneAnalysis::Seq1]|11", 2101)
            add_print(0.3, "F|2000|DRQ::WaitDep[StreamDispatch::Seq1;req=7;blocker=SceneAnalysis::Seq1]|11", 2101)
            add_print(0.3, "S|2000|DRQ::SchedDelay[StreamDispatch::Seq1;req=7;blocker=SceneAnalysis::Seq1]|11", 2101)
            add_print(0.5, "F|2000|DRQ::SchedDelay[StreamDispatch::Seq1;req=7;blocker=SceneAnalysis::Seq1]|11", 2101)
            add_print(0.5, "B|2000|DRQ::Exec[StreamDispatch::Seq1;req=7;blocker=SceneAnalysis::Seq1]", 2102)
            add_print(1.1, "E|2000", 2102)

            bundle = _pb_varint(1, 0) + b"".join(evs)
            packet = _pb_bytes(1, bundle)
            with open(pf_path, "wb") as f:
                f.write(_pb_bytes(1, packet))

            rep = ta.analyze_trace(pf_path, log_spec="none")
            drq_seq = rep["drq_seq"]
            self.assertEqual(drq_seq["exec_top"][0]["node_seq"], "StreamDispatch::Seq1")
            self.assertAlmostEqual(drq_seq["exec_top"][0]["max_ms"], 0.6, places=2)
            self.assertAlmostEqual(drq_seq["sched_delay"][0]["max_ms"], 0.2, places=2)
            self.assertEqual(drq_seq["wait_dep_blockers"][0]["blocker"], "SceneAnalysis::Seq1")
            self.assertAlmostEqual(drq_seq["wait_dep_blockers"][0]["max_ms"], 0.3, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
