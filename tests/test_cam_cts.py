#!/usr/bin/env python3
"""Offline unit test suite for Camera CTS refactor (scripts/cts/, scripts/cts_runner.py).

Strictly offline: never touches CSI, :8080, or live camera processes.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import cam_debug_lib as dbg  # noqa: E402
import cam_load_test as load_test  # noqa: E402
import cts  # noqa: E402
from cts import (  # noqa: E402
    CtsContext,
    DEFAULT_THRESHOLDS,
    STAGE_ORDER,
    aggregate_suite_verdict,
    harness as H,
    load_thresholds,
    make_case_result,
    stage_iq_offline,
    stage_lifecycle,
    stage_recording,
    stage_stress_mem,
    stage_timing,
    stage_zoom_sync,
    validate_case_result,
)
import cts_runner  # noqa: E402


def _make_nv12_bytes(w: int, h: int, bgr_val: tuple, seam_bgr: tuple = None) -> bytes:
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[:, :, 0] = bgr_val[0]
    bgr[:, :, 1] = bgr_val[1]
    bgr[:, :, 2] = bgr_val[2]
    if seam_bgr is not None:
        bgr[h // 2 :, :, 0] = seam_bgr[0]
        bgr[h // 2 :, :, 1] = seam_bgr[1]
        bgr[h // 2 :, :, 2] = seam_bgr[2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y_sz = w * h
    uv_sz = y_sz // 4
    y = i420[:y_sz]
    u = i420[y_sz : y_sz + uv_sz].reshape(h // 2, w // 2)
    v = i420[y_sz + uv_sz : y_sz + 2 * uv_sz].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return np.concatenate([y, uv.reshape(-1)]).tobytes()


def _make_60fps_counters(num_frames: int = 120, spike_at_idx: int = -1, spike_extra_ms: float = 0.0):
    period_us = 16667.0
    counters = []
    t_us = 1_000_000.0
    for seq in range(1, num_frames + 1):
        if spike_at_idx > 0 and seq == spike_at_idx:
            t_us += spike_extra_ms * 1000.0
        for track, offset in (("CAM0_Wide_Frame", 0.0), ("MasterCam_Frame", 200.0), ("UMD_FrameOut", 350.0)):
            counters.append((t_us + offset, track, seq))
            counters.append((t_us + offset + 40.0, track, 0))
        t_us += period_us
    return counters


class TestThresholdsAndSchema(unittest.TestCase):
    def test_default_thresholds_align_with_perf_baseline(self):
        self.assertAlmostEqual(DEFAULT_THRESHOLDS.frame_period_ms, 16.67, places=2)
        self.assertEqual(DEFAULT_THRESHOLDS.ci_pss_budget_mb, 200.0)
        self.assertEqual(DEFAULT_THRESHOLDS.gap_thresh_ms, 22.0)
        self.assertEqual(DEFAULT_THRESHOLDS.max_stop_ms, 30.0)
        self.assertEqual(DEFAULT_THRESHOLDS.single_wide_pss_max_mb, 160.0)
        self.assertEqual(DEFAULT_THRESHOLDS.zoom_http_max_ms, 30.0)
        self.assertEqual(DEFAULT_THRESHOLDS.zoom_hot_standby_cooldown_s, 5.5)
        self.assertGreaterEqual(DEFAULT_THRESHOLDS.zoom_settle_timeout_s, 6.5)
        self.assertEqual(DEFAULT_THRESHOLDS.exposure_cap_ms, 25.0)
        self.assertGreaterEqual(DEFAULT_THRESHOLDS.iq_min_pair_frames, 10)
        self.assertAlmostEqual(DEFAULT_THRESHOLDS.iq_dual_fov_scale, 2.45, places=2)
        self.assertAlmostEqual(DEFAULT_THRESHOLDS.iq_tele_center_roi_frac, 0.70, places=2)
        self.assertEqual(DEFAULT_THRESHOLDS.max_req_id_neg1, 0)
        for stage in STAGE_ORDER:
            sub = DEFAULT_THRESHOLDS.for_stage(stage)
            self.assertIsInstance(sub, dict)
            self.assertGreater(len(sub), 0)

    def test_load_thresholds_json_and_rejects_unknown_keys(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "th.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"ci_pss_budget_mb": 190.0, "max_stop_ms": 20.0}, f)
            loaded = load_thresholds(json_path=p, overrides={"gap_thresh_ms": 20.5})
            self.assertEqual(loaded.ci_pss_budget_mb, 190.0)
            self.assertEqual(loaded.max_stop_ms, 20.0)
            self.assertEqual(loaded.gap_thresh_ms, 20.5)

            bad = os.path.join(td, "bad.json")
            with open(bad, "w", encoding="utf-8") as f:
                json.dump({"nonexistent_key": 123}, f)
            with self.assertRaises(ValueError):
                load_thresholds(json_path=bad)
            with self.assertRaises(ValueError):
                load_thresholds(overrides={"bogus": 1})

    def test_unified_result_schema_validation(self):
        ok_res = make_case_result("timing", "PASS", {"fps": 60.0}, {"gap_thresh_ms": 22.0}, [])
        validate_case_result(ok_res)
        self.assertEqual(
            set(ok_res.keys()), {"case", "verdict", "metrics", "thresholds", "artifacts"}
        )

        with self.assertRaises(ValueError):
            make_case_result("timing", "UNKNOWN", {}, {}, [])

        bad_extra = dict(ok_res, extra_field=1)
        with self.assertRaises(ValueError):
            validate_case_result(bad_extra)

        self.assertEqual(aggregate_suite_verdict([ok_res]), "PASS")
        fail_res = make_case_result("lifecycle", "FAIL", {}, {}, [])
        self.assertEqual(aggregate_suite_verdict([ok_res, fail_res]), "FAIL")
        dry_res = make_case_result("lifecycle", "DRY_RUN", {}, {}, [])
        self.assertEqual(aggregate_suite_verdict([dry_res]), "DRY_RUN")


class TestHarnessPrimitives(unittest.TestCase):
    def test_temp_file_cleaner_and_keep_mode(self):
        with tempfile.TemporaryDirectory() as td:
            f1 = os.path.join(td, "clip.nv12")
            f1_meta = f1 + ".meta.txt"
            pfx = os.path.join(td, "vid_test")
            f2 = pfx + "_wide.nv12"
            for p in (f1, f1_meta, f2):
                with open(p, "wb") as fh:
                    fh.write(b"1234")

            with H.TempFileCleaner(keep=False) as cleaner:
                cleaner.track(f1)
                cleaner.track(pfx)
            self.assertFalse(os.path.exists(f1))
            self.assertFalse(os.path.exists(f1_meta))
            self.assertFalse(os.path.exists(f2))

            f3 = os.path.join(td, "keep.nv12")
            with open(f3, "wb") as fh:
                fh.write(b"keep")
            with H.TempFileCleaner(keep=True) as cleaner_keep:
                cleaner_keep.track(f3)
            self.assertTrue(os.path.exists(f3))

    def test_tsc_sof_monotonicity_and_umd_log_scanner(self):
        clean_logs = [
            "2026-12-28 16:00:00 [UMD][STREAM][INFO] LibArgus sensor-id=0 selected mode 1280x720 tsc=1 sof_ns=1000000000",
            "2026-12-28 16:00:01 [UMD][STREAM][INFO] LibArgus sensor-id=0 frame sof_ns=1016670000",
            "2026-12-28 16:00:02 [UMD][HAL3][INFO] req_id=42 ok",
        ]
        counters = _make_60fps_counters(60)
        mono_ok = dbg.check_tsc_sof_monotonicity(clean_logs, counters)
        self.assertTrue(mono_ok["passed"])
        self.assertEqual(mono_ok["tsc_enabled_count"], 1)
        self.assertEqual(mono_ok["tsc_disabled_count"], 0)
        self.assertEqual(mono_ok["sof_regression_count"], 0)

        # tsc=0 + SOF regression + trace sequence regression must fail
        bad_logs = clean_logs + [
            "2026-12-28 16:00:03 [UMD][STREAM][INFO] LibArgus sensor-id=0 fallback tsc=0 sof_ns=1010000000",
            "2026-12-28 16:00:04 [UMD][DRQ][ERR] DEADLINE_EXCEEDED req_id=-1 frame=-1 [DROP]",
        ]
        bad_counters = list(counters) + [(2_500_000.0, "MasterCam_Frame", 10)]  # seq regressed from 60 -> 10
        mono_bad = dbg.check_tsc_sof_monotonicity(bad_logs, bad_counters)
        self.assertFalse(mono_bad["passed"])
        self.assertEqual(mono_bad["tsc_disabled_count"], 1)
        self.assertEqual(mono_bad["sof_regression_count"], 1)
        self.assertFalse(mono_bad["track_monotonic_ok"])

        scan = dbg.scan_umd_log_lines(bad_logs)
        self.assertEqual(scan["counts"]["req_id_neg1"], 1)
        self.assertEqual(scan["counts"]["err"], 1)
        self.assertEqual(scan["counts"]["tsc_disabled"], 1)

    def test_summarize_memory_samples_and_smaps_provenance(self):
        samples_sudo = [
            {
                "phase": "baseline",
                "tot_rss_mb": 148.0,
                "tot_pss_mb": 135.0,
                "app": {"pid": 100, "rss_mb": 38.0, "pss_mb": 30.0, "source": "smaps_rollup"},
                "argus": {"pid": 200, "rss_mb": 110.0, "pss_mb": 105.0, "source": "smaps_rollup"},
            },
            {
                "phase": "peak",
                "tot_rss_mb": 182.0,
                "tot_pss_mb": 168.0,
                "app": {"pid": 100, "rss_mb": 44.0, "pss_mb": 36.0, "source": "smaps_rollup"},
                "argus": {"pid": 200, "rss_mb": 138.0, "pss_mb": 132.0, "source": "smaps_rollup"},
            },
            {
                "phase": "post",
                "tot_rss_mb": 152.0,
                "tot_pss_mb": 141.0,
                "app": {"pid": 100, "rss_mb": 39.0, "pss_mb": 31.0, "source": "smaps_rollup"},
                "argus": {"pid": 200, "rss_mb": 113.0, "pss_mb": 110.0, "source": "smaps_rollup"},
            },
        ]
        s = dbg.summarize_memory_samples(samples_sudo)
        self.assertTrue(s["smaps_rollup_verified"])
        self.assertEqual(s["baseline_pss_mb"], 135.0)
        self.assertEqual(s["peak_pss_mb"], 168.0)
        self.assertEqual(s["post_pss_mb"], 141.0)
        self.assertEqual(s["rebound_delta_pss_mb"], 6.0)

        # Non-sudo fallback must be surfaced as smaps_rollup_verified=False
        samples_nonsudo = [dict(samples_sudo[0])]
        samples_nonsudo[0]["argus"] = {"pid": 200, "rss_mb": 260.0, "pss_mb": 260.0, "source": "status_VmRSS"}
        s_ns = dbg.summarize_memory_samples(samples_nonsudo)
        self.assertFalse(s_ns["smaps_rollup_verified"])

    def test_app_runtime_path_resolution_and_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            worktree_root = os.path.join(td, "worktree")
            default_app = os.path.join(td, "Camera")
            env_app = os.path.join(td, "env_cam")
            os.makedirs(os.path.join(worktree_root, "config"), exist_ok=True)
            os.makedirs(os.path.join(worktree_root, "logs", "umd"), exist_ok=True)
            with open(os.path.join(worktree_root, "config", "cam_override_settings.txt"), "w", encoding="utf-8") as f:
                f.write("traceMask=0x0000;\n")

            # 1. Fallback root missing -> resolves to repo/worktree root
            p_repo = dbg.resolve_app_runtime_paths(
                env={},
                cmdline=[],
                probe_proc=False,
                fallback_root=default_app,
                repo_root=worktree_root,
            )
            self.assertEqual(p_repo["cfg_file"], os.path.join(worktree_root, "config", "cam_override_settings.txt"))
            self.assertEqual(p_repo["umd_log_dir"], os.path.join(worktree_root, "logs", "umd"))
            self.assertEqual(p_repo["cfg_source"], "repo_root")

            # 2. Default app root (/home/aa/Camera equivalent) exists -> preferred over worktree
            os.makedirs(os.path.join(default_app, "config"), exist_ok=True)
            os.makedirs(os.path.join(default_app, "logs", "umd"), exist_ok=True)
            with open(os.path.join(default_app, "config", "cam_override_settings.txt"), "w", encoding="utf-8") as f:
                f.write("traceMask=0x0000;\n")
            p_def = dbg.resolve_app_runtime_paths(
                env={},
                cmdline=["/home/aa/Camera/build/bin/camera_preview_app", "--fps", "60"],
                probe_proc=False,
                fallback_root=default_app,
                repo_root=worktree_root,
            )
            self.assertEqual(p_def["cfg_file"], os.path.join(default_app, "config", "cam_override_settings.txt"))
            self.assertEqual(p_def["umd_log_dir"], os.path.join(default_app, "logs", "umd"))
            self.assertEqual(p_def["cfg_source"], "default_app_root")
            self.assertEqual(p_def["umd_log_source"], "default_app_root")

            # 3. Running app --config / --log-dir overrides default app root (including relative paths + cwd)
            p_proc = dbg.resolve_app_runtime_paths(
                env={},
                cmdline=[
                    "camera_preview_app",
                    "--config",
                    "config/cam_override_settings.txt",
                    "--log-dir=logs",
                ],
                proc_cwd=worktree_root,
                probe_proc=False,
                fallback_root=default_app,
                repo_root=worktree_root,
            )
            self.assertEqual(p_proc["cfg_file"], os.path.join(worktree_root, "config", "cam_override_settings.txt"))
            self.assertEqual(p_proc["umd_log_dir"], os.path.join(worktree_root, "logs", "umd"))
            self.assertEqual(p_proc["cfg_source"], "proc:--config")
            self.assertEqual(p_proc["umd_log_source"], "proc:--log-dir")

            # 4. CAM_APP_ROOT & explicit CAM_CFG_FILE / CAM_UMD_LOG_DIR take highest precedence
            p_env_root = dbg.resolve_app_runtime_paths(
                env={"CAM_APP_ROOT": env_app},
                cmdline=[],
                probe_proc=False,
                fallback_root=default_app,
                repo_root=worktree_root,
            )
            self.assertEqual(p_env_root["cfg_file"], os.path.join(env_app, "config", "cam_override_settings.txt"))
            self.assertEqual(p_env_root["umd_log_dir"], os.path.join(env_app, "logs", "umd"))
            self.assertEqual(p_env_root["cfg_source"], "env:CAM_APP_ROOT")

            custom_cfg = os.path.join(td, "custom.txt")
            custom_umd = os.path.join(td, "custom_umd")
            p_env_direct = dbg.resolve_app_runtime_paths(
                env={"CAM_APP_ROOT": env_app, "CAM_CFG_FILE": custom_cfg, "CAM_UMD_LOG_DIR": custom_umd},
                cmdline=[],
                probe_proc=False,
                fallback_root=default_app,
                repo_root=worktree_root,
            )
            self.assertEqual(p_env_direct["cfg_file"], custom_cfg)
            self.assertEqual(p_env_direct["umd_log_dir"], custom_umd)
            self.assertEqual(p_env_direct["cfg_source"], "env:CAM_CFG_FILE")
            self.assertEqual(p_env_direct["umd_log_source"], "env:CAM_UMD_LOG_DIR")

            # 5. UmdLogWindow dynamically honors CAM_UMD_LOG_DIR
            os.makedirs(custom_umd, exist_ok=True)
            log_file = os.path.join(custom_umd, "cam_umd_20261228_170000.log")
            with open(log_file, "w", encoding="utf-8") as f:
                f.write("before line\n")
            old_env = os.environ.get("CAM_UMD_LOG_DIR")
            os.environ["CAM_UMD_LOG_DIR"] = custom_umd
            try:
                with dbg.UmdLogWindow() as lw:
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write("2026-12-28 17:00:01 [UMD][STATUS][INFO] hello\n")
                self.assertEqual(lw.log_dir, custom_umd)
                self.assertEqual(len(lw.lines), 1)
                self.assertIn("hello", lw.lines[0])
            finally:
                if old_env is None:
                    os.environ.pop("CAM_UMD_LOG_DIR", None)
                else:
                    os.environ["CAM_UMD_LOG_DIR"] = old_env

            # 6. cam_diag.sh status honors CAM_CFG_FILE / CAM_UMD_LOG_DIR
            with open(custom_cfg, "w", encoding="utf-8") as f:
                f.write("traceMask=0x0000;\n")
            sh_env = os.environ.copy()
            sh_env["CAM_CFG_FILE"] = custom_cfg
            sh_env["CAM_UMD_LOG_DIR"] = custom_umd
            r_sh = subprocess.run(
                ["bash", os.path.join(SCRIPTS_DIR, "cam_diag.sh"), "status"],
                capture_output=True,
                text=True,
                env=sh_env,
                check=True,
            )
            self.assertIn(f"Config file    : {custom_cfg}", r_sh.stdout)
            self.assertIn(log_file, r_sh.stdout)

    def test_safe_json_artifact_unique_name_chown_and_tmp_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Unique artifact path includes timestamp + PID to avoid clobbering fixed root files
            uniq = dbg.make_unique_artifact_path(td, "cts_recording_both")
            self.assertTrue(os.path.basename(uniq).startswith("cts_recording_both_"))
            self.assertIn(f"_pid{os.getpid()}.json", uniq)

            # 2. Restores SUDO_UID/SUDO_GID ownership on write when running under sudo
            chown_calls = []
            with mock.patch.dict(os.environ, {"SUDO_UID": "1000", "SUDO_GID": "1001"}), mock.patch.object(
                os, "chown", side_effect=lambda p, u, g: chown_calls.append((p, u, g))
            ):
                saved = H.save_json_artifact(uniq, {"ok": True})
            self.assertEqual(saved, os.path.abspath(uniq))
            self.assertTrue(os.path.isfile(saved))
            self.assertTrue(any(p == saved and u == 1000 and g == 1001 for p, u, g in chown_calls))

            # 3. PermissionError on primary target cleanly falls back to /tmp (fallback_dir)
            fb_dir = os.path.join(td, "tmp_fallback")
            blocked_path = os.path.join(td, "blocked_dir", "cts_recording_both.json")
            real_atomic = dbg._atomic_write_json

            def _fail_primary_only(target_path, payload):
                if os.path.abspath(target_path) == os.path.abspath(blocked_path):
                    raise PermissionError("simulated root-owned dir")
                return real_atomic(target_path, payload)

            with mock.patch.object(dbg, "_atomic_write_json", side_effect=_fail_primary_only):
                fb_saved = H.save_json_artifact(blocked_path, {"fallback": 1}, fallback_dir=fb_dir)
            self.assertTrue(fb_saved.startswith(os.path.abspath(fb_dir)))
            self.assertIn(f"_pid{os.getpid()}.json", fb_saved)
            with open(fb_saved, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"fallback": 1})


class TestAtomicStagesOffline(unittest.TestCase):
    def test_stage_lifecycle_evaluation_pass_and_fail(self):
        th = DEFAULT_THRESHOLDS.for_stage("lifecycle")
        good = {
            "contract": {"stats_ok": True, "streams_ok": True},
            "repeat_start_stop": {
                "preview_demand_ok": True,
                "recording_cycles_ok": True,
                "max_stop_ms": 4.2,
                "idle_stop_ok": True,
            },
            "illegal_params": {
                "invalid_format_rejected": True,
                "unknown_endpoint_status": 404,
                "negative_zoom_guarded": True,
                "post_illegal_stats_ok": True,
            },
            "release_check": {
                "demand_off": True,
                "recording_idle": True,
                "temp_files_cleaned": True,
                "config_clean": True,
            },
            "delta_drops": {"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0},
            "umd_log_audit": {"counts": {"err": 0, "req_id_neg1": 0}},
        }
        ok, checks = stage_lifecycle.evaluate_lifecycle_metrics(good, th)
        self.assertTrue(ok, checks)

        bad = json.loads(json.dumps(good))
        bad["repeat_start_stop"]["max_stop_ms"] = 45.0
        bad["umd_log_audit"]["counts"]["req_id_neg1"] = 1
        ok2, checks2 = stage_lifecycle.evaluate_lifecycle_metrics(bad, th)
        self.assertFalse(ok2)
        self.assertFalse(checks2["repeat_stop_latency_ok"])
        self.assertFalse(checks2["zero_req_id_neg1"])

    def test_stage_timing_offline_trace_and_log(self):
        th = DEFAULT_THRESHOLDS.for_stage("timing")
        with tempfile.TemporaryDirectory() as td:
            # Build Chrome-trace JSON compatible with test_trace_perf.parse_json_atrace
            events = []
            for ts_us, name, val in _make_60fps_counters(100):
                events.append({"ph": "C", "ts": ts_us, "name": name, "args": {"val": val}})
            tr_clean = os.path.join(td, "clean_trace.json")
            with open(tr_clean, "w", encoding="utf-8") as f:
                json.dump({"traceEvents": events}, f)

            log_clean = os.path.join(td, "clean.log")
            with open(log_clean, "w", encoding="utf-8") as f:
                f.write("2026-12-28 16:00:00 [UMD][STREAM][INFO] sensor-id=0 tsc=1 sof_ns=1000000000\n")
                f.write("2026-12-28 16:00:01 [UMD][STREAM][INFO] sensor-id=0 tsc=1 sof_ns=1016670000\n")

            ctx_ok = CtsContext(trace_file=tr_clean, umd_log_file=log_clean)
            res_ok = stage_timing.run(ctx_ok)
            validate_case_result(res_ok)
            self.assertEqual(res_ok["verdict"], "PASS", res_ok["metrics"]["checks"])
            self.assertAlmostEqual(res_ok["metrics"]["primary_fps"], 60.0, delta=0.5)

            # Inject 30ms gap + req_id=-1
            bad_events = []
            for ts_us, name, val in _make_60fps_counters(100, spike_at_idx=50, spike_extra_ms=14.0):
                bad_events.append({"ph": "C", "ts": ts_us, "name": name, "args": {"val": val}})
            tr_bad = os.path.join(td, "bad_trace.json")
            with open(tr_bad, "w", encoding="utf-8") as f:
                json.dump({"traceEvents": bad_events}, f)
            log_bad = os.path.join(td, "bad.log")
            with open(log_bad, "w", encoding="utf-8") as f:
                f.write("2026-12-28 16:00:02 [UMD][DRQ][ERR] req_id=-1 frame=-1 [DROP]\n")

            res_bad = stage_timing.run(CtsContext(trace_file=tr_bad, umd_log_file=log_bad))
            validate_case_result(res_bad)
            self.assertEqual(res_bad["verdict"], "FAIL")
            self.assertFalse(res_bad["metrics"]["checks"]["frame_gaps_within_thresh"])
            self.assertFalse(res_bad["metrics"]["checks"]["zero_req_id_neg1"])

    def test_stage_zoom_sync_evaluation(self):
        th = DEFAULT_THRESHOLDS.for_stage("zoom_sync")
        good = {
            "zoom_switch": {
                "zoom_http_max_ms": 8.5,
                "settled_single_tele": True,
                "tele_active_cam": "TELE",
                "settled_single_wide": True,
                "wide_active_cam": "WIDE",
            },
            "dual_sync": {"mode": "DUAL_SYNC", "sync_locked": True},
            "three_a_matrix": {
                "matrix_transitions_ok": True,
                "y_delta": 1.8,
                "cb_delta": -0.9,
                "cr_delta": 1.1,
            },
            "delta_drops": {"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0},
            "umd_log_audit": {"counts": {"err": 0, "req_id_neg1": 0}},
        }
        ok, _ = stage_zoom_sync.evaluate_zoom_sync_metrics(good, th)
        self.assertTrue(ok)

        bad = json.loads(json.dumps(good))
        bad["zoom_switch"]["zoom_http_max_ms"] = 35.2
        ok2, checks2 = stage_zoom_sync.evaluate_zoom_sync_metrics(bad, th)
        self.assertFalse(ok2)
        self.assertFalse(checks2["zoom_http_non_blocking"])

        # Cooldown-aware settle timeout must strictly exceed the 5.5s hot-standby cooldown
        self.assertGreaterEqual(stage_zoom_sync.resolve_settle_timeout_s(th), 6.5)
        self.assertGreater(
            stage_zoom_sync.resolve_settle_timeout_s({"zoom_hot_standby_cooldown_s": 5.5, "zoom_settle_timeout_s": 4.5}),
            5.5,
        )
        dry_zoom = stage_zoom_sync.run(CtsContext(dry_run=True))
        self.assertGreaterEqual(dry_zoom["metrics"]["settle_timeout_s"], 6.5)

    def test_stage_recording_normalizes_pr1_report_for_all_modes(self):
        th = DEFAULT_THRESHOLDS.for_stage("recording")
        for mode in ("finished", "dual-raw", "both"):
            sample_rep = {
                "record_mode": mode,
                "trace_file": "/tmp/sample.pftrace",
                "phase_windows_ms": {p: [0.0, 1000.0] for p in stage_recording.EXPECTED_PHASES},
                "events": {
                    "record_start": {"latency_ms": 3.1},
                    "record_stop": {"latency_ms": 4.8},
                    "record_finalized": {"finished": {"ok": True, "wait_ms": 55.0, "state": "IDLE"}},
                },
                "tracks_analysis": {"max_gap_ms": 17.4, "thresh_violations": 0, "passed": True},
                "perfetto_strict": {"passed": True},
                "memory_summary": {"baseline_pss_mb": 140.0, "peak_pss_mb": 162.0, "post_pss_mb": 142.0},
                "delta_drops": {"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0},
                "umd_log_audit": {"req_id_neg1_count": 0, "err_count": 0, "gap_gt_25ms_count": 0},
                "recorded_files": [{"path": "/tmp/a.nv12", "approx_frames": 240, "cleaned": True}],
                "checks": {
                    "start_succeeded": True,
                    "stop_succeeded": True,
                    "stop_non_blocking_lt_thresh": True,
                    "async_finalized_ok": True,
                    "recorded_files_non_empty": True,
                    "zero_new_drops": True,
                    "zero_umd_req_id_neg1": True,
                    "zero_umd_errors": True,
                    "zero_libargus_gap_gt_25ms": True,
                    "ram_pss_under_budget": True,
                    "phase_gaps_within_thresh": True,
                    "perfetto_strict_zero_gap": True,
                },
            }
            norm = stage_recording.normalize_record_verify_report(sample_rep, th, report_path="/tmp/rep.json")
            validate_case_result(norm)
            self.assertEqual(norm["case"], "recording")
            self.assertEqual(norm["verdict"], "PASS")
            self.assertEqual(norm["metrics"]["record_mode"], mode)
            self.assertEqual(len(norm["metrics"]["phases"]), 5)
            self.assertIn("/tmp/rep.json", norm["artifacts"])

        # Invalid record mode fails closed
        bad_mode = stage_recording.run(CtsContext(record_mode="invalid_mode", dry_run=True))
        self.assertEqual(bad_mode["verdict"], "FAIL")

    def test_stage_stress_mem_baseline_peak_rebound(self):
        th = DEFAULT_THRESHOLDS.for_stage("stress_mem")
        mk = lambda phase, rss, pss, src="smaps_rollup": {
            "phase": phase,
            "tot_rss_mb": rss,
            "tot_pss_mb": pss,
            "app": {"pid": 1, "rss_mb": rss * 0.25, "pss_mb": pss * 0.25, "source": src},
            "argus": {"pid": 2, "rss_mb": rss * 0.75, "pss_mb": pss * 0.75, "source": src},
        }
        good_series = [mk("base", 150.0, 140.0), mk("peak", 185.0, 172.0), mk("post", 156.0, 146.0)]
        ok, m_ok = stage_stress_mem.evaluate_stress_mem(
            good_series,
            th,
            delta_drops={"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0},
            umd_log_audit={"counts": {"err": 0, "req_id_neg1": 0}},
            steady_fps=60.0,
            require_smaps_rollup=True,
        )
        self.assertTrue(ok, m_ok["checks"])

        # Peak >= 200MB or rebound leak > 15MB fails
        leak_series = [mk("base", 150.0, 140.0), mk("peak", 220.0, 205.0), mk("post", 185.0, 170.0)]
        ok2, m_bad = stage_stress_mem.evaluate_stress_mem(leak_series, th, require_smaps_rollup=True)
        self.assertFalse(ok2)
        self.assertFalse(m_bad["checks"]["peak_pss_under_budget"])
        self.assertFalse(m_bad["checks"]["rebound_delta_within_thresh"])

    def test_stage_stress_mem_exposure_capped_vs_real_failures(self):
        th = DEFAULT_THRESHOLDS.for_stage("stress_mem")
        mk = lambda phase, rss, pss: {
            "phase": phase,
            "tot_rss_mb": rss,
            "tot_pss_mb": pss,
            "app": {"pid": 1, "rss_mb": rss * 0.25, "pss_mb": pss * 0.25, "source": "smaps_rollup"},
            "argus": {"pid": 2, "rss_mb": rss * 0.75, "pss_mb": pss * 0.75, "source": "smaps_rollup"},
        }
        good_series = [mk("base", 167.0, 146.0), mk("peak", 176.0, 153.0), mk("post", 167.0, 146.0)]
        zero_drops = {"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0}
        clean_log = {"counts": {"err": 0, "req_id_neg1": 0}}

        # 1. Indoor dim lighting (exp=30.0ms >= 25ms) capping at 30.0fps with 0 drops & good PSS -> PASS + exposure-capped note
        ok_dim, m_dim = stage_stress_mem.evaluate_stress_mem(
            good_series,
            th,
            delta_drops=zero_drops,
            umd_log_audit=clean_log,
            steady_fps=30.0,
            require_smaps_rollup=True,
            wide_lux=296.7,
            exposure_ms=30.0,
        )
        self.assertTrue(ok_dim, m_dim["checks"])
        self.assertTrue(m_dim["exposure_capped"])
        self.assertEqual(m_dim["wideLux"], 296.7)
        self.assertEqual(m_dim["exposure_ms"], 30.0)
        self.assertIn("exposure-capped", m_dim["fps_cap_reason"])

        # 2. Same dim lighting BUT real drop -> MUST still FAIL
        ok_drop, m_drop = stage_stress_mem.evaluate_stress_mem(
            good_series,
            th,
            delta_drops={"wide": 1, "tele": 0, "umd": 0, "drq_stalls": 0},
            umd_log_audit=clean_log,
            steady_fps=30.0,
            require_smaps_rollup=True,
            wide_lux=296.7,
            exposure_ms=30.0,
        )
        self.assertFalse(ok_drop)
        self.assertFalse(m_drop["checks"]["zero_new_drops"])

        # 3. Same dim lighting BUT high PSS -> MUST still FAIL
        high_pss = [mk("base", 167.0, 146.0), mk("peak", 230.0, 205.0), mk("post", 167.0, 146.0)]
        ok_pss, m_pss = stage_stress_mem.evaluate_stress_mem(
            high_pss,
            th,
            delta_drops=zero_drops,
            umd_log_audit=clean_log,
            steady_fps=30.0,
            require_smaps_rollup=True,
            wide_lux=296.7,
            exposure_ms=30.0,
        )
        self.assertFalse(ok_pss)
        self.assertFalse(m_pss["checks"]["peak_pss_under_budget"])

        # 4. Same dim lighting BUT severely degraded FPS (14fps << 30fps cap) -> MUST still FAIL
        ok_low, m_low = stage_stress_mem.evaluate_stress_mem(
            good_series,
            th,
            delta_drops=zero_drops,
            umd_log_audit=clean_log,
            steady_fps=14.0,
            require_smaps_rollup=True,
            wide_lux=296.7,
            exposure_ms=30.0,
        )
        self.assertFalse(ok_low)
        self.assertFalse(m_low["checks"]["post_cooldown_fps_ge_min"])

        # 5. Bright lighting (exp=10.0ms < 25ms) running at 30.0fps -> NOT exposure-capped -> MUST FAIL
        ok_bright, m_bright = stage_stress_mem.evaluate_stress_mem(
            good_series,
            th,
            delta_drops=zero_drops,
            umd_log_audit=clean_log,
            steady_fps=30.0,
            require_smaps_rollup=True,
            wide_lux=1200.0,
            exposure_ms=10.0,
        )
        self.assertFalse(ok_bright)
        self.assertFalse(m_bright["exposure_capped"])
        self.assertFalse(m_bright["checks"]["post_cooldown_fps_ge_min"])

    def test_stage_iq_offline_finished_and_dual_raw_nv12(self):
        w, h = 160, 90
        th = DEFAULT_THRESHOLDS.for_stage("iq_offline")
        with tempfile.TemporaryDirectory() as td:
            clean_frame = _make_nv12_bytes(w, h, (130, 130, 130))
            fin_path = os.path.join(td, f"finished_{w}x{h}_60fps.nv12")
            with open(fin_path, "wb") as f:
                f.write(clean_frame * 4)

            prefix = os.path.join(td, "dual_cap")
            wide_path = f"{prefix}_cam0_wide.nv12"
            tele_path = f"{prefix}_cam1_tele.nv12"
            for p, color in ((wide_path, (130, 130, 130)), (tele_path, (129, 131, 130))):
                with open(p, "wb") as f:
                    f.write(_make_nv12_bytes(w, h, color) * 12)
                with open(p + ".meta.txt", "w", encoding="utf-8") as fm:
                    fm.write(f"width={w}\nheight={h}\nfps=60\nformat=NV12\n")

            res_ok = stage_iq_offline.run(
                CtsContext(finished_nv12=fin_path, dual_raw_prefix=prefix)
            )
            validate_case_result(res_ok)
            self.assertEqual(res_ok["verdict"], "PASS", res_ok["metrics"])
            self.assertIn("finished", res_ok["metrics"]["streams"])
            self.assertIn("dual_raw_wide", res_ok["metrics"]["streams"])
            self.assertIn("dual_raw_tele", res_ok["metrics"]["streams"])
            self.assertIsNotNone(res_ok["metrics"]["pair_color_diff"])
            self.assertEqual(res_ok["metrics"]["pair_color_diff"]["status"], "EVALUATED")
            self.assertFalse(res_ok["metrics"]["pair_compare_skipped"])

            # Defective finished stream (seam tearing) must fail
            torn_path = os.path.join(td, f"torn_{w}x{h}_60fps.nv12")
            torn_frame = _make_nv12_bytes(w, h, (80, 80, 80), seam_bgr=(190, 190, 190))
            with open(torn_path, "wb") as f:
                f.write(clean_frame + clean_frame + torn_frame + clean_frame)
            res_torn = stage_iq_offline.run(CtsContext(finished_nv12=torn_path))
            self.assertEqual(res_torn["verdict"], "FAIL")
            self.assertFalse(res_torn["metrics"]["checks"]["finished_stream_clean"])

            # Severe Tele green cast pair (with sufficient frames) must fail
            cast_tele = os.path.join(td, f"cast_tele_{w}x{h}_60fps.nv12")
            with open(cast_tele, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (95, 165, 90)) * 12)
            res_cast = stage_iq_offline.run(CtsContext(wide_nv12=wide_path, tele_nv12=cast_tele))
            self.assertEqual(res_cast["verdict"], "FAIL")

            # Missing inputs (non-dry-run) must fail closed
            res_empty = stage_iq_offline.run(CtsContext())
            self.assertEqual(res_empty["verdict"], "FAIL")

    def test_stage_iq_offline_insufficient_tele_frames_skips_instead_of_false_fail(self):
        w, h = 160, 90
        with tempfile.TemporaryDirectory() as td:
            fin_path = os.path.join(td, f"finished_{w}x{h}_30fps.nv12")
            with open(fin_path, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (130, 130, 130)) * 16)

            # Simulate SINGLE_WIDE artifact: 16 wide frames (Y~132) vs only 3 tele warm-up frames (Y~110)
            pfx = os.path.join(td, "single_wide_cap")
            w_path = f"{pfx}_cam0_wide.nv12"
            t_path = f"{pfx}_cam1_tele.nv12"
            with open(w_path, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (132, 132, 132)) * 16)
            with open(t_path, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (110, 110, 110)) * 3)
            for p in (w_path, t_path):
                with open(p + ".meta.txt", "w", encoding="utf-8") as fm:
                    fm.write(f"width={w}\nheight={h}\nfps=30\nformat=NV12\n")

            res_skip = stage_iq_offline.run(CtsContext(finished_nv12=fin_path, dual_raw_prefix=pfx))
            validate_case_result(res_skip)
            self.assertEqual(res_skip["verdict"], "SKIP", res_skip["metrics"])
            self.assertTrue(res_skip["metrics"]["pair_compare_skipped"])
            self.assertEqual(res_skip["metrics"]["skip_reason"], "insufficient_dual_frames")
            self.assertEqual(res_skip["metrics"]["pair_color_diff"]["status"], "SKIP")
            self.assertEqual(res_skip["metrics"]["pair_color_diff"]["wide_frames"], 16)
            self.assertEqual(res_skip["metrics"]["pair_color_diff"]["tele_frames"], 3)
            self.assertNotIn("dual_pair_luma_within_thresh", res_skip["metrics"]["checks"])

            # Prefix with ONLY wide stream (tele missing) also marks SKIP rather than silent PASS
            pfx_wonly = os.path.join(td, "wide_only_cap")
            wo_path = f"{pfx_wonly}_cam0_wide.nv12"
            with open(wo_path, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (132, 132, 132)) * 16)
            with open(wo_path + ".meta.txt", "w", encoding="utf-8") as fm:
                fm.write(f"width={w}\nheight={h}\nfps=30\nformat=NV12\n")
            res_wonly = stage_iq_offline.run(CtsContext(dual_raw_prefix=pfx_wonly))
            validate_case_result(res_wonly)
            self.assertEqual(res_wonly["verdict"], "SKIP", res_wonly["metrics"])
            self.assertEqual(res_wonly["metrics"]["skip_reason"], "insufficient_dual_frames")

            # Real defect in finished stream MUST STILL FAIL even when tele frames are insufficient
            torn_fin = os.path.join(td, f"torn_fin_{w}x{h}_30fps.nv12")
            clean_f = _make_nv12_bytes(w, h, (130, 130, 130))
            torn_f = _make_nv12_bytes(w, h, (80, 80, 80), seam_bgr=(190, 190, 190))
            with open(torn_fin, "wb") as f:
                f.write(clean_f * 2 + torn_f + clean_f)
            res_fail = stage_iq_offline.run(CtsContext(finished_nv12=torn_fin, dual_raw_prefix=pfx))
            self.assertEqual(res_fail["verdict"], "FAIL")
            self.assertFalse(res_fail["metrics"]["checks"]["finished_stream_clean"])

    def test_stage_iq_offline_center_fov_roi_prevents_fov_luma_false_fail(self):
        # Wide (1.0x) has bright periphery (Y~215) + neutral center (Y~128 inside 1/2.45 FOV);
        # Tele (2.45x) sees only the neutral center (Y~128). Center-ROI diff must PASS while
        # full_frame_ref retains the large full-frame luma difference for reference.
        w, h = 320, 180
        wide_bgr = np.full((h, w, 3), (215, 215, 215), dtype=np.uint8)
        cw, ch = int(w / 2.45), int(h / 2.45)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        wide_bgr[y0 : y0 + ch, x0 : x0 + cw] = (128, 128, 128)

        def _bgr_to_nv12(bgr_img: np.ndarray) -> bytes:
            i420 = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YUV_I420).reshape(-1)
            y_sz = w * h
            uv_sz = y_sz // 4
            u = i420[y_sz : y_sz + uv_sz].reshape(h // 2, w // 2)
            v = i420[y_sz + uv_sz : y_sz + 2 * uv_sz].reshape(h // 2, w // 2)
            uv = np.empty((h // 2, w), dtype=np.uint8)
            uv[:, 0::2] = u
            uv[:, 1::2] = v
            return np.concatenate([i420[:y_sz], uv.reshape(-1)]).tobytes()

        with tempfile.TemporaryDirectory() as td:
            pfx = os.path.join(td, "fov_pair")
            w_path = f"{pfx}_cam0_wide.nv12"
            t_path = f"{pfx}_cam1_tele.nv12"
            with open(w_path, "wb") as f:
                f.write(_bgr_to_nv12(wide_bgr) * 12)
            with open(t_path, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (128, 128, 128)) * 12)
            for p in (w_path, t_path):
                with open(p + ".meta.txt", "w", encoding="utf-8") as fm:
                    fm.write(f"width={w}\nheight={h}\nfps=60\nformat=NV12\n")

            res_ok = stage_iq_offline.run(CtsContext(dual_raw_prefix=pfx))
            validate_case_result(res_ok)
            self.assertEqual(res_ok["verdict"], "PASS", res_ok["metrics"])
            pd = res_ok["metrics"]["pair_color_diff"]
            self.assertEqual(pd["alignment_mode"], "center_fov_roi")
            self.assertAlmostEqual(pd["d_mean_y"], 0.0, delta=1.5)
            self.assertLess(pd["full_frame_ref"]["d_mean_y"], -40.0)

            # Real center-ROI brightness mismatch must still FAIL
            dark_tele = os.path.join(td, f"dark_tele_{w}x{h}_60fps.nv12")
            with open(dark_tele, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (104, 104, 104)) * 12)
            res_dark = stage_iq_offline.run(CtsContext(wide_nv12=w_path, tele_nv12=dark_tele))
            self.assertEqual(res_dark["verdict"], "FAIL")
            self.assertFalse(res_dark["metrics"]["checks"]["dual_pair_luma_within_thresh"])

    def test_stage_iq_offline_orb_aligned_overlap_compensates_stereo_offset(self):
        # Reproduce physical dual-cam stereo offset (scale=2.42, dx=+40, dy=-18 at 640x360):
        # Wide has a bright block at geometric center (Y~190) and a neutral textured scene (~116)
        # at the shifted optical axis actually imaged by Tele. Naive center_fov_roi false-fails
        # (|d_mean_y| > 5), while ORB aligned overlap locks and PASSES; real Tele darkening FAILS.
        w, h = 640, 360
        rng = np.random.default_rng(42)
        wide_bgr = np.full((h, w, 3), 116, dtype=np.uint8)
        # Add structured high-contrast texture grid across the scene for stable ORB keypoints
        for gy in range(16, h - 16, 20):
            for gx in range(16, w - 16, 20):
                val = int(rng.integers(75, 160))
                sz = int(rng.integers(5, 10))
                cv2.rectangle(wide_bgr, (gx, gy), (gx + sz, gy + sz), (val, val, val), -1)
        # Forward W->T affine with physical stereo shift (dx=+70px, dy=-25px, scale=2.42x)
        scale = 2.42
        dx, dy = 70.0, -25.0
        tx = w * 0.5 * (1.0 - scale) + dx
        ty = h * 0.5 * (1.0 - scale) + dy
        M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)

        # Brighten Wide's right band x in [386..430] (inside naive center_fov_roi [228..411],
        # outside Tele's shifted 70% ROI [198..384]) so naive center_fov_roi has |d_mean_y| > 8.
        wide_bgr[125:235, 386:430] = (235, 235, 235)
        tele_bgr = cv2.warpAffine(wide_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        def _bgr_to_nv12(bgr_img: np.ndarray) -> bytes:
            i420 = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YUV_I420).reshape(-1)
            y_sz = w * h
            uv_sz = y_sz // 4
            u = i420[y_sz : y_sz + uv_sz].reshape(h // 2, w // 2)
            v = i420[y_sz + uv_sz : y_sz + 2 * uv_sz].reshape(h // 2, w // 2)
            uv = np.empty((h // 2, w), dtype=np.uint8)
            uv[:, 0::2] = u
            uv[:, 1::2] = v
            return np.concatenate([i420[:y_sz], uv.reshape(-1)]).tobytes()

        with tempfile.TemporaryDirectory() as td:
            pfx = os.path.join(td, "stereo_pair")
            w_path = f"{pfx}_cam0_wide.nv12"
            t_path = f"{pfx}_cam1_tele.nv12"
            with open(w_path, "wb") as f:
                f.write(_bgr_to_nv12(wide_bgr) * 12)
            with open(t_path, "wb") as f:
                f.write(_bgr_to_nv12(tele_bgr) * 12)
            for p in (w_path, t_path):
                with open(p + ".meta.txt", "w", encoding="utf-8") as fm:
                    fm.write(f"width={w}\nheight={h}\nfps=60\nformat=NV12\n")

            res_ok = stage_iq_offline.run(CtsContext(dual_raw_prefix=pfx))
            validate_case_result(res_ok)
            self.assertEqual(res_ok["verdict"], "PASS", res_ok["metrics"])
            pd = res_ok["metrics"]["pair_color_diff"]
            self.assertEqual(pd["alignment_mode"], "orb_aligned_overlap")
            self.assertLessEqual(abs(pd["d_mean_y"]), 2.5)
            self.assertIn("orb_alignment", pd)
            self.assertGreaterEqual(pd["orb_alignment"]["inliers"], 12)
            self.assertIn("center_fov_roi_ref", pd)
            self.assertGreater(abs(pd["center_fov_roi_ref"]["d_mean_y"]), 5.0)

            # Real Tele exposure mismatch (-16 luma) must still FAIL under ORB alignment
            dark_tele_bgr = np.clip(tele_bgr.astype(np.int16) - 16, 0, 255).astype(np.uint8)
            dark_tele_path = os.path.join(td, f"dark_stereo_tele_{w}x{h}_60fps.nv12")
            with open(dark_tele_path, "wb") as f:
                f.write(_bgr_to_nv12(dark_tele_bgr) * 12)
            res_dark = stage_iq_offline.run(CtsContext(wide_nv12=w_path, tele_nv12=dark_tele_path))
            self.assertEqual(res_dark["verdict"], "FAIL")
            self.assertFalse(res_dark["metrics"]["checks"]["dual_pair_luma_within_thresh"])


class TestCtsRunnerAndCompat(unittest.TestCase):
    def test_runner_list_and_all_dry_run_and_single_case(self):
        runner = os.path.join(SCRIPTS_DIR, "cts_runner.py")

        r_list = subprocess.run(
            [sys.executable, runner, "--list", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        listed = json.loads(r_list.stdout)
        self.assertEqual([x["case"] for x in listed], list(STAGE_ORDER))
        self.assertEqual(
            list(STAGE_ORDER),
            ["lifecycle", "timing", "zoom_sync", "recording", "stress_mem", "iq_offline"],
        )

        with tempfile.TemporaryDirectory() as td:
            out_all = os.path.join(td, "cts_all_dry.json")
            r_all = subprocess.run(
                [sys.executable, runner, "--all", "--dry-run", "--json", "--output", out_all],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(r_all.stdout)
            self.assertEqual(payload["suite"], "camera_cts")
            self.assertEqual(payload["verdict"], "DRY_RUN")
            self.assertTrue(payload["dry_run"])
            self.assertEqual(len(payload["cases"]), 6)
            for item in payload["cases"]:
                validate_case_result(item)
                self.assertEqual(item["verdict"], "DRY_RUN")
            rec_dry = next(c for c in payload["cases"] if c["case"] == "recording")
            iq_dry = next(c for c in payload["cases"] if c["case"] == "iq_offline")
            self.assertEqual(rec_dry["metrics"]["record_mode"], "both")
            self.assertTrue(iq_dry["metrics"].get("chained_from_recording"))
            self.assertTrue(os.path.isfile(out_all))

            # Single case with threshold overrides
            r_rec = subprocess.run(
                [
                    sys.executable,
                    runner,
                    "--case",
                    "recording",
                    "--record-mode",
                    "both",
                    "--budget-mb",
                    "195",
                    "--max-stop-ms",
                    "25",
                    "--dry-run",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            rec_payload = json.loads(r_rec.stdout)
            self.assertEqual(len(rec_payload["cases"]), 1)
            rec_case = rec_payload["cases"][0]
            self.assertEqual(rec_case["case"], "recording")
            self.assertEqual(rec_case["metrics"]["record_mode"], "both")
            self.assertEqual(rec_case["thresholds"]["ci_pss_budget_mb"], 195.0)
            self.assertEqual(rec_case["thresholds"]["max_stop_ms"], 25.0)

            # Invalid case name returns non-zero
            r_bad = subprocess.run(
                [sys.executable, runner, "--case", "does_not_exist", "--dry-run"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0)

    def test_runner_chains_recording_nv12_to_iq_offline_and_cleans_after(self):
        w, h = 160, 90
        with tempfile.TemporaryDirectory() as td:
            fin_path = os.path.join(td, f"preview_test_{w}x{h}_60fps.nv12")
            pfx = os.path.join(td, "video_test")
            wide_path = f"{pfx}_cam0_wide.nv12"
            tele_path = f"{pfx}_cam1_tele.nv12"
            seen_ns = {}

            def _fake_execute_record_verify(ns):
                seen_ns["keep_recording"] = ns.keep_recording
                seen_ns["output"] = ns.output
                seen_ns["record_mode"] = ns.record_mode
                for p, color in (
                    (fin_path, (130, 130, 130)),
                    (wide_path, (130, 130, 130)),
                    (tele_path, (129, 131, 130)),
                ):
                    with open(p, "wb") as f:
                        f.write(_make_nv12_bytes(w, h, color) * 12)
                    with open(p + ".meta.txt", "w", encoding="utf-8") as fm:
                        fm.write(f"width={w}\nheight={h}\nfps=60\nformat=NV12\n")
                rep = {
                    "record_mode": ns.record_mode,
                    "phase_windows_ms": {p: [0.0, 1000.0] for p in stage_recording.EXPECTED_PHASES},
                    "events": {
                        "record_start": {"latency_ms": 2.1},
                        "record_stop": {"latency_ms": 1.8},
                        "record_finalized": {"finished": {"ok": True, "wait_ms": 40.0, "state": "IDLE"}},
                    },
                    "tracks_analysis": {"max_gap_ms": 17.0, "thresh_violations": 0, "passed": True},
                    "perfetto_strict": {"passed": True},
                    "memory_summary": {"baseline_pss_mb": 140.0, "peak_pss_mb": 152.0, "post_pss_mb": 141.0},
                    "delta_drops": {"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0},
                    "umd_log_audit": {"req_id_neg1_count": 0, "err_count": 0, "gap_gt_25ms_count": 0},
                    "recorded_files": [
                        {"path": fin_path, "approx_frames": 12, "cleaned": False},
                        {"path": wide_path, "approx_frames": 12, "cleaned": False},
                        {"path": tele_path, "approx_frames": 12, "cleaned": False},
                    ],
                    "recorded_outputs": {
                        "finished_nv12": fin_path,
                        "dual_raw_prefix": pfx,
                        "targets": [fin_path, pfx],
                        "cleaned": False,
                    },
                    "checks": {"start_succeeded": True, "stop_succeeded": True},
                }
                saved_rep = dbg.save_json_file_safe(ns.output, rep)
                return 0, rep, saved_rep

            ctx = CtsContext(record_mode="both", keep_temp=False, output_dir=td)
            with mock.patch.object(load_test, "execute_record_verify", side_effect=_fake_execute_record_verify):
                suite = cts_runner.run_selected_cases(["recording", "iq_offline"], ctx)

            self.assertTrue(seen_ns["keep_recording"])
            self.assertIn(f"_pid{os.getpid()}.json", seen_ns["output"])
            self.assertEqual(suite["verdict"], "PASS", suite)
            iq_case = next(c for c in suite["cases"] if c["case"] == "iq_offline")
            self.assertEqual(iq_case["verdict"], "PASS", iq_case["metrics"])
            self.assertIn("finished", iq_case["metrics"]["streams"])
            self.assertIn("dual_raw_wide", iq_case["metrics"]["streams"])
            self.assertIn("dual_raw_tele", iq_case["metrics"]["streams"])
            # All temporary .nv12 + .meta.txt files must be cleaned after the suite completes
            for p in (fin_path, fin_path + ".meta.txt", wide_path, wide_path + ".meta.txt", tele_path, tele_path + ".meta.txt"):
                self.assertFalse(os.path.exists(p), f"temp artifact not cleaned: {p}")

            # With keep_temp=True, chained .nv12 artifacts remain preserved
            ctx_keep = CtsContext(record_mode="both", keep_temp=True, output_dir=td)
            with mock.patch.object(load_test, "execute_record_verify", side_effect=_fake_execute_record_verify):
                suite_keep = cts_runner.run_selected_cases(["recording", "iq_offline"], ctx_keep)
            self.assertEqual(suite_keep["verdict"], "PASS")
            for p in (fin_path, wide_path, tele_path):
                self.assertTrue(os.path.exists(p))

    def test_cam_load_test_backward_compatibility(self):
        self.assertIs(load_test.CpuStorm, dbg.CpuStorm)
        self.assertIs(load_test.ArgusNiceGuard, dbg.ArgusNiceGuard)
        self.assertIs(load_test.CameraRtGuard, dbg.CameraRtGuard)
        self.assertTrue(callable(load_test.run_record_verify))
        self.assertTrue(callable(load_test.execute_record_verify))
        res = subprocess.run(
            [sys.executable, os.path.join(SCRIPTS_DIR, "cam_load_test.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in ("--stress-cores", "--budget-mb", "--record-verify", "--record-mode", "--max-stop-ms", "--tracebox-cpus"):
            self.assertIn(flag, res.stdout)


class TestCtsTraceboxDecouplingAndAffinity(unittest.TestCase):
    def test_default_context_and_cli_disable_tracebox_and_with_trace_passthrough(self):
        # 1. CtsContext defaults to trace-free CTS gating with tracebox_cpus=0,4,5
        ctx_def = CtsContext()
        self.assertFalse(ctx_def.with_trace)
        self.assertTrue(ctx_def.skip_perfetto)
        self.assertEqual(ctx_def.tracebox_cpus, "0,4,5")

        ctx_tr = CtsContext(with_trace=True)
        self.assertTrue(ctx_tr.with_trace)
        self.assertFalse(ctx_tr.skip_perfetto)
        self.assertEqual(ctx_tr.tracebox_cpus, "0,4,5")

        runner = os.path.join(SCRIPTS_DIR, "cts_runner.py")

        # 2. Default CLI (--all --dry-run) keeps tracebox OFF
        r_def = subprocess.run(
            [sys.executable, runner, "--all", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        p_def = json.loads(r_def.stdout)
        self.assertFalse(p_def["with_trace"])
        timing_def = next(c for c in p_def["cases"] if c["case"] == "timing")
        rec_def = next(c for c in p_def["cases"] if c["case"] == "recording")
        self.assertFalse(timing_def["metrics"]["with_trace"])
        self.assertEqual(timing_def["metrics"]["trace_mode"], "lightweight")
        self.assertEqual(timing_def["metrics"]["tracebox_cpus"], "")
        self.assertFalse(rec_def["metrics"]["with_trace"])
        self.assertTrue(rec_def["metrics"]["skip_perfetto"])
        self.assertEqual(rec_def["metrics"]["tracebox_cpus"], "")

        # 3. --with-trace enables Perfetto/tracebox and defaults CPU affinity to 0,4,5
        r_tr = subprocess.run(
            [sys.executable, runner, "--case", "timing,recording", "--with-trace", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        p_tr = json.loads(r_tr.stdout)
        self.assertTrue(p_tr["with_trace"])
        timing_tr = next(c for c in p_tr["cases"] if c["case"] == "timing")
        rec_tr = next(c for c in p_tr["cases"] if c["case"] == "recording")
        self.assertTrue(timing_tr["metrics"]["with_trace"])
        self.assertEqual(timing_tr["metrics"]["trace_mode"], "perfetto_tracebox")
        self.assertEqual(timing_tr["metrics"]["tracebox_cpus"], "0,4,5")
        self.assertTrue(rec_tr["metrics"]["with_trace"])
        self.assertFalse(rec_tr["metrics"]["skip_perfetto"])
        self.assertEqual(rec_tr["metrics"]["tracebox_cpus"], "0,4,5")

        # 4. Custom --tracebox-cpus passthrough + legacy --skip-perfetto compatibility
        r_custom = subprocess.run(
            [
                sys.executable,
                runner,
                "--case",
                "timing",
                "--with-trace",
                "--tracebox-cpus",
                "0,5",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        p_custom = json.loads(r_custom.stdout)
        self.assertEqual(p_custom["cases"][0]["metrics"]["tracebox_cpus"], "0,5")

        r_skip = subprocess.run(
            [sys.executable, runner, "--case", "timing", "--with-trace", "--skip-perfetto", "--dry-run", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        p_skip = json.loads(r_skip.stdout)
        self.assertFalse(p_skip["with_trace"])
        self.assertFalse(p_skip["cases"][0]["metrics"]["with_trace"])

    def test_tracebox_command_affinity_0_4_5_and_cam_diag_sh(self):
        # 1. Pure command builder wraps with taskset -c 0,4,5 (avoiding C1/C2/C3)
        self.assertEqual(dbg.DEFAULT_TRACEBOX_CPUS, "0,4,5")
        wrapped = dbg.build_tracebox_command(
            ["/tools/tracebox", "-c", "cfg.pbtx"],
            cpus="0,4,5",
            taskset_bin="/usr/bin/taskset",
        )
        self.assertEqual(wrapped, ["/usr/bin/taskset", "-c", "0,4,5", "/tools/tracebox", "-c", "cfg.pbtx"])

        sys_cmd = dbg.build_systrace_cmd(5, "0x01D4", cpus="0,4,5", taskset_bin="taskset")
        self.assertEqual(sys_cmd[:3], ["taskset", "-c", "0,4,5"])
        self.assertEqual(sys_cmd[3:], ["bash", dbg.DIAG_SH, "systrace", "5", "0x01D4"])

        # Empty cpus or missing taskset gracefully leaves base command intact
        self.assertEqual(
            dbg.build_tracebox_command(["/tools/tracebox"], cpus="", taskset_bin="/usr/bin/taskset"),
            ["/tools/tracebox"],
        )
        self.assertEqual(
            dbg.build_tracebox_command(["/tools/tracebox"], cpus="0,4,5", taskset_bin=""),
            ["/tools/tracebox"],
        )

        # 2. PerfettoSystraceSession.start() pins subprocess.Popen to 0,4,5 and exports CAM_TRACEBOX_CPUS
        popen_calls = []

        def _fake_popen(cmd, **kwargs):
            popen_calls.append((cmd, kwargs.get("env") or {}))
            m = mock.MagicMock()
            m.returncode = 0
            return m

        fake_rt = {"cfg_file": "/fake/cam_override_settings.txt", "umd_log_dir": "/fake/logs/umd"}
        with mock.patch.object(os, "geteuid", return_value=0), mock.patch.object(
            dbg, "find_tracebox", return_value="/fake/tools/tracebox"
        ), mock.patch.object(dbg, "resolve_app_runtime_paths", return_value=fake_rt), mock.patch.object(
            dbg.shutil, "which", return_value="/usr/bin/taskset"
        ), mock.patch.object(
            dbg.subprocess, "Popen", side_effect=_fake_popen
        ):
            sess = dbg.PerfettoSystraceSession(duration_sec=3, trace_mask="0x01D4")
            self.assertTrue(sess.start())
        self.assertEqual(len(popen_calls), 1)
        cmd_used, env_used = popen_calls[0]
        self.assertEqual(cmd_used[:3], ["/usr/bin/taskset", "-c", "0,4,5"])
        self.assertEqual(cmd_used[3:], ["bash", dbg.DIAG_SH, "systrace", "3", "0x01D4"])
        self.assertEqual(env_used.get("CAM_TRACEBOX_CPUS"), "0,4,5")
        self.assertEqual(env_used.get("CAM_TRACEBOX_BIN"), "/fake/tools/tracebox")

        # 3. capture_perfetto_summary() pins subprocess.run to 0,4,5 and exports CAM_TRACEBOX_CPUS
        run_calls = []

        def _fake_run(cmd, **kwargs):
            run_calls.append((cmd, kwargs.get("env") or {}))
            r = mock.MagicMock()
            r.returncode = 1
            r.stdout = ""
            r.stderr = "mocked"
            return r

        with mock.patch.object(os, "geteuid", return_value=0), mock.patch.object(
            dbg, "find_tracebox", return_value="/fake/tools/tracebox"
        ), mock.patch.object(dbg, "resolve_app_runtime_paths", return_value=fake_rt), mock.patch.object(
            dbg.shutil, "which", return_value="/usr/bin/taskset"
        ), mock.patch.object(
            dbg.subprocess, "run", side_effect=_fake_run
        ):
            res = dbg.capture_perfetto_summary(duration_sec=2, trace_mask="0x01D4")
        self.assertFalse(res["ok"])
        self.assertEqual(len(run_calls), 1)
        rcmd, renv = run_calls[0]
        self.assertEqual(rcmd[:3], ["/usr/bin/taskset", "-c", "0,4,5"])
        self.assertEqual(rcmd[3:], ["bash", dbg.DIAG_SH, "systrace", "2", "0x01D4"])
        self.assertEqual(renv.get("CAM_TRACEBOX_CPUS"), "0,4,5")

        # 4. scripts/cam_diag.sh syntax check + explicit taskset -c "${tracebox_cpus}" (default 0,4,5)
        diag_path = os.path.join(SCRIPTS_DIR, "cam_diag.sh")
        subprocess.run(["bash", "-n", diag_path], check=True)
        with open(diag_path, "r", encoding="utf-8") as f:
            diag_text = f.read()
        self.assertIn('CAM_TRACEBOX_CPUS:-0,4,5', diag_text)
        self.assertIn('taskset -c "${tracebox_cpus}" "${tracebox}"', diag_text)

    def test_lightweight_frame_timestamps_and_log_only_timing_no_false_fail(self):
        # 1. Clean 60fps SOF log lines (no trace file) -> PASS with MaxGap/P99/~60fps
        clean_lines = []
        t_ns = 1_000_000_000
        for i in range(60):
            clean_lines.append(
                f"2026-12-30 01:00:00 [UMD][STREAM][INFO] sensor-id=0 tsc=1 sof_ns={t_ns}"
            )
            t_ns += 16_667_000
        lw_ok = dbg.analyze_lightweight_frame_timestamps(log_lines=clean_lines, gap_thresh_ms=22.0)
        self.assertTrue(lw_ok["passed"])
        self.assertEqual(lw_ok["gt_22ms"], 0)
        self.assertEqual(lw_ok["thresh_violations"], 0)
        self.assertAlmostEqual(lw_ok["max_gap_ms"], 16.667, delta=0.05)
        self.assertAlmostEqual(lw_ok["p99_ms"], 16.667, delta=0.05)
        self.assertAlmostEqual(lw_ok["primary_fps"], 60.0, delta=0.5)

        # 2. Inject a 24.5ms SOF gap (>22ms, <25ms) -> FAIL
        spike_lines = list(clean_lines)
        spike_lines.append(
            f"2026-12-30 01:00:01 [UMD][STREAM][INFO] sensor-id=0 tsc=1 sof_ns={t_ns + 7_833_000}"
        )
        lw_spike = dbg.analyze_lightweight_frame_timestamps(log_lines=spike_lines, gap_thresh_ms=22.0)
        self.assertFalse(lw_spike["passed"])
        self.assertEqual(lw_spike["gt_22ms"], 1)
        self.assertGreater(lw_spike["max_gap_ms"], 22.0)

        # 3. Logged LibArgus gap dt_ms=28.4 -> FAIL
        gap_log = ["2026-12-30 01:00:02 [UMD][STREAM][WARN] LibArgus frame gap >25ms: sensor_id=0 dt_ms=28.40 (seq=99)"]
        lw_gap = dbg.analyze_lightweight_frame_timestamps(log_lines=gap_log, gap_thresh_ms=22.0)
        self.assertFalse(lw_gap["passed"])
        self.assertEqual(lw_gap["gt_22ms"], 1)
        self.assertAlmostEqual(lw_gap["max_gap_ms"], 28.4, delta=0.01)

        # 4. Offline stage_timing with ONLY umd_log_file (no trace file) must PASS (never false FAIL/SKIP)
        with tempfile.TemporaryDirectory() as td:
            log_ok_path = os.path.join(td, "umd_clean.log")
            with open(log_ok_path, "w", encoding="utf-8") as f:
                f.write("\n".join(clean_lines) + "\n")
            res_ok = stage_timing.run(CtsContext(umd_log_file=log_ok_path))
            validate_case_result(res_ok)
            self.assertEqual(res_ok["verdict"], "PASS", res_ok["metrics"]["checks"])
            self.assertFalse(res_ok["metrics"]["trace_enabled"])
            self.assertEqual(res_ok["metrics"]["timing_source"], "lightweight")
            self.assertEqual(res_ok["metrics"]["gt_22ms"], 0)
            self.assertNotIn("perfetto_strict_passed", res_ok["metrics"]["checks"])

            log_bad_path = os.path.join(td, "umd_bad.log")
            with open(log_bad_path, "w", encoding="utf-8") as f:
                f.write("\n".join(spike_lines) + "\n")
            res_bad = stage_timing.run(CtsContext(umd_log_file=log_bad_path))
            self.assertEqual(res_bad["verdict"], "FAIL")
            self.assertFalse(res_bad["metrics"]["checks"]["frame_gaps_within_thresh"])

    def test_stage_timing_live_default_skips_tracebox_and_with_trace_enables_it(self):
        class _FakeHttp:
            def __init__(self, wide_drops=0):
                self._n = 0
                self._wide_drops = wide_drops

            def stats(self):
                self._n += 1
                return {
                    "mode": "SINGLE_WIDE",
                    "wideFps": 60.0,
                    "localPreviewFps": 60.0,
                    "localPreviewFrames": self._n * 12,
                    "localPreviewRenderMs": 1.2,
                    "deltaMs": 0.1,
                    "wideDrops": self._wide_drops if self._n > 2 else 0,
                    "teleDrops": 0,
                    "umdDrops": 0,
                }

            def drq_stats(self):
                return {"stalls": 0}

            def local_preview(self, params=None):
                return {"localDemand": params.get("demand") == "1" if params else False}, 1.0

        class _FakeLogWin:
            def __init__(self, lines):
                self.lines = list(lines)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # 1. Default live timing (with_trace=False) NEVER launches tracebox and PASSES cleanly
        clean_log_lines = [
            "2026-12-30 01:00:00 [UMD][STREAM][INFO] sensor-id=0 tsc=1 sof_ns=1000000000",
            "2026-12-30 01:00:00 [UMD][STREAM][INFO] sensor-id=0 tsc=1 sof_ns=1016667000",
        ]
        ctx_default = CtsContext(timing_duration_sec=1)
        with mock.patch.object(CtsContext, "make_http", return_value=_FakeHttp()), mock.patch.object(
            H, "UmdLogWindow", return_value=_FakeLogWin(clean_log_lines)
        ), mock.patch.object(H, "capture_perfetto_summary") as m_cap, mock.patch.object(
            H, "run_perfetto_strict_gate"
        ) as m_strict, mock.patch.object(stage_timing.time, "sleep", return_value=None), mock.patch.object(
            stage_timing.time, "monotonic", side_effect=[0.0, 0.5, 1.1]
        ):
            res_def = stage_timing.run(ctx_default)
        validate_case_result(res_def)
        self.assertEqual(res_def["verdict"], "PASS", res_def["metrics"]["checks"])
        self.assertFalse(res_def["metrics"]["trace_enabled"])
        self.assertEqual(res_def["metrics"]["timing_source"], "lightweight")
        self.assertEqual(res_def["artifacts"], [])
        m_cap.assert_not_called()
        m_strict.assert_not_called()

        # 2. Default live timing catches drops / req_id=-1 without tracebox
        bad_log_lines = clean_log_lines + ["2026-12-30 01:00:01 [UMD][DRQ][ERR] req_id=-1"]
        with mock.patch.object(CtsContext, "make_http", return_value=_FakeHttp(wide_drops=1)), mock.patch.object(
            H, "UmdLogWindow", return_value=_FakeLogWin(bad_log_lines)
        ), mock.patch.object(H, "capture_perfetto_summary") as m_cap2, mock.patch.object(
            stage_timing.time, "sleep", return_value=None
        ), mock.patch.object(stage_timing.time, "monotonic", side_effect=[0.0, 1.2]):
            res_fail = stage_timing.run(ctx_default)
        self.assertEqual(res_fail["verdict"], "FAIL")
        self.assertFalse(res_fail["metrics"]["checks"]["zero_new_drops"])
        self.assertFalse(res_fail["metrics"]["checks"]["zero_req_id_neg1"])
        m_cap2.assert_not_called()

        # 3. --with-trace enables Perfetto capture pinned to 0,4,5
        with tempfile.TemporaryDirectory() as td:
            fake_pf = os.path.join(td, "sample.pftrace")
            with open(fake_pf, "wb") as f:
                f.write(b"fake")
            ctx_tr = CtsContext(with_trace=True, timing_duration_sec=2)
            with mock.patch.object(CtsContext, "make_http", return_value=_FakeHttp()), mock.patch.object(
                H, "UmdLogWindow", return_value=_FakeLogWin(clean_log_lines)
            ), mock.patch.object(
                H,
                "capture_perfetto_summary",
                return_value={"ok": True, "rc": 0, "trace_file": fake_pf, "slices": {}},
            ) as m_cap_tr, mock.patch.object(
                H, "parse_trace_atrace", return_value=(_make_60fps_counters(60), [])
            ), mock.patch.object(
                H, "run_perfetto_strict_gate", return_value={"rc": 0, "passed": True}
            ) as m_strict_tr, mock.patch.object(stage_timing.time, "sleep", return_value=None):
                res_tr = stage_timing.run(ctx_tr)
            self.assertEqual(res_tr["verdict"], "PASS", res_tr["metrics"]["checks"])
            self.assertTrue(res_tr["metrics"]["trace_enabled"])
            self.assertEqual(res_tr["metrics"]["tracebox_cpus"], "0,4,5")
            m_cap_tr.assert_called_once()
            self.assertEqual(m_cap_tr.call_args.kwargs.get("tracebox_cpus"), "0,4,5")
            m_strict_tr.assert_called_once()

    def test_stage_recording_default_no_trace_and_with_trace_passthrough(self):
        th = DEFAULT_THRESHOLDS.for_stage("recording")

        # 1. No-trace lightweight recording report normalizes cleanly to PASS (no trace_file required)
        no_trace_rep = {
            "record_mode": "finished",
            "trace_enabled": False,
            "trace_file": "",
            "phase_windows_ms": {p: [0.0, 1000.0] for p in stage_recording.EXPECTED_PHASES},
            "events": {
                "record_start": {"latency_ms": 2.4},
                "record_stop": {"latency_ms": 3.1},
                "record_finalized": {"finished": {"ok": True, "wait_ms": 42.0, "state": "IDLE"}},
            },
            "lightweight_timing": {
                "max_gap_ms": 16.8,
                "p99_ms": 16.7,
                "gt_22ms": 0,
                "thresh_violations": 0,
                "passed": True,
            },
            "memory_summary": {"baseline_pss_mb": 140.0, "peak_pss_mb": 158.0, "post_pss_mb": 142.0},
            "delta_drops": {"wide": 0, "tele": 0, "umd": 0, "drq_stalls": 0},
            "umd_log_audit": {"req_id_neg1_count": 0, "err_count": 0, "gap_gt_25ms_count": 0},
            "recorded_files": [{"path": "/tmp/a.nv12", "approx_frames": 240, "cleaned": True}],
            "checks": {
                "start_succeeded": True,
                "stop_succeeded": True,
                "stop_non_blocking_lt_thresh": True,
                "async_finalized_ok": True,
                "recorded_files_non_empty": True,
                "zero_new_drops": True,
                "zero_umd_req_id_neg1": True,
                "zero_umd_errors": True,
                "zero_libargus_gap_gt_25ms": True,
                "ram_pss_under_budget": True,
                "frame_gaps_within_thresh": True,
            },
        }
        norm = stage_recording.normalize_record_verify_report(no_trace_rep, th)
        validate_case_result(norm)
        self.assertEqual(norm["verdict"], "PASS", norm["metrics"]["checks"])
        self.assertFalse(norm["metrics"]["trace_enabled"])
        self.assertEqual(norm["metrics"]["timing_source"], "lightweight")
        self.assertIsNone(norm["metrics"]["perfetto_strict_passed"])
        self.assertAlmostEqual(norm["metrics"]["max_gap_ms"], 16.8, places=2)
        self.assertAlmostEqual(norm["metrics"]["p99_ms"], 16.7, places=2)
        self.assertEqual(norm["metrics"]["gt_22ms"], 0)
        self.assertEqual(norm["artifacts"], [])

        # 2. stage_recording.run() passes skip_perfetto=True by default, and False when with_trace=True
        captured = []

        def _fake_exec(ns):
            captured.append(ns)
            return 0, no_trace_rep, ""

        with mock.patch.object(load_test, "execute_record_verify", side_effect=_fake_exec):
            res_def = stage_recording.run(CtsContext())
            res_tr = stage_recording.run(CtsContext(with_trace=True))

        self.assertEqual(res_def["verdict"], "PASS")
        self.assertEqual(res_tr["verdict"], "PASS")
        self.assertTrue(captured[0].skip_perfetto)
        self.assertFalse(captured[0].with_trace)
        self.assertEqual(captured[0].tracebox_cpus, "0,4,5")
        self.assertFalse(captured[1].skip_perfetto)
        self.assertTrue(captured[1].with_trace)
        self.assertEqual(captured[1].tracebox_cpus, "0,4,5")

        # 3. execute_record_verify with skip_perfetto=True never instantiates PerfettoSystraceSession
        with tempfile.TemporaryDirectory() as td:
            rec_nv12 = os.path.join(td, "preview_mock_1280x720_60fps.nv12")
            with open(rec_nv12, "wb") as f:
                f.write(b"\x80" * (1280 * 720 * 3 // 2 * 2))

            class _FakeRecHttp:
                def local_preview(self, params=None):
                    if params and params.get("record") == "start":
                        return {"result": "SUCCESS", "recordingPath": rec_nv12}, 2.0
                    if params and params.get("record") == "stop":
                        return {"result": "SUCCESS", "recordingState": "IDLE"}, 3.0
                    return {"localDemand": True, "recording": False, "finalizing": False, "recordingState": "IDLE"}, 1.0

                def stats(self):
                    return {"mode": "SINGLE_WIDE", "wideDrops": 0, "teleDrops": 0, "umdDrops": 0, "wideFps": 60.0}

                def drq_stats(self):
                    return {"stalls": 0}

            class _NoopCtx:
                def __enter__(self):
                    self.lines = []
                    return self

                def __exit__(self, *args):
                    return False

                def summary(self):
                    return {}

                def refresh(self):
                    return 0

                def req_id_neg1(self):
                    return []

                def errors(self):
                    return []

                def libargus_frame_gaps(self):
                    return []

            ns = load_test.argparse.Namespace(
                record_mode="finished",
                stress_cores=0,
                ram_budget_mb=200.0,
                with_http_mjpeg=False,
                record_trace_mask="0x01D4",
                record_pre_sec=0.05,
                record_duration_sec=0.05,
                record_post_sec=0.05,
                skip_perfetto=True,
                tracebox_cpus="0,4,5",
                gap_thresh_ms=22.0,
                max_stop_ms=30.0,
                keep_recording=False,
                output=os.path.join(td, "rec_out.json"),
                base_url="http://127.0.0.1:8080",
            )
            fake_mem = {
                "phase": "p",
                "tot_rss_mb": 140.0,
                "tot_pss_mb": 135.0,
                "app": {"pid": 1, "rss_mb": 35.0, "pss_mb": 30.0, "source": "smaps_rollup"},
                "argus": {"pid": 2, "rss_mb": 105.0, "pss_mb": 105.0, "source": "smaps_rollup"},
            }
            with mock.patch.object(dbg, "CamHttpClient", return_value=_FakeRecHttp()), mock.patch.object(
                dbg, "PerfettoSystraceSession"
            ) as m_sess, mock.patch.object(load_test, "ArgusNiceGuard", return_value=_NoopCtx()), mock.patch.object(
                load_test, "CameraRtGuard", return_value=_NoopCtx()
            ), mock.patch.object(load_test, "CpuStorm", return_value=_NoopCtx()), mock.patch.object(
                dbg, "TegrastatsMonitor", return_value=_NoopCtx()
            ), mock.patch.object(dbg, "UmdLogWindow", return_value=_NoopCtx()), mock.patch.object(
                dbg, "sample_memory_snapshot", return_value=fake_mem
            ), mock.patch.object(load_test.time, "sleep", return_value=None):
                rc, rep, _ = load_test.execute_record_verify(ns)
            self.assertEqual(rc, 0, rep.get("checks"))
            self.assertFalse(rep["trace_enabled"])
            self.assertIn("frame_gaps_within_thresh", rep["checks"])
            self.assertNotIn("perfetto_strict_zero_gap", rep["checks"])
            m_sess.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
