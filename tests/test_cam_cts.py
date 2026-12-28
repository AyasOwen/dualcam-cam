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
                    f.write(_make_nv12_bytes(w, h, color) * 4)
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

            # Defective finished stream (seam tearing) must fail
            torn_path = os.path.join(td, f"torn_{w}x{h}_60fps.nv12")
            torn_frame = _make_nv12_bytes(w, h, (80, 80, 80), seam_bgr=(190, 190, 190))
            with open(torn_path, "wb") as f:
                f.write(clean_frame + clean_frame + torn_frame + clean_frame)
            res_torn = stage_iq_offline.run(CtsContext(finished_nv12=torn_path))
            self.assertEqual(res_torn["verdict"], "FAIL")
            self.assertFalse(res_torn["metrics"]["checks"]["finished_stream_clean"])

            # Severe Tele green cast pair must fail
            cast_tele = os.path.join(td, f"cast_tele_{w}x{h}_60fps.nv12")
            with open(cast_tele, "wb") as f:
                f.write(_make_nv12_bytes(w, h, (95, 165, 90)) * 4)
            res_cast = stage_iq_offline.run(CtsContext(wide_nv12=wide_path, tele_nv12=cast_tele))
            self.assertEqual(res_cast["verdict"], "FAIL")

            # Missing inputs (non-dry-run) must fail closed
            res_empty = stage_iq_offline.run(CtsContext())
            self.assertEqual(res_empty["verdict"], "FAIL")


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
        for flag in ("--stress-cores", "--budget-mb", "--record-verify", "--record-mode", "--max-stop-ms"):
            self.assertIn(flag, res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
