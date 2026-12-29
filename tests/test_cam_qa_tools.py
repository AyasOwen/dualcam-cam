#!/usr/bin/env python3
"""Unit tests for Item 11 QA & Merge Gate Scripts:
  - scripts/cam_debug_lib.py::find_tracebox + scripts/cam_diag.sh tracebox fallback
  - scripts/cam_qa_gate.py (log scanner, config verifier, report metrics, commands, <=10-line summary)
  - scripts/cam_color_snapshot_diff.py (NV12 color metrics, pair diff, comparison table)
  - scripts/cam_merge_gate.sh (clean tree check, forbidden .agents/ & docs/ORCA_BOTS.md guard, --no-ff merge)
"""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
sys.path.insert(0, SCRIPTS_DIR)

import cam_color_snapshot_diff as color_diff  # noqa: E402
import cam_debug_lib as dbg  # noqa: E402
import cam_iq_video_analyzer as iq_analyzer  # noqa: E402
import cam_load_test as load_test  # noqa: E402
import cam_qa_gate as qa_gate  # noqa: E402


def _make_executable(path: str, content: str = "#!/usr/bin/env bash\nexit 0\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _make_nv12_from_bgr(w: int, h: int, bgr_val: tuple) -> np.ndarray:
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[:, :, 0] = bgr_val[0]
    bgr[:, :, 1] = bgr_val[1]
    bgr[:, :, 2] = bgr_val[2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y_sz = w * h
    uv_sz = y_sz // 4
    y = i420[:y_sz]
    u = i420[y_sz : y_sz + uv_sz].reshape(h // 2, w // 2)
    v = i420[y_sz + uv_sz : y_sz + 2 * uv_sz].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return np.concatenate([y, uv.reshape(-1)])


class TestTraceboxFallback(unittest.TestCase):
    def test_python_fallback_order(self):
        with tempfile.TemporaryDirectory() as td:
            repo_a = os.path.join(td, "repo_a")
            fb_root = os.path.join(td, "fallback_cam")
            tb_repo = os.path.join(repo_a, "tools", "tracebox")
            tb_fb = os.path.join(fb_root, "tools", "tracebox")

            # Neither exists -> empty when PATH disabled
            self.assertEqual(dbg.find_tracebox(repo_a, fb_root, search_path=False), "")

            # Fallback exists -> returns fallback
            _make_executable(tb_fb)
            self.assertEqual(dbg.find_tracebox(repo_a, fb_root, search_path=False), tb_fb)

            # Repo local exists -> takes precedence over fallback
            _make_executable(tb_repo)
            self.assertEqual(dbg.find_tracebox(repo_a, fb_root, search_path=False), tb_repo)

    def test_cam_diag_sh_find_tracebox_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            fake_tb = os.path.join(td, "tracebox")
            _make_executable(fake_tb)
            env = os.environ.copy()
            env["CAM_TRACEBOX_BIN"] = fake_tb
            cmd = (
                f'ROOT_DIR="{td}"; '
                f'eval "$(awk \'/^find_tracebox\\(\\)/,/^}}/\' "{SCRIPTS_DIR}/cam_diag.sh")"; '
                'find_tracebox'
            )
            res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, env=env, check=True)
            self.assertEqual(res.stdout.strip(), fake_tb)


class TestCamQaGateHelpers(unittest.TestCase):
    def test_scan_umd_log_lines(self):
        lines = [
            "2026-12-24 02:55:40 [UMD][STATUS][INFO] normal startup",
            "2026-12-24 02:55:45 [UMD][POWER][INFO] sensor WIDE warm-up TIMEOUT_CONTINUE",
            "2026-12-24 02:55:46 [UMD][STREAM][WARN] LibArgus frame gap >25ms: sensor_id=0 dt_ms=112.4",
            "2026-12-24 02:55:47 [UMD][DRQ][ERR] DEADLINE_EXCEEDED req_id=-1 frame=-1 [DROP]",
        ]
        res = qa_gate.scan_umd_log_lines(lines)
        self.assertEqual(res["total_lines"], 4)
        self.assertEqual(res["counts"]["err"], 1)
        self.assertEqual(res["counts"]["warn"], 1)
        self.assertEqual(res["counts"]["req_id_neg1"], 1)
        self.assertEqual(res["counts"]["timeout_continue"], 1)
        self.assertEqual(res["counts"]["deadline_exceeded"], 1)
        self.assertEqual(res["counts"]["gap_gt_25ms"], 1)

    def test_verify_override_config_clean(self):
        clean_cfg = "traceMask=0x0000;\numdVerboseMask=0x00000;\n"
        ok, issues = qa_gate.verify_override_config_clean(clean_cfg)
        self.assertTrue(ok)
        self.assertEqual(issues, [])

        dirty_cfg = "traceMask=0x81d4;\numdVerboseMask=0x00004;\n"
        ok2, issues2 = qa_gate.verify_override_config_clean(dirty_cfg)
        self.assertFalse(ok2)
        self.assertEqual(len(issues2), 2)

    def test_parse_load_report_and_compact_summary(self):
        with tempfile.TemporaryDirectory() as td:
            rep_path = os.path.join(td, "load_report.json")
            sample = {
                "peak_camera_rss_mb": 171.2,
                "peak_camera_pss_mb": 156.4,
                "delta_wide_drops": 0,
                "delta_tele_drops": 0,
                "delta_umd_drops": 0,
                "stages": {"S8_PhotoZslHdrAuto": {"zsl_ms": 19.5, "hdr_ms": 318.2}},
                "perfetto_strict": {"passed": True},
                "video_iq": {"status": "PASS", "clips": {"S9_NativeVideo": {"status": "PASS"}}},
                "checks": {"zero_new_umd_drops": True, "video_iq_clean": True},
            }
            with open(rep_path, "w", encoding="utf-8") as f:
                json.dump(sample, f)
            m = qa_gate.parse_load_report_metrics(rep_path)
            self.assertTrue(m["all_checks_pass"])
            self.assertEqual(m["drops_w_t_u"], [0, 0, 0])
            self.assertEqual(m["s8_zsl_ms"], 19.5)

            gate_report = {
                "status": "PASS",
                "worktree": td,
                "fps": 60,
                "budget_mb": 200.0,
                "config_restored_clean": True,
                "steps": {
                    "load_3core": {"passed": True, "duration_s": 42.1, "metrics": m},
                    "load_5core": {"passed": True, "duration_s": 41.8, "metrics": m},
                    "native_iq": {"passed": True, "duration_s": 12.3, "summary_line": "NATIVE IQ RESULT: PASS"},
                    "zoom_continuity": {"passed": True, "duration_s": 10.1, "summary_line": "ZOOM CONTINUITY VERIFY: PASS"},
                },
                "umd_log_scan": {"counts": {"err": 0, "warn": 0, "req_id_neg1": 0, "timeout_continue": 0, "deadline_exceeded": 0, "gap_gt_25ms": 0}},
                "failures": [],
            }
            lines = qa_gate.format_summary_lines(gate_report, os.path.join(td, "qa_gate.json"))
            self.assertLessEqual(len(lines), 10)
            self.assertIn("QA_GATE: PASS", lines[0])

    def test_build_step_commands_skip_flags(self):
        cmds = qa_gate.build_step_commands(
            "/tmp/wt", skip_3core=True, skip_5core=False, skip_native_iq=True, skip_zoom_continuity=False, use_sudo=False
        )
        names = [n for n, _ in cmds]
        self.assertEqual(names, ["load_5core", "zoom_continuity"])
        load_5_cmd = cmds[0][1]
        self.assertIn("--budget-mb", load_5_cmd)
        self.assertEqual(load_5_cmd[load_5_cmd.index("--budget-mb") + 1], "200")

    def test_umd_lifecycle_timeline_filters_heartbeats_and_keeps_init_transitions_anomalies(self):
        lines = [
            "2026-12-25 10:00:00 [UMD][STATUS][INFO] DualCameraService started (1280x720@60fps)",
            "2026-12-25 10:00:00 [UMD][STREAM][INFO] opening LibArgus session sensor-id=0",
            "2026-12-25 10:00:01 [UMD][LSC][INFO] Loaded CAM1 inverse LSC LUT from config/lenses/cam1.lut",
            "2026-12-25 10:00:01 [UMD][3A_SYNC][INFO] 3A Sync pre-seeded initial sens_ratio=1.45",
        ]
        # 80 identical steady-state HAL3 heartbeats + 40 per-frame verbose lines
        for i in range(1, 81):
            lines.append(
                f"2026-12-25 10:00:02 [UMD][HAL3][INFO] req#{i * 60} mode=DUAL_SYNC dt=+0.12ms | scene=NORMAL | glare=OFF | pipe=1.10ms"
            )
            if i <= 40:
                lines.append(f"2026-12-25 10:00:02 [UMD][LSC][VERBOSE] ApplyNv12Copy 1280x720 exec=420us")
        # State machine transitions + mode change in HAL3 heartbeat + anomalies
        lines.extend([
            "2026-12-25 10:00:05 [UMD][3A_SYNC][INFO] 3A Sync mode changed: MASTER_SLAVE_ALL -> OFF (hw_supported=1)",
            "2026-12-25 10:00:06 [UMD][HAL3][INFO] req#4860 mode=SINGLE_TELE dt=+0.00ms | scene=BACKLIGHT | glare=OFF | pipe=0.95ms",
            "2026-12-25 10:00:06 [UMD][HAL3][INFO] req#4920 mode=SINGLE_TELE dt=+0.00ms | scene=BACKLIGHT | glare=OFF | pipe=0.98ms",
            "2026-12-25 10:00:07 [UMD][STREAM][WARN] LibArgus frame gap >25ms: sensor_id=1 dt_ms=34.2",
            "2026-12-25 10:00:08 [UMD][DRQ][ERR] DEADLINE_EXCEEDED req_id=-1 frame=-1 [DROP]",
            "2026-12-25 10:00:09 [UMD][STATUS][INFO] DualCameraService stopped",
        ])

        tl = qa_gate.extract_umd_lifecycle_timeline(lines)
        self.assertEqual(tl["total_input_lines"], len(lines))
        # 79 duplicate DUAL_SYNC heartbeats + 40 VERBOSE + 1 duplicate SINGLE_TELE heartbeat = 120 filtered
        self.assertGreaterEqual(tl["filtered_heartbeats"], 115)
        self.assertEqual(tl["counts_by_category"]["anomaly"], 2)
        self.assertGreaterEqual(tl["counts_by_category"]["init_info"], 3)
        self.assertGreaterEqual(tl["counts_by_category"]["state_transition"], 4)
        self.assertLess(len(tl["timeline_lines"]), 25)

        joined = "\n".join(tl["timeline_lines"])
        self.assertIn("opening LibArgus session", joined)
        self.assertIn("Loaded CAM1 inverse LSC LUT", joined)
        self.assertIn("3A Sync pre-seeded", joined)
        self.assertIn("3A Sync mode changed", joined)
        self.assertIn("mode=SINGLE_TELE", joined)
        self.assertIn("DEADLINE_EXCEEDED", joined)
        self.assertNotIn("ApplyNv12Copy", joined)

    def test_handoff_blackboard_artifacts_and_summary_pointer(self):
        self.assertEqual(qa_gate.DEFAULT_HANDOFF_DIR, "/tmp/cam_handoff")
        real_sha = qa_gate.resolve_git_short_sha(REPO_ROOT)
        self.assertNotEqual(real_sha, "nogit")
        self.assertGreaterEqual(len(real_sha), 7)

        with tempfile.TemporaryDirectory() as td:
            handoff_dir = os.path.join(td, "cam_handoff")
            report = {
                "status": "PASS",
                "worktree": td,
                "fps": 60,
                "budget_mb": 200.0,
                "config_restored_clean": True,
                "umd_log_file": os.path.join(td, "cam_umd_test.log"),
                "steps": {
                    "native_iq": {"passed": True, "duration_s": 5.0, "summary_line": "PASS"},
                },
                "umd_log_scan": {
                    "counts": {"err": 0, "warn": 0, "req_id_neg1": 0, "timeout_continue": 0, "deadline_exceeded": 0, "gap_gt_25ms": 0}
                },
                "failures": [],
            }
            sample_logs = [
                "2026-12-25 10:00:00 [UMD][STREAM][INFO] opening LibArgus pipeline sensor-id=0",
                "2026-12-25 10:00:00 [UMD][LSC][INFO] CAM1 Tele inverse LSC enabled (calibrated=1)",
                "2026-12-25 10:00:01 [UMD][HAL3][INFO] req#60 mode=DUAL_SYNC | scene=NORMAL | glare=OFF",
                "2026-12-25 10:00:02 [UMD][HAL3][INFO] req#120 mode=DUAL_SYNC | scene=NORMAL | glare=OFF",
                "2026-12-25 10:00:03 [UMD][HAL3][INFO] req#180 mode=DUAL_SYNC | scene=NORMAL | glare=OFF",
            ]
            meta = qa_gate.write_handoff_artifacts(
                report=report,
                scanned_lines=sample_logs,
                worktree=td,
                handoff_dir=handoff_dir,
                sha="abc1234",
            )
            expected_qa = os.path.join(handoff_dir, "qa_abc1234.json")
            expected_tl = os.path.join(handoff_dir, "umd_timeline_abc1234.log")
            self.assertEqual(meta["qa_json"], expected_qa)
            self.assertEqual(meta["umd_timeline_log"], expected_tl)
            self.assertTrue(os.path.isfile(expected_qa))
            self.assertTrue(os.path.isfile(expected_tl))

            with open(expected_qa, "r", encoding="utf-8") as f:
                saved_qa = json.load(f)
            self.assertEqual(saved_qa["git_sha"], "abc1234")
            self.assertEqual(saved_qa["handoff"]["umd_timeline_log"], expected_tl)
            self.assertEqual(saved_qa["umd_timeline_summary"]["filtered_heartbeats"], 2)

            with open(expected_tl, "r", encoding="utf-8") as f:
                tl_text = f.read()
            self.assertIn("sha=abc1234", tl_text)
            self.assertIn("opening LibArgus pipeline", tl_text)
            self.assertIn("CAM1 Tele inverse LSC", tl_text)

            summary_lines = qa_gate.format_summary_lines(report, os.path.join(td, "qa_gate.json"))
            self.assertLessEqual(len(summary_lines), 10)
            self.assertTrue(any("qa_abc1234.json" in ln and "umd_timeline_abc1234.log" in ln for ln in summary_lines))


class TestUniversalZeroTokenIqAnalyzer(unittest.TestCase):
    def test_single_image_clean_and_corner_shading_plus_seam_attribution(self):
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            clean_png = os.path.join(td, "clean.png")
            cv2.imwrite(clean_png, np.full((h, w, 3), (130, 130, 130), dtype=np.uint8))

            out_json = os.path.join(td, "clean.json")
            out_txt = os.path.join(td, "clean.txt")
            rc = iq_analyzer.main(["--input", clean_png, "--output-json", out_json, "--output-text", out_txt])
            self.assertEqual(rc, 0)
            with open(out_json, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertEqual(rep["mode"], "single_image")
            self.assertEqual(rep["status"], "PASS")
            self.assertEqual(rep["summary"]["seam_row"], -1)
            self.assertEqual(rep["attributions"], [])
            self.assertIn("center", rep["roi_stats"])
            self.assertEqual(sorted(rep["roi_stats"]["corners"].keys()), ["bottom_left", "bottom_right", "top_left", "top_right"])
            for key in ("rg", "bg", "lab_a", "lab_b", "mean_y", "p05_y", "p98_y"):
                self.assertIn(key, rep["roi_stats"]["center"])
                self.assertIn(key, rep["roi_stats"]["corners_mean"])
            with open(out_txt, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("ROI Center", txt)
            self.assertIn("ROI Corners", txt)

            # Synthetic defect image: smooth radial corner vignetting + LSC green cast (strongest at top_left)
            # plus an abrupt horizontal tearing seam at row 89 -> 90.
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * 0.5) / (w * 0.5)
            ny = (yy - h * 0.5) / (h * 0.5)
            r2 = np.clip(nx * nx + ny * ny, 0.0, 2.0) / 2.0  # 0 at center, 1 at corners
            luma_scale = 1.0 - 0.55 * r2  # ~1.0 center, ~0.45 corners -> corner_vignetting
            base = np.full((h, w, 3), 150.0, dtype=np.float32)
            base[90:, :, :] = 205.0  # sharp horizontal seam at row 89 -> 90
            # Radial green LSC tint (attenuate R & B more than G toward corners; extra tint in top_left)
            tl_boost = np.clip(1.0 - (xx / (w * 0.6) + yy / (h * 0.6)) * 0.5, 0.0, 1.0) * r2
            defect_f = np.empty_like(base)
            defect_f[:, :, 0] = base[:, :, 0] * luma_scale * (1.0 - 0.30 * r2 - 0.20 * tl_boost)  # B
            defect_f[:, :, 1] = base[:, :, 1] * luma_scale                                         # G
            defect_f[:, :, 2] = base[:, :, 2] * luma_scale * (1.0 - 0.35 * r2 - 0.25 * tl_boost)  # R
            defect_img = np.clip(defect_f, 0, 255).astype(np.uint8)

            defect_png = os.path.join(td, "defect.png")
            cv2.imwrite(defect_png, defect_img)
            kf_dir = os.path.join(td, "kf")
            defect_json = os.path.join(td, "defect.json")
            rc2 = iq_analyzer.main([
                "--input", defect_png,
                "--output-json", defect_json,
                "--keyframe-dir", kf_dir,
                "--format", "json",
            ])
            self.assertEqual(rc2, 2)
            with open(defect_json, "r", encoding="utf-8") as f:
                rep2 = json.load(f)
            self.assertEqual(rep2["mode"], "single_image")
            self.assertEqual(rep2["status"], "FAIL")
            self.assertEqual(rep2["summary"]["seam_row"], 89)
            attr_types = {a["type"] for a in rep2["attributions"]}
            self.assertIn("seam_tearing", attr_types)
            self.assertIn("corner_color_shading", attr_types)
            self.assertIn("corner_vignetting", attr_types)
            self.assertEqual(rep2["roi_stats"]["center_vs_corners"]["worst_corner"], "top_left")
            self.assertEqual(len(rep2["exported_keyframes"]), 1)
            self.assertTrue(rep2["exported_keyframes"][0]["human_review_only"])
            self.assertTrue(os.path.isfile(rep2["exported_keyframes"][0]["png_path"]))

    def test_dual_image_ab_compare_mode_and_stream_roi_summary(self):
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            img_a = os.path.join(td, "wide_a.png")
            img_b_ok = os.path.join(td, "tele_b_ok.png")
            img_b_cast = os.path.join(td, "tele_b_cast.png")
            cv2.imwrite(img_a, np.full((h, w, 3), (135, 135, 135), dtype=np.uint8))
            cv2.imwrite(img_b_ok, np.full((h, w, 3), (134, 136, 135), dtype=np.uint8))
            # Green-cyan cast candidate B
            cv2.imwrite(img_b_cast, np.full((h, w, 3), (112, 148, 98), dtype=np.uint8))

            rep_ok = iq_analyzer.analyze_ab_pair(img_a, img_b_ok, iq_analyzer.AnalyzerConfig())
            self.assertEqual(rep_ok["mode"], "ab_compare")
            self.assertEqual(rep_ok["status"], "PASS")
            self.assertEqual(rep_ok["ab_diff"]["seam"]["b_seam_row"], -1)

            out_json = os.path.join(td, "ab_cast.json")
            out_txt = os.path.join(td, "ab_cast.txt")
            rc = iq_analyzer.main([
                "--compare-a", img_a,
                "--compare-b", img_b_cast,
                "--output-json", out_json,
                "--output-text", out_txt,
            ])
            self.assertEqual(rc, 2)
            with open(out_json, "r", encoding="utf-8") as f:
                rep_cast = json.load(f)
            self.assertEqual(rep_cast["mode"], "ab_compare")
            self.assertEqual(rep_cast["status"], "FAIL")
            self.assertLess(rep_cast["ab_diff"]["center_diff"]["d_rg"], -0.20)
            self.assertIn("green", rep_cast["ab_diff"]["center_diff"]["cast_direction"])
            self.assertIn("color_cast", {a["type"] for a in rep_cast["attributions"]})
            with open(out_txt, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("A->B Center", txt)
            self.assertIn("Attribution[color_cast]", txt)

            # NV12 sequence mode also emits roi_stats + seam_row + attributions
            nv12_path = os.path.join(td, f"seq_{w}x{h}_60fps.nv12")
            clean_nv12 = _make_nv12_from_bgr(w, h, (128, 128, 128)).tobytes()
            torn_bgr = np.full((h, w, 3), (85, 85, 85), dtype=np.uint8)
            torn_bgr[90:, :] = (165, 165, 165)
            i420 = cv2.cvtColor(torn_bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
            y_sz = w * h
            uv_sz = y_sz // 4
            u = i420[y_sz : y_sz + uv_sz].reshape(h // 2, w // 2)
            v = i420[y_sz + uv_sz : y_sz + 2 * uv_sz].reshape(h // 2, w // 2)
            uv = np.empty((h // 2, w), dtype=np.uint8)
            uv[:, 0::2] = u
            uv[:, 1::2] = v
            torn_nv12 = np.concatenate([i420[:y_sz], uv.reshape(-1)]).tobytes()
            with open(nv12_path, "wb") as f:
                f.write(clean_nv12 + clean_nv12 + torn_nv12 + clean_nv12)

            rep_seq = iq_analyzer.analyze_stream(nv12_path, iq_analyzer.AnalyzerConfig(width=w, height=h))
            self.assertEqual(rep_seq["mode"], "video_stream")
            self.assertEqual(rep_seq["status"], "FAIL")
            self.assertEqual(rep_seq["summary"]["seam_row"], 89)
            self.assertIn("center_vs_corners", rep_seq["roi_stats"])
            self.assertIn("seam_tearing", {a["type"] for a in rep_seq["attributions"]})


class TestColorSnapshotDiff(unittest.TestCase):
    def test_nv12_metrics_and_table(self):
        w, h = 160, 90
        wide_nv12 = _make_nv12_from_bgr(w, h, (128, 128, 128))
        tele_nv12 = _make_nv12_from_bgr(w, h, (120, 130, 145))  # slightly warmer R/G
        wm = color_diff.compute_nv12_color_metrics(wide_nv12, w, h)
        tm = color_diff.compute_nv12_color_metrics(tele_nv12, w, h)
        self.assertAlmostEqual(wm["rg"], 1.0, delta=0.03)
        self.assertGreater(tm["rg"], wm["rg"] + 0.08)

        row = color_diff.compute_pair_diff(
            "3A_ON_1.0x_Wide",
            wm,
            tm,
            {"exposure_ns": "16170000", "analog_gain": "4.0", "isp_digital_gain": "1.0"},
            {"exposure_ns": "16170000", "analog_gain": "6.5", "isp_digital_gain": "1.5"},
            {"wbTrimR": 0.99, "wbTrimB": 1.02, "sensRatio": 1.45, "mode": "MASTER_SLAVE_ALL"},
            {"enabled": True, "calibrated": True},
        )
        table = color_diff.format_comparison_table([row])
        self.assertIn("dR/G", table)
        self.assertIn("wbTrim(R/B)", table)
        self.assertIn("3A_ON_1.0x_Wide", table)
        self.assertIn("0.99/1.02", table)


class TestMergeGateScript(unittest.TestCase):
    def _git(self, repo: str, *args):
        return subprocess.run(
            ["git", "-C", repo, *args],
            capture_output=True,
            text=True,
            check=True,
        )

    def _init_repo(self, td: str) -> str:
        repo = os.path.join(td, "repo")
        os.makedirs(repo)
        self._git(repo, "init", "-b", "main")
        self._git(repo, "config", "user.email", "qa@test.local")
        self._git(repo, "config", "user.name", "QA Test")
        with open(os.path.join(repo, "README.md"), "w", encoding="utf-8") as f:
            f.write("hello\n")
        self._git(repo, "add", "README.md")
        self._git(repo, "commit", "-m", "chore: initial commit")
        return repo

    def test_rejects_dirty_and_forbidden_files_and_merges_clean_branch(self):
        script = os.path.join(SCRIPTS_DIR, "cam_merge_gate.sh")
        with tempfile.TemporaryDirectory() as td:
            repo = self._init_repo(td)

            # 1. Branch with forbidden .agents/ file must FAIL CLOSED
            self._git(repo, "checkout", "-b", "feat/bad-agents")
            os.makedirs(os.path.join(repo, ".agents"), exist_ok=True)
            with open(os.path.join(repo, ".agents", "secret.md"), "w", encoding="utf-8") as f:
                f.write("forbidden\n")
            self._git(repo, "add", ".agents/secret.md")
            self._git(repo, "commit", "-m", "bad: add .agents")

            # 2. Branch with forbidden docs/ORCA_BOTS.md must FAIL CLOSED
            self._git(repo, "checkout", "main")
            self._git(repo, "checkout", "-b", "feat/bad-bots")
            os.makedirs(os.path.join(repo, "docs"), exist_ok=True)
            with open(os.path.join(repo, "docs", "ORCA_BOTS.md"), "w", encoding="utf-8") as f:
                f.write("forbidden\n")
            self._git(repo, "add", "docs/ORCA_BOTS.md")
            self._git(repo, "commit", "-m", "bad: add ORCA_BOTS.md")

            # 3. Clean branch must PASS
            self._git(repo, "checkout", "main")
            self._git(repo, "checkout", "-b", "feat/clean")
            with open(os.path.join(repo, "app.txt"), "w", encoding="utf-8") as f:
                f.write("ok\n")
            self._git(repo, "add", "app.txt")
            self._git(repo, "commit", "-m", "feat: add clean app.txt")

            self._git(repo, "checkout", "main")

            # Dirty working tree must fail
            dirty_file = os.path.join(repo, "untracked.tmp")
            with open(dirty_file, "w", encoding="utf-8") as f:
                f.write("dirty\n")
            r_dirty = subprocess.run(
                ["bash", script, "feat/clean", "--repo", repo, "--skip-build"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_dirty.returncode, 0)
            os.remove(dirty_file)

            # Forbidden .agents/ must fail
            r_agents = subprocess.run(
                ["bash", script, "feat/bad-agents", "--repo", repo, "--skip-build"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_agents.returncode, 0)
            self.assertIn(".agents/secret.md", r_agents.stderr)

            # Forbidden docs/ORCA_BOTS.md must fail
            r_bots = subprocess.run(
                ["bash", script, "feat/bad-bots", "--repo", repo, "--skip-build"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_bots.returncode, 0)
            self.assertIn("docs/ORCA_BOTS.md", r_bots.stderr)

            # Clean branch merges with --no-ff and reports final SHA without pushing
            r_ok = subprocess.run(
                ["bash", script, "feat/clean", "--target", "main", "--repo", repo, "--skip-build"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
            self.assertIn("Latest HEAD SHA:", r_ok.stdout)
            self.assertIn("NOT pushed automatically", r_ok.stdout)
            parents = self._git(repo, "rev-list", "--parents", "-n", "1", "HEAD").stdout.strip().split()
            self.assertEqual(len(parents), 3)  # HEAD + 2 parents confirms --no-ff merge


class TestRecordVerifyHelpers(unittest.TestCase):
    def test_analyze_recording_phase_gaps_clean_and_spike(self):
        # Synthesize 60fps pulses spanning 1000ms..7000ms across 5 recording phases
        period_ms = 16.667
        counters = []
        t_ms = 1000.0
        for seq in range(1, 361):
            ts_us = t_ms * 1000.0
            counters.append((ts_us, "CAM0_Wide_Frame", seq))
            counters.append((ts_us + 50.0, "CAM0_Wide_Frame", 0))
            counters.append((ts_us + 400.0, "LocalPreview_Frame", seq))
            counters.append((ts_us + 450.0, "LocalPreview_Frame", 0))
            t_ms += period_ms

        phase_windows = {
            "pre_record": (None, 2300.0),
            "start_window_pm200ms": (2300.0, 2700.0),
            "sustained_record": (2700.0, 5300.0),
            "stop_window_pm200ms": (5300.0, 5700.0),
            "post_record": (5700.0, None),
        }
        clean = dbg.analyze_recording_phase_gaps(counters, phase_windows, gap_thresh_ms=22.0)
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["thresh_violations"], 0)
        self.assertIn("CAM0_Wide_Frame", clean["tracks"])
        self.assertIn("LocalPreview_Frame", clean["tracks"])
        for phase_name in phase_windows:
            st = clean["tracks"]["LocalPreview_Frame"][phase_name]
            self.assertGreater(st["frames"], 15)
            self.assertEqual(st["gt_22ms"], 0)
            self.assertAlmostEqual(st["fps"], 60.0, delta=0.5)

        # Inject a 28ms stall inside stop_window_pm200ms (around t=5500ms)
        shifted = []
        for ts_us, name, val in counters:
            if name == "LocalPreview_Frame" and ts_us >= 5500.0 * 1000.0:
                ts_us += 11333.0  # 16.667 + 11.333 = 28.0ms gap
            shifted.append((ts_us, name, val))
        spiked = dbg.analyze_recording_phase_gaps(shifted, phase_windows, gap_thresh_ms=22.0)
        self.assertFalse(spiked["passed"])
        self.assertEqual(spiked["thresh_violations"], 1)
        stop_st = spiked["tracks"]["LocalPreview_Frame"]["stop_window_pm200ms"]
        self.assertEqual(stop_st["gt_22ms"], 1)
        self.assertEqual(stop_st["gt_25ms"], 1)
        self.assertAlmostEqual(stop_st["max_ms"], 28.0, delta=0.1)

    def test_memory_snapshot_and_recorded_file_audit_and_cli_help(self):
        snap = dbg.sample_memory_snapshot("pre_record_baseline")
        self.assertEqual(snap["phase"], "pre_record_baseline")
        self.assertIn("boottime_ms", snap)
        self.assertIn("tot_pss_mb", snap)
        self.assertIn("tot_rss_mb", snap)

        with tempfile.TemporaryDirectory() as td:
            nv12 = os.path.join(td, "preview_test_1280x720_60fps.nv12")
            meta = nv12 + ".meta.txt"
            frame_bytes = 1280 * 720 * 3 // 2
            with open(nv12, "wb") as f:
                f.write(b"\x80" * (frame_bytes * 3))
            with open(meta, "w", encoding="utf-8") as f:
                f.write("format=NV12\nframes=3\n")
            audited = load_test._audit_recorded_files([nv12], cleanup=True)
            self.assertEqual(len(audited), 1)
            self.assertEqual(audited[0]["approx_frames"], 3)
            self.assertTrue(audited[0]["meta_exists"])
            self.assertTrue(audited[0]["cleaned"])
            self.assertFalse(os.path.exists(nv12))
            self.assertFalse(os.path.exists(meta))

        res = subprocess.run(
            [sys.executable, os.path.join(SCRIPTS_DIR, "cam_load_test.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for flag in ("--record-verify", "--record-mode", "--max-stop-ms", "--gap-thresh-ms", "(default: 200)"):
            self.assertIn(flag, res.stdout)

        res_gate = subprocess.run(
            [sys.executable, os.path.join(SCRIPTS_DIR, "cam_qa_gate.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("(default: 200)", res_gate.stdout)


class TestThresholdsSsot(unittest.TestCase):
    def test_ssot_singleton_and_shim_reexport(self):
        import cam_thresholds
        import cts
        import cts.thresholds as cts_thresholds

        self.assertIs(cam_thresholds.DEFAULT_THRESHOLDS, cts.DEFAULT_THRESHOLDS)
        self.assertIs(cam_thresholds.DEFAULT_THRESHOLDS, cts_thresholds.DEFAULT_THRESHOLDS)
        self.assertIs(cam_thresholds.CtsThresholds, cts.CtsThresholds)
        self.assertIs(cam_thresholds.load_thresholds, cts.load_thresholds)

    def test_cam_thresholds_pure_stdlib_zero_heavy_deps(self):
        code = (
            "import json, sys; "
            f"sys.path.insert(0, {SCRIPTS_DIR!r}); "
            "import cam_thresholds; "
            "bad = [m for m in ('cv2', 'numpy', 'cts', 'cam_debug_lib') if m in sys.modules]; "
            "print(json.dumps({'bad': bad, 'budget': cam_thresholds.DEFAULT_THRESHOLDS.ci_pss_budget_mb}))"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        payload = json.loads(res.stdout.strip())
        self.assertEqual(payload["bad"], [])
        self.assertEqual(payload["budget"], 200.0)

    def test_harness_runner_and_qa_gate_defaults_and_overrides(self):
        import cam_thresholds
        import cts
        import cts_runner

        th = cam_thresholds.DEFAULT_THRESHOLDS
        ctx = cts.CtsContext()
        self.assertEqual(ctx.port, th.default_port)
        self.assertEqual(ctx.stress_cores, th.default_stress_cores)
        self.assertEqual(ctx.record_mode, th.default_record_mode)
        self.assertEqual(ctx.record_pre_sec, th.record_pre_sec)
        self.assertEqual(ctx.record_duration_sec, th.record_duration_sec)
        self.assertEqual(ctx.record_post_sec, th.record_post_sec)
        self.assertEqual(ctx.timing_duration_sec, th.timing_duration_sec)
        self.assertEqual(ctx.zoom_cycles, th.zoom_cycles)
        self.assertEqual(ctx.stress_duration_sec, th.stress_duration_sec)

        args = cts_runner.build_parser().parse_args([])
        self.assertEqual(args.port, th.default_port)
        self.assertEqual(args.stress_cores, th.default_stress_cores)
        self.assertEqual(args.record_pre_sec, th.record_pre_sec)
        self.assertEqual(args.record_duration_sec, th.record_duration_sec)
        self.assertEqual(args.record_post_sec, th.record_post_sec)
        self.assertEqual(args.timing_duration_sec, th.timing_duration_sec)
        self.assertEqual(args.zoom_cycles, th.zoom_cycles)
        self.assertEqual(args.stress_duration_sec, th.stress_duration_sec)

        cmds_default = qa_gate.build_step_commands("/tmp/wt", use_sudo=False)
        load3_def = dict(cmds_default)["load_3core"]
        self.assertEqual(load3_def[load3_def.index("--budget-mb") + 1], f"{th.ci_pss_budget_mb:g}")
        self.assertEqual(load3_def[load3_def.index("--stress-cores") + 1], str(th.qa_gate_load_3core))
        niq_def = dict(cmds_default)["native_iq"]
        self.assertEqual(niq_def[niq_def.index("--port") + 1], str(th.default_port))

        cmds_override = qa_gate.build_step_commands("/tmp/wt", port=9090, budget_mb=185.0, use_sudo=False)
        load3_ovr = dict(cmds_override)["load_3core"]
        self.assertEqual(load3_ovr[load3_ovr.index("--budget-mb") + 1], "185")
        niq_ovr = dict(cmds_override)["native_iq"]
        self.assertEqual(niq_ovr[niq_ovr.index("--port") + 1], "9090")


if __name__ == "__main__":
    unittest.main(verbosity=2)
