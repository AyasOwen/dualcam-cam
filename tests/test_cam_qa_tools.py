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
                "budget_mb": 250.0,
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
