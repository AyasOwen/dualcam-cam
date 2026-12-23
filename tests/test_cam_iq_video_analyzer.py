#!/usr/bin/env python3
"""
Synthetic Self-Test Suite for scripts/cam_iq_video_analyzer.py.

Verifies all 4 anomaly detectors + clean baseline + multi-format inputs (lossless 1280x720 NV12,
paired Wide NV12 prefix, local .avi video, raw .mjpg stream) + <=3 keyframe PNG cap.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
sys.path.insert(0, SCRIPTS_DIR)
import cam_iq_video_analyzer as iq  # noqa: E402


def make_nv12_frame(w: int, h: int, y_val: int, cb_val: int = 128, cr_val: int = 128) -> bytes:
    y = np.full((h, w), y_val, dtype=np.uint8)
    uv = np.empty((h // 2, w // 2, 2), dtype=np.uint8)
    uv[:, :, 0] = cb_val
    uv[:, :, 1] = cr_val
    return y.tobytes() + uv.tobytes()


def make_nv12_from_bgr(bgr: np.ndarray) -> bytes:
    h, w = bgr.shape[:2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = i420[:h, :w]
    u = i420[h : h + h // 4, :].reshape((h // 2, w // 2))
    v = i420[h + h // 4 :, :].reshape((h // 2, w // 2))
    uv = np.stack([u, v], axis=-1)
    return y.tobytes() + uv.tobytes()


def write_nv12_stream(path: str, frames: list) -> None:
    with open(path, "wb") as f:
        for raw in frames:
            f.write(raw)


class TestCamIqVideoAnalyzer(unittest.TestCase):
    def test_clean_paired_nv12_passes_with_zero_keyframes(self):
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            pfx = os.path.join(td, f"video_20261223_120000_{w}x{h}_60fps")
            wide_frames = [make_nv12_frame(w, h, 128, 128, 128) for _ in range(10)]
            tele_frames = [make_nv12_frame(w, h, 126 + (i % 2), 128, 128) for i in range(10)]
            write_nv12_stream(pfx + "_cam0_wide.nv12", wide_frames)
            write_nv12_stream(pfx + "_cam1_tele.nv12", tele_frames)

            kf_dir = os.path.join(td, "kf")
            out_json = os.path.join(td, "report.json")
            rc = iq.main(["--prefix", pfx, "--output-json", out_json, "--keyframe-dir", kf_dir])
            self.assertEqual(rc, 0)
            with open(out_json, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertEqual(rep["status"], "PASS")
            self.assertEqual(rep["analyzed_frames"], 10)
            self.assertEqual(rep["summary"]["total_anomalies"], 0)
            self.assertEqual(len(rep["exported_keyframes"]), 0)
            self.assertFalse(os.path.exists(kf_dir))

    def test_detects_purple_frame_pulse_on_native_1280x720_nv12(self):
        w, h = 1280, 720
        with tempfile.TemporaryDirectory() as td:
            nv12_path = os.path.join(td, f"clip_{w}x{h}_60fps.nv12")
            normal = make_nv12_frame(w, h, 124, 128, 128)
            # Purple flash: high Cb (+36) & high Cr (+40) -> strong R+B-2G spike
            purple = make_nv12_frame(w, h, 124, 164, 168)
            frames = [normal, normal, normal, normal, normal, purple, normal, normal]
            write_nv12_stream(nv12_path, frames)

            kf_dir = os.path.join(td, "kf")
            out_json = os.path.join(td, "report.json")
            rc = iq.main(["--input", nv12_path, "--output-json", out_json, "--keyframe-dir", kf_dir])
            self.assertEqual(rc, 2)
            with open(out_json, "r", encoding="utf-8") as f:
                rep = json.load(f)
            self.assertEqual(rep["status"], "FAIL")
            self.assertEqual(rep["summary"]["counts_by_type"]["purple_pulse"], 1)
            purple_frames = [a["frame_index"] for a in rep["anomalies"] if "purple_pulse" in a["types"]]
            self.assertEqual(purple_frames, [5])
            # Timestamp aligned to 60fps: frame 5 -> 83.33ms
            f5 = [a for a in rep["anomalies"] if a["frame_index"] == 5][0]
            self.assertAlmostEqual(f5["timestamp_ms"], 5 * 1000.0 / 60.0, delta=0.5)
            self.assertEqual(len(rep["exported_keyframes"]), 1)
            for kf in rep["exported_keyframes"]:
                self.assertTrue(os.path.isfile(kf["png_path"]))

    def test_detects_green_cyan_color_cast_against_wide_ref(self):
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            wide_path = os.path.join(td, f"wide_{w}x{h}_60fps.nv12")
            tele_path = os.path.join(td, f"tele_{w}x{h}_60fps.nv12")
            wide_bgr = np.full((h, w, 3), (140, 140, 140), dtype=np.uint8)
            # Green/cyan cast Tele: R=105, G=145, B=118 (R/G=0.72, B/G=0.81 vs Wide 1.00)
            tele_bgr = np.full((h, w, 3), (118, 145, 105), dtype=np.uint8)
            write_nv12_stream(wide_path, [make_nv12_from_bgr(wide_bgr)] * 4)
            write_nv12_stream(tele_path, [make_nv12_from_bgr(tele_bgr)] * 4)

            rep = iq.analyze_stream(tele_path, iq.AnalyzerConfig(width=w, height=h), wide_ref_path=wide_path)
            self.assertEqual(rep["status"], "FAIL")
            self.assertEqual(rep["summary"]["counts_by_type"]["color_cast"], 4)
            self.assertLess(rep["summary"]["wide_delta"]["mean_rg_delta"], -0.15)
            self.assertLess(rep["summary"]["wide_delta"]["mean_bg_delta"], -0.10)
            self.assertIn("green", rep["anomalies"][0]["metrics"].get("cast_direction", ""))

    def test_detects_exposure_luma_jump(self):
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            nv12_path = os.path.join(td, f"luma_{w}x{h}_60fps.nv12")
            frames = [make_nv12_frame(w, h, 95, 128, 128)] * 4 + [make_nv12_frame(w, h, 145, 128, 128)] * 4
            write_nv12_stream(nv12_path, frames)

            rep = iq.analyze_stream(nv12_path, iq.AnalyzerConfig(width=w, height=h))
            self.assertEqual(rep["status"], "FAIL")
            self.assertGreaterEqual(rep["summary"]["counts_by_type"]["luma_jump"], 1)
            jump_frames = [a["frame_index"] for a in rep["anomalies"] if "luma_jump" in a["types"]]
            self.assertIn(4, jump_frames)
            f4 = [a for a in rep["anomalies"] if a["frame_index"] == 4][0]
            self.assertGreater(f4["metrics"]["d_y"], 40.0)

    def test_detects_horizontal_seam_tearing(self):
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            nv12_path = os.path.join(td, f"tear_{w}x{h}_60fps.nv12")
            clean = make_nv12_frame(w, h, 120, 128, 128)
            torn_y = np.full((h, w), 85, dtype=np.uint8)
            torn_y[90:, :] = 155  # Abrupt horizontal tear at row 89 -> 90
            torn_uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)
            torn = torn_y.tobytes() + torn_uv.tobytes()
            write_nv12_stream(nv12_path, [clean, clean, torn, clean])

            rep = iq.analyze_stream(nv12_path, iq.AnalyzerConfig(width=w, height=h))
            self.assertEqual(rep["status"], "FAIL")
            self.assertEqual(rep["summary"]["counts_by_type"]["seam_tearing"], 1)
            f2 = [a for a in rep["anomalies"] if a["frame_index"] == 2][0]
            self.assertIn("seam_tearing", f2["types"])
            self.assertEqual(f2["metrics"]["seam_row"], 89)

    def test_video_avi_and_raw_mjpeg_and_max_3_keyframe_cap(self):
        w, h = 320, 180
        with tempfile.TemporaryDirectory() as td:
            # 1. Local .avi video with >10 anomalous frames -> must export strictly <=3 keyframes
            avi_path = os.path.join(td, "test.avi")
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            vw = cv2.VideoWriter(avi_path, fourcc, 30.0, (w, h))
            self.assertTrue(vw.isOpened())
            mjpg_path = os.path.join(td, "test.mjpg")
            mjpg_chunks = []
            for i in range(16):
                if i in (2, 4, 6, 8, 10, 12):
                    # Purple flash
                    bgr = np.full((h, w, 3), (200, 90, 200), dtype=np.uint8)
                elif i == 14:
                    # Horizontal tear
                    bgr = np.full((h, w, 3), (80, 80, 80), dtype=np.uint8)
                    bgr[90:, :] = (165, 165, 165)
                else:
                    bgr = np.full((h, w, 3), (125, 125, 125), dtype=np.uint8)
                vw.write(bgr)
                ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.assertTrue(ok)
                mjpg_chunks.append(enc.tobytes())
            vw.release()
            with open(mjpg_path, "wb") as f:
                for ch in mjpg_chunks:
                    f.write(ch)

            kf_avi = os.path.join(td, "kf_avi")
            rep_avi = iq.analyze_stream(avi_path, iq.AnalyzerConfig(fps=30.0, max_keyframes=3), keyframe_dir=kf_avi)
            self.assertEqual(rep_avi["status"], "FAIL")
            self.assertGreater(rep_avi["summary"]["total_anomalies"], 5)
            self.assertLessEqual(len(rep_avi["exported_keyframes"]), 3)
            self.assertGreaterEqual(len(rep_avi["exported_keyframes"]), 1)
            self.assertGreaterEqual(rep_avi["summary"]["counts_by_type"]["purple_pulse"], 1)
            self.assertGreaterEqual(rep_avi["summary"]["counts_by_type"]["seam_tearing"], 1)

            # 2. Raw concatenated .mjpg stream fallback
            kf_mjpg = os.path.join(td, "kf_mjpg")
            rep_mjpg = iq.analyze_stream(mjpg_path, iq.AnalyzerConfig(fps=30.0, max_keyframes=3), keyframe_dir=kf_mjpg)
            self.assertEqual(rep_mjpg["status"], "FAIL")
            self.assertEqual(rep_mjpg["analyzed_frames"], 16)
            self.assertLessEqual(len(rep_mjpg["exported_keyframes"]), 3)

            # 3. Verify cam_load_test.py CLI accepts --check-video-iq cleanly
            help_res = subprocess.run(
                [sys.executable, os.path.join(SCRIPTS_DIR, "cam_load_test.py"), "--help"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("--check-video-iq", help_res.stdout)

    def test_zoom_sweep_into_dark_foreground_not_flagged_as_luma_jump(self):
        """Rapid SAT zoom cropping bright textured room into dark textured foreground must not false-fail luma_jump."""
        w, h = 320, 180
        # High-contrast textured scene: bright patterned walls (~175) with dark textured center foreground (~42)
        yy, xx = np.mgrid[0:h, 0:w]
        bg_y = np.clip(165 + 25 * np.sin(xx * 0.14) + 20 * np.cos(yy * 0.16), 30, 235)
        scene_y = bg_y.copy()
        # Dark textured foreground object occupying central ~30% width x 40% height
        fg_mask = (np.abs(xx - w * 0.5) < w * 0.15) & (np.abs(yy - h * 0.5) < h * 0.22)
        fg_tex = 42 + 16 * np.sin(xx * 0.35 + yy * 0.22)
        scene_y[fg_mask] = fg_tex[fg_mask]
        scene_y_u8 = scene_y.astype(np.uint8)

        def zoom_nv12(z: float) -> bytes:
            cw = max(16, int(round(w / z)))
            ch = max(16, int(round(h / z)))
            x0 = (w - cw) // 2
            y0 = (h - ch) // 2
            crop = cv2.resize(scene_y_u8[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
            uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)
            return crop.tobytes() + uv.tobytes()

        # Rapid zoom sweep: 1.0x -> 2.8x -> 5.5x -> 1.0x (causes |dY| > 40 across zoom jumps)
        frames = [zoom_nv12(1.0), zoom_nv12(1.0), zoom_nv12(2.8), zoom_nv12(5.5), zoom_nv12(5.5), zoom_nv12(1.0)]
        with tempfile.TemporaryDirectory() as td:
            nv12_path = os.path.join(td, f"sat_zoom_{w}x{h}_60fps.nv12")
            write_nv12_stream(nv12_path, frames)
            rep = iq.analyze_stream(nv12_path, iq.AnalyzerConfig(width=w, height=h))
            self.assertEqual(rep["summary"]["counts_by_type"]["luma_jump"], 0)
            self.assertEqual(rep["status"], "PASS")
            self.assertGreaterEqual(rep["summary"].get("luma_scene_change_suppressed", 0), 2)

    def test_detects_real_exposure_jump_on_textured_scene_and_black_dropout(self):
        """Genuine exposure flash on same textured framing and black dropout frames must still fail luma_jump."""
        w, h = 320, 180
        yy, xx = np.mgrid[0:h, 0:w]
        base_y = np.clip(95 + 32 * np.sin(xx * 0.12) * np.cos(yy * 0.15) + 18 * ((xx // 20 + yy // 20) % 2), 25, 160)
        uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)
        f_normal = base_y.astype(np.uint8).tobytes() + uv.tobytes()
        # Real global exposure jump (+55% multiplicative) on identical framing
        f_overexp = np.clip(base_y * 1.55, 0, 255).astype(np.uint8).tobytes() + uv.tobytes()
        # Corrupted near-black dropout frame
        f_black = make_nv12_frame(w, h, 4, 128, 128)

        with tempfile.TemporaryDirectory() as td:
            nv12_path = os.path.join(td, f"exp_flash_{w}x{h}_60fps.nv12")
            write_nv12_stream(nv12_path, [f_normal, f_normal, f_overexp, f_normal, f_black, f_normal])
            rep = iq.analyze_stream(nv12_path, iq.AnalyzerConfig(width=w, height=h))
            self.assertEqual(rep["status"], "FAIL")
            jump_frames = [a["frame_index"] for a in rep["anomalies"] if "luma_jump" in a["types"]]
            self.assertIn(2, jump_frames)
            self.assertIn(4, jump_frames)

    def test_smooth_zoom_ramp_across_high_contrast_foreground_not_luma_jump(self):
        """Smooth SAT zoom step across high-contrast dark foreground + bright wall (NCC~0.85) must not false-fail."""
        w, h = 320, 180
        yy, xx = np.mgrid[0:h, 0:w]
        # High-contrast bimodal scene mirroring real S3 f00045 (bright wall ~230, dark jacket ~38)
        scene_y = np.full((h, w), 228.0, dtype=np.float32)
        scene_y += 6.0 * np.sin(xx * 0.08) + 4.0 * np.cos(yy * 0.10)
        # Large dark foreground object occupying right/bottom quadrant with sloped shoulder boundary
        fg = (xx >= int(w * 0.36)) & (yy >= (h * 0.24 + 0.18 * (xx - w * 0.36)))
        scene_y[fg] = 38.0 + 7.0 * np.sin(xx[fg] * 0.20 + yy[fg] * 0.15)
        scene_u8 = np.clip(scene_y, 0, 255).astype(np.uint8)
        uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)

        def zoom_y(z: float) -> np.ndarray:
            cw = max(16, int(round(w / z)))
            ch = max(16, int(round(h / z)))
            x0 = (w - cw) // 2
            y0 = (h - ch) // 2
            return cv2.resize(scene_u8[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)

        # Single-frame zoom step ~1.25x (NCC ~ 0.85 > 0.65, |dY| > 12, localized boundary shift, raw_med ~ 0)
        f1 = zoom_y(1.00).tobytes() + uv.tobytes()
        f2 = zoom_y(1.28).tobytes() + uv.tobytes()
        f3 = zoom_y(1.64).tobytes() + uv.tobytes()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, f"s3_ramp_{w}x{h}_60fps.nv12")
            write_nv12_stream(p, [f1, f1, f2, f3, f3])
            rep = iq.analyze_stream(p, iq.AnalyzerConfig(width=w, height=h))
            self.assertEqual(rep["summary"]["counts_by_type"]["luma_jump"], 0, rep)
            self.assertEqual(rep["status"], "PASS")
            self.assertGreaterEqual(rep["summary"].get("luma_scene_change_suppressed", 0), 1)

    def test_real_ae_gain_offset_gamma_and_zoom_plus_ae_flash_still_flagged(self):
        """Pure AE gain/offset/gamma jumps AND simultaneous zoom+AE flash must still trigger luma_jump."""
        w, h = 320, 180
        yy, xx = np.mgrid[0:h, 0:w]
        scene_y = np.full((h, w), 195.0, dtype=np.float32)
        scene_y += 8.0 * np.sin(xx * 0.08) + 6.0 * np.cos(yy * 0.10)
        fg = (xx >= int(w * 0.36)) & (yy >= int(h * 0.24))
        scene_y[fg] = 48.0 + 7.0 * np.sin(xx[fg] * 0.20 + yy[fg] * 0.15)
        base = np.clip(scene_y, 0, 255).astype(np.uint8)
        uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)

        def to_nv12(ym: np.ndarray) -> bytes:
            return np.clip(ym, 0, 255).astype(np.uint8).tobytes() + uv.tobytes()

        # 1) Pure AE gain (+22%), 2) Pure AE offset (+18), 3) Pure AE gamma (0.76), 4) Zoom 1.25x + AE +22
        cw, ch = int(round(w / 1.25)), int(round(h / 1.25))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        zoomed = cv2.resize(base[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        cases = [
            ("ae_gain", base.astype(np.float32) * 1.22),
            ("ae_offset", base.astype(np.float32) + 18.0),
            ("ae_gamma", 255.0 * ((base.astype(np.float32) / 255.0) ** 0.76)),
            ("zoom_plus_ae", zoomed + 22.0),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, mod in cases:
                p = os.path.join(td, f"{name}_{w}x{h}_60fps.nv12")
                write_nv12_stream(p, [to_nv12(base), to_nv12(base), to_nv12(mod), to_nv12(mod)])
                rep = iq.analyze_stream(p, iq.AnalyzerConfig(width=w, height=h))
                jump_frames = [a["frame_index"] for a in rep["anomalies"] if "luma_jump" in a["types"]]
                self.assertIn(2, jump_frames, f"case {name} missed luma_jump: {rep}")

    def test_textured_room_zoom_suppressed_while_zoom_plus_ae_and_color_cast_thresholds_hold(self):
        """Richly textured zoom with unsigned raw_med > 10 but |signed_med| ~ 0 must pass;
        simultaneous zoom + AE gain/offset must still fail, and mild cool B/G (<0.12, dAB<9) must not false-fail."""
        w, h = 320, 180
        yy, xx = np.mgrid[0:h, 0:w]
        # Richly textured room (posters, monitors, desk pattern + dark foreground jacket)
        # where zooming shifts >50% of pixels across textured gradients (unsigned raw_med > 12)
        scene_y = (
            185.0
            + 38.0 * np.sin(xx * 0.23) * np.cos(yy * 0.19)
            + 24.0 * np.sin((xx + yy) * 0.14)
        )
        # Sloped dark foreground jacket silhouette (avoids artificial horizontal scanline tear)
        fg = (xx >= int(w * 0.18)) & (xx <= int(w * 0.56)) & (yy >= (h * 0.22 + 0.18 * np.abs(xx - w * 0.37)))
        scene_y[fg] = 36.0 + 14.0 * np.sin(xx[fg] * 0.31 + yy[fg] * 0.27)
        base = np.clip(scene_y, 16, 240).astype(np.uint8)
        uv = np.full((h // 2, w // 2, 2), 128, dtype=np.uint8)

        def zoom_y(z: float) -> np.ndarray:
            cw, ch = max(16, int(round(w / z))), max(16, int(round(h / z)))
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            return cv2.resize(base[y0 : y0 + ch, x0 : x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)

        def to_nv12(ym: np.ndarray) -> bytes:
            return np.clip(ym, 0, 255).astype(np.uint8).tobytes() + uv.tobytes()

        z10 = zoom_y(1.00)
        z13 = zoom_y(1.30)
        t0, t1 = iq._compute_luma_thumb(z10), iq._compute_luma_thumb(z13)
        _, _, _, _, raw_med, signed_med = iq._compute_scene_change_metrics(t0, t1)
        self.assertGreater(raw_med, 10.0)
        self.assertLess(abs(signed_med), 6.0)

        with tempfile.TemporaryDirectory() as td:
            p_zoom = os.path.join(td, f"tex_zoom_{w}x{h}_60fps.nv12")
            write_nv12_stream(p_zoom, [to_nv12(z10), to_nv12(z10), to_nv12(z13), to_nv12(z10)])
            rep_zoom = iq.analyze_stream(p_zoom, iq.AnalyzerConfig(width=w, height=h))
            self.assertEqual(rep_zoom["summary"]["counts_by_type"]["luma_jump"], 0, rep_zoom)
            self.assertEqual(rep_zoom["status"], "PASS")

            # Simultaneous zoom + AE gain (1.25x) on the exact same textured scene MUST fail luma_jump
            p_flash = os.path.join(td, f"tex_zoom_ae_{w}x{h}_60fps.nv12")
            z13_bright = np.clip(z13.astype(np.float32) * 1.25, 0, 255)
            write_nv12_stream(p_flash, [to_nv12(z10), to_nv12(z10), to_nv12(z13_bright), to_nv12(z13_bright)])
            rep_flash = iq.analyze_stream(p_flash, iq.AnalyzerConfig(width=w, height=h))
            self.assertGreaterEqual(rep_flash["summary"]["counts_by_type"]["luma_jump"], 1, rep_flash)

            # Mild cool standalone Auto-AWB drift (dRG~0.01, dBG~0.105, dAB~7.5 < 9.0) must not false-fail
            wide_bgr = np.full((h, w, 3), (125, 130, 125), dtype=np.uint8)   # B/G=0.962, R/G=0.962
            tele_bgr = np.full((h, w, 3), (139, 130, 126), dtype=np.uint8)   # B/G=1.069 (dBG=+0.107, dAB~7.0)
            wp = os.path.join(td, f"mild_wide_{w}x{h}_60fps.nv12")
            tp = os.path.join(td, f"mild_tele_{w}x{h}_60fps.nv12")
            write_nv12_stream(wp, [make_nv12_from_bgr(wide_bgr)] * 4)
            write_nv12_stream(tp, [make_nv12_from_bgr(tele_bgr)] * 4)
            rep_mild = iq.analyze_stream(tp, iq.AnalyzerConfig(width=w, height=h), wide_ref_path=wp)
            self.assertEqual(rep_mild["summary"]["counts_by_type"]["color_cast"], 0, rep_mild)
            self.assertEqual(rep_mild["status"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
