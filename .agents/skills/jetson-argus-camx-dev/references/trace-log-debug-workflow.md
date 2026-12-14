# Tiered Trace & Log Bottleneck/Bug Localization Workflow

Reference companion for `jetson-argus-camx-dev`. Always use this closed-loop workflow when investigating bugs, performance regressions, 3A/flash anomalies, or optimizing new CHI/Core hot paths.

---

## 1. Golden Rules of Trace & Log Diagnosis
1. **Instrument First**: Every new module/scene gets its own one-hot `UMD_LOG_*` + `TRACE_MASK_*` in `common/include/cam_logmask.h`, `CAM_TRACE_SCOPE`/`CAM_TRACE_COUNTER` on hot stages, and L2 `UMD_LOG_VERBOSE` (compiled zero-cost when bit is off).
2. **Strict Orthogonal Tiering**: **NEVER** set `umdVerboseMask=0xFFFFF` + `traceMask=0x7FFF` together — per-frame verbose disk I/O + JSON serialization will cause artificial 60fps drops and mask real bottlenecks.
3. **Always Restore Config**: Every diagnostic script MUST snapshot `config/cam_override_settings.txt` upfront and restore + `GET /reload-config` in `finally:`.
4. **Know `.pftrace` vs `.json` Overhead**:
   - Kernel ftrace (`cam_diag.sh systrace` -> `.pftrace`, requires writable `/sys/kernel/tracing/trace_marker`): near-zero overhead (`CHI::ProcessResult` p95 `<0.35ms`).
   - User-space fallback (`cam_diag.sh trace` -> `.json`, triggered after board reboot if `trace_marker` loses write permission): adds ~`0.5–1.0ms` mutex/write jitter to `CHI::ProcessResult`. Always check the first line of `test_trace_perf.py` output (`systrace` vs `trace`) and alert the user to run `sudo scripts/setup_perfetto.sh` if it fell back.
5. **Measure Real Native Pixels**: Pair trace/log analysis with native `1280x720` NV12 captures (`/capture-yuv` / `scripts/verify_native_iq.py`), NEVER `640x360` HTTP `/snapshot`.

---

## 2. Four-Tier Orthogonal Mask Matrix (`scripts/cam_tiered_verify.py`)

Run all tiers (`python3 scripts/cam_tiered_verify.py --tier all --duration 4`) or isolate one subsystem (`--tier t1|t2|t3|t4`):

| Tier | Target Subsystem | `umdLogMask` (L1) | `umdVerboseMask` (L2) | `hal3EveryN` | `traceMask` | Key Slices & Counters to Audit |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T1** | Pipeline Baseline + HAL3 Summary | `0x04001` (`STATUS\|HAL3`) | `0x00000` | `1` | `0x01D4` (`FRAME_PIPE\|SYNC\|PIPELINE\|DRQ\|HAL3`) | `CAM0/CAM1/UMD_FrameOut` FPS & `PulseMax < 0.5ms`, `CHI::ProcessRequest < 0.1ms`, `StreamDispatch < 1ms`, `HAL3` p95 |
| **T2** | SceneAnalyzer + Highlight AE + Tap-to-AE + 3A Sync | `0x1C003` (`STATUS\|AE\|HAL3\|3A_SYNC\|SCENE`) | `0x18000` (`3A_SYNC\|SCENE`) | `60` | `0x0A14` (`FRAME_PIPE\|SYNC\|3A\|SCENE`) | `SceneAnalyzer::Evaluate < 0.5ms`, `3ASyncMaster::Compute < 0.25ms`, `SetAeRegion`, `3A_Delta_Y/Cb/Cr` |
| **T3** | Sparse Glare ROI + SAT Anti-Ghost & Zoom | `0x24011` (`STATUS\|ZOOM\|HAL3\|GLARE`) | `0x20010` (`GLARE\|ZOOM`) | `60` | `0x141C` (`FRAME_PIPE\|HTTP_IO\|SYNC\|ZOOM\|GLARE`) | `Glare::ClusterRois`, `Glare::RemoveRoi < 2ms`, `SAT::RenderZoomJpeg`, `SAT::AntiGhostBlend` |
| **T4** | Dual-Stream ZSL + AEB 3-Frame Mertens HDR + Native Capture | `0x44001` (`STATUS\|HAL3\|CAPTURE`) | `0x40000` (`CAPTURE`) | `60` | `0x2014` (`FRAME_PIPE\|SYNC\|CAPTURE`) | `Photo::ZslSelect`, `CaptureAebBurst`, `Photo::AebMertens`, actual AEB EV accuracy (`<= 0.25 EV`), native `1280x720` NV12 & photo size |
| **LSC** *(Ad-hoc)* | CAM1 12mm Flat-Field Inverse LSC | `0x84001` (`STATUS\|HAL3\|LSC`) | `0x80000` (`LSC`) | `60` | `0x469C` (`FRAME_PIPE\|HTTP_IO\|SYNC\|DRQ\|3A\|LSC`) | `LSC::ApplyBgr` (`LSC_ApplyBgr_us`), `LSC::ApplyNv12Copy` (`LSC_ApplyNv12_us`), `3ASyncMaster::Compute` (verify no per-pixel lock regression!) |

---

## 3. Symptom -> Trace/Log Triage Playbook

| Symptom | First Signals to Capture | Proven Root Causes & Fixes |
| :--- | :--- | :--- |
| **60fps drop or `PulseMax > 0.5ms` under load** | `test_trace_perf.py` + `drq-stats` + 3-core CPU burn test | Check if worker/HTTP/video threads are preempting `CAM0` (Core 2) or `CAM1` (Core 3). Verify `{0,1,4,5}` affinity isolation and `OnlineSpatialAligner` rate (if `alignLocked=false`, ORB retries at high frequency!). |
| **DRQ `StreamDispatch` wait > `1ms`** | `traceMask=0x00C4` + `/drq-stats` (`blocker_dep_name`, `wait_dep_us`) | Never make `StreamDispatch` wait on HW IPC (`3ASyncSlave`) or heavy `ZoomSatAlign`; only wait on pure-CPU `SceneAnalysis_Fence`. |
| **`3ASyncMaster` latency jumps (`>0.3ms`)** | `traceMask=0x0280` (`DRQ\|3A`) | Check for per-pixel mutex locks or struct copies inside `SampleCenterYuv` / `SampleAlignedOverlapYuv` (e.g., always call `AcquireActiveLut()` ONCE per frame!). |
| **Photo HDR preview flash** | T4 logs (`StillStream AEB got[...]`) + per-frame preview Y trace | Ensure `setAeLock(true)` on AEB requests, burst order `{-1.5, +1.5, 0.0}`, `ThreeASyncController::SetAebSuspended` (250ms), and preview frame hold (180ms). |
| **Wide vs Tele brightness / tint mismatch** | `scripts/verify_native_iq.py` + `/3a-sync` (`sensRatio`, `wbTrimR/B`, `yDelta`) | Check `alignLocked` (unaligned 70% box suffers FOV-content bias; $A_{w2t}$ overlap sampling fixes it). When unaligned + LSC active, verify `wbTrim` is clamped `[0.95, 1.05]` and `ResetWbTrims()` ran BEFORE LSC calibration. |
| **CAM1 12mm pink edges / corner overshoot / NV12 vs JPG mismatch** | Native `1280x720` NV12 vs `2560x720` `dual.jpg` (`/capture-yuv`, `LSC OFF` vs `ON`) | Check BT.601 limited-range (`1.164*(Y-16)+1.596*(Cr-128)`) parity across `CalibrateFromNv12Frames`, `ApplyNv12ToCopy`, and OpenCV `ApplyBgr`; check `uint16_t clip_t_q8_lut` (no `256->0` wrap); test `/lsc?black=0&sat=1.0` to separate software stretch noise from sensor gain noise. |
| **RSS / PSS memory creep** | `/proc/<pid>/smaps_rollup` (`Rss`, `Pss`, `Private_Dirty`) before & after stress | Avoid `thread_local cv::Mat` for large full-res on-demand buffers (use local `cv::Mat` so `M_MMAP_THRESHOLD=128KB` unmaps immediately); keep `opencv_videoio` unlinked and `cv::setNumThreads(1)`. |

---

## 4. High-Load Stress & Memory Verification Snippets

- **Check real RSS/PSS/Dirty footprint**:
  ```bash
  grep -E '^(Rss|Pss|Private_Dirty):' /proc/$(pgrep -x camera_preview_app)/smaps_rollup
  ```
- **3-Core Co-Resident App Load Storm Test** (verifies 60fps camera SLA while simulating heavy independent external apps):
  Run 3 temporary CPU-burn workers (`python3 -c 'while True: pass'`) in parallel with `python3 scripts/test_trace_perf.py --capture 5`, then kill the burn workers immediately and verify `OVERALL SLA RESULT: PASS` (`PulseMax < 0.5ms`, `0` frame drops).
