# Tiered Trace & Log Diagnostic Workflow (`attack-the-premise` + Evidence-First)

Reference companion for `jetson-argus-camx-dev`. Use this runbook for all live profiling, bug localization, and before/after verification.

---

## 1. Core Diagnostic Disciplines
1. **Instrument Before Optimizing**: Every hot path has one-hot `UMD_LOG_*` + `TRACE_MASK_*` (`common/include/cam_logmask.h`), `CAM_TRACE_SCOPE` / `CAM_TRACE_COUNTER`, and zero-cost-when-off `UMD_LOG_VERBOSE`.
2. **Orthogonal Tiering Only**: **NEVER** enable all `umdVerboseMask` + `traceMask` bits together (disk I/O breaks 60fps). Always restore `config/cam_override_settings.txt` + `GET /reload-config` in `finally:`.
3. **`.pftrace` vs `.json` Awareness**: Kernel ftrace (`systrace` -> `.pftrace`) has near-zero overhead (`CHI::ProcessResult` p95 `<0.35ms`). After a board reboot, unwritable `/sys/kernel/tracing/trace_marker` triggers JSON fallback (`cam_diag.sh trace`), adding ~`0.5–1.0ms` mutex jitter — check line 1 of `test_trace_perf.py` and prompt the user to run `sudo /home/aa/Camera/scripts/setup_perfetto.sh`.

---

## 2. Fast A/B Premise-Isolation Probes (`attack-the-premise`)

Run these zero-recompile live probes **before editing code** to prove which layer owns a symptom:

| Question | Live A/B Probe | Decision Rule |
| :--- | :--- | :--- |
| Pink/tint from CHI 3A or upstream ISP LSC? | `/3a-sync?mode=all` vs `/3a-sync?mode=off` + native `/capture-yuv` center vs 4-corner `R/G, B/G` | Still radial pink under `3A OFF` -> upstream ISP LSC/CRA mismatch, not CHI 3A. |
| Noise from sensor gain or LSC software stretch? | `/lsc?enable=0` vs `/lsc?black=0&sat=1.0` vs `/lsc?black=12&sat=1.28` on native NV12 | Quantify dark (`Y<55`) Laplacian std across all 3 before adding any denoiser. |
| Brightness mismatch from 3A math or FOV content? | Compare unaligned 70% box vs ORB-matched overlap pixels (`scripts/verify_native_iq.py`) | Large gap between unaligned vs matched -> FOV bias, not gain math. |
| Glare flicker from detector or render fence? | `/scene?glare=off` vs `auto` + `traceMask=0x10C4` (`FRAME_PIPE\|PIPELINE\|DRQ\|GLARE`) | Check `Glare::RemoveRoi` vs `SceneAnalysis_Fence` ordering in trace. |

---

## 3. Orthogonal Tiered Mask Matrix (`scripts/cam_tiered_verify.py`)

| Tier | Scope | `umdLogMask` (L1) | `umdVerboseMask` (L2) | `hal3EveryN` | `traceMask` | SLA / Audit Targets |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T1** | Pipeline Baseline + HAL3 | `0x04001` | `0x00000` | `1` | `0x01D4` | `CAM0/CAM1/UMD ≈ 60.0 FPS`, `PulseMax < 0.5ms`, `ProcessRequest < 0.1ms`, `StreamDispatch < 1ms` |
| **T2** | Scene + Highlight AE + Tap-AE + 3A | `0x1C003` | `0x18000` | `60` | `0x0A14` | `SceneAnalyzer::Evaluate < 0.5ms`, `3ASyncMaster::Compute < 0.25ms`, `3A_Delta_Y/Cb/Cr` |
| **T3** | Glare ROI + SAT Anti-Ghost/Zoom | `0x24011` | `0x20010` | `60` | `0x141C` | `Glare::RemoveRoi < 2ms`, `SAT::AntiGhostBlend`, `SAT::RenderZoomJpeg` |
| **T4** | ZSL + AEB HDR + Native Capture | `0x44001` | `0x40000` | `60` | `0x2014` | Actual AEB EV error `<= 0.25 EV`, native `1280x720` NV12 & photo JPEG sizes |
| **LSC** | CAM1 12mm Inverse LSC *(ad-hoc)* | `0x84001` | `0x80000` | `60` | `0x469C` | `LSC_ApplyBgr_us` (`<3ms` @ `640x360`), `LSC_ApplyNv12_us`, `3ASyncMaster` unaffected |

---

## 4. Symptom -> Root-Cause Triage Table

| Symptom | Signals to Inspect | Proven Root Causes & Fixes |
| :--- | :--- | :--- |
| **60fps drop / `PulseMax > 0.5ms` under load** | `test_trace_perf.py` + 3-core CPU burn | Worker/HTTP/video threads preempting Cores 2/3 -> enforce `{0,1,4,5}` affinity; check `OnlineSpatialAligner` retry rate if `alignLocked=false`. |
| **`StreamDispatch` wait `> 1ms`** | `/drq-stats` (`blocker_dep_name`, `wait_dep_us`) | Never wait on HW IPC (`3ASyncSlave`) or `ZoomSatAlign`; wait ONLY on pure-CPU `SceneAnalysis_Fence`. |
| **`3ASyncMaster` latency `> 0.3ms`** | `traceMask=0x0280` (`DRQ\|3A`) | Per-pixel mutex lock or struct copy inside YUV sampler -> acquire immutable `std::shared_ptr<const LutData>` ONCE per frame. |
| **Photo HDR preview flash** | T4 `StillStream AEB got[...]` + preview Y trace | Require `setAeLock(true)`, order `{-1.5,+1.5,0.0}`, `SetAebSuspended(250ms)`, preview hold `180ms`. |
| **CAM1 LSC corner overshoot / NV12≠JPG** | Native `1280x720` NV12 vs `2560x720` `dual.jpg` | Align `Calibrate`, `CorrectYuvSampleFast`, `ApplyNv12ToCopy`, and OpenCV `ApplyBgr` to BT.601 studio-range (16..235) (`version=2` LUT); use `uint16_t` for Q8 `[0..256]` LUTs; run `ResetWbTrims()` + 220ms settle BEFORE calibration. |
| **3A Sync ON pinkish/magenta vs OFF dark** | Native NV12 `.meta.txt` (`isp_digital_gain`, `awb_gains`) across `ALL/AE_ONLY/OFF` + `/zoom` `alignLocked` | Unaligned `3A=ALL` copies Wide `awb.B` onto Tele despite ~5% lens spectral offset -> ensure `OnlineSpatialAligner` locks so `SampleAlignedOverlapYuv` learns & persists `wb_trim_r/b`; in `3A=OFF`, apply `teleStandaloneEvComp` (`+0.50 EV`) against bright upper wall metering. |
| **SAT Zoom FOV/axis jump or sudden sharpness pop** | `scripts/test_zoom_sweep.py` (`stepMAD`, `LapStd`, `alignLocked`, `scale`) | Measure true Wide/Tele scale on native NV12 (`22%` crop -> `~7.75x` for 12mm); pan virtual optical center across `alpha: 0->1` to eliminate `alpha=1.0` `dx/dy` snap; apply decaying Tele pre-soften (`sigma: 1.1->0.0`) + mild Wide unsharp mask in transition zone. |
| **RSS / PSS creep after bursts** | `grep -E '^(Rss\|Pss\|Private_Dirty):' /proc/$(pgrep -f '/bin/camera_preview_app')/smaps_rollup` & `bash driver/scripts/tune_nvargus_mem.sh --check` | Replace `thread_local cv::Mat` with local `cv::Mat` + `malloc_trim(0)` after HDR/`CloseAll`; keep `SINGLE_WIDE` default (`satPowerSave=1`), `kNvBufRingSize=6`, `EGL_STREAM_MODE_MAILBOX`, Tele `enable_still_stream=false`; if `nvargus-daemon` retains >100MB `RssAnon`/`VmSwap` at idle (glibc multi-arena fragmentation), install reversible `sudo bash driver/scripts/tune_nvargus_mem.sh --install`. |
| **Camera switch stalls `/zoom` or drops frames** | `cam_load_test.py` & `test_rapid_zoom_switch.py` (`MasterCam_Frame`, `SlaveCam_Active`, `SensorPowerMode`) | Run power transitions off-thread in `CHI_PowerCtrl` with `StandbyReady_Fence`; never cancel `WARMUP_TELE` on `12x` or `WARMUP_WIDE` on `1x`; use monotonic logical `master_frame_seq_` on `MasterCam_Frame`. Note: a 1-frame `~10ms` `Uninterruptible Sleep` on `nvargus-daemon`'s `CaptureSchedule` during cold sensor `Open()` is Tegra VI/ISP kernel power-domain reconfiguration, not a UMD lock bug. |
| **HAL3 stalls (`>15ms`) from `ZoomSatAlign`** | `/drq-stats` (`stalls`, `Hal3ResultJoin maxWaitDepMs`) | Heavy low-frequency nodes (`>3ms`, e.g., 20ms ORB `ZoomSatAlignNode`) MUST run as `NodePriority::BACKGROUND` + `detached=true` side-branch writing sticky `kPropSpatialAlignment` to `PropertyBus`, never inside 60Hz `Hal3ResultJoin.wait_fences`. |

---

## 5. Repeatable Load Testing & CPU Instruction Flame Graphs (`encode-lessons-in-structure`)

All shared HTTP, Config-Guard, Perfetto, UMD log slicing, RSS/PSS, and `tegrastats` helpers live in `scripts/cam_debug_lib.py` (SSOT — do not duplicate).

1. **Full-Feature 3-Core Load Test & Baseline Diff**:
   ```bash
   python3 /home/aa/Camera/scripts/cam_load_test.py --stress-cores 3 --save-baseline /home/aa/Camera/logs/trace/load_baseline.json
   # After optimization, diff against baseline:
   python3 /home/aa/Camera/scripts/cam_load_test.py --stress-cores 3 --compare /home/aa/Camera/logs/trace/load_baseline.json
   ```
   Verifies `SINGLE_WIDE` boot/cooldown, `<30ms` non-blocking `/zoom`, 0 DRQ stalls, 60fps under 3-core burn, ZSL/HDR photo, NV12 video, and `<300MB` (target `<=200MB`) camera RAM.
2. **CPU Instruction-Count Flame Graph & Power Profiling**:
   ```bash
   python3 /home/aa/Camera/scripts/cam_flamegraph.py --target camera_preview_app --duration 5
   ```
   Samples hardware PMU `instructions:u` & `cycles:u` alongside `tegrastats` (`VDD_IN`/`VDD_CPU_GPU_CV` mW) to generate a standalone interactive SVG FlameGraph (`logs/trace/flame_*_instructions_*.svg`) + Top-15 IPC/instruction power table. *(Automatically prefers `/usr/lib/linux-tools*/perf` directly because Ubuntu's `/usr/bin/perf` wrapper fails on `5.15.199-tegra`; falls back to `tegrastats` + per-thread CPU if `perf` is absent.)*
3. **Periodic Log, Trace & Test-Capture Cleanup**:
   Keep only the latest 5 traces/flamegraphs/logs + `load_baseline.json`, and prune temporary `captures/video/*.nv12` after load tests:
   ```bash
   ls -t /home/aa/Camera/logs/umd/cam_umd_*.log | tail -n +6 | xargs -r rm -f
   ls -t /home/aa/Camera/logs/trace/*.{pftrace,json,svg} 2>/dev/null | grep -v load_baseline.json | tail -n +6 | xargs -r rm -f
   ```

---

## 6. Evidence-First Completion Report Template (`show-me-your-work`)

Every verified fix/optimization reports concrete Before -> After numbers:
- **Unit Tests**: `ctest` pass/fail + new regression test name.
- **Native `1280x720` IQ**: `verify_native_iq.py` matched-pixel `Y/Cb/Cr` or corner `R/G, B/G` Before vs After + Visual QA verdict (subagent text summary).
- **Live Trace SLA**: `CAM0/CAM1/UMD` FPS & delivery%, target slice `avg/p95/max`, `StreamDispatch` exec, `OVERALL SLA RESULT: PASS` (plus 3-core storm result if threading/perf changed).
- **Footprint**: `camera_preview_app` `avg_CPU%`, `RSS/PSS/Private_Dirty` from `smaps_rollup`.
- **Offline Bundle (when debugging)**: `bash scripts/cam_diag.sh grab-kmd && bash scripts/cam_diag.sh systrace 5 0x7FFE && bash scripts/cam_diag.sh dump`.
