---
name: jetson-argus-camx-dev
description: >-
  Use when onboarding to /home/aa/Camera, planning or modifying CamX/CHI modules
  (DualCameraService, 3A Sync, SceneAnalyzer, Glare, Photo ZSL/HDR,
  ColorShadingCorrector/LSC, SAT Zoom, FrameSync, DRQ/HAL3, future EIS/AI),
  debugging LibArgus or NvBufSurface zero-copy pipelines, profiling bottlenecks via
  tiered Trace/Log masks, or running native 1280x720 NV12 & Perfetto SLA verification
  on Jetson Orin Nano.
---

# Jetson Orin Nano CamX/CHI Engineering Runbook

## 1. Onboarding Reading Order (`go-deep-before-coding`)

Read only in this order before planning or editing:
1. **Contracts**: `docs/CODING_STANDARDS.md`, `ENV.md`, `common/include/{cam_result.h,cam_logmask.h}`, `umd/cam_core/include/cam_core/{domain/camera_types.hpp,ports/camera_ports.hpp}`.
2. **Spine**: `umd/cam_core/include/cam_core/{cam_node.hpp,drq.hpp,pipeline.hpp}`, `driver/sync/include/cam_kmd_sync/frame_sync_engine.hpp`, `umd/cam_chi/include/cam_chi/{chi_nodes.hpp,dual_camera_service.hpp}`.
3. **Target Module + References**: Jump directly via [references/architecture-map.md](./references/architecture-map.md) (files & HTTP API) and [references/trace-log-debug-workflow.md](./references/trace-log-debug-workflow.md) (masks, triage, evidence template).

## 2. Task-Routed Playbooks (Select by Request Type)

### Playbook A: Bug / IQ / Color / Flicker Fix
1. **`attack-the-premise`**: Run an isolating A/B probe on live hardware first (`3A Sync ON/OFF`, `LSC ON/OFF`, `black=0&sat=1.0`, `glare=auto|off`) using native `1280x720` NV12 (`/capture-yuv`) + targeted Trace/Log tier.
2. **`fix-root-causes`**: Trace the broken invariant to its owning layer (ISP/Argus vs CHI vs Composer); fix at the source without magic clamps.
3. **`encode-lessons-in-structure`**: Add a regression test in `tests/test_camera_core.cpp` (or assertion in `verify_native_iq.py` / `cam_tiered_verify.py`).
4. **Prove & Audit**: Run `ctest`, native `1280x720` A/B + Visual QA, 5s Perfetto SLA, Self-Diff Audit, atomic commit.

### Playbook B: Performance / Memory Optimization
1. **Measure Baseline**: Follow the 5-phase closed-loop workflow in [references/trace-log-debug-workflow.md](./references/trace-log-debug-workflow.md) (`sudo cam_load_test.py --stress-cores 3` for `TotRSS`/`TotPSS` + `cam_flamegraph.py` for PMU `instructions`/`cycles`). For any `.pftrace`/`.json` deep dive (drops, tail gaps, `Runnable`/`D-state`, Core 2/3 affinity), **invoke the `cam-trace-analysis` skill**.
2. **`subtract-before-you-add`**: Remove per-pixel locks/copies, hot-loop divisions, unused linked libraries, or `thread_local` full-frame buffers before introducing SIMD/caching.
3. **Verify Under Load**: Re-run `cam_load_test.py --compare` + `cam_trace_analyzer.py --compare`; confirm `0/0/0` drops, `CAM0/CAM1/UMD ≈ 60.0 FPS`, `PulseMax < 0.5ms`, `StreamDispatch < 1ms`, and lower `TotRSS`/`TotPSS`/CPU.

### Playbook C: New CHI Feature / DRQ Node
1. **Budget & Masks First**: Evaluate RAM/CPU/GPU headroom upfront; reserve one-hot `UMD_LOG_*` + `TRACE_MASK_*` in `common/include/cam_logmask.h` and hot-reload keys in `config/cam_override_settings.txt` & `txt_config_provider.cpp`.
2. **Ports -> CHI -> Thin App**: Extend `cam_core/ports/` if hardware I/O is needed -> implement pure logic in `umd/cam_chi/` (zero OS/Argus/socket includes, `CAM_RESULT_SCENE_NOT_MATCHED` skip, `CAM_TRACE_SCOPE` + `UMD_LOG_VERBOSE`) -> wire thin HTTP route in `apps/preview_app/`.
3. **Verify**: `ctest` -> `cam_tiered_verify.py` -> `verify_native_iq.py` -> `test_trace_perf.py --capture 5` -> Self-Diff Audit -> atomic commit.

### Playbook D: Refactor / Cleanup
1. **`subtract-before-you-add`**: Delete dead adapters, duplicate logic, and unnecessary wrappers with zero behavior drift.
2. **Verify**: `ctest` + 5s Perfetto SLA + `git diff --stat` audit + atomic commit.

### Subagent Collaboration Contract
- Delegate **>150k-token or multi-image Visual QA** to a read-only `research` subagent returning structured **text-only** findings (protects main prompt cache).
- Run parallel read-only subagents for broad codebase surveys; never run two writers editing the same `.so` target concurrently.

## 3. Critical Hardware & Algorithm Traps (Do Not Regress)

| Trap | Mandatory Invariant |
| :--- | :--- |
| **Tegra Block-Linear NV12, Ring & SSH `DISPLAY`** | Never read `EGLStream::IImage::mapBuffer()` directly (striped green/gray corruption). Detile via VIC (`copyToNvBuffer`) into read-only Pitch-Linear `NvBufSurface` Ring (**`kNvBufRingSize=6`**, `kZslHistoryDepth=2`, `video_queue_=2`, `EGL_STREAM_MODE_MAILBOX`) so `ZSL(2)+VideoQ(2)+VideoWriter(1)+in-flight(1)=6<=6` avoids per-frame `NvBufSurfaceCreate/Destroy` thrashing under 165 MB/s dual NV12 recording. Keep `unsetenv("DISPLAY")` in `main.cpp` so SSH X11 forwarding never breaks headless `FrameConsumer::create()`. |
| **`libjpeg.so.8` SIGBUS** | Keep `-Wl,--no-as-needed /usr/lib/aarch64-linux-gnu/libjpeg.so.8 -Wl,--as-needed` linked FIRST in `umd/cam_core/CMakeLists.txt` and before `opencv_imgcodecs` in `CMakeLists.txt`. |
| **6-Core Affinity, Scheduling & 4GB RAM** | Pin `CAM0 -> Core 2`, `CAM1 -> Core 3` (opportunistic `nice -5`); pin workers/HTTP/video to `{0,1,4,5}` with `CHI_VideoRec` on **`SCHED_BATCH`** (no root, prevents 5-core disk-write preemption of `CHI_ResultPipe`). Keep `SINGLE_WIDE` default (`satPowerSave=1`), `CAM_ENABLE_GST_BACKEND=OFF`, `cv::setNumThreads(1)`, `mallopt(M_ARENA_MAX=1, 64KB)`, and `driver/scripts/tune_nvargus_mem.sh` (`CUDA_MODULE_LOADING=LAZY` -> `< 180 MB` single-cam / `<= 205 MB` dual peak). Always run `cam_load_test.py` with **`sudo python3`** (`smaps_rollup`; non-root falls back to `+90~140 MB` inflated `VmRSS`). |
| **Argus Manual AE/AWB & LAC1 AE** | Manual AE MUST set **`AE_ANTIBANDING_MODE_OFF`** (restoring `50HZ` on unlock) or Argus snaps manual exposure back to 10ms (`-19.5Y` bright-tap drop). Manual AWB MUST set `setAwbLock(false)` + `setWbGains()` + 3x3 CCM. Orin ISP LAC1 `setAeRegions()` requires `>= 320x288`, 16px aligned, 16px margins, and restoring `Open()` defaults on reset. |
| **Zero-Flash Lazy StillStream AEB** | Keep `lazyStillStream=1` on Wide (on-demand inside `CaptureAebBurst`, RAII teardown + `malloc_trim(0)`, saving `~35-55 MB` idle RAM; Tele `enable_still_stream=false`); set `setAeLock(true)` on AEB requests, shoot `{-1.5, +1.5, 0.0}`, suspend `ThreeASyncController` (250ms) & hold preview (180ms). |
| **Cross-Lens 3A, PLL Sync & LSC** | Use $A_{w2t}$ paired overlap sampling (`SampleAlignedOverlapYuv`); `SetMode(OFF)` MUST preserve learned physical optical ratios (`sens_ratio_`, `wb_trim_r/b_`) and re-lock via slew-rate damping from live `tm` (2 steps vs 25× `repeat()` storm). `FrameSyncEngine` uses strict `8.83ms` acquisition in `in_grace` and **PLL relative-phase tracking** when locked (`\|delta - last_dt\| <= half_period && \|delta\| < period - 1.5ms`) to absorb 1-frame VI/Argus jitter without false drops while still catching true 1-frame slips. Keep BT.601 studio-range (16..235) `version=2` LSC LUT (`uint16_t` Q8, acquire immutable `LutData` once/frame). |
| **Lens-Agnostic SAT Fusion, TNR & Shadow-Toe** | Keep SAT lens-agnostic (current 3.6mm Tele `~2.45x`, `1x–8x`, optional `stereoCalibPath` YAML with ORB fallback); run `ZoomSatAlignNode` as `BACKGROUND` detached side-branch (`max_concurrent_background=1`). Pre-handoff Center Fusion MUST use **Sobel+color dilated parallax hard-rejection + high-pass detail injection** (pins base tone to Wide, zero foreground ghosting). Track independent Wide/Tele `p05` in Shadow-Toe LUT (never double-stack Tele LSC `blackFloor`), decay pure-Tele color bridge exponentially, and run `ApplyMotionAdaptiveTnrStep` on digital-zoom output. |
| **Zero-RAM HW HQ Denoise & HDR RSS** | Keep `ispDenoiseMode=auto` (**`DENOISE_MODE_HIGH_QUALITY`**, verified **0 MB** extra RAM on Orin Nano 4GB) + gentle `ispEdgeEnhanceStrength=0.20` (0% CPU); call `malloc_trim(0)` after `PhotoCaptureService::ExecuteJob` to reclaim ~50 MB Mertens HDR heap immediately. |

## 4. Verification & Self-Diff Gates

1. **Build & Unit Tests (Sandboxed)**:
   ```bash
   cmake --build /home/aa/Camera/build && ctest --test-dir /home/aa/Camera/build --output-on-failure
   ```
2. **Restart Live Daemon (Unsandboxed)** — kill previous instance first, keep running when done:
   ```bash
   /home/aa/Camera/build/bin/camera_preview_app --port 8080 --fps 60 --backend argus
   ```
3. **Trace, Load & FlameGraph Verification (Unsandboxed)** — invoke skill `cam-trace-analysis` for any `.pftrace`/`.json` root-cause triage; full workflow in [references/trace-log-debug-workflow.md](./references/trace-log-debug-workflow.md):
   ```bash
   python3 /home/aa/Camera/scripts/test_trace_perf.py --capture 5
   python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --latest --anomalies 5
   sudo python3 /home/aa/Camera/scripts/cam_load_test.py --stress-cores 3 --compare /home/aa/Camera/logs/trace/load_baseline.json
   python3 /home/aa/Camera/scripts/cam_flamegraph.py --target camera_preview_app --duration 5
   sudo python3 /home/aa/Camera/scripts/test_rapid_zoom_switch.py --cycles 3 --trace-mask 0x05D4
   ```
   *(If `/sys/kernel/tracing/trace_marker` lost write permissions after reboot, run `sudo /home/aa/Camera/scripts/setup_perfetto.sh`; periodically prune old `logs/{umd,trace}/` & test `captures/video/`.)*
4. **Native `1280x720` NV12 IQ, Zoom Sweep & Visual QA (Unsandboxed)** — NEVER judge IQ on `640x360` HTTP `/snapshot`:
   ```bash
   python3 /home/aa/Camera/scripts/verify_native_iq.py --check-photo --save-qa /tmp/native_dual_qa.jpg
   python3 /home/aa/Camera/scripts/verify_zoom_continuity.py
   python3 /home/aa/Camera/scripts/test_zoom_sweep.py --save-strip /tmp/zoom_sweep_strip.jpg
   ```
5. **Self-Diff Audit Before Commit**: Check `git status --short` & `git diff --stat` — verify minimal scope, zero `/tmp` artifacts, zero leftover verbose/trace masks in `config/cam_override_settings.txt`, then commit with Conventional Commits.
