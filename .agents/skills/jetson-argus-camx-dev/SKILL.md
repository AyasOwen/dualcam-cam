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
| **Tegra Block-Linear NV12 & SSH `DISPLAY`** | Never read `EGLStream::IImage::mapBuffer()` directly (striped green/gray corruption). Detile via VIC (`copyToNvBuffer`) into read-only Pitch-Linear `NvBufSurface` Ring (`kNvBufRingSize=5`, `kZslHistoryDepth=2`, `EGL_STREAM_MODE_MAILBOX`). Keep `unsetenv("DISPLAY")` in `main.cpp` so SSH X11 forwarding (`DISPLAY=localhost:10.0`) never breaks headless `FrameConsumer::create()` with `BadParameter`. |
| **`libjpeg.so.8` SIGBUS** | Keep `-Wl,--no-as-needed /usr/lib/aarch64-linux-gnu/libjpeg.so.8 -Wl,--as-needed` linked FIRST in `umd/cam_core/CMakeLists.txt` and before `opencv_imgcodecs` in `CMakeLists.txt`. |
| **6-Core Affinity & 4GB RAM** | Pin `CAM0 -> Core 2`, `CAM1 -> Core 3`; pin `CHI_ReqSubmit`, `CHI_ResultPipe`, `DRQ_Worker0..3`, `CHI_PowerCtrl`, `CHI_VideoRec`, `CHI_PhotoWorker`, `HTTP_MjpegSrv` to `{0,1,4,5}`. Default `SINGLE_WIDE` (`satPowerSave=1`), `CAM_ENABLE_GST_BACKEND=OFF`, `cv::setNumThreads(1)`, `mallopt(M_ARENA_MAX=1, M_TRIM/MMAP_THRESHOLD=64KB)`, and `driver/scripts/tune_nvargus_mem.sh` (`MALLOC_ARENA_MAX=1`, `64KB` mmap/trim + `CUDA_MODULE_LOADING=LAZY` to prevent eager `libnvscf.so` CUDA cubin preload, cutting `nvargus-daemon` by `~100-158 MB` -> `< 180 MB` single-cam / `<= 200 MB` dual peak). |
| **Argus Manual AWB & LAC1 AE** | Manual AWB MUST set `setAwbLock(false)` + `setWbGains()` + 3x3 CCM + upfront `AE_ANTIBANDING_MODE_50HZ`. Orin ISP LAC1 `setAeRegions()` requires `>= 320x288`, 16px aligned, 16px edge margins, and restoring `Open()`-saved defaults on reset. |
| **Zero-Flash Lazy StillStream AEB** | Keep `lazyStillStream=1` on Wide (creates `still_output_stream` on-demand inside `CaptureAebBurst` and RAII-tears down + `malloc_trim(0)` immediately after, saving `~35-55 MB` idle `nvargus-daemon` RAM; Tele `enable_still_stream=false`); set `setAeLock(true)` on AEB requests; shoot in `{-1.5, +1.5, 0.0}` order; suspend `ThreeASyncController` (250ms) & hold preview frame (180ms I2C flush). |
| **Cross-Lens 3A & 12mm LSC** | Use $A_{w2t}$ paired overlap YUV sampling (`SampleAlignedOverlapYuv`) in `AeSyncNode`/`AwbSyncNode` and preserve learned `wb_trim_r/b` (`wb_trim_learned_`) across temporary unlocks so CAM0/CAM1 lens spectral differences never turn Tele pink; apply `teleStandaloneEvComp` (`+0.50 EV`) in `3A=OFF` to prevent upper-wall underexposure. Match OpenCV `COLOR_YUV2BGR_NV12` **BT.601 studio-range (16..235)** (`1.164*(Y-16)+1.596*(Cr-128)`) across `Calibrate`, `CorrectYuvSampleFast`, `ApplyNv12ToCopy`, and `ApplyBgr` (`version=2` LUT with auto-migration from `version=1`); store Q8 `[0..256]` weights in `uint16_t`; acquire immutable `LutData` ONCE per frame. |
| **12mm `7.75x` SAT Align & Zoom** | 120° Wide vs 12mm M12 Tele true optical ratio is **`~7.75x`**. Run `ZoomSatAlignNode` as `BACKGROUND` detached side-branch (`max_concurrent_background=1`) writing sticky `kPropSpatialAlignment` (`22%` Wide crop, `scale <= 9.5f`, `ransacReprojThreshold=12.0`). **NEVER blend Tele before `z >= 1.02*s`** (eliminates missing-border blurry edge seam); pre-pan virtual optical center during Wide digital zoom (`0.58*s -> h_start`) and decay `rot_deg -> 0` across `alpha²` for zero camera-switch snap. |
| **ISP Fast Mode & HDR RSS** | Keep Orin hardware `DENOISE_MODE_FAST` (`ispDenoiseStrength=0.65`) + gentle `EDGE_ENHANCE_MODE_FAST` (`ispEdgeEnhanceStrength=0.20`, 0% CPU — avoid `0.50` sharpening high-gain noise); call `malloc_trim(0)` after `PhotoCaptureService::ExecuteJob` to reclaim ~50MB Mertens HDR heap immediately; cap FrameSync window `<= min(sync_window_ms*1000, half_period_us+3500)` (`<= 11.83ms` @ 60fps, absorbs anti-phase ±8.33ms + MIPI jitter without off-by-one pairing). |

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
   python3 /home/aa/Camera/scripts/test_zoom_sweep.py --save-strip /tmp/zoom_sweep_strip.jpg
   ```
5. **Self-Diff Audit Before Commit**: Check `git status --short` & `git diff --stat` — verify minimal scope, zero `/tmp` artifacts, zero leftover verbose/trace masks in `config/cam_override_settings.txt`, then commit with Conventional Commits.
