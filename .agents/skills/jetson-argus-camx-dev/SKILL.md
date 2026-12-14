---
name: jetson-argus-camx-dev
description: >-
  Use when onboarding to the /home/aa/Camera codebase, planning or modifying
  CamX/CHI modules (DualCameraService, 3A Sync, SceneAnalyzer, Glare, Photo ZSL/HDR,
  ColorShadingCorrector/LSC, SAT Zoom, FrameSync, DRQ/HAL3, future EIS/AI),
  debugging LibArgus or NvBufSurface zero-copy pipelines, profiling bottlenecks via
  tiered Trace/Log masks, or running native 1280x720 NV12 & Perfetto SLA verification
  on Jetson Orin Nano.
---

# Jetson Orin Nano CamX/CHI Development & Architecture Runbook

## 1. Mandatory Onboarding Reading Order (Before Planning or Editing)

When starting a coding task in `/home/aa/Camera`, read in this exact order before proposing edits:

1. **Standards & Hardware Baseline**: `docs/CODING_STANDARDS.md` and `ENV.md` (layer rules, `CamResult`, `LogMask`, Orin Nano 4GB + dual-IMX219 topology).
2. **Core Contracts**: `common/include/cam_result.h`, `common/include/cam_logmask.h`, `umd/cam_core/include/cam_core/domain/camera_types.hpp`, `umd/cam_core/include/cam_core/ports/camera_ports.hpp`.
3. **Pipeline & Concurrency Spine**: `umd/cam_core/include/cam_core/drq.hpp`, `umd/cam_core/include/cam_core/pipeline.hpp`, `driver/sync/include/cam_kmd_sync/frame_sync_engine.hpp`, `umd/cam_chi/include/cam_chi/dual_camera_service.hpp`.
4. **Target Subsystem & References Only**: Open only the target module plus [references/architecture-map.md](./references/architecture-map.md) (file map & HTTP API) or [references/trace-log-debug-workflow.md](./references/trace-log-debug-workflow.md) (tiered Trace/Log debugging & bottleneck triage).

## 2. Change Playbooks (How to Modify Safely)

### A. Adding or Modifying a CHI Algorithm / DRQ Node
1. **Reserve Masks First**: Add one-hot bits in `common/include/cam_logmask.h` (`UMD_LOG_*`, `TRACE_MASK_*`, `UmdLogGroupName`, `TraceGroupName`), add hot-reload switches in `config/cam_override_settings.txt` & `txt_config_provider.cpp`, and instrument hot paths with `CAM_TRACE_SCOPE`, `CAM_TRACE_COUNTER`, and L2 `UMD_LOG_VERBOSE`.
2. **Implement Inside `umd/cam_chi/`**: Put headers in `umd/cam_chi/include/cam_chi/` and sources in `umd/cam_chi/src/`, register in `umd/cam_chi/CMakeLists.txt`. Never `#include` OS, socket, Argus, GStreamer, or sysfs headers in `cam_chi/`.
3. **Preserve DRQ DAG Fence Isolation**: `StreamDispatch` waits ONLY on pure-CPU `SceneAnalysis_Fence` (immutable `glare_rois`/`light_rois` attached before signaling). Defer all Argus HW IPC (Highlight-AE EV, Slave 3A `repeat()`) to parallel `3ASyncSlave` so `StreamDispatch` stays `< 1 ms` and `ProcessRequest` stays `< 0.1 ms`.
4. **Zero-Cost Skip & Lock-Free Hot Loops**: Return `CAM_RESULT_SCENE_NOT_MATCHED` when inactive/unmatched; never lock a mutex or copy multi-KB structs per pixel (acquire immutable `std::shared_ptr<const T>` once per frame; prefer fixed-point Q8 LUTs / ARM NEON SIMD on full-frame ops).

### B. Modifying Capture / Hardware Adapters (`umd/cam_core/`)
1. Define or extend pure-virtual methods in `umd/cam_core/include/cam_core/ports/camera_ports.hpp` first.
2. Implement hardware logic in `umd/cam_core/src/` (e.g., `libargus_source.cpp`), keeping zero-copy read-only `FrameBuffer` pointers (`YPlane()`, `UvPlane()`, `dmabuf_fd`) intact.
3. Inject concrete adapters only in `apps/preview_app/src/main.cpp` (Composition Root).

### C. Adding HTTP Debug Endpoints or Runtime Switches (`apps/preview_app/`)
1. Expose control/status methods on `DualCameraService` (`umd/cam_chi/`).
2. Keep `apps/preview_app/src/http_mjpeg_server.cpp` strictly a thin HTTP/UI shell; never place algorithms in `apps/` and never inflate HTTP MJPEG preview beyond `640x360` Q72.

### D. Modifying Kernel Driver or DTBO (`driver/`)
1. Keep `driver/src/nv_imx219.c` minimal and stable; put tunable sync/control logic in `driver/sync/` (`libcam_kmd_sync.so`).
2. Route system-level installs through `driver/scripts/install.sh` / `uninstall.sh` with `--check` and `--dry-run`. Never run `sudo reboot` without user confirmation.

## 3. Critical Jetson Orin Nano, LibArgus & CamX Gotchas (Do Not Regress)

1. **Tegra Block-Linear Trap (Never Read `EGLStream::IImage::mapBuffer` Directly)**
   - Detile via VIC (`copyToNvBuffer`) into the persistently mapped Pitch-Linear `NvBufSurface` Ring Pool (`kNvBufRingSize=9`, `kZslHistoryDepth=3`). Never mutate read-only DMA-BUF ring buffers in place.

2. **`libjpeg.so.8` vs `libnvjpeg.so` `SIGBUS`/`SIGSEGV` Collision**
   - Keep `-Wl,--no-as-needed /usr/lib/aarch64-linux-gnu/libjpeg.so.8 -Wl,--as-needed` linked FIRST in `umd/cam_core/CMakeLists.txt` (and before `opencv_imgcodecs` in `CMakeLists.txt` tests).

3. **4 GB Memory Hygiene, Service Boundary & 6-Core Affinity Isolation**
   - Keep `/home/aa/Camera` 100% self-contained (never couple to co-resident VINS-Fast/YOLO apps) while reserving maximal RAM/CPU headroom.
   - Keep `opencv_videoio` stripped, `mallopt(M_ARENA_MAX=2, M_TRIM_THRESHOLD=128KB, M_MMAP_THRESHOLD=128KB)`, `cv::setNumThreads(1)`, and `OnlineSpatialAligner` idle rate at `0.5Hz` when locked.
   - Shield sensor cores: `CAM0 -> Core 2`, `CAM1 -> Core 3`; pin `DRQ_Worker0..3`, `CHI_VideoRec`, `CHI_PhotoWorker`, and `HTTP_MjpegSrv` strictly to `{0, 1, 4, 5}` (prevents 60fps `PulseMax` stalls under 3-core external CPU storms).

4. **LibArgus Manual AWB, LAC1 Tap-to-AE & Dual-Stream AEB Rules**
   - Manual AWB MUST pair `AWB_MODE_MANUAL` with `setAwbLock(false)`, `setWbGains()`, and 3x3 CCM sync; set `AE_ANTIBANDING_MODE_50HZ` upfront.
   - Orin ISP LAC1 `setAeRegions()` requires `>= 320x288`, 16px alignment, 16px edge margins, and restoring `Open()`-saved default regions on reset. Route dual-cam taps via `cam=wide|tele` (projecting Tele -> Wide via $A_{w2t}^{-1}$ when `3A Sync ON`).
   - Zero-flash AEB HDR: pre-create dedicated `StillStream` in `Open()`, set `setAeLock(true)` on AEB requests, shoot in `{-1.5, +1.5, 0.0}` order (restores 0EV registers on last frame), suspend `ThreeASyncController` (250ms) & hold preview frame (180ms I2C flush).

5. **Cross-Lens 3A Sync, Glare Protection & 12mm CRA/LSC Calibration**
   - `ThreeASyncController` samples geometrically paired overlap pixels via $A_{w2t}$ to eliminate Wide 120° vs Tele 77°/12mm FOV-content brightness/tint bias. When unaligned with active Tele LSC, clamp `wbTrim` to `[0.95, 1.05]`; always call `ResetWbTrims()` + 220ms I2C settle BEFORE capturing LSC calibration frames.
   - Direct light sources (ceiling lamps, desk lamps, sun) use `EV_100`-adaptive exposure-relative checks (`rel_ceiling_min`/`rel_ring1_min`), strict mutual exclusion with glare ROIs, and zero pixel mutation.
   - Stock `RBP194` ISP LSC over-boosts edges (+42–54% R) on low-CRA 12mm M12 lenses. When calibrating/applying NV12 color math alongside OpenCV `COLOR_YUV2BGR_NV12`, use matching **BT.601 studio-range (16..235)** coefficients (`1.164*(Y-16)+1.596*(Cr-128)`) — mixing full-range `1.402` vs studio-range `1.596` introduces ~4–5% systematic color error! Also store Q8 LUT weights `0..256` in `uint16_t` (never `uint8_t`, which wraps `256 -> 0`).

6. **Hardware ISP Modes & 60fps FrameSync Cap**
   - Keep `DENOISE_MODE_FAST` / `EDGE_ENHANCE_MODE_FAST` (0% CPU/GPU); cap FrameSync window to `min(sync_window_ms * 1000, half_period_us + 500)` (`<= 8.83ms` at 60fps).

## 4. Standard Build, Trace/Log Localization & Native-IQ Verification Workflow

See [references/trace-log-debug-workflow.md](./references/trace-log-debug-workflow.md) for the complete tiered mask matrix, bottleneck triage commands, and log/trace anomaly signatures.

### Step 1: Build & Unit Tests (Sandboxed)
```bash
cmake --build /home/aa/Camera/build
ctest --test-dir /home/aa/Camera/build --output-on-failure
```

### Step 2: Live Preview Daemon (Host Socket / Port — Unsandboxed)
Stop any existing `camera_preview_app` before restarting as a daemon:
```bash
/home/aa/Camera/build/bin/camera_preview_app --port 8080 --fps 60 --backend argus
```

### Step 3: Trace & Log Bottleneck / Bug Localization (Unsandboxed)
- **Baseline 5s Perfetto SLA**:
  ```bash
  python3 /home/aa/Camera/scripts/test_trace_perf.py --capture 5
  ```
- **Tiered Orthogonal Log + Trace Verification (NEVER turn all verbose/trace bits on at once!)**:
  ```bash
  python3 /home/aa/Camera/scripts/cam_tiered_verify.py --tier all --duration 4
  ```
- **Targeted Hot-Path Profiling**: Enable ONLY the specific subsystem's `traceMask` + `umdVerboseMask` for 4s while exercising its HTTP workload, parse exact slice `avg/p95/max` & `[ERR]`/stalls, then **always restore `config/cam_override_settings.txt` + `/reload-config`**.
- **Reboot Trace Permission Check**: If `/sys/kernel/tracing/trace_marker` is not writable after reboot (`cam_diag.sh` falls back to slower JSON file tracing adding ~0.5–1ms to `CHI::ProcessResult`), notify the user to run `sudo /home/aa/Camera/scripts/setup_perfetto.sh`.

### Step 4: Native-Resolution `1280x720` NV12 IQ & Visual Verification (Mandatory)
**NEVER evaluate IQ, 3A brightness, alignment, glare, or LSC on the downscaled `640x360` HTTP `/snapshot` preview!** Always test on native uncompressed captures:
```bash
python3 /home/aa/Camera/scripts/verify_native_iq.py --check-photo --save-qa /tmp/native_dual_qa.jpg
```
- Evaluates raw `1280x720` NV12 (`/capture-yuv` -> `captures/snapshot/snap_*_cam{0,1}_*.nv12`), native `2560x720` Q95 `snap_*_dual.jpg` (no HUD), and native `1280x720` `captures/photo/*.jpg`.
- For visual QA in sessions >150k tokens (or multi-image A/B checks), delegate image reading to a read-only `research` subagent returning text-only findings.

### Step 5: Offline Diagnostic Bundle
```bash
bash /home/aa/Camera/scripts/cam_diag.sh grab-kmd
bash /home/aa/Camera/scripts/cam_diag.sh systrace 5 0x7FFE
bash /home/aa/Camera/scripts/cam_diag.sh dump
```
