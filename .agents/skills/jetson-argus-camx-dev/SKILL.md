---
name: jetson-argus-camx-dev
description: >-
  Use when onboarding to the /home/aa/Camera codebase, planning or modifying
  CamX/CHI modules (DualCameraService, 3A Sync, SAT Zoom, FrameSync, DRQ/HAL3,
  future EIS/AI), debugging LibArgus or NvBufSurface zero-copy pipelines, or
  running Perfetto tracebox SLA and visual snapshot verification on Jetson Orin Nano.
---

# Jetson Orin Nano CamX/CHI Development & Architecture Runbook

## 1. Mandatory Onboarding Reading Order (Before Planning or Editing)

When starting a coding task in `/home/aa/Camera`, read in this exact order before proposing edits:

1. **Standards & Hardware Baseline**: `docs/CODING_STANDARDS.md` and `ENV.md` (layer rules, `CamResult`, `LogMask`, Orin Nano 4GB + dual-IMX219 topology).
2. **Core Contracts**: `common/include/cam_result.h`, `common/include/cam_logmask.h`, `umd/cam_core/include/cam_core/domain/camera_types.hpp`, `umd/cam_core/include/cam_core/ports/camera_ports.hpp`.
3. **Pipeline & Concurrency Spine**: `umd/cam_core/include/cam_core/drq.hpp`, `umd/cam_core/include/cam_core/pipeline.hpp`, `driver/sync/include/cam_kmd_sync/frame_sync_engine.hpp`, `umd/cam_chi/include/cam_chi/dual_camera_service.hpp`.
4. **Target Subsystem Only**: Open only the specific module you are changing (see [references/architecture-map.md](./references/architecture-map.md) for the complete file map, runtime dataflow, and HTTP API table).

## 2. Change Playbooks (How to Modify Safely)

### A. Adding a New CHI Algorithm / DRQ Node (e.g., Phase 3 EIS or Phase 4 AI)
1. **Reserve Masks First**: Add one-hot bits in `common/include/cam_logmask.h` (`UMD_LOG_*`, `TRACE_MASK_*`, `UmdLogGroupName`, `TraceGroupName`) and document them in `config/cam_override_settings.txt` and `docs/CODING_STANDARDS.md`.
2. **Implement Inside `umd/cam_chi/`**: Put headers in `umd/cam_chi/include/cam_chi/` and sources in `umd/cam_chi/src/`, register in `umd/cam_chi/CMakeLists.txt`. Never `#include` OS, socket, Argus, GStreamer, or sysfs headers in `cam_chi/`.
3. **Wire Into Async DRQ DAG**: Submit work from `DualCameraService` via `DeferredRequestQueue` (`drq_`) with explicit fence/dependency tracking and `CAM_TRACE_SCOPE` markers so heavy nodes run in parallel and never block `StreamDispatch` (`< 1 ms`) or `ProcessRequest` (`< 0.1 ms`).
4. **Add Unit Tests & Dual-Verify**: Extend `tests/test_camera_core.cpp`, run `ctest`, then verify live Perfetto SLA (`test_trace_perf.py`) and visual `/snapshot`.

### B. Modifying Capture / Hardware Adapters (`umd/cam_core/`)
1. Define or extend pure-virtual methods in `umd/cam_core/include/cam_core/ports/camera_ports.hpp` first.
2. Implement hardware logic in `umd/cam_core/src/` (e.g., `libargus_source.cpp`), keeping zero-copy `FrameBuffer` pointers (`YPlane()`, `UvPlane()`, `dmabuf_fd`) intact.
3. Inject concrete adapters only in `apps/preview_app/src/main.cpp` (Composition Root).

### C. Adding HTTP Debug Endpoints or Runtime Switches (`apps/preview_app/`)
1. Expose control/status methods on `DualCameraService` (`umd/cam_chi/`).
2. Add lightweight HTTP routing in `apps/preview_app/src/http_mjpeg_server.cpp` only; never place algorithms in `apps/` and never increase MJPEG preview resolution above `640x360`.

### D. Modifying Kernel Driver or DTBO (`driver/`)
1. Keep `driver/src/nv_imx219.c` minimal and stable; put tunable sync/control logic in `driver/sync/` (`libcam_kmd_sync.so`) instead.
2. Route all system-level installs through `driver/scripts/install.sh` / `uninstall.sh`, validating with `--check` and `--dry-run`. Never run `sudo reboot` without user confirmation.

## 3. Critical Jetson Orin Nano & LibArgus Gotchas (Do Not Regress)

1. **Tegra Block-Linear Trap (Never Read `EGLStream::IImage::mapBuffer` Directly)**
   - `EGLStream::IImage::mapBuffer(0/1)` exposes Tegra 16Bx2 Block-Linear tiled memory, causing severe green/gray striped corruption if read as linear NV12.
   - Always detile via VIC (`copyToNvBuffer`) into a persistently mapped **Pitch-Linear `NvBufSurface` Ring Pool** (8 slots in `LibArgusSource`), exposing `ext_y_ptr`, `ext_uv_ptr`, and `dmabuf_fd` with `memcpy = 0.00ms`.

2. **`libjpeg.so.8` vs `libnvjpeg.so` `SIGBUS`/`SIGSEGV` Collision**
   - `libnvargus_socketclient.so` pulls unversioned `libnvjpeg.so` ahead of OpenCV's `libjpeg.so.8@LIBJPEG_8.0`, crashing `/snapshot` JPEG encoding.
   - Keep `-Wl,--no-as-needed /usr/lib/aarch64-linux-gnu/libjpeg.so.8 -Wl,--as-needed` linked FIRST in `umd/cam_core/CMakeLists.txt`.

3. **LibArgus Manual AWB & 3A Sync Rules**
   - Setting `setAwbLock(true)` while in `AWB_MODE_MANUAL` causes Argus to silently ignore `setWbGains()`.
   - Always pair `AWB_MODE_MANUAL` with `setAwbLock(false)`, `setWbGains()`, and `setColorCorrectionMatrix()` (3x3 CCM sync).
   - Set `AE_ANTIBANDING_MODE_50HZ` upfront during session creation to avoid warm-up exposure step jumps (`16.67ms -> 10.00ms`).
   - Only trigger slave 3A IPC when clamped targets actually change (prevents `repeat()` IPC spam).

4. **Hardware ISP Modes on 4 GB Dual-60fps**
   - Use `DENOISE_MODE_FAST` (strength `0.25`) and `EDGE_ENHANCE_MODE_FAST` (`0.50`) — 0% CPU/GPU and 0 MB extra RAM.
   - Avoid `HIGH_QUALITY` denoise/edge-enhance at dual 60fps.

5. **60fps FrameSync Window Cap**
   - Cap sync match window to `min(sync_window_ms * 1000, half_period_us + 500)` (`<= 8.83ms` at 60fps) to prevent locking onto an off-by-one neighbor frame.

6. **4 GB Orin Nano Resource & Threading Defaults**
   - Usable RAM is ~`3,589 MB`; Orin Nano has **NO hardware NVENC** (NVDEC only).
   - Keep KMD capture thread pinning (`CAM0 -> Core 2`, `CAM1 -> Core 3`) and `cv::setNumThreads(2)` to avoid OpenCV thread-pool jitter on 60fps threads.

## 4. Standard Build, Test & Dual-Verification Workflow

### Step 1: Build & Unit Tests (Sandboxed)
```bash
cmake --build /home/aa/Camera/build
ctest --test-dir /home/aa/Camera/build --output-on-failure
```

### Step 2: Live Preview Daemon (Host Socket / Port — Unsandboxed)
Stop any existing `camera_preview_app` before restarting as a daemon (keep it running when finishing live-test turns):
```bash
/home/aa/Camera/build/bin/camera_preview_app --port 8080 --fps 60 --backend argus
```
Key health & inspection endpoints (full table in [references/architecture-map.md](./references/architecture-map.md)):
- `GET http://127.0.0.1:8080/stats` — FPS, `deltaMs`, `syncLocked`, drops, mode, buffer pool & JPEG cache hits
- `GET http://127.0.0.1:8080/3a-sync` — Master/Slave exposure, gain, WB gains, `yDelta`/`cbDelta`/`crDelta`
- `GET http://127.0.0.1:8080/drq-stats` — per-node `wait_dep_us`, `exec_us`, `blocker_dep_name`
- `GET http://127.0.0.1:8080/zoom` — SAT zoom state, alignment transform, `recalCount`
- `GET http://127.0.0.1:8080/reload-config` — hot-reload `config/cam_override_settings.txt`

### Step 3: Quantitative Perfetto SLA Check (Unsandboxed)
```bash
python3 /home/aa/Camera/scripts/test_trace_perf.py --capture 5
```
This auto-selects `scripts/cam_diag.sh systrace 5 0x07FE` (official `tools/tracebox` + `config/perfetto_camera.pbtx` -> `.pftrace`) when `/sys/kernel/tracing/trace_marker` is writable, falling back to `cam_diag.sh trace` (`.json`). Verify:
- `CAM0` / `CAM1` / `UMD_FrameOut` ~ `60.0 FPS` (`>= 99%` match rate)
- `Sync_Delta_us` p95 `< 2 ms`
- `StreamDispatch` exec `< 1 ms` (never blocked by `ZoomSatAlign` or other heavy parallel DRQ nodes)
- `OVERALL SLA RESULT: PASS`

If `/sys/kernel/tracing/trace_marker` is not writable after a fresh board reboot, ask the user before running any `sudo` setup (`scripts/setup_perfetto.sh` or `chown`).

### Step 4: Visual Snapshot Verification (Mandatory After Any Image/ISP/3A/Render Change)
Fetch `/snapshot` (and `/snapshot/zoom` when testing SAT zoom) and visually inspect for:
- No block-linear stripes, green tints, or stride misalignment
- Matched left/right exposure and white balance (no yellow/blue cast)
- Clean sharpness and no fusion ghosting/flicker after mode transitions

### Step 5: Offline Diagnostic Bundle (When Debugging)
```bash
bash /home/aa/Camera/scripts/cam_diag.sh grab-kmd
bash /home/aa/Camera/scripts/cam_diag.sh systrace 5 0x07FE
bash /home/aa/Camera/scripts/cam_diag.sh dump
bash /home/aa/Camera/scripts/cam_diag.sh status
```
