# Camera Project Rules (Jetson Orin Nano Dual-IMX219 CamX/CHI)

Authoritative coding standards live in `docs/CODING_STANDARDS.md`. Follow these hard guardrails on every change in `/home/aa/Camera`. For onboarding reading order, modification playbooks, hardware gotchas, and verification commands, activate the workspace skill `jetson-argus-camx-dev`.

## 1. Workspace & Safety Boundaries
- Only create, edit, or delete files inside `/home/aa/Camera` (never touch other repositories under `~/`).
- Never run `sudo reboot` without explicit user confirmation.
- System-level driver/DTBO installs must stay inside `driver/scripts/install.sh` / `uninstall.sh` with `.orig.bak` backups, `--check`, and `--dry-run`.

## 2. Hexagonal `.so` & CamX/CHI Architecture
- Layering and build split:
  - `driver/` (Make / Kbuild): minimal stable kernel module (`nv_imx219.ko`) + DTBO only. Never put rapidly iterated sync/algorithm logic in `.ko`.
  - `driver/sync/` (CMake + Ninja): KMD-domain user-space `.so` (`libcam_kmd_sync.so`) for `FrameSyncEngine` and sensor power/warm-up gating.
  - `umd/cam_core/` (CMake + Ninja): CamX core `.so` (`libcam_core.so`) — domain models, pure-virtual `ports/`, and adapters (`LibArgusSource`, `GstAppsinkSource`, `DeferredRequestQueue`, `CamFence`, `BufferQueue`, `CamPipeline`).
  - `umd/cam_chi/` (CMake + Ninja): CHI policy/algorithm `.so` (`libcam_chi.so`) — `DualCameraService`, `ThreeASyncController`, `ZoomSatController`, `OnlineSpatialAligner`, future EIS/RSC and AI nodes.
  - `apps/` (CMake + Ninja): thin executable linking `.so` only; no core camera algorithms.
- Strict inward dependency: `umd/cam_core/domain/` and `umd/cam_chi/` must NEVER `#include` OS, socket, GStreamer, Argus, or sysfs headers.
- Return `CamResult` (`common/include/cam_result.h`) from all non-trivial functions; use `CAM_RESULT_E_DEGRADED`, `CAM_RESULT_SCENE_NOT_MATCHED`, and `CAM_RESULT_E_BUSY` for graceful degradation, scene gating, and backpressure.

## 3. Non-Blocking CamX Pipeline, Zero-Copy & Mode Switching
- KMD capture threads run free-running at sensor cadence (e.g., 60fps / 16.67ms) and MUST NOT block on upper-layer algorithms or frame sync.
- `FrameSyncEngine` evaluation must stay an instant, event-driven SOF/EOF delta check: drop/skip out-of-window frames to re-align on the next frame; never block waiting.
- `ProcessRequest` must stay non-blocking (`<0.1ms`), dispatching into `InFlightRequestQueue` + parallel `DeferredRequestQueue` (DRQ) DAG with dependency/fence tracking and HAL3 per-node bottleneck attribution (`wait_dep_us`, `blocker_dep_name`, `exec_us`).
- Pass images zero-copy from driver ring buffers (`FrameBuffer::YPlane()`, `UvPlane()`, `dmabuf_fd`); avoid extra full-frame `memcpy` or unnecessary CPU `BGR` conversions.
- Sensor mode transitions (`SINGLE_* <-> DUAL_SYNC`) must pre-seed 3A (`SetInitial3ASeed`) and wait for background Warm-Up AE convergence before atomically switching active mode (zero flicker).
- Keep all 3A/alignment/zoom/EIS algorithms cross-sensor & cross-lens compatible (no hardcoded single-lens constants; CAM1 will later swap from 77° to a 12mm M12 lens).

## 4. Hardware Limits, Service Boundary & Lightweight HTTP UI
- Target board is **Jetson Orin Nano 4GB** (`~3,589 MB` usable RAM, **no hardware NVENC encoder**, 6 Cortex-A78AE cores).
- **Strict Service Boundary & Resource Headroom**: `/home/aa/Camera` MUST remain a completely self-contained camera service with clear boundaries — NEVER couple it to or depend on external co-resident apps (e.g. VINS-Fast, YOLO, etc., which may or may not be running on the same board). At the same time, keep camera CPU, RSS/PSS memory, GPU, and power consumption strictly minimized so ample RAM/CPU/GPU headroom is always reserved for independent co-resident apps.
- Any new library, buffer pool expansion, or self-contained AI/TensorRT engine requires upfront PSS/CPU/GPU/power evaluation and a hot-reload switch in `config/cam_override_settings.txt` (default-off with zero resident model memory when disabled).
- HTTP MJPEG (`640x360` on `:8080`) is strictly a lightweight debug UI — do NOT inflate HTTP stream resolution/bitrate, and keep MJPEG encoding throttled/zero-copy so active debug viewing minimizes CPU impact.

## 5. Logging, Perfetto Trace & Hot-Reload Masks
- All one-hot `kmdLogMask`, `umdLogMask`, and `traceMask` bits live in `common/include/cam_logmask.h` and hot-reload from `config/cam_override_settings.txt` (`/reload-config`, never recompile to toggle masks). Extend masks when adding new modules/scenes.
- Keep logs strictly separated into files (`logs/kmd/` via `dmesg`, `logs/umd/` without console spam by default, `logs/trace/*.pftrace` via `scripts/cam_diag.sh systrace` with official `tools/tracebox` + `config/perfetto_camera.pbtx`).
- Sensor frame tracks in Perfetto MUST be emitted as vertical needle pulses (`0 -> frame_seq -> 0` counter), not wide duration blocks.
- Follow the tiered Trace & Log diagnostic workflow: keep `umdLogMask` (L1 key events + HAL3 summary) and `umdVerboseMask` (L2 per-frame detail) strictly orthogonal, NEVER enable all verbose/trace bits simultaneously (disk I/O will break 60fps), and always profile new/modified hot paths with targeted `traceMask` + `umdVerboseMask` (or `scripts/cam_tiered_verify.py`) before claiming performance or bug fixes complete — restoring `config/cam_override_settings.txt` afterward.

## 6. Verification & Git Discipline
- Build C++ with `cmake --build /home/aa/Camera/build` (Ninja); run `ctest --test-dir /home/aa/Camera/build --output-on-failure`.
- Any change touching buffer layouts, ISP/3A, alignment, or rendering MUST pass both quantitative verification (`ctest` + live Perfetto SLA via `scripts/test_trace_perf.py --capture 5`) AND native-resolution IQ/visual verification using raw uncompressed `1280x720` NV12 captures (`/capture-yuv` -> `captures/snapshot/snap_*_cam{0,1}_*.nv12`, native `2560x720` `snap_*_dual.jpg`, and `captures/photo/*.jpg` via `scripts/verify_native_iq.py`; NEVER evaluate IQ/3A/alignment on the downscaled `640x360` HTTP `/snapshot` debug preview stream, which remains strictly lightweight for browser viewing; delegate image inspection to a subagent if session context >150k tokens).
- Make atomic Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `chore:`) after every verified change; never commit build artifacts.
