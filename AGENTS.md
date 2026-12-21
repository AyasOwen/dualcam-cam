# Camera Project Rules (Jetson Orin Nano Dual-IMX219 CamX/CHI)

General engineering discipline (evidence boundaries, fail-closed, anti-slop, Self-Diff Audit) lives in global skill `aya-eng`. Project SSOTs: [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) (architecture/API), [docs/ORCA_BOTS.md](docs/ORCA_BOTS.md) (bot roles), [jetson-argus-camx-dev](.agents/skills/jetson-argus-camx-dev/SKILL.md) (HW invariants & verification), [cam-trace-analysis](.agents/skills/cam-trace-analysis/SKILL.md) (Trace+Log+Code triage). Follow these hard guardrails in `/home/aa/Camera`.

## 1. Workspace & Safety Boundaries
- Edit strictly inside `/home/aa/Camera` (never other repos under `~/`).
- Never run `sudo reboot` without explicit user confirmation.
- Keep kernel/DTBO installs inside `driver/scripts/{install,uninstall}.sh` (`.orig.bak`, `--check`, `--dry-run`).

## 2. Hexagonal `.so` & CamX/CHI Layering
- Build split: `driver/` (`nv_imx219.ko` + DTBO, GNU Make Kbuild only) -> `driver/sync/` (`libcam_kmd_sync.so`) -> `umd/cam_core/` (`libcam_core.so`) -> `umd/cam_chi/` (`libcam_chi.so`, 3A/Glare/HDR/SAT/LSC/EIS/AI) -> `apps/` (thin shell only).
- Inward dependency: `umd/cam_core/include/cam_core/domain/` and `umd/cam_chi/` MUST NEVER `#include` OS, socket, GStreamer, Argus, or sysfs headers.
- Implement all 3A/SAT and future **EIS / OIS / AI** features as `cam::core::ICamNode` (`umd/cam_core/include/cam_core/cam_node.hpp`) on `DRQ 2.0` + `PropertyBus` (no lambda piles in `DualCameraService`).
- Return `CamResult` (`common/include/cam_result.h`: `CAM_RESULT_SCENE_NOT_MATCHED`, `CAM_RESULT_E_DEGRADED`, `CAM_RESULT_E_BUSY`).

## 3. Real-Time 60fps Pipeline & Zero-Copy
- Keep KMD capture free-running at 60fps; `FrameSyncEngine` stays non-blocking SOF/EOF.
- Keep `ProcessRequest < 0.1ms` & `StreamDispatch < 1ms`: `StreamDispatchNode` waits ONLY on pure-CPU `Scene_EarlyFence`; HW IPC stays in `Slave3AIpcNode`; `>3ms` nodes (`ZoomSatAlignNode`) run `BACKGROUND` detached; single-cam `UsecaseTopology` prunes dual-cam nodes.
- Pass read-only `NvBufSurface` ring pointers zero-copy (`YPlane()`, `UvPlane()`, `dmabuf_fd`); never mutate in place or map Tegra Block-Linear `EGLStream` directly.
- Pre-seed 3A (`SetInitial3ASeed`) + warm-up AE before mode switches; keep algorithms lens-agnostic (current CAM0 120° Wide + CAM1 3.6mm M12 Tele `~2.45x`).

## 4. 4GB Orin Nano, Memory Baseline & Service Boundary
- Board: **Jetson Orin Nano 4GB** (`~3,589 MB` usable RAM, **no NVENC**, 6 Cortex-A78AE cores; sensors on Cores 2/3, workers/HTTP/video on `{0,1,4,5}`).
- **Self-contained boundary**: never couple to co-resident apps; new libs, pool growth, or local AI/TensorRT require upfront PSS/CPU/GPU budgeting + default-off hot-reload switch in `config/cam_override_settings.txt`.
- **Memory Baseline** (`sudo` dual-process `smaps_rollup`; non-`sudo` `VmRSS` inflates `+90~140 MB` and is invalid): Target `SINGLE_WIDE` `TotRSS < 180 MB` / `TotPSS < 160 MB`, `DUAL_SYNC` peak `TotRSS <= 205 MB` / `TotPSS <= 185 MB`, `AppRSS <= 48 MB`; CI hard gate `scripts/cam_load_test.py --budget-mb 250` (leak guard only). Full SSOT: [trace-log-debug-workflow.md](.agents/skills/jetson-argus-camx-dev/references/trace-log-debug-workflow.md).
- Keep HTTP MJPEG (`:8080`, `640x360` Q72) lightweight debug-only.

## 5. Orthogonal Logging & Perfetto Trace
- Define all one-hot `kmdLogMask`/`umdLogMask`/`umdVerboseMask`/`traceMask` bits in `common/include/cam_logmask.h` (`/reload-config`); `UMD_LOG_ERR`/`UMD_LOG_WARN` are mask-independent + immediate flush; UMD logs emit `[B:<boottime_ms>] [T:<tid>]` + `<file>:<line>(<func>)`.
- Single-Stream first when conclusive; for hard bugs (drops, `>22ms` stalls, `Runnable`/`D-state`, Core 2/3 preemption, power/3A/sync), invoke `cam-trace-analysis` (`scripts/cam_trace_analyzer.py --log auto`) and `read_file` the referenced `file:line` C++ source.
- **NEVER enable all verbose/trace bits together**; restore `config/cam_override_settings.txt` afterward and prune old `logs/` & temp `captures/video/`.

## 6. Build, Verification & Git Discipline
- Build/test (Ninja for UMD/App/Tests; first configure `cmake -G Ninja -S . -B build`):
  `cmake --build /home/aa/Camera/build -j4 && ctest --test-dir /home/aa/Camera/build --output-on-failure`
- Buffer/ISP/3A/alignment/LSC/render changes MUST pass: (a) Perfetto SLA (`scripts/test_trace_perf.py --capture 5`), and (b) native `1280x720` NV12 IQ (`scripts/verify_native_iq.py` & `scripts/verify_zoom_continuity.py`; **NEVER judge IQ on `640x360` `/snapshot`**; delegate >150k-token or bulk image QA to `research` subagent).
- Run `aya-eng` Self-Diff Audit before atomic Conventional Commit; never commit build artifacts.
