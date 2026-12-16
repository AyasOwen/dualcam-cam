# Camera Project Rules (Jetson Orin Nano Dual-IMX219 CamX/CHI)

Authoritative contracts live in `docs/CODING_STANDARDS.md`; task playbooks, hardware gotchas, and Trace/Log triage live in workspace skill `jetson-argus-camx-dev`. Follow these hard guardrails on every change in `/home/aa/Camera`.

## 0. Named Engineering Principles (Cite or Invoke by Name)
- **`go-deep-before-coding`**: Read exact interfaces/hardware specs and collect live native/trace evidence before editing.
- **`attack-the-premise`**: Isolate root assumptions with fast A/B probes (e.g., `3A Sync ON/OFF`, `LSC ON/OFF`, `black=0&sat=1.0`) before tuning heuristics.
- **`fix-root-causes`**: Trace every bug/bottleneck to the first broken invariant; never mask symptoms with magic clamps.
- **`subtract-before-you-add`**: Strip dead code, redundant locks/deps, and unused abstractions before adding new logic; keep diffs minimal and free of AI slop.
- **`encode-lessons-in-structure`**: Turn repeated bugs or rules into `ctest` regressions, `verify_native_iq.py` assertions, or `cam_tiered_verify.py` checks rather than longer prose.

## 1. Workspace & Safety Boundaries
- Touch files strictly inside `/home/aa/Camera` (never other repos under `~/`).
- Never run `sudo reboot` without explicit user confirmation.
- Keep system-level driver/DTBO installs inside `driver/scripts/{install,uninstall}.sh` with `.orig.bak` backups, `--check`, and `--dry-run`.

## 2. Hexagonal `.so` & CamX/CHI Layering
- Build split: `driver/` (minimal `nv_imx219.ko` + DTBO, Make) -> `driver/sync/` (`libcam_kmd_sync.so`) -> `umd/cam_core/` (`libcam_core.so`, Domain/Ports/Adapters) -> `umd/cam_chi/` (`libcam_chi.so`, all camera/3A/glare/HDR/SAT/LSC/EIS/AI algorithms) -> `apps/` (thin executable shell only).
- Strict inward dependency: `umd/cam_core/domain/` and `umd/cam_chi/` must NEVER `#include` OS, socket, GStreamer, Argus, or sysfs headers.
- Implement all 3A/SAT and future **EIS / OIS / AI** features as `cam::core::ICamNode` (`cam_node.hpp`) on `DRQ 2.0` + `PropertyBus` (never pile anonymous lambdas into `DualCameraService`).
- Return `CamResult` (`common/include/cam_result.h`) from all non-trivial functions; return `CAM_RESULT_SCENE_NOT_MATCHED` for zero-cost skip, `CAM_RESULT_E_DEGRADED` for graceful fallback, and `CAM_RESULT_E_BUSY` for backpressure.

## 3. Real-Time 60fps Pipeline & Zero-Copy
- Keep KMD capture threads free-running at sensor cadence (60fps); `FrameSyncEngine` stays an instant non-blocking SOF/EOF check.
- Keep `ProcessRequest < 0.1ms` and `StreamDispatch < 1ms` via `DRQ 2.0` (`StreamDispatchNode` waits ONLY on pure-CPU `Scene_EarlyFence`; HW IPC stays in `Slave3AIpcNode`; heavy >3ms nodes like `ZoomSatAlignNode` run as `BACKGROUND` detached side-branches; single-cam `UsecaseTopology` prunes dual-cam nodes).
- Pass images zero-copy via read-only `NvBufSurface` ring pointers (`YPlane()`, `UvPlane()`, `dmabuf_fd`); never mutate ring buffers in place or read Tegra Block-Linear `EGLStream` memory directly.
- Pre-seed 3A (`SetInitial3ASeed`) and wait for Warm-Up AE convergence before mode switches; keep algorithms cross-sensor/cross-lens compatible (CAM0 120° Wide + CAM1 12mm M12 Tele).

## 4. 4GB Orin Nano Limits, Service Boundary & Lightweight HTTP UI
- Target board: **Jetson Orin Nano 4GB** (`~3,589 MB` usable RAM, **no NVENC**, 6 Cortex-A78AE cores; sensor threads on Cores 2/3, workers/HTTP/video on `{0,1,4,5}`).
- **Strict Service Boundary**: `/home/aa/Camera` MUST remain completely self-contained — NEVER couple to external co-resident apps (VINS-Fast, YOLO, etc.), while minimizing CPU/RSS/PSS/GPU footprint to preserve maximum headroom for them.
- Any new library, pool expansion, or local AI/TensorRT engine requires upfront PSS/CPU/GPU evaluation and a hot-reload switch in `config/cam_override_settings.txt` (default-off, zero resident memory when disabled).
- Keep HTTP MJPEG (`:8080`, `640x360` Q72) strictly a lightweight debug UI — never inflate preview resolution/bitrate.

## 5. Orthogonal Logging & Perfetto Trace
- Define all one-hot `kmdLogMask`, `umdLogMask` (L1), `umdVerboseMask` (L2), and `traceMask` bits in `common/include/cam_logmask.h` with `/reload-config` hot-reload; severity levels (`UMD_LOG_ERR`, `UMD_LOG_WARN`) are orthogonal to group masks (unconditional + immediate flush). Every UMD log line emits `[B:<boottime_ms>] [T:<tid>]` and `<file>:<line>(<func>)` so logs align zero-drift with `.pftrace` and point directly into C++ source.
- **Unified Log + Trace + Code Triangulation (`cam-trace-analysis` skill)**: Use Single-Stream first to save tokens when one stream is conclusive (clear config/HTTP/ERR -> Log-only; clean 60fps SLA baseline -> Trace-only with `--log none`). For any hard/ambiguous bug (drops, `>22ms` stalls, `Runnable`/`D-state`, Core 2/3 preemption, power-switch/3A/sync anomalies), **invoke `cam-trace-analysis`** (`.agents/skills/cam-trace-analysis/SKILL.md`), run `python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --log auto` to align Trace + Log by `BOOTTIME`/`TID`, and **always `read_file` the referenced `file:line` source code** before finalizing a root cause or editing code.
- **NEVER enable all verbose/trace bits simultaneously** (disk I/O breaks 60fps). Profile hot paths with targeted masks or `scripts/cam_tiered_verify.py`, and always restore `config/cam_override_settings.txt` afterward.
- **Periodic Disk Hygiene**: Prune `logs/{kmd,umd,trace}/` and temporary test `captures/video/*.nv12` periodically (keep only active logs, latest 5 traces/flamegraphs, and `load_baseline.json`) so Jetson storage never fills up.

## 6. Evidence-First Verification, Diff Audit & Git Discipline
- Build/test sandboxed: `cmake --build /home/aa/Camera/build` && `ctest --test-dir /home/aa/Camera/build --output-on-failure`.
- Compilation/tests alone are NOT proof of done. Any buffer/ISP/3A/alignment/LSC/render change MUST pass: (a) live Perfetto SLA (`scripts/test_trace_perf.py --capture 5`), and (b) **native-resolution IQ verification** on uncompressed `1280x720` NV12 (`/capture-yuv` -> `captures/snapshot/snap_*_cam{0,1}_*.nv12`, native `2560x720` `snap_*_dual.jpg`, `captures/photo/*.jpg`, via `scripts/verify_native_iq.py`; **NEVER evaluate IQ on `640x360` HTTP `/snapshot`**; delegate image QA to a `research` subagent when session context >150k tokens).
- Run a **Self-Diff Audit** before committing (minimal diff, no dead code/debug spam, no `/tmp` leftovers, clean `cam_override_settings.txt`), then make an atomic Conventional Commit (`feat:`, `fix:`, `perf:`, `refactor:`, `docs:`, `chore:`); never commit build artifacts.
