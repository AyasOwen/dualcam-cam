# Camera Project Rules (Jetson Orin Nano Dual-IMX219 CamX/CHI)

General engineering discipline (evidence boundaries, fail-closed, anti-slop, Self-Diff Audit) lives in global skill `aya-eng`. Project SSOTs: [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) (architecture/API), [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md) (memory/SLA/perf baseline). Follow these hard guardrails in `/home/aa/Camera`.

## 1. Workspace & Safety Boundaries
- Edit strictly inside `/home/aa/Camera` (never other repos under `~/`).
- Never run `sudo reboot` without explicit user confirmation.
- Keep kernel/DTBO installs inside `driver/scripts/{install,uninstall}.sh` (`.orig.bak`, `--check`, `--dry-run`).

## 2. Hexagonal `.so` & CamX/CHI Layering
- Build split: `driver/` (`nv_imx219.ko` + DTBO, GNU Make Kbuild only) -> `driver/sync/` (`libcam_kmd_sync.so`) -> `umd/cam_core/` (`libcam_core.so`) -> `umd/cam_chi/` (`libcam_chi.so`, 3A/Glare/HDR/SAT/LSC/EIS/AI) -> `apps/` (thin shell only).
- Inward dependency: `umd/cam_core/include/cam_core/domain/` and `umd/cam_chi/` MUST NEVER `#include` OS, socket, GStreamer, Argus, or sysfs headers.
- Implement all 3A/SAT and future **EIS / OIS / AI** features as `cam::core::ICamNode` (`umd/cam_core/include/cam_core/cam_node.hpp`) on `DRQ 3.0` + `PropertyBus`; register once in `NodeFactory` and wire in `PipelineTopology` (`InitNodeFactoryAndTopology()`)—NEVER hardcode per-frame wiring or lambdas in `ProcessResult`.
- Return `CamResult` (`common/include/cam_result.h`: `CAM_RESULT_SCENE_NOT_MATCHED`, `CAM_RESULT_E_DEGRADED`, `CAM_RESULT_E_BUSY`).

## 3. Real-Time 60fps Pipeline & Zero-Copy
- Keep KMD capture free-running at 60fps; `FrameSyncEngine` stays non-blocking SOF/EOF.
- Keep `ProcessRequest < 0.1ms` & `StreamDispatch < 1ms`: `StreamDispatchNode` waits ONLY on pure-CPU `SceneAnalysis::Seq1`; HW IPC stays in `Slave3AIpcNode`; `PipelineTopology` `enabled_fn` prunes dual-cam/throttled nodes per frame.
- **Seq1/Seq2 & Stateful redline**: Split heavy nodes (`SceneAnalysis`/`AeSync`/`ZoomSatAlign`) into `Seq1 -> Seq2` (`CRITICAL > NORMAL > LOW > BACKGROUND`; `>3ms` `ZoomSatAlign::Seq2` runs `BACKGROUND` + `IsSeq2Detached()=true`, freeing DMA-BUF in `Seq1`). Stateful nodes MUST override `IsStateful()=true` (`req(N)::Seq1` waits `req(N-1)::SeqLast`); NEVER gate downstream consumers on `Seq1` for properties finalized in `Seq2` (`AwbSync`/`Slave3AIpc` MUST wait `AeSync::Seq2`).
- Pass read-only `NvBufSurface` ring pointers zero-copy (`YPlane()`, `UvPlane()`, `dmabuf_fd`); never mutate in place or map Tegra Block-Linear `EGLStream` directly.
- Pre-seed 3A (`SetInitial3ASeed`) + warm-up AE before mode switches; keep algorithms lens-agnostic (current CAM0 120° Wide + CAM1 3.6mm M12 Tele `~2.45x`, cross-SAT handoff + `2.85x-4.0x` Tele `p05` closed-loop alignment, zero-copy `BACKLIGHT`/`NIGHT` scene detection).
- **Timing & RT/Power redlines**: NEVER relax the 55ms real-time deadline, max out BW/CLK, or brute-force RT priorities; keep RT priorities moderately tiered (`<=10`) and balance BW/CLK with Power.

## 4. 4GB Orin Nano, Memory Baseline & Service Boundary
- Board: **Jetson Orin Nano 4GB** (`~3,589 MB` usable RAM, **no NVENC**, 6 Cortex-A78AE cores; sensors on Cores 2/3, workers/HTTP/video on `{0,1,4,5}`; `SCHED_FIFO` + `RLIMIT_NICE` fallback + `nvargus-daemon`/DRQ scheduling coordination).
- **Self-contained boundary**: never couple to co-resident apps; new libs, pool growth, or local AI/TensorRT require upfront PSS/CPU/GPU budgeting + default-off hot-reload switch in `config/cam_override_settings.txt`.
- **Memory & SLA Baseline**: See [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md) (`sudo` dual-process `smaps_rollup`; non-`sudo` `VmRSS` inflates `+90~140 MB` and is invalid; CI leak gate `scripts/cam_load_test.py --budget-mb 250`).
- **Preview layering**: Keep local preview at native `1280x720` decoupled from HTTP MJPEG egress (`:8080`, `640x360` Q72 lightweight debug-only).

## 5. Orthogonal Logging & Perfetto Trace
- Define all one-hot `kmdLogMask`/`umdLogMask`/`umdVerboseMask`/`traceMask` bits in `common/include/cam_logmask.h` (`/reload-config`); `UMD_LOG_ERR`/`UMD_LOG_WARN` are mask-independent + immediate flush; UMD logs emit `[B:<boottime_ms>] [T:<tid>]` + `<file>:<line>(<func>)`.
- Single-Stream first when conclusive; for hard bugs (drops, Perfetto `--strict` `>22ms` / UMD 日志告警 `>25ms` stalls, `Runnable`/`D-state`, Core 2/3 preemption, power/3A/sync), run `scripts/cam_trace_analyzer.py --log auto` and `read_file` the referenced `file:line` C++ source.
- **Graded Trace/Log Mask (anti-drop)**: Heavy trace/verbose logging causes 60fps drops. Keep `traceMask=0x0000` & `umdVerboseMask=0x00000` normally; capture Perfetto with `TRACE_MASK_SKELETON` (`0x01D4`) by default, opt into `TRACE_MASK_DETAIL_ALL` (`FENCE|DRQ_DETAIL|3A_DETAIL|SAT_DETAIL|SCENE_DETAIL`) singly on demand, **NEVER enable all bits together**, and restore `config/cam_override_settings.txt` afterward (prune `logs/` & temp `captures/video/`).

## 6. Build, Verification & Git Discipline
- Build/test (Ninja for UMD/App/Tests; first configure `cmake -G Ninja -S . -B build`):
  `cmake --build /home/aa/Camera/build -j4 && ctest --test-dir /home/aa/Camera/build --output-on-failure`
- Buffer/ISP/3A/alignment/LSC/render changes MUST pass: (a) Perfetto SLA (`scripts/test_trace_perf.py --capture 5`), and (b) native `1280x720` NV12 IQ (`scripts/verify_native_iq.py` & `scripts/verify_zoom_continuity.py`; **NEVER judge IQ on `640x360` `/snapshot`**; delegate >150k-token or bulk image QA to `research` subagent).
- Gate entrypoints: use `scripts/cam_qa_gate.py` for one-shot device QA gate and run `scripts/cam_merge_gate.sh` before merging into `main` (NEVER push `.agents/`).
- Run `aya-eng` Self-Diff Audit before atomic Conventional Commit; never commit build artifacts.
