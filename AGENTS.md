# Camera Project Rules (Jetson Orin Nano Dual-IMX219 CamX/CHI)

General engineering discipline lives in global skill `aya-eng`. Project SSOTs: [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) (architecture/API), [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md) (memory/SLA/perf). Follow these hard guardrails in `/home/aa/Camera`.

## 1. Workspace & Safety
- Edit strictly inside `/home/aa/Camera`; never run `sudo reboot` without explicit confirmation.
- Keep kernel/DTBO installs in `driver/scripts/{install,uninstall}.sh` (`.orig.bak`, `--check`, `--dry-run`).

## 2. Hexagonal `.so`, Pure-C11 SDK & CamX/CHI
- Layer chain: `driver/` (`nv_imx219.ko`+DTBO, GNU Make Kbuild) -> `driver/sync/` (`libcam_kmd_sync.so`) -> `umd/cam_core/` (`libcam_core.so`) -> `umd/cam_chi/` (`libcam_chi.so`, 3A/Glare/HDR/SAT/LSC/EIS/AI) -> `cam_sdk/` (`libcam_sdk.so`, pure-C11 ABI `common/include/cam_sdk.h`, 17 symbols) -> `apps/` (thin shell).
- Inward deps: `umd/cam_core/include/cam_core/domain/` & `umd/cam_chi/` MUST NEVER `#include` OS/socket/GStreamer/Argus/sysfs headers; `common/include/cam_sdk.h` stays pure C11.
- Implement 3A/SAT/EIS/OIS/AI as `cam::core::ICamNode` (`cam_node.hpp`) on `DRQ 3.0` + `PropertyBus`; register in `NodeFactory` and wire in `PipelineTopology`—NEVER hardcode per-frame wiring in `ProcessResult`.
- Return `CamResult` (`common/include/cam_result.h`: `SCENE_NOT_MATCHED`, `E_DEGRADED`, `E_BUSY`).

## 3. Real-Time 60fps Pipeline & Zero-Copy
- Keep KMD free-running at 60fps and `FrameSyncEngine` non-blocking SOF/EOF.
- Keep `ProcessRequest < 0.1ms` & `StreamDispatch < 1ms`: `StreamDispatchNode` waits ONLY on `SceneAnalysis::Seq1`; HW IPC stays in `Slave3AIpcNode`.
- **Seq1/Seq2 & Stateful**: Split heavy nodes (`SceneAnalysis`/`AeSync`/`ZoomSatAlign`; `ZoomSatAlign::Seq2` `BACKGROUND` + detached); stateful nodes MUST set `IsStateful()=true`; NEVER gate downstream on `Seq1` for `Seq2`-finalized properties (see [CODING_STANDARDS.md](docs/CODING_STANDARDS.md)).
- Pass read-only `NvBufSurface` rings zero-copy (`YPlane()`, `UvPlane()`, `dmabuf_fd`); never mutate in place or map Tegra Block-Linear `EGLStream`.
- Pre-seed 3A (`SetInitial3ASeed`) + warm-up AE before mode switches; keep algorithms lens-agnostic.
- **Timing/RT redlines**: NEVER relax the 55ms deadline, max BW/CLK, or exceed moderate RT priorities (`<=10`).

## 4. 4GB Orin Nano, Affinity & Memory Boundary
- **Jetson Orin Nano 4GB** (`~3,589 MB` RAM, **no NVENC**, 6 Cortex-A78AE cores): sensors `{2}/{3}`, `CHI_PrevRender={1}`, `DRQ_Worker*={0,4,5}` (`BACKGROUND` `{4,5}`), bg photo/rec `{4,5}`, other non-KMD `{0,1,4,5}`; `SCHED_FIFO` + `RLIMIT_NICE` fallback.
- Never couple to co-resident apps; new libs/pools/AI require upfront PSS/CPU/GPU budgeting + default-off switch in `config/cam_override_settings.txt`.
- **Memory & SLA**: See [PERF_BASELINE.md](docs/PERF_BASELINE.md) (`sudo` dual-process `smaps_rollup`; non-`sudo` `VmRSS` inflates `+90~140 MB`, invalid; CI budget **`< 200 MB`**, `scripts/cam_load_test.py --budget-mb 200`).
- **Preview layering**: Local `1280x720` preview decoupled from HTTP MJPEG (`:8080`, `640x360` Q72 debug-only).

## 5. Logging & Perfetto Trace
- Define one-hot masks in `common/include/cam_logmask.h` (`/reload-config`; opt-in BufferQ/Pool diag: `UMD_LOG_BUFQ_DIAG=0x200000`, `TRACE_MASK_BUFQ_DIAG=0x100000`); `ERR`/`WARN` flush immediately with `[B:<boottime_ms>] [T:<tid>]` + `<file>:<line>(<func>)`.
- For drops or `>22ms` Perfetto `--strict` / `>25ms` UMD stalls, run `scripts/cam_trace_analyzer.py --log auto` and inspect `file:line`.
- **Graded Mask (anti-drop)**: Keep `traceMask=0x0000` & `umdVerboseMask=0x00000` normally; capture Perfetto with `TRACE_MASK_SKELETON` (`0x01D4`), opt into `TRACE_MASK_DETAIL_ALL` / `*_BUFQ_DIAG` singly on demand, **NEVER enable all bits together**, and restore `config/cam_override_settings.txt`.

## 6. Build, Verification & Git
- Build/test (Ninja): `cmake --build /home/aa/Camera/build -j4 && ctest --test-dir /home/aa/Camera/build --output-on-failure` (includes `test_cam_sdk_*`, `test_cam_cts`, `test_cam_qa_tools`).
- Buffer/ISP/3A/alignment/LSC/render changes MUST pass Perfetto SLA (`scripts/test_trace_perf.py --capture 5`) + native `1280x720` NV12 IQ (`scripts/verify_native_iq.py` & `scripts/verify_zoom_continuity.py`; **NEVER judge IQ on `640x360` `/snapshot`**; delegate >150k-token/bulk image QA to `research`).
- Gates: `scripts/cam_qa_gate.py` (default `< 200 MB`), 6-stage CTS `scripts/cts_runner.py` (`scripts/cts/`), and `scripts/cam_merge_gate.sh` before merging into `main`.
- Run `aya-eng` Self-Diff Audit before atomic Conventional Commit; never commit build artifacts.
