---
name: cam-trace-analysis
description: >-
  Use when analyzing Perfetto .pftrace or .json camera traces in /home/aa/Camera,
  diagnosing 60fps frame drops, tail latency gaps (>22ms), UMD_FrameDrop pulses,
  thread Runnable starvation or D-state Uninterruptible Sleep stalls, Orin Nano
  6-core CPU affinity preemption, DRQ/Fence waits, camera power-mode switch gaps,
  or comparing before-and-after trace regressions.
---

# CamX/CHI Perfetto Trace Analysis (`cam-trace-analysis`)

## Core Principle

**Chain-of-Evidence over averages and guesses.** Never conclude a trace is healthy from `GapAvg ≈ 16.67ms`, and never blame UMD locks or KMD drivers without proving the exact causal layer (`Running` vs `Runnable` starvation vs kernel `D-state` vs `DRQ` wait vs `PowerTransition_Active`) inside the anomaly's `[t - 50ms, t + 20ms]` window.

---

## Mandatory 5-Step Analysis Protocol

### Step 1: Format & Integrity Gate
1. Run the zero-dependency deep analyzer first (decodes `ftrace/print`, `CompactSched` `sched_switch` + `sched_waking`, thread states, Core 0..5 residency, wakers, and anomaly windows in `<1.5s`):
   ```bash
   python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --file <path_to_trace> --anomalies 5
   ```
   *(Use `--latest` for the newest file in `/home/aa/Camera/logs/trace/`. For before/after diffs, pass `--file <after_trace> --compare <before_baseline>` so deltas print `Before -> After`.)*
2. **Check `Format:` on line 2**:
   - `pftrace`: full kernel ground truth (`sched_switch`, `sched_waking`, `D-state`, Core affinity).
   - `json`: user-space fallback ONLY (no kernel thread states, adds `~0.5–1.0ms` mutex jitter). State this limitation explicitly and do NOT make kernel/scheduling claims from `.json`; instruct the user to run `sudo /home/aa/Camera/scripts/setup_perfetto.sh` before re-capturing `.pftrace`.

### Step 2: Frame Cadence & Tail-Gap Audit
Inspect **Section 1** of the analyzer report for ALL active tracks (`CAM0_Wide_Frame`, `CAM1_Tele_Frame`, `MasterCam_Frame`, `UMD_FrameOut`):
- **60fps SLA**: `FPS ≈ 60.0` (steady state), `GapP95 < 18.5ms`, `PulseMax < 500us`, `UMD_FrameDrops == 0`, `>22ms == 0` outside `PowerTransition_Active`.
- **Needle-pulse integrity**: `CAM0/1/MasterCam/UMD` are vertical needle pulses (`0 -> seq -> 0`). If `PulseMax > 500us`, suspect thread preemption on the emitting core.

### Step 3: Causal Layer Attribution (Exact Anomaly Windows)
For every anomaly in **Section 5** (`[t - 50ms, t + 20ms]`) and every top stall in **Section 3**, classify root cause using this decision table:

| Observed Trace Evidence | Owning Layer | Next Diagnostic / Fix Action |
| :--- | :--- | :--- |
| `Context=POWER_TRANSITION` + `CaptureSchedule`/`IspHw` `D-state` `~8–15ms` | **Tegra VI/ISP HW power-domain reconfig** (NOT a UMD lock bug) | Verify `MasterCam_Frame` kept ticking on the active camera; tune `FrameSyncEngine` power-transition grace window (`110ms`). |
| `CAM0_Wide_KMD` / `CAM1_Tele_KMD` or `nvargus-daemon` (`SCF Execution` / `CaptureSchedule`) **`Runnable > 2ms`** | **CPU Starvation / External Core Preemption** | Check `by=<preemptor>` in **Section 5** and **Section 4** Core 2/3 occupants: pin workers/HTTP/video/stress/`tracebox` off reserved sensor cores (`{0,1,4,5}`). |
| `[VIOLATION]` in **Section 4** (`CHI_*`/`DRQ_*`/`HTTP_*` on Core 2 or 3) | **Thread Affinity Regression** | Fix `pthread_setaffinity_np` in `DualCameraService` / `DRQ` / `HttpMjpegServer`. |
| `DRQ_WaitDep::StreamDispatch > 1ms` or `DRQ_WaitDep::Hal3ResultJoin > 10ms` | **CHI DRQ Dependency / Fence Topology** | Check `/drq-stats` `blocker_dep_name`; `StreamDispatch` must wait ONLY on pure-CPU `Scene_EarlyFence`, heavy `>3ms` nodes (e.g. `ZoomSatAlign`) must be `BACKGROUND` + `detached=true`. |
| Slice **`Running` time high** (`RblMax < 1ms`, `D-Max == 0`) | **CPU-Bound Algorithm Hotspot** | Run `python3 /home/aa/Camera/scripts/cam_flamegraph.py --target camera_preview_app --duration 5` (PMU `instructions:u`) before optimizing. |
| `IspHw frameComp` / `ViCsiHw` **`D-state > 18ms`** in steady state | **Argus / VI / Sensor Cadence Stall** | Correlate timestamp with KMD log (`bash /home/aa/Camera/scripts/cam_diag.sh grab-kmd`) and UMD log (`logs/umd/`). |

### Step 4: Targeted Deep-Dive & Cross-Correlation
When Section 5 needs finer resolution:
- **Zoom into exact ms window**:
  ```bash
  python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --file <trace> --window 1680:1730 --thread CAM0
  ```
- **Correlate with UMD/KMD logs**: match `req#` / `seq` / `PowerTransition` against `/home/aa/Camera/logs/umd/cam_umd_*.log` and `/home/aa/Camera/logs/kmd/`.
- **Optional PerfettoSQL** (when `trace_processor_shell` is installed): pass `--sql "<query>"` using queries in [references/trace-signals-and-triage.md](./references/trace-signals-and-triage.md).
- **Need a fresh capture?** NEVER enable all `umdVerboseMask` + `traceMask` bits together; pick the narrowest orthogonal tier (`0x01D4`, `0x05D4`, `0x81D4`, etc.) from [references/trace-signals-and-triage.md](./references/trace-signals-and-triage.md) and always restore `config/cam_override_settings.txt` afterward.

### Step 5: Required Chain-of-Evidence Report Contract
Every trace analysis response MUST include these 5 concrete sections in order:
1. **Trace Metadata**: file link, format (`pftrace` vs `json`), duration, `PowerTransitions`, `UMD_FrameDrops`.
2. **Frame Cadence & Tail Table**: `FPS`, `GapAvg`, `GapP95`, `GapMax`, `PulseMax`, `>22ms` count per track.
3. **Top Anomaly Causal Chain**: exact `t` (ms), gap/stall magnitude, `STEADY_STATE` vs `POWER_TRANSITION`, concurrent `Running`/`Runnable`/`D-state` + waker thread + active slices.
4. **Thread-State & 6-Core Affinity Verdict**: Core 2/3 integrity + highest `RunnableMax` / `D-Max` / `SliceMax` offenders.
5. **Root Cause & Actionable Next Step**: single owning layer + concrete code/config/verification command (with before/after diff if `--compare` was run).

---

## Red Flags & Common Mistakes

| Mistake / Rationalization | Reality & Mandatory Counter |
| :--- | :--- |
| "`GapAvg` is `16.65ms` and `FPS` is `60.0`, so there are no drops." | Averages hide single-frame `70ms` stalls. Always inspect `GapP99`, `GapMax`, `>22ms`, and `UMD_FrameDrops`. |
| "`CaptureSchedule` has `10ms` orange `U` (`D-state`) -> must be a UMD mutex deadlock." | `D-state` on `nvargus-daemon` `CaptureSchedule` during `PowerTransition_Active=1` is Tegra VI/ISP kernel power-domain reconfiguration, not a UMD lock. Check `Context=POWER_TRANSITION` first. |
| "I'll just read the `.json` trace and diagnose scheduling jitter." | `.json` lacks `sched_switch`/`sched_waking` and adds mutex jitter. Explicitly flag `Format: json` and demand `.pftrace` for scheduling analysis. |
| "Turn on `traceMask=0xFFFF` + `umdVerboseMask=0xFFFFF` to catch everything." | Full masks saturate disk I/O and break 60fps, poisoning the trace itself. Use orthogonal tier masks only. |
| "Skip running the analyzer and eyeball the Perfetto screenshot alone." | Always run `cam_trace_analyzer.py` on the underlying `.pftrace` when available to get exact `P95/P99`, waker chains, and Core 2/3 residency percentages. |
