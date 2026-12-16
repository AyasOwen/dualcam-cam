---
name: cam-trace-analysis
description: >-
  Use when analyzing Perfetto .pftrace or .json camera traces or diagnosing hard
  multi-layer camera bugs in /home/aa/Camera: 60fps frame drops, tail latency gaps
  (>22ms), UMD_FrameDrop pulses, thread Runnable starvation or D-state stalls,
  Orin Nano 6-core affinity preemption, DRQ/Fence waits, camera power-mode switch
  gaps, state-machine/3A/sync anomalies requiring Log+Trace+Code triangulation, or
  comparing before-and-after trace regressions.
---

# CamX/CHI Unified Trace + Log + Code Triangulation (`cam-trace-analysis`)

## Core Principle

**Triangulate Trace + Log + Source Code — never guess from averages or a single stream on hard bugs.**
- **Trace** proves *when* and *where in silicon/scheduler* time went (`Running`, `Runnable` + preemptor, `D-state`, slices, counters).
- **Log** (`[ERR]` / `[WARN]` / `[INFO]` / `[VERB]` with `[B:boottime_ms]` + `[T:tid]`) proves *what business/state decision* happened on that exact thread and serves as a **direct code pointer (`file:line(func)`)**.
- **Source Code (`read_file`)** proves *why* the invariant broke — NEVER finalize a root-cause claim from Log/Trace alone without reading the actual C++ lines!

---

## Step 0: Token-Saving Routing Gate (Single-Stream First -> Dual-Stream Escalation)

Avoid wasting tokens loading both streams when one stream is already 100% conclusive:

| Situation | Mode | Command / Action |
| :--- | :---: | :--- |
| Config/HTTP error, single explicit `[ERR]`/`[WARN]` with clear message, parameter typo, permission issue | **Log-Only** | Read `logs/umd/cam_umd_*.log` -> jump via `file:line` to `read_file` -> fix. Do NOT capture/parse a trace. |
| Routine 60fps SLA baseline check or pure CPU-bound slice regression (`0` anomalies, `0` drops) | **Trace-Only** | `python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --file <trace> --log none` |
| **Hard / Ambiguous Issues** (unexplained frame drops, `>22ms` tail gaps, intermittent stalls, power-switch/3A/sync/state-machine bugs, or single-stream cannot prove root cause 100%) | **Dual-Stream + Code Triangulation (MANDATORY)** | `python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --file <trace> --log auto --anomalies 5` *(add `--kmd <kmd.log>` if kernel/VI fault suspected)* |

---

## Mandatory 5-Step Triangulation Protocol

### Step 1: Time-Aligned Ingestion & Format Gate
1. Run the zero-dependency deep analyzer (decodes `ftrace/print`, `CompactSched` `sched_switch` + `sched_waking`, `ClockSnapshot`, Core 0..5 residency, preemptors, and auto-aligns UMD/KMD logs via `[B:boottime_ms]` or `ClockSnapshot` + `[T:tid]`):
   ```bash
   python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --file <after_trace> --log auto --anomalies 5
   ```
   *(Use `--latest` for the newest trace in `/home/aa/Camera/logs/trace/`. For before/after diffs, pass `--file <after_trace> --compare <before_baseline>` so deltas print `Before -> After`. Pass `--log none` only when Step 0 selects Trace-Only.)*
2. **Check `Format:` and `Align:`**:
   - `Format: pftrace`: full kernel ground truth (`sched_switch`, `sched_waking`, `D-state`, Core affinity).
   - `Format: json`: user-space fallback ONLY (no kernel thread states, adds `~0.5–1.0ms` mutex jitter). Flag explicitly and ask the user to run `sudo /home/aa/Camera/scripts/setup_perfetto.sh` before re-capturing `.pftrace`.
   - `Align: BOOTTIME_EXACT` (0.00ms drift via `[B:...]`) or `CLOCK_SNAPSHOT` (legacy logs via `.pftrace` `ClockSnapshot`). Never correlate logs and traces whose timelines do NOT overlap!

### Step 2: Frame Cadence, Severity Triage & Tail-Gap Audit
Inspect **Section 1** and **Section 6** together:
- **60fps SLA**: `FPS ≈ 60.0` (steady state), `GapP95 < 18.5ms`, `PulseMax < 500us`, `UMD_FrameDrops == 0`, `>22ms == 0` outside `PowerTransition_Active`.
- **Log Severity Ladder**: inspect all `[ERR]` and `[WARN]` (mask-independent severity levels) across the trace window FIRST, then inspect `[INFO]` state transitions inside each `[t - 50ms, t + 20ms]` anomaly window. Escalate to targeted `umdVerboseMask` (`[VERB]`) ONLY if `[ERR]`/`[WARN]`/`[INFO]` + Trace still leave ambiguity.

### Step 3: Joint Trace + Thread (`TID`) + Log Layer Attribution
For every anomaly in **Section 5** (`[t - 50ms, t + 20ms]`) and top stall in **Section 3**, cross-check **Trace Thread (`TID`) ↔ Log `[T:<tid>]` (`[TID_MATCH]`)** to assign the single owning layer:

| Observed Trace + Log Evidence | Owning Layer | Next Diagnostic / Fix Action |
| :--- | :--- | :--- |
| `Context=POWER_TRANSITION` + `CaptureSchedule`/`IspHw` `D-state` `~8–15ms` + `[POWER][INFO]` transition log | **Tegra VI/ISP HW power-domain reconfig** (NOT a UMD lock bug) | Verify `MasterCam_Frame` kept ticking; inspect `frame_sync_engine.cpp` grace window (`110ms`). |
| `CAM0_Wide_KMD` / `CAM1_Tele_KMD` or `nvargus-daemon` (`SCF Execution` / `CaptureSchedule`) **`Runnable > 2ms`** | **CPU Starvation / External Core Preemption** | Check `by=<preemptor>` in **Section 5** and **Section 4** Core 2/3 occupants: pin workers/HTTP/video/stress/`tracebox` off reserved sensor cores (`{0,1,4,5}`). |
| `[VIOLATION]` in **Section 4** (`CHI_*`/`DRQ_*`/`HTTP_*` on Core 2 or 3) | **Thread Affinity Regression** | Read `pthread_setaffinity_np` site in `DualCameraService` / `DRQ` / `HttpMjpegServer`. |
| `DRQ_WaitDep::StreamDispatch > 1ms` or `DRQ_WaitDep::Hal3ResultJoin > 10ms` + `[DRQ]`/`[HAL3][WARN]` | **CHI DRQ Dependency / Fence Topology** | Check `/drq-stats` `blocker_dep_name`; verify `dual_camera_service.cpp` waits ONLY on `Scene_EarlyFence` and heavy `>3ms` nodes are `BACKGROUND` + `detached=true`. |
| Slice **`Running` time high** (`RblMax < 1ms`, `D-Max == 0`) | **CPU-Bound Algorithm Hotspot** | Run `python3 /home/aa/Camera/scripts/cam_flamegraph.py --target camera_preview_app --duration 5` (PMU `instructions:u`) before optimizing. |
| `IspHw frameComp` / `ViCsiHw` **`D-state > 18ms`** in steady state | **Argus / VI / Sensor Cadence Stall** | Grab KMD log (`bash /home/aa/Camera/scripts/cam_diag.sh grab-kmd`) and re-run analyzer with `--kmd <kmd.log>`. |

### Step 4: Mandatory Code-Pointer Verification (`read_file` Gate)
**Logs and traces are pointers — NEVER stop at log/trace text alone:**
1. Take every `file:line` pointer from **Section 5** (`Correlated Log`), **Section 6** (`Code Pointers to Verify via read_file`), or the active slice name (e.g., `FrameSync::Evaluate`, `DRQ::Exec[...]`).
2. Use `read_file` to inspect the exact C++ function, branch conditions, lock scope, and state transitions at those lines.
3. If needed, narrow the joint window first:
   ```bash
   python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --file <trace> --log auto --window 1660:1720 --thread CAM0
   ```
4. Confirm the observed trace timing + log message + TID match the exact C++ code path BEFORE proposing any fix.
5. Need a fresh capture? Use only the narrowest orthogonal tier mask from [references/trace-signals-and-triage.md](./references/trace-signals-and-triage.md) and always restore `config/cam_override_settings.txt` afterward.

### Step 5: Required Chain-of-Evidence Report Contract
Every trace/dual-stream analysis response MUST include these 5 concrete sections in order:
1. **Metadata & Alignment**: trace link, format (`pftrace`/`json`), duration, correlated UMD/KMD log + alignment mode (`BOOTTIME_EXACT`/`CLOCK_SNAPSHOT` or `Single-Stream`), `ERR`/`WARN`/`UMD_FrameDrops`.
2. **Frame Cadence & Tail Table**: `FPS`, `GapAvg`, `GapP95`, `GapMax`, `PulseMax`, `>22ms` count per track.
3. **Top Anomaly Causal Chain (Trace + Log + TID)**: exact `t` (ms), `STEADY_STATE` vs `POWER_TRANSITION`, kernel stalls (`Runnable` + `by=<preemptor>` / `D-state`), active slices, and time/TID-aligned `[ERR]`/`[WARN]`/`[INFO]` log lines.
4. **Source Code Verification (`file:line`)**: exact clickable `file://` source locations read via `read_file` and the specific broken invariant confirmed in C++ (or confirmed healthy).
5. **Root Cause & Actionable Next Step**: single owning layer + concrete fix/verification command (with `Before -> After` delta if `--compare` was run).

---

## Red Flags & Common Mistakes

| Mistake / Rationalization | Reality & Mandatory Counter |
| :--- | :--- |
| "Enabling both Log + Trace on trivial config/HTTP errors just in case." | Wastes tokens & I/O. Follow Step 0: Single-Stream when conclusive; escalate to Dual-Stream on hard/ambiguous issues. |
| "I saw `[DROP]` or `Runnable` in log/trace, so I already know the fix without opening C++." | Log/Trace are pointers, not proofs. Always `read_file` the exact `file:line` before claiming a root cause or editing code. |
| "`GapAvg` is `16.65ms` and `FPS` is `60.0`, so there are no drops." | Averages hide single-frame `70ms` stalls. Always inspect `GapP99`, `GapMax`, `>22ms`, and `UMD_FrameDrops`. |
| "`CaptureSchedule` has `10ms` `D-state` -> must be a UMD mutex deadlock." | `D-state` on `CaptureSchedule` during `PowerTransition_Active=1` + `[POWER][INFO]` is Tegra VI power-domain reconfig, not a UMD lock. |
| "Correlating a trace with a log from a different run/time window." | Always verify `Align: BOOTTIME_EXACT` or `CLOCK_SNAPSHOT` and `Window Lines > 0` in Section 6 before joining events. |
| "Turn on `traceMask=0xFFFF` + `umdVerboseMask=0xFFFFF` to catch everything." | Full masks saturate disk I/O and break 60fps, poisoning the trace. Use orthogonal tier masks only. |
