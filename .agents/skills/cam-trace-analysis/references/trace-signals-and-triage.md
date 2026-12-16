# CamX/CHI & Tegra VI/Argus Trace Signals Dictionary & PerfettoSQL Reference

Companion reference for `cam-trace-analysis`.

## 1. Camera Trace Signals Map

### Counter Tracks (`C|pid|name|val`)
| Counter Name | Semantics | Healthy SLA |
| :--- | :--- | :--- |
| `CAM0_Wide_Frame` / `CAM1_Tele_Frame` | Vertical needle pulse (`0 -> seq -> 0`) on KMD sensor frame arrival | `60.0 FPS`, `GapP95 < 18.5ms`, `PulseMax < 500us` |
| `MasterCam_Frame` | Monotonic logical active-master frame pulse (stays continuous across Wide↔Tele switch) | `60.0 FPS`, `0` steady-state gaps `> 22ms` |
| `UMD_FrameOut` | Completed HAL3 frame delivered by `CHI::ProcessResult` | Matches `MasterCam_Frame` 1:1 (`0` drops) |
| `UMD_FrameDrop` | Pulse emitted when UMD exceeds frame deadline & signals `frame=-1` to KMD | `0` |
| `PowerTransition_Active` | `1` while `CHI_PowerCtrl` executes `FrameSyncEngine::SetPowerMode()`, `0` otherwise | Explains expected VI power-domain `D-state` |
| `SensorPowerMode` | `0=SINGLE_WIDE`, `1=WARMUP_TELE`, `2=DUAL_SYNC`, `3=SINGLE_TELE`, `4=WARMUP_WIDE` | Clean transitions, zero `Open->Cancel->Close` thrashing |
| `Sync_Delta_us` | `tele.hw_pts_us - wide.hw_pts_us` during `DUAL_SYNC` | `|dt| <= 8.83ms` acquisition / `<= 12.83ms` tracking |
| `CAM0_Interval_us` / `CAM1_Interval_us` | Hardware sensor SOF interval (`TRACE_MASK_SYNC`) | `~16667us` (`>25000us` indicates sensor/VI stall) |
| `App_RSS_KB` / `FramePool_Hits` | Process RSS & zero-alloc pool hits (`TRACE_MASK_MEM = 0x8000`) | `AppRSS <= 45MB`, pool hit rate `>99%` |

### Key Slices (`B|E` / `S|F`) & SLA Budgets
| Slice Name | Thread | Budget / Expected Behavior |
| :--- | :--- | :--- |
| `CHI::ProcessRequest` | `CHI_ReqSubmit` | `< 0.1ms` (lock-free DRQ dispatch only) |
| `DRQ::Exec[StreamDispatch]` | `DRQ_Worker*` | `< 1.0ms` (waits ONLY on pure-CPU `Scene_EarlyFence`) |
| `DRQ::Exec[SceneAnalysis]` | `DRQ_Worker*` | `< 0.5ms` (throttled to `10Hz`; skipped frames `< 5us`) |
| `DRQ::Exec[3ASyncMaster]` | `DRQ_Worker*` | `< 0.25ms` (skips cleanly in single-cam mode) |
| `DRQ::Exec[Slave3AIpc]` | `DRQ_Worker*` | `~0.6–2.0ms` HW `repeat()` IPC (never blocks `StreamDispatch`) |
| `DRQ::Exec[ZoomSatAlign]` | `DRQ_Worker*` (`BACKGROUND`) | `10–25ms` detached side-branch; MUST NOT block `Hal3ResultJoin` |
| `Argus::VicDetileToRing` | `CAM0/1_*_KMD` | `~3.8–4.5ms` VIC hardware block-linear->pitch-linear detile |
| `FrameSyncEngine::SetPowerMode` | `CHI_PowerCtrl` | `~170ms` close / `~380–500ms` open+warmup (runs off-thread!) |

### Key Kernel / Argus Threads (`sched_switch` / `sched_waking`)
| Thread Pattern | Role | Expected Core & Normal State |
| :--- | :--- | :--- |
| `CAM0_Wide_KMD` | CAM0 LibArgus capture producer | **Core 2 (`100%`)**; `RunnableMax < 2ms`, `D-state = 0` |
| `CAM1_Tele_KMD` | CAM1 LibArgus capture producer | **Core 3 (`100%`)**; `RunnableMax < 2ms`, `D-state = 0` |
| `CHI_*`, `DRQ_Worker*`, `HTTP_*` | CamX/CHI pipeline, DRQ pool, MJPEG | **Cores `{0,1,4,5}` ONLY** (NEVER Core 2/3!) |
| `IspHw frameComp` | `nvargus-daemon` ISP completion waiter | Normal `D-state ~5ms` per frame waiting on Tegra ISP HW IRQ |
| `CaptureSchedule` / `capture-control` | `nvargus-daemon` / Tegra VI kernel | `~10ms` `D-state` normal during cold sensor `Open()`/`Close()` |
| `nvmap-bz` | Tegra NvMap buffer zeroing worker | High `RunMs` indicates DMA-BUF churn (check ring pool overflow) |

---

## 2. Orthogonal `traceMask` Quick Selection (Never Enable All Bits)

| Goal | Command / `traceMask` |
| :--- | :--- |
| Baseline 60fps + DRQ/HAL3 SLA | `sudo bash /home/aa/Camera/scripts/cam_diag.sh systrace 5 0x01D4` |
| Rapid `1x<->8x` Power Switch + Zoom | `sudo python3 /home/aa/Camera/scripts/test_rapid_zoom_switch.py --cycles 3 --trace-mask 0x05D4` |
| Memory / Ring Pool / RSS Audit | `sudo bash /home/aa/Camera/scripts/cam_diag.sh systrace 5 0x81D4` |
| 3A Sync + Scene + Glare Timing | `sudo bash /home/aa/Camera/scripts/cam_diag.sh systrace 5 0x1A14` |
| Full 10-Stage 3-Core Stress + Trace | `sudo python3 /home/aa/Camera/scripts/cam_load_test.py --stress-cores 3 --budget-mb 250` |

---

## 3. Optional PerfettoSQL Queries (When `trace_processor_shell` Is Installed)

Run via `python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --file <trace.pftrace> --sql "<QUERY>"`:

```sql
-- Top 15 camera slices by p95/max duration (ms)
SELECT name, COUNT(*) AS cnt,
       ROUND(AVG(dur)/1e6, 3) AS avg_ms,
       ROUND(MAX(dur)/1e6, 3) AS max_ms
FROM slice
WHERE dur > 0
GROUP BY name
ORDER BY max_ms DESC
LIMIT 15;

-- Thread Running / Runnable / D-state breakdown for camera & Argus threads
SELECT t.name, ts.state, COUNT(*) AS cnt,
       ROUND(SUM(ts.dur)/1e6, 2) AS total_ms,
       ROUND(MAX(ts.dur)/1e6, 2) AS max_ms
FROM thread_state ts
JOIN thread t USING (utid)
WHERE t.name GLOB 'CAM*' OR t.name GLOB 'CHI_*' OR t.name GLOB 'DRQ_*'
   OR t.name GLOB 'Capture*' OR t.name GLOB 'IspHw*'
GROUP BY t.name, ts.state
ORDER BY max_ms DESC
LIMIT 25;

-- Core 2 & Core 3 CPU residency audit (catch preemption of sensor cores)
SELECT s.cpu, t.name, ROUND(SUM(s.dur)/1e6, 2) AS run_ms
FROM sched s
JOIN thread t USING (utid)
WHERE s.cpu IN (2, 3) AND s.utid != 0
GROUP BY s.cpu, t.name
ORDER BY s.cpu, run_ms DESC;
```
