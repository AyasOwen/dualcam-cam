# Tiered Trace & Log Diagnostic Workflow (`attack-the-premise` + Evidence-First)

Reference companion for `jetson-argus-camx-dev`. Use this runbook for all live profiling, bug localization, and before/after verification.

---

## 1. Core Diagnostic Disciplines
1. **Instrument Before Optimizing**: Every hot path has one-hot `UMD_LOG_*` + `TRACE_MASK_*` (`common/include/cam_logmask.h`), `CAM_TRACE_SCOPE` / `CAM_TRACE_COUNTER`, and zero-cost-when-off `UMD_LOG_VERBOSE`.
2. **Orthogonal Tiering Only**: **NEVER** enable all `umdVerboseMask` + `traceMask` bits together (disk I/O breaks 60fps). Always restore `config/cam_override_settings.txt` + `GET /reload-config` in `finally:`.
3. **`.pftrace` vs `.json` Awareness**: Kernel ftrace (`systrace` -> `.pftrace`) has near-zero overhead (`CHI::ProcessResult` p95 `<0.35ms`). After a board reboot, unwritable `/sys/kernel/tracing/trace_marker` triggers JSON fallback (`cam_diag.sh trace`), adding ~`0.5–1.0ms` mutex jitter — check line 1 of `test_trace_perf.py` and prompt the user to run `sudo /home/aa/Camera/scripts/setup_perfetto.sh`.

---

## 2. Fast A/B Premise-Isolation Probes (`attack-the-premise`)

Run these zero-recompile live probes **before editing code** to prove which layer owns a symptom:

| Question | Live A/B Probe | Decision Rule |
| :--- | :--- | :--- |
| Pink/tint from CHI 3A or upstream ISP LSC? | `/3a-sync?mode=all` vs `/3a-sync?mode=off` + native `/capture-yuv` center vs 4-corner `R/G, B/G` | Still radial pink under `3A OFF` -> upstream ISP LSC/CRA mismatch, not CHI 3A. |
| Noise from sensor gain or LSC software stretch? | `/lsc?enable=0` vs `/lsc?black=0&sat=1.0` vs `/lsc?black=12&sat=1.28` on native NV12 | Quantify dark (`Y<55`) Laplacian std across all 3 before adding any denoiser. |
| Brightness mismatch from 3A math or FOV content? | Compare unaligned 70% box vs ORB-matched overlap pixels (`scripts/verify_native_iq.py`) | Large gap between unaligned vs matched -> FOV bias, not gain math. |
| Glare flicker from detector or render fence? | `/scene?glare=off` vs `auto` + `traceMask=0x10C4` (`FRAME_PIPE\|PIPELINE\|DRQ\|GLARE`) | Check `Glare::RemoveRoi` vs `SceneAnalysis_Fence` ordering in trace. |

---

## 3. Orthogonal Tiered Mask Matrix (`scripts/cam_tiered_verify.py`)

| Tier | Scope | `umdLogMask` (L1) | `umdVerboseMask` (L2) | `hal3EveryN` | `traceMask` | SLA / Audit Targets |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **T1** | Pipeline Baseline + HAL3 | `0x04001` | `0x00000` | `1` | `0x01D4` | `CAM0/CAM1/UMD ≈ 60.0 FPS`, `PulseMax < 0.5ms`, `ProcessRequest < 0.1ms`, `StreamDispatch < 1ms` |
| **T2** | Scene + Highlight AE + Tap-AE + 3A | `0x1C003` | `0x18000` | `60` | `0x0A14` | `SceneAnalyzer::Evaluate < 0.5ms`, `3ASyncMaster::Compute < 0.25ms`, `3A_Delta_Y/Cb/Cr` |
| **T3** | Glare ROI + SAT Anti-Ghost/Zoom | `0x24011` | `0x20010` | `60` | `0x141C` | `Glare::RemoveRoi < 2ms`, `SAT::AntiGhostBlend`, `SAT::RenderZoomJpeg` |
| **T4** | ZSL + AEB HDR + Native Capture | `0x44001` | `0x40000` | `60` | `0x2014` | Actual AEB EV error `<= 0.25 EV`, native `1280x720` NV12 & photo JPEG sizes |
| **LSC** | CAM1 Tele Inverse LSC *(ad-hoc)* | `0x84001` | `0x80000` | `60` | `0x469C` | `LSC_ApplyBgr_us` (`<3ms` @ `640x360`), `LSC_ApplyNv12_us`, `3ASyncMaster` unaffected |

---

## 4. Symptom -> Root-Cause Triage Table

| Symptom | Signals to Inspect | Proven Root Causes & Fixes |
| :--- | :--- | :--- |
| **60fps drop / `PulseMax > 0.5ms` under load** | `test_trace_perf.py` + 3-core CPU burn | Worker/HTTP/video threads preempting Cores 2/3 -> enforce `{0,1,4,5}` affinity; check `OnlineSpatialAligner` retry rate if `alignLocked=false`. |
| **`StreamDispatch` wait `> 1ms`** | `/drq-stats` (`blocker_dep_name`, `wait_dep_us`) | Never wait on HW IPC (`Slave3AIpc`) or `ZoomSatAlign`; wait ONLY on pure-CPU `Scene_EarlyFence`. |
| **`3ASyncMaster` latency `> 0.3ms`** | `traceMask=0x0280` (`DRQ\|3A`) | Per-pixel mutex lock or struct copy inside YUV sampler -> acquire immutable `std::shared_ptr<const LutData>` ONCE per frame. |
| **Photo HDR preview flash** | T4 `StillStream AEB got[...]` + preview Y trace | Require `setAeLock(true)`, order `{-1.5,+1.5,0.0}`, `SetAebSuspended(250ms)`, preview hold `180ms`. |
| **CAM1 LSC corner overshoot / NV12≠JPG** | Native `1280x720` NV12 vs `2560x720` `dual.jpg` | Align `Calibrate`, `CorrectYuvSampleFast`, `ApplyNv12ToCopy`, and OpenCV `ApplyBgr` to BT.601 studio-range (16..235) (`version=2` LUT); use `uint16_t` for Q8 `[0..256]` LUTs; run `ResetWbTrims()` + 220ms settle BEFORE calibration. |
| **3A Sync ON pinkish/magenta vs OFF dark** | Native NV12 `.meta.txt` (`isp_digital_gain`, `awb_gains`) across `ALL/AE_ONLY/OFF` + `/zoom` `alignLocked` | Unaligned `3A=ALL` copies Wide `awb.B` onto Tele despite ~5% lens spectral offset -> ensure `OnlineSpatialAligner` locks so `SampleAlignedOverlapYuv` learns & persists `wb_trim_r/b`; in `3A=OFF`, apply `teleStandaloneEvComp` (`+0.50 EV`) against bright upper wall metering. |
| **SAT Zoom FOV/axis jump, ghosting or sharpness pop** | `scripts/verify_zoom_continuity.py` & `scripts/test_zoom_sweep.py` (`stepMAD`, `LapStd`, `alignLocked`, `scale`) | Verify optical scale (`~2.45x` for 3.6mm, optional `stereoCalibPath` YAML); keep Sobel+color dilated parallax hard-rejection + high-pass detail injection in `BlendCenterFeatheredFusion` (zero foreground chair ghosting, base tone pinned to Wide) + independent Wide/Tele `p05` Shadow-Toe LUT. |
| **RSS / PSS creep or false `+100 MB` jump** | `sudo python3 scripts/cam_load_test.py` (`TotRSS` vs `TotPSS` via dual-process `smaps_rollup`) & `bash driver/scripts/tune_nvargus_mem.sh --check` | Always run with `sudo` (non-root falls back to `VmRSS` `+90~140 MB` Tegra NvMap inflation). Keep `SINGLE_WIDE` default (`satPowerSave=1`), `lazyStillStream=1`, `kNvBufRingSize=6`, `video_queue_=2`, `kZslHistoryDepth=2`, `CAM_ENABLE_GST_BACKEND=OFF`, `malloc_trim(0)` after HDR/`CloseAll`, and `tune_nvargus_mem.sh --install` (`CUDA_MODULE_LOADING=LAZY`, `MALLOC_ARENA_MAX=1`). |
| **5-core video `UMD_FrameDrop` or `S5` 1-frame `wideDrop`** | `cam_load_test.py --stress-cores 5` + UMD `[SYNC]` / `[HAL3][WARN]` | (a) `S9` 165 MB/s NV12 recording exhausting `NvBufSurface` ring -> keep `kNvBufRingSize=6` + `video_queue_=2` + `CHI_VideoRec` `SCHED_BATCH` + `KMD` `nice -5`; (b) 1-frame `+4..6ms` VI/Argus jitter near anti-phase `±8.33ms` -> keep `FrameSyncEngine` PLL relative-phase tracking (`\|delta - last_dt\| <= half_period && \|delta\| < period - 1.5ms`) and preserve `sens_ratio_`/`wb_trim_r/b_` across `3A OFF->ON`. |
| **Camera switch stalls `/zoom` or drops frames** | `cam_load_test.py` & `test_rapid_zoom_switch.py` (`MasterCam_Frame`, `SlaveCam_Active`, `SensorPowerMode`) | Run power transitions off-thread in `CHI_PowerCtrl` with `StandbyReady_Fence`; never cancel `WARMUP_TELE` on `12x` or `WARMUP_WIDE` on `1x`; use monotonic logical `master_frame_seq_` on `MasterCam_Frame`. Note: a 1-frame `~10ms` `Uninterruptible Sleep` on `nvargus-daemon`'s `CaptureSchedule` during cold sensor `Open()` is Tegra VI/ISP kernel power-domain reconfiguration, not a UMD lock bug. |
| **HAL3 stalls (`>15ms`) from `ZoomSatAlign`** | `/drq-stats` (`stalls`, `Hal3ResultJoin maxWaitDepMs`) | Heavy low-frequency nodes (`>3ms`, e.g., 20ms ORB `ZoomSatAlignNode`) MUST run as `NodePriority::BACKGROUND` + `detached=true` side-branch writing sticky `kPropSpatialAlignment` to `PropertyBus`, never inside 60Hz `Hal3ResultJoin.wait_fences`. |

---

## 5. 负载场景全功能测试与性能优化闭环工作流 (`encode-lessons-in-structure`)

所有公共 HTTP、配置热重载保护、Perfetto、UMD 日志切片、进程 RSS/PSS/CPU 采样与 `tegrastats` 功耗监控均统一封装在 `scripts/cam_debug_lib.py`（SSOT，禁止重复造轮子）。每次在负载场景下排查丢帧、压降内存或优化功耗时，严格按以下 5 阶段闭环执行：

### Phase 0: 压测前环境与基线预检
1. 确认 `config/cam_override_settings.txt` 处于干净默认值（`traceMask=0x0000`、`umdVerboseMask=0x00000`、`satPowerSave=1`、`lazyStillStream=1`、`sceneEvalHz=10`）。
2. 检查 `nvargus-daemon` 内存调优与历史 Swap：`bash /home/aa/Camera/driver/scripts/tune_nvargus_mem.sh --check`（若未安装或长期运行累积 `VmSwap > 10MB`，先由用户执行 `sudo bash /home/aa/Camera/driver/scripts/tune_nvargus_mem.sh --install` 刷新干净基线）。
3. 检查内核 Perfetto 写权限：若重启后 `/sys/kernel/tracing/trace_marker` 不可写，运行 `sudo /home/aa/Camera/scripts/setup_perfetto.sh`。

### Phase 1: 10 阶段 3 核 / 5 核全功能负载压测（含并发 MJPEG）
```bash
# 常规重负载基线（必须 sudo 以读取 nvargus-daemon 真实 smaps_rollup RSS/PSS）：
sudo python3 /home/aa/Camera/scripts/cam_load_test.py --stress-cores 3 --budget-mb 250 --compare /home/aa/Camera/logs/trace/load_baseline.json
# 极限 5 核抗抢占压测（目标 TotRSS/TotPSS < 250 MB、0/0/0 丢帧、0 DRQ Stall、11/11 功能 PASS）：
sudo python3 /home/aa/Camera/scripts/cam_load_test.py --stress-cores 5 --budget-mb 250 --compare /home/aa/Camera/logs/trace/load_baseline.json
```
10 阶段依次覆盖：`S1 单摄稳态` -> `S2 并发 MJPEG + /reload-config` -> `S3 1x→8x 缩放 + 快速拖拽` -> `S4 /main-cam 锁定 + /mode 双摄` -> `S5 3A Sync 三模式矩阵` -> `S6 Scene + Highlight-AE + Wide/Tele Tap-AE + Glare` -> `S7 Tele 逆 LSC` -> `S8 ZSL + Lazy-StillStream AEB HDR + AUTO 拍照` -> `S9 /capture-yuv + 60fps NV12 录像（自动清理临时录像）` -> `S10 自动冷却回 SINGLE_WIDE + Perfetto/Log 审计`。

### Phase 2: 按失败指标路由正交诊断（单流优先 -> 疑难自动升级 Log+Trace+代码三角定位）
> **联合分析入口**：明确单一错误/配置问题直接查 Log（省 Token）；纯基线帧率巡检可 `--log none` 仅看 Trace；凡遇丢帧原因不明、长尾抖动、`Runnable`/`D-state` 卡顿、核抢占或切摄/3A/同步疑难问题，**必须调用 `cam-trace-analysis` Skill**，执行 `python3 /home/aa/Camera/scripts/cam_trace_analyzer.py --latest --log auto --anomalies 5` 完成时间轴（`[B:boottime]`/`ClockSnapshot`）与线程（`[T:tid]`）双流对齐，并按日志输出的 `file:line` 代码指针用 `read_file` 回到源码核实后才能定责。

| 异常指标 | 定向掩码 / 工具 | 判据与根因定位 |
| :--- | :--- | :--- |
| **出现丢帧 (`wide/tele/umdDrops > 0`)** | `sudo python3 scripts/test_rapid_zoom_switch.py --duration 8 --trace-mask 0x05D4` + 查 `CAM0/1_Interval_us`、`PowerTransition_Active`、`UMD_FrameDrop` | 区分四类来源：(a) `PowerTransition_Active=1` 下 VI 停流瞬停；(b) 反相单帧亚周期抖动 -> 核对 FrameSync PLL 跟踪与 3A `OFF->ON` 光学比例保留；(c) 录像 `NvBuf` 溢出 -> 核对 `kNvBufRingSize=6` 与 `video_queue_=2`；(d) 线程被抢占 -> 核对 Core 2/3 独占与 `CHI_VideoRec` `SCHED_BATCH`。 |
| **总内存 >= 250 MB** | `umdLogMask |= 0x100000 (MEM)`、`traceMask = 0x81D4` + `sudo` 双进程 `smaps_rollup` + `tune_nvargus_mem.sh --check` | 先确认已用 `sudo`（无 `sudo` 虚高 `+90~140 MB`）；再分别核查 `camera_preview_app`（`<= 48 MB RSS`、`FramePool_Hits`、`CAM_ENABLE_GST_BACKEND=OFF`）与 `nvargus-daemon`（`lazyStillStream=1`、`CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1`、`VmSwap=0`）。 |
| **CPU% / 功耗偏高** | `python3 scripts/cam_flamegraph.py --target camera_preview_app --duration 5` | 用硬件 PMU `instructions:u` / `cycles:u` SVG 火焰图 + `tegrastats` (`VDD_CPU_GPU_CV` mW) 锁定 Top-5 函数（优先查 `malloc/free`、热循环除法、`SceneAnalyzer` 频次、每帧拷贝）。 |
| **某项业务功能 FAIL** | `scripts/cam_tiered_verify.py`（T2=3A/Scene、T3=Glare/Zoom、T4=Photo/HDR、LSC） | 单模块定向抓日志与 Trace，确认是否缺少 `ScopedDualLease`、参数边界越界或异步竞态。 |

### Phase 3: 单变量根因修复与结构固化
- 遵循 `attack-the-premise` -> `subtract-before-you-add` -> `fix-root-causes`：每次只改一个明确根因，优先在成熟 CamX/CHI 框架内外科手术式调整。
- 遵循 `encode-lessons-in-structure`：每个修好的负载 Bug 必须补进 `tests/test_camera_core.cpp` 或 `scripts/cam_load_test.py` 门禁断言。

### Phase 4: 交付门禁与周期磁盘清理
1. 回归全通过：`ctest` + `cam_load_test.py --stress-cores 3 --compare` + `cam_flamegraph.py` + 原生 `1280x720` NV12 校验（绝不用 `640x360` `/snapshot` 判画质）。
2. 验收通过后刷新 `logs/trace/load_baseline.json` 作为下一轮迭代基线，并清理历史日志/Trace/测试录像（仅保留活跃日志、最近 5 份 Trace/火焰图与 `load_baseline.json`）：
   ```bash
   ls -t /home/aa/Camera/logs/umd/cam_umd_*.log | tail -n +6 | xargs -r rm -f
   ls -t /home/aa/Camera/logs/trace/*.{pftrace,json,svg} 2>/dev/null | grep -v load_baseline.json | tail -n +6 | xargs -r rm -f
   ```
3. 执行 Self-Diff Audit（确认 `config/cam_override_settings.txt` 无残留调试掩码、无 `/tmp` 垃圾）并提交原子 Conventional Commit。

---

## 6. Evidence-First Completion Report Template (`show-me-your-work`)

Every verified fix/optimization reports concrete Before -> After numbers:
- **Unit Tests**: `ctest` pass/fail + new regression test name.
- **Native `1280x720` IQ**: `verify_native_iq.py` matched-pixel `Y/Cb/Cr` or corner `R/G, B/G` Before vs After + Visual QA verdict (subagent text summary).
- **Live Trace SLA**: `CAM0/CAM1/UMD` FPS & delivery%, target slice `avg/p95/max`, `StreamDispatch` exec, `OVERALL SLA RESULT: PASS` (plus 3-core storm result if threading/perf changed).
- **Footprint**: `camera_preview_app` `avg_CPU%`, `RSS/PSS/Private_Dirty` from `smaps_rollup`.
- **Offline Bundle (when debugging)**: `bash scripts/cam_diag.sh grab-kmd && sudo bash scripts/cam_diag.sh systrace 5 0x81D4 && bash scripts/cam_diag.sh dump`.
