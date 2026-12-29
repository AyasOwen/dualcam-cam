# Dual-IMX219 性能与内存基线（PERF_BASELINE）

> 本文档为 `/home/aa/Camera` 的**唯一性能、功耗与内存基线（SSOT）**。所有内存度量均以 `sudo` 下双进程（`camera_preview_app + nvargus-daemon`）`smaps_rollup` 为准；非 `sudo` 的 `VmRSS` 会虚高 `+90~140 MB`，不作为有效口径。

---

## 1. 红线目标与门限

| 维度 | 红线目标 / 门限 | 口径说明 |
| :--- | :--- | :--- |
| **实时帧率** | `60.0 fps` 稳态、`0/0/0` 丢帧 | `CHI::ProcessRequest < 0.1 ms`，`CamPipeline::Dispatch < 1 ms`，`55 ms` CRM 短路 |
| **单摄内存（`SINGLE_WIDE`）** | `TotRSS < 180 MB` / `TotPSS < 160 MB` | `sudo` 双进程 `smaps_rollup` |
| **双摄峰值（历史静态目标，`DUAL_SYNC`）** | `TotRSS <= 205 MB` / `TotPSS <= 185 MB` | `AppRSS <= 48 MB`（历史静态目标，非现行压测硬门限） |
| **CI 压测防泄漏门限（现行硬门限）** | `scripts/cam_qa_gate.py` / `scripts/cam_load_test.py`（默认 `--budget-mb 200`）与 `scripts/cts_runner.py`（`ci_pss_budget_mb=200.0`） | 10 阶段 3 核/5 核压测与 CTS 内存门限统一为 **`< 200 MB`**（`ce038a1` 实测 Peak PSS `158.0 / 169.3 MB`），为后续 **EIS / AI Node** 预留内存空间；要求全项 SLA PASS + Perfetto `--strict` `22 ms` 0 违规 |
| **`1x <-> 8x` 温 Standby 切换** | 总接管 `189~205 ms` + 精确 `4` 帧 FUSION | `0/0/0` 丢帧、Standby 期 `0.0 fps`（释放 8 个 NvBuf 槽位）、`/zoom < 30 ms`、`tsc=1` |

---

## 2. 最新 3 核 / 5 核 QA Gate 标准基线（`AyasOwen/item14-standby-zoom` `ce038a1`，2026-12-27）

对应实机 QA 记录 `qa_gate_20261227_145050.json` / `qa_ce038a1.json`（`python3 scripts/cam_qa_gate.py --budget-mb 200`，Run #2 全绿 PASS，日间环境）：

- **3 核压测（`load_report_20261227_145127.json`，`--check-video-iq`）**：
  - **内存足迹（`sudo` 双进程 `smaps_rollup`，`< 200 MB` 门限）**：**Peak PSS `158.0 MB`**、`S8 156.2 MB`、**`S10 153.6 MB`**（Run #1 对照：Peak `163.2 MB` / `S10 147.1 MB`）。
  - **零丢帧与日志健康**：全段 **`0/0/0` 丢帧**（`W/T/U`）；`UMD Log: ERR=0`、`req_id=-1=0`、`DEADLINE=0`、`TIMEOUT_CONT=0`；HW TSC SOF `tsc=1`（`tsc=0` 为 `0`）。
  - **Perfetto `--strict`（`gap_thresh_ms=22.0`）**：**PASS（`0` 违规，`gap_max=17.85 ms`）**；`UMD_LogWriter` 异步日志生效（`maxRender=14.74 ms`）；`/zoom` `HTTP_Worker` 最大延迟 **`9.29 ms`**（`< 30 ms`）。
  - **拍照与全链路画质**：`S8` `ZSL 15.2 ms`、`HDR_AEB 226.9 ms`；`verify_native_iq.py`（1280x720 NV12）**PASS**、`verify_zoom_continuity.py` **PASS**、Video IQ（`S3/S5/S9`）**PASS**（`S3 luma_jump=0`、`S5/S9 color_cast=0`、`purple_pulse=0`、`seam_tearing=0`）。
- **5 核高压压测（`load_report_20261227_145209.json`）**：
  - **内存足迹（`sudo` 双进程 `smaps_rollup`，`< 200 MB` 门限）**：**Peak PSS `169.3 MB`**、`S8 157.4 MB`、**`S10 149.8 MB`**（Run #1 对照：Peak `164.7 MB` / `S10 146.5 MB`）。
  - **零丢帧与 Perfetto `--strict`**：全段 **`0/0/0` 丢帧**；`UMD Log: ERR=0`、`req_id=-1=0`、`DEADLINE=0`；Perfetto `--strict` **PASS（`0` 违规，`gap_max=18.41 ms`）**；`/zoom` `HTTP_Worker` 最大延迟 **`10.80 ms`**（`< 30 ms`）；`S8` `ZSL 22.5 ms`、`HDR_AEB 229.7 ms`；`tsc=1`（9/9）。

> - **当前主线状态（PR1 `c6dcec8` / PR2 `a59ed34` / Item 22 `ae0c5a3` / Item 24 `3ecfe70`）**：实机 3/5 核完整压测快照仍以 `ce038a1` 为准（能力增量见第 4 节里程碑）；本地 `logs/trace/load_baseline.json` 仍为 `2026-12-23` 旧基线，待后续授权 `sudo` 实机回归时刷新。
> - **历史对照**：`item10` `d242915`（2026-12-25）3/5 核 Peak TotPSS `174.8 / 199.3 MB`、`gap_max 17.92 / 18.97 ms`、`VDD_IN avg 8833.3 / 10001.5 mW`、`ProcessRequest avg 0.018 ms`、`Dispatch avg 0.014 ms`；早期 `c614294`（2026-12-23）3 核 `S1 TotRSS 140.9 MB` / 峰值 `176.4 MB` / `VDD_IN avg 8741.6 mW`。

---

## 3. `1x <-> 8x` 温 Standby 唤醒与 4 帧 FUSION 基线（`ce038a1`，2026-12-27）

对应实机专项回归 `cam_trace_20261227_144805.json` / `cam_umd_20261227_144805.log`（`UMD_LogWriter` 1 线程 + `HTTP_Worker` 4 线程池，全段 `tsc=1`）：

- **温 Standby 总接管（`/zoom` -> 新摄接管）**：**`189.38 ms`（`1x -> 8x`）/ `205.06 ms`（`8x -> 1x`）**（稳定落在 `189~205 ms` 基线区间）。
- **唤醒分段拆解**：温唤醒 `Open` `3.55 ms`（WIDE，`Resume=3.50 ms`）/ `4.47 ms`（TELE，`Resume=4.40 ms`）；Warm-up `3 帧 (110.7 ms)`（WIDE）/ `2 帧 (101.6 ms)`（TELE）；`SetPowerMode` `114.47 ms`（`8x -> 1x`）/ `107.58 ms`（`1x -> 8x`）。
- **4 帧 FUSION 与 Shadow 3A**：全部 5 次 `1x <-> 8x` 强制快切均精确输出 **`4` 帧 FUSION**（`MasterCam_Source=1`，`47.86..51.70 ms`）；`TELE Frame#0` 直接继承 Shadow 3A；`/zoom` 响应 `1.32..2.22 ms`。
- **Cooldown 退单流与零丢帧**：`EnterStandby` WIDE `78.84 ms` / TELE `81.18 ms`（`freed_nvbuf_slots=8`）；Standby 期闲置摄 `0` 帧/`0.0 fps`；全段 `UMD_FrameDrop=0`、`drops=0/0/0`、活跃摄 `> 25 ms` WARN 为 `0`。

---

## 4. 关键优化里程碑

| 里程碑 | 核心机制 | 实测收益 |
| :--- | :--- | :--- |
| **4GB 边缘内存治理** | `CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1`、Lazy-StillStream | 降低 `nvargus-daemon` 占用；单摄 `TotRSS 140.9–142.4 MB`、双摄峰值收敛至 `< 200 MB` 现行硬门限内 |
| **RT 调度与零丢帧（`336cf20` / `da00d7c`）** | `SCHED_FIFO` + `RLIMIT_NICE` 回退 + `nvargus-daemon`/DRQ 调度协调 + 自适应 `FrameSync` SOF 抖动吸收 + `55 ms` CRM 短路 | 3 核/5 核压测均保持 `60.0 fps`、`0/0/0` 丢帧 |
| **SAT 闭环对齐与零拷贝场景（`0243ede`）** | 跨 SAT 接力与 `2.85x–4.0x` 全分辨率 Tele 暗部 `p05` 闭环对齐、`BACKLIGHT`/`NIGHT` 零拷贝场景检测 | `verify_zoom_continuity` `p05=+4.0` PASS；`verify_native_iq` 全绿 |
| **Item 10 零丢帧与 `--strict` 门禁（`d242915`）** | 中途 warm-up 卡顿自愈 + sub-period/mild 抖动解耦 + `ZoomSatController` 只读 DMA-BUF 防踩踏 + `LocalPreview` 60fps 全链路与 Perfetto `--strict`（`22 ms`）门禁 | 3 核（21/21）与 5 核（20/20）压测均 `0/0/0` 丢帧、`--strict` 0 违规；`Native IQ` / `Zoom Continuity` / `Video IQ` 全绿 |
| **Item 14 温 Standby、异步日志与 `< 200 MB` 收敛（`ce038a1`）** | `stopRepeat` 温 Standby + 0-slot DMA-BUF 释放 + Shadow 3A 继承 + 5.5s Cooldown & 4 帧 FUSION + VI5 HW TSC SOF + `MADV_DONTNEED` HDR 页回收 + `UMD_LogWriter` 异步日志 & 4 线程 `HTTP_Worker` | 3 核/5 核 Peak PSS 降至 `158.0 / 169.3 MB`（S10 `153.6 / 149.8 MB`），CI 门限收敛至 `< 200 MB`；`1x<->8x` 温 Standby `189~205 ms` + 4 帧 FUSION、`0/0/0` 丢帧、`DEADLINE=0` |
| **PR1 / PR2：异步录影、模块化 CTS 与纯 C11 SDK（`c6dcec8` / `a59ed34`）** | 非阻塞 `StopRecording`（`RECORDING -> REC_FINALIZING -> REC_IDLE`）、6 阶段 CTS（`scripts/cts_runner.py` + `scripts/cts/`）、`libcam_sdk.so`（`cam_sdk/` + `common/include/cam_sdk.h` 定长 NV12 借用池） | 录影停止热路径解耦；CTS 阈值统一 SSOT（`< 200 MB`）；C11 ABI 17 符号零 C++ 泄漏 |
| **Item 22 & 24：6 核精细隔离与按需队列诊断（`ae0c5a3` / `3ecfe70`）** | `CHI_PrevRender={1}`、`DRQ_Worker*={0,4,5}`（`BACKGROUND` 收窄 `{4,5}`）、无锁 `GetOutputPrefix`、8MB 录影错峰、双摄 3A FOV-ROI 对齐；按需 `UMD_LOG_BUFQ_DIAG` / `TRACE_MASK_BUFQ_DIAG` | 消除录影停止阻塞与 Core 1 预览抢占；常态零开销保留节点级队列/池可观测能力 |

---

## 5. 基线刷新规则

1. 任何涉及 Buffer、ISP、3A、对齐、LSC、渲染或线程调度的修改，合入前必须依次通过：
   - `python3 scripts/test_trace_perf.py --capture 5`
   - `python3 scripts/verify_native_iq.py`
   - `python3 scripts/verify_zoom_continuity.py`
   - `python3 scripts/cam_qa_gate.py`（默认 `--budget-mb 200`；或 `sudo python3 scripts/cam_load_test.py`）与 `python3 scripts/cts_runner.py --all`
2. 禁止在 640x360 `/snapshot` 上主观判定画质，禁止用非 `sudo` `VmRSS` 刷新内存基线。
3. 仅当全部回归通过且数据稳定可复现时，同步更新本文档与本地 `logs/trace/load_baseline.json`。
