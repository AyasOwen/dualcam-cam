# Dual-IMX219 性能与内存基线（PERF_BASELINE）

> 本文档为 `/home/aa/Camera` 的**唯一性能、功耗与内存基线（SSOT）**。所有内存度量均以 `sudo` 下双进程（`camera_preview_app + nvargus-daemon`）`smaps_rollup` 为准；非 `sudo` 的 `VmRSS` 会虚高 `+90~140 MB`，不作为有效口径。

---

## 1. 红线目标与门限

| 维度 | 红线目标 / 门限 | 口径说明 |
| :--- | :--- | :--- |
| **实时帧率** | `60.0 fps` 稳态、`0/0/0` 丢帧 | `CHI::ProcessRequest < 0.1 ms`，`CamPipeline::Dispatch < 1 ms`，`55 ms` CRM 短路 |
| **单摄内存（`SINGLE_WIDE`）** | `TotRSS < 180 MB` / `TotPSS < 160 MB` | `sudo` 双进程 `smaps_rollup` |
| **双摄峰值（`DUAL_SYNC`）** | `TotRSS <= 205 MB` / `TotPSS <= 185 MB` | `AppRSS <= 48 MB` |
| **CI 压测防泄漏门限** | `scripts/cam_load_test.py --budget-mb 250` | 10 阶段压测硬门限（13/13 SLA PASS） |

---

## 2. 最新 3 核标准基线（`main` `c614294`，2026-12-23）

对应实机记录 `logs/trace/load_baseline.json`（`stress_cores=3`，`ram_budget_mb=250.0`）：

- **SLA 与丢帧**：**`13/13 SLA PASS`**，`0/0/0` 丢帧（`delta_wide_drops=0`、`delta_tele_drops=0`、`delta_umd_drops=0`、`delta_drq_stalls=0`）。
- **内存足迹（`sudo` 双进程 `smaps_rollup`）**：
  - `S1_SingleWideIdle`：`TotRSS 140.9 MB`（`TotPSS 126.4 MB`，`AppRSS 33.2 MB`），`60.1 fps`
  - 峰值（`S4_MainCamAndMode` / `S7_TeleLscControl`）：`TotRSS 176.4 MB`（`TotPSS 156.5 MB`，`AppRSS 47.8 MB`）
  - `S10_CooldownSingleWide`：`TotRSS 155.3 MB`（`TotPSS 139.2 MB`，`AppRSS 42.8 MB`），`60.0 fps`
- **整机功耗（`tegrastats`，55 samples）**：`VDD_IN avg 8741.6 mW`（max `9432 mW`）、`VDD_CPU_GPU_CV avg 3479.8 mW`、`VDD_SOC avg 2700.1 mW`。
- **Perfetto 关键路径**：`CAM0_Wide_Frame 60.0 fps` / `UMD_FrameOut 60.0 fps`；`CHI::ProcessRequest avg 0.009 ms`（max `0.037 ms`）、`CHI::ProcessResult avg 0.058 ms`（max `0.341 ms`）、`CamPipeline::Dispatch avg 0.006 ms`（max `0.042 ms`）、`FrameSync::Evaluate avg 0.016 ms`（max `0.033 ms`）。
- **原生 1280x720 NV12 IQ**：`scripts/verify_native_iq.py` 全绿；`scripts/verify_zoom_continuity.py` `p05=+4.0` PASS。

---

## 3. 5 核高压压测快照（`0243ede`）

- **SLA 与丢帧**：**`13/13 PASS`**、`0/0/0` 丢帧。
- **内存与功耗**：`Peak RSS 128.8 MB`、`VDD_IN avg 10105.5 mW`、`ExecuteJob 404.6 ms`。

---

## 4. 关键优化里程碑

| 里程碑 | 核心机制 | 实测收益 |
| :--- | :--- | :--- |
| **4GB 边缘内存治理** | `CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1`、Lazy-StillStream | 降低 `nvargus-daemon` 占用；单摄 `TotRSS 140.9 MB`、双摄峰值 `176.4 MB` |
| **RT 调度与零丢帧（`336cf20` / `da00d7c`）** | `SCHED_FIFO` + `RLIMIT_NICE` 回退 + `nvargus-daemon`/DRQ 调度协调 + 自适应 `FrameSync` SOF 抖动吸收 + `55 ms` CRM 短路 | 3 核/5 核压测均保持 `60.0 fps`、`0/0/0` 丢帧 |
| **SAT 闭环对齐与零拷贝场景（`0243ede`）** | 跨 SAT 接力与 `2.85x–4.0x` 全分辨率 Tele 暗部 `p05` 闭环对齐、`BACKLIGHT`/`NIGHT` 零拷贝场景检测 | `verify_zoom_continuity` `p05=+4.0` PASS；`verify_native_iq` 全绿 |

---

## 5. 基线刷新规则

1. 任何涉及 Buffer、ISP、3A、对齐、LSC、渲染或线程调度的修改，合入前必须依次通过：
   - `python3 scripts/test_trace_perf.py --capture 5`
   - `python3 scripts/verify_native_iq.py`
   - `python3 scripts/verify_zoom_continuity.py`
   - `sudo python3 scripts/cam_load_test.py --budget-mb 250`（或带 `--stress-cores` 的压测）
2. 禁止在 640x360 `/snapshot` 上主观判定画质，禁止用非 `sudo` `VmRSS` 刷新内存基线。
3. 仅当全部回归通过且数据稳定可复现时，同步更新本文档与本地 `logs/trace/load_baseline.json`。
