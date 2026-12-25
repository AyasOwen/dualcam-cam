# Dual-IMX219 性能与内存基线（PERF_BASELINE）

> 本文档为 `/home/aa/Camera` 的**唯一性能、功耗与内存基线（SSOT）**。所有内存度量均以 `sudo` 下双进程（`camera_preview_app + nvargus-daemon`）`smaps_rollup` 为准；非 `sudo` 的 `VmRSS` 会虚高 `+90~140 MB`，不作为有效口径。

---

## 1. 红线目标与门限

| 维度 | 红线目标 / 门限 | 口径说明 |
| :--- | :--- | :--- |
| **实时帧率** | `60.0 fps` 稳态、`0/0/0` 丢帧 | `CHI::ProcessRequest < 0.1 ms`，`CamPipeline::Dispatch < 1 ms`，`55 ms` CRM 短路 |
| **单摄内存（`SINGLE_WIDE`）** | `TotRSS < 180 MB` / `TotPSS < 160 MB` | `sudo` 双进程 `smaps_rollup` |
| **双摄峰值（历史静态目标，`DUAL_SYNC`）** | `TotRSS <= 205 MB` / `TotPSS <= 185 MB` | `AppRSS <= 48 MB`（历史静态目标，非现行压测硬门限） |
| **CI 压测防泄漏门限（现行硬门限）** | `scripts/cam_load_test.py --budget-mb 250` | 10 阶段压测现行 `250 MB` 硬门限（含 `96616ca` 5 核峰值 `227.8 MB`；全项 SLA PASS + Perfetto `--strict` `22 ms` 0 违规） |

---

## 2. 最新 3 核 `zero-drop --strict` 标准基线（`AyasOwen/item10-zero-drop` `d242915`，2026-12-25）

对应实机 QA 记录 `qa_d242915.json` / `load_report_20261225_133601.json`（`stress_cores=3`，`ram_budget_mb=250.0`，`--check-video-iq`，耗时 `40.88 s`）：

- **SLA 与零丢帧**：**`21/21` SLA 检查项全绿**（`12/12` 功能项全绿）、**`0/0/0` 丢帧**（`delta_wide_drops=0`、`delta_tele_drops=0`、`delta_umd_drops=0`、`delta_drq_stalls=0`）；`umd_errors=0`、`umd_req_id_neg1=0`、`umd_libargus_frame_gaps=0`。
- **Perfetto `--strict`（`gap_thresh_ms=22.0`）**：**PASS（`0` 违规）**；`CAM0_Wide_Frame` / `MasterCam_Frame` / `UMD_FrameOut` / `LocalPreview_Frame` 全链路稳态 `60.0 fps`（gap max 分别为 `17.55 / 17.54 / 17.54 / 17.92 ms`）。
- **Perfetto 关键路径切片**：`CHI::ProcessRequest avg 0.018 ms`（max `0.066 ms`）、`CHI::ProcessResult avg 0.068 ms`（max `0.100 ms`）、`CamPipeline::Dispatch avg 0.014 ms`（max `0.033 ms`）、`FrameSync::Evaluate avg 0.014 ms`（max `0.017 ms`）。
- **内存足迹（`sudo` 双进程 `smaps_rollup`）**：
  - `S1_SingleWideIdle`：`TotRSS 142.4 MB`（`TotPSS 123.7 MB`，`AppRSS 37.6 MB`），`60.1 fps`
  - 峰值：`Peak TotRSS 197.3 MB`（`S3_SatZoomAndRapid`）、`Peak TotPSS 174.8 MB`（`S9_NativeYuvAndVideo`）
  - `S10_CooldownSingleWide`：`TotRSS 186.7 MB`（`TotPSS 164.6 MB`，`AppRSS 80.9 MB`），`60.0 fps`
- **拍照与整机功耗**：`S8` `ZSL 15.8 ms`、`HDR_AEB 242.2 ms`、`AUTO 12.7 ms`；`tegrastats`（64 samples）：`VDD_IN avg 8833.3 mW`（max `9393 mW`）、`VDD_CPU_GPU_CV avg 3508.4 mW`、`VDD_SOC avg 2727.8 mW`。
- **原生 1280x720 NV12 IQ 与视频 IQ**：
  - `scripts/verify_native_iq.py --check-photo`：**PASS**（matched-object 亮度差均在 `±5.0 Y` 内）
  - `scripts/verify_zoom_continuity.py`：**PASS**
  - Video IQ（`--check-video-iq`，`S3/S5/S9` 共 283 帧）：**PASS**（`purple_pulse=0`、`color_cast=0`、`luma_jump=0`、`seam_tearing=0`）

> 历史对比参考：上一版 3 核标准基线（`main` `c614294`，2026-12-23，`logs/trace/load_baseline.json`）为 `13/13 SLA PASS`、`0/0/0` 丢帧、`S1 TotRSS 140.9 MB` / 峰值 `176.4 MB` / `S10 155.3 MB`、`VDD_IN avg 8741.6 mW`。

---

## 3. 最新 5 核 `zero-drop --strict` 高压压测快照（`AyasOwen/item10-zero-drop` `d242915`，2026-12-25）

对应实机 QA 记录 `qa_d242915.json` / `load_report_20261225_133640.json`（`stress_cores=5`，`ram_budget_mb=250.0`，耗时 `31.66 s`，与 3 核同进程连续运行）：

- **SLA 与零丢帧**：**`20/20` SLA 检查项全绿**（`12/12` 功能项全绿）、**`0/0/0` 丢帧**（`delta_wide_drops=0`、`delta_tele_drops=0`、`delta_umd_drops=0`、`delta_drq_stalls=0`）；`umd_errors=0`、`umd_req_id_neg1=0`、`umd_libargus_frame_gaps=0`。
- **Perfetto `--strict`（`gap_thresh_ms=22.0`）**：**PASS（`0` 违规）**；`CAM0_Wide_Frame` / `MasterCam_Frame` / `UMD_FrameOut` / `LocalPreview_Frame` 全链路稳态 `60.0 fps`（gap max 分别为 `18.88 / 18.90 / 18.90 / 18.97 ms`）；切片 `CHI::ProcessRequest avg 0.018 ms`（max `0.054 ms`）、`CHI::ProcessResult avg 0.067 ms`（max `0.090 ms`）、`CamPipeline::Dispatch avg 0.014 ms`（max `0.033 ms`）、`FrameSync::Evaluate avg 0.015 ms`（max `0.025 ms`）。
- **内存足迹与拍照**：`Peak TotRSS 227.8 MB` / `Peak TotPSS 199.3 MB`（`S3_SatZoomAndRapid`，`< 250 MB` 预算），`S10_CooldownSingleWide` 回落至 `TotRSS 180.9 MB` / `TotPSS 159.5 MB`；`S8` `ZSL 14.9 ms`、`HDR_AEB 234.6 ms`、`AUTO 13.5 ms`。
- **整机功耗（`tegrastats`，61 samples）**：`VDD_IN avg 10001.5 mW`（max `10381 mW`）、`VDD_CPU_GPU_CV avg 4641.0 mW`、`VDD_SOC avg 2745.7 mW`。

---

## 4. 关键优化里程碑

| 里程碑 | 核心机制 | 实测收益 |
| :--- | :--- | :--- |
| **4GB 边缘内存治理** | `CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1`、Lazy-StillStream | 降低 `nvargus-daemon` 占用；单摄 `TotRSS 140.9–142.4 MB`、双摄峰值受控在 `< 250 MB` 门限内 |
| **RT 调度与零丢帧（`336cf20` / `da00d7c`）** | `SCHED_FIFO` + `RLIMIT_NICE` 回退 + `nvargus-daemon`/DRQ 调度协调 + 自适应 `FrameSync` SOF 抖动吸收 + `55 ms` CRM 短路 | 3 核/5 核压测均保持 `60.0 fps`、`0/0/0` 丢帧 |
| **SAT 闭环对齐与零拷贝场景（`0243ede`）** | 跨 SAT 接力与 `2.85x–4.0x` 全分辨率 Tele 暗部 `p05` 闭环对齐、`BACKLIGHT`/`NIGHT` 零拷贝场景检测 | `verify_zoom_continuity` `p05=+4.0` PASS；`verify_native_iq` 全绿 |
| **Item 10 零丢帧与 `--strict` 门禁（`d242915`）** | 中途 warm-up 卡顿自愈 + sub-period/mild 抖动解耦 + `ZoomSatController` 只读 DMA-BUF 防踩踏 + `LocalPreview` 60fps 全链路与 Perfetto `--strict`（`22 ms`）门禁 | 3 核（21/21）与 5 核（20/20）压测均 `0/0/0` 丢帧、`--strict` 0 违规；`Native IQ` / `Zoom Continuity` / `Video IQ` 全绿 |

---

## 5. 基线刷新规则

1. 任何涉及 Buffer、ISP、3A、对齐、LSC、渲染或线程调度的修改，合入前必须依次通过：
   - `python3 scripts/test_trace_perf.py --capture 5`
   - `python3 scripts/verify_native_iq.py`
   - `python3 scripts/verify_zoom_continuity.py`
   - `sudo python3 scripts/cam_load_test.py --budget-mb 250`（或带 `--stress-cores` 的压测）
2. 禁止在 640x360 `/snapshot` 上主观判定画质，禁止用非 `sudo` `VmRSS` 刷新内存基线。
3. 仅当全部回归通过且数据稳定可复现时，同步更新本文档与本地 `logs/trace/load_baseline.json`。
