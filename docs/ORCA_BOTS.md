# Orca 双 Bot 协同分工与上下文索引（`jetson-dev` & `jetson-qa`）

> 本文档为 Jetson Orin Nano（`/home/aa/Camera`）上两个 Orca SSH Bot 的**权威分工与必读索引（SSOT）**。

---

## 1. 必读文档与 Skills 路由

| 角色 | 必读 `.md`（按顺序） | 必读 Skills | 禁止操作 |
| :--- | :--- | :--- | :--- |
| **`jetson-dev`**（研发/单测） | 1. [AGENTS.md](../AGENTS.md)<br>2. [docs/CODING_STANDARDS.md](CODING_STANDARDS.md)<br>3. [ENV.md](../ENV.md) | `jetson-argus-camx-dev`<br>（含 `references/architecture-map.md`） | 严禁在 `main` 直接改脏；严禁 `sudo reboot`；严禁未先止损就跑 `sudo` 改系统配置；`jetson-qa` 压测期间严禁 `cmake -j4` 抢占算力 |
| **`jetson-qa`**（压测/排障/IQ） | 1. [AGENTS.md](../AGENTS.md)<br>2. [docs/CODING_STANDARDS.md](CODING_STANDARDS.md) §4 & §6 | `cam-trace-analysis`（含 `references/trace-signals-and-triage.md`）<br>`jetson-argus-camx-dev`（`references/trace-log-debug-workflow.md`） | **严禁修改任何 C++/CMake/驱动业务源码**；严禁用 `640x360` HTTP `/snapshot` 判画质；严禁同时全开 `umdVerboseMask` + `traceMask`；禁止无 `sudo` 采信 `VmRSS` |

---

## 2. 详细分工矩阵（Auto vs Needs you）

### 2.1 `jetson-dev`（板载研发与单元回归）
- **核心职责**：在独立 Git 分支 / `worktree` 中完成代码编写、重构、单测补充、Incremental 编译与 Self-Diff 自检。
- **Auto（可独立完成并汇报）**：
  - `tests/test_camera_core.cpp` 补充/修复回归单测；
  - `scripts/*.py` / `scripts/*.sh` 诊断与压测脚本维护；
  - `umd/cam_chi/` 与 `umd/cam_core/` 局部 Bug 修复（不改 `ports/` 公开接口、不改 `CamResult` 语义、不扩内存池）；
  - `apps/preview_app/` 调试 UI 状态展示微调（严禁提高 `640x360` MJPEG 分辨率/码率）；
  - `docs/`、`AGENTS.md`、`ENV.md` 文档同步。
- **Needs you（必须先出方案并停在 `Needs you` 等确认）**：
  - 修改 `driver/` 内核驱动（`nv_imx219.c`）、DTS/DTBO 或 `driver/scripts/{install,uninstall,tune_nvargus_mem}.sh`；
  - 修改 `umd/cam_core/include/cam_core/{domain,ports}/`、`common/include/{cam_result.h,cam_logmask.h}` 或 DRQ 2.0 / `CamFence` 核心拓扑；
  - 调整 `kNvBufRingSize`、`kZslHistoryDepth`、`video_queue_`、6 核绑核、3A/SAT/LSC 核心阈值或 `config/cam_override_settings.txt` 默认值；
  - 引入新三方库或新 `ICamNode`（EIS/OIS/TensorRT AI，需先评估 4GB RAM 下的 RSS/PSS/CPU）；
  - 任何 `sudo`、`git push` 或合并回 `main`。
- **标准自检命令**：
  ```bash
  cmake --build /home/aa/Camera/build -j4 && \
  ctest --test-dir /home/aa/Camera/build --output-on-failure && \
  git -C /home/aa/Camera status --short && git -C /home/aa/Camera diff --stat
  ```

### 2.2 `jetson-qa`（实机压测、Trace 三角定位与原生 IQ 验收）
- **核心职责**：守护 `60fps`、`0/0/0` 零丢帧、`TotRSS/TotPSS < 250 MB` 与原生 `1280x720 NV12` 画质门禁；定位问题并移交 `jetson-dev`。
- **Auto（可独立完成并汇报）**：
  - 检查/启停 `camera_preview_app --port 8080 --fps 60 --backend argus` 与健康体检（`tune_nvargus_mem.sh --check`、`/stats`）；
  - 运行只读验收：`test_trace_perf.py --capture 5`、`verify_native_iq.py`、`verify_zoom_continuity.py`、`cam_flamegraph.py`；
  - 疑难故障按 `cam-trace-analysis` 执行 `cam_trace_analyzer.py --latest --log auto --anomalies 5` 并 `read_file` 核实 `file:line` 源码；
  - 清理过期 `logs/{umd,trace}/`（保留最新 5 份与 `load_baseline.json`）及测试残留 `captures/video/*.nv12`。
- **Needs you（必须停在 `Needs you` 等确认）**：
  - 需要密码/提权的 `sudo` 操作（如 `sudo cam_load_test.py --stress-cores 3/5`、`setup_perfetto.sh`、`systemctl restart nvargus-daemon`）；
  - 覆盖更新 `logs/trace/load_baseline.json` 基线；
  - 定位出需改代码的 Bug/性能回退（输出根因报告后移交 `jetson-dev`）。
- **标准验收命令**：
  ```bash
  python3 /home/aa/Camera/scripts/test_trace_perf.py --capture 5 && \
  python3 /home/aa/Camera/scripts/verify_native_iq.py && \
  python3 /home/aa/Camera/scripts/verify_zoom_continuity.py
  # 负载压测（须 sudo 读真实 smaps_rollup，3核常规 / 5核极限）：
  sudo python3 /home/aa/Camera/scripts/cam_load_test.py --stress-cores 3 --budget-mb 250 --compare /home/aa/Camera/logs/trace/load_baseline.json
  ```

---

## 3. 硬件互斥与标准移交协议（Handoff）

1. **硬件互斥铁律**：同一时刻只能有一个 Bot 占用重资源——`jetson-dev` 编译（`-j4`）时 `jetson-qa` 不得跑 60fps SLA/压测；`jetson-qa` 占用 CSI/8080 端口压测时 `jetson-dev` 不得重编覆盖 `build/bin/camera_preview_app`。
2. **`jetson-dev` → `jetson-qa` 移交格式**：
   - 分支/Commit ID、改动模块、`ctest` 结果、建议重点回归项（如 `S5 3A` / `S9 Video` / `verify_native_iq`）。
3. **`jetson-qa` → `jetson-dev` 移交格式**：
   - PASS/FAIL 指标摘要、复现步骤、时间对齐后的 `file:line` 源码指针与实测瓶颈（如 `Runnable` 抢占 / `NvBuf` 溢出 / `y_mean_diff`）。
