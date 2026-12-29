# Dual-IMX219 实时双摄计算摄影平台（Jetson Orin Nano）

> 面向 **Jetson Orin Nano (4GB)** 的双摄实时计算摄影与视频管线：自研 **KMD/DTBO → 零拷贝内存管线 → DRQ 3.0 DAG → 双摄 3A / SAT 连续变焦 → 纯 C11 `libcam_sdk.so` → Perfetto 全栈剖析**，在 4GB RAM 与无 NVENC 约束下实现 **60fps 零丢帧**与 **`1x–8x` 连续变焦**。实测基线见 [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md)。

---

## 核心能力与架构特性

- **六边形分层、纯 C11 SDK 与 DRQ 3.0**：`driver/` → `libcam_kmd_sync.so` → `libcam_core.so` → `libcam_chi.so` → `libcam_sdk.so`（`common/include/cam_sdk.h`）→ `camera_preview_app` 严格向内依赖；算法以 `ICamNode` 经 `NodeFactory`/`PipelineTopology` 编排（见 [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md)）。
- **60fps 零拷贝硬实时**：只读 `NvBufSurface` Ring + `dmabuf_fd` 零拷贝、`SCHED_FIFO`（`RLIMIT_NICE` 回退）、VI5 HW **TSC SOF**、自适应 FrameSync PLL、`UMD_LogWriter` 异步日志、4 线程 `HTTP_Worker`、异步非阻塞录影收尾与 `55ms` CRM 短路。
- **双摄计算摄影与预览分层**：双摄 3A Sync、CAM1 逆向 LSC、`BACKLIGHT`/`NIGHT` 零拷贝场景检测、Glare、Lazy-StillStream ZSL/HDR、`1x–8x` SAT 接力与温 Standby（Shadow 3A + 4 帧 FUSION）；本地 `1280x720` 预览与 `:8080`（`640x360` Q72 调试流，禁判 IQ）解耦。
- **4GB 内存治理（`< 200 MB` 门限）**：`CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1`、Lazy-StillStream 与 `MADV_DONTNEED` 页回收；双进程 `smaps_rollup` CI 硬门限统一为 **`< 200 MB`**（实测数据见 [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md)）。
- **全栈可观测闭环**：正交热重载掩码定义于 `common/include/cam_logmask.h`（常态 `0x0000`，Perfetto 默认 `TRACE_MASK_SKELETON=0x01D4`，按需单开子阶段或 `UMD_LOG_BUFQ_DIAG` / `TRACE_MASK_BUFQ_DIAG`）+ `scripts/cam_trace_analyzer.py`。

---

## 系统架构与状态流转

![Camera 系统架构与状态流转](docs/images/camera_architecture.png)

---

## 技术栈

- **语言与构建**：C11 / C++17、Python 3、CMake `3.22+`、**Ninja**（UMD/SDK/App/Tests）、GNU Make（`driver/` Kbuild）、`dtc`
- **平台与内核**：Jetson Orin Nano 4GB（`aarch64`）、L4T `R36.5.2`（JetPack 6.x）、Linux `5.15.199-tegra`
- **驱动与多媒体**：V4L2/KMD（`nv_imx219.ko` + DTBO）、LibArgus、`NvBufSurface`（DMA-BUF）、OpenCV `4.8.0`、GStreamer（可选）
- **调度与观测**：`DRQ 3.0` + 6 核精细隔离（传感器 `{2}/{3}`，`CHI_PrevRender={1}`，`DRQ_Worker*={0,4,5}`，后台录影/拍照 `{4,5}`）、Perfetto（`.pftrace`）、6 阶段 CTS、CTest

---

## 目录结构

```text
.
├── apps/preview_app/      # 薄壳程序 camera_preview_app（:8080 HTTP 调试 + CLI）
├── cam_sdk/               # libcam_sdk.so（纯 C11 pimpl、17 导出符号、定长 NV12 借用池）
├── common/include/        # 公共契约（CamResult、cam_logmask.h、cam_sdk.h 等）
├── config/                # 热重载配置、镜头参数、LSC LUT 与 Perfetto 配置
├── docs/                  # CODING_STANDARDS.md（架构）与 PERF_BASELINE.md（基线）
├── driver/                # IMX219 KMD、DTBO 脚本及 libcam_kmd_sync.so
├── scripts/               # cam_qa_gate.py / cam_merge_gate.sh / cts_runner.py + cts/（6 阶段 CTS）/ SLA 与 IQ 脚本
├── tests/                 # 单测（test_camera_core、test_cam_sdk_*、test_cam_cts、test_cam_qa_tools 等）
├── umd/
│   ├── cam_core/          # libcam_core.so（Domain / Ports / Adapters / DRQ 3.0）
│   └── cam_chi/           # libcam_chi.so（3A / SAT / LSC / HDR 等）
├── AGENTS.md              # 工程约束与开发红线
├── CMakeLists.txt         # 顶层 CMake 配置
└── ENV.md                 # 硬件、内核与工具链基线
```

---

## 快速构建与验证

```bash
# 1. 配置、编译与单测（UMD/SDK/App/Tests 统一 Ninja；GNU Make 仅用于 driver/）
cmake -G Ninja -S . -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure

# 2. 启动双摄预览（默认 30fps，60fps 传 --fps 60；调试界面 http://<device-ip>:8080）
./build/bin/camera_preview_app --port 8080 --fps 60 --backend argus

# 3. 一键 QA 门禁（默认 <200MB + 3/5 核压测 + Perfetto --strict + 原生 1280x720 IQ）
python3 scripts/cam_qa_gate.py

# 4. 模块化 6 阶段 CTS（--list / --case <name> / --all / --dry-run）
python3 scripts/cts_runner.py --list && python3 scripts/cts_runner.py --all --dry-run

# 5. 单项验证与合入 main 前本地门禁
python3 scripts/test_trace_perf.py --capture 5
python3 scripts/verify_native_iq.py && python3 scripts/verify_zoom_continuity.py
scripts/cam_merge_gate.sh <source_branch>
```

---

## 后续规划

- **Phase 3（规划中）**：IMU 集成与硬件时间戳电子防抖（`EisNode` / `OisNode`）
- **Phase 4（规划中）**：按需热重载 TensorRT AI 推理节点（`AiNode`）

---

## 相关文档

- [ENV.md](ENV.md) — 硬件平台、L4T 内核与工具链基线
- [AGENTS.md](AGENTS.md) — 开发规范、实时性红线与验证要求
- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) — 架构与编码契约（SSOT）
- [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md) — 性能、功耗与内存基线（SSOT）
