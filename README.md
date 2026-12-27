# Dual-IMX219 实时双摄计算摄影平台（Jetson Orin Nano）

> 面向 **Jetson Orin Nano (4GB)** 的双摄实时计算摄影与视频管线。全链路自研 **KMD/DTBO → 零拷贝内存管线 → DRQ 3.0 依赖图调度 → 双摄 3A / SAT 连续变焦 → Perfetto 全栈剖析**，在 4GB RAM 与无 NVENC 约束下实现 **60fps 零丢帧**与 **`1x–8x` 连续变焦**。性能与内存基线见 [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md)。

---

## 核心能力与架构特性

- **六边形分层与 DRQ 3.0 DAG**：`driver/` → `libcam_kmd_sync.so` → `libcam_core.so` → `libcam_chi.so` → `camera_preview_app` 严格向内依赖；算法以 `ICamNode` 实现并经 `NodeFactory` / `PipelineTopology` 统一编排，支持 4 级优先级池、`Seq1/Seq2` 拆分、`IsStateful()` 跨帧串行保护与 `PropertyBus` 依赖校验（见 [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md)）。
- **零拷贝与 60fps 硬实时**：只读 `NvBufSurface` Ring + `dmabuf_fd` 零拷贝流转；`SCHED_FIFO`（`RLIMIT_NICE` 回退）+ VI5 HW **TSC SOF** + 自适应 FrameSync PLL + `UMD_LogWriter` 异步日志 + 4 线程 `HTTP_Worker` + `55ms` CRM 短路保障零丢帧。
- **双摄计算摄影、温 Standby 与预览分层**：双摄 3A Sync、CAM1 逆向 LSC、`BACKLIGHT`/`NIGHT` 零拷贝场景检测、Glare、Lazy-StillStream ZSL/HDR、`1x–8x` SAT 接力与 `2.85x–4.0x` Tele `p05` 对齐；`stopRepeat` 温 Standby（`1x↔8x` `189~205 ms`、释放 8 槽位）+ Shadow 3A + `5.5s` Cooldown + 精确 `4` 帧 FUSION；本地 `1280x720` 预览与 `:8080`（`640x360` Q72 调试流，禁判 IQ）解耦，支持 `/format` 热切换。
- **4GB 内存治理（`< 200 MB` 门限）**：`CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1`、Lazy-StillStream 与 `MADV_DONTNEED` HDR 页回收；双进程 `smaps_rollup` 3/5 核 Peak PSS `158.0 / 169.3 MB`（CI 门限 `< 200 MB`）。
- **全栈可观测闭环**：正交热重载掩码（常态 `traceMask=0x0000`，Perfetto 默认仅开骨架 `TRACE_MASK_SKELETON=0x01D4` 防丢帧）+ `scripts/cam_trace_analyzer.py` Log+Trace 对齐。

---

## 系统架构与状态流转

![Camera 系统架构与状态流转](docs/images/camera_architecture.png)

---

## 技术栈

- **语言与构建**：C++17、Python 3、CMake `3.22+`、**Ninja**（UMD/App/Tests）、GNU Make（`driver/` Kbuild）、`dtc`
- **平台与内核**：Jetson Orin Nano 4GB（`aarch64`）、L4T `R36.5.2`（JetPack 6.x）、Linux `5.15.199-tegra`
- **驱动与多媒体**：V4L2/KMD（`nv_imx219.ko` + DTBO）、LibArgus、`NvBufSurface`（DMA-BUF）、OpenCV `4.8.0`、GStreamer（可选）
- **调度与观测**：`DRQ 3.0` + 6 核亲和隔离（采集 Cores 2/3，算法/HTTP/录像 `{0,1,4,5}`）、Perfetto（`.pftrace`）、CTest

---

## 目录结构

```text
.
├── apps/preview_app/      # 薄壳程序 camera_preview_app（:8080 HTTP 调试 + CLI）
├── common/include/        # 公共契约头文件（CamResult、cam_logmask.h 等）
├── config/                # 运行时热配置、镜头参数、LSC LUT 与 Perfetto 配置
├── docs/                  # 架构契约（CODING_STANDARDS.md）与性能基线（PERF_BASELINE.md）
├── driver/                # IMX219 KMD 驱动、DTBO 脚本及 libcam_kmd_sync.so
├── scripts/               # QA/Merge 门禁（cam_qa_gate.py / cam_merge_gate.sh）与 SLA/IQ 脚本
├── tests/                 # 单元测试（test_camera_core.cpp）
├── umd/
│   ├── cam_core/          # libcam_core.so（Domain / Ports / Adapters）
│   └── cam_chi/           # libcam_chi.so（3A / SAT / LSC / HDR 等）
├── AGENTS.md              # 工程约束与开发红线
├── CMakeLists.txt         # 顶层 CMake 配置
└── ENV.md                 # 硬件、内核与工具链基线
```

---

## 快速构建与验证

```bash
# 1. 配置、编译与单测（UMD/App/Tests 统一 Ninja；GNU Make 仅用于 driver/）
cmake -G Ninja -S . -B build && cmake --build build -j4
ctest --test-dir build --output-on-failure

# 2. 启动双摄预览（默认 30fps，60fps 传 --fps 60；调试界面 http://<device-ip>:8080）
./build/bin/camera_preview_app --port 8080 --fps 60 --backend argus

# 3. 一键板载 QA 门禁（3/5 核压测 <200MB + Perfetto --strict + 原生 1280x720 IQ）
python3 scripts/cam_qa_gate.py --budget-mb 200

# 4. 单项验证与合入 main 前本地门禁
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
