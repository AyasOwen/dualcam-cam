# Dual-IMX219 实时双摄计算摄影平台（Jetson Orin Nano）

> 面向 **NVIDIA Jetson Orin Nano (4GB)** 边缘计算平台的双摄实时计算摄影与视频管线系统。全链路自研 **Linux KMD 驱动/DTBO → 零拷贝内存管线 → DRQ 2.0 依赖图调度 → 双摄 3A / SAT 连续变焦 → Perfetto 全栈剖析**，在 4GB 内存与无 NVENC 约束下实现 **60fps 零丢帧**与 **`1x–8x` 连续变焦**。实测内存、功耗与 SLA 基线见 [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md)。

---

## 核心能力与架构特性

- **六边形分层与 DRQ 2.0 DAG**：按 `driver/` → `libcam_kmd_sync.so` → `libcam_core.so` → `libcam_chi.so` → `camera_preview_app` 严格向内依赖；全部算法实现为 `ICamNode`，支持异步 Fence 解耦、重算力旁路与单摄剪枝（契约见 [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md)）。
- **零拷贝与 60fps 硬实时**：只读 `NvBufSurface` Ring + `dmabuf_fd` 零拷贝流转；采集/关键线程 `SCHED_FIFO`（`RLIMIT_NICE` 回退）+ `nvargus-daemon`/DRQ 调度协调 + 自适应 FrameSync PLL + CRM `55ms` 丢帧短路保障高压负载零丢帧。
- **双摄计算摄影与多格式热切换**：支持双摄 3A Sync、CAM1 逆向 LSC、`BACKLIGHT`/`NIGHT` 零拷贝场景检测、Glare、Lazy-StillStream ZSL/HDR、`1x–8x` 跨 SAT 接力与 `2.85x–4.0x` 全分辨率 Tele 暗部 `p05` 闭环对齐，以及 `GET /format` 原子分辨率/格式热切换。
- **4GB 边缘内存治理**：通过 `CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1` 与 Lazy-StillStream 压低 `nvargus-daemon` 内存（基线见 [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md)）。
- **全栈可观测闭环**：正交热重载掩码 + `scripts/cam_trace_analyzer.py` 微秒级 Log+Trace 对齐 + 原生 `1280x720` NV12 与 10 阶段负载压测。

---

## 技术栈

- **语言与构建**：C++17、Python 3、CMake（`3.22+`）、**Ninja**（UMD/App/Tests）、GNU Make（仅 `driver/` Kbuild）、Device Tree（`dtc`）
- **平台与内核**：NVIDIA Jetson Orin Nano 4GB（`aarch64`）、L4T `R36.5.2`（JetPack 6.x）、Linux `5.15.199-tegra`
- **驱动与多媒体**：V4L2 / KMD（`nv_imx219.ko` + 自定义 DTBO）、LibArgus、`NvBufSurface`（DMA-BUF 零拷贝）、OpenCV `4.8.0`、GStreamer（可选）
- **架构与并发**：六边形架构、`DRQ 2.0` 优先级调度池、`ICamNode` 插件化节点、`PropertyBus`、6 核 Cortex-A78AE 亲和性隔离（采集 Cores 2/3，算法/HTTP/录像 `{0,1,4,5}`）
- **观测与验证**：Perfetto（`.pftrace`）、正交热重载 LogMask/TraceMask、CTest、原生 `1280x720` NV12 画质与压测回归脚本

---

## 目录结构

```text
.
├── apps/preview_app/      # 薄壳程序 camera_preview_app（:8080 HTTP 调试服务 + CLI 解析）
├── common/include/        # 公共契约头文件（CamResult、cam_logmask.h 等）
├── config/                # 运行时热配置、镜头参数、LSC LUT 与 Perfetto 配置
├── docs/                  # 架构/编码契约（CODING_STANDARDS.md）与性能基线（PERF_BASELINE.md）
├── driver/                # IMX219 KMD 驱动、DTBO 脚本及 KMD Sync（libcam_kmd_sync.so）
├── scripts/               # Perfetto SLA、原生 1280x720 NV12 IQ、变焦与负载压测脚本
├── tests/                 # 单元测试（test_camera_core.cpp）
├── umd/
│   ├── cam_core/          # UMD 核心库 libcam_core.so（Domain / Ports / Adapters）
│   └── cam_chi/           # CHI 算法库 libcam_chi.so（3A / SAT / LSC / HDR 等）
├── AGENTS.md              # 工程约束与开发红线
├── CMakeLists.txt         # 顶层 CMake 构建配置
└── ENV.md                 # 硬件、内核与工具链基线
```

---

## 快速构建与验证

```bash
# 1. 首次配置、编译与单测（UMD/App/Tests 统一 Ninja；GNU Make 仅用于 driver/ Kbuild）
cmake -G Ninja -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure

# 2. 启动双摄预览服务（CLI 默认 30fps，60fps 需传 --fps 60；调试界面: http://<device-ip>:8080）
./build/bin/camera_preview_app --port 8080 --fps 60 --backend argus

# 3. Perfetto 60fps SLA 与原生 1280x720 NV12 画质验证
python3 scripts/test_trace_perf.py --capture 5
python3 scripts/verify_native_iq.py
python3 scripts/verify_zoom_continuity.py
```

---

## 后续规划

- **Phase 3（规划中）**：IMU 集成与硬件时间戳电子防抖（`EisNode` / `OisNode`）
- **Phase 4（规划中）**：按需热重载的 TensorRT AI 推理节点（`AiNode`）

---

## 相关文档

- [ENV.md](ENV.md) — 硬件平台、L4T 内核与工具链基线
- [AGENTS.md](AGENTS.md) — 开发规范、实时性红线与验证要求
- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) — 架构与编码契约（SSOT）
- [docs/PERF_BASELINE.md](docs/PERF_BASELINE.md) — 性能、功耗与内存基线（SSOT）
