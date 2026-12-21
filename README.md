# Dual-IMX219 实时双摄计算摄影平台（Jetson Orin Nano）

> 面向 **NVIDIA Jetson Orin Nano (4GB)** 边缘计算平台的双摄实时计算摄影与视频管线系统。全链路自研 **Linux KMD 驱动/DTBO → 零拷贝内存管线 → DRQ 2.0 依赖图调度 → 双摄 3A / SAT 连续变焦 → Perfetto 全栈剖析**，在 4GB 内存与无 NVENC 约束下实现 **60fps 零丢帧**、**单摄 `< 180 MB` / 双摄峰值 `<= 205 MB` 内存** 与 **`1x–8x` 连续变焦**。

---

## 核心性能指标

| 维度 | 实测 / 目标指标 | 说明 |
| :--- | :--- | :--- |
| **实时性** | `60 fps` 稳态零丢帧 | `ProcessRequest < 0.1 ms`，`StreamDispatch < 1 ms` |
| **内存控制** | 单摄 `TotRSS < 180 MB` / `TotPSS < 160 MB`<br>双摄峰值 `TotRSS <= 205 MB` / `TotPSS <= 185 MB` | `sudo` 双进程 `smaps_rollup`（`camera_preview_app + nvargus-daemon`，`AppRSS <= 48 MB`）；实测单摄 `164.2–176.4 / 144.1–153.1 MB`、双摄峰值 `200.3 / 175.8 MB`；`--budget-mb 250` 仅作压测防泄漏硬门限 |
| **变焦能力** | `1x – 8x` 连续平滑变焦 | 120° 广角（CAM0）+ 3.6mm M12 长焦（CAM1 `~2.45x`）镜头无关接力融合 |
| **核隔离** | 6 核 Cortex-A78AE 亲和性隔离 | 采集线程独占 Cores 2/3，算法/HTTP/录像隔离至 `{0,1,4,5}` |
| **调试前端** | `:8080` HTTP MJPEG（`640x360` Q72） | 轻量调试 UI，不干扰共驻视觉服务 |

---

## 技术栈

- **语言与构建**：C++17、Python 3、CMake（`3.22+`）、**Ninja**（UMD/App/Tests）、GNU Make（仅 `driver/` Kbuild）、Device Tree（`dtc`）
- **平台与内核**：NVIDIA Jetson Orin Nano 4GB（`aarch64`）、L4T `R36.5.2`（JetPack 6.x）、Linux `5.15.199-tegra`
- **驱动与多媒体**：V4L2 / KMD（`nv_imx219.ko` + 自定义 DTBO）、LibArgus、`NvBufSurface`（DMA-BUF 零拷贝）、OpenCV `4.8.0`、GStreamer（可选）
- **架构与并发**：六边形架构、`DRQ 2.0` 优先级调度池、`ICamNode` 插件化节点、`PropertyBus`、CPU 亲和性隔离
- **观测与验证**：Perfetto（`.pftrace`）、正交热重载 LogMask/TraceMask、CTest、原生 `1280x720` NV12 画质与压测回归脚本

---

## 项目亮点

- **六边形分层与 DRQ 2.0 DAG**：按 `driver/` → `libcam_kmd_sync.so` → `libcam_core.so` → `libcam_chi.so` → `camera_preview_app` 严格向内依赖；全部算法实现为 `ICamNode`，支持异步 Fence 解耦、重算力旁路与单摄剪枝（契约见 [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md)）。
- **零拷贝与 60fps 硬实时**：只读 `NvBufSurface` Ring + `dmabuf_fd` 零拷贝流转；自适应 FrameSync PLL + 全栈 CRM 丢帧短路保障 5 核负载零丢帧。
- **双摄计算摄影与多格式热切换**：支持双摄 3A Sync、CAM1 逆向 LSC、Scene/Glare、Lazy-StillStream ZSL/HDR、`1x–8x` 防重影 SAT 变焦及 `GET /format` 原子分辨率/格式热切换（接口见 [architecture-map.md](.agents/skills/jetson-argus-camx-dev/references/architecture-map.md)）。
- **4GB 边缘内存治理**：通过 `CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1` 与 Lazy-StillStream 降低 `nvargus-daemon` 内存 `100–158 MB`（口径见 [trace-log-debug-workflow.md](.agents/skills/jetson-argus-camx-dev/references/trace-log-debug-workflow.md)）。
- **全栈可观测闭环**：正交热重载掩码 + `scripts/cam_trace_analyzer.py` 微秒级 Log+Trace 对齐 + 原生 `1280x720` NV12 与 10 阶段负载压测（见 [cam-trace-analysis](.agents/skills/cam-trace-analysis/SKILL.md)）。

---

## 目录结构

```text
.
├── apps/preview_app/      # 薄壳程序 camera_preview_app（:8080 HTTP 调试服务 + CLI 解析）
├── common/include/        # 公共契约头文件（CamResult、cam_logmask.h 等）
├── config/                # 运行时热配置、镜头参数、LSC LUT 与 Perfetto 配置
├── docs/                  # 架构/编码契约（CODING_STANDARDS.md）与 Bot 分工（ORCA_BOTS.md）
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

## 演进路线图

- **Phase 1（已完成）**：双 IMX219 KMD 驱动 + 自定义 DTBO + C++17 六边形架构 + 零拷贝 `NvBufSurface` + 轻量 HTTP 调试界面
- **Phase 2（已完成）**：双摄 3A Sync、Scene/Glare、Lazy-StillStream ZSL/HDR、CAM1 逆 LSC、SAT `1x–8x` 连续变焦、DRQ 2.0 `ICamNode`、FrameSync PLL + CRM 零丢帧、多格式管线热切换（`/format`）与单摄 `< 180 MB` / 双摄峰值 `<= 205 MB` 内存优化
- **Phase 3（规划中）**：IMU 集成与硬件时间戳电子防抖（`EisNode` / `OisNode`）
- **Phase 4（规划中）**：按需热重载的 TensorRT AI 推理节点（`AiNode`）

---

## 相关文档

- [ENV.md](ENV.md) — 硬件平台、L4T 内核与工具链基线
- [AGENTS.md](AGENTS.md) — 开发规范、实时性红线与验证要求
- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) — 架构与编码契约（SSOT）
- [docs/ORCA_BOTS.md](docs/ORCA_BOTS.md) — 多 Bot 协作分工说明
- [architecture-map.md](.agents/skills/jetson-argus-camx-dev/references/architecture-map.md) — 运行时管线、文件索引与 HTTP/CLI 契约
