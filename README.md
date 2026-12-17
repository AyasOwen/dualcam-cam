# Dual-IMX219 实时双摄计算摄影平台（Jetson Orin Nano）

> 面向 **NVIDIA Jetson Orin Nano (4GB)** 边缘计算平台的双摄实时计算摄影与视频管线系统。项目从 **Linux KMD 驱动与设备树（DTBO）→ 零拷贝内存管线 → DRQ 2.0 依赖图调度 → 双摄 3A / SAT 连续变焦算法 → Perfetto 全栈性能剖析** 全链路自研，在 4GB 内存与无硬编（No NVENC）约束下实现 **60fps 零丢帧**、**`< 205 MB` 低内存占用** 与 **`1x–8x` 平滑连续变焦**。

---

## 核心性能指标

| 维度 | 实测 / 设计指标 | 说明 |
| :--- | :--- | :--- |
| **采集与调度实时性** | `60 fps` 稳态零丢帧 | `ProcessRequest < 0.1 ms`，`StreamDispatch < 1 ms` |
| **边缘端内存控制** | `< 205 MB`（5 核负载） | 结合 `CUDA_MODULE_LOADING=LAZY` 与按需策略节省 `100–158 MB` `nvargus-daemon` 内存 |
| **变焦能力** | `1x – 8x` 连续平滑变焦 | 120° 广角（CAM0）+ 3.6mm M12 长焦（CAM1 `~2.45x`）跨镜头接力融合 |
| **CPU 核隔离调度** | 6 核 Cortex-A78AE 亲和性隔离 | 采集线程绑定 Cores 2/3，算法/HTTP/录像线程隔离至 `{0,1,4,5}` |
| **轻量调试前端** | `:8080` HTTP MJPEG（`640x360` Q72） | 极低带宽/算力开销，不干扰共驻视觉服务 |

---

## 技术栈

- **语言与构建**：C++17、Python 3、CMake（`3.22+`）、GNU Make、Device Tree（`dtc`）
- **平台与内核**：NVIDIA Jetson Orin Nano 4GB（`aarch64`）、L4T `R36.5.2`（JetPack 6.x）、Linux `5.15.199-tegra`
- **驱动与多媒体**：V4L2 / KMD（`nv_imx219.ko` + 自定义 DTBO）、LibArgus、`NvBufSurface`（DMA-BUF 零拷贝）、OpenCV `4.8.0`、GStreamer
- **架构与并发**：六边形架构（Hexagonal Architecture）、`DRQ 2.0` 优先级调度池、`ICamNode` 插件化节点、`PropertyBus`、CPU Affinity 核隔离
- **观测与质量保障**：Perfetto（`.pftrace`）、正交热重载日志掩码、CTest 单元测试、原生 `1280x720` NV12 画质与连续性自动化回归脚本

---

## 项目亮点

### 1. 六边形分层与严格依赖隔离（Dependency Inversion & DRQ 2.0 DAG）
- **严格向内依赖边界**：按 `driver/`（KMD + DTBO）→ `libcam_kmd_sync.so` → `libcam_core.so`（Domain/Ports/Adapters）→ `libcam_chi.so`（纯算法域）→ `camera_preview_app` 分层构建，Domain 与算法域零 OS / Socket / Argus / sysfs 头文件耦合，通过统一 `CamResult` 契约实现零开销跳过（`SCENE_NOT_MATCHED`）与优雅降级（`E_DEGRADED`）。
- **节点依赖图（Dependency & Fence）调度**：所有 3A、SAT、LSC 及后续 EIS/AI 特性均实现为插件化 `ICamNode`，运行于 `DRQ 2.0` 优先级线程池与 `PropertyBus`；通过 `Scene_EarlyFence`、`StandbyReady_Fence` 等异步围栏解耦节点依赖（Dependency），主链路仅等待纯 CPU 轻量围栏，`>3 ms` 重计算（如 `ZoomSatAlignNode`）剥离至 `BACKGROUND` 旁路，单摄场景由 `UsecaseTopology` 自动剪枝。

### 2. 端到端零拷贝与 60fps 硬实时保障
- **零拷贝图像流转**：基于只读 `NvBufSurface` Ring Buffer 指针与 `dmabuf_fd` 传递图像，规避 Tegra Block-Linear 内存拷贝开销。
- **FrameSync PLL & CRM 防丢帧**：构建自适应 FrameSync PLL 吸收亚周期抖动，配合全栈 CRM 丢帧协议（`frame=-1` + DRQ 跳过 + KMD `drop_ack`），保障 5 核高负载下不发生 Ring 溢出与抢占丢帧。

### 3. 镜头无关双摄计算摄影与 SAT 连续变焦
- **双摄协同与画质增强**：实现双摄 3A Sync（AE/AWB 预热、OFF→ON 平滑重锁与双向连续性）、CAM1 逆向 LSC 阴影校正、Scene/Glare 场景识别与 Lazy-StillStream ZSL/HDR 拍照。
- **无重影连续变焦**：在 `1x–8x` 变焦区间内完成高频防重影融合、运动自适应 TNR 降噪与 Shadow-Toe 暗部增强，并支持不同光学倍率镜头的参数热配置。

### 4. 4GB Orin Nano 极致内存治理
- 针对 Jetson Orin Nano 4GB（约 `3,589 MB` 可用内存、无 NVENC）场景，通过 `CUDA_MODULE_LOADING=LAZY`、`MALLOC_ARENA_MAX=1`、Lazy-StillStream 按需分配与 `ispDenoiseMode` 策略，显著降低 `nvargus-daemon` 常驻内存（节省 `100–158 MB`），为共驻外部业务预留充足算力与内存余量。

### 5. 正交分级 LogMask 与全栈可观测性闭环
- **正交 `logMask` / `traceMask` 热重载**：在 `common/include/cam_logmask.h` 中统一定义 `kmdLogMask`、`umdLogMask`（L1）、`umdVerboseMask`（L2）与 `traceMask` 单比特掩码，支持 `/reload-config` 运行时无重启动态开关；`ERR`/`WARN` 级别不受掩码限制且即时落盘。
- **Log + Trace + Code 三位一体定位**：结合自研 `cam_trace_analyzer.py` 将 Perfetto `.pftrace` 微秒级调度事件与 UMD `[B:<boottime_ms>] [T:<tid>]`、`file:line` 日志精准对齐。
- **证据驱动验证**：内置原生 `1280x720` NV12 画质审计（`verify_native_iq.py`）、快速变焦/连续性测试与多阶段负载压测（`cam_load_test.py`）。

---

## 目录结构

```text
.
├── apps/preview_app/      # 薄壳可执行程序 camera_preview_app（含 :8080 HTTP MJPEG 调试服务）
├── common/include/        # 公共契约头文件（CamResult、cam_logmask.h 等）
├── config/                # 运行时热配置、镜头参数、LSC LUT 与 Perfetto 采样配置
├── docs/                  # 架构/编码契约（CODING_STANDARDS.md）与协作分工（ORCA_BOTS.md）
├── driver/                # IMX219 KMD 驱动、DTBO 部署脚本及 KMD Sync（libcam_kmd_sync.so）
├── scripts/               # Perfetto SLA、原生 1280x720 NV12 IQ、变焦连续性与压测脚本
├── tests/                 # 单元测试（test_camera_core.cpp）
├── umd/
│   ├── cam_core/          # UMD 核心库 libcam_core.so（Domain / Ports / Adapters）
│   └── cam_chi/           # CHI 编排与算法库 libcam_chi.so（3A / SAT / LSC / HDR 等）
├── AGENTS.md              # 工程约束与实时性开发红线
├── CMakeLists.txt         # 顶层 CMake 构建配置
└── ENV.md                 # 硬件、内核、工具链基线与演进路线图
```

---

## 快速构建与验证

```bash
# 1. 编译与单元测试
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. 启动双摄实时预览服务（HTTP 调试界面: http://<device-ip>:8080）
./build/bin/camera_preview_app

# 3. Perfetto 60fps SLA 与原生 1280x720 NV12 画质验证
python3 scripts/test_trace_perf.py --capture 5
python3 scripts/verify_native_iq.py
python3 scripts/verify_zoom_continuity.py
```

---

## 演进路线图

- **Phase 1（已完成）**：双 IMX219 KMD 驱动 + 自定义 DTBO + C++17 六边形架构 + 零拷贝 `NvBufSurface` + 轻量 HTTP 调试界面
- **Phase 2（已完成）**：双摄 3A Sync、Scene/Glare、Lazy-StillStream ZSL/HDR、CAM1 逆 LSC、SAT `1x–8x` 连续变焦、DRQ 2.0 `ICamNode`、FrameSync PLL + CRM 零丢帧与 `<205 MB` 内存优化
- **Phase 3（规划中）**：IMU 集成与硬件时间戳电子防抖（`EisNode` / `OisNode`）
- **Phase 4（规划中）**：按需热重载的 TensorRT AI 推理节点（`AiNode`）

---

## 相关文档

- [ENV.md](ENV.md) — 硬件平台、L4T 内核、工具链与路线图
- [AGENTS.md](AGENTS.md) — 开发规范、实时性红线与验证要求
- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) — 架构与编码契约
- [docs/ORCA_BOTS.md](docs/ORCA_BOTS.md) — 多 Bot 协作分工说明
