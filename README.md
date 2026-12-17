# Jetson Orin Nano Dual-IMX219 CamX/CHI 相机平台

基于 **NVIDIA Jetson Orin Nano (4GB)** 的双 IMX219（Wide + Tele）实时相机系统，采用 C++17 六边形分层架构、零拷贝 `NvBufSurface` 管线与仿 CamX/CHI 的 `DRQ 2.0` + `ICamNode` 编排框架，面向 60fps 实时预览、连续变焦与低内存占用场景。

---

## 硬件与系统基线

- **开发板**：NVIDIA Jetson Orin Nano 4GB（`aarch64`，6 核 Cortex-A78AE，无 NVENC）
- **系统 / 内核**：L4T `R36.5.2`（JetPack 6.x），`Linux 5.15.199-tegra`
- **双摄物理拓扑**：
  - `CAM0`（CSI-A, 2-lane, `sensor-id=0`）：Sony IMX219 + 120° 广角（Wide）镜头
  - `CAM1`（CSI-C, 2-lane, `sensor-id=1`）：Sony IMX219 + 3.6mm M12 长焦（Tele，`~2.45x`）镜头（支持镜头无关热配置）

更多环境细节见 [ENV.md](ENV.md)。

---

## 核心特性

- **六边形 `.so` 分层架构**：KMD 同步（`libcam_kmd_sync.so`）→ UMD 核心域/端口/适配器（`libcam_core.so`）→ CHI 算法编排（`libcam_chi.so`）→ 薄壳应用（`camera_preview_app`）。
- **零拷贝 & 60fps 实时管线**：基于 `NvBufSurface` ring 指针零拷贝传递图像；`DRQ 2.0` + `PropertyBus` + `ICamNode` 解耦节点调度与早期围栏（`Scene_EarlyFence`）。
- **双摄 3A 与连续变焦（SAT）**：双摄 3A Sync、Scene/Glare 检测、Lazy-StillStream ZSL/HDR、CAM1 逆 LSC、镜头无关 `1x–8x` 连续变焦融合（防重影 + TNR + Shadow-Toe）。
- **FrameSync PLL 与 CRM 防丢帧**：自适应吸收亚周期 PLL 抖动与 5 核负载下的 `<205 MB` 内存控制。
- **正交日志与 Perfetto 观测**：统一掩码 `common/include/cam_logmask.h`（支持 `/reload-config` 热重载）、Perfetto `.pftrace` 采样与日志-Trace-源码对齐分析。
- **轻量级 HTTP 调试界面**：`:8080` 端口提供 `640x360` MJPEG 实时预览与状态调试接口。

---

## 目录结构

```text
.
├── apps/preview_app/      # 薄壳可执行程序 camera_preview_app（含 :8080 HTTP MJPEG 调试服务）
├── common/include/        # 公共头文件（CamResult、cam_logmask.h 等）
├── config/                # 运行时配置、镜头参数、LSC LUT 与 Perfetto 配置
├── docs/                  # 编码规范（CODING_STANDARDS.md）与协作分工（ORCA_BOTS.md）
├── driver/                # IMX219 KMD 驱动、DTBO 脚本（install/uninstall）及 KMD Sync（libcam_kmd_sync.so）
├── scripts/               # 原生 1280x720 NV12 IQ 验证、Perfetto SLA、压测与诊断脚本
├── tests/                 # 单元测试（test_camera_core.cpp）
├── umd/
│   ├── cam_core/          # UMD 核心库 libcam_core.so（Domain / Ports / Adapters）
│   └── cam_chi/           # CHI 编排与算法库 libcam_chi.so（3A / SAT / LSC / HDR 等）
├── AGENTS.md              # 工程约束与开发红线
├── CMakeLists.txt         # 顶层 CMake 构建配置
└── ENV.md                 # 硬件、内核、工具链基线与路线图
```

---

## 快速构建与测试

### 1. 编译与单元测试

```bash
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

构建产物位于 `build/lib/`（`.so` 动态库）与 `build/bin/`（`camera_preview_app`、`test_camera_core`）。

### 2. 运行预览程序

```bash
./build/bin/camera_preview_app
```

启动后可通过浏览器访问 `http://<设备IP>:8080` 查看轻量级 HTTP MJPEG 调试画面。

### 3. 性能与画质验证

```bash
# 1) Perfetto 60fps SLA 验证
python3 scripts/test_trace_perf.py --capture 5

# 2) 原生 1280x720 NV12 画质与连续变焦验证
python3 scripts/verify_native_iq.py
python3 scripts/verify_zoom_continuity.py
```

---

## 路线图

- **Phase 1（已完成）**：双 IMX219 KMD 驱动 + 自定义 DTBO + C++17 六边形架构 + 零拷贝 `NvBufSurface` + 轻量 HTTP 调试界面
- **Phase 2（已完成）**：双摄 3A Sync、Scene/Glare、Lazy-StillStream ZSL/HDR、CAM1 逆 LSC、SAT `1x–8x` 连续变焦、DRQ 2.0 `ICamNode`、FrameSync PLL + CRM 零丢帧与 5 核低内存优化
- **Phase 3（规划中）**：IMU 集成与硬件时间戳电子防抖（`EisNode` / `OisNode`）
- **Phase 4（规划中）**：按需热重载的 TensorRT AI 推理节点（`AiNode`）

---

## 相关文档

- [ENV.md](ENV.md) — 硬件平台、L4T 内核、工具链与路线图
- [AGENTS.md](AGENTS.md) — 开发规范、实时性红线与验证要求
- [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) — 架构与编码契约
- [docs/ORCA_BOTS.md](docs/ORCA_BOTS.md) — 多 Bot 协作分工说明
