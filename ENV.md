# Jetson Orin Nano 双 IMX219（Wide + Tele）开发环境基线

本文档记录双摄项目已验证的硬件平台、系统内核、相机拓扑、工具链及阶段路线图。

## 1. 硬件平台

| 项目 | 规格 / 状态 |
| :--- | :--- |
| 开发板 | `NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super` (`aarch64`, 4GB RAM, 无 NVENC, 6 核 Cortex-A78AE) |

## 2. 系统与内核

| 项目 | 路径 / 版本 |
| :--- | :--- |
| L4T 版本 | `R36.5.2`（JetPack 6.x，`KERNEL_VARIANT: oot`） |
| 内核版本 | `Linux 5.15.199-tegra #1 SMP PREEMPT aarch64` |
| 内核构建软链接 | `/lib/modules/5.15.199-tegra/build` -> `/usr/src/linux-headers-5.15.199-tegra-ubuntu22.04_aarch64/3rdparty/canonical/linux-jammy/kernel-source` |
| NVIDIA OOT 头文件与符号表 | `/usr/src/nvidia/nvidia-oot/`（含 `Module.symvers`、`include/media/imx219.h`） |
| 原厂传感器驱动模块 | `/lib/modules/5.15.199-tegra/updates/drivers/media/i2c/nv_imx219.ko`（`depends: tegra-camera`） |
| `/boot/` 预置 DTBO | `tegra234-p3767-camera-p3768-imx219-dual.dtbo`、`-A.dtbo`、`-C.dtbo`（自定义 Wide+Tele DTBO 经 `driver/scripts/install.sh` 托管） |

## 3. 双摄物理拓扑（Wide + Tele）

| 接口 | CSI 通道 | 传感器 | 光学模组 | `sensor-id` |
| :--- | :--- | :--- | :--- | :--- |
| `CAM0` | CSI-A（2-lane） | Sony IMX219 | 120° FOV 广角（Wide）镜头 | `0` |
| `CAM1` | CSI-C（2-lane） | Sony IMX219 | 3.6mm M12 长焦（Tele）镜头（实测光学倍率 `~2.45x`，镜头无关架构热配置兼容） | `1` |

## 4. 工具链与多媒体栈

- **编译与构建**：`gcc`、`g++ 11.4.0`、`cmake 3.22.1`、`make`、`dtc`、`pkg-config`
- **V4L2 / GStreamer**：`v4l2-ctl`、`gst-launch-1.0`（含 `nvarguscamerasrc`、`nvvidconv`、`jpegenc`）
- **OpenCV**：
  - C++：`4.8.0`（通过 `pkg-config opencv4` 检索）
  - Python：`4.5.4 (GStreamer: YES)`
- **其他视觉与多媒体接口**：`PyGObject`、`/usr/src/jetson_multimedia_api`

## 5. 项目路线图概览

1. **Phase 1（已完成）**：双 IMX219 KMD 驱动 + 自定义 DTBO + C++17 六边形架构 + 零拷贝 `NvBufSurface` + 远程轻量 HTTP 调试界面
2. **Phase 2（已完成）**：双摄 3A Sync、Scene/Glare、Lazy-StillStream ZSL/HDR、CAM1 逆 LSC、镜头无关 SAT `1x–8x` 连续变焦（高频防重影融合 + TNR + Shadow-Toe）、DRQ 2.0 `ICamNode`、FrameSync PLL + CRM 零丢帧与 5 核 `<205 MB` 内存优化
3. **Phase 3（待实施）**：IMU 集成与硬件时间戳电子防抖（`EisNode` / `OisNode` on `ICamNode` + `PropertyBus`）
4. **Phase 4（待实施）**：按需热重载的 TensorRT AI 推理节点（`AiNode`）
