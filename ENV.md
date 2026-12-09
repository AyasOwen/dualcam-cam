# Jetson Orin Nano 双 IMX219（Wide + Tele）开发环境基线

本文档记录双摄项目 Bring-up 前已验证的硬件平台、系统内核、相机拓扑、工具链及阶段路线图。

## 1. 硬件平台

| 项目 | 规格 / 状态 |
| :--- | :--- |
| 开发板 | `NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super` (`aarch64`) |
| 远程开发网络（SSH） | `wlP1p1s0` `192.168.1.103/24` |

## 2. 系统与内核

| 项目 | 路径 / 版本 |
| :--- | :--- |
| L4T 版本 | `R36.5.2`（JetPack 6.x，`KERNEL_VARIANT: oot`） |
| 内核版本 | `Linux 5.15.199-tegra #1 SMP PREEMPT aarch64` |
| 内核构建软链接 | `/lib/modules/5.15.199-tegra/build` -> `/usr/src/linux-headers-5.15.199-tegra-ubuntu22.04_aarch64/3rdparty/canonical/linux-jammy/kernel-source` |
| NVIDIA OOT 头文件与符号表 | `/usr/src/nvidia/nvidia-oot/`（含 `Module.symvers`、`include/media/imx219.h`） |
| 原厂传感器驱动模块 | `/lib/modules/5.15.199-tegra/updates/drivers/media/i2c/nv_imx219.ko`（`depends: tegra-camera`） |
| `/boot/` 预置 DTBO | `tegra234-p3767-camera-p3768-imx219-dual.dtbo`、`-A.dtbo`、`-C.dtbo` |
| 初始启动状态 | `/boot/extlinux/extlinux.conf` 为 `DEFAULT primary` 且无摄像头 `OVERLAYS`，`/dev/video*` 尚未生成 |

## 3. 双摄物理拓扑（Wide + Tele）

| 接口 | CSI 通道 | 传感器 | 光学模组 | `sensor-id` |
| :--- | :--- | :--- | :--- | :--- |
| `CAM0` | CSI-A（2-lane） | Sony IMX219 | 120° FOV 广角（Wide）镜头 | `0` |
| `CAM1` | CSI-C（2-lane） | Sony IMX219 | 77° 基础模组 + 5MP HD M12 F1.4 全彩 12mm 长焦（Tele）镜头 | `1` |

## 4. 工具链与多媒体栈

- **编译与构建**：`gcc`、`g++ 11.4.0`、`cmake 3.22.1`、`make`、`dtc`、`pkg-config`
- **V4L2 / GStreamer**：`v4l2-ctl`、`gst-launch-1.0`（含 `nvarguscamerasrc`、`nvvidconv`、`jpegenc`）
- **OpenCV**：
  - C++：`4.8.0`（通过 `pkg-config opencv4` 检索）
  - Python：`4.5.4 (GStreamer: YES)`
- **其他视觉与多媒体接口**：`PyGObject`、`/usr/src/jetson_multimedia_api`

## 5. 项目路线图概览

1. **Phase 1**：双 IMX219 KMD 驱动 + 自定义 DTBO + C++17 六边形架构（Hexagonal）远程 HTTP MJPEG 预览（“点灯”）
2. **Phase 2**：双摄标定与 Wide + Tele 连续变焦（Continuous Zoom）
3. **Phase 3**：IMU 集成与硬件时间戳电子防抖（EIS）
4. **Phase 4**：TensorRT AI 推理管线
