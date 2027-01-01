# Node 契约与资源红线（单一事实源）

本文档锁定 `Drone_vision_core` 跨 PC 与 Jetson Orin Nano 的 Node 边界、与 Camera `cam_sdk.h` 对齐的 ABI 字段及硬性资源红线。

## 1. Node 分工与依赖铁律

| Node | 归属目录 | 输入 → 输出 | 职责边界 |
| :--- | :--- | :--- | :--- |
| **`UndistortNode`** | `domain/calib/` | 原始畸变帧 + `CameraIntrinsics` → 针孔帧 | 唯一负责镜头标定与去畸变（`kOpenCvFisheye` / `kFovDevernayFaugeras`） |
| **`EisNode`** | `domain/eis/` | 针孔帧元数据 + IMU 姿态 → `WarpGrid`（逆映射） | 纯针孔 SO(3) 滤波、逐行 RS 与自适应裁边钳制；**严禁复制畸变/内参逻辑** |
| **`VicWarpAdapter`** | `adapters/vpi_vic/` | `dmabuf_fd` + `WarpGrid` → 稳像 `dmabuf_fd` | 仅在此执行期允许可选 Warp 表融合（省一次 VIC 读写），严禁污染领域层 |

依赖方向：`adapters/` → `ports/` → `domain/`（`domain/` 零 OS/OpenCV/VPI/CUDA/TRT 依赖）。

## 2. 核心字段与 `cam_sdk.h` ABI 对齐

| 字段 | 类型 | 语义与 Fail-Closed 约束 |
| :--- | :--- | :--- |
| `tsc_sof_ns` | `int64_t` | 帧曝光起始单调时钟（SOF，纳秒）；缺失/非单调即拒帧 |
| `readout_time_ns` | `uint64_t` | 逐行 Rolling Shutter 读出耗时（纳秒）；`0` 表示 GS，按模式实测标定 |
| `zoom` | `double` | 目标数码变焦系数（`>= 1.0`），驱动 Zoom-Aware 截止频率联动 |
| `blend_alpha` | `double` | 稳像混合系数 `[0.0, 1.0]`（`0` 原姿态，`1` 全稳像） |
| `SceneState` | `enum uint8_t` | 场景状态（`kHover` / `kSmoothCruise` / `kHighVibration` 等） |
| `warp_matrix` | `float[9]` | 行主序**逆映射**单应矩阵（输出像素 → 输入像素），与 `WarpGrid` 同向 |
| `dmabuf_fd` | `int32_t` | 零拷贝 DMA-BUF fd（`< 0` 直接 Fail-Closed，禁静默回退 CPU memcpy） |

## 3. 性能、内存与进程隔离红线（Orin Nano）

- **实时帧率与抖动**：目标 **`60 fps`**，帧间隔 **`gap <= 22 ms`**。
- **主进程内存**：**`TotPSS < 200 MB`**（非提权口径单独标注 NvMap / DMA-BUF 共享页）。
- **零 CUDA / TRT 常驻**：主进程禁用 CUDA/TensorRT 上下文；重型 AI 推理必须走 **`dmabuf_fd` 独立进程**。
- **VPI 3.2.4 VIC 保护**：`NV12`（PL/BL）宽高必须为偶数；`WarpMap` interval 对齐 2 的幂（`1..128`）；**每 512 个动态 `VPIPayload` 双缓冲轮换重建 `VPIStream`**，规避单流 `1,024` 槽位上限 OOM。

## 4. 59 序列实测验证基线契约

- **Rolling Shutter 时间戳锚点（默认 `CENTER`）**：以 `tsc_sof_ns` 对齐画面中心行，`t_ref = tsc_sof_ns - 0.5 * readout_time_ns`（`readout_time_ns == 0` 时不变；保留调用方显式覆写为 `TOP` 的能力）。
- **`SceneState` 默认角速度分档**：门槛 **`0.51 rad/s`**——低动态（`< 0.51 rad/s`）默认截止频率 **`1.5 Hz`**，高动态（`>= 0.51 rad/s`）默认 **`2.0 Hz`**；基线 `zoom = 1.05`，`min_crop_ratio = 0.75`。
