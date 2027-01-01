# Drone_vision_core — 仓库工程规范

本文件仅约束本仓库专属事实与红线；跨项目通用工程范式（Node DAG、两段式 Fence、三段式 Result、正交 Log/Trace、Self-Diff 清单）遵循全局 `aya-eng` Skill。

## 1. 仓库定位与目录分层（六边形架构）

```text
domain/        纯算法域（零 OS/driver/socket/CUDA/VPI/Rust 依赖）
  eis/         防抖状态机、SO(3) 姿态积分、逐行 Rolling Shutter 模型
  calib/       相机-IMU 外参、时延偏移、readout time 标定模型
  quality/     稳定性/畸变/残余抖动量化指标
ports/         域内抽象接口（纯虚 C++ 接口，不绑具体 SDK）
adapters/      域外实现
  gyroflow/    third_party/gyroflow-core 的 C FFI 适配层（可选后端）
  vpi_vic/     Jetson Orin Nano VPI 3.2.4 VIC 硬件 remap/warp 适配
  dataset/     .gcsv / ArduPilot .bin / deep_imu_vs / GoPro-Gyro 读取器
third_party/   外部依赖（git submodule，禁止直接修改上游源码）
tests/         PC 端单测与离线数据集回归
tools/         标定与格式转换脚本（严禁混入运行时依赖）
docs/          架构评估、数据集与压测方案
```

**依赖方向铁律**：`adapters/` → `ports/` → `domain/`。`domain/` 禁止 `#include` 任何 OS、驱动、VPI、CUDA、TensorRT 或第三方框架头文件。

## 2. 硬性资源与运行时门禁（Orin Nano 目标端）

- **常驻内存**：主进程 `< 200 MB`（RSS/PSS 实测为准，非提权口径需单独标注 DMA-BUF/NvMap 共享页）。
- **帧率与延迟**：目标 `60 fps`（单帧预算 `16.67 ms`），禁止在热路径做 CPU 全图拷帧。
- **后端禁令**：主进程 **零 CUDA / 零 TensorRT 常驻**；图像 warp/remap 优先卸载到 **VPI 3.2.4 `VPI_BACKEND_VIC`**。
- **NV12 偶数约束**：VIC 处理 `VPI_IMAGE_FORMAT_NV12` 时宽高必须为偶数；默认零拷贝接入 `dmabuf_fd`。

## 3. 与 Camera `libcam_sdk` 契约边界

向板载 `libcam_sdk` 对接时，需补齐以下字段/语义（缺失即 Fail-Closed，禁止静默填 0）：

| 字段 | 语义 | 说明 |
| :--- | :--- | :--- |
| `readout_time_ns` | 单帧 Rolling Shutter 逐行读出耗时 | 纳秒，按传感器模式实测标定 |
| `warp_matrix` | 帧级/网格级几何变换参数 | 区分纯单应矩阵与逐行 RS 网格 |
| `SceneState` | 帧级场景/运动状态元数据 | 供防抖滤波与异常降级决策 |
| `dmabuf_fd` | 零拷贝 DMA-BUF 文件描述符 | 严禁静默回退到 CPU memcpy |

## 4. 开源合规与仓库卫生

- **禁止重复造轮子**：优先复用成熟方案与标定工具（详见 `docs/eis_architecture_eval.md` 与 `docs/datasets_and_bench.md`）。
- **GPL-3.0 隔离警示**：`gyroflow-core` 采用 **GPL-3.0** 许可；若后续涉及闭源商业分发，须在接入前由主人决策是否改用纯数学洁净实现。
- **Git 卫生**：
  - 严禁提交数据集本体（`data/`）、构建产物（`build/`、`target/`）、模型权重与临时日志。
  - 未经主人明确指示，禁止自动执行 `git push` 或拉取大型上游仓库/数据集本体。

## 5. 文档索引

- 成熟方案与 VPI/VIC 复用评估：`docs/eis_architecture_eval.md`
- 真实抖动数据集、标定工具与量化指标：`docs/datasets_and_bench.md`
