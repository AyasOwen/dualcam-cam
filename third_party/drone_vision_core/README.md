# Drone_vision_core

无人机视觉与电子防抖（EIS）核心工程仓库。采用六边形分层架构，面向 PC 端离线验证与 Jetson Orin Nano（VPI 3.2.4 VIC 硬件加速、零 CUDA/TRT 常驻）部署。

## 目录结构

| 目录 | 职责 |
| :--- | :--- |
| `domain/eis/` | 纯 C++ EIS 核心算法域（无 OS/驱动/SDK 耦合） |
| `domain/calib/` | 相机-IMU 外参、时延与 Rolling Shutter 读出时间标定模型 |
| `domain/quality/` | 防抖质量与残余抖动量化评估指标 |
| `ports/` | 领域端口接口（纯虚契约） |
| `adapters/gyroflow/` | `gyroflow-core`（Rust）C FFI 适配层 |
| `adapters/vpi_vic/` | NVIDIA VPI 3.2.4 `VPI_BACKEND_VIC` 硬件 warp 适配层 |
| `adapters/dataset/` | 数据集与日志解析器（`.gcsv`、ArduPilot、GoPro-Gyro、`deep_imu_vs`） |
| `third_party/` | 外部依赖（git submodule） |
| `tests/` | 单元测试与离线回归测试 |
| `tools/` | 离线标定与基准测试辅助脚本 |
| `docs/` | 架构调研与数据集/基准文档 |

## 核心设计约束

- 主进程 `< 200 MB` 常驻内存、目标 `60 fps`、零 CUDA/TensorRT 常驻。
- 图像 warp 优先通过 VPI 3.2.4 VIC + `dmabuf_fd` 零拷贝执行。
- 仓库规则与红线见 [AGENTS.md](AGENTS.md)。

## 当前文档

- [EIS 架构与成熟方案复用评估](docs/eis_architecture_eval.md)
- [数据集、标定工具与量化评估方案](docs/datasets_and_bench.md)
