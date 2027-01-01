# EIS 架构与成熟方案复用评估

> 状态：调研与骨架阶段（无板载实测数据）。本文所有能力判断均标注 `已核实`（上游公开仓库/官方文档）或 `推断 / 待实测`（需上板压测证实）。

## 1. 目标与硬性约束

- **部署目标**：Jetson Orin Nano（`aarch64`，JetPack / VPI 3.2.4）。
- **运行时门禁**：常驻内存 `< 200 MB`，目标 `60 fps`（单帧总预算 `16.67 ms`），主进程 **零 CUDA / 零 TensorRT 常驻**。
- **架构要求**：六边形分层（`domain/` 纯算法域零外部耦合），与 `libcam_sdk` 零拷贝对接。

## 2. `gyroflow-core` 三种复用方案对比

`gyroflow/gyroflow` 的核心引擎 `gyroflow-core` 为纯 Rust 实现（无 Qt / FFmpeg 硬依赖），内置逐行 Rolling Shutter 校正、镜头畸变建模与陀螺仪滤波（`已核实`），许可协议为 **GPL-3.0**（`已核实`）。生态内另有独立工具 `gyroflow/rollingshutter`（测读出时间）与 `gyroflow/rs-sync`（RS 视频-陀螺仪同步，GPL-3.0）。

| 维度 | 方案 A：`third_party/` git submodule + C FFI 适配 | 方案 B：GitHub Fork 魔改上游仓库 | 方案 C：纯数学最小摘取（C++20 洁净重写） |
| :--- | :--- | :--- | :--- |
| **实现路径** | `third_party/gyroflow` 锁定 commit，仅编译 `gyroflow-core` 为静态/动态库，在 `adapters/gyroflow/` 封装薄 `extern "C"` 适配层 | Fork 全仓后直接改业务与 C 接口，长期维护分叉分支 | 仅保留 SO(3) 积分、滤波、逐行 RS 投影与畸变映射数学公式，在 `domain/eis/` 用纯 C++20 实现 |
| **内存开销** | 中-低（纯 Rust 无 Qt/FFmpeg，但仍带 serde/json/镜头库数据结构；需裁掉 OpenCL/WGPU feature）`推断 / 待实测` | 中-高（易误引入 GUI/GPU/FFmpeg 依赖）`推断` | 最低（静态定长缓冲区，热路径零堆分配）`推断 / 待实测` |
| **实时延迟** | 低（Rust 算子计算本身快，主要开销在每帧跨 FFI 传参及生成控制点网格）`推断 / 待实测` | 同 A，易受上游重构影响 | 最低（可与 `VPIWarpMap` 控制点直接对齐，无中间格式转换）`推断 / 待实测` |
| **Orin Nano `aarch64` 交叉编译** | 中（需配置 `aarch64-unknown-linux-gnu` Rust 工具链 + `cargo-zigbuild` 或 sysroot linker，并在 CMake 中编排）`已核实可行 / 待实测` | 中-高（构建依赖面更大） | 低（纯 C++20 + CMake，与 `libcam_sdk` 同工具链零额外编译器）`推断` |
| **License 与合规风险** | **高风险（GPL-3.0 传染性）**：动态/静态链接进闭源商业主进程均触发 GPL-3.0 开源义务 `已核实` | **高风险（GPL-3.0）**：衍生作品必须以 GPL-3.0 开源 `已核实` | **低风险**（洁净室数学实现；若直接抄写 Rust 源码仍受 GPL-3.0 约束，必须基于论文/公式独立实现） |
| **升级与维护成本** | 低（上游更新仅 bump submodule commit + 回归 FFI 契约） | 高（长期 rebase 冲突成本大） | 中（初期建模/精度对齐耗时 1-2 周，后期零外部依赖冲突） |

### 核心选型建议

1. **验证与基线阶段（当前推荐）：先走方案 A（`third_party/` submodule + `adapters/gyroflow/` C FFI）**，但**仅裁剪编译 `gyroflow-core` 纯 CPU 数学计算子集**（关闭 OpenCL / WGPU / Qt / FFmpeg），在 PC 端快速建立高精度防抖基线，并用于和方案 C 做数值回归对拍（Diff）。
2. **闭源量产 / 极低内存兜底路径：并行预留 `domain/eis/` 洁净 C++20 端口（方案 C）**。由于架构采用六边形 `ports/` 抽象，后续若因 GPL-3.0 合规或 `< 200 MB` 实测不达标，可在不改动 `libcam_sdk` 与 `adapters/vpi_vic/` 的前提下平滑切换后端。
3. **不推荐方案 B（Fork 魔改）**：维护成本最高且无法规避 GPL-3.0 或工具链膨胀。

## 3. 对接板载 VPI 3.2.4 VIC 硬件 Warp

根据 NVIDIA VPI 3.2 官方文档（`已核实`）：
- `VPI_BACKEND_VIC` 为 Jetson 固定功能硬件加速器，支持对 `VPI_IMAGE_FORMAT_NV12` 执行硬件 `Remap`（`vpiSubmitRemap`），无需唤醒 GPU/CUDA/TRT。
- **硬约束**：
  1. `NV12` 输入/输出宽高**必须为偶数**；
  2. 坐标映射通过 `VPIWarpMap` 定义（支持稀疏控制点网格 + 双二次插值上采样，可大幅降低 CPU 计算量）；
  3. 零拷贝路径须基于 `NvBufSurface` / `NvSciBuf` / `dmabuf_fd` 包装 `VPIImage`，避免 CPU `memcpy`。

### 关键架构风险（`推断 / 待板载实测`）

- **逐帧动态 `VPIWarpMap` 更新开销**：`vpiCreateRemap(VPI_BACKEND_VIC, &warpMap, &payload)` 绑定静态/半静态映射表。逐帧 Rolling Shutter 防抖每帧都需要更新 `warpMap`：
  - 需在 Jetson Orin Nano 上实测「每帧重建/更新 `VPIPayload`」的 CPU/VIC 耗时与内存抖动；
  - 若每帧更新成本超出 `16.67 ms` 预算，备选方案为：降低控制点网格密度（例如 `16x16` 或 `32x32` 间隔）、双缓冲复用 `VPIPayload`，或评估静态镜头畸变表 + VIC `PerspectiveWarp`（仅适用于无显著逐行 RS 畸变场景）。
- **无 CUDA 常驻验证**：板载压测须用 `nvidia-smi` / `tegrastats` / `/proc/<pid>/maps` 确认未拉起 `libcuda`/`libcudart`/`libnvinfer` 常驻上下文。

## 4. Camera `libcam_sdk` 契约补齐清单

当前 `libcam_sdk` 若接入本仓 EIS 流水线，需补齐以下 4 项契约（均应遵循 Fail-Closed，缺失直接拒帧报错）：

| 补齐字段 / 能力 | 类型建议 | 用途与约束 |
| :--- | :--- | :--- |
| `readout_time_ns` | `uint64_t`（每 Sensor 模式/帧元数据） | Rolling Shutter 逐行时间戳：`t_row = t_frame_start + readout_time_ns * (y / H)`，禁止硬编码猜测值 |
| `warp_matrix` | 帧级 `float[9]` 或网格控制点句柄 | 传递单应变换（纯旋转/无 RS）或指向稀疏 `VPIWarpMap` 网格；与 `readout_time_ns` 协同 |
| `SceneState` | 强类型枚举/结构体 | 承载运动状态（悬停/高速机动/剧烈抖动/低照度等），供滤波平滑强度与受控降级决策 |
| `dmabuf_fd` | `int`（有效 fd + 生命周期/Release Fence） | 零拷贝输入/输出帧通道，配合 `Submit-Before-Signal` 防止复用踩内存；严禁静默回退 CPU 拷帧 |

## 5. 最小推进路线

1. 在 PC 端通过 `ports/` 定义 `IEisSolver`、`IWarpBackend`、`IImuSource`、`ICameraFrameSource` 接口。
2. 先在 `adapters/dataset/` 接入 `.gcsv` + 离线视频，用 `gyroflow-core`（方案 A，仅评估分支）跑通参考基线。
3. 在 Jetson Orin Nano 上写最小独立探针验证 `VPI 3.2.4 VIC` + `NV12` + 每帧动态 `VPIWarpMap` 耗时与 RSS（验证后再扩写全链路）。
