# 真实抖动数据集、标定工具与量化评估方案

> 本仓仅管理下载索引、解析适配契约与评估标准；**数据集本体统一存放于 `data/`（已被 `.gitignore` 忽略），严禁提交至 Git。**

## 1. 候选数据集对比（真实抖动 + IMU）

| 数据集 / 格式 | 来源（`已核实`） | 内容与时间对齐特点 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`sjtu-medialab/deep_imu_vs`** | GitHub `sjtu-medialab/deep_imu_vs`（*Deep Online Video Stabilization Using IMU Sensors*） | 提供 `ori_data` 子集：抖动原始 MP4 视频 + 按帧时间戳对齐并标定过的三轴陀螺仪 `gyro_frame.txt` 与加速度计 `gsensor_frame.txt` | PC 端快速跑通离线防抖回归、对比滤波平滑算法与在线延迟影响 |
| **GoPro-Gyro Dataset + `crisp`** | 瑞典林雪平大学 ICRA 论文 *Gyroscope-based video stabilisation with auto-calibration*；工具库 GitHub `hovren/crisp` | 真实 GoPro 视频 + 原始高频陀螺仪日志；配套 Python 联合标定工具 `crisp`（含 `gopro_dataset_example.py`） | 联合标定相机-IMU 旋转外参、时间偏移（time offset）、陀螺仪零偏及 Rolling Shutter 模型验证 |
| **ArduPilot 日志（`.bin` / `.log`）** | ArduPilot 飞控原生 DataFlash 日志；Gyroflow 原生支持直接拖入读取 | 使用 `TimeUS` 微秒单调时钟；开启视频防抖日志需配置 `LOG_BITMASK` 对应 bit（Copter/Rover bit 20 = `+1048576`，Plane bit 21 = `+2097152`）、`SCHED_LOOP_RATE >= 300Hz`、`LOG_FILE_DSRMROT = 1` | 无人机真实飞行高频振动回放、飞控 IMU 接入协议对齐 |
| **Gyroflow `.gcsv` 格式** | Gyroflow 官方自定义文本格式 | 纯文本表头含 `tscale`（时间戳转秒缩放因子，如毫秒为 `0.001`）、`frame_readout_time`（ms）、`frame_readout_direction`（`0` 正扫 / `1` 反扫） | 内部统一中间格式：把自定义板载 IMU + `libcam_sdk` 录制数据转为 `.gcsv`，直接复用 Gyroflow GUI/CLI 做交叉核对 |

## 2. Rolling Shutter 读出时间与相机-IMU 标定工具复用

禁止手写标定求解器，按阶段复用成熟工具：

1. **读出时间（`readout_time_ns`）标定**：
   - 工具：`gyroflow/rollingshutter`（`已核实`）或 Gyroflow 内置 Rolling Shutter 标定流程。
   - 方法：拍摄高频旋转/摆动/快速平移标定序列，估算出 `frame_readout_time`（ms），换算为 `readout_time_ns = round(frame_readout_time_ms * 1e6)` 写入本机标定配置。
   - 约束：**每个 Sensor 分辨率/帧率/裁切模式必须单独标定**，禁止复用不同 binning 模式的读出时间。
2. **相机-IMU 时间偏移与旋转外参标定**：
   - Python 离线工具：`hovren/crisp`（基于 GoPro-Gyro 联合标定方法，输出时间偏移、陀螺仪零偏与 3D 旋转外参）。
   - 多传感器通用备选：`ethz-asl/kalibr`（支持 Rolling Shutter 相机模型与相机-IMU 联合标定）。
3. **验证闭环**：标定结果导出后，在 `tests/` 中通过 `adapters/dataset/` 读取并验证重投影残差与视觉果冻效应消除效果。

## 3. 量化评估指标与 Before→After 门禁

所有算法/参数变更必须按统一口径出具 **Before → After 量化对比表**，并遵循 `aya-eng` 证据边界（标清 `实测 / 推断`，禁止用降采样预览流代替原生分辨率判定画质）：

| 类别 | 指标 | 计算 / 采集口径 | 目标或关注点 |
| :--- | :--- | :--- | :--- |
| **防抖效果** | 残余高频抖动能量 | 相邻帧光流/特征点平移与旋转角速度 FFT 高频段能量占比（`> 2 Hz`） | Before→After 显著下降 |
| **稳定性与保真** | 裁剪比例（Crop Ratio） / 黑边率 | 输出有效视场面积占比与越界像素比例 | 严禁异常黑边或过度裁剪 |
| **Rolling Shutter** | 垂直线斜率残差（Skew / Jello） | 标定板/建筑竖直线在急转帧中的角度偏差 | 相比无 RS 补偿明显收敛 |
| **几何质量** | Inter-frame Transformation Fidelity (ITF) / PSNR | 稳定后相邻帧对齐 PSNR | 与 `gyroflow-core` 基线对齐 |
| **板载实时性** | FPS / 端到端单帧延迟（P50 / P95 / P99） | 原生分辨率、`60 fps` 连续运行（禁用同时全开 Verbose + 高频 Trace） | P95 `< 16.67 ms`，无持续掉帧 |
| **板载资源** | 主进程 RSS / PSS & GPU/CUDA 常驻检查 | `smem`/`/proc/<pid>/smaps_rollup` + `tegrastats`；单独标注 NvMap/DMA-BUF 共享页 | 常驻 `< 200 MB`，零 CUDA/TRT 上下文 |

## 4. `adapters/dataset/` 最小数据契约建议

在后续实现 `adapters/dataset/` 时，统一归一化为域内时间同步结构（单位强约束）：

- **IMU 样本**：`timestamp_ns`（单调时钟）、`gyro_rad_s[3]`、`accel_m_s2[3]`（可选）。
- **视频帧元数据**：`frame_id`、`timestamp_ns`（帧曝光起始或行中心须在配置中显式声明）、`readout_time_ns`、`width`/`height`（偶数检查）。
- **缺失字段行为**：任何时间戳单位歧义或缺失 `readout_time_ns` 均须显式报错（Fail-Closed）。
