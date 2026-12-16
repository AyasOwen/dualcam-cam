# Camera 项目架构与编码规范（CODING_STANDARDS）

> 本文档为 `/home/aa/Camera` 的**唯一架构与接口契约（Single Source of Truth）**。实操 Playbook、Trace/Log 排障速查与硬件坑点见 `jetson-argus-camx-dev` Skill。

---

## 1. 工作空间边界与构建分层

- **目录隔离**：所有代码、配置、脚本与文档严格限定在 `/home/aa/Camera` 内，严禁修改 `~/` 下其他目录。
- **可逆系统安装**：内核 `.ko`、`/boot/*.dtbo`、`/boot/extlinux/extlinux.conf` 变更必须收口到 `driver/scripts/{install,uninstall}.sh`，先备份 `.orig.bak`，支持 `--check` / `--dry-run`，绝不擅自 `reboot`。

| 目录 | 语言 / 构建 | 产物与职责 |
| :--- | :--- | :--- |
| `common/` | C / C++17 头文件 | 跨 KMD/UMD 共享 `CamResult`、独热 `LogMask`/`TraceMask` 与日志/Perfetto 宏 |
| `config/` | `.txt` / `.pbtx` | 运行时热重载配置（`cam_override_settings.txt`）与官方 Perfetto `tracebox` 配置 |
| `driver/` | C + DTS + Kbuild | **KMD 内核层**：极简稳定 `nv_imx219.ko`、双摄 DTBO 与可逆安装脚本 |
| `driver/sync/` | C++17 + CMake/Ninja | **`libcam_kmd_sync.so`**：KMD 域用户态控制（`FrameSyncEngine`、启停与预热门控） |
| `umd/cam_core/` | C++17 + CMake/Ninja | **`libcam_core.so`（CamX）**：Domain 模型、纯虚 `ports/`、`DRQ`/`CamFence`/`CamPipeline` 及 Argus/Storage/Composer 适配器 |
| `umd/cam_chi/` | C++17 + CMake/Ninja | **`libcam_chi.so`（CHI）**：`DualCameraService`、3A Sync、SceneAnalyzer、去反光、ZSL/HDR、SAT Zoom、逆 LSC 等全部算法 |
| `apps/` | C++17 + CMake/Ninja | 顶层薄壳（`camera_preview_app`）：Composition Root 注入 + 轻量 HTTP 调试界面，禁止写核心算法 |
| `scripts/` | Bash / Python3 | Perfetto SLA（`test_trace_perf.py`）、四层诊断（`cam_tiered_verify.py`）、原生 NV12 验收（`verify_native_iq.py` / `verify_zoom_continuity.py`）、负载压测（`cam_load_test.py`）与离线抓包（`cam_diag.sh`） |

---

## 2. 六边形架构与反冗余规范（Hexagonal + Minimal Diff）

### 2.1 强制依赖方向（只允许由外向内）
1. `umd/cam_core/domain/` 与 `umd/cam_chi/` **严禁 `#include` 任何 OS、socket、GStreamer、Argus 或 sysfs 头文件**。
2. 所有硬件/外部 I/O 能力必须先在 `umd/cam_core/include/cam_core/ports/` 定义纯虚接口（`ICameraSource`、`IConfigProvider`、`IKmdControl`、`IFrameComposer`），再在 `umd/cam_core/src/` 实现。
3. 依赖注入统一在 `apps/preview_app/src/main.cpp` 完成；统一通过 `cmake -G Ninja -S . -B build && cmake --build build` 构建。

### 2.2 精简代码与反 AI-Slop 约束
1. **先减法后加法**：清理僵尸适配器、无用依赖与重复逻辑后再加新代码；禁止发明无实际需求支撑的兼容层与过度抽象。
2. **只写解释“为什么”的注释**：保留硬件约束、物理公式与线程安全契约注释，不写复述代码字面意思的废话注释。
3. **热路径零无谓开销**：场景未命中返回 `CAM_RESULT_SCENE_NOT_MATCHED`；热循环内禁止逐像素加锁、堆分配或重复拷贝大结构体。
4. **Orin Nano 4GB `nvargus-daemon` 内存度量铁律**：`nvargus-daemon` 属 `root` 进程，`cam_load_test.py` 必须用 `sudo python3` 运行才能读取真实 `/proc/<pid>/smaps_rollup` RSS/PSS；无 `sudo` 时回退到 `/proc/<pid>/status` `VmRSS`（虚高 `~+90~140 MB` Tegra NvMap 映射）。

---

## 3. 返回值规范（`CamResult`）

所有非平凡函数统一返回 `CamResult`（`common/include/cam_result.h`），通过输出参数传值：
- **`== CAM_RESULT_SUCCESS`**：正常推进。
- **`< 0`（`E_FAILED` / `E_TIMEOUT` / `E_INVALID_PARAM` / `E_IO` / `E_NOT_READY` / `E_BUSY` / `E_NOT_SUPPORTED`）**：调用方必须用 `CAM_FAILED(res)` 检查并按对应 `LogMask` 打印 `CamResultToStr(res)`，决定透传或降级。
- **`> 0`（非致命可控状态）**：
  - `CAM_RESULT_E_DEGRADED`：局部降级但主流程继续（如单摄在线、AEB 缺帧由 ZSL 补帧、切模式宽限期单帧透传）。
  - `CAM_RESULT_SCENE_NOT_MATCHED`：场景未命中或模块未激活，零开销跳过。

### 3.1 高通 CamX/CHI 节点健壮性与透传兼容哲学
- **全量拓扑、按需透传**：Pipeline DAG 保持完整结构（如单摄下的 `3ASync`/`ZoomSatAlign`，或未来未开启的 `EIS`），节点未启用或前置条件不满足时返回 `CAM_RESULT_SCENE_NOT_MATCHED`（或 `CAM_RESULT_E_DEGRADED`），**严禁阻塞或破坏下游节点执行**。
- **返回值变更原则**：不为了新特性随意破坏既有 `CamResult` 语义；只在需要区分“可降级透传”与“硬错误中止”时收敛返回码，确保前向/后向兼容。

### 3.2 DRQ Dependency 与 `CamFence` 强制契约
1. **预览关键路径隔离**：`StreamDispatch` 只允许等待纯 CPU 节点（当前 `Scene_EarlyFence`，未来 `EisWarp_Fence`），**严禁**依赖 HW IPC（`Slave3AIpc`）、重特征匹配（`ZoomSatAlign`）或传感器异步唤醒（`StandbyReady_Fence`）。
2. **Submit-Before-Signal & 全路径必 Signal**：同一 `request_id` 的所有 DRQ 节点必须全部 `Submit()` 后再 `Signal(SyncFrame_Fence)`；无论节点成功、跳过还是失败，输出 Fence 必须被 Signal，且汇聚节点（`StreamDispatch` / `3ASyncSlave` / `Hal3ResultJoin`）必须设置 `run_on_dep_error = true`，防止 `HAL3_ResultDone_Fence` 泄漏或 `inflight_q_` 死锁。
3. **跨请求生命周期 Fence 非阻塞观测**：传感器冷启/热切换等跨多帧操作使用独立 `StandbyReady_Fence` 在 `CHI_PowerCtrl` 后台线程执行，由 `FrameSyncEngine` 非阻塞感知；切入 `DUAL_SYNC` 时不清空活跃路队列，取消唤醒时立即 Signal 防止悬空。
4. **低频卡死可观测（Stall Watchdog）**：`CHI_ResultPipe` 以低频（~1Hz）调用 `DRQ::DumpPendingStalls(15000us)`，仅在真实超时卡死时通过 `UMD_LOG_FENCE`/`UMD_LOG_DRQ` 输出 `blocker_dep_name` 与未就绪依赖列表（包含未 Signal Fence 与未发布的 `PropertyId`），平时零日志刷屏。
5. **高通 CRM 丢帧短路与防爆发补帧契约**：当单帧等待超过 `3.3×` 帧周期（60fps 下 `55ms`；冷启动保护窗 `450ms`，切摄 VI 停流或 AEB 拍照窗放宽至 `110ms`），UMD 直接短路跳过整条 DRQ 管线，通过 `FrameSyncEngine::NotifyUmdFrameDrop`（仅清过期帧、保留刚到达的新帧）+ `IKmdControl::NotifyFrameDrop`（`nv_imx219.ko` `umd_drop_notify` sysfs）双向同步、日志打印 `frame=-1 [DROP]` 并跳过该 `req_id`（`CAM_RESULT_E_FRAME_DROP`），`ready_q_` 积压 `>1` 帧时自动丢弃旧帧只保留最新帧，彻底杜绝空窗后爆发式出帧。

### 3.3 CamX `ICamNode` 拆分与 `DRQ 2.0` 调度规范（3A / EIS / OIS / AI 统一契约）
- **万物皆 Node（强制拆分习惯）**：所有算法与管线功能必须实现 `cam::core::ICamNode`（`umd/cam_core/include/cam_core/cam_node.hpp`），严禁在 `DualCameraService` 中堆砌匿名 lambda。3A 已拆分为 `SceneAnalysisNode`、`AeSyncNode`、`AwbSyncNode`、`Slave3AIpcNode`；后续新增 **`EisNode`**、**`OisNode`**、AI 节点等一律按独立 `ICamNode` 接入。
- **`PropertyBus`（`GetId`/`GetProperty`）与 `CheckDependenciesMet()`**：Node 间通过强类型 `PropertyId` 读写数据（支持单帧瞬态与跨帧 Sticky 属性）；DRQ 2.0 通过 `CheckDependenciesMet()` 同时校验 `wait_fences` 与 `required_properties`。
- **共享优先级线程池 + 两段式 Early-Fence**：DRQ 2.0 采用 4 线程共享优先级队列（`CRITICAL > NORMAL > BACKGROUND`，绑定 `{0,1,4,5}`，任何就绪 Node 自动落到最空闲 Worker，与高通 CamX 一致），并限制 `max_concurrent_background = 1`。支持 TFE 式 `early_fence`（如 `SceneAnalysisNode` 填完 Overlay 即刻 Signal `Scene_EarlyFence` 放行 `StreamDispatchNode`，尾部非关键逻辑延后完成）。
- **动态 `UsecaseTopology` 裁剪与 Detached 侧枝**：单摄态绝不提交双摄 Node（`AeSync`/`AwbSync`/`ZoomSatAlign`），消除无效调度与 Trace 噪音；低频重算力节点（`>3ms`，如 20ms `ZoomSatAlignNode`）必须标记 `BACKGROUND` + `detached = true`，将结果写入 Sticky `PropertyBus`，绝不阻塞 60Hz `Hal3ResultJoin`。

---

## 4. 二维正交独热位掩码与 Perfetto Trace 规范

### 4.1 独热位掩码（集中于 `common/include/cam_logmask.h`）
- 禁止在业务代码中散落自定义日志魔数；新增模块先在 `cam_logmask.h` 分配独热位并同步更新 `UmdLogGroupName()` / `TraceGroupName()`：
  - `kmdLogMask`：`ERR | PROBE | POWER | I2C | MODE | STREAM | EXPOSURE | GAIN | SYNC`
  - `umdLogMask`（L1 关键事件与 HAL3 周期摘要）与 `umdVerboseMask`（L2 逐帧细节，正交复用同一位表）：`STATUS | AE | STREAM | CONFIG | ZOOM | EIS | AI | PERF | SYNC | BUFQ | FENCE | POWER | PIPELINE | DRQ | HAL3 | 3A_SYNC | SCENE | GLARE | CAPTURE | LSC | MEM`
  - `traceMask`：`KMD_ENTRY | UMD_ENTRY | FRAME_PIPE | HTTP_IO | SYNC | FENCE | PIPELINE | DRQ | HAL3 | 3A | ZOOM | SCENE | GLARE | CAPTURE | LSC | MEM`

### 4.2 外部热重载配置（`config/cam_override_settings.txt`）
- 支持 `key=val;` 与逐行两种写法（`#` 注释、十六进制/十进制/布尔/枚举）。
- UMD 通过 `/reload-config` 热生效（同时支持 `hal3SummaryEveryN`、`sceneEnable`、`glareMode`、`photoMode`、`zoomSmoothMs`、`teleLscEnable` 等运行开关）；KMD 通过 `module_param` 同步至 `/sys/module/nv_imx219/parameters/{kmd_log_mask,trace_mask}`，零重编生效。

### 4.3 离线分离落盘与分层验证
- **严格分目录落盘（默认不刷终端）**：KMD -> `logs/kmd/`（`cam_diag.sh grab-kmd`），UMD -> `logs/umd/cam_umd_*.log`（10MB 轮转，仅 `--console-log` 回显），Trace -> `logs/trace/`。
- **Perfetto 双模抓取**：关键函数/异步 Span 使用 `CAM_TRACE_SCOPE` / `CAM_TRACE_ASYNC_*` / `CAM_TRACE_COUNTER`，传感器出帧统一发射 `0 -> frame_seq -> 0` 竖针脉冲。优先 `cam_diag.sh systrace [sec] [mask]`（官方 `tools/tracebox` + `config/perfetto_camera.pbtx` -> `.pftrace`）；无 `trace_marker` 权限时自动降级 `.json`。
- **严禁一次性全开 `umdVerboseMask` + `traceMask`**：公共 Trace/Log/配置热重载/进程占用采样统一封装在 `scripts/cam_debug_lib.py`（禁止重复造轮子）。日常按 `scripts/cam_tiered_verify.py`（4 层正交掩码）排查，负载压测用 `scripts/cam_load_test.py --stress-cores 3`，CPU 指令数/功耗热点用 `scripts/cam_flamegraph.py`（`perf` 硬件 `instructions`/`cycles` 火焰图 + `tegrastats` mW），画质验收统一通过 `scripts/verify_native_iq.py` 读取 `/capture-yuv` 原生 `1280×720` NV12。
- **定期清理策略**：定期清理 `logs/{kmd,umd,trace}/` 历史文件（仅保留当前活跃日志、最近 5 份 `.pftrace`/`.json`/火焰图及 `load_baseline.json`）与压测残留的 `captures/video/*.nv12`，避免 Jetson 磁盘膨胀影响 60fps 落盘。

---

## 5. 脚本可复现性与 Git 纪律

- **Bash 脚本**：统一 `#!/usr/bin/env bash` + `set -euo pipefail`，动态读取 `KVER=$(uname -r)` 与本机 `PARTUUID`，支持幂等、`--check`、`--dry-run`。
- **Git 原子提交**：遵循 Conventional Commits（`feat:` / `fix:` / `perf:` / `refactor:` / `docs:` / `chore:`），构建产物与运行期标定/抓拍文件由 `.gitignore` 排除；提交前执行 `git status` / `git diff --stat` 自检，确保无越界文件、无残留调试配置与临时文件。

---

## 6. 双目内参/外参 & IMU 联合标定契约（预留接口与刚体约束）

- **热加载接口**：`config/cam_override_settings.txt` 预留 `stereoCalibPath=<path.yaml>`（标准 OpenCV `FileStorage` YAML/XML，含 `K0, D0, K1, D1` 及可选 `R, T`）。路径为空或文件不存在时，`OnlineSpatialAligner::LoadStereoCalibration()` 返回 `CAM_RESULT_SCENE_NOT_MATCHED` 并**零开销无缝回退至在线 ORB 4-DoF 对齐**；加载有效内参后自动对 ORB 特征点执行 `cv::undistortPoints` 去畸变并以 `tele_fx / wide_fx` 作为光学倍率先验。
- **标定刚体约束（物理铁律）**：
  1. **内参（$K, D$）**：仅与镜头光路和焦距相关；只要不拧动调焦环/不换镜头，整组模组拆装或装机后依然永久有效。
  2. **双目外参（$R_{w\to t}, t_{w\to t}$）**：依赖 CAM0 与 CAM1 之间的**刚体相对位姿**；桌面软排线测试阶段无需做外参标定，须等双目固定至无人机刚性支架后再标定一次。
  3. **相机-IMU 外参（$T_{\text{cam}\_\text{imu}}$）**：要求双目支架与 IMU 刚性固连在同一块机身/减震板上（三者相对位置不可松动）；若相机装在独立活动云台上，则不能使用固定外参，需结合云台编码器实时解算。
  4. **3D 视差边界**：即使双目内外参 100% 精确，单一 2D 变换也无法同时对齐近景（~1m）与远景（~3m）；因此切换前融合必须采用**边缘梯度视差硬剔除 + 高频细节注入**（严禁对未对齐前景做原始像素覆盖）。
