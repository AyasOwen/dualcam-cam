# Camera 项目架构与编码规范（CODING_STANDARDS）

> 本文档为 `/home/aa/Camera` 的**唯一架构与接口契约（SSOT）**。通用编码/反冗余/Self-Diff 纪律归全局 Skill `aya-eng`；内存、功耗与 SLA 基线见 [docs/PERF_BASELINE.md](PERF_BASELINE.md)。

---

## 1. 工作空间边界与构建分层

- **目录隔离**：所有代码、配置、脚本与文档严格限定在 `/home/aa/Camera` 内，严禁修改 `~/` 下其他目录。
- **可逆系统安装**：内核 `.ko`、`/boot/*.dtbo`、`/boot/extlinux/extlinux.conf` 变更必须收口到 `driver/scripts/install.sh` 与 `driver/scripts/uninstall.sh`，先备份 `.orig.bak`，支持 `--check` / `--dry-run`，绝不擅自 `reboot`。
- **分层链路**：`driver/`（`nv_imx219.ko` + DTBO，GNU Make Kbuild）→ `driver/sync/`（`libcam_kmd_sync.so`）→ `umd/cam_core/`（`libcam_core.so`）→ `umd/cam_chi/`（`libcam_chi.so`）→ `apps/preview_app/`（`camera_preview_app` 薄壳）。

---

## 2. 六边形架构与依赖方向（只允许由外向内）

1. `umd/cam_core/include/cam_core/domain/` 与 `umd/cam_chi/` **严禁 `#include` 任何 OS、socket、GStreamer、Argus 或 sysfs 头文件**。
2. 所有硬件/外部 I/O 能力必须先在 `umd/cam_core/include/cam_core/ports/` 定义纯虚接口（`ICameraSource`、`IConfigProvider`、`IKmdControl`、`IFrameComposer`），再在 `umd/cam_core/src/` 实现。
3. 依赖注入统一在 `apps/preview_app/src/main.cpp` 完成；UMD/App/Tests 统一通过 `cmake -G Ninja -S . -B build && cmake --build build -j4` 构建（GNU Make 仅用于 `driver/` Kbuild）。
4. 通用精简/反 AI-Slop 与 Self-Diff 纪律遵循 `aya-eng`；本项目热路径严禁逐像素加锁、堆分配或大结构体拷贝，场景未命中返回 `CAM_RESULT_SCENE_NOT_MATCHED`。内存度量口径与实机基线见 [docs/PERF_BASELINE.md](PERF_BASELINE.md)。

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
1. **预览关键路径隔离**：`StreamDispatch` 只允许等待纯 CPU 阶段（当前 `SceneAnalysis::Seq1`，未来 `EisWarp_Fence`），**严禁**依赖 HW IPC（`Slave3AIpc`）、重特征匹配（`ZoomSatAlign`）或传感器异步唤醒（`StandbyReady_Fence`）。
2. **Submit-Before-Signal & 全路径必 Signal**：同一 `request_id` 的所有 DRQ 节点必须全部 `Submit()` 后再 `Signal(SyncFrame_Fence)`；无论节点成功、跳过还是失败，输出 Fence 必须被 Signal，且汇聚节点（`StreamDispatch` / `AwbSync` / `Slave3AIpc` / `Hal3ResultJoin`）必须设置 `run_on_dep_error = true`，防止 `HAL3_ResultDone_Fence` 泄漏或 `inflight_q_` 死锁。
3. **跨请求生命周期 Fence 非阻塞观测**：传感器冷启/热切换等跨多帧操作使用独立 `StandbyReady_Fence` 在 `CHI_PowerCtrl` 后台线程执行，由 `FrameSyncEngine` 非阻塞感知；切入 `DUAL_SYNC` 时不清空活跃路队列，取消唤醒时立即 Signal 防止悬空。
4. **低频卡死可观测（Stall Watchdog）**：`CHI_ResultPipe` 以低频（~1Hz）调用 `DRQ::DumpPendingStalls(15000us)`，仅在真实超时卡死时通过 `UMD_LOG_FENCE`/`UMD_LOG_DRQ` 输出 `blocker_dep_name` 与未就绪依赖列表（包含未 Signal Fence 与未发布的 `PropertyId`），平时零日志刷屏。
5. **高通 CRM 丢帧短路与防爆发补帧契约**：当单帧等待超过 `3.3×` 帧周期（60fps 下 `55ms`；冷启动保护窗 `450ms`，切摄 VI 停流或 AEB 拍照窗放宽至 `110ms`），UMD 直接短路跳过整条 DRQ 管线，通过 `FrameSyncEngine::NotifyUmdFrameDrop`（仅清过期帧、保留刚到达的新帧）+ `IKmdControl::NotifyFrameDrop`（`nv_imx219.ko` `umd_drop_notify` sysfs）双向同步、日志打印 `frame=-1 [DROP]` 并跳过该 `req_id`（`CAM_RESULT_E_FRAME_DROP`），`ready_q_` 积压 `>1` 帧时自动丢弃旧帧只保留最新帧，彻底杜绝空窗后爆发式出帧。

### 3.3 CamX `NodeFactory` / `PipelineTopology` 与 `DRQ 3.0` `Seq1`/`Seq2` 调度规范（3A / EIS / OIS / AI 统一契约）
- **`NodeFactory` + `PipelineTopology` 统一入口（严禁每帧硬编码）**：所有算法与管线功能（含 `Hal3ResultJoinNode` 及未来 **`EisNode`** / **`OisNode`** / AI 节点）必须实现 `cam::core::ICamNode`（`umd/cam_core/include/cam_core/cam_node.hpp`），在初始化期一次性注册进 `NodeFactory` 并以声明式 `TopologyNodeSpec` 构建 `PipelineTopology`（`DualCameraService::InitNodeFactoryAndTopology()`，通过 `enabled_fn` 按帧裁剪双摄或限频节点）。`DualCameraService::ProcessResult()` 只允许统一调用 `pipeline_topology_.SubmitRequest(...)`，**严禁**在 `ProcessResult()` 中每帧硬编码节点编排或堆砌匿名 lambda。
- **`PropertyBus` 与 `CheckDependenciesMet()`**：Node 间通过强类型 `PropertyId` 读写单帧瞬态（`req_props`）与跨帧 Sticky（`sticky_props`）属性；DRQ 在 `CheckDependenciesMet()` 中同时校验 `wait_fences` 与 `required_properties`。
- **4 级共享优先级池 + 重节点 `Seq1`/`Seq2` 拆分**：DRQ 3.0 采用 4 线程共享优先级队列（`CRITICAL > NORMAL > LOW > BACKGROUND`，绑定 `{0,1,4,5}`，`max_concurrent_background = 1`，`SCHED_FIFO` + `RLIMIT_NICE` 回退）。重节点通过 `HasSeq2() = true` 拆为 `Execute()`（`Seq1`）与 `ExecuteSeq2()`（`Seq2`，优先级 `Seq2Priority()` 默认 `LowerPriority()`），`Seq1` 完成即 Signal 对应 Fence 并重入队 `Seq2` 放行同帧下游并行：
  - `SceneAnalysisNode`（`CRITICAL -> NORMAL`）：`Seq1` 32x18 快速屏检 + Overlay 快照放行 `StreamDispatch`；`Seq2` 160x90 全直方图/眩光 BFS/滞回 FSM。
  - `AeSyncNode`（`NORMAL -> LOW`）：`Seq1` 重叠区 YUV + AE 决策；`Seq2` AWB/CCM 耦合、色度闭环微调与阻尼平滑。
  - `ZoomSatAlignNode`（`NORMAL -> BACKGROUND`，`IsSeq2Detached() = true`）：`Seq1` `<0.25ms` 拷贝 36KB 灰度 ROI 后立即释放 DMA-BUF；`Seq2` 后台独立执行 ORB+KNN+RANSAC 并写入 Sticky `PropertyBus`，绝不阻塞 60Hz `Hal3ResultJoin`。
- **有状态 Node 跨帧串行与属性定稿红线**：
  - 任何持有跨帧可变状态的 Node（`SceneAnalysisNode` / `AeSyncNode` / `Slave3AIpcNode` / `ZoomSatAlignNode`）**必须**覆写 `IsStateful() = true`；DRQ 自动将 `req(N)::Seq1` 串联等待 `req(N-1)::SeqLast`（有 `Seq2` 时为 `Seq2`，否则为 `Seq1`，且跨帧错误隔离），杜绝乱序读写与状态撕裂。
  - **未定稿属性严禁挂 `Seq1` 提前释放**：凡在 `Seq2` 才完成最终写入的属性，下游节点必须等待 `Seq2` Fence，禁止为并行而提前挂接 `Seq1`（例如 `AeSync::Seq1` 发布的 `kPropAeDecision` 标记 `awb_ccm_finalized=false`，`AwbSync` 与 `Slave3AIpc` 必须等待 `AeSync::Seq2`；仅 `Seq1` 已定稿的属性如 `kPropSceneOverlay` 方可由 `StreamDispatch` 挂接 `SceneAnalysis::Seq1`）。

---

## 4. 二维正交独热位掩码与 Perfetto Trace 规范

### 4.1 独热位掩码（集中于 `common/include/cam_logmask.h`）
- 禁止在业务代码中散落自定义日志魔数；新增模块先在 `common/include/cam_logmask.h` 分配独热位并同步更新 `UmdLogGroupName()` / `TraceGroupName()`：
  - `kmdLogMask`：`ERR | PROBE | POWER | I2C | MODE | STREAM | EXPOSURE | GAIN | SYNC`
  - `umdLogMask`（L1 关键事件与 HAL3 周期摘要）与 `umdVerboseMask`（L2 逐帧细节，正交复用同一位表）：`STATUS | AE | STREAM | CONFIG | ZOOM | EIS | AI | PERF | SYNC | BUFQ | FENCE | POWER | PIPELINE | DRQ | HAL3 | 3A_SYNC | SCENE | GLARE | CAPTURE | LSC | MEM`
  - `traceMask`：骨架位 `FRAME_PIPE | SYNC | PIPELINE | DRQ | HAL3`（组合宏 `TRACE_MASK_SKELETON = 0x01D4`）、常规模块位 `KMD_ENTRY | UMD_ENTRY | HTTP_IO | 3A | ZOOM | SCENE | GLARE | CAPTURE | LSC | MEM`，以及重度按需子阶段位 `FENCE | DRQ_DETAIL | 3A_DETAIL | SAT_DETAIL | SCENE_DETAIL`（组合宏 `TRACE_MASK_DETAIL_ALL = 0x000F0020`）。

### 4.2 外部热重载配置（`config/cam_override_settings.txt`）
- 支持 `key=val;` 与逐行两种写法（`#` 注释、十六进制/十进制/布尔/枚举）。
- UMD 通过 `/reload-config` 热生效（同时支持 `hal3SummaryEveryN`、`sceneEnable`、`glareMode`、`photoMode`、`zoomSmoothMs`、`teleLscEnable` 等运行开关）；KMD 通过 `module_param` 同步至 `/sys/module/nv_imx219/parameters/{kmd_log_mask,trace_mask}`，零重编生效。

### 4.3 离线分离落盘与正交采样契约
- **严格分目录落盘（默认不刷终端）**：KMD -> `logs/kmd/`（`scripts/cam_diag.sh grab-kmd`），UMD -> `logs/umd/cam_umd_*.log`（10MB 轮转，仅 `--console-log` 回显），Trace -> `logs/trace/`。
- **Perfetto 双模抓取与分级开关（防 60fps 丢帧红线）**：关键函数/异步 Span 使用 `CAM_TRACE_SCOPE` / `CAM_TRACE_ASYNC_*` / `CAM_TRACE_COUNTER`，传感器出帧统一发射 `0 -> frame_seq -> 0` 竖针脉冲，DRQ 发射 `DRQ::(Exec|SchedDelay|WaitDep)[Node::Seq;req=...;blocker=...]` 供 `scripts/cam_trace_analyzer.py` 还原阻塞链。优先 `scripts/cam_diag.sh systrace [sec] [mask]`（`tools/tracebox` + `config/perfetto_camera.pbtx` -> `.pftrace`；无 `trace_marker` 权限时自动降级 `.json`）。
- **Trace/Log Mask 分级使用纪律**：过重的 Trace 打点或逐帧日志开销会直接触发 60fps 丢帧。常态运行保持 `traceMask=0x0000`、`umdVerboseMask=0x00000`；排障默认仅开启轻量骨架 `TRACE_MASK_SKELETON`（`0x01D4`），仅在定位特定子系统瓶颈时**单独按需点开** `TRACE_MASK_DETAIL_ALL` 中的对应子阶段位（`DRQ_DETAIL` / `3A_DETAIL` / `SAT_DETAIL` / `SCENE_DETAIL` / `FENCE`），**严禁一次性全开 `umdVerboseMask` + `traceMask`**，用完立即恢复 `config/cam_override_settings.txt`。公共 Trace/Log/热重载/内存采样统一封装于 `scripts/cam_debug_lib.py`；回归验收与基线刷新规则见 [docs/PERF_BASELINE.md](PERF_BASELINE.md)。
