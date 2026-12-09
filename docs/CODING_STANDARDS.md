# Camera 项目架构与编码规范（CODING_STANDARDS）

> 本文档为 `/home/aa/Camera` 项目的**唯一规范事实来源（Single Source of Truth）**。后续所有模块开发（含主 Agent 与子 Agent）必须严格遵循本文档的架构边界、返回值约定、日志掩码体系与脚本兼容性规范。

---

## 1. 工作空间边界与语言分层

### 1.1 工作空间边界
- 所有源码、配置、脚本、文档与构建产物严格限定在 `/home/aa/Camera` 内，**禁止修改 `~/` 下任何其他目录**。
- 涉及系统级安装（`.ko`、`/boot/*.dtbo`、`/boot/extlinux/extlinux.conf`）必须全部收口到 `driver/scripts/install.sh` 与 `uninstall.sh`，先备份 `.orig.bak` 再修改，保证可逆。

### 1.2 语言与构建分层
| 目录 | 语言 / 构建工具 | 产物与职责 |
| :--- | :--- | :--- |
| `common/` | C / C++17 头文件 | 跨 KMD 与 UMD 共享的 `CamResult`、`LogMask` 与日志/Perfetto Trace 宏 |
| `config/` | `.txt` 纯文本 | 运行时外部覆盖配置（类似高通 `camxoverridesettings.txt`） |
| `driver/` | C + DTS + Make (Kbuild) | **KMD 内核层**：极简稳定 L4T OOT 模块（`nv_imx219.ko`）、自定义设备树与部署脚本 |
| `driver/sync/` | C++17 + CMake + Ninja | **KMD 驱动控制动态库 (`libcam_kmd_sync.so`)**：逻辑属 KMD 域、形态为用户态 `.so`（FrameSync / 未来 3A Sync / 传感器启停），便于安全高频 Debug |
| `umd/cam_core/` | C++17 + CMake + Ninja | **UMD 核心动态库 (`libcam_core.so`)**：对标高通 `CamX`（Domain / Ports / 基础采集、配置与 KMD 适配器） |
| `umd/cam_chi/` | C++17 + CMake + Ninja | **UMD 定制动态库 (`libcam_chi.so`)**：对标高通 `CHI`（多摄协同、FrameSync、未来 Zoom / EIS / AI 与场景决策） |
| `apps/` | C++17 + CMake + Ninja | **顶层应用壳子**（如 `camera_preview_app`）：仅链接 `.so`，不包含核心相机算法 |
| `scripts/` | Bash (`set -euo pipefail`) | 端到端验证与离线诊断工具脚本（`verify_cameras.sh`、`cam_diag.sh`） |

---

## 2. 六边形架构与动态库分层规范（Hexagonal + CamX/CHI）

用户态严格采用 **六边形架构（Ports & Adapters）+ 动态库分层（`.so`）**，依赖方向**只能由外向内**：

```text
umd/
├── cam_core/              # -> build/lib/libcam_core.so (对标 CamX)
│   ├── include/cam_core/
│   │   ├── domain/        # 领域模型（纯数据结构与值对象，零硬件/I/O 依赖）
│   │   ├── ports/         # 端口纯虚接口（I*，仅依赖 domain/ 与 common/）
│   │   └── adapters/      # Outbound Adapters 公开头（Argus/GStreamer、TxtConfig、KmdSysfs、Composer）
│   └── src/               # Outbound Adapters 实现
└── cam_chi/               # -> build/lib/libcam_chi.so (对标 CHI)
    ├── include/cam_chi/   # 多摄编排与算法公开接口（DualCameraService、未来 FrameSync/Zoom/EIS/AI）
    └── src/               # 仅依赖 cam_core/domain、cam_core/ports 与 common/
apps/
└── preview_app/           # -> build/bin/camera_preview_app（Inbound Adapter：HTTP MJPEG + Composition Root）
```

### 强制约束
1. **`umd/cam_chi/` 与 `umd/cam_core/domain/` 禁止直接 `#include` 任何硬件/OS/第三方 I/O 头文件**（如 `<sys/socket.h>`、`<gst/gst.h>`、`nvargus`、sysfs 路径操作等）。
2. 所有外部能力必须先在 `cam_core/ports/` 定义纯虚接口（如 `ICameraSource`、`IConfigProvider`、`IKmdControl`），再在 `cam_core/src/` 实现并打包进 `libcam_core.so`。
3. 所有多摄协同、帧同步、Zoom、EIS、AI 算法必须沉淀在 `umd/cam_chi/` 产出 `.so` 动态库（未来大型算法可独立拆分 `libchi_*.so` 插件），**严禁把核心算法塞进 `apps/`**。
4. 依赖注入统一在 `apps/*/src/main.cpp`（Composition Root）完成组装；顶层使用 `cmake -G Ninja -S . -B build && cmake --build build` 统一构建。

---

## 3. CamX/CHI 风格返回值规范（`CamResult`）

所有非平凡业务函数、端口方法与驱动辅助函数统一返回 `CamResult`（定义于 `common/include/cam_result.h`），通过输出参数或上下文结构体传递数据：

```cpp
CamResult EvaluateNightScene(const FrameMeta& meta, NightParams* outParams);
```

### 3.1 返回值分类与处理约定
- **成功（`== CAM_RESULT_SUCCESS`）**：正常推进主流程。
- **错误（`< 0`，如 `CAM_RESULT_E_FAILED` / `E_TIMEOUT` / `E_INVALID_PARAM` / `E_IO` / `E_NOT_READY`）**：
  - 调用方必须检查返回值（可用 `CAM_FAILED(res)` / `CAM_SUCCEEDED(res)`）。
  - 按对应模块 LogMask 打印错误原因与错误码字符串 `CamResultToStr(res)`，然后决定：向上透传错误，或触发降级策略。
- **可控非致命状态（`> 0`）**：
  - `CAM_RESULT_E_DEGRADED`：局部能力降级但主流程可继续（例如双摄中一路超时，另一路正常出图并叠加降级提示占位）。
  - `CAM_RESULT_SCENE_NOT_MATCHED`：场景未命中（例如夜景检测返回此值，调用方据此跳过夜景算法管线，不视为系统故障）。

---

## 4. CamX/CHI 风格独热位掩码日志规范（`LogMask`）

### 4.1 独立文件与独热编码（One-Hot Bitmask）
- 所有位掩码集中定义在 **`common/include/cam_logmask.h`**，各模块统一引用，禁止在业务代码中散落自定义魔数。
- 每个模块组内采用**独热位编码（`1U << bit`）**，二进制每一位代表一个独立子功能开关（例如 `0b01` 开 `STATUS`，`0b10` 开 `AE`，`0b11` 同时开启两者）。
- 当前划分的掩码域（后续新增子系统可按同样规则扩展）：
  - `kmdLogMask`：内核驱动层（`ERR` / `PROBE` / `POWER` / `I2C` / `MODE` / `STREAM` / `EXPOSURE` / `GAIN` / `SYNC`）
  - `umdLogMask`：用户态核心与算法层（`STATUS` / `AE` / `STREAM` / `CONFIG` / `ZOOM` / `EIS` / `AI` / `PERF` / `SYNC` / `BUFQ` / `FENCE` / `POWER` / `PIPELINE` / `DRQ` / `HAL3` / `3A_SYNC`）
  - `traceMask`：关键函数进出与耗时打点（`KMD_ENTRY` / `UMD_ENTRY` / `FRAME_PIPE` / `HTTP_IO` / `SYNC` / `FENCE` / `PIPELINE` / `DRQ` / `HAL3` / `3A` / `ZOOM`）

### 4.2 外部文本配置文件（`config/cam_override_settings.txt`）
- 支持分号分隔（`traceMask=0xfff;kmdLogMask=0x12345;`）与逐行 `key=value` 两种写法，忽略 `#` 注释与空白，数值支持 `0x` 十六进制及十进制。
- **UMD 热生效**：`TxtConfigProvider` 在启动时读取，并支持运行时通过 `/reload-config`（或显式调用 `Reload()`）热重载，无需重启进程。
- **KMD 热生效**：Linux 内核模块通过 `module_param(kmd_log_mask, uint, 0644)` 与 `module_param(trace_mask, uint, 0644)` 暴露 `/sys/module/nv_imx219/parameters/{kmd_log_mask,trace_mask}`；由 `KmdSysfsAdapter` 或 `driver/scripts/apply_logmask.sh` 将 `txt` 中的值同步到 sysfs，实现**改 txt 即刻生效、无需重编驱动或重启板卡**。

### 4.3 埋点与离线落盘原则（KMD / UMD / Trace 严格分离）
- **默认落盘文件、不刷终端**：所有抓取与运行日志默认存为独立文件，不污染终端输出。
- **KMD（内核态）**：严格通过内核日志通道（`dev_info`/`dev_err` + `kmd_log_mask`），在 `probe` / `remove` / `power_on` / `power_off` / `set_mode` / `start_streaming` / `stop_streaming` / `set_exposure` / `set_gain` / 关键 I2C 错误处埋点；通过 `scripts/cam_diag.sh grab-kmd` 从内核日志仅过滤 Camera 相关条目单独保存至 `logs/kmd/cam_kmd_*.log`。
- **UMD（用户态）**：`LogManager` 直接落盘至独立文件 `logs/umd/cam_umd_*.log`（按 10MB 轮转，零系统杂音，仅显式传 `--console-log` 时才回显终端）。
- **Perfetto 全栈 Trace（官方 `tracebox` 精简配置）**：关键管线、跨线程异步 Span 与针状帧号事件使用 `CAM_TRACE_SCOPE` / `CAM_TRACE_ASYNC_BEGIN` / `CAM_TRACE_ASYNC_END` / `CAM_TRACE_COUNTER` 埋点（传感器出帧统一采用 `0 -> frame_seq -> 0` 竖针脉冲），支持双模输出：
  - **标准系统级模式（推荐、配置 `tracefs` 权限后无需每次 `sudo`）**：`scripts/cam_diag.sh systrace [sec] [mask]` 调用官方 `tools/tracebox` 与精简配置 `config/perfetto_camera.pbtx`，仅抓取 Camera 进程 `atrace`（`/sys/kernel/tracing/trace_marker`）及必要调度/CPU 频点事件，输出原生 `logs/trace/cam_perfetto_*.pftrace`；
  - **无权限降级模式**：`scripts/cam_diag.sh trace [sec] [mask]` 输出用户态 `logs/trace/cam_trace_*.json`；
  - **自动化 SLA 回归**：`python3 scripts/test_trace_perf.py --capture 5` 自动检测 `trace_marker` 权限（优先 `systrace` 并传入 `0x07FE` 全掩码），解析帧率、Sync 偏差及 DRQ/HAL3 节点耗时；
  - **可视化与归档**：`.pftrace` 与 `.json` 均可直接拖入 `https://ui.perfetto.dev` 可视化，并通过 `scripts/cam_diag.sh dump` 打包至 `dumps/`。
- **热路径克制**：高频逐帧日志必须归入专用位（如 `KMD_LOG_I2C` / `UMD_LOG_PERF`），默认 `cam_override_settings.txt` 中保持关闭，避免刷屏拖慢帧率。

---

## 5. 脚本兼容性与可复现性规范

所有安装、构建与验证脚本（`driver/Makefile`、`driver/scripts/*.sh`、`scripts/*.sh`）必须遵守：
1. **严格模式**：Bash 脚本统一以 `#!/usr/bin/env bash` 和 `set -euo pipefail` 开头。
2. **零硬编码环境**：动态获取 `KVER=$(uname -r)`、`/etc/nv_tegra_release`、`KDIR=/lib/modules/${KVER}/build`、`OOT_DIR=/usr/src/nvidia/nvidia-oot` 以及本机 `/boot/extlinux/extlinux.conf` 中的 `PARTUUID` 与内核启动参数。
3. **幂等与可演练**：系统修改脚本必须支持 `--check`（环境兼容性检查）与 `--dry-run`（仅预览不落盘），并通过标记区块（`# BEGIN ...` / `# END ...`）保证重复执行幂等、卸载脚本可完整回滚。
4. **安全门禁**：安装脚本绝不擅自触发 `reboot`，由调用方确认后手动或显式执行。

---

## 6. Git 版本管理与提交规范

1. **仓库边界**：`/home/aa/Camera` 为独立 Git 仓库，所有构建产物（`*.ko`、`*.o`、`*.mod*`、`*.dtbo`、`app/build/`、临时抓图等）均通过 `.gitignore` 排除，严禁提交二进制编译产物。
2. **原子提交（每次修改必提交）**：每完成一个独立子任务、功能变更、规范更新或 Bug 修复，必须立即执行 `git status` 检查并通过 `git commit` 生成清晰记录，不将无关改动混入同一提交。
3. **Commit Message 约定（Conventional Commits）**：
   - `docs:` 文档与规范更新（如 `docs: add Git workflow rule to CODING_STANDARDS`）
   - `feat:` 新增功能/驱动/脚本（如 `feat(driver): integrate kmdLogMask into nv_imx219`）
   - `fix:` 缺陷修复
   - `refactor:` 架构或代码重构
   - `chore:` 构建/配置/忽略文件维护
4. **提交前自检**：提交前需确认无越界文件、无未验证的破坏性改动，并通过对应层级的编译或 `--dry-run` 校验。

