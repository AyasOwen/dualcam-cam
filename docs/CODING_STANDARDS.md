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
| `scripts/` | Bash / Python3 | Perfetto SLA（`test_trace_perf.py`）、四层诊断（`cam_tiered_verify.py`）、原生 NV12 验收（`verify_native_iq.py`）与离线抓包（`cam_diag.sh`） |

---

## 2. 六边形架构与反冗余规范（Hexagonal + Minimal Diff）

### 2.1 强制依赖方向（只允许由外向内）
1. `umd/cam_core/domain/` 与 `umd/cam_chi/` **严禁 `#include` 任何 OS、socket、GStreamer、Argus 或 sysfs 头文件**。
2. 所有硬件/外部 I/O 能力必须先在 `umd/cam_core/include/cam_core/ports/` 定义纯虚接口（`ICameraSource`、`IConfigProvider`、`IKmdControl`、`IFrameComposer`），再在 `umd/cam_core/src/` 实现。
3. 依赖注入统一在 `apps/preview_app/src/main.cpp` 完成；统一通过 `cmake -G Ninja -S . -B build && cmake --build build` 构建。

### 2.2 精简代码与反 AI-Slop 约束
1. **先减法后加法**：清理僵尸适配器、无用依赖与重复逻辑后再加新代码；禁止发明无实际需求支撑的兼容层与过度抽象。
2. **只写解释“为什么”的注释**：不写复述代码字面意思的废话注释，保留硬件约束/物理公式/线程安全契约注释。
3. **热路径零无谓开销**：场景未命中返回 `CAM_RESULT_SCENE_NOT_MATCHED`；热循环内禁止逐像素加锁、堆分配或重复拷贝大结构体。

---

## 3. 返回值规范（`CamResult`）

所有非平凡函数统一返回 `CamResult`（`common/include/cam_result.h`），通过输出参数传值：
- **`== CAM_RESULT_SUCCESS`**：正常推进。
- **`< 0`（`E_FAILED` / `E_TIMEOUT` / `E_INVALID_PARAM` / `E_IO` / `E_NOT_READY` / `E_BUSY` / `E_NOT_SUPPORTED`）**：调用方必须用 `CAM_FAILED(res)` 检查并按对应 `LogMask` 打印 `CamResultToStr(res)`，决定透传或降级。
- **`> 0`（非致命可控状态）**：
  - `CAM_RESULT_E_DEGRADED`：局部降级但主流程继续（如单摄在线、AEB 缺帧由 ZSL 补帧）。
  - `CAM_RESULT_SCENE_NOT_MATCHED`：场景未命中或模块未激活，零开销跳过。

---

## 4. 二维正交独热位掩码与 Perfetto Trace 规范

### 4.1 独热位掩码（集中于 `common/include/cam_logmask.h`）
- 禁止在业务代码中散落自定义日志魔数；新增模块先在 `cam_logmask.h` 分配独热位并同步更新 `UmdLogGroupName()` / `TraceGroupName()`：
  - `kmdLogMask`：`ERR | PROBE | POWER | I2C | MODE | STREAM | EXPOSURE | GAIN | SYNC`
  - `umdLogMask`（L1 关键事件与 HAL3 周期摘要）与 `umdVerboseMask`（L2 逐帧细节，正交复用同一位表）：`STATUS | AE | STREAM | CONFIG | ZOOM | EIS | AI | PERF | SYNC | BUFQ | FENCE | POWER | PIPELINE | DRQ | HAL3 | 3A_SYNC | SCENE | GLARE | CAPTURE | LSC`
  - `traceMask`：`KMD_ENTRY | UMD_ENTRY | FRAME_PIPE | HTTP_IO | SYNC | FENCE | PIPELINE | DRQ | HAL3 | 3A | ZOOM | SCENE | GLARE | CAPTURE | LSC`

### 4.2 外部热重载配置（`config/cam_override_settings.txt`）
- 支持 `key=val;` 与逐行两种写法（`#` 注释、十六进制/十进制/布尔/枚举）。
- UMD 通过 `/reload-config` 热生效（同时支持 `hal3SummaryEveryN`、`sceneEnable`、`glareMode`、`photoMode`、`zoomSmoothMs`、`teleLscEnable` 等运行开关）；KMD 通过 `module_param` 同步至 `/sys/module/nv_imx219/parameters/{kmd_log_mask,trace_mask}`，零重编生效。

### 4.3 离线分离落盘与分层验证
- **严格分目录落盘（默认不刷终端）**：KMD -> `logs/kmd/`（`cam_diag.sh grab-kmd`），UMD -> `logs/umd/cam_umd_*.log`（10MB 轮转，仅 `--console-log` 回显），Trace -> `logs/trace/`。
- **Perfetto 双模抓取**：关键函数/异步 Span 使用 `CAM_TRACE_SCOPE` / `CAM_TRACE_ASYNC_*` / `CAM_TRACE_COUNTER`，传感器出帧统一发射 `0 -> frame_seq -> 0` 竖针脉冲。优先 `cam_diag.sh systrace [sec] [mask]`（官方 `tools/tracebox` + `config/perfetto_camera.pbtx` -> `.pftrace`）；无 `trace_marker` 权限时自动降级 `.json`。
- **严禁一次性全开 `umdVerboseMask` + `traceMask`**：使用 `scripts/cam_tiered_verify.py`（4 层正交掩码）或最小定向掩码定位瓶颈，验收后恢复默认配置；画质与 3A 量化验收统一通过 `scripts/verify_native_iq.py` 读取 `/capture-yuv` 原生 `1280×720` NV12。

---

## 5. 脚本可复现性与 Git 纪律

- **Bash 脚本**：统一 `#!/usr/bin/env bash` + `set -euo pipefail`，动态读取 `KVER=$(uname -r)` 与本机 `PARTUUID`，支持幂等、`--check`、`--dry-run`。
- **Git 原子提交**：遵循 Conventional Commits（`feat:` / `fix:` / `perf:` / `refactor:` / `docs:` / `chore:`），构建产物与运行期标定/抓拍文件由 `.gitignore` 排除；提交前执行 `git status` / `git diff --stat` 自检，确保无越界文件、无残留调试配置与临时文件。
