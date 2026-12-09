# `/home/aa/Camera` Architecture Map & Quick Reference

Reference companion for `jetson-argus-camx-dev`. Use this map to jump directly to the owning layer, file, or HTTP endpoint without scanning the full repository.

---

## 1. End-to-End Runtime Dataflow

```text
[KMD Kernel]  driver/src/nv_imx219.c (nv_imx219.ko + DTBO)
                  │  CSI-A (CAM0 Wide 120°) & CSI-C (CAM1 Tele 77° -> future 12mm)
                  ▼
[UMD Core]    LibArgusSource (8-slot Pitch-Linear NvBufSurface Ring, zero-copy NV12)
  libcam_core.so  │  CAM0 pinned Core 2, CAM1 pinned Core 3 (free-running 60fps)
                  ▼
[KMD-Sync]    FrameSyncEngine (libcam_kmd_sync.so)
                  │  Instant event-driven SOF/EOF delta match (window <= 8.83ms @ 60fps)
                  │  Power mode & Warm-Up AE convergence gate (SINGLE_* <-> DUAL_SYNC)
                  ▼
[UMD CHI]     DualCameraService (libcam_chi.so)
                  ├─ ProcessRequest() < 0.1ms -> InFlightRequestQueue (depth=4)
                  ├─ CHI_ResultPipe -> ProcessResult() < 0.1ms -> CamPipeline (NV12 zero-copy)
                  └─ DeferredRequestQueue (CamX_DRQ, 3 workers, HAL3 wait_dep_us/exec_us):
                       ├─ ThreeASyncController (Master Wide -> Slave Tele AE/AWB/CCM)
                       ├─ ZoomSatController + OnlineSpatialAligner (4-DoF SAT Zoom)
                       └─ [Future] Phase 3 EIS/RSC, Phase 4 TensorRT AI
                  ▼
[Thin App]    camera_preview_app (apps/preview_app/)
                  └─ HttpMjpegServer (:8080, 640x360 lightweight debug UI + JSON stats)
```

---

## 2. Directory & Layer Ownership Map

| Layer / Artifact | Key Files | Responsibility |
| :--- | :--- | :--- |
| **Shared Headers** | `common/include/cam_result.h`<br>`common/include/cam_logmask.h`<br>`common/include/cam_logger.hpp` | `CamResult` status codes, one-hot `kmdLogMask`/`umdLogMask`/`traceMask`, `CAM_LOG_*` & `CAM_TRACE_*` macros |
| **Runtime Config** | `config/cam_override_settings.txt`<br>`config/perfetto_camera.pbtx` | Hot-reloaded log/trace masks (`traceMask`, `kmdLogMask`, `umdLogMask`) and official Perfetto `tracebox` config |
| **KMD Kernel** (`nv_imx219.ko`) | `driver/src/nv_imx219.c`<br>`driver/src/imx219_mode_tbls.h`<br>`driver/dts/*.dts`<br>`driver/scripts/{install,uninstall,gen_dts,apply_logmask}.sh` | Minimal IMX219 OOT driver + dual-cam DTBO + reversible install scripts (`--check`, `--dry-run`) |
| **KMD Sync** (`libcam_kmd_sync.so`) | `driver/sync/include/cam_kmd_sync/frame_sync_engine.hpp`<br>`driver/sync/src/frame_sync_engine.cpp` | `FrameSyncEngine` — free-running capture threads, instant SOF/EOF phase matching, warm-up power gating |
| **UMD Core** (`libcam_core.so`) | `umd/cam_core/include/cam_core/domain/camera_types.hpp`<br>`umd/cam_core/include/cam_core/ports/camera_ports.hpp`<br>`umd/cam_core/include/cam_core/{drq,pipeline,sync_primitives}.hpp`<br>`umd/cam_core/src/libargus_source.cpp`<br>`umd/cam_core/src/{gst_appsink_source,argus_gstreamer_source}.cpp`<br>`umd/cam_core/src/{txt_config_provider,kmd_sysfs_adapter}.cpp`<br>`umd/cam_core/src/{opencv_frame_composer,yuv_file_storage,drq}.cpp` | Pure domain structs, Hexagonal `ports::I*` interfaces (`ICameraSource`, `IConfigProvider`, `IKmdControl`, `IFrameComposer`), `DeferredRequestQueue`, `CamPipeline`, `CamFence`, `BufferQueue`, and hardware/IO adapters |
| **UMD CHI** (`libcam_chi.so`) | `umd/cam_chi/include/cam_chi/dual_camera_service.hpp`<br>`umd/cam_chi/include/cam_chi/three_a_sync_node.hpp`<br>`umd/cam_chi/include/cam_chi/zoom_sat_controller.hpp`<br>`umd/cam_chi/include/cam_chi/online_spatial_aligner.hpp`<br>`umd/cam_chi/src/*.cpp` | `DualCameraService` orchestration, `ThreeASyncController`, `ZoomSatController`, `OnlineSpatialAligner` (pure logic — zero OS/Argus/GStreamer includes) |
| **App Shell** (`camera_preview_app`) | `apps/preview_app/src/main.cpp`<br>`apps/preview_app/src/http_mjpeg_server.{hpp,cpp}` | Composition Root (dependency injection) + lightweight HTTP MJPEG & control server (`:8080`) |
| **Tests & Diagnostics** | `tests/test_camera_core.cpp`<br>`scripts/test_trace_perf.py`<br>`scripts/cam_diag.sh`<br>`scripts/setup_perfetto.sh`<br>`scripts/verify_cameras.sh` | C++ unit tests (`ctest`), Perfetto `.pftrace`/`.json` SLA evaluator, offline KMD/UMD/trace diagnostic bundler |

---

## 3. HTTP Debug & Control Endpoints (`apps/preview_app/src/http_mjpeg_server.cpp`)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Lightweight HTML control dashboard (`640x360` preview) |
| `GET /stream`, `/stream/wide`, `/stream/tele`, `/stream/zoom` | Live MJPEG debug streams (keep at `640x360`) |
| `GET /snapshot`, `/snapshot/zoom` | Single-frame JPEG snapshot (used for visual verification) |
| `GET /stats` | JSON telemetry: FPS, `deltaMs`, `syncLocked`, drops, power mode, pool & JPEG cache stats |
| `GET /streams` | Active `CamPipeline` stream statuses |
| `GET /3a-sync` / `/3a-sync?mode=all\|off` | Inspect or toggle Master-Slave 3A sync state and exposure/gain/WB/YUV deltas |
| `GET /drq-stats` | Per-node DRQ & HAL3 profiling (`wait_dep_us`, `exec_us`, `blocker_dep_name`, stalls) |
| `GET /zoom` / `/zoom?ratio=<f>&power_save=0\|1&recal=1` | Inspect or control SAT continuous zoom, power-save mode, and spatial re-alignment |
| `GET /mode?m=dual\|wide\|tele` | Trigger zero-flicker `DUAL_SYNC` / `SINGLE_WIDE` / `SINGLE_TELE` mode switch |
| `GET /capture-yuv` | Save raw NV12 + dual JPEG snapshot under `captures/snapshot/` |
| `GET /video?...` | Start/stop NV12 `VideoStream` file recording |
| `GET /reload-config` | Hot-reload `config/cam_override_settings.txt` (UMD + KMD sysfs masks) |
