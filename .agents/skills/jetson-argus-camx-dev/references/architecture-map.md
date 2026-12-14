# `/home/aa/Camera` Architecture Map & Quick Reference

Reference companion for `jetson-argus-camx-dev`. Use this map to jump directly to the owning layer, file, script, or HTTP endpoint without scanning the full repository.

---

## 1. End-to-End Runtime Dataflow

```text
[KMD Kernel]  driver/src/nv_imx219.c (nv_imx219.ko + DTBO)
                  │  CSI-A (CAM0 Wide 120°) & CSI-C (CAM1 Tele 12mm M12)
                  ▼
[UMD Core]    LibArgusSource (9-slot Pitch-Linear NvBufSurface Ring, zero-copy NV12)
  libcam_core.so  │  CAM0 pinned Core 2, CAM1 pinned Core 3 (free-running 60fps)
                  │  Dual-OutputStream: PreviewStream + dedicated StillStream (AEB HDR)
                  ▼
[KMD-Sync]    FrameSyncEngine (libcam_kmd_sync.so)
                  │  Instant event-driven SOF/EOF delta match (window <= 8.83ms @ 60fps)
                  │  Power mode & Warm-Up AE convergence gate (SINGLE_* <-> DUAL_SYNC)
                  ▼
[UMD CHI]     DualCameraService (libcam_chi.so)
                  ├─ ProcessRequest() < 0.1ms -> InFlightRequestQueue (depth=4)
                  ├─ CHI_ResultPipe -> ProcessResult() < 0.1ms -> 6-Node Async DRQ DAG
                  │   (DRQ_Worker0..3, CHI_PhotoWorker, CHI_VideoRec pinned to Cores {0,1,4,5}):
                  │    ├─ Stage 1A: 3ASyncMaster (A_w2t overlap YUV + slew-rate + LSC-aware)
                  │    ├─ Stage 1B: SceneAnalysis (15Hz 160x90 NV12, EV100 light protect, Glare ROIs)
                  │    ├─ Stage 1C: ZoomSatAlign (ORB+RANSAC 4-DoF, 0.5Hz idle locked)
                  │    ├─ Stage 2A: StreamDispatch (waits ONLY on SceneAnalysis_Fence, <1ms)
                  │    ├─ Stage 2B: 3ASyncSlave (parallel HW EV + Slave 3A IPC)
                  │    └─ Stage 3 : Hal3ResultJoin (per-node wait_dep_us / exec_us KPI)
                  ├─ PhotoCaptureService (ZSL 3-frame ring + async 3-frame AEB Mertens HDR)
                  ├─ SpecularGlareRemover (ROI-only Yang/Shen Dichromatic + Telea photo inpaint)
                  └─ ColorShadingCorrector (CAM1 32x18 inverse LSC + ARM NEON SIMD)
                  ▼
[Thin App]    camera_preview_app (apps/preview_app/)
                  └─ HttpMjpegServer (:8080, pinned Cores {0,1,4,5}, 640x360 lightweight UI)
```

---

## 2. Directory & Layer Ownership Map

| Layer / Artifact | Key Files | Responsibility |
| :--- | :--- | :--- |
| **Shared Headers** | `common/include/cam_result.h`<br>`common/include/cam_logmask.h`<br>`common/include/cam_logger.hpp` | `CamResult` codes, orthogonal one-hot `kmdLogMask`/`umdLogMask`/`umdVerboseMask`/`traceMask`, `UMD_LOG*` & `CAM_TRACE_*` macros |
| **Runtime Config** | `config/cam_override_settings.txt`<br>`config/perfetto_camera.pbtx`<br>`config/cam1_tele_lsc_lut.txt` *(gitignored)* | Hot-reloaded masks & feature switches (`/reload-config`), Perfetto `tracebox` config, persisted CAM1 32x18 inverse LSC LUT |
| **KMD Kernel** (`nv_imx219.ko`) | `driver/src/nv_imx219.c`<br>`driver/src/imx219_mode_tbls.h`<br>`driver/dts/*.dts`<br>`driver/scripts/{install,uninstall,gen_dts,apply_logmask}.sh` | Minimal IMX219 OOT driver + dual-cam DTBO + reversible install scripts (`--check`, `--dry-run`) |
| **KMD Sync** (`libcam_kmd_sync.so`) | `driver/sync/include/cam_kmd_sync/frame_sync_engine.hpp`<br>`driver/sync/src/frame_sync_engine.cpp` | `FrameSyncEngine` — free-running capture threads, instant SOF/EOF phase matching, warm-up power gating |
| **UMD Core** (`libcam_core.so`) | `umd/cam_core/include/cam_core/domain/camera_types.hpp`<br>`umd/cam_core/include/cam_core/ports/camera_ports.hpp`<br>`umd/cam_core/include/cam_core/{drq,pipeline,sync_primitives}.hpp`<br>`umd/cam_core/src/libargus_source.cpp`<br>`umd/cam_core/src/{gst_appsink_source,txt_config_provider,kmd_sysfs_adapter}.cpp`<br>`umd/cam_core/src/{opencv_frame_composer,yuv_file_storage,drq}.cpp` | Pure domain structs, Hexagonal `ports::I*` interfaces, `DeferredRequestQueue`, `CamPipeline`, `CamFence`, `BufferQueue`, `LibArgusSource` (Preview+Still dual-stream, LAC1 Tap-to-AE, AEB), `OpenCvFrameComposer` (preview `640x360` + native `2560x720` dual JPEG), `YuvFileStorage` |
| **UMD CHI** (`libcam_chi.so`) | `umd/cam_chi/include/cam_chi/{dual_camera_service,three_a_sync_node,scene_analyzer,specular_glare_remover,photo_capture_service,online_spatial_aligner,zoom_sat_controller,color_shading_corrector}.hpp`<br>`umd/cam_chi/src/*.cpp` | Pure CHI algorithms & orchestration (zero OS/Argus/GStreamer/sysfs includes) |
| **App Shell** (`camera_preview_app`) | `apps/preview_app/src/main.cpp`<br>`apps/preview_app/src/http_mjpeg_server.{hpp,cpp}` | Composition Root (`mallopt` hygiene, dependency injection) + thin HTTP MJPEG & control UI (`:8080`) |
| **Tests & Diagnostics** | `tests/test_camera_core.cpp`<br>`scripts/test_trace_perf.py`<br>`scripts/cam_tiered_verify.py`<br>`scripts/verify_native_iq.py`<br>`scripts/cam_diag.sh`<br>`scripts/setup_perfetto.sh` | C++ unit tests (`ctest`), 5s Perfetto SLA parser, 4-tier orthogonal Log+Trace verifier, native `1280x720` NV12 IQ/3A verifier, offline KMD/UMD/trace bundler |

---

## 3. HTTP Debug & Control Endpoints (`apps/preview_app/src/http_mjpeg_server.cpp`)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Lightweight HTML control dashboard (`640x360` preview + live Scene/Glare/3A/LSC/Photo badges) |
| `GET /stream`, `/stream/wide`, `/stream/tele`, `/stream/zoom` | Live MJPEG debug streams (keep strictly at `640x360` Q72) |
| `GET /snapshot`, `/snapshot/zoom` | Lightweight debug preview JPEG (`1280x360` / `960x540`; **do NOT use for IQ/3A verification**) |
| `GET /capture-yuv` | **Native** `1280x720` uncompressed NV12 (`snap_*_cam{0,1}_*.nv12` + `.meta.txt`) + native `2560x720` Q95 `snap_*_dual.jpg` under `captures/snapshot/` |
| `GET /capture/photo?mode=auto\|zsl\|hdr&save_nv12=0\|1&async=0\|1` | Native `1280x720` ZSL or 3-frame AEB Mertens HDR photo capture (`?status=1` polls status) under `captures/photo/` |
| `GET /stats`, `/streams`, `/drq-stats` | JSON telemetry: FPS, `deltaMs`, `syncLocked`, drops, stream counts, DRQ per-node `wait_dep_us`/`exec_us`/`blocker_dep_name` |
| `GET /3a-sync?mode=all\|ae_only\|off` | Inspect or switch Master-Slave 3A Sync (`sensRatio`, `wbTrimR/B`, `yDelta`/`cbDelta`/`crDelta`) |
| `GET /scene?enable=0\|1&highlight_ae=0\|1&glare=auto\|force\|off&overlay=0\|1` | Inspect or control SceneAnalyzer (`EV_100`, `NORMAL/HIGHLIGHT_HDR/SPECULAR_GLARE/LOW_LIGHT`), Highlight AE, and ROI glare removal |
| `GET /ae-roi?cam=wide\|tele&x=<f>&y=<f>&size=<f>&weight=<f>` / `?reset=1` | Per-camera Tap-to-AE metering ROI (with $A_{w2t}^{-1}$ Tele->Wide mapping when 3A Sync ON) or reset |
| `GET /lsc?cal=1\|cal_radial=1\|enable=0\|1\|black=<f>&sat=<f>\|reset=1` | CAM1 12mm flat-field 2D white-wall / radial inverse LSC calibration, tone tuning, toggle, and telemetry |
| `GET /zoom?ratio=<f>&smooth_ms=<N>&anti_ghost=0\|1&power_save=0\|1&recal=1` | SAT continuous S-curve smooth zoom, anti-ghosting fusion, power-save mode, and spatial re-alignment |
| `GET /mode?m=dual\|wide\|tele` | Zero-flicker `DUAL_SYNC` / `SINGLE_WIDE` / `SINGLE_TELE` mode switch |
| `GET /video?action=start\|stop` | Start/stop native `1280x720@60fps` NV12 `VideoStream` recording under `captures/video/` |
| `GET /reload-config` | Hot-reload `config/cam_override_settings.txt` (UMD + KMD sysfs masks & feature switches) |
