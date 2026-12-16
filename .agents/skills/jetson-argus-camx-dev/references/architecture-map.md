# `/home/aa/Camera` Architecture Map & HTTP API Index

Compact lookup companion for `jetson-argus-camx-dev` (architectural contracts live in `docs/CODING_STANDARDS.md`).

---

## 1. Runtime Pipeline & Core Pinning

```text
[KMD Kernel]  driver/src/nv_imx219.c (nv_imx219.ko + dual-cam DTBO)
                  │  CSI-A (CAM0 Wide 120°) & CSI-C (CAM1 Tele 3.6mm M12, lens-agnostic)
                  ▼
[UMD Core]    LibArgusSource (6-slot Pitch-Linear NvBufSurface Ring, MAILBOX EGLStream, zero-copy NV12)
  libcam_core.so  │  CAM0 -> Core 2, CAM1 -> Core 3 (opportunistic nice -5; default SINGLE_WIDE; Tele StillStream disabled)
                  │  Wide: PreviewStream + Lazy On-Demand StillStream (lazyStillStream=1); Tele: PreviewStream only
                  ▼
[KMD-Sync]    FrameSyncEngine (libcam_kmd_sync.so: 8.83ms grace lock + PLL relative-phase tracking, ObjectPool, zero-drop WARMUP_* & CRM drop_ack)
                  ▼
[UMD CHI]     DualCameraService (libcam_chi.so, Depth=4 InFlight + DRQ 2.0 Priority Shared Pool + PropertyBus)
  Cores {0,1,4,5}  ├─ Async Power: CHI_PowerCtrl + StandbyReady_Fence (SINGLE_WIDE <-> WARMUP_* <-> DUAL_SYNC <-> SINGLE_TELE)
                   ├─ Single-Cam Topology: SceneAnalysisNode(CRITICAL, EarlyFence) -> StreamDispatchNode(CRITICAL) + Slave3AIpcNode(MasterEV) -> Hal3ResultJoin (ZERO 3A/Align clutter!)
                   ├─ Dual-Cam Topology  : + AeSyncNode(NORMAL) -> AwbSyncNode(NORMAL, kPropAeDecision) -> Slave3AIpcNode(NORMAL) + Detached ZoomSatAlignNode(BACKGROUND, max=1 -> sticky kPropSpatialAlignment)
                   ├─ Master/Slave Trace : Monotonic MasterCam_Frame + MasterCam_Source(0=W,1=F,2=T) + SlaveCam_Active(0=OFF,1=WARMUP,2=SYNCED)
                   └─ Future Nodes       : EisNode / OisNode / AiNode follow identical ICamNode + PropertyBus contract
                   └─ On-Demand / Async: PhotoCaptureService (ZSL 2-slot + Lazy-StillStream AEB Mertens HDR),
                                         SpecularGlareRemover (ROI Yang/Shen + Telea),
                                         ColorShadingCorrector (CAM1 32x18 inverse LSC NEON)
                  ▼
[Thin App]    camera_preview_app -> HttpMjpegServer (:8080, Cores {0,1,4,5}, 640x360 debug UI)
```

---

## 2. File Ownership Index

| Layer | Files |
| :--- | :--- |
| **Common & Config** | `common/include/{cam_result.h,cam_logmask.h,cam_logger.hpp}`, `config/{cam_override_settings.txt,perfetto_camera.pbtx}`, `config/cam1_tele_lsc_lut.txt` *(runtime, gitignored)* |
| **KMD & Sync** | `driver/src/{nv_imx219.c,imx219_mode_tbls.h}`, `driver/dts/*.dts`, `driver/scripts/{install,uninstall,gen_dts,apply_logmask}.sh`, `driver/sync/{include,src}/frame_sync_engine.*` |
| **UMD Core** (`libcam_core.so`) | `umd/cam_core/include/cam_core/{domain/camera_types.hpp,ports/camera_ports.hpp,cam_node.hpp,drq.hpp,pipeline.hpp,sync_primitives.hpp}`, `umd/cam_core/src/{libargus_source,txt_config_provider,kmd_sysfs_adapter,opencv_frame_composer,yuv_file_storage,drq}.cpp` *(optional `gst_appsink_source.cpp` via `-DCAM_ENABLE_GST_BACKEND=ON`)* |
| **UMD CHI** (`libcam_chi.so`) | `umd/cam_chi/{include/cam_chi,src}/{chi_nodes,dual_camera_service,three_a_sync_node,scene_analyzer,specular_glare_remover,photo_capture_service,online_spatial_aligner,zoom_sat_controller,color_shading_corrector}.*` |
| **App Shell** | `apps/preview_app/src/{main.cpp,http_mjpeg_server.hpp,http_mjpeg_server.cpp}` |
| **Tests & Scripts** | `tests/test_camera_core.cpp`, `scripts/{cam_debug_lib.py,cam_load_test.py,cam_flamegraph.py,test_trace_perf.py,test_rapid_zoom_switch.py,cam_tiered_verify.py,verify_native_iq.py,verify_zoom_continuity.py,test_zoom_sweep.py,cam_diag.sh,setup_perfetto.sh}`, `driver/scripts/tune_nvargus_mem.sh` |

---

## 3. HTTP Debug & Control API (`:8080`)

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Lightweight HTML control dashboard (defaults to Main Camera `/stream/main` SAT `1x–8x` + Scene/Glare/3A/LSC/Photo badges) |
| `GET /stream/main`, `/stream`, `/stream/{wide,tele,zoom}` | Live MJPEG debug streams (strictly `640x360` Q72; `/stream/main` is the logical SAT Main Camera) |
| `GET /snapshot/main`, `/snapshot`, `/snapshot/zoom` | Lightweight debug JPEG (`960x540` / `1280x360`; **never use for IQ verification**) |
| `GET /main-cam?src=auto\|wide\|tele` | Pin logical Main Camera source (`AUTO_SAT` Wide↔Tele, `FORCE_WIDE`, or `FORCE_TELE`; Photo & Tap-AE follow) |
| `GET /capture-yuv` | **Native** `1280x720` NV12 (`snap_*_cam{0,1}_*.nv12` + `.meta.txt`) + native `2560x720` Q95 `snap_*_dual.jpg` |
| `GET /capture/photo?mode=auto\|zsl\|hdr&save_nv12=0\|1&async=0\|1` | Native `1280x720` ZSL or 3-frame AEB Mertens HDR photo (`?status=1` polls result) |
| `GET /stats`, `/streams`, `/drq-stats` | Telemetry: FPS, `deltaMs`, `syncLocked`, drops, stream counts, DRQ per-node `wait_dep_us`/`exec_us` |
| `GET /3a-sync?mode=all\|ae_only\|off` | Inspect or toggle Master-Slave 3A Sync (`sensRatio`, `wbTrimR/B`, `yDelta`/`cbDelta`/`crDelta`) |
| `GET /scene?enable=0\|1&highlight_ae=0\|1&glare=auto\|force\|off&overlay=0\|1` | SceneAnalyzer (`EV_100`, state, Highlight AE) & ROI glare mode/overlay |
| `GET /ae-roi?cam=wide\|tele&x=<f>&y=<f>&size=<f>&weight=<f>` / `?reset=1` | Per-camera Tap-to-AE ROI ($A_{w2t}^{-1}$ Tele->Wide projection when 3A Sync ON) or reset |
| `GET /lsc?cal=1\|cal_radial=1\|enable=0\|1\|black=<f>&sat=<f>\|reset=1` | CAM1 Tele flat-field 2D / radial inverse LSC calibration, dehaze/sat tuning, toggle & status |
| `GET /zoom?ratio=<f>&smooth_ms=<N>&anti_ghost=0\|1&power_save=0\|1&recal=1` | SAT S-curve zoom (lens-agnostic; current 3.6mm `1.0x–8.0x`, `satDefaultScale=2.45`), anti-ghosting, power-save & re-alignment |
| `GET /mode?m=dual\|wide\|tele` | Zero-flicker `DUAL_SYNC` / `SINGLE_WIDE` / `SINGLE_TELE` switch |
| `GET /video?action=start\|stop` | Start/stop native `1280x720@60fps` NV12 recording (`video_queue_=2`, `SCHED_BATCH`) under `captures/video/` |
| `GET /reload-config` | Hot-reload `config/cam_override_settings.txt` (UMD + KMD sysfs masks) |
