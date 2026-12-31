/* SPDX-License-Identifier: GPL-2.0 */
/**
 * @file cam_sdk.h
 * @brief Minimal Pure-C11 ABI for Dual-IMX219 CamX/CHI Camera SDK (libcam_sdk.so).
 *
 * Strictly pure C11 header: MUST NOT include C++, STL, OpenCV, Argus, ROS2, or OS headers.
 *
 * Architectural contract:
 *   - Exposes a single finished 1280x720 NV12 output stream with per-frame metadata.
 *   - Zero-copy borrow/release backed by a fixed small pool + non-blocking Drop-Oldest.
 *   - Bounded in-flight borrows (max_in_flight) with a read-only dropped_frames counter.
 *   - All control calls are non-blocking except open/close/start/stop lifecycle transitions;
 *     cam_sdk_stop_recording() triggers ASYNCHRONOUS finalization (fflush/fadvise/fclose off
 *     caller thread, transitioning RECORDING -> REC_FINALIZING -> REC_IDLE).
 *   - Debug/calibration builds may additionally record dual-sensor raw NV12 streams alongside
 *     or on demand with the finished stream via internal debug interfaces, sharing the same
 *     asynchronous disk-write & non-blocking finalization backend.
 *   - Outer thin shells (:8080 HTTP MJPEG, ROS2, Python ctypes/cffi, cam_daemon) consume this ABI.
 */
#ifndef CAM_SDK_H_
#define CAM_SDK_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * ABI Versioning & Visibility
 * ============================================================================ */

#define CAM_SDK_ABI_MAJOR 0u
#define CAM_SDK_ABI_MINOR 1u
#define CAM_SDK_ABI_VERSION \
    ((uint32_t)((CAM_SDK_ABI_MAJOR << 16) | (CAM_SDK_ABI_MINOR & 0xFFFFu)))

#if defined(__GNUC__) || defined(__clang__)
#define CAM_SDK_API __attribute__((visibility("default")))
#else
#define CAM_SDK_API
#endif

/* Opaque SDK instance handle. */
typedef struct cam_sdk_handle cam_sdk_handle_t;

/* ============================================================================
 * Status Codes (numeric semantics match common/include/cam_result.h)
 *   == 0 : Success
 *   <  0 : Fatal / error
 *   >  0 : Non-fatal controlled state (degraded or not matched)
 * ============================================================================ */

typedef enum cam_sdk_status {
    CAM_SDK_OK                =  0,

    /* Fatal errors (< 0) */
    CAM_SDK_E_FAILED          = -1,
    CAM_SDK_E_INVALID_PARAM   = -2,
    CAM_SDK_E_TIMEOUT         = -3,
    CAM_SDK_E_NOT_READY       = -4,
    CAM_SDK_E_NOT_SUPPORTED   = -5,
    CAM_SDK_E_IO              = -6,
    CAM_SDK_E_NO_MEMORY       = -7,
    CAM_SDK_E_BUSY            = -8, /* e.g. max_in_flight reached or busy finalizing */
    CAM_SDK_E_FRAME_DROP      = -9,
    CAM_SDK_E_ABI_MISMATCH    = -10,

    /* Non-fatal controlled statuses (> 0) */
    CAM_SDK_E_DEGRADED        =  1, /* e.g. single-sensor fallback active */
    CAM_SDK_SCENE_NOT_MATCHED =  2, /* e.g. scene gate skipped */
} cam_sdk_status_t;

/* ============================================================================
 * Core Enums & Flags
 * ============================================================================ */

typedef enum cam_sdk_sensor_id {
    CAM_SDK_SENSOR_WIDE   = 0, /* CAM0: 120deg Wide */
    CAM_SDK_SENSOR_TELE   = 1, /* CAM1: Tele (optical ~2.45x) */
    CAM_SDK_SENSOR_FUSION = 2, /* Cross-fade / center-fusion transition frame */
} cam_sdk_sensor_id_t;

typedef enum cam_sdk_zoom_flags {
    CAM_SDK_ZOOM_FLAG_NONE    = 0u,
    CAM_SDK_ZOOM_FLAG_LOCK_1X = (1u << 0), /* Force 1.0x WIDE lock (disables SAT switch) */
} cam_sdk_zoom_flags_t;

typedef enum cam_sdk_rec_state {
    CAM_SDK_REC_IDLE       = 0,
    CAM_SDK_REC_RECORDING  = 1,
    CAM_SDK_REC_FINALIZING = 2, /* Async DropPageCache/fclose/meta flush in progress */
} cam_sdk_rec_state_t;

typedef enum cam_sdk_photo_mode {
    CAM_SDK_PHOTO_AUTO = 0,
    CAM_SDK_PHOTO_ZSL  = 1,
    CAM_SDK_PHOTO_HDR  = 2,
} cam_sdk_photo_mode_t;

/* ============================================================================
 * Configuration (caller must zero-init and set struct_size & abi_version)
 * ============================================================================ */

typedef struct cam_sdk_config {
    uint32_t struct_size;        /* sizeof(cam_sdk_config_t) */
    uint32_t abi_version;        /* CAM_SDK_ABI_VERSION */

    uint32_t width;              /* Fixed finished stream width; 0 => default 1280 */
    uint32_t height;             /* Fixed finished stream height; 0 => default 720 */
    uint32_t fps;                /* Target frame rate; 0 => default 60 */

    /* Fixed small pool + non-blocking Drop-Oldest guardrail */
    uint32_t max_in_flight;      /* Max simultaneously borrowed frames [1..4]; 0 => default 2 */

    const char *config_path;     /* NULL => default config/cam_override_settings.txt */
    const char *capture_dir;     /* NULL => default captures/ */
    const char *log_dir;         /* NULL => default logs/umd/ */
} cam_sdk_config_t;

/* ============================================================================
 * Per-Frame Metadata & Zero-Copy NV12 Frame Descriptor
 * ============================================================================ */

typedef struct cam_sdk_ae_meta {
    uint64_t exposure_ns;        /* Sensor exposure time (ns) */
    float    analog_gain;        /* Sensor analog gain */
    float    isp_digital_gain;   /* ISP digital gain */
    float    ev_offset;          /* Active EV compensation offset */
    float    scene_lux;          /* Estimated scene illuminance (lux) */
    uint8_t  ae_locked;          /* 1 if AE lock is active, 0 otherwise */
    uint8_t  reserved[3];
} cam_sdk_ae_meta_t;

typedef struct cam_sdk_wb_meta {
    float    gains[4];           /* Bayer R, Ge, Go, B white balance gains */
    uint32_t cct_kelvin;         /* Correlated Color Temperature (K) */
    uint8_t  valid;              /* 1 if WB metadata is valid */
    uint8_t  reserved[3];
} cam_sdk_wb_meta_t;

/**
 * @brief Read-only zero-copy handle to a single finished 1280x720 NV12 frame.
 *
 * Ownership & lifetime:
 *   - Obtained via cam_sdk_borrow_frame(); MUST be returned via cam_sdk_release_frame().
 *   - y_plane / uv_plane / dmabuf_fd are valid ONLY until cam_sdk_release_frame() returns.
 *   - Callers MUST NOT mutate pixels in place or close(dmabuf_fd).
 *   - dmabuf_fd is >= 0 for DMA-BUF zero-copy frames, or -1 for CPU-backed fallback.
 */
typedef struct cam_sdk_frame {
    uint32_t struct_size;        /* sizeof(cam_sdk_frame_t) */
    uint64_t frame_seq;          /* Monotonic finished-stream frame sequence */
    uint64_t tsc_sof_ns;         /* VI5 HW TSC Start-of-Frame timestamp (ns) */

    uint32_t width;              /* 1280 */
    uint32_t height;             /* 720 */
    uint32_t y_stride;           /* Y plane row pitch in bytes */
    uint32_t uv_stride;          /* Interleaved UV plane row pitch in bytes */

    int32_t  dmabuf_fd;          /* Read-only DMA-BUF fd (>= 0), or -1 if unavailable */
    const uint8_t *y_plane;      /* Read-only Y plane pointer */
    const uint8_t *uv_plane;     /* Read-only interleaved UV plane pointer */

    float    zoom;               /* Effective unified equivalent zoom ratio */
    float    blend_alpha;        /* 0.0 = pure WIDE, (0,1) = FUSION, 1.0 = pure TELE */
    int32_t  active_sensor;      /* cam_sdk_sensor_id_t */

    cam_sdk_ae_meta_t ae;
    cam_sdk_wb_meta_t wb;

    void *internal_token;        /* Opaque pool slot token; caller MUST NOT modify */
} cam_sdk_frame_t;

/* ============================================================================
 * Read-Only Counters & Telemetry (no complex QoS)
 * ============================================================================ */

typedef struct cam_sdk_stats {
    uint32_t struct_size;        /* sizeof(cam_sdk_stats_t) */
    uint64_t delivered_frames;   /* Total finished frames produced */
    uint64_t dropped_frames;     /* Frames dropped by Drop-Oldest / pool pressure / CRM */
    uint32_t in_flight;          /* Currently borrowed frames [0..max_in_flight] */
    uint32_t max_in_flight;      /* Configured borrow cap */
    int32_t  active_sensor;      /* cam_sdk_sensor_id_t */
    int32_t  rec_state;          /* cam_sdk_rec_state_t */
    int32_t  degraded;           /* 1 if running in single-sensor degraded mode */
    int32_t  reserved;
} cam_sdk_stats_t;

/* ============================================================================
 * Optional Non-Blocking Frame-Ready Notification Callback
 *
 * Callback constraints:
 *   - Invoked from an internal non-sensor-core worker thread (NOT Core 2/3).
 *   - MUST be fast and non-blocking (e.g. signal an eventfd/condvar/queue wake).
 *   - MUST NOT block on disk/network I/O, sleep, or call cam_sdk_stop/close().
 *   - Consumer retrieves the frame via cam_sdk_borrow_frame(..., timeout_ms=0).
 * ============================================================================ */

typedef void (*cam_sdk_frame_notify_cb)(uint64_t frame_seq,
                                        uint64_t tsc_sof_ns,
                                        void *user_data);

/* ============================================================================
 * Lifecycle API (not thread-safe with concurrent open/close on same handle)
 * ============================================================================ */

/** Returns packed CAM_SDK_ABI_VERSION compiled into libcam_sdk.so. */
CAM_SDK_API uint32_t cam_sdk_abi_version(void);

/** Convert status code to static NUL-terminated string. */
CAM_SDK_API const char *cam_sdk_status_str(cam_sdk_status_t status);

/**
 * Open and initialize camera SDK instance.
 * Validates cfg->struct_size and major ABI compatibility; returns CAM_SDK_E_DEGRADED
 * (non-fatal > 0) when only one sensor is online.
 */
CAM_SDK_API cam_sdk_status_t cam_sdk_open(const cam_sdk_config_t *cfg,
                                          cam_sdk_handle_t **out_handle);

/** Start 60fps capture and finished 1280x720 NV12 stream production. */
CAM_SDK_API cam_sdk_status_t cam_sdk_start(cam_sdk_handle_t *handle);

/** Stop capture and wait for in-flight async recording finalization to finish. */
CAM_SDK_API cam_sdk_status_t cam_sdk_stop(cam_sdk_handle_t *handle);

/** Close handle and release all resources. Safe to pass NULL. */
CAM_SDK_API void cam_sdk_close(cam_sdk_handle_t *handle);

/* ============================================================================
 * Zero-Copy Stream Delivery API (thread-safe across consumer threads)
 * ============================================================================ */

/** Register or clear (cb=NULL) lightweight frame-ready notification callback. */
CAM_SDK_API cam_sdk_status_t cam_sdk_set_frame_notify_cb(cam_sdk_handle_t *handle,
                                                         cam_sdk_frame_notify_cb cb,
                                                         void *user_data);

/**
 * Borrow the latest finished 1280x720 NV12 frame zero-copy.
 *   - timeout_ms == 0 : non-blocking poll (returns CAM_SDK_E_NOT_READY if none queued).
 *   - Returns CAM_SDK_E_BUSY if current borrowed count == max_in_flight.
 *   - Fixed small pool uses non-blocking Drop-Oldest; evicted frames increment dropped_frames.
 */
CAM_SDK_API cam_sdk_status_t cam_sdk_borrow_frame(cam_sdk_handle_t *handle,
                                                  uint32_t timeout_ms,
                                                  cam_sdk_frame_t *out_frame);

/** Release a previously borrowed frame back to the fixed pool. Safe to call from any thread. */
CAM_SDK_API cam_sdk_status_t cam_sdk_release_frame(cam_sdk_handle_t *handle,
                                                   cam_sdk_frame_t *frame);

/* ============================================================================
 * Minimal Control API (thread-safe, non-blocking)
 * ============================================================================ */

/**
 * Set unified equivalent zoom ratio (e.g. 1.0f .. 8.0f+).
 * Pass flags=CAM_SDK_ZOOM_FLAG_LOCK_1X to pin 1.0x WIDE and disable SAT handoff.
 */
CAM_SDK_API cam_sdk_status_t cam_sdk_set_zoom(cam_sdk_handle_t *handle,
                                              float ratio,
                                              uint32_t flags);

/** Set normalized AE metering ROI [0..1] (box_size <= 0 clears custom ROI). */
CAM_SDK_API cam_sdk_status_t cam_sdk_set_ae_roi(cam_sdk_handle_t *handle,
                                                float norm_x,
                                                float norm_y,
                                                float box_size,
                                                float weight);

/** Lock (locked=1) or unlock (locked=0) auto-exposure. */
CAM_SDK_API cam_sdk_status_t cam_sdk_set_ae_lock(cam_sdk_handle_t *handle,
                                                 uint8_t locked);

/**
 * Enable (enabled=1) or disable (enabled=0) runtime EIS stabilization.
 * Dual-layer contract: config/cam_override_settings.txt eisEnable is the hard master gate.
 * When eisEnable=0, cam_sdk_set_eis_enabled(handle, 1) returns CAM_SDK_E_NOT_SUPPORTED
 * and keeps EIS off (zero VPI context initialized). When eisEnable=1, runtime toggling is allowed.
 */
CAM_SDK_API cam_sdk_status_t cam_sdk_set_eis_enabled(cam_sdk_handle_t *handle,
                                                     uint8_t enabled);

/** Query effective EIS state (out_enabled receives 1 if active, 0 otherwise). */
CAM_SDK_API cam_sdk_status_t cam_sdk_get_eis_enabled(cam_sdk_handle_t *handle,
                                                     uint8_t *out_enabled);

/** Set exposure compensation offset in EV (e.g. -2.0f .. +2.0f). */
CAM_SDK_API cam_sdk_status_t cam_sdk_set_ev(cam_sdk_handle_t *handle,
                                            float ev_offset);

/** Trigger still photo capture (AUTO/ZSL/HDR). Writes path into out_path if non-NULL. */
CAM_SDK_API cam_sdk_status_t cam_sdk_capture_photo(cam_sdk_handle_t *handle,
                                                   cam_sdk_photo_mode_t mode,
                                                   char *out_path,
                                                   size_t out_path_cap);

/**
 * Start recording the unified finished 1280x720 NV12 stream.
 * If out_path is non-NULL, copies the active output file path (NUL-terminated).
 * Returns CAM_SDK_E_BUSY if a previous stop is still in CAM_SDK_REC_FINALIZING.
 */
CAM_SDK_API cam_sdk_status_t cam_sdk_start_recording(cam_sdk_handle_t *handle,
                                                     const char *output_dir,
                                                     char *out_path,
                                                     size_t out_path_cap);

/**
 * Request stop of active recording.
 * NON-BLOCKING: signals writer thread to drain queued frames and perform
 * DropPageCache (fflush + posix_fadvise), fclose, .meta.txt write, and scratch-buffer
 * reclamation ASYNCHRONOUSLY off the caller thread (never stalls HTTP_Worker).
 * Poll cam_sdk_get_stats()->rec_state until CAM_SDK_REC_IDLE to observe completion.
 */
CAM_SDK_API cam_sdk_status_t cam_sdk_stop_recording(cam_sdk_handle_t *handle);

/* ============================================================================
 * Read-Only Observability API (thread-safe, non-blocking)
 * ============================================================================ */

CAM_SDK_API cam_sdk_status_t cam_sdk_get_stats(cam_sdk_handle_t *handle,
                                               cam_sdk_stats_t *out_stats);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CAM_SDK_H_ */
