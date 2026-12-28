/* SPDX-License-Identifier: GPL-2.0 */
#ifndef CAM_COMMON_LOGMASK_H_
#define CAM_COMMON_LOGMASK_H_

#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. KMD (Kernel Mode Driver) One-Hot LogMask (kmdLogMask)
 * ============================================================================ */
#define KMD_LOG_NONE      (0U)
#define KMD_LOG_ERR       (1U << 0)  /* 0x0001: Error & failure paths */
#define KMD_LOG_PROBE     (1U << 1)  /* 0x0002: Sensor probe / remove / DT bind */
#define KMD_LOG_POWER     (1U << 2)  /* 0x0004: Power on/off, regulator, clock */
#define KMD_LOG_I2C       (1U << 3)  /* 0x0008: I2C register read/write (verbose) */
#define KMD_LOG_MODE      (1U << 4)  /* 0x0010: Sensor mode / resolution / fps */
#define KMD_LOG_STREAM    (1U << 5)  /* 0x0020: Stream start / stop */
#define KMD_LOG_EXPOSURE  (1U << 6)  /* 0x0040: Exposure / frame-length control */
#define KMD_LOG_GAIN      (1U << 7)  /* 0x0080: Analog / digital gain control */
#define KMD_LOG_SYNC      (1U << 8)  /* 0x0100: Frame sync / VTS phase control */
#define KMD_LOG_ALL       (0x01FFU)
#define KMD_LOG_DEFAULT   (KMD_LOG_ERR | KMD_LOG_PROBE | KMD_LOG_POWER | \
                           KMD_LOG_MODE | KMD_LOG_STREAM) /* 0x0037 */

/* ============================================================================
 * 2. UMD (User Mode Driver / App) One-Hot LogMask (umdLogMask)
 * ============================================================================ */
#define UMD_LOG_NONE      (0U)
#define UMD_LOG_STATUS    (1U << 0)  /* 0x0001 (0b0001): Lifecycle & status */
#define UMD_LOG_AE        (1U << 1)  /* 0x0002 (0b0010): Auto Exposure (reserved) */
#define UMD_LOG_STREAM    (1U << 2)  /* 0x0004 (0b0100): Capture / preview stream */
#define UMD_LOG_CONFIG    (1U << 3)  /* 0x0008 (0b1000): Override config & sysfs */
#define UMD_LOG_ZOOM      (1U << 4)  /* 0x0010: Wide+Tele Zoom (Phase 2) */
#define UMD_LOG_EIS       (1U << 5)  /* 0x0020: IMU + EIS (Phase 3) */
#define UMD_LOG_AI        (1U << 6)  /* 0x0040: TensorRT AI (Phase 4) */
#define UMD_LOG_PERF      (1U << 7)  /* 0x0080: FPS & latency profiling */
#define UMD_LOG_SYNC      (1U << 8)  /* 0x0100: FrameSync PTS match & drops */
#define UMD_LOG_BUFQ      (1U << 9)  /* 0x0200: BufferQueue acquire/drop */
#define UMD_LOG_FENCE     (1U << 10) /* 0x0400: Fence wait/signal/timeout */
#define UMD_LOG_POWER     (1U << 11) /* 0x0800: Sensor power / warmup state */
#define UMD_LOG_PIPELINE  (1U << 12) /* 0x1000: Pipeline & multi-stream lifecycle */
#define UMD_LOG_DRQ       (1U << 13) /* 0x2000: DRQ dependency wait/exec & stalls */
#define UMD_LOG_HAL3      (1U << 14) /* 0x04000: HAL3/KPI per-request node bottleneck & frame summary */
#define UMD_LOG_3A_SYNC   (1U << 15) /* 0x08000: Dual-cam Master-Slave 3A Sync */
#define UMD_LOG_SCENE     (1U << 16) /* 0x10000: SceneAnalyzer & Highlight-Weighted AE */
#define UMD_LOG_GLARE     (1U << 17) /* 0x20000: Specular glare ROI detection & removal */
#define UMD_LOG_CAPTURE   (1U << 18) /* 0x40000: ZSL still capture & AEB Mertens HDR */
#define UMD_LOG_LSC       (1U << 19) /* 0x80000: Flat-field color shading / inverse LSC */
#define UMD_LOG_MEM       (1U << 20) /* 0x100000: Memory RSS/PSS, buffer/object pool & lazy StillStream */
#define UMD_LOG_BUFQ_DIAG (1U << 21) /* 0x200000: Per-node BufferQ/Pool avail, holder & lock-wait diagnostics (opt-in) */
#define UMD_LOG_ALL       (0x3FFFFFU)
#define UMD_LOG_DEFAULT   (UMD_LOG_STATUS | UMD_LOG_STREAM | UMD_LOG_CONFIG | \
                           UMD_LOG_ZOOM | UMD_LOG_SYNC | UMD_LOG_POWER | \
                           UMD_LOG_PIPELINE | UMD_LOG_HAL3 | UMD_LOG_3A_SYNC | \
                           UMD_LOG_SCENE | UMD_LOG_CAPTURE | UMD_LOG_LSC) /* 0xDD91D */
#define UMD_VERBOSE_DEFAULT (UMD_LOG_NONE)

/* ============================================================================
 * 3. Trace One-Hot Mask (traceMask)
 * ============================================================================ */
#define TRACE_MASK_NONE       (0U)
#define TRACE_MASK_KMD_ENTRY  (1U << 0)  /* 0x0001: KMD function entry/exit */
#define TRACE_MASK_UMD_ENTRY  (1U << 1)  /* 0x0002: UMD function entry/exit */
#define TRACE_MASK_FRAME_PIPE (1U << 2)  /* 0x0004: Per-frame pipeline timing */
#define TRACE_MASK_HTTP_IO    (1U << 3)  /* 0x0008: HTTP MJPEG client I/O */
#define TRACE_MASK_SYNC       (1U << 4)  /* 0x0010: FrameSync PTS matcher */
#define TRACE_MASK_FENCE      (1U << 5)  /* 0x0020: Fence wait / dependency */
#define TRACE_MASK_PIPELINE   (1U << 6)  /* 0x0040: Multi-stream pipeline dispatch */
#define TRACE_MASK_DRQ        (1U << 7)  /* 0x0080: DRQ node WaitDep vs Exec slices */
#define TRACE_MASK_HAL3       (1U << 8)  /* 0x0100: HAL3 request-to-result KPI */
#define TRACE_MASK_3A         (1U << 9)  /* 0x0200: Dual-cam 3A Sync & deltas */
#define TRACE_MASK_ZOOM       (1U << 10) /* 0x0400: SAT Online Alignment & Zoom */
#define TRACE_MASK_SCENE      (1U << 11) /* 0x0800: SceneAnalyzer & Highlight AE */
#define TRACE_MASK_GLARE      (1U << 12) /* 0x1000: ROI Glare detection & removal */
#define TRACE_MASK_CAPTURE    (1U << 13) /* 0x2000: ZSL / AEB Mertens HDR capture */
#define TRACE_MASK_LSC          (1U << 14) /* 0x00004000: Flat-field color shading / inverse LSC */
#define TRACE_MASK_MEM          (1U << 15) /* 0x00008000: Low-freq RSS, NvBufRing, Pool & StillStream counters */
#define TRACE_MASK_DRQ_DETAIL   (1U << 16) /* 0x00010000: DRQ per-stage counters & Stream deliver detail (opt-in) */
#define TRACE_MASK_3A_DETAIL    (1U << 17) /* 0x00020000: 3A sub-stage spans (Overlap/AE/AWB/CCM/PostIpc, opt-in) */
#define TRACE_MASK_SAT_DETAIL   (1U << 18) /* 0x00040000: SAT sub-stage spans (ROI/ORB/KNN/RANSAC/Commit, opt-in) */
#define TRACE_MASK_SCENE_DETAIL (1U << 19) /* 0x00080000: Scene sub-stage spans (FastScreen/Hist/Glare/FSM, opt-in) */
#define TRACE_MASK_BUFQ_DIAG    (1U << 20) /* 0x00100000: Per-node BufferQ/Pool avail & holder counters (opt-in) */
#define TRACE_MASK_SKELETON     (TRACE_MASK_FRAME_PIPE | TRACE_MASK_SYNC | \
                                 TRACE_MASK_PIPELINE | TRACE_MASK_DRQ | \
                                 TRACE_MASK_HAL3) /* 0x000001D4: Lightweight 60fps skeleton */
#define TRACE_MASK_DETAIL_ALL   (TRACE_MASK_FENCE | TRACE_MASK_DRQ_DETAIL | \
                                 TRACE_MASK_3A_DETAIL | TRACE_MASK_SAT_DETAIL | \
                                 TRACE_MASK_SCENE_DETAIL) /* 0x000F0020: Heavy opt-in details */
#define TRACE_MASK_ALL          (0x001FFFFFU)
#define TRACE_MASK_DEFAULT      (TRACE_MASK_NONE)

/* Shared mask check helpers */
#define CAM_MASK_ENABLED(active_mask, bit) (((active_mask) & (bit)) != 0U)

static inline const char *UmdLogGroupName(uint32_t bit)
{
    switch (bit) {
    case UMD_LOG_STATUS:   return "STATUS";
    case UMD_LOG_AE:       return "AE";
    case UMD_LOG_STREAM:   return "STREAM";
    case UMD_LOG_CONFIG:   return "CONFIG";
    case UMD_LOG_ZOOM:     return "ZOOM";
    case UMD_LOG_EIS:      return "EIS";
    case UMD_LOG_AI:       return "AI";
    case UMD_LOG_PERF:     return "PERF";
    case UMD_LOG_SYNC:     return "SYNC";
    case UMD_LOG_BUFQ:     return "BUFQ";
    case UMD_LOG_FENCE:    return "FENCE";
    case UMD_LOG_POWER:    return "POWER";
    case UMD_LOG_PIPELINE: return "PIPELINE";
    case UMD_LOG_DRQ:      return "DRQ";
    case UMD_LOG_HAL3:     return "HAL3";
    case UMD_LOG_3A_SYNC:  return "3A_SYNC";
    case UMD_LOG_SCENE:    return "SCENE";
    case UMD_LOG_GLARE:    return "GLARE";
    case UMD_LOG_CAPTURE:  return "CAPTURE";
    case UMD_LOG_LSC:       return "LSC";
    case UMD_LOG_MEM:       return "MEM";
    case UMD_LOG_BUFQ_DIAG: return "BUFQ_DIAG";
    default:                return "OTHER";
    }
}

static inline const char *TraceGroupName(uint32_t bit)
{
    switch (bit) {
    case TRACE_MASK_KMD_ENTRY:  return "KMD_ENTRY";
    case TRACE_MASK_UMD_ENTRY:  return "UMD_ENTRY";
    case TRACE_MASK_FRAME_PIPE: return "FRAME_PIPE";
    case TRACE_MASK_HTTP_IO:    return "HTTP_IO";
    case TRACE_MASK_SYNC:       return "SYNC";
    case TRACE_MASK_FENCE:      return "FENCE";
    case TRACE_MASK_PIPELINE:   return "PIPELINE";
    case TRACE_MASK_DRQ:        return "DRQ";
    case TRACE_MASK_HAL3:       return "HAL3";
    case TRACE_MASK_3A:         return "3A";
    case TRACE_MASK_ZOOM:       return "ZOOM";
    case TRACE_MASK_SCENE:      return "SCENE";
    case TRACE_MASK_GLARE:      return "GLARE";
    case TRACE_MASK_CAPTURE:    return "CAPTURE";
    case TRACE_MASK_LSC:          return "LSC";
    case TRACE_MASK_MEM:          return "MEM";
    case TRACE_MASK_DRQ_DETAIL:   return "DRQ_DETAIL";
    case TRACE_MASK_3A_DETAIL:    return "3A_DETAIL";
    case TRACE_MASK_SAT_DETAIL:   return "SAT_DETAIL";
    case TRACE_MASK_SCENE_DETAIL: return "SCENE_DETAIL";
    case TRACE_MASK_BUFQ_DIAG:    return "BUFQ_DIAG";
    default:                      return "TRACE";
    }
}

#ifdef __cplusplus
}
#endif

#endif /* CAM_COMMON_LOGMASK_H_ */
