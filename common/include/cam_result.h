/* SPDX-License-Identifier: GPL-2.0 */
#ifndef CAM_COMMON_RESULT_H_
#define CAM_COMMON_RESULT_H_

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Qualcomm CamX/CHI-inspired unified result type shared by KMD & UMD.
 *
 * Semantics:
 *   == 0 : Success
 *   <  0 : Error (caller logs and returns or triggers degradation)
 *   >  0 : Non-fatal controlled status (degraded execution or scene gating)
 */
typedef enum CamResult {
    CAM_RESULT_SUCCESS           =  0,

    /* Fatal / Error codes (< 0) */
    CAM_RESULT_E_FAILED          = -1,
    CAM_RESULT_E_INVALID_PARAM   = -2,
    CAM_RESULT_E_TIMEOUT         = -3,
    CAM_RESULT_E_NOT_READY       = -4,
    CAM_RESULT_E_NOT_SUPPORTED   = -5,
    CAM_RESULT_E_IO              = -6,
    CAM_RESULT_E_NO_MEMORY       = -7,
    CAM_RESULT_E_BUSY            = -8,
    CAM_RESULT_E_FRAME_DROP      = -9,

    /* Controlled non-fatal status codes (> 0) */
    CAM_RESULT_E_DEGRADED        =  1, /* Partial fallback active (e.g. single cam) */
    CAM_RESULT_SCENE_NOT_MATCHED =  2, /* Scene gate not met (e.g. skip Night Mode) */
} CamResult;

#define CAM_SUCCEEDED(res)            ((res) == CAM_RESULT_SUCCESS)
#define CAM_FAILED(res)               ((res) <  CAM_RESULT_SUCCESS)
#define CAM_IS_DEGRADED(res)          ((res) == CAM_RESULT_E_DEGRADED)
#define CAM_IS_SCENE_NOT_MATCHED(res) ((res) == CAM_RESULT_SCENE_NOT_MATCHED)

static inline const char *CamResultToStr(CamResult res)
{
    switch (res) {
    case CAM_RESULT_SUCCESS:           return "SUCCESS";
    case CAM_RESULT_E_FAILED:          return "E_FAILED";
    case CAM_RESULT_E_INVALID_PARAM:   return "E_INVALID_PARAM";
    case CAM_RESULT_E_TIMEOUT:         return "E_TIMEOUT";
    case CAM_RESULT_E_NOT_READY:       return "E_NOT_READY";
    case CAM_RESULT_E_NOT_SUPPORTED:   return "E_NOT_SUPPORTED";
    case CAM_RESULT_E_IO:              return "E_IO";
    case CAM_RESULT_E_NO_MEMORY:       return "E_NO_MEMORY";
    case CAM_RESULT_E_BUSY:            return "E_BUSY";
    case CAM_RESULT_E_FRAME_DROP:      return "E_FRAME_DROP";
    case CAM_RESULT_E_DEGRADED:        return "E_DEGRADED";
    case CAM_RESULT_SCENE_NOT_MATCHED: return "SCENE_NOT_MATCHED";
    default:                           return "UNKNOWN_RESULT";
    }
}

#ifdef __cplusplus
}
#endif

#endif /* CAM_COMMON_RESULT_H_ */
