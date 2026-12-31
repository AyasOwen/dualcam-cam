/* SPDX-License-Identifier: GPL-2.0 */
/**
 * @file test_cam_sdk_c11.c
 * @brief Pure ISO C11 minimal caller test for libcam_sdk.so.
 *
 * Verifies:
 *   1. common/include/cam_sdk.h compiles cleanly under strict C11 (-std=c11 -Wall -Wextra -Wpedantic -Werror)
 *      with zero C++/STL/OpenCV/Argus/OS header leakage.
 *   2. All 17 exported cam_sdk_* C ABI symbols resolve and link cleanly against libcam_sdk.so.
 *   3. ABI version, status string table, config/ABI validation, and NULL-handle lifecycle guards
 *      behave fail-closed without touching CSI hardware.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cam_sdk.h"

_Static_assert(CAM_SDK_ABI_MAJOR == 0u, "unexpected ABI major");
_Static_assert(CAM_SDK_ABI_MINOR == 1u, "unexpected ABI minor");
_Static_assert(CAM_SDK_ABI_VERSION == ((0u << 16) | 1u), "unexpected packed ABI version");
_Static_assert(CAM_SDK_OK == 0, "CAM_SDK_OK must be 0");
_Static_assert(CAM_SDK_E_DEGRADED > 0, "CAM_SDK_E_DEGRADED must be > 0");
_Static_assert(CAM_SDK_SCENE_NOT_MATCHED > 0, "CAM_SDK_SCENE_NOT_MATCHED must be > 0");
_Static_assert(CAM_SDK_E_ABI_MISMATCH < 0, "CAM_SDK_E_ABI_MISMATCH must be < 0");
_Static_assert(CAM_SDK_REC_IDLE == 0, "REC_IDLE mismatch");
_Static_assert(CAM_SDK_REC_RECORDING == 1, "REC_RECORDING mismatch");
_Static_assert(CAM_SDK_REC_FINALIZING == 2, "REC_FINALIZING mismatch");

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            fprintf(stderr, "[test_cam_sdk_c11] FAIL at %s:%d: %s\n", __FILE__, __LINE__,     \
                    #cond);                                                                   \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

static void dummy_notify_cb(uint64_t frame_seq, uint64_t tsc_sof_ns, void *user_data) {
    (void)frame_seq;
    (void)tsc_sof_ns;
    (void)user_data;
}

int main(void) {
    /* 1. ABI version & status string coverage */
    CHECK(cam_sdk_abi_version() == CAM_SDK_ABI_VERSION);

    const cam_sdk_status_t statuses[] = {
        CAM_SDK_OK,
        CAM_SDK_E_FAILED,
        CAM_SDK_E_INVALID_PARAM,
        CAM_SDK_E_TIMEOUT,
        CAM_SDK_E_NOT_READY,
        CAM_SDK_E_NOT_SUPPORTED,
        CAM_SDK_E_IO,
        CAM_SDK_E_NO_MEMORY,
        CAM_SDK_E_BUSY,
        CAM_SDK_E_FRAME_DROP,
        CAM_SDK_E_ABI_MISMATCH,
        CAM_SDK_E_DEGRADED,
        CAM_SDK_SCENE_NOT_MATCHED,
    };
    for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); ++i) {
        const char *s = cam_sdk_status_str(statuses[i]);
        CHECK(s != NULL && strlen(s) > 0u);
    }
    CHECK(strcmp(cam_sdk_status_str(CAM_SDK_OK), "OK") == 0);
    CHECK(strcmp(cam_sdk_status_str(CAM_SDK_E_ABI_MISMATCH), "E_ABI_MISMATCH") == 0);
    CHECK(strcmp(cam_sdk_status_str((cam_sdk_status_t)-999), "UNKNOWN_STATUS") == 0);

    /* 2. cam_sdk_open() fail-closed ABI & parameter validation (never touches CSI) */
    cam_sdk_handle_t *handle = (cam_sdk_handle_t *)0x1;
    cam_sdk_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));

    CHECK(cam_sdk_open(&cfg, NULL) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_open(NULL, &handle) == CAM_SDK_E_INVALID_PARAM);
    CHECK(handle == NULL);

    /* Zero struct_size -> ABI mismatch */
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_ABI_MISMATCH);
    CHECK(handle == NULL);

    /* Wrong struct_size -> ABI mismatch */
    cfg.struct_size = (uint32_t)(sizeof(cam_sdk_config_t) - 4u);
    cfg.abi_version = CAM_SDK_ABI_VERSION;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_ABI_MISMATCH);

    /* Zero abi_version -> ABI mismatch (guards CAM_SDK_ABI_MAJOR == 0) */
    cfg.struct_size = (uint32_t)sizeof(cam_sdk_config_t);
    cfg.abi_version = 0u;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_ABI_MISMATCH);

    /* Wrong major version -> ABI mismatch */
    cfg.abi_version = (1u << 16) | 1u;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_ABI_MISMATCH);

    /* Future minor version -> ABI mismatch */
    cfg.abi_version = (CAM_SDK_ABI_MAJOR << 16) | (CAM_SDK_ABI_MINOR + 1u);
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_ABI_MISMATCH);

    /* Valid ABI header, invalid stream parameters */
    cfg.abi_version = CAM_SDK_ABI_VERSION;
    cfg.width = 1280u;
    cfg.height = 0u;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_INVALID_PARAM);

    cfg.width = 127u;
    cfg.height = 72u;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_INVALID_PARAM);

    cfg.width = 1920u;
    cfg.height = 1080u;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_NOT_SUPPORTED);

    cfg.width = 1280u;
    cfg.height = 720u;
    cfg.fps = 240u;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_INVALID_PARAM);

    cfg.fps = 60u;
    cfg.max_in_flight = 5u;
    CHECK(cam_sdk_open(&cfg, &handle) == CAM_SDK_E_INVALID_PARAM);

    /* 3. Lifecycle & NULL-handle guards across all remaining exported C symbols */
    cam_sdk_close(NULL);

    CHECK(cam_sdk_start(NULL) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_stop(NULL) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_set_frame_notify_cb(NULL, dummy_notify_cb, NULL) == CAM_SDK_E_INVALID_PARAM);

    cam_sdk_frame_t frame;
    memset(&frame, 0, sizeof(frame));
    frame.dmabuf_fd = -1;
    CHECK(frame.dmabuf_fd == -1);
    CHECK(cam_sdk_borrow_frame(NULL, 0u, &frame) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_release_frame(NULL, &frame) == CAM_SDK_E_INVALID_PARAM);

    CHECK(cam_sdk_set_zoom(NULL, 1.0f, CAM_SDK_ZOOM_FLAG_NONE) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_set_zoom(NULL, 1.0f, CAM_SDK_ZOOM_FLAG_LOCK_1X) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_set_ae_roi(NULL, 0.5f, 0.5f, 0.2f, 1.0f) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_set_ae_lock(NULL, 1u) == CAM_SDK_E_INVALID_PARAM);
    uint8_t eis_on = 1u;
    CHECK(cam_sdk_set_eis_enabled(NULL, 1u) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_get_eis_enabled(NULL, &eis_on) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_get_eis_enabled(NULL, NULL) == CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_set_ev(NULL, 0.0f) == CAM_SDK_E_INVALID_PARAM);

    char path_buf[64];
    memset(path_buf, 0, sizeof(path_buf));
    CHECK(cam_sdk_capture_photo(NULL, CAM_SDK_PHOTO_AUTO, path_buf, sizeof(path_buf)) ==
          CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_start_recording(NULL, NULL, path_buf, sizeof(path_buf)) ==
          CAM_SDK_E_INVALID_PARAM);
    CHECK(cam_sdk_stop_recording(NULL) == CAM_SDK_E_INVALID_PARAM);

    cam_sdk_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    CHECK(cam_sdk_get_stats(NULL, &stats) == CAM_SDK_E_INVALID_PARAM);

    printf("[test_cam_sdk_c11] ALL PURE-C11 ABI CHECKS PASSED!\n");
    return 0;
}
