#include "cam_sdk.h"

#include <memory>
#include <new>
#include <utility>

#include "cam_sdk_instance.hpp"

struct cam_sdk_handle {
    std::unique_ptr<cam::sdk::CamSdkInstance> impl;
};

namespace {

template <typename Fn>
cam_sdk_status_t GuardedCall(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return CAM_SDK_E_NO_MEMORY;
    } catch (...) {
        return CAM_SDK_E_FAILED;
    }
}

}  // namespace

extern "C" {

CAM_SDK_API uint32_t cam_sdk_abi_version(void) {
    return CAM_SDK_ABI_VERSION;
}

CAM_SDK_API const char* cam_sdk_status_str(cam_sdk_status_t status) {
    return cam::sdk::CamSdkInstance::StatusToStr(status);
}

CAM_SDK_API cam_sdk_status_t cam_sdk_open(const cam_sdk_config_t* cfg,
                                          cam_sdk_handle_t** out_handle) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!out_handle) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        *out_handle = nullptr;

        cam::sdk::ResolvedSdkConfig resolved{};
        const cam_sdk_status_t vres = cam::sdk::CamSdkInstance::ValidateConfig(cfg, resolved);
        if (vres < CAM_SDK_OK) {
            return vres;
        }

        cam_sdk_status_t open_status = CAM_SDK_E_FAILED;
        auto inst = cam::sdk::CamSdkInstance::CreateHardwareInstance(resolved, open_status);
        if (!inst || open_status < CAM_SDK_OK) {
            return (open_status < CAM_SDK_OK) ? open_status : CAM_SDK_E_FAILED;
        }

        auto* h = new cam_sdk_handle();
        h->impl = std::move(inst);
        *out_handle = h;
        return open_status;
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_start(cam_sdk_handle_t* handle) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->Start();
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_stop(cam_sdk_handle_t* handle) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->Stop();
    });
}

CAM_SDK_API void cam_sdk_close(cam_sdk_handle_t* handle) {
    if (!handle) {
        return;
    }
    try {
        if (handle->impl) {
            (void)handle->impl->Stop();
            handle->impl.reset();
        }
    } catch (...) {
        // Never allow C++ exceptions to cross the C ABI boundary.
    }
    delete handle;
}

CAM_SDK_API cam_sdk_status_t cam_sdk_set_frame_notify_cb(cam_sdk_handle_t* handle,
                                                         cam_sdk_frame_notify_cb cb,
                                                         void* user_data) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->SetFrameNotifyCallback(cb, user_data);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_borrow_frame(cam_sdk_handle_t* handle,
                                                  uint32_t timeout_ms,
                                                  cam_sdk_frame_t* out_frame) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl || !out_frame) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->BorrowFrame(timeout_ms, out_frame);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_release_frame(cam_sdk_handle_t* handle,
                                                   cam_sdk_frame_t* frame) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl || !frame) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->ReleaseFrame(frame);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_set_zoom(cam_sdk_handle_t* handle,
                                              float ratio,
                                              uint32_t flags) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->SetZoom(ratio, flags);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_set_ae_roi(cam_sdk_handle_t* handle,
                                                float norm_x,
                                                float norm_y,
                                                float box_size,
                                                float weight) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->SetAeRoi(norm_x, norm_y, box_size, weight);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_set_ae_lock(cam_sdk_handle_t* handle,
                                                 uint8_t locked) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->SetAeLock(locked);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_set_eis_enabled(cam_sdk_handle_t* handle,
                                                     uint8_t enabled) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->SetEisEnabled(enabled);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_get_eis_enabled(cam_sdk_handle_t* handle,
                                                     uint8_t* out_enabled) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl || !out_enabled) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->GetEisEnabled(out_enabled);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_set_ev(cam_sdk_handle_t* handle,
                                            float ev_offset) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->SetEv(ev_offset);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_capture_photo(cam_sdk_handle_t* handle,
                                                   cam_sdk_photo_mode_t mode,
                                                   char* out_path,
                                                   size_t out_path_cap) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->CapturePhoto(mode, out_path, out_path_cap);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_start_recording(cam_sdk_handle_t* handle,
                                                     const char* output_dir,
                                                     char* out_path,
                                                     size_t out_path_cap) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->StartRecording(output_dir, out_path, out_path_cap);
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_stop_recording(cam_sdk_handle_t* handle) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->StopRecording();
    });
}

CAM_SDK_API cam_sdk_status_t cam_sdk_get_stats(cam_sdk_handle_t* handle,
                                               cam_sdk_stats_t* out_stats) {
    return GuardedCall([&]() -> cam_sdk_status_t {
        if (!handle || !handle->impl || !out_stats) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        return handle->impl->GetStats(out_stats);
    });
}

}  // extern "C"
