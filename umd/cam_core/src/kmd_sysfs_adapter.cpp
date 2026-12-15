#include "cam_core/adapters/kmd_sysfs_adapter.hpp"

#include <fstream>

namespace cam::adapters::outbound {

KmdSysfsAdapter::KmdSysfsAdapter(std::string sysfs_dir)
    : sysfs_dir_(std::move(sysfs_dir)) {}

CamResult KmdSysfsAdapter::WriteUintParam(const std::string& param_name, uint32_t value) {
    const std::string path = sysfs_dir_ + "/" + param_name;
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        return CAM_RESULT_E_NOT_READY;
    }
    ofs << value << '\n';
    if (!ofs.good()) {
        return CAM_RESULT_E_IO;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult KmdSysfsAdapter::WriteUint64Param(const std::string& param_name, uint64_t value) {
    const std::string path = sysfs_dir_ + "/" + param_name;
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        return CAM_RESULT_E_NOT_READY;
    }
    ofs << value << '\n';
    if (!ofs.good()) {
        return CAM_RESULT_E_IO;
    }
    return CAM_RESULT_SUCCESS;
}

CamResult KmdSysfsAdapter::ApplyMasks(uint32_t kmd_log_mask, uint32_t trace_mask) {
    CamResult r1 = WriteUintParam("kmd_log_mask", kmd_log_mask);
    if (CAM_FAILED(r1)) {
        return r1;
    }
    return WriteUintParam("trace_mask", trace_mask);
}

CamResult KmdSysfsAdapter::NotifyFrameDrop(uint64_t req_id, int64_t /*frame_id*/,
                                           const char* /*reason*/) {
    if (drop_sysfs_missing_) {
        return CAM_RESULT_E_NOT_READY;
    }
    CamResult r = WriteUint64Param("umd_drop_notify", req_id);
    if (r == CAM_RESULT_E_NOT_READY) {
        // Old nv_imx219.ko loaded or non-root without 0666 perm: avoid repeated open() spam
        drop_sysfs_missing_ = true;
    }
    return r;
}

}  // namespace cam::adapters::outbound
