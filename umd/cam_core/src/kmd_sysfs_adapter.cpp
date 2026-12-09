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

CamResult KmdSysfsAdapter::ApplyMasks(uint32_t kmd_log_mask, uint32_t trace_mask) {
    CamResult r1 = WriteUintParam("kmd_log_mask", kmd_log_mask);
    if (CAM_FAILED(r1)) {
        return r1;
    }
    return WriteUintParam("trace_mask", trace_mask);
}

}  // namespace cam::adapters::outbound
