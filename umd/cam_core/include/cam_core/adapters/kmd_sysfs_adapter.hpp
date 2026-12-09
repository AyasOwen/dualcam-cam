#pragma once

#include <string>

#include "cam_core/ports/camera_ports.hpp"

namespace cam::adapters::outbound {

class KmdSysfsAdapter final : public ports::IKmdControl {
public:
    explicit KmdSysfsAdapter(std::string sysfs_dir = "/sys/module/nv_imx219/parameters");

    CamResult ApplyMasks(uint32_t kmd_log_mask, uint32_t trace_mask) override;

private:
    CamResult WriteUintParam(const std::string& param_name, uint32_t value);
    std::string sysfs_dir_;
};

}  // namespace cam::adapters::outbound
