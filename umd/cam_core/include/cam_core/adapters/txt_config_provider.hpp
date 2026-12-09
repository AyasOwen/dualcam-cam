#pragma once

#include <string>

#include "cam_core/ports/camera_ports.hpp"

namespace cam::adapters::outbound {

/**
 * @brief Parses CamX-style override settings txt file.
 * Supports both semicolon-separated (`kmdLogMask=0x37;umdLogMask=0x0D;`)
 * and line-by-line formats, hex (0x...) and decimal values, and '#' comments.
 */
class TxtConfigProvider final : public ports::IConfigProvider {
public:
    explicit TxtConfigProvider(std::string file_path);

    CamResult Load(domain::OverrideSettings& out_settings) override;
    std::string GetSourcePath() const override { return file_path_; }

    static CamResult ParseContent(const std::string& content,
                                  domain::OverrideSettings& out_settings);

private:
    std::string file_path_;
};

}  // namespace cam::adapters::outbound
