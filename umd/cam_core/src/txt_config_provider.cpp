#include "cam_core/adapters/txt_config_provider.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace cam::adapters::outbound {

namespace {

std::string Trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string ToLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool ParseUint32(const std::string& raw, uint32_t& out_val) {
    if (raw.empty()) return false;
    char* end_ptr = nullptr;
    unsigned long parsed = std::strtoul(raw.c_str(), &end_ptr, 0);
    if (end_ptr == raw.c_str() || *end_ptr != '\0') {
        return false;
    }
    out_val = static_cast<uint32_t>(parsed);
    return true;
}

}  // namespace

TxtConfigProvider::TxtConfigProvider(std::string file_path)
    : file_path_(std::move(file_path)) {}

CamResult TxtConfigProvider::Load(domain::OverrideSettings& out_settings) {
    std::ifstream ifs(file_path_);
    if (!ifs.is_open()) {
        return CAM_RESULT_E_IO;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return ParseContent(oss.str(), out_settings);
}

CamResult TxtConfigProvider::ParseContent(const std::string& content,
                                          domain::OverrideSettings& out_settings) {
    std::istringstream lines(content);
    std::string line;
    while (std::getline(lines, line)) {
        const size_t hash_pos = line.find('#');
        if (hash_pos != std::string::npos) {
            line.erase(hash_pos);
        }

        std::istringstream tokens(line);
        std::string token;
        while (std::getline(tokens, token, ';')) {
            token = Trim(token);
            if (token.empty()) continue;

            const size_t eq_pos = token.find('=');
            if (eq_pos == std::string::npos) continue;

            const std::string key = ToLower(Trim(token.substr(0, eq_pos)));
            const std::string val_str = Trim(token.substr(eq_pos + 1));
            uint32_t val = 0;
            if (!ParseUint32(val_str, val)) {
                return CAM_RESULT_E_INVALID_PARAM;
            }

            if (key == "kmdlogmask") {
                out_settings.kmd_log_mask = val;
            } else if (key == "umdlogmask") {
                out_settings.umd_log_mask = val;
            } else if (key == "tracemask") {
                out_settings.trace_mask = val;
            }
        }
    }
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::adapters::outbound
