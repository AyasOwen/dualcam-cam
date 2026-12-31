#include "cam_core/adapters/txt_config_provider.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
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

bool ParseFloat(const std::string& raw, float& out_val) {
    if (raw.empty()) return false;
    char* end_ptr = nullptr;
    float parsed = std::strtof(raw.c_str(), &end_ptr);
    if (end_ptr == raw.c_str() || *end_ptr != '\0') {
        return false;
    }
    out_val = parsed;
    return true;
}

bool ParseBool(const std::string& raw, bool& out_val) {
    const std::string low = ToLower(raw);
    if (low == "1" || low == "true" || low == "on" || low == "yes") {
        out_val = true;
        return true;
    }
    if (low == "0" || low == "false" || low == "off" || low == "no") {
        out_val = false;
        return true;
    }
    return false;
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
    const std::string main_content = oss.str();

    // Two-pass profile layering: if main config names a teleLensProfile (e.g. "3.6mm"),
    // load <config_dir>/lenses/tele_<profile>.cfg first as baseline, then overlay main config
    // so explicit keys in cam_override_settings.txt always take precedence.
    domain::OverrideSettings probe{};
    CamResult probe_res = ParseContent(main_content, probe);
    if (CAM_FAILED(probe_res)) {
        return probe_res;
    }
    if (!probe.tele_lens_profile.empty() &&
        probe.tele_lens_profile != "none" &&
        probe.tele_lens_profile != "custom") {
        const std::filesystem::path base_dir = std::filesystem::path(file_path_).parent_path();
        const std::filesystem::path profile_path =
            base_dir / "lenses" / ("tele_" + probe.tele_lens_profile + ".cfg");
        std::ifstream pifs(profile_path);
        if (pifs.is_open()) {
            std::ostringstream poss;
            poss << pifs.rdbuf();
            CamResult pres = ParseContent(poss.str(), out_settings);
            if (CAM_FAILED(pres)) {
                return pres;
            }
        }
    }
    return ParseContent(main_content, out_settings);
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
            const std::string val_low = ToLower(val_str);

            if (key == "kmdlogmask" || key == "umdlogmask" ||
                key == "umdverbosemask" || key == "tracemask" ||
                key == "hal3summaryeveryn" || key == "sceneevalhz" ||
                key == "zoomsmoothms" || key == "satcooldownms" ||
                key == "capturewidth" || key == "captureheight" ||
                key == "capturefps") {
                uint32_t val = 0;
                if (!ParseUint32(val_str, val)) {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
                if (key == "kmdlogmask") {
                    out_settings.kmd_log_mask = val;
                } else if (key == "umdlogmask") {
                    out_settings.umd_log_mask = val;
                } else if (key == "umdverbosemask") {
                    out_settings.umd_verbose_mask = val;
                } else if (key == "tracemask") {
                    out_settings.trace_mask = val;
                } else if (key == "hal3summaryeveryn") {
                    out_settings.hal3_summary_every_n = val;
                } else if (key == "sceneevalhz") {
                    out_settings.scene_eval_hz = std::max(1U, std::min(60U, val));
                } else if (key == "zoomsmoothms") {
                    out_settings.zoom_smooth_ms = std::min(2000U, val);
                } else if (key == "satcooldownms") {
                    out_settings.sat_cooldown_ms = std::min(30000U, val);
                } else if (key == "capturewidth") {
                    out_settings.capture_width = static_cast<int>(std::min(8192U, val));
                } else if (key == "captureheight") {
                    out_settings.capture_height = static_cast<int>(std::min(8192U, val));
                } else if (key == "capturefps") {
                    out_settings.capture_fps = static_cast<int>(std::min(240U, val));
                }
            } else if (key == "sceneenable" || key == "scenehighlightaeenable" ||
                       key == "glareoverlay" || key == "zoomantighost" ||
                       key == "telelscenable" || key == "satpowersave" ||
                       key == "lazystillstream" || key == "satcolormatch" ||
                       key == "ispautodenoise" || key == "telelscchromasmooth" ||
                       key == "zoomdenoiseenable" || key == "threeasyncpreferexpoverispgain" ||
                       key == "isprawobauto" || key == "satcenterfusion" ||
                       key == "zoomtnrenable" || key == "shadowtoeenable" ||
                       key == "eisenable") {
                bool b = false;
                if (!ParseBool(val_str, b)) {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
                if (key == "sceneenable") {
                    out_settings.scene_enable = b;
                } else if (key == "scenehighlightaeenable") {
                    out_settings.scene_highlight_ae_enable = b;
                } else if (key == "glareoverlay") {
                    out_settings.glare_overlay = b;
                } else if (key == "zoomantighost") {
                    out_settings.zoom_anti_ghost = b;
                } else if (key == "telelscenable") {
                    out_settings.tele_lsc_enable = b;
                } else if (key == "satpowersave") {
                    out_settings.sat_power_save = b;
                } else if (key == "lazystillstream") {
                    out_settings.lazy_still_stream = b;
                } else if (key == "satcolormatch") {
                    out_settings.sat_color_match = b;
                } else if (key == "ispautodenoise") {
                    out_settings.isp_auto_denoise = b;
                } else if (key == "telelscchromasmooth") {
                    out_settings.tele_lsc_chroma_smooth = b;
                } else if (key == "zoomdenoiseenable") {
                    out_settings.zoom_denoise_enable = b;
                } else if (key == "threeasyncpreferexpoverispgain") {
                    out_settings.three_a_prefer_exp_over_isp_gain = b;
                } else if (key == "isprawobauto") {
                    out_settings.isp_raw_ob_auto = b;
                } else if (key == "satcenterfusion") {
                    out_settings.sat_center_fusion = b;
                } else if (key == "zoomtnrenable") {
                    out_settings.zoom_tnr_enable = b;
                } else if (key == "shadowtoeenable") {
                    out_settings.shadow_toe_enable = b;
                } else if (key == "eisenable") {
                    out_settings.eis_enable = b;
                }
            } else if (key == "threeaslewevperstep" || key == "ispdenoisestrength" ||
                       key == "ispedgeenhancestrength" || key == "satdefaultscale" ||
                       key == "satmaxzoom" || key == "telestandaloneevcomp" ||
                       key == "telelscblackfloor" || key == "telelscsatgain" ||
                       key == "zoomdenoisestart" || key == "zoomdenoisestrength" ||
                       key == "isprawobmaxdelta" || key == "ispdefogamount" ||
                       key == "zoomtnrstrength" || key == "shadowtoestrength" ||
                       key == "telehwccmsatgain" || key == "threeainitialsensratio") {
                float f = 0.0f;
                if (!ParseFloat(val_str, f)) {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
                if (key == "threeaslewevperstep") {
                    out_settings.three_a_slew_ev_per_step = std::max(0.05f, std::min(2.0f, f));
                } else if (key == "ispdenoisestrength") {
                    out_settings.isp_denoise_strength = std::max(0.0f, std::min(1.0f, f));
                } else if (key == "ispedgeenhancestrength") {
                    out_settings.isp_edge_enhance_strength = std::max(0.0f, std::min(1.0f, f));
                } else if (key == "satdefaultscale") {
                    out_settings.sat_default_scale = std::max(1.2f, std::min(10.0f, f));
                } else if (key == "satmaxzoom") {
                    out_settings.sat_max_zoom = std::max(2.0f, std::min(12.0f, f));
                } else if (key == "telestandaloneevcomp") {
                    out_settings.tele_standalone_ev_comp = std::max(-2.0f, std::min(2.0f, f));
                } else if (key == "telelscblackfloor") {
                    out_settings.tele_lsc_black_floor = std::max(0.0f, std::min(35.0f, f));
                } else if (key == "telelscsatgain") {
                    out_settings.tele_lsc_sat_gain = std::max(0.50f, std::min(1.80f, f));
                } else if (key == "zoomdenoisestart") {
                    out_settings.zoom_denoise_start = std::max(1.05f, std::min(4.0f, f));
                } else if (key == "zoomdenoisestrength") {
                    out_settings.zoom_denoise_strength = std::max(0.0f, std::min(1.0f, f));
                } else if (key == "isprawobmaxdelta") {
                    out_settings.isp_raw_ob_max_delta = std::max(0.0f, std::min(0.04f, f));
                } else if (key == "ispdefogamount") {
                    out_settings.isp_defog_amount = std::max(0.0f, std::min(0.50f, f));
                } else if (key == "zoomtnrstrength") {
                    out_settings.zoom_tnr_strength = std::max(0.0f, std::min(0.85f, f));
                } else if (key == "shadowtoestrength") {
                    out_settings.shadow_toe_strength = std::max(0.0f, std::min(1.0f, f));
                } else if (key == "telehwccmsatgain") {
                    out_settings.tele_hw_ccm_sat_gain = std::max(0.70f, std::min(1.50f, f));
                } else if (key == "threeainitialsensratio") {
                    out_settings.three_a_initial_sens_ratio = std::max(0.25f, std::min(4.0f, f));
                }
            } else if (key == "ispdenoisemode") {
                if (val_low == "off") {
                    out_settings.isp_denoise_mode = domain::IspDenoiseMode::OFF;
                } else if (val_low == "fast") {
                    out_settings.isp_denoise_mode = domain::IspDenoiseMode::FAST;
                } else if (val_low == "hq" || val_low == "high_quality") {
                    out_settings.isp_denoise_mode = domain::IspDenoiseMode::HIGH_QUALITY;
                } else if (val_low == "auto") {
                    out_settings.isp_denoise_mode = domain::IspDenoiseMode::AUTO;
                } else {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
            } else if (key == "telelensprofile") {
                out_settings.tele_lens_profile = val_str;
            } else if (key == "telelsclutpath") {
                if (!val_str.empty()) {
                    out_settings.tele_lsc_lut_path = val_str;
                }
            } else if (key == "telecalibpath") {
                out_settings.tele_calib_path = val_str;
            } else if (key == "stereocalibpath") {
                out_settings.stereo_calib_path = val_str;
            } else if (key == "glaremode") {
                if (val_low == "off") {
                    out_settings.glare_mode = domain::GlareMode::OFF;
                } else if (val_low == "auto") {
                    out_settings.glare_mode = domain::GlareMode::AUTO;
                } else if (val_low == "force") {
                    out_settings.glare_mode = domain::GlareMode::FORCE;
                } else {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
            } else if (key == "pixelformat") {
                domain::PixelFormat pf = domain::PixelFormat::NV12;
                if (!domain::ParsePixelFormatStr(val_str, pf)) {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
                out_settings.pixel_format = pf;
                out_settings.has_pixel_format = true;
            } else if (key == "photomode") {
                if (val_low == "auto") {
                    out_settings.photo_mode = domain::PhotoMode::AUTO;
                } else if (val_low == "zsl") {
                    out_settings.photo_mode = domain::PhotoMode::ZSL;
                } else if (val_low == "hdr") {
                    out_settings.photo_mode = domain::PhotoMode::HDR;
                } else {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
            } else {
                // Backward-compatible numeric validation for unknown keys
                uint32_t unused = 0;
                if (!ParseUint32(val_str, unused)) {
                    return CAM_RESULT_E_INVALID_PARAM;
                }
            }
        }
    }
    return CAM_RESULT_SUCCESS;
}

}  // namespace cam::adapters::outbound
