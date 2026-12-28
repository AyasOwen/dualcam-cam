#include "cam_chi/color_shading_corrector.hpp"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "chi_pixel_utils.hpp"
#include "cam_logger.hpp"

namespace cam::application {

namespace {

constexpr float kMinGain = 0.45f;
constexpr float kMaxGain = 2.00f;
constexpr int64_t kMaxCachedGainPixels = 1280LL * 720LL;

std::atomic<uint64_t> g_next_lsc_lut_version{1};

inline uint64_t AllocateLutVersion() noexcept {
    return g_next_lsc_lut_version.fetch_add(1, std::memory_order_relaxed);
}

inline int ClampU8(int v) noexcept {
    return (v < 0) ? 0 : ((v > 255) ? 255 : v);
}

inline float ClampF(float v, float lo, float hi) noexcept {
    return std::max(lo, std::min(hi, v));
}

inline uint64_t SteadyNowUs() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

inline void YuvToRgbFloat(int y, int cb, int cr, float& r, float& g, float& b) noexcept {
    // BT.601 studio-range (16..235) — exact match to OpenCV COLOR_YUV2BGR_NV12 & ApplyNv12ToCopy
    const float cy = std::max(0.0f, static_cast<float>(y - 16)) * 1.164383f;
    const float cbf = static_cast<float>(cb - 128);
    const float crf = static_cast<float>(cr - 128);
    r = ClampF(cy + 1.596027f * crf, 0.0f, 255.0f);
    g = ClampF(cy - 0.391762f * cbf - 0.812968f * crf, 0.0f, 255.0f);
    b = ClampF(cy + 2.017232f * cbf, 0.0f, 255.0f);
}

// Convert legacy version=1 (BT.601 full-range) inverse LSC gains to version=2 (BT.601 studio-range)
inline void ConvertFullRangeGainToStudioRange(float gain_r_v1, float gain_b_v1,
                                              float& out_gain_r, float& out_gain_b) noexcept {
    const float rg_f = 1.0f / std::max(0.15f, gain_r_v1);
    const float bg_f = 1.0f / std::max(0.15f, gain_b_v1);
    const float a11 = 0.344136f * rg_f;
    const float a12 = 1.402f + 0.714136f * rg_f;
    const float c1 = rg_f - 1.0f;
    const float a21 = 1.772f + 0.344136f * bg_f;
    const float a22 = 0.714136f * bg_f;
    const float c2 = bg_f - 1.0f;
    const float det = a11 * a22 - a12 * a21;
    if (std::fabs(det) < 1e-6f) {
        out_gain_r = gain_r_v1;
        out_gain_b = gain_b_v1;
        return;
    }
    const float u = (c1 * a22 - c2 * a12) / det;
    const float v = (a11 * c2 - a21 * c1) / det;
    constexpr float kRefY = 155.0f;
    const float cy = (kRefY - 16.0f) * 1.164383f;
    const float cb_off = kRefY * u;
    const float cr_off = kRefY * v;
    const float r_s = std::max(1.0f, cy + 1.596027f * cr_off);
    const float g_s = std::max(1.0f, cy - 0.391762f * cb_off - 0.812968f * cr_off);
    const float b_s = std::max(1.0f, cy + 2.017232f * cb_off);
    out_gain_r = ClampF(g_s / r_s, kMinGain, kMaxGain);
    out_gain_b = ClampF(g_s / b_s, kMinGain, kMaxGain);
}

inline void BilinearLookupQ8(const uint16_t* grid, int gw, int gh,
                             float nx, float ny, uint32_t& out_q8) noexcept {
    const float fx = ClampF(nx * static_cast<float>(gw) - 0.5f, 0.0f, static_cast<float>(gw - 1));
    const float fy = ClampF(ny * static_cast<float>(gh) - 0.5f, 0.0f, static_cast<float>(gh - 1));
    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int x1 = std::min(gw - 1, x0 + 1);
    const int y1 = std::min(gh - 1, y0 + 1);
    const int tx_q8 = static_cast<int>((fx - static_cast<float>(x0)) * 256.0f);
    const int ty_q8 = static_cast<int>((fy - static_cast<float>(y0)) * 256.0f);

    const int v00 = grid[y0 * gw + x0];
    const int v10 = grid[y0 * gw + x1];
    const int v01 = grid[y1 * gw + x0];
    const int v11 = grid[y1 * gw + x1];
    const int top = v00 + (((v10 - v00) * tx_q8) >> 8);
    const int bot = v01 + (((v11 - v01) * tx_q8) >> 8);
    out_q8 = static_cast<uint32_t>(top + (((bot - top) * ty_q8) >> 8));
}

inline uint16_t StrengthToQ8(float lsc_strength) noexcept {
    const float s = ClampF(lsc_strength, 0.0f, 1.0f);
    return static_cast<uint16_t>(std::max(0, std::min(256, static_cast<int>(std::lround(s * 256.0f)))));
}

inline uint32_t BlendGainQ8(uint32_t gain_q8, uint16_t strength_q8) noexcept {
    if (strength_q8 >= 256U) return gain_q8;
    const int blended = 256 + (((static_cast<int>(gain_q8) - 256) * static_cast<int>(strength_q8)) >> 8);
    return static_cast<uint32_t>(std::max(1, std::min(1024, blended)));
}

}  // namespace

float ColorShadingCorrector::ComputeIspLscStrength(float isp_digital_gain) noexcept {
    if (!std::isfinite(isp_digital_gain) || isp_digital_gain <= 4.0f) {
        return 1.0f;
    }
    const float t = ClampF((std::log2(isp_digital_gain) - 2.0f) / 5.0f, 0.0f, 1.0f);
    return 1.0f - 0.60f * t;
}

ColorShadingCorrector::ColorShadingCorrector(std::string lut_path)
    : lut_path_(std::move(lut_path)) {}

void ColorShadingCorrector::BuildDerivedTables(LutData& d) noexcept {
    for (size_t i = 0; i < kGridSize; ++i) {
        d.gain_r_q8[i] = static_cast<uint16_t>(
            std::max(1, std::min(1024, static_cast<int>(std::lround(d.gain_r[i] * 256.0f)))));
        d.gain_b_q8[i] = static_cast<uint16_t>(
            std::max(1, std::min(1024, static_cast<int>(std::lround(d.gain_b[i] * 256.0f)))));
    }

    d.do_dehaze = (d.black_floor >= 0.5f);
    const float bf = d.black_floor;
    const float dscale = d.do_dehaze ? (255.0f / (255.0f - bf)) : 1.0f;
    for (int v = 0; v < 256; ++v) {
        if (!d.do_dehaze) {
            d.dehaze_lut[v] = static_cast<uint8_t>(v);
        } else {
            const float fv = static_cast<float>(v);
            const float out = (fv <= bf) ? (fv * 0.25f) : ((fv - bf) * dscale);
            d.dehaze_lut[v] = static_cast<uint8_t>(ClampU8(static_cast<int>(std::lround(out))));
        }
    }

    d.do_sat = (std::fabs(d.sat_gain - 1.0f) >= 0.02f);
    for (int luma = 0; luma < 256; ++luma) {
        if (!d.do_sat || luma <= 52) {
            d.sat_extra_q8_lut[luma] = 0;
        } else {
            // Smooth shadow taper [52..108]: zero dark chroma noise boost, clean midtone color!
            const float w = ClampF((static_cast<float>(luma) - 52.0f) / 56.0f, 0.0f, 1.0f);
            d.sat_extra_q8_lut[luma] = static_cast<int16_t>(
                std::lround((d.sat_gain - 1.0f) * w * 256.0f));
        }
    }

    // Smooth clipped-highlight guard [232..254]: prevents ISP-shoulder-clipped corners from turning cyan/green!
    for (int v = 0; v < 256; ++v) {
        if (v < 232) {
            d.clip_t_q8_lut[v] = 0;
        } else {
            const float t = ClampF((static_cast<float>(v) - 232.0f) / 22.0f, 0.0f, 1.0f);
            d.clip_t_q8_lut[v] = static_cast<uint16_t>(std::lround(t * 256.0f));
        }
    }
}

void ColorShadingCorrector::SetEnabled(bool enable) noexcept {
    enabled_.store(enable, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_LSC, "CAM1 Tele inverse LSC %s (calibrated=%d)",
            enable ? "ENABLED" : "DISABLED",
            calibrated_.load(std::memory_order_relaxed) ? 1 : 0);
}

std::shared_ptr<const ColorShadingCorrector::LutData> ColorShadingCorrector::AcquireActiveLut() const {
    if (!IsActive()) return nullptr;
    std::lock_guard<std::mutex> lock(mtx_);
    return (active_lut_ && active_lut_->valid) ? active_lut_ : nullptr;
}

void ColorShadingCorrector::SmoothGrid(float* grid, int w, int h, int iterations) {
    std::vector<float> tmp(static_cast<size_t>(w * h), 1.0f);
    for (int it = 0; it < iterations; ++it) {
        for (int y = 0; y < h; ++y) {
            tmp[y * w] = grid[y * w];
            tmp[y * w + (w - 1)] = grid[y * w + (w - 1)];
            for (int x = 1; x < w - 1; ++x) {
                tmp[y * w + x] = 0.25f * grid[y * w + (x - 1)] +
                                 0.50f * grid[y * w + x] +
                                 0.25f * grid[y * w + (x + 1)];
            }
        }
        for (int x = 0; x < w; ++x) {
            grid[x] = tmp[x];
            grid[(h - 1) * w + x] = tmp[(h - 1) * w + x];
        }
        for (int y = 1; y < h - 1; ++y) {
            for (int x = 0; x < w; ++x) {
                grid[y * w + x] = 0.25f * tmp[(y - 1) * w + x] +
                                  0.50f * tmp[y * w + x] +
                                  0.25f * tmp[(y + 1) * w + x];
            }
        }
    }
}

CamResult ColorShadingCorrector::CalibrateFromNv12Frames(
    const std::vector<domain::FrameBuffer>& raw_frames,
    std::string* out_detail) {
    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::CalibrateWhiteWall");
    if (raw_frames.empty()) {
        if (out_detail) *out_detail = "No raw frames provided for calibration";
        return CAM_RESULT_E_NOT_READY;
    }

    double sum_r[kGridSize]{};
    double sum_g[kGridSize]{};
    double sum_b[kGridSize]{};
    uint64_t valid_cnt[kGridSize]{};
    uint64_t clipped_cnt = 0;
    uint64_t dark_cnt = 0;
    uint64_t all_samples = 0;
    int valid_frames = 0;

    for (const auto& fb : raw_frames) {
        if (!fb.HasValidPixels() || !detail::IsSupportedColorFormat(fb.format) ||
            fb.width < kGridW * 4 || fb.height < kGridH * 4) {
            continue;
        }
        const int w = fb.width;
        const int h = fb.height;
        ++valid_frames;

        for (int y = 0; y < h; y += 2) {
            const int gy = std::min(kGridH - 1, (y * kGridH) / h);
            for (int x = 0; x < w; x += 2) {
                const int gx = std::min(kGridW - 1, (x * kGridW) / w);
                const size_t idx = static_cast<size_t>(gy * kGridW + gx);
                int yv = 0, cbv = 128, crv = 128;
                if (!detail::SamplePixelYuv(fb, x, y, yv, cbv, crv)) continue;
                ++all_samples;
                if (yv > 242) {
                    ++clipped_cnt;
                    continue;
                }
                if (yv < 32) {
                    ++dark_cnt;
                    continue;
                }
                float r = 0.0f, g = 0.0f, b = 0.0f;
                YuvToRgbFloat(yv, cbv, crv, r, g, b);
                if (g < 15.0f) continue;
                sum_r[idx] += static_cast<double>(r);
                sum_g[idx] += static_cast<double>(g);
                sum_b[idx] += static_cast<double>(b);
                ++valid_cnt[idx];
            }
        }
    }

    if (valid_frames == 0 || all_samples == 0) {
        if (out_detail) *out_detail = "No valid native NV12 Tele frames available";
        return CAM_RESULT_E_NOT_READY;
    }

    const double clip_ratio = static_cast<double>(clipped_cnt) / static_cast<double>(all_samples);
    const double dark_ratio = static_cast<double>(dark_cnt) / static_cast<double>(all_samples);
    if (clip_ratio > 0.25 || dark_ratio > 0.25) {
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                      "White-wall exposure out of range (clipped=%.1f%%, dark=%.1f%%); adjust lighting/distance",
                      clip_ratio * 100.0, dark_ratio * 100.0);
        if (out_detail) *out_detail = msg;
        UMD_LOG_ERR(UMD_LOG_LSC, CAM_RESULT_E_INVALID_PARAM, "%s", msg);
        return CAM_RESULT_E_INVALID_PARAM;
    }

    float rg_grid[kGridSize]{};
    float bg_grid[kGridSize]{};
    double global_rg_sum = 0.0, global_bg_sum = 0.0;
    int good_cells = 0;

    for (size_t i = 0; i < kGridSize; ++i) {
        if (valid_cnt[i] >= 16 && sum_g[i] > 1.0) {
            rg_grid[i] = static_cast<float>(sum_r[i] / sum_g[i]);
            bg_grid[i] = static_cast<float>(sum_b[i] / sum_g[i]);
            global_rg_sum += rg_grid[i];
            global_bg_sum += bg_grid[i];
            ++good_cells;
        } else {
            rg_grid[i] = -1.0f;
            bg_grid[i] = -1.0f;
        }
    }

    if (good_cells < static_cast<int>(kGridSize) * 8 / 10) {
        if (out_detail) *out_detail = "Too few well-exposed cells on flat-field target";
        return CAM_RESULT_E_INVALID_PARAM;
    }

    const float fallback_rg = static_cast<float>(global_rg_sum / static_cast<double>(good_cells));
    const float fallback_bg = static_cast<float>(global_bg_sum / static_cast<double>(good_cells));
    for (size_t i = 0; i < kGridSize; ++i) {
        if (rg_grid[i] < 0.0f) {
            rg_grid[i] = fallback_rg;
            bg_grid[i] = fallback_bg;
        }
    }

    SmoothGrid(rg_grid, kGridW, kGridH, 2);
    SmoothGrid(bg_grid, kGridW, kGridH, 2);

    double c_rg = 0.0, c_bg = 0.0;
    int c_cnt = 0;
    for (int gy = (kGridH / 2) - 2; gy < (kGridH / 2) + 2; ++gy) {
        for (int gx = (kGridW / 2) - 2; gx < (kGridW / 2) + 2; ++gx) {
            const size_t idx = static_cast<size_t>(gy * kGridW + gx);
            c_rg += rg_grid[idx];
            c_bg += bg_grid[idx];
            ++c_cnt;
        }
    }
    const float ref_rg = static_cast<float>(c_rg / std::max(1, c_cnt));
    const float ref_bg = static_cast<float>(c_bg / std::max(1, c_cnt));

    auto next_lut = std::make_shared<LutData>();
    next_lut->version = AllocateLutVersion();
    next_lut->valid = true;
    float min_gr = 10.0f, max_gr = 0.0f;
    float min_gb = 10.0f, max_gb = 0.0f;
    float max_edge_rg = 0.0f;

    for (int gy = 0; gy < kGridH; ++gy) {
        for (int gx = 0; gx < kGridW; ++gx) {
            const size_t idx = static_cast<size_t>(gy * kGridW + gx);
            const float gr = ClampF(1.0f / std::max(0.15f, rg_grid[idx]), kMinGain, kMaxGain);
            const float gb = ClampF(1.0f / std::max(0.15f, bg_grid[idx]), kMinGain, kMaxGain);
            next_lut->gain_r[idx] = gr;
            next_lut->gain_b[idx] = gb;
            min_gr = std::min(min_gr, gr);
            max_gr = std::max(max_gr, gr);
            min_gb = std::min(min_gb, gb);
            max_gb = std::max(max_gb, gb);
            if (gx == 0 || gx == kGridW - 1 || gy == 0 || gy == kGridH - 1) {
                max_edge_rg = std::max(max_edge_rg, rg_grid[idx]);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mtx_);
        next_lut->black_floor = black_floor_;
        next_lut->sat_gain = sat_gain_;
        BuildDerivedTables(*next_lut);
        active_lut_ = next_lut;
        center_rg_ = ref_rg;
        center_bg_ = ref_bg;
        edge_rg_before_ = max_edge_rg;
        min_gain_r_ = min_gr;
        max_gain_r_ = max_gr;
        min_gain_b_ = min_gb;
        max_gain_b_ = max_gb;
    }
    calibrated_.store(true, std::memory_order_relaxed);
    enabled_.store(true, std::memory_order_relaxed);

    CamResult save_res = SaveToFile();
    char summary[256];
    std::snprintf(summary, sizeof(summary),
                  "Calibrated 2D from %d frames: center R/G=%.3f B/G=%.3f, maxEdge R/G=%.3f -> gainR=[%.3f..%.3f] gainB=[%.3f..%.3f] (%s)",
                  valid_frames, ref_rg, ref_bg, max_edge_rg, min_gr, max_gr, min_gb, max_gb,
                  CAM_SUCCEEDED(save_res) ? "saved" : "save-failed");
    if (out_detail) *out_detail = summary;
    UMD_LOG(UMD_LOG_LSC, "%s", summary);
    return CAM_SUCCEEDED(save_res) ? CAM_RESULT_SUCCESS : CAM_RESULT_E_DEGRADED;
}

void ColorShadingCorrector::SetToneParams(float black_floor, float sat_gain, bool persist) noexcept {
    const float bf = ClampF(black_floor, 0.0f, 35.0f);
    const float sg = ClampF(sat_gain, 0.50f, 1.80f);
    {
        std::lock_guard<std::mutex> lock(mtx_);
        black_floor_ = bf;
        sat_gain_ = sg;
        if (active_lut_ && active_lut_->valid) {
            auto updated = std::make_shared<LutData>(*active_lut_);
            updated->black_floor = bf;
            updated->sat_gain = sg;
            BuildDerivedTables(*updated);
            active_lut_ = updated;
        }
    }
    if (persist && calibrated_.load(std::memory_order_relaxed)) {
        (void)SaveToFile();
    }
    UMD_LOG(UMD_LOG_LSC, "CAM1 LSC tone params updated: blackFloor=%.1f satGain=%.2f%s",
            static_cast<double>(bf), static_cast<double>(sg), persist ? "" : " (runtime)");
}

CamResult ColorShadingCorrector::CalibrateRadialFromSceneNv12(
    const std::vector<domain::FrameBuffer>& raw_frames,
    std::string* out_detail) {
    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::CalibrateRadialScene");
    if (raw_frames.empty()) {
        if (out_detail) *out_detail = "No raw frames provided for radial calibration";
        return CAM_RESULT_E_NOT_READY;
    }

    struct Obs {
        double u;
        double rg;
        double bg;
    };
    std::vector<Obs> samples;
    samples.reserve(1024);

    constexpr float kCx = 0.46f;
    constexpr float kCy = 0.48f;
    int valid_frames = 0;

    for (const auto& fb : raw_frames) {
        if (!fb.HasValidPixels() || !detail::IsSupportedColorFormat(fb.format) ||
            fb.width < 320 || fb.height < 180) {
            continue;
        }
        const int w = fb.width, h = fb.height;
        const float aspect = static_cast<float>(h) / static_cast<float>(w);
        ++valid_frames;

        const int bw = std::max(16, w / 32);
        const int bh = std::max(16, h / 18);
        for (int py = bh / 2; py < h - bh / 2; py += bh) {
            for (int px = bw / 2; px < w - bw / 2; px += bw) {
                double sr = 0.0, sg = 0.0, sb = 0.0, sy = 0.0, sy2 = 0.0;
                int cnt = 0;
                bool has_clip = false;
                for (int y = py - 6; y <= py + 6; y += 2) {
                    for (int x = px - 6; x <= px + 6; x += 2) {
                        int yv = 0, cbv = 128, crv = 128;
                        if (!detail::SamplePixelYuv(fb, x, y, yv, cbv, crv)) continue;
                        float r = 0.0f, g = 0.0f, b = 0.0f;
                        YuvToRgbFloat(yv, cbv, crv, r, g, b);
                        if (r > 244.0f || g > 244.0f || b > 244.0f) {
                            has_clip = true;
                        }
                        sr += r; sg += g; sb += b;
                        sy += yv; sy2 += static_cast<double>(yv * yv);
                        ++cnt;
                    }
                }
                if (has_clip || cnt < 20) continue;
                const double mr = sr / cnt, mg = sg / cnt, mb = sb / cnt;
                const double my = sy / cnt;
                const double var_y = std::max(0.0, sy2 / cnt - my * my);
                if (mg < 135.0 || mb < 120.0 || mr < 120.0 || var_y > 180.0) continue;
                const double rg = mr / mg;
                const double bg = mb / mg;
                if (rg < 0.72 || rg > 1.58 || bg < 0.78 || bg > 1.25) continue;

                const float dx = (static_cast<float>(px) / static_cast<float>(w) - kCx) * 2.0f;
                const float dy = (static_cast<float>(py) / static_cast<float>(h) - kCy) * 2.0f * aspect;
                const double r2 = static_cast<double>(dx * dx + dy * dy);
                const double u = r2 / (1.0 + 0.45 * r2);
                samples.push_back(Obs{u, rg, bg});
            }
        }
    }

    if (valid_frames == 0 || samples.size() < 20U) {
        if (out_detail) *out_detail = "Too few unclipped white wall patches for radial LSC fit; use white-wall /lsc?cal=1";
        return CAM_RESULT_E_INVALID_PARAM;
    }

    double su = 0.0, su2 = 0.0, srg = 0.0, surg = 0.0, sbg = 0.0, subg = 0.0;
    const double n = static_cast<double>(samples.size());
    for (const auto& s : samples) {
        su += s.u;
        su2 += s.u * s.u;
        srg += s.rg;
        surg += s.u * s.rg;
        sbg += s.bg;
        subg += s.u * s.bg;
    }
    const double denom = n * su2 - su * su;
    if (std::fabs(denom) < 1e-6) {
        if (out_detail) *out_detail = "Insufficient radial span of white patches; use white-wall /lsc?cal=1";
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const float b_r = ClampF(static_cast<float>((n * surg - su * srg) / denom), -0.2f, 1.35f);
    const float a_r = ClampF(static_cast<float>((srg - b_r * su) / n), 0.70f, 1.25f);
    const float b_b = ClampF(static_cast<float>((n * subg - su * sbg) / denom), -0.2f, 0.55f);
    const float a_b = ClampF(static_cast<float>((sbg - b_b * su) / n), 0.75f, 1.20f);

    auto next_lut = std::make_shared<LutData>();
    next_lut->version = AllocateLutVersion();
    next_lut->valid = true;
    float min_gr = 10.0f, max_gr = 0.0f, min_gb = 10.0f, max_gb = 0.0f;
    float max_edge_rg = 0.0f;
    const float aspect = 9.0f / 16.0f;

    for (int gy = 0; gy < kGridH; ++gy) {
        const float ny = (static_cast<float>(gy) + 0.5f) / static_cast<float>(kGridH);
        const float dy = (ny - kCy) * 2.0f * aspect;
        for (int gx = 0; gx < kGridW; ++gx) {
            const float nx = (static_cast<float>(gx) + 0.5f) / static_cast<float>(kGridW);
            const float dx = (nx - kCx) * 2.0f;
            const float r2 = dx * dx + dy * dy;
            const float u = r2 / (1.0f + 0.45f * r2);
            const float pred_rg = std::max(0.45f, a_r + b_r * u);
            const float pred_bg = std::max(0.55f, a_b + b_b * u);
            const float gr = ClampF(1.0f / pred_rg, 0.58f, 1.30f);
            const float gb = ClampF(1.0f / pred_bg, 0.78f, 1.25f);
            const size_t idx = static_cast<size_t>(gy * kGridW + gx);
            next_lut->gain_r[idx] = gr;
            next_lut->gain_b[idx] = gb;
            min_gr = std::min(min_gr, gr);
            max_gr = std::max(max_gr, gr);
            min_gb = std::min(min_gb, gb);
            max_gb = std::max(max_gb, gb);
            if (gx == 0 || gx == kGridW - 1 || gy == 0 || gy == kGridH - 1) {
                max_edge_rg = std::max(max_edge_rg, pred_rg);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mtx_);
        next_lut->black_floor = black_floor_;
        next_lut->sat_gain = sat_gain_;
        BuildDerivedTables(*next_lut);
        active_lut_ = next_lut;
        center_rg_ = a_r;
        center_bg_ = a_b;
        edge_rg_before_ = max_edge_rg;
        min_gain_r_ = min_gr;
        max_gain_r_ = max_gr;
        min_gain_b_ = min_gb;
        max_gain_b_ = max_gb;
    }
    calibrated_.store(true, std::memory_order_relaxed);
    enabled_.store(true, std::memory_order_relaxed);

    CamResult save_res = SaveToFile();
    char summary[256];
    std::snprintf(summary, sizeof(summary),
                  "Radial scene fit (%zu patches): R/G=%.3f+%.3f*u B/G=%.3f+%.3f*u -> gainR=[%.3f..%.3f] gainB=[%.3f..%.3f] (%s)",
                  samples.size(), a_r, b_r, a_b, b_b, min_gr, max_gr, min_gb, max_gb,
                  CAM_SUCCEEDED(save_res) ? "saved" : "save-failed");
    if (out_detail) *out_detail = summary;
    UMD_LOG(UMD_LOG_LSC, "%s", summary);
    return CAM_SUCCEEDED(save_res) ? CAM_RESULT_SUCCESS : CAM_RESULT_E_DEGRADED;
}

CamResult ColorShadingCorrector::SaveToFile(const std::string& path) const {
    std::string target = path;
    std::shared_ptr<const LutData> snap;
    float c_rg = 1.0f, c_bg = 1.0f, e_rg = 1.0f, bf = 6.0f, sg = 1.12f;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (target.empty()) target = lut_path_;
        if (target.empty()) return CAM_RESULT_E_INVALID_PARAM;
        if (!active_lut_ || !active_lut_->valid) return CAM_RESULT_E_NOT_READY;
        snap = active_lut_;
        c_rg = center_rg_;
        c_bg = center_bg_;
        e_rg = edge_rg_before_;
        bf = black_floor_;
        sg = sat_gain_;
    }

    std::error_code ec;
    const auto parent = std::filesystem::path(target).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }

    std::ofstream ofs(target);
    if (!ofs.is_open()) {
        return CAM_RESULT_E_IO;
    }
    ofs << "# CAM1 Flat-Field Inverse LSC LUT (gain_R gain_B per cell, 32x18, BT.601 studio-range)\n";
    ofs << "version=2\n";
    ofs << "grid_w=" << kGridW << "\n";
    ofs << "grid_h=" << kGridH << "\n";
    ofs << "center_rg=" << c_rg << "\n";
    ofs << "center_bg=" << c_bg << "\n";
    ofs << "edge_rg_before=" << e_rg << "\n";
    ofs << "black_floor=" << bf << "\n";
    ofs << "sat_gain=" << sg << "\n";
    for (int gy = 0; gy < kGridH; ++gy) {
        for (int gx = 0; gx < kGridW; ++gx) {
            const size_t idx = static_cast<size_t>(gy * kGridW + gx);
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.5f,%.5f", snap->gain_r[idx], snap->gain_b[idx]);
            if (gx > 0) ofs << ' ';
            ofs << buf;
        }
        ofs << '\n';
    }
    return ofs.good() ? CAM_RESULT_SUCCESS : CAM_RESULT_E_IO;
}

CamResult ColorShadingCorrector::SetLutPathAndReload(const std::string& path) {
    if (path.empty()) return CAM_RESULT_E_INVALID_PARAM;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        changed = (path != lut_path_);
        lut_path_ = path;
    }
    if (!changed && calibrated_.load(std::memory_order_relaxed)) {
        return CAM_RESULT_SUCCESS;
    }
    CamResult res = LoadFromFile(path);
    if (res == CAM_RESULT_SCENE_NOT_MATCHED) {
        // New lens profile has no calibrated LUT yet: clear stale LUT so another lens's
        // gains are never misapplied onto the newly installed lens!
        {
            std::lock_guard<std::mutex> lock(mtx_);
            active_lut_.reset();
            center_rg_ = 1.0f;
            center_bg_ = 1.0f;
            edge_rg_before_ = 1.0f;
            min_gain_r_ = 1.0f;
            max_gain_r_ = 1.0f;
            min_gain_b_ = 1.0f;
            max_gain_b_ = 1.0f;
        }
        {
            std::lock_guard<std::mutex> glock(gain_cache_mtx_);
            expanded_gain_cache_.reset();
        }
        calibrated_.store(false, std::memory_order_relaxed);
        UMD_LOG(UMD_LOG_LSC,
                "CAM1 LSC LUT not found at %s (pass-through until /lsc?cal=1 or /lsc?auto=1)",
                path.c_str());
    }
    return res;
}

CamResult ColorShadingCorrector::LoadFromFile(const std::string& path) {
    std::string target = path;
    if (target.empty()) {
        std::lock_guard<std::mutex> lock(mtx_);
        target = lut_path_;
    }
    if (target.empty()) return CAM_RESULT_E_INVALID_PARAM;

    std::ifstream ifs(target);
    if (!ifs.is_open()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    auto loaded = std::make_shared<LutData>();
    loaded->version = AllocateLutVersion();
    loaded->valid = true;
    float c_rg = 1.0f, c_bg = 1.0f, e_rg = 1.0f, bf = 6.0f, sg = 1.12f;
    int file_version = 1;
    int gw = 0, gh = 0;
    int row = 0;
    std::string line;

    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line.rfind("grid_w=", 0) == 0) {
            gw = std::atoi(line.c_str() + 7);
        } else if (line.rfind("grid_h=", 0) == 0) {
            gh = std::atoi(line.c_str() + 7);
        } else if (line.rfind("center_rg=", 0) == 0) {
            c_rg = std::strtof(line.c_str() + 10, nullptr);
        } else if (line.rfind("center_bg=", 0) == 0) {
            c_bg = std::strtof(line.c_str() + 10, nullptr);
        } else if (line.rfind("edge_rg_before=", 0) == 0) {
            e_rg = std::strtof(line.c_str() + 15, nullptr);
        } else if (line.rfind("black_floor=", 0) == 0) {
            bf = ClampF(std::strtof(line.c_str() + 12, nullptr), 0.0f, 35.0f);
        } else if (line.rfind("sat_gain=", 0) == 0) {
            sg = ClampF(std::strtof(line.c_str() + 9, nullptr), 0.50f, 1.80f);
        } else if (line.rfind("version=", 0) == 0) {
            file_version = std::atoi(line.c_str() + 8);
            continue;
        } else if (row < kGridH) {
            std::istringstream iss(line);
            std::string tok;
            int col = 0;
            while (iss >> tok && col < kGridW) {
                const size_t comma = tok.find(',');
                if (comma == std::string::npos) return CAM_RESULT_E_INVALID_PARAM;
                float gr = ClampF(std::strtof(tok.substr(0, comma).c_str(), nullptr), kMinGain, kMaxGain);
                float gb = ClampF(std::strtof(tok.substr(comma + 1).c_str(), nullptr), kMinGain, kMaxGain);
                if (file_version < 2) {
                    ConvertFullRangeGainToStudioRange(gr, gb, gr, gb);
                }
                loaded->gain_r[row * kGridW + col] = gr;
                loaded->gain_b[row * kGridW + col] = gb;
                ++col;
            }
            if (col != kGridW) return CAM_RESULT_E_INVALID_PARAM;
            ++row;
        }
    }

    if (gw != kGridW || gh != kGridH || row != kGridH) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    float min_gr = 10.0f, max_gr = 0.0f, min_gb = 10.0f, max_gb = 0.0f;
    for (size_t i = 0; i < kGridSize; ++i) {
        min_gr = std::min(min_gr, loaded->gain_r[i]);
        max_gr = std::max(max_gr, loaded->gain_r[i]);
        min_gb = std::min(min_gb, loaded->gain_b[i]);
        max_gb = std::max(max_gb, loaded->gain_b[i]);
    }

    loaded->black_floor = bf;
    loaded->sat_gain = sg;
    BuildDerivedTables(*loaded);

    {
        std::lock_guard<std::mutex> lock(mtx_);
        active_lut_ = loaded;
        center_rg_ = c_rg;
        center_bg_ = c_bg;
        edge_rg_before_ = e_rg;
        min_gain_r_ = min_gr;
        max_gain_r_ = max_gr;
        min_gain_b_ = min_gb;
        max_gain_b_ = max_gb;
        black_floor_ = bf;
        sat_gain_ = sg;
    }
    calibrated_.store(true, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_LSC, "Loaded CAM1 inverse LSC LUT from %s (gainR=[%.3f..%.3f] gainB=[%.3f..%.3f] bf=%.1f sat=%.2f)",
            target.c_str(), min_gr, max_gr, min_gb, max_gb, bf, sg);
    return CAM_RESULT_SUCCESS;
}

void ColorShadingCorrector::ReleaseExpandedCache() noexcept {
    std::lock_guard<std::mutex> lock(gain_cache_mtx_);
    expanded_gain_cache_.reset();
}

size_t ColorShadingCorrector::GetExpandedCacheBytes() const noexcept {
    std::lock_guard<std::mutex> lock(gain_cache_mtx_);
    if (!expanded_gain_cache_) return 0U;
    return (expanded_gain_cache_->gr_q8.capacity() + expanded_gain_cache_->gb_q8.capacity()) *
           sizeof(uint16_t);
}

CamResult ColorShadingCorrector::Reset() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        active_lut_.reset();
        center_rg_ = 1.0f;
        center_bg_ = 1.0f;
        edge_rg_before_ = 1.0f;
        min_gain_r_ = max_gain_r_ = 1.0f;
        min_gain_b_ = max_gain_b_ = 1.0f;
    }
    {
        std::lock_guard<std::mutex> glock(gain_cache_mtx_);
        expanded_gain_cache_.reset();
    }
    calibrated_.store(false, std::memory_order_relaxed);
    if (!lut_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(lut_path_, ec);
    }
    UMD_LOG(UMD_LOG_LSC, "CAM1 inverse LSC calibration reset");
    return CAM_RESULT_SUCCESS;
}

void ColorShadingCorrector::LookupGains(float nx, float ny,
                                        float& out_gain_r, float& out_gain_b) const {
    auto snap = AcquireActiveLut();
    if (!snap) {
        out_gain_r = 1.0f;
        out_gain_b = 1.0f;
        return;
    }
    uint32_t gr_q8 = 256U, gb_q8 = 256U;
    BilinearLookupQ8(snap->gain_r_q8, kGridW, kGridH, nx, ny, gr_q8);
    BilinearLookupQ8(snap->gain_b_q8, kGridW, kGridH, nx, ny, gb_q8);
    out_gain_r = static_cast<float>(gr_q8) * (1.0f / 256.0f);
    out_gain_b = static_cast<float>(gb_q8) * (1.0f / 256.0f);
}

void ColorShadingCorrector::CorrectYuvSampleFast(const LutData& lut, float nx, float ny,
                                                 int& yv, int& cbv, int& crv,
                                                 float lsc_strength) noexcept {
    uint32_t gr_q8 = 256U, gb_q8 = 256U;
    BilinearLookupQ8(lut.gain_r_q8, kGridW, kGridH, nx, ny, gr_q8);
    BilinearLookupQ8(lut.gain_b_q8, kGridW, kGridH, nx, ny, gb_q8);
    const uint16_t str_q8 = StrengthToQ8(lsc_strength);
    gr_q8 = BlendGainQ8(gr_q8, str_q8);
    gb_q8 = BlendGainQ8(gb_q8, str_q8);

    // Pure fixed-point Q8 BT.601 studio-range (16..235) — exact match to ApplyNv12ToCopy & OpenCV
    const int c_y = std::max(0, yv - 16);
    const int y_sc = 298 * c_y + 128;
    const int cb = cbv - 128;
    const int cr = crv - 128;
    const int r_in = ClampU8((y_sc + 409 * cr) >> 8);
    const int g_in = ClampU8((y_sc - 100 * cb - 208 * cr) >> 8);
    const int b_in = ClampU8((y_sc + 516 * cb) >> 8);

    int nr = static_cast<int>((static_cast<uint32_t>(r_in) * gr_q8 + 128U) >> 8);
    int nb = static_cast<int>((static_cast<uint32_t>(b_in) * gb_q8 + 128U) >> 8);
    if (r_in >= 232 && gr_q8 < 256U) {
        const int fl = std::min(r_in, g_in);
        const int g = nr + (((fl - nr) * lut.clip_t_q8_lut[r_in]) >> 8);
        if (g > nr) nr = g;
    }
    if (b_in >= 232 && gb_q8 < 256U) {
        const int fl = std::min(b_in, g_in);
        const int g = nb + (((fl - nb) * lut.clip_t_q8_lut[b_in]) >> 8);
        if (g > nb) nb = g;
    }
    int ng = g_in;
    nr = ClampU8(nr);
    nb = ClampU8(nb);

    // Match ApplyBgr / ApplyNv12ToCopy tone curve (dehaze + saturation) so 3A closed-loop
    // metering sees the exact rendered Y/Cb/Cr instead of drifting darker when blackFloor > 0!
    if (lut.do_dehaze) {
        nr = lut.dehaze_lut[nr];
        ng = lut.dehaze_lut[ng];
        nb = lut.dehaze_lut[nb];
    }
    if (lut.do_sat) {
        const int luma = (77 * nr + 150 * ng + 29 * nb) >> 8;
        const int extra_q8 = lut.sat_extra_q8_lut[luma];
        if (extra_q8 != 0) {
            nr = ClampU8(nr + (((nr - luma) * extra_q8) >> 8));
            ng = ClampU8(ng + (((ng - luma) * extra_q8) >> 8));
            nb = ClampU8(nb + (((nb - luma) * extra_q8) >> 8));
        }
    }

    yv  = ClampU8(16 + ((66 * nr + 129 * ng + 25 * nb + 128) >> 8));
    cbv = ClampU8(128 + ((-38 * nr - 74 * ng + 112 * nb + 128) >> 8));
    crv = ClampU8(128 + ((112 * nr - 94 * ng - 18 * nb + 128) >> 8));
}

CamResult ColorShadingCorrector::ApplyBgr(uint8_t* bgr, int width, int height, int stride,
                                          float u0, float v0, float uw, float vh,
                                          float lsc_strength) const {
    auto snap = AcquireActiveLut();
    if (!snap) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!bgr || width <= 0 || height <= 0 || stride < width * 3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::ApplyBgr");
    const uint64_t t0 = SteadyNowUs();
    const uint16_t str_q8 = StrengthToQ8(lsc_strength);

    // Keep 2D expanded gain cache for static full-FOV or <=640x360 canvases (where cache hit
    // rate is ~100%); for larger zoomed ROIs (e.g. 1280x720 smooth zoom where u0/v0/uw/vh change
    // every frame), use L1-resident stack per-row gain expansion to avoid rebuilding 3.68MB/frame!
    const bool is_full_fov =
        (std::fabs(u0) <= 1e-5f && std::fabs(v0) <= 1e-5f &&
         std::fabs(uw - 1.0f) <= 1e-5f && std::fabs(vh - 1.0f) <= 1e-5f);
    const int64_t total_pixels = static_cast<int64_t>(width) * static_cast<int64_t>(height);
    const bool use_2d_cache =
        (str_q8 >= 256U) &&
        (total_pixels <= kMaxCachedGainPixels) &&
        (is_full_fov || total_pixels <= (640LL * 360LL));
    std::shared_ptr<const ExpandedGainMap> gain_map;
    if (use_2d_cache) {
        std::shared_ptr<ExpandedGainMap> recycled;
        {
            std::lock_guard<std::mutex> glock(gain_cache_mtx_);
            const auto& cur = expanded_gain_cache_;
            if (cur && cur->width == width && cur->height == height &&
                cur->lut_ver == snap->version && cur->strength_q8 == str_q8 &&
                std::fabs(cur->u0 - u0) <= 1e-5f && std::fabs(cur->v0 - v0) <= 1e-5f &&
                std::fabs(cur->uw - uw) <= 1e-5f && std::fabs(cur->vh - vh) <= 1e-5f) {
                gain_map = cur;
            } else if (cur && cur.use_count() == 1) {
                // Recycle already-faulted 2D gain buffers in-place on smooth-zoom ROI miss
                // -> ZERO mmap/munmap page faults & ZERO kswapd0 churn with 0 extra RSS!
                recycled = std::move(expanded_gain_cache_);
            }
        }
        if (gain_map) {
            gain_cache_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            gain_cache_misses_.fetch_add(1, std::memory_order_relaxed);
            auto built = recycled ? std::move(recycled) : std::make_shared<ExpandedGainMap>();
            built->width = width;
            built->height = height;
            built->u0 = u0;
            built->v0 = v0;
            built->uw = uw;
            built->vh = vh;
            built->lut_ver = snap->version;
            built->strength_q8 = str_q8;
            const size_t total_px = static_cast<size_t>(width) * static_cast<size_t>(height);
            built->gr_q8.resize(total_px);
            built->gb_q8.resize(total_px);

            uint8_t x0_stack[2048];
            uint8_t x1_stack[2048];
            uint16_t tx_stack[2048];
            std::vector<uint8_t> x0_heap;
            std::vector<uint8_t> x1_heap;
            std::vector<uint16_t> tx_heap;
            uint8_t* x0_p = x0_stack;
            uint8_t* x1_p = x1_stack;
            uint16_t* tx_p = tx_stack;
            if (width > 2048) {
                x0_heap.resize(static_cast<size_t>(width));
                x1_heap.resize(static_cast<size_t>(width));
                tx_heap.resize(static_cast<size_t>(width));
                x0_p = x0_heap.data();
                x1_p = x1_heap.data();
                tx_p = tx_heap.data();
            }
            const float inv_w = (width > 1) ? (uw / static_cast<float>(width - 1)) : 0.0f;
            for (int x = 0; x < width; ++x) {
                const float nx = ClampF(u0 + static_cast<float>(x) * inv_w, 0.0f, 1.0f);
                const float fx = ClampF(nx * static_cast<float>(kGridW) - 0.5f, 0.0f,
                                        static_cast<float>(kGridW - 1));
                const int x0 = static_cast<int>(fx);
                x0_p[x] = static_cast<uint8_t>(x0);
                x1_p[x] = static_cast<uint8_t>(std::min(kGridW - 1, x0 + 1));
                tx_p[x] = static_cast<uint16_t>(std::lround((fx - static_cast<float>(x0)) * 256.0f));
            }
            int row_gr[kGridW];
            int row_gb[kGridW];
            const float inv_h = (height > 1) ? (vh / static_cast<float>(height - 1)) : 0.0f;
            for (int y = 0; y < height; ++y) {
                const float ny = ClampF(v0 + static_cast<float>(y) * inv_h, 0.0f, 1.0f);
                const float fy = ClampF(ny * static_cast<float>(kGridH) - 0.5f, 0.0f,
                                        static_cast<float>(kGridH - 1));
                const int y0 = static_cast<int>(fy);
                const int y1 = std::min(kGridH - 1, y0 + 1);
                const int ty_q8 = static_cast<int>((fy - static_cast<float>(y0)) * 256.0f);
                const uint16_t* gr0 = snap->gain_r_q8 + y0 * kGridW;
                const uint16_t* gr1 = snap->gain_r_q8 + y1 * kGridW;
                const uint16_t* gb0 = snap->gain_b_q8 + y0 * kGridW;
                const uint16_t* gb1 = snap->gain_b_q8 + y1 * kGridW;
                for (int gx = 0; gx < kGridW; ++gx) {
                    row_gr[gx] = static_cast<int>(gr0[gx]) +
                                 (((static_cast<int>(gr1[gx]) - static_cast<int>(gr0[gx])) * ty_q8) >> 8);
                    row_gb[gx] = static_cast<int>(gb0[gx]) +
                                 (((static_cast<int>(gb1[gx]) - static_cast<int>(gb0[gx])) * ty_q8) >> 8);
                }
                uint16_t* __restrict__ dst_gr =
                    built->gr_q8.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
                uint16_t* __restrict__ dst_gb =
                    built->gb_q8.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
                for (int x = 0; x < width; ++x) {
                    const int i0 = x0_p[x];
                    const int i1 = x1_p[x];
                    const int tx = tx_p[x];
                    dst_gr[x] = static_cast<uint16_t>(row_gr[i0] + (((row_gr[i1] - row_gr[i0]) * tx) >> 8));
                    dst_gb[x] = static_cast<uint16_t>(row_gb[i0] + (((row_gb[i1] - row_gb[i0]) * tx) >> 8));
                }
            }
            {
                std::lock_guard<std::mutex> glock(gain_cache_mtx_);
                expanded_gain_cache_ = built;
            }
            gain_map = std::move(built);
        }
    }

    // Stack-allocated 2-row cached horizontal gain expansion (runs horizontal interpolation only
    // 18 times instead of 720 times -> 40x fewer horizontal ops, 100% L1-resident + NEON vertical blend!).
    uint8_t fb_x0_stack[2048];
    uint8_t fb_x1_stack[2048];
    uint16_t fb_tx_stack[2048];
    uint16_t fb_gr_stack[2048];
    uint16_t fb_gb_stack[2048];
    uint16_t h_gr0_stack[2048];
    uint16_t h_gr1_stack[2048];
    uint16_t h_gb0_stack[2048];
    uint16_t h_gb1_stack[2048];
    std::vector<uint8_t> fb_x0_heap, fb_x1_heap;
    std::vector<uint16_t> fb_tx_heap, fb_gr_heap, fb_gb_heap;
    std::vector<uint16_t> h_gr0_heap, h_gr1_heap, h_gb0_heap, h_gb1_heap;
    uint8_t* fb_x0_p = fb_x0_stack;
    uint8_t* fb_x1_p = fb_x1_stack;
    uint16_t* fb_tx_p = fb_tx_stack;
    uint16_t* fb_gr_p = fb_gr_stack;
    uint16_t* fb_gb_p = fb_gb_stack;
    uint16_t* h_gr0_p = h_gr0_stack;
    uint16_t* h_gr1_p = h_gr1_stack;
    uint16_t* h_gb0_p = h_gb0_stack;
    uint16_t* h_gb1_p = h_gb1_stack;
    if (!gain_map) {
        if (width > 2048) {
            fb_x0_heap.resize(static_cast<size_t>(width));
            fb_x1_heap.resize(static_cast<size_t>(width));
            fb_tx_heap.resize(static_cast<size_t>(width));
            fb_gr_heap.resize(static_cast<size_t>(width));
            fb_gb_heap.resize(static_cast<size_t>(width));
            h_gr0_heap.resize(static_cast<size_t>(width));
            h_gr1_heap.resize(static_cast<size_t>(width));
            h_gb0_heap.resize(static_cast<size_t>(width));
            h_gb1_heap.resize(static_cast<size_t>(width));
            fb_x0_p = fb_x0_heap.data();
            fb_x1_p = fb_x1_heap.data();
            fb_tx_p = fb_tx_heap.data();
            fb_gr_p = fb_gr_heap.data();
            fb_gb_p = fb_gb_heap.data();
            h_gr0_p = h_gr0_heap.data();
            h_gr1_p = h_gr1_heap.data();
            h_gb0_p = h_gb0_heap.data();
            h_gb1_p = h_gb1_heap.data();
        }
        const float inv_w = (width > 1) ? (uw / static_cast<float>(width - 1)) : 0.0f;
        for (int x = 0; x < width; ++x) {
            const float nx = ClampF(u0 + static_cast<float>(x) * inv_w, 0.0f, 1.0f);
            const float fx = ClampF(nx * static_cast<float>(kGridW) - 0.5f, 0.0f,
                                    static_cast<float>(kGridW - 1));
            const int x0 = static_cast<int>(fx);
            fb_x0_p[x] = static_cast<uint8_t>(x0);
            fb_x1_p[x] = static_cast<uint8_t>(std::min(kGridW - 1, x0 + 1));
            fb_tx_p[x] = static_cast<uint16_t>(std::lround((fx - static_cast<float>(x0)) * 256.0f));
        }
    }

    const uint8_t* __restrict__ dehaze_lut = snap->dehaze_lut;
    const int16_t* __restrict__ sat_lut = snap->sat_extra_q8_lut;
    const uint16_t* __restrict__ clip_lut = snap->clip_t_q8_lut;
    const bool do_dehaze = snap->do_dehaze;
    const bool do_sat = snap->do_sat;

    int cached_gy0 = -1;
    int cached_gy1 = -1;
    auto expand_grid_row = [&](int gy, uint16_t* dst_r, uint16_t* dst_b) {
        const uint16_t* gr_src = snap->gain_r_q8 + gy * kGridW;
        const uint16_t* gb_src = snap->gain_b_q8 + gy * kGridW;
        uint16_t gr_eff[kGridW];
        uint16_t gb_eff[kGridW];
        if (str_q8 < 256U) {
            for (int gx = 0; gx < kGridW; ++gx) {
                gr_eff[gx] = static_cast<uint16_t>(BlendGainQ8(gr_src[gx], str_q8));
                gb_eff[gx] = static_cast<uint16_t>(BlendGainQ8(gb_src[gx], str_q8));
            }
            gr_src = gr_eff;
            gb_src = gb_eff;
        }
        for (int x = 0; x < width; ++x) {
            const int i0 = fb_x0_p[x];
            const int i1 = fb_x1_p[x];
            const int tx = fb_tx_p[x];
            dst_r[x] = static_cast<uint16_t>(static_cast<int>(gr_src[i0]) +
                                             (((static_cast<int>(gr_src[i1]) - static_cast<int>(gr_src[i0])) * tx) >> 8));
            dst_b[x] = static_cast<uint16_t>(static_cast<int>(gb_src[i0]) +
                                             (((static_cast<int>(gb_src[i1]) - static_cast<int>(gb_src[i0])) * tx) >> 8));
        }
    };
    const float inv_h = (height > 1) ? (vh / static_cast<float>(height - 1)) : 0.0f;

    for (int y = 0; y < height; ++y) {
        const uint16_t* __restrict__ gr_row_pix = nullptr;
        const uint16_t* __restrict__ gb_row_pix = nullptr;
        if (gain_map) {
            const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(width);
            gr_row_pix = gain_map->gr_q8.data() + row_off;
            gb_row_pix = gain_map->gb_q8.data() + row_off;
        } else {
            const float ny = ClampF(v0 + static_cast<float>(y) * inv_h, 0.0f, 1.0f);
            const float fy = ClampF(ny * static_cast<float>(kGridH) - 0.5f, 0.0f,
                                    static_cast<float>(kGridH - 1));
            const int y0 = static_cast<int>(fy);
            const int y1 = std::min(kGridH - 1, y0 + 1);
            const uint16_t ty_q8 = static_cast<uint16_t>((fy - static_cast<float>(y0)) * 256.0f);
            const uint16_t ity_q8 = static_cast<uint16_t>(256U - ty_q8);

            if (y0 != cached_gy0) {
                if (y0 == cached_gy1) {
                    std::memcpy(h_gr0_p, h_gr1_p, static_cast<size_t>(width) * sizeof(uint16_t));
                    std::memcpy(h_gb0_p, h_gb1_p, static_cast<size_t>(width) * sizeof(uint16_t));
                } else {
                    expand_grid_row(y0, h_gr0_p, h_gb0_p);
                }
                cached_gy0 = y0;
            }
            if (y1 != cached_gy1) {
                if (y1 == y0) {
                    std::memcpy(h_gr1_p, h_gr0_p, static_cast<size_t>(width) * sizeof(uint16_t));
                    std::memcpy(h_gb1_p, h_gb0_p, static_cast<size_t>(width) * sizeof(uint16_t));
                } else {
                    expand_grid_row(y1, h_gr1_p, h_gb1_p);
                }
                cached_gy1 = y1;
            }

            if (ty_q8 == 0U || y0 == y1) {
                gr_row_pix = h_gr0_p;
                gb_row_pix = h_gb0_p;
            } else {
                uint16_t* __restrict__ dst_gr = fb_gr_p;
                uint16_t* __restrict__ dst_gb = fb_gb_p;
                int x = 0;
#if defined(__aarch64__)
                const uint16x8_t v_w0 = vdupq_n_u16(ity_q8);
                const uint16x8_t v_w1 = vdupq_n_u16(ty_q8);
                for (; x + 8 <= width; x += 8) {
                    const uint16x8_t r0 = vld1q_u16(h_gr0_p + x);
                    const uint16x8_t r1 = vld1q_u16(h_gr1_p + x);
                    const uint32x4_t rlo = vmlal_u16(vmull_u16(vget_low_u16(r0), vget_low_u16(v_w0)),
                                                     vget_low_u16(r1), vget_low_u16(v_w1));
                    const uint32x4_t rhi = vmlal_u16(vmull_u16(vget_high_u16(r0), vget_high_u16(v_w0)),
                                                     vget_high_u16(r1), vget_high_u16(v_w1));
                    vst1q_u16(dst_gr + x, vcombine_u16(vshrn_n_u32(rlo, 8), vshrn_n_u32(rhi, 8)));

                    const uint16x8_t b0 = vld1q_u16(h_gb0_p + x);
                    const uint16x8_t b1 = vld1q_u16(h_gb1_p + x);
                    const uint32x4_t blo = vmlal_u16(vmull_u16(vget_low_u16(b0), vget_low_u16(v_w0)),
                                                     vget_low_u16(b1), vget_low_u16(v_w1));
                    const uint32x4_t bhi = vmlal_u16(vmull_u16(vget_high_u16(b0), vget_high_u16(v_w0)),
                                                     vget_high_u16(b1), vget_high_u16(v_w1));
                    vst1q_u16(dst_gb + x, vcombine_u16(vshrn_n_u32(blo, 8), vshrn_n_u32(bhi, 8)));
                }
#endif
                for (; x < width; ++x) {
                    dst_gr[x] = static_cast<uint16_t>((static_cast<uint32_t>(h_gr0_p[x]) * ity_q8 +
                                                       static_cast<uint32_t>(h_gr1_p[x]) * ty_q8) >> 8);
                    dst_gb[x] = static_cast<uint16_t>((static_cast<uint32_t>(h_gb0_p[x]) * ity_q8 +
                                                       static_cast<uint32_t>(h_gb1_p[x]) * ty_q8) >> 8);
                }
                gr_row_pix = dst_gr;
                gb_row_pix = dst_gb;
            }
        }

        uint8_t* __restrict__ p = bgr + static_cast<size_t>(y) * static_cast<size_t>(stride);
        int x = 0;

#if defined(__ARM_NEON) || defined(__aarch64__)
        {
            const uint16x8_t v_255_16 = vdupq_n_u16(255);
            const uint16x8_t v_256_16 = vdupq_n_u16(256);
            const uint8x8_t v_232_8 = vdup_n_u8(232);
            const uint8x8_t v_22_8 = vdup_n_u8(22);
            const uint8x16_t v_bf_16 = vdupq_n_u8(static_cast<uint8_t>(std::max(0, std::min(35, static_cast<int>(std::lround(snap->black_floor))))));
            const uint16x8_t v_dscale_q7 = vdupq_n_u16(
                do_dehaze ? static_cast<uint16_t>(std::lround(128.0f * 255.0f / (255.0f - snap->black_floor))) : 128U);
            const int16x8_t v_sat_extra_q8 = vdupq_n_s16(
                static_cast<int16_t>(std::lround((snap->sat_gain - 1.0f) * 256.0f)));
            const uint8x8_t v_52_8 = vdup_n_u8(52);
            const uint8x8_t v_77_8 = vdup_n_u8(77);
            const uint8x8_t v_150_8 = vdup_n_u8(150);
            const uint8x8_t v_29_8 = vdup_n_u8(29);
            const uint8x8_t v_116_8 = vdup_n_u8(116);
            const uint8x8_t v_146_8 = vdup_n_u8(146);

            auto dehaze16 = [&](uint8x16_t v16) -> uint8x16_t {
                const uint8x16_t low_m = vcleq_u8(v16, v_bf_16);
                const uint8x16_t toe = vshrq_n_u8(v16, 2);
                const uint8x16_t sub = vqsubq_u8(v16, v_bf_16);
                const uint16x8_t lo = vmulq_u16(vmovl_u8(vget_low_u8(sub)), v_dscale_q7);
                const uint16x8_t hi = vmulq_u16(vmovl_u8(vget_high_u8(sub)), v_dscale_q7);
                const uint8x16_t hi16 = vcombine_u8(vqrshrn_n_u16(lo, 7), vqrshrn_n_u16(hi, 7));
                return vbslq_u8(low_m, toe, hi16);
            };

            auto scale_guard8 = [&](uint8x8_t in8, uint8x8_t g8, uint16x8_t g_q8, bool any_clip) -> uint8x8_t {
                const uint16x8_t in16 = vmovl_u8(in8);
                // Convert Q8 [0..512] -> Q7 [0..256]: max 255*256=65280 fits 100% in uint16x8_t!
                const uint16x8_t g_q7 = vrshrq_n_u16(g_q8, 1);
                uint16x8_t sc16 = vminq_u16(v_255_16, vrshrq_n_u16(vmulq_u16(in16, g_q7), 7));
                if (__builtin_expect(any_clip, 0)) {
                    const uint8x8_t exc = vmin_u8(v_22_8, vqsub_u8(in8, v_232_8));
                    const uint16x8_t t_q8 = vshrq_n_u16(vmull_u8(exc, v_116_8), 3);
                    const uint16x8_t fl = vminq_u16(in16, vmovl_u8(g8));
                    const uint16x8_t diff = vqsubq_u16(fl, sc16);
                    const uint16x8_t add = vshrq_n_u16(vmulq_u16(diff, vminq_u16(v_256_16, t_q8)), 8);
                    const uint16x8_t mask = vcltq_u16(g_q8, v_256_16);
                    sc16 = vaddq_u16(sc16, vandq_u16(add, mask));
                }
                return vqmovn_u16(sc16);
            };

            for (; x + 16 <= width; x += 16) {
                uint8x16x3_t px = vld3q_u8(p);
                const uint8x16_t b_in16 = px.val[0];
                const uint8x16_t g_in16 = px.val[1];
                const uint8x16_t r_in16 = px.val[2];

                const uint16x8_t gr_lo = vld1q_u16(gr_row_pix + x);
                const uint16x8_t gr_hi = vld1q_u16(gr_row_pix + x + 8);
                const uint16x8_t gb_lo = vld1q_u16(gb_row_pix + x);
                const uint16x8_t gb_hi = vld1q_u16(gb_row_pix + x + 8);

#if defined(__aarch64__)
                const bool any_clip_r = (vmaxvq_u8(r_in16) >= 232U);
                const bool any_clip_b = (vmaxvq_u8(b_in16) >= 232U);
#else
                const bool any_clip_r = true;
                const bool any_clip_b = true;
#endif
                uint8x16_t nr16 = vcombine_u8(
                    scale_guard8(vget_low_u8(r_in16), vget_low_u8(g_in16), gr_lo, any_clip_r),
                    scale_guard8(vget_high_u8(r_in16), vget_high_u8(g_in16), gr_hi, any_clip_r));
                uint8x16_t ng16 = g_in16;
                uint8x16_t nb16 = vcombine_u8(
                    scale_guard8(vget_low_u8(b_in16), vget_low_u8(g_in16), gb_lo, any_clip_b),
                    scale_guard8(vget_high_u8(b_in16), vget_high_u8(g_in16), gb_hi, any_clip_b));

                if (do_dehaze) {
                    nr16 = dehaze16(nr16);
                    ng16 = dehaze16(ng16);
                    nb16 = dehaze16(nb16);
                }

                if (do_sat) {
                    auto sat_half = [&](uint8x8_t& r8, uint8x8_t& g8, uint8x8_t& b8) {
                        const uint16x8_t luma16 = vshrq_n_u16(
                            vmlal_u8(vmlal_u8(vmull_u8(r8, v_77_8), g8, v_150_8), b8, v_29_8), 8);
                        const uint8x8_t luma8 = vmovn_u16(luma16);
                        const uint8x8_t w_raw = vqsub_u8(luma8, v_52_8);
                        const uint16x8_t w_q8 = vminq_u16(v_256_16, vshrq_n_u16(vmull_u8(w_raw, v_146_8), 5));
                        const int16x8_t extra_q8 = vshrq_n_s16(vmulq_s16(v_sat_extra_q8, vreinterpretq_s16_u16(w_q8)), 8);
                        const int16x8_t luma_s16 = vreinterpretq_s16_u16(luma16);
                        auto sat_ch = [&](uint8x8_t v8) -> uint8x8_t {
                            const int16x8_t v_s16 = vreinterpretq_s16_u16(vmovl_u8(v8));
                            const int16x8_t delta = vshrq_n_s16(vmulq_s16(vsubq_s16(v_s16, luma_s16), extra_q8), 8);
                            return vqmovun_s16(vaddq_s16(v_s16, delta));
                        };
                        r8 = sat_ch(r8);
                        g8 = sat_ch(g8);
                        b8 = sat_ch(b8);
                    };
                    uint8x8_t r_lo = vget_low_u8(nr16), g_lo = vget_low_u8(ng16), b_lo = vget_low_u8(nb16);
                    uint8x8_t r_hi = vget_high_u8(nr16), g_hi = vget_high_u8(ng16), b_hi = vget_high_u8(nb16);
                    sat_half(r_lo, g_lo, b_lo);
                    sat_half(r_hi, g_hi, b_hi);
                    nr16 = vcombine_u8(r_lo, r_hi);
                    ng16 = vcombine_u8(g_lo, g_hi);
                    nb16 = vcombine_u8(b_lo, b_hi);
                }

                px.val[0] = nb16;
                px.val[1] = ng16;
                px.val[2] = nr16;
                vst3q_u8(p, px);
                p += 48;
            }
        }
#endif

        for (; x < width; ++x) {
            const int b_in = p[0];
            const int g_in = p[1];
            const int r_in = p[2];
            const uint32_t gr_q8 = gr_row_pix[x];
            const uint32_t gb_q8 = gb_row_pix[x];

            int nb = static_cast<int>((static_cast<uint32_t>(b_in) * gb_q8 + 128U) >> 8);
            int nr = static_cast<int>((static_cast<uint32_t>(r_in) * gr_q8 + 128U) >> 8);
            int ng = g_in;

            // Fast-path skip: 98% of pixels have both r_in < 232 and b_in < 232
            if (__builtin_expect((r_in | b_in) >= 232, 0)) {
                if (r_in >= 232 && gr_q8 < 256U) {
                    const int fl = (r_in < g_in) ? r_in : g_in;
                    const int guarded = nr + (((fl - nr) * clip_lut[r_in]) >> 8);
                    if (guarded > nr) nr = guarded;
                }
                if (b_in >= 232 && gb_q8 < 256U) {
                    const int fl = (b_in < g_in) ? b_in : g_in;
                    const int guarded = nb + (((fl - nb) * clip_lut[b_in]) >> 8);
                    if (guarded > nb) nb = guarded;
                }
            }

            if (nr > 255) nr = 255;
            if (nb > 255) nb = 255;

            if (do_dehaze) {
                nr = dehaze_lut[nr];
                ng = dehaze_lut[ng];
                nb = dehaze_lut[nb];
            }

            if (do_sat) {
                const int luma = (77 * nr + 150 * ng + 29 * nb) >> 8;
                const int extra_q8 = sat_lut[luma];
                if (extra_q8 != 0) {
                    nr = ClampU8(nr + (((nr - luma) * extra_q8) >> 8));
                    ng = ClampU8(ng + (((ng - luma) * extra_q8) >> 8));
                    nb = ClampU8(nb + (((nb - luma) * extra_q8) >> 8));
                }
            }

            p[0] = static_cast<uint8_t>(nb);
            p[1] = static_cast<uint8_t>(ng);
            p[2] = static_cast<uint8_t>(nr);
            p += 3;
        }
    }

    const uint64_t exec_us = SteadyNowUs() - t0;
    last_exec_us_.store(exec_us, std::memory_order_relaxed);
    CAM_TRACE_COUNTER(TRACE_MASK_LSC, "LSC_ApplyBgr_us", static_cast<int64_t>(exec_us));
    UMD_LOG_VERBOSE(UMD_LOG_LSC, "ApplyBgr %dx%d exec=%lluus (dehaze=%d sat=%d)",
                    width, height, static_cast<unsigned long long>(exec_us),
                    do_dehaze ? 1 : 0, do_sat ? 1 : 0);
    return CAM_RESULT_SUCCESS;
}

CamResult ColorShadingCorrector::ApplyNv12PlanesInPlace(uint8_t* y_data, int y_stride,
                                                        uint8_t* uv_data, int uv_stride,
                                                        int width, int height,
                                                        bool is_nv21,
                                                        float u0, float v0,
                                                        float uw, float vh,
                                                        bool apply_chroma_smooth,
                                                        float lsc_strength) const {
    return ApplyNv12PlanesInternal(y_data, y_stride, uv_data, uv_stride,
                                   y_data, y_stride, uv_data, uv_stride,
                                   width, height, is_nv21, u0, v0, uw, vh,
                                   apply_chroma_smooth, lsc_strength);
}

CamResult ColorShadingCorrector::ApplyNv12PlanesInternal(const uint8_t* src_y, int src_y_stride,
                                                         const uint8_t* src_uv, int src_uv_stride,
                                                         uint8_t* dst_y, int dst_y_stride,
                                                         uint8_t* dst_uv, int dst_uv_stride,
                                                         int width, int height,
                                                         bool is_nv21,
                                                         float u0, float v0,
                                                         float uw, float vh,
                                                         bool apply_chroma_smooth,
                                                         float lsc_strength) const {
    auto snap = AcquireActiveLut();
    if (!snap) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!src_y || !src_uv || !dst_y || !dst_uv || width < 2 || height < 2 ||
        (width & 1) != 0 || (height & 1) != 0 ||
        src_y_stride < width || src_uv_stride < width ||
        dst_y_stride < width || dst_uv_stride < width) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::ApplyNv12InPlace");
    const uint64_t t0 = SteadyNowUs();
    const uint16_t str_q8 = StrengthToQ8(lsc_strength);
    const int hw = width / 2;
    const int hh = height / 2;

    // 18-row cached horizontal gain expansion on hw (640 for 1280x720 -> 1.25KB/row, 100% L1-hot!)
    uint8_t x0_stack[2048];
    uint8_t x1_stack[2048];
    uint16_t tx_stack[2048];
    uint16_t h_gr0_stack[2048], h_gr1_stack[2048], h_gb0_stack[2048], h_gb1_stack[2048];
    uint16_t cur_gr_stack[2048], cur_gb_stack[2048];
    std::vector<uint8_t> x0_heap, x1_heap;
    std::vector<uint16_t> tx_heap, h_gr0_heap, h_gr1_heap, h_gb0_heap, h_gb1_heap, cur_gr_heap, cur_gb_heap;
    uint8_t* x0_arr = x0_stack;
    uint8_t* x1_arr = x1_stack;
    uint16_t* tx_arr = tx_stack;
    uint16_t* h_gr0 = h_gr0_stack;
    uint16_t* h_gr1 = h_gr1_stack;
    uint16_t* h_gb0 = h_gb0_stack;
    uint16_t* h_gb1 = h_gb1_stack;
    uint16_t* cur_gr = cur_gr_stack;
    uint16_t* cur_gb = cur_gb_stack;
    if (hw > 2048) {
        x0_heap.resize(static_cast<size_t>(hw));
        x1_heap.resize(static_cast<size_t>(hw));
        tx_heap.resize(static_cast<size_t>(hw));
        h_gr0_heap.resize(static_cast<size_t>(hw));
        h_gr1_heap.resize(static_cast<size_t>(hw));
        h_gb0_heap.resize(static_cast<size_t>(hw));
        h_gb1_heap.resize(static_cast<size_t>(hw));
        cur_gr_heap.resize(static_cast<size_t>(hw));
        cur_gb_heap.resize(static_cast<size_t>(hw));
        x0_arr = x0_heap.data();
        x1_arr = x1_heap.data();
        tx_arr = tx_heap.data();
        h_gr0 = h_gr0_heap.data();
        h_gr1 = h_gr1_heap.data();
        h_gb0 = h_gb0_heap.data();
        h_gb1 = h_gb1_heap.data();
        cur_gr = cur_gr_heap.data();
        cur_gb = cur_gb_heap.data();
    }
    const float inv_hw = (hw > 1) ? (uw / static_cast<float>(hw - 1)) : 0.0f;
    for (int hx = 0; hx < hw; ++hx) {
        const float nx = ClampF(u0 + static_cast<float>(hx) * inv_hw, 0.0f, 1.0f);
        const float fx = ClampF(nx * static_cast<float>(kGridW) - 0.5f, 0.0f,
                                static_cast<float>(kGridW - 1));
        const int x0 = static_cast<int>(fx);
        x0_arr[hx] = static_cast<uint8_t>(x0);
        x1_arr[hx] = static_cast<uint8_t>(std::min(kGridW - 1, x0 + 1));
        tx_arr[hx] = static_cast<uint16_t>(std::lround((fx - static_cast<float>(x0)) * 256.0f));
    }

    int cached_gy0 = -1, cached_gy1 = -1;
    auto expand_grid_row = [&](int gy, uint16_t* dst_r, uint16_t* dst_b) {
        const uint16_t* gr_src = snap->gain_r_q8 + gy * kGridW;
        const uint16_t* gb_src = snap->gain_b_q8 + gy * kGridW;
        uint16_t gr_eff[kGridW];
        uint16_t gb_eff[kGridW];
        if (str_q8 < 256U) {
            for (int gx = 0; gx < kGridW; ++gx) {
                gr_eff[gx] = static_cast<uint16_t>(BlendGainQ8(gr_src[gx], str_q8));
                gb_eff[gx] = static_cast<uint16_t>(BlendGainQ8(gb_src[gx], str_q8));
            }
            gr_src = gr_eff;
            gb_src = gb_eff;
        }
        for (int hx = 0; hx < hw; ++hx) {
            const int i0 = x0_arr[hx];
            const int i1 = x1_arr[hx];
            const int tx = tx_arr[hx];
            dst_r[hx] = static_cast<uint16_t>(static_cast<int>(gr_src[i0]) +
                                              (((static_cast<int>(gr_src[i1]) - static_cast<int>(gr_src[i0])) * tx) >> 8));
            dst_b[hx] = static_cast<uint16_t>(static_cast<int>(gb_src[i0]) +
                                              (((static_cast<int>(gb_src[i1]) - static_cast<int>(gb_src[i0])) * tx) >> 8));
        }
    };

    const uint8_t* __restrict__ dehaze_lut = snap->dehaze_lut;
    const int16_t* __restrict__ sat_lut = snap->sat_extra_q8_lut;
    const uint16_t* __restrict__ clip_lut = snap->clip_t_q8_lut;
    const bool do_dehaze = snap->do_dehaze;
    const bool do_sat = snap->do_sat;
    const float inv_hh = (hh > 1) ? (vh / static_cast<float>(hh - 1)) : 0.0f;

#if defined(__aarch64__)
    const int16x8_t v_126 = vdupq_n_s16(126);
    const int16x8_t v_128_s = vdupq_n_s16(128);
    const int16x8_t v_32 = vdupq_n_s16(32);
    const int16x8_t v_75 = vdupq_n_s16(75);
    const int16x8_t v_129 = vdupq_n_s16(129);
    const int16x8_t v_102 = vdupq_n_s16(102);
    const int16x8_t v_25 = vdupq_n_s16(25);
    const int16x8_t v_52 = vdupq_n_s16(52);
    const uint16x8_t v_255_16 = vdupq_n_u16(255);
    const uint16x8_t v_256_16 = vdupq_n_u16(256);
    const uint8x8_t v_232_8 = vdup_n_u8(232);
    const uint8x8_t v_22_8 = vdup_n_u8(22);
    const uint8x8_t v_116_8 = vdup_n_u8(116);
    const uint8x8_t v_bf_8 = vdup_n_u8(static_cast<uint8_t>(std::max(0, std::min(35, static_cast<int>(std::lround(snap->black_floor))))));
    const uint16x8_t v_dscale_q7 = vdupq_n_u16(
        do_dehaze ? static_cast<uint16_t>(std::lround(128.0f * 255.0f / (255.0f - snap->black_floor))) : 128U);
    const int16x8_t v_sat_extra_q8 = vdupq_n_s16(static_cast<int16_t>(std::lround((snap->sat_gain - 1.0f) * 256.0f)));
    const uint8x8_t v_52_u8 = vdup_n_u8(52);
    const uint8x8_t v_77_u8 = vdup_n_u8(77);
    const uint8x8_t v_150_u8 = vdup_n_u8(150);
    const uint8x8_t v_29_u8 = vdup_n_u8(29);
    const uint8x8_t v_146_u8 = vdup_n_u8(146);
    const uint16x8_t v_66_u = vdupq_n_u16(66);
    const uint16x8_t v_129_u = vdupq_n_u16(129);
    const uint16x8_t v_25_u = vdupq_n_u16(25);
    const uint16x8_t v_16_u = vdupq_n_u16(16);
    const int16x8_t v_38 = vdupq_n_s16(38);
    const int16x8_t v_74 = vdupq_n_s16(74);
    const int16x8_t v_112 = vdupq_n_s16(112);
    const int16x8_t v_94 = vdupq_n_s16(94);
    const int16x8_t v_18 = vdupq_n_s16(18);
#endif

    for (int hy = 0; hy < hh; ++hy) {
        const float ny = ClampF(v0 + static_cast<float>(hy) * inv_hh, 0.0f, 1.0f);
        const float fy = ClampF(ny * static_cast<float>(kGridH) - 0.5f, 0.0f,
                                static_cast<float>(kGridH - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(kGridH - 1, y0 + 1);
        const uint16_t ty_q8 = static_cast<uint16_t>((fy - static_cast<float>(y0)) * 256.0f);
        const uint16_t ity_q8 = static_cast<uint16_t>(256U - ty_q8);

        if (y0 != cached_gy0) {
            if (y0 == cached_gy1) {
                std::memcpy(h_gr0, h_gr1, static_cast<size_t>(hw) * sizeof(uint16_t));
                std::memcpy(h_gb0, h_gb1, static_cast<size_t>(hw) * sizeof(uint16_t));
            } else {
                expand_grid_row(y0, h_gr0, h_gb0);
            }
            cached_gy0 = y0;
        }
        if (y1 != cached_gy1) {
            if (y1 == y0) {
                std::memcpy(h_gr1, h_gr0, static_cast<size_t>(hw) * sizeof(uint16_t));
                std::memcpy(h_gb1, h_gb0, static_cast<size_t>(hw) * sizeof(uint16_t));
            } else {
                expand_grid_row(y1, h_gr1, h_gb1);
            }
            cached_gy1 = y1;
        }

        const uint16_t* __restrict__ gr_row = h_gr0;
        const uint16_t* __restrict__ gb_row = h_gb0;
        if (ty_q8 != 0U && y0 != y1) {
            int hx = 0;
#if defined(__aarch64__)
            const uint16x8_t v_w0 = vdupq_n_u16(ity_q8);
            const uint16x8_t v_w1 = vdupq_n_u16(ty_q8);
            for (; hx + 8 <= hw; hx += 8) {
                const uint16x8_t r0 = vld1q_u16(h_gr0 + hx);
                const uint16x8_t r1 = vld1q_u16(h_gr1 + hx);
                const uint32x4_t rlo = vmlal_u16(vmull_u16(vget_low_u16(r0), vget_low_u16(v_w0)),
                                                 vget_low_u16(r1), vget_low_u16(v_w1));
                const uint32x4_t rhi = vmlal_u16(vmull_u16(vget_high_u16(r0), vget_high_u16(v_w0)),
                                                 vget_high_u16(r1), vget_high_u16(v_w1));
                vst1q_u16(cur_gr + hx, vcombine_u16(vshrn_n_u32(rlo, 8), vshrn_n_u32(rhi, 8)));

                const uint16x8_t b0 = vld1q_u16(h_gb0 + hx);
                const uint16x8_t b1 = vld1q_u16(h_gb1 + hx);
                const uint32x4_t blo = vmlal_u16(vmull_u16(vget_low_u16(b0), vget_low_u16(v_w0)),
                                                 vget_low_u16(b1), vget_low_u16(v_w1));
                const uint32x4_t bhi = vmlal_u16(vmull_u16(vget_high_u16(b0), vget_high_u16(v_w0)),
                                                 vget_high_u16(b1), vget_high_u16(v_w1));
                vst1q_u16(cur_gb + hx, vcombine_u16(vshrn_n_u32(blo, 8), vshrn_n_u32(bhi, 8)));
            }
#endif
            for (; hx < hw; ++hx) {
                cur_gr[hx] = static_cast<uint16_t>((static_cast<uint32_t>(h_gr0[hx]) * ity_q8 +
                                                    static_cast<uint32_t>(h_gr1[hx]) * ty_q8) >> 8);
                cur_gb[hx] = static_cast<uint16_t>((static_cast<uint32_t>(h_gb0[hx]) * ity_q8 +
                                                    static_cast<uint32_t>(h_gb1[hx]) * ty_q8) >> 8);
            }
            gr_row = cur_gr;
            gb_row = cur_gb;
        }

        const uint8_t* sy0 = src_y + static_cast<size_t>(hy * 2) * static_cast<size_t>(src_y_stride);
        const uint8_t* sy1 = src_y + static_cast<size_t>(hy * 2 + 1) * static_cast<size_t>(src_y_stride);
        const uint8_t* suv = src_uv + static_cast<size_t>(hy) * static_cast<size_t>(src_uv_stride);
        uint8_t* dy0 = dst_y + static_cast<size_t>(hy * 2) * static_cast<size_t>(dst_y_stride);
        uint8_t* dy1 = dst_y + static_cast<size_t>(hy * 2 + 1) * static_cast<size_t>(dst_y_stride);
        uint8_t* duv = dst_uv + static_cast<size_t>(hy) * static_cast<size_t>(dst_uv_stride);
        int hx = 0;

#if defined(__aarch64__)
        for (; hx + 8 <= hw; hx += 8) {
            const int px = hx * 2;
            const uint8x16_t vy0 = vld1q_u8(sy0 + px);
            const uint8x16_t vy1 = vld1q_u8(sy1 + px);
            // 2x2 average Y for each of the 8 chroma blocks
            const uint8x16_t vy_v = vrhaddq_u8(vy0, vy1);
            const uint8x8x2_t vy_uzp = vuzp_u8(vget_low_u8(vy_v), vget_high_u8(vy_v));
            const uint8x8_t y_avg8 = vrhadd_u8(vy_uzp.val[0], vy_uzp.val[1]);

            const uint8x8x2_t uv_in = vld2_u8(suv + px);
            const uint8x8_t u8 = is_nv21 ? uv_in.val[1] : uv_in.val[0];
            const uint8x8_t v8 = is_nv21 ? uv_in.val[0] : uv_in.val[1];

            // BT.601 studio-range YUV -> RGB (exact Q6 int16x8_t, zero overflow!)
            const int16x8_t yc = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(y_avg8)), v_126);
            const int16x8_t yt = vaddq_s16(vsubq_s16(vmulq_s16(yc, v_75), vshrq_n_s16(yc, 1)), v_32);
            const int16x8_t cb_s = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(u8)), v_128_s);
            const int16x8_t cr_s = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(v8)), v_128_s);
            const uint8x8_t r_in8 = vqmovun_s16(vaddq_s16(vshrq_n_s16(vaddq_s16(yt, vmulq_s16(cr_s, v_102)), 6), v_128_s));
            const uint8x8_t g_in8 = vqmovun_s16(vaddq_s16(vshrq_n_s16(vsubq_s16(yt, vmlaq_s16(vmulq_s16(cb_s, v_25), cr_s, v_52)), 6), v_128_s));
            const uint8x8_t b_in8 = vqmovun_s16(vaddq_s16(vshrq_n_s16(vaddq_s16(yt, vmulq_s16(cb_s, v_129)), 6), v_128_s));

            const uint16x8_t gr_q8 = vld1q_u16(gr_row + hx);
            const uint16x8_t gb_q8 = vld1q_u16(gb_row + hx);
            const uint16x8_t r_in16 = vmovl_u8(r_in8);
            const uint16x8_t g_in16 = vmovl_u8(g_in8);
            const uint16x8_t b_in16 = vmovl_u8(b_in8);

            const uint16x8_t r_raw = vcombine_u16(
                vrshrn_n_u32(vmull_u16(vget_low_u16(r_in16), vget_low_u16(gr_q8)), 8),
                vrshrn_n_u32(vmull_u16(vget_high_u16(r_in16), vget_high_u16(gr_q8)), 8));
            const uint16x8_t b_raw = vcombine_u16(
                vrshrn_n_u32(vmull_u16(vget_low_u16(b_in16), vget_low_u16(gb_q8)), 8),
                vrshrn_n_u32(vmull_u16(vget_high_u16(b_in16), vget_high_u16(gb_q8)), 8));
            uint16x8_t r_sc = vminq_u16(v_255_16, r_raw);
            uint16x8_t b_sc = vminq_u16(v_255_16, b_raw);

            if (__builtin_expect(vmaxv_u8(vorr_u8(r_in8, b_in8)) >= 232U, 0)) {
                const uint8x8_t r_exc = vmin_u8(v_22_8, vqsub_u8(r_in8, v_232_8));
                const uint16x8_t r_t = vshrq_n_u16(vmull_u8(r_exc, v_116_8), 3);
                const uint16x8_t r_add = vshrq_n_u16(vmulq_u16(vqsubq_u16(vminq_u16(r_in16, g_in16), r_sc),
                                                               vminq_u16(v_256_16, r_t)), 8);
                r_sc = vaddq_u16(r_sc, vandq_u16(r_add, vcltq_u16(gr_q8, v_256_16)));

                const uint8x8_t b_exc = vmin_u8(v_22_8, vqsub_u8(b_in8, v_232_8));
                const uint16x8_t b_t = vshrq_n_u16(vmull_u8(b_exc, v_116_8), 3);
                const uint16x8_t b_add = vshrq_n_u16(vmulq_u16(vqsubq_u16(vminq_u16(b_in16, g_in16), b_sc),
                                                               vminq_u16(v_256_16, b_t)), 8);
                b_sc = vaddq_u16(b_sc, vandq_u16(b_add, vcltq_u16(gb_q8, v_256_16)));
            }

            uint8x8_t nr8 = vqmovn_u16(r_sc);
            uint8x8_t ng8 = g_in8;
            uint8x8_t nb8 = vqmovn_u16(b_sc);

            if (do_dehaze) {
                auto dh8 = [&](uint8x8_t v8_in) -> uint8x8_t {
                    const uint8x8_t low_m = vcle_u8(v8_in, v_bf_8);
                    const uint8x8_t toe = vshr_n_u8(v8_in, 2);
                    const uint16x8_t sub = vmovl_u8(vqsub_u8(v8_in, v_bf_8));
                    const uint8x8_t hi8 = vqrshrn_n_u16(vmulq_u16(sub, v_dscale_q7), 7);
                    return vbsl_u8(low_m, toe, hi8);
                };
                nr8 = dh8(nr8);
                ng8 = dh8(ng8);
                nb8 = dh8(nb8);
            }

            if (do_sat) {
                const uint16x8_t luma16 = vshrq_n_u16(
                    vmlal_u8(vmlal_u8(vmull_u8(nr8, v_77_u8), ng8, v_150_u8), nb8, v_29_u8), 8);
                const uint8x8_t w_raw = vqsub_u8(vmovn_u16(luma16), v_52_u8);
                const uint16x8_t w_q8 = vminq_u16(v_256_16, vshrq_n_u16(vmull_u8(w_raw, v_146_u8), 5));
                const int16x8_t extra_q8 = vshrq_n_s16(vmulq_s16(v_sat_extra_q8, vreinterpretq_s16_u16(w_q8)), 8);
                const int16x8_t luma_s16 = vreinterpretq_s16_u16(luma16);
                auto sat_ch = [&](uint8x8_t v8_in) -> uint8x8_t {
                    const int16x8_t v_s16 = vreinterpretq_s16_u16(vmovl_u8(v8_in));
                    const int16x8_t delta = vshrq_n_s16(vmulq_s16(vsubq_s16(v_s16, luma_s16), extra_q8), 8);
                    return vqmovun_s16(vaddq_s16(v_s16, delta));
                };
                nr8 = sat_ch(nr8);
                ng8 = sat_ch(ng8);
                nb8 = sat_ch(nb8);
            }

            const int16x8_t nr_s = vreinterpretq_s16_u16(vmovl_u8(nr8));
            const int16x8_t ng_s = vreinterpretq_s16_u16(vmovl_u8(ng8));
            const int16x8_t nb_s = vreinterpretq_s16_u16(vmovl_u8(nb8));

            // Inverse BT.601 studio-range RGB -> Y, Cb, Cr (unsigned uint16 for y_sum: max 56100 <= 65535!)
            const uint16x8_t y_sum = vmlaq_u16(
                vmlaq_u16(vmulq_u16(vmovl_u8(nr8), v_66_u), vmovl_u8(ng8), v_129_u),
                vmovl_u8(nb8), v_25_u);
            const uint16x8_t y_new = vaddq_u16(v_16_u, vrshrq_n_u16(y_sum, 8));
            const int16x8_t dy_s = vsubq_s16(vreinterpretq_s16_u16(y_new),
                                             vreinterpretq_s16_u16(vmovl_u8(y_avg8)));
            const int16x8_t dy_lo = vzip1q_s16(dy_s, dy_s);
            const int16x8_t dy_hi = vzip2q_s16(dy_s, dy_s);

            const uint8x8_t y0_lo = vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vy0))), dy_lo));
            const uint8x8_t y0_hi = vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vy0))), dy_hi));
            const uint8x8_t y1_lo = vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vy1))), dy_lo));
            const uint8x8_t y1_hi = vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vy1))), dy_hi));
            vst1q_u8(dy0 + px, vcombine_u8(y0_lo, y0_hi));
            vst1q_u8(dy1 + px, vcombine_u8(y1_lo, y1_hi));

            const int16x8_t cb_sum = vsubq_s16(vmulq_s16(nb_s, v_112),
                                               vmlaq_s16(vmulq_s16(nr_s, v_38), ng_s, v_74));
            const int16x8_t cr_sum = vsubq_s16(vmulq_s16(nr_s, v_112),
                                               vmlaq_s16(vmulq_s16(ng_s, v_94), nb_s, v_18));
            const uint8x8_t out_u = vqmovun_s16(vaddq_s16(v_128_s, vrshrq_n_s16(cb_sum, 8)));
            const uint8x8_t out_v = vqmovun_s16(vaddq_s16(v_128_s, vrshrq_n_s16(cr_sum, 8)));
            uint8x8x2_t uv_out;
            uv_out.val[0] = is_nv21 ? out_v : out_u;
            uv_out.val[1] = is_nv21 ? out_u : out_v;
            vst2_u8(duv + px, uv_out);
        }
#endif
        for (; hx < hw; ++hx) {
            const uint32_t gr_q8 = gr_row[hx];
            const uint32_t gb_q8 = gb_row[hx];
            const int px = hx * 2;
            const int cb = static_cast<int>(suv[is_nv21 ? (px + 1) : px]) - 128;
            const int cr = static_cast<int>(suv[is_nv21 ? px : (px + 1)]) - 128;
            const int y_avg = (static_cast<int>(sy0[px]) + static_cast<int>(sy0[px + 1]) +
                               static_cast<int>(sy1[px]) + static_cast<int>(sy1[px + 1]) + 2) >> 2;
            const int c_y = std::max(0, y_avg - 16);
            const int y_sc = 298 * c_y + 128;
            const int r_in = ClampU8((y_sc + 409 * cr) >> 8);
            const int g_in = ClampU8((y_sc - 100 * cb - 208 * cr) >> 8);
            const int b_in = ClampU8((y_sc + 516 * cb) >> 8);

            int nr = static_cast<int>((static_cast<uint32_t>(r_in) * gr_q8 + 128U) >> 8);
            int ng = g_in;
            int nb = static_cast<int>((static_cast<uint32_t>(b_in) * gb_q8 + 128U) >> 8);
            if (__builtin_expect((r_in | b_in) >= 232, 0)) {
                if (r_in >= 232 && gr_q8 < 256U) {
                    const int fl = (r_in < g_in) ? r_in : g_in;
                    const int guarded = nr + (((fl - nr) * clip_lut[r_in]) >> 8);
                    if (guarded > nr) nr = guarded;
                }
                if (b_in >= 232 && gb_q8 < 256U) {
                    const int fl = (b_in < g_in) ? b_in : g_in;
                    const int guarded = nb + (((fl - nb) * clip_lut[b_in]) >> 8);
                    if (guarded > nb) nb = guarded;
                }
            }
            if (nr > 255) nr = 255;
            if (nb > 255) nb = 255;
            if (do_dehaze) {
                nr = dehaze_lut[nr];
                ng = dehaze_lut[ng];
                nb = dehaze_lut[nb];
            }
            if (do_sat) {
                const int luma = (77 * nr + 150 * ng + 29 * nb) >> 8;
                const int extra_q8 = sat_lut[luma];
                if (extra_q8 != 0) {
                    nr = ClampU8(nr + (((nr - luma) * extra_q8) >> 8));
                    ng = ClampU8(ng + (((ng - luma) * extra_q8) >> 8));
                    nb = ClampU8(nb + (((nb - luma) * extra_q8) >> 8));
                }
            }
            const int y_new = 16 + ((66 * nr + 129 * ng + 25 * nb + 128) >> 8);
            const int dy = y_new - y_avg;
            dy0[px]     = static_cast<uint8_t>(ClampU8(static_cast<int>(sy0[px]) + dy));
            dy0[px + 1] = static_cast<uint8_t>(ClampU8(static_cast<int>(sy0[px + 1]) + dy));
            dy1[px]     = static_cast<uint8_t>(ClampU8(static_cast<int>(sy1[px]) + dy));
            dy1[px + 1] = static_cast<uint8_t>(ClampU8(static_cast<int>(sy1[px + 1]) + dy));
            const uint8_t u_out = static_cast<uint8_t>(ClampU8(128 + ((-38 * nr - 74 * ng + 112 * nb + 128) >> 8)));
            const uint8_t v_out = static_cast<uint8_t>(ClampU8(128 + ((112 * nr - 94 * ng - 18 * nb + 128) >> 8)));
            duv[is_nv21 ? (px + 1) : px] = u_out;
            duv[is_nv21 ? px : (px + 1)] = v_out;
        }
    }

    if (apply_chroma_smooth && chroma_smooth_.load(std::memory_order_relaxed) && hw >= 3 && hh >= 3) {
        thread_local std::vector<uint8_t> uv_h;
        uv_h.resize(static_cast<size_t>(width) * static_cast<size_t>(hh));
        for (int hy = 0; hy < hh; ++hy) {
            const uint8_t* src_r = dst_uv + static_cast<size_t>(hy) * static_cast<size_t>(dst_uv_stride);
            uint8_t* tmp_r = uv_h.data() + static_cast<size_t>(hy) * static_cast<size_t>(width);
            tmp_r[0] = src_r[0];
            tmp_r[1] = src_r[1];
            for (int hx = 1; hx < hw - 1; ++hx) {
                const int px = hx * 2;
                tmp_r[px]     = static_cast<uint8_t>((src_r[px - 2] + 2 * src_r[px] + src_r[px + 2] + 2) >> 2);
                tmp_r[px + 1] = static_cast<uint8_t>((src_r[px - 1] + 2 * src_r[px + 1] + src_r[px + 3] + 2) >> 2);
            }
            const int last = (hw - 1) * 2;
            tmp_r[last] = src_r[last];
            tmp_r[last + 1] = src_r[last + 1];
        }
        for (int hy = 1; hy < hh - 1; ++hy) {
            const uint8_t* r0 = uv_h.data() + static_cast<size_t>(hy - 1) * static_cast<size_t>(width);
            const uint8_t* r1 = uv_h.data() + static_cast<size_t>(hy) * static_cast<size_t>(width);
            const uint8_t* r2 = uv_h.data() + static_cast<size_t>(hy + 1) * static_cast<size_t>(width);
            uint8_t* out_r = dst_uv + static_cast<size_t>(hy) * static_cast<size_t>(dst_uv_stride);
            int px = 0;
#if defined(__aarch64__)
            for (; px + 16 <= width; px += 16) {
                vst1q_u8(out_r + px, vrhaddq_u8(vrhaddq_u8(vld1q_u8(r0 + px), vld1q_u8(r2 + px)), vld1q_u8(r1 + px)));
            }
#endif
            for (; px < width; ++px) {
                out_r[px] = static_cast<uint8_t>((r0[px] + 2 * r1[px] + r2[px] + 2) >> 2);
            }
        }
    }

    const uint64_t exec_us = SteadyNowUs() - t0;
    CAM_TRACE_COUNTER(TRACE_MASK_LSC, "LSC_ApplyNv12_us", static_cast<int64_t>(exec_us));
    return CAM_RESULT_SUCCESS;
}

CamResult ColorShadingCorrector::ApplyNv12ToCopy(const domain::FrameBuffer& src,
                                                 domain::FrameBuffer& dst) const {
    auto snap = AcquireActiveLut();
    if (!snap) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!src.HasValidPixels() || src.format != domain::PixelFormat::NV12) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::ApplyNv12Copy");
    const int w = src.width;
    const int h = src.height;
    const int ys = src.YStride();
    const int uvs = src.UvStride();
    const uint8_t* src_y = src.YPlane();
    const uint8_t* src_uv = src.UvPlane();
    if (!src_y || !src_uv) return CAM_RESULT_E_NOT_READY;

    // Preserve dst.data capacity across calls so 60fps VideoWriterLoop incurs ZERO mmap/munmap churn!
    dst.valid = true;
    dst.camera_id = src.camera_id;
    dst.seq = src.seq;
    dst.sof_ts_us = src.sof_ts_us;
    dst.eof_ts_us = src.eof_ts_us;
    dst.format = domain::PixelFormat::NV12;
    dst.width = w;
    dst.height = h;
    dst.stride = w;
    dst.uv_stride = w;
    dst.channels = 1;
    dst.dmabuf_fd = -1;
    dst.ext_y_ptr = nullptr;
    dst.ext_uv_ptr = nullptr;
    dst.ext_v_ptr = nullptr;
    dst.native_owner.reset();
    dst.meta = src.meta;

    const size_t y_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t uv_bytes = y_bytes / 2U;
    dst.data.resize(y_bytes + uv_bytes);
    uint8_t* dst_y = dst.data.data();
    uint8_t* dst_uv = dst.data.data() + y_bytes;

    // Single-pass fused read-src -> write-dst NEON LSC transform (eliminates redundant 1.38MB
    // memcpy read+write pass on every 60fps dual-raw recording frame, cutting DRAM BW in half!).
    const float lsc_strength = ComputeIspLscStrength(src.meta.isp_digital_gain);
    return ApplyNv12PlanesInternal(src_y, ys, src_uv, uvs, dst_y, w, dst_uv, w,
                                   w, h, false, 0.0f, 0.0f, 1.0f, 1.0f, true, lsc_strength);
}

CamResult ColorShadingCorrector::ApplyNv12ToBuffer(const domain::FrameBuffer& src,
                                                   uint8_t* dst_y,
                                                   uint8_t* dst_uv,
                                                   domain::FrameBuffer& dst_view) const {
    auto snap = AcquireActiveLut();
    if (!snap) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!src.HasValidPixels() || src.format != domain::PixelFormat::NV12 || !dst_y || !dst_uv) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::ApplyNv12Copy");
    const int w = src.width;
    const int h = src.height;
    const int ys = src.YStride();
    const int uvs = src.UvStride();
    const uint8_t* src_y = src.YPlane();
    const uint8_t* src_uv = src.UvPlane();
    if (!src_y || !src_uv) return CAM_RESULT_E_NOT_READY;

    dst_view.valid = true;
    dst_view.camera_id = src.camera_id;
    dst_view.seq = src.seq;
    dst_view.sof_ts_us = src.sof_ts_us;
    dst_view.eof_ts_us = src.eof_ts_us;
    dst_view.format = domain::PixelFormat::NV12;
    dst_view.width = w;
    dst_view.height = h;
    dst_view.stride = w;
    dst_view.uv_stride = w;
    dst_view.channels = 1;
    dst_view.dmabuf_fd = -1;
    dst_view.ext_y_ptr = dst_y;
    dst_view.ext_uv_ptr = dst_uv;
    dst_view.ext_v_ptr = nullptr;
    dst_view.native_owner.reset();
    dst_view.data.clear();
    dst_view.meta = src.meta;

    const float lsc_strength = ComputeIspLscStrength(src.meta.isp_digital_gain);
    return ApplyNv12PlanesInternal(src_y, ys, src_uv, uvs, dst_y, w, dst_uv, w,
                                   w, h, false, 0.0f, 0.0f, 1.0f, 1.0f, true, lsc_strength);
}

void ColorShadingCorrector::BuildShadowToeLut(uint8_t out_lut[256], float eff_strength) noexcept {
    const float s = ClampF(eff_strength, 0.0f, 1.0f);
    if (s <= 0.005f) {
        for (int v = 0; v < 256; ++v) out_lut[v] = static_cast<uint8_t>(v);
        return;
    }
    const float gamma = 1.0f + 1.05f * s;
    for (int v = 0; v < 128; ++v) {
        const float u = static_cast<float>(v) / 128.0f;
        const float mapped = 128.0f * std::pow(u, gamma);
        out_lut[v] = static_cast<uint8_t>(ClampU8(static_cast<int>(std::lround(mapped))));
    }
    for (int v = 128; v < 256; ++v) {
        out_lut[v] = static_cast<uint8_t>(v);
    }
}

void ColorShadingCorrector::ApplyShadowToeBgr(uint8_t* bgr, int width, int height, int stride,
                                              const uint8_t lut[256]) noexcept {
    if (!bgr || !lut || width <= 0 || height <= 0 || stride < width * 3) return;
    const int n_bytes = width * 3;
#if defined(__aarch64__)
    // Full 256-entry [0..255] AArch64 NEON table lookup via 4x64-byte TBL/TBX (resident in 16 regs,
    // zero heap allocation, bit-exact with scalar row[i] = lut[row[i]] across all 256 byte values).
    const uint8x16x4_t t0 = vld1q_u8_x4(lut + 0);
    const uint8x16x4_t t1 = vld1q_u8_x4(lut + 64);
    const uint8x16x4_t t2 = vld1q_u8_x4(lut + 128);
    const uint8x16x4_t t3 = vld1q_u8_x4(lut + 192);
    const uint8x16_t v64 = vdupq_n_u8(64);
    const int simd32_end = n_bytes & ~31;
    const int simd16_end = n_bytes & ~15;

    for (int y = 0; y < height; ++y) {
        uint8_t* __restrict__ row = bgr + static_cast<size_t>(y) * static_cast<size_t>(stride);
        int i = 0;
        for (; i < simd32_end; i += 32) {
            uint8x16_t idx0 = vld1q_u8(row + i);
            uint8x16_t idx1 = vld1q_u8(row + i + 16);

            uint8x16_t r0 = vqtbl4q_u8(t0, idx0);
            uint8x16_t r1 = vqtbl4q_u8(t0, idx1);

            idx0 = vsubq_u8(idx0, v64);
            idx1 = vsubq_u8(idx1, v64);
            r0 = vqtbx4q_u8(r0, t1, idx0);
            r1 = vqtbx4q_u8(r1, t1, idx1);

            idx0 = vsubq_u8(idx0, v64);
            idx1 = vsubq_u8(idx1, v64);
            r0 = vqtbx4q_u8(r0, t2, idx0);
            r1 = vqtbx4q_u8(r1, t2, idx1);

            idx0 = vsubq_u8(idx0, v64);
            idx1 = vsubq_u8(idx1, v64);
            r0 = vqtbx4q_u8(r0, t3, idx0);
            r1 = vqtbx4q_u8(r1, t3, idx1);

            vst1q_u8(row + i, r0);
            vst1q_u8(row + i + 16, r1);
        }
        for (; i < simd16_end; i += 16) {
            uint8x16_t idx = vld1q_u8(row + i);
            uint8x16_t r = vqtbl4q_u8(t0, idx);
            idx = vsubq_u8(idx, v64);
            r = vqtbx4q_u8(r, t1, idx);
            idx = vsubq_u8(idx, v64);
            r = vqtbx4q_u8(r, t2, idx);
            idx = vsubq_u8(idx, v64);
            r = vqtbx4q_u8(r, t3, idx);
            vst1q_u8(row + i, r);
        }
        for (; i < n_bytes; ++i) {
            row[i] = lut[row[i]];
        }
    }
#else
    for (int y = 0; y < height; ++y) {
        uint8_t* __restrict__ row = bgr + static_cast<size_t>(y) * static_cast<size_t>(stride);
        for (int i = 0; i < n_bytes; ++i) {
            row[i] = lut[row[i]];
        }
    }
#endif
}

domain::LscStatus ColorShadingCorrector::GetStatus() const {
    domain::LscStatus st{};
    st.enabled = enabled_.load(std::memory_order_relaxed);
    st.calibrated = calibrated_.load(std::memory_order_relaxed);
    st.grid_w = kGridW;
    st.grid_h = kGridH;
    st.last_exec_us = last_exec_us_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(mtx_);
    st.lut_path = lut_path_;
    st.center_rg = center_rg_;
    st.center_bg = center_bg_;
    st.edge_rg_before = edge_rg_before_;
    st.min_gain_r = min_gain_r_;
    st.max_gain_r = max_gain_r_;
    st.min_gain_b = min_gain_b_;
    st.max_gain_b = max_gain_b_;
    st.black_floor = black_floor_;
    st.sat_gain = sat_gain_;
    return st;
}

}  // namespace cam::application
