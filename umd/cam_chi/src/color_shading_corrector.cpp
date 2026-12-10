#include "cam_chi/color_shading_corrector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "cam_logger.hpp"

namespace cam::application {

namespace {

constexpr float kMinGain = 0.45f;
constexpr float kMaxGain = 2.00f;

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

inline void YuvToRgb(int y, int cb, int cr, float& r, float& g, float& b) noexcept {
    const float yf = static_cast<float>(y);
    const float cbf = static_cast<float>(cb - 128);
    const float crf = static_cast<float>(cr - 128);
    r = ClampF(yf + 1.402f * crf, 0.0f, 255.0f);
    g = ClampF(yf - 0.344136f * cbf - 0.714136f * crf, 0.0f, 255.0f);
    b = ClampF(yf + 1.772f * cbf, 0.0f, 255.0f);
}

inline void BilinearLookup(const float* grid, int gw, int gh, float nx, float ny, float& out) noexcept {
    const float fx = ClampF(nx * static_cast<float>(gw) - 0.5f, 0.0f, static_cast<float>(gw - 1));
    const float fy = ClampF(ny * static_cast<float>(gh) - 0.5f, 0.0f, static_cast<float>(gh - 1));
    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int x1 = std::min(gw - 1, x0 + 1);
    const int y1 = std::min(gh - 1, y0 + 1);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const float v00 = grid[y0 * gw + x0];
    const float v10 = grid[y0 * gw + x1];
    const float v01 = grid[y1 * gw + x0];
    const float v11 = grid[y1 * gw + x1];
    const float top = v00 + (v10 - v00) * tx;
    const float bot = v01 + (v11 - v01) * tx;
    out = top + (bot - top) * ty;
}

}  // namespace

ColorShadingCorrector::ColorShadingCorrector(std::string lut_path)
    : lut_path_(std::move(lut_path)) {
    for (size_t i = 0; i < kGridSize; ++i) {
        lut_.gain_r[i] = 1.0f;
        lut_.gain_b[i] = 1.0f;
    }
}

void ColorShadingCorrector::SetEnabled(bool enable) noexcept {
    enabled_.store(enable, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_LSC, "CAM1 Tele inverse LSC %s (calibrated=%d)",
            enable ? "ENABLED" : "DISABLED",
            calibrated_.load(std::memory_order_relaxed) ? 1 : 0);
}

void ColorShadingCorrector::SmoothGrid(float* grid, int w, int h, int iterations) {
    std::vector<float> tmp(static_cast<size_t>(w * h), 1.0f);
    for (int it = 0; it < iterations; ++it) {
        // Horizontal 1-2-1 binomial filter on interior cells (preserve boundary radial slope!)
        for (int y = 0; y < h; ++y) {
            tmp[y * w] = grid[y * w];
            tmp[y * w + (w - 1)] = grid[y * w + (w - 1)];
            for (int x = 1; x < w - 1; ++x) {
                tmp[y * w + x] = 0.25f * grid[y * w + (x - 1)] +
                                 0.50f * grid[y * w + x] +
                                 0.25f * grid[y * w + (x + 1)];
            }
        }
        // Vertical 1-2-1 binomial filter on interior cells (preserve boundary radial slope!)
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

void ColorShadingCorrector::CopyActiveLut(LutSnapshot& out) const {
    std::lock_guard<std::mutex> lock(mtx_);
    out = lut_;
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
    uint64_t total_cnt[kGridSize]{};
    uint64_t clipped_cnt = 0;
    uint64_t dark_cnt = 0;
    uint64_t all_samples = 0;
    int valid_frames = 0;

    for (const auto& fb : raw_frames) {
        if (!fb.HasValidPixels() || fb.format != domain::PixelFormat::NV12 ||
            fb.width < kGridW * 4 || fb.height < kGridH * 4) {
            continue;
        }
        const uint8_t* yp = fb.YPlane();
        const uint8_t* uvp = fb.UvPlane();
        if (!yp || !uvp) continue;
        const int ys = fb.YStride();
        const int uvs = fb.UvStride();
        const int w = fb.width;
        const int h = fb.height;
        ++valid_frames;

        // Stride-2 subsampling across full native frame (~230K pixels/frame -> ~2ms/frame)
        for (int y = 0; y < h; y += 2) {
            const int gy = std::min(kGridH - 1, (y * kGridH) / h);
            const uint8_t* y_row = yp + static_cast<size_t>(y) * static_cast<size_t>(ys);
            const uint8_t* uv_row = uvp + static_cast<size_t>(y / 2) * static_cast<size_t>(uvs);
            for (int x = 0; x < w; x += 2) {
                const int gx = std::min(kGridW - 1, (x * kGridW) / w);
                const size_t idx = static_cast<size_t>(gy * kGridW + gx);
                const int yv = y_row[x];
                ++total_cnt[idx];
                ++all_samples;
                if (yv > 242) {
                    ++clipped_cnt;
                    continue;
                }
                if (yv < 32) {
                    ++dark_cnt;
                    continue;
                }
                const int uvx = x & ~1;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                YuvToRgb(yv, uv_row[uvx], uv_row[uvx + 1], r, g, b);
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

    // Two binomial smoothing passes remove subtle wall paint grain/dust while keeping exact radial LSC
    SmoothGrid(rg_grid, kGridW, kGridH, 2);
    SmoothGrid(bg_grid, kGridW, kGridH, 2);

    // Reference color ratio from central 4x4 cells (near-0deg CRA, minimal ISP LSC distortion)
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

    LutSnapshot next_lut{};
    next_lut.valid = true;
    float min_gr = 10.0f, max_gr = 0.0f;
    float min_gb = 10.0f, max_gb = 0.0f;
    float max_edge_rg = 0.0f;

    for (int gy = 0; gy < kGridH; ++gy) {
        for (int gx = 0; gx < kGridW; ++gx) {
            const size_t idx = static_cast<size_t>(gy * kGridW + gx);
            const float gr = ClampF(ref_rg / std::max(0.15f, rg_grid[idx]), kMinGain, kMaxGain);
            const float gb = ClampF(ref_bg / std::max(0.15f, bg_grid[idx]), kMinGain, kMaxGain);
            next_lut.gain_r[idx] = gr;
            next_lut.gain_b[idx] = gb;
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
        lut_ = next_lut;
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
                  "Calibrated from %d frames: center R/G=%.3f B/G=%.3f, maxEdge R/G=%.3f -> gainR=[%.3f..%.3f] gainB=[%.3f..%.3f] (%s)",
                  valid_frames, ref_rg, ref_bg, max_edge_rg, min_gr, max_gr, min_gb, max_gb,
                  CAM_SUCCEEDED(save_res) ? "saved" : "save-failed");
    if (out_detail) *out_detail = summary;
    UMD_LOG(UMD_LOG_LSC, "%s", summary);
    return CAM_SUCCEEDED(save_res) ? CAM_RESULT_SUCCESS : CAM_RESULT_E_DEGRADED;
}

CamResult ColorShadingCorrector::SaveToFile(const std::string& path) const {
    const std::string target = path.empty() ? lut_path_ : path;
    if (target.empty()) return CAM_RESULT_E_INVALID_PARAM;

    LutSnapshot snap{};
    float c_rg = 1.0f, c_bg = 1.0f, e_rg = 1.0f;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!lut_.valid) return CAM_RESULT_E_NOT_READY;
        snap = lut_;
        c_rg = center_rg_;
        c_bg = center_bg_;
        e_rg = edge_rg_before_;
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
    ofs << "# CAM1 Flat-Field Inverse LSC LUT (gain_R gain_B per cell, 32x18)\n";
    ofs << "version=1\n";
    ofs << "grid_w=" << kGridW << "\n";
    ofs << "grid_h=" << kGridH << "\n";
    ofs << "center_rg=" << c_rg << "\n";
    ofs << "center_bg=" << c_bg << "\n";
    ofs << "edge_rg_before=" << e_rg << "\n";
    for (int gy = 0; gy < kGridH; ++gy) {
        for (int gx = 0; gx < kGridW; ++gx) {
            const size_t idx = static_cast<size_t>(gy * kGridW + gx);
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.5f,%.5f", snap.gain_r[idx], snap.gain_b[idx]);
            if (gx > 0) ofs << ' ';
            ofs << buf;
        }
        ofs << '\n';
    }
    return ofs.good() ? CAM_RESULT_SUCCESS : CAM_RESULT_E_IO;
}

CamResult ColorShadingCorrector::LoadFromFile(const std::string& path) {
    const std::string target = path.empty() ? lut_path_ : path;
    if (target.empty()) return CAM_RESULT_E_INVALID_PARAM;

    std::ifstream ifs(target);
    if (!ifs.is_open()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;  // No calibration file yet (clean cold-start)
    }

    LutSnapshot loaded{};
    loaded.valid = true;
    float c_rg = 1.0f, c_bg = 1.0f, e_rg = 1.0f;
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
        } else if (line.rfind("version=", 0) == 0) {
            continue;
        } else if (row < kGridH) {
            std::istringstream iss(line);
            std::string tok;
            int col = 0;
            while (iss >> tok && col < kGridW) {
                const size_t comma = tok.find(',');
                if (comma == std::string::npos) return CAM_RESULT_E_INVALID_PARAM;
                const float gr = ClampF(std::strtof(tok.substr(0, comma).c_str(), nullptr), kMinGain, kMaxGain);
                const float gb = ClampF(std::strtof(tok.substr(comma + 1).c_str(), nullptr), kMinGain, kMaxGain);
                loaded.gain_r[row * kGridW + col] = gr;
                loaded.gain_b[row * kGridW + col] = gb;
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
        min_gr = std::min(min_gr, loaded.gain_r[i]);
        max_gr = std::max(max_gr, loaded.gain_r[i]);
        min_gb = std::min(min_gb, loaded.gain_b[i]);
        max_gb = std::max(max_gb, loaded.gain_b[i]);
    }

    {
        std::lock_guard<std::mutex> lock(mtx_);
        lut_ = loaded;
        center_rg_ = c_rg;
        center_bg_ = c_bg;
        edge_rg_before_ = e_rg;
        min_gain_r_ = min_gr;
        max_gain_r_ = max_gr;
        min_gain_b_ = min_gb;
        max_gain_b_ = max_gb;
    }
    calibrated_.store(true, std::memory_order_relaxed);
    UMD_LOG(UMD_LOG_LSC, "Loaded CAM1 inverse LSC LUT from %s (gainR=[%.3f..%.3f] gainB=[%.3f..%.3f])",
            target.c_str(), min_gr, max_gr, min_gb, max_gb);
    return CAM_RESULT_SUCCESS;
}

CamResult ColorShadingCorrector::Reset() {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        lut_.valid = false;
        for (size_t i = 0; i < kGridSize; ++i) {
            lut_.gain_r[i] = 1.0f;
            lut_.gain_b[i] = 1.0f;
        }
        center_rg_ = 1.0f;
        center_bg_ = 1.0f;
        edge_rg_before_ = 1.0f;
        min_gain_r_ = max_gain_r_ = 1.0f;
        min_gain_b_ = max_gain_b_ = 1.0f;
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
    if (!IsActive()) {
        out_gain_r = 1.0f;
        out_gain_b = 1.0f;
        return;
    }
    LutSnapshot snap{};
    CopyActiveLut(snap);
    if (!snap.valid) {
        out_gain_r = 1.0f;
        out_gain_b = 1.0f;
        return;
    }
    BilinearLookup(snap.gain_r, kGridW, kGridH, nx, ny, out_gain_r);
    BilinearLookup(snap.gain_b, kGridW, kGridH, nx, ny, out_gain_b);
}

void ColorShadingCorrector::CorrectYuvSample(float nx, float ny,
                                             int& yv, int& cbv, int& crv) const {
    if (!IsActive()) return;
    float gr = 1.0f, gb = 1.0f;
    LookupGains(nx, ny, gr, gb);
    if (std::fabs(gr - 1.0f) < 0.002f && std::fabs(gb - 1.0f) < 0.002f) return;

    float r = 0.0f, g = 0.0f, b = 0.0f;
    YuvToRgb(yv, cbv, crv, r, g, b);
    const float rn = ClampF(r * gr, 0.0f, 255.0f);
    const float bn = ClampF(b * gb, 0.0f, 255.0f);
    yv = ClampU8(static_cast<int>(std::lround(0.299f * rn + 0.587f * g + 0.114f * bn)));
    cbv = ClampU8(static_cast<int>(std::lround(128.0f - 0.168736f * rn - 0.331264f * g + 0.500f * bn)));
    crv = ClampU8(static_cast<int>(std::lround(128.0f + 0.500f * rn - 0.418688f * g - 0.081312f * bn)));
}

CamResult ColorShadingCorrector::ApplyBgr(uint8_t* bgr, int width, int height, int stride,
                                          float u0, float v0, float uw, float vh) const {
    if (!IsActive()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!bgr || width <= 0 || height <= 0 || stride < width * 3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::ApplyBgr");
    const uint64_t t0 = SteadyNowUs();
    LutSnapshot snap{};
    CopyActiveLut(snap);
    if (!snap.valid) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    // Precompute horizontal cell-center interpolation indices & weights once per call
    std::vector<int> x0_arr(static_cast<size_t>(width));
    std::vector<int> x1_arr(static_cast<size_t>(width));
    std::vector<float> tx_arr(static_cast<size_t>(width));
    const float inv_w = (width > 1) ? (uw / static_cast<float>(width - 1)) : 0.0f;
    for (int x = 0; x < width; ++x) {
        const float nx = ClampF(u0 + static_cast<float>(x) * inv_w, 0.0f, 1.0f);
        const float fx = ClampF(nx * static_cast<float>(kGridW) - 0.5f, 0.0f,
                                static_cast<float>(kGridW - 1));
        const int x0 = static_cast<int>(fx);
        x0_arr[x] = x0;
        x1_arr[x] = std::min(kGridW - 1, x0 + 1);
        tx_arr[x] = fx - static_cast<float>(x0);
    }

    // Precompute vertical row interpolation & run Q8 fixed-point BGR multiply (<0.4ms on 640x360)
    float row_gr[kGridW];
    float row_gb[kGridW];
    const float inv_h = (height > 1) ? (vh / static_cast<float>(height - 1)) : 0.0f;

    for (int y = 0; y < height; ++y) {
        const float ny = ClampF(v0 + static_cast<float>(y) * inv_h, 0.0f, 1.0f);
        const float fy = ClampF(ny * static_cast<float>(kGridH) - 0.5f, 0.0f,
                                static_cast<float>(kGridH - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(kGridH - 1, y0 + 1);
        const float ty = fy - static_cast<float>(y0);
        const float* gr0 = snap.gain_r + y0 * kGridW;
        const float* gr1 = snap.gain_r + y1 * kGridW;
        const float* gb0 = snap.gain_b + y0 * kGridW;
        const float* gb1 = snap.gain_b + y1 * kGridW;
        for (int gx = 0; gx < kGridW; ++gx) {
            row_gr[gx] = (gr0[gx] + (gr1[gx] - gr0[gx]) * ty) * 256.0f;
            row_gb[gx] = (gb0[gx] + (gb1[gx] - gb0[gx]) * ty) * 256.0f;
        }

        uint8_t* p = bgr + static_cast<size_t>(y) * static_cast<size_t>(stride);
        for (int x = 0; x < width; ++x) {
            const int x0 = x0_arr[x];
            const int x1 = x1_arr[x];
            const float tx = tx_arr[x];
            const uint32_t gb_q8 = static_cast<uint32_t>(row_gb[x0] + (row_gb[x1] - row_gb[x0]) * tx);
            const uint32_t gr_q8 = static_cast<uint32_t>(row_gr[x0] + (row_gr[x1] - row_gr[x0]) * tx);

            const uint32_t nb = (static_cast<uint32_t>(p[0]) * gb_q8 + 128U) >> 8;
            const uint32_t nr = (static_cast<uint32_t>(p[2]) * gr_q8 + 128U) >> 8;
            p[0] = static_cast<uint8_t>(nb > 255U ? 255U : nb);
            p[2] = static_cast<uint8_t>(nr > 255U ? 255U : nr);
            p += 3;
        }
    }

    const uint64_t exec_us = SteadyNowUs() - t0;
    last_exec_us_.store(exec_us, std::memory_order_relaxed);
    CAM_TRACE_COUNTER(TRACE_MASK_LSC, "LSC_ApplyBgr_us", static_cast<int64_t>(exec_us));
    return CAM_RESULT_SUCCESS;
}

CamResult ColorShadingCorrector::ApplyNv12ToCopy(const domain::FrameBuffer& src,
                                                 domain::FrameBuffer& dst) const {
    if (!IsActive()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!src.HasValidPixels() || src.format != domain::PixelFormat::NV12) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_LSC, "LSC::ApplyNv12Copy");
    LutSnapshot snap{};
    CopyActiveLut(snap);
    if (!snap.valid) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    const int w = src.width;
    const int h = src.height;
    const int ys = src.YStride();
    const int uvs = src.UvStride();
    const uint8_t* src_y = src.YPlane();
    const uint8_t* src_uv = src.UvPlane();
    if (!src_y || !src_uv) return CAM_RESULT_E_NOT_READY;

    dst = domain::FrameBuffer{};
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
    dst.meta = src.meta;

    const size_t y_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
    dst.data.resize(y_bytes + y_bytes / 2U);
    uint8_t* dst_y = dst.data.data();
    uint8_t* dst_uv = dst.data.data() + y_bytes;

    const int hw = w / 2;
    const int hh = h / 2;
    std::vector<int> x0_arr(static_cast<size_t>(hw));
    std::vector<int> x1_arr(static_cast<size_t>(hw));
    std::vector<float> tx_arr(static_cast<size_t>(hw));
    const float inv_hw = (hw > 1) ? (1.0f / static_cast<float>(hw - 1)) : 0.0f;
    for (int hx = 0; hx < hw; ++hx) {
        const float nx = static_cast<float>(hx) * inv_hw;
        const float fx = ClampF(nx * static_cast<float>(kGridW) - 0.5f, 0.0f,
                                static_cast<float>(kGridW - 1));
        const int x0 = static_cast<int>(fx);
        x0_arr[hx] = x0;
        x1_arr[hx] = std::min(kGridW - 1, x0 + 1);
        tx_arr[hx] = fx - static_cast<float>(x0);
    }

    float row_gr[kGridW];
    float row_gb[kGridW];
    const float inv_hh = (hh > 1) ? (1.0f / static_cast<float>(hh - 1)) : 0.0f;

    for (int hy = 0; hy < hh; ++hy) {
        const float ny = static_cast<float>(hy) * inv_hh;
        const float fy = ClampF(ny * static_cast<float>(kGridH) - 0.5f, 0.0f,
                                static_cast<float>(kGridH - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(kGridH - 1, y0 + 1);
        const float ty = fy - static_cast<float>(y0);
        const float* gr0 = snap.gain_r + y0 * kGridW;
        const float* gr1 = snap.gain_r + y1 * kGridW;
        const float* gb0 = snap.gain_b + y0 * kGridW;
        const float* gb1 = snap.gain_b + y1 * kGridW;
        for (int gx = 0; gx < kGridW; ++gx) {
            row_gr[gx] = gr0[gx] + (gr1[gx] - gr0[gx]) * ty;
            row_gb[gx] = gb0[gx] + (gb1[gx] - gb0[gx]) * ty;
        }

        const uint8_t* sy0 = src_y + static_cast<size_t>(hy * 2) * static_cast<size_t>(ys);
        const uint8_t* sy1 = src_y + static_cast<size_t>(hy * 2 + 1) * static_cast<size_t>(ys);
        const uint8_t* suv = src_uv + static_cast<size_t>(hy) * static_cast<size_t>(uvs);
        uint8_t* dy0 = dst_y + static_cast<size_t>(hy * 2) * static_cast<size_t>(w);
        uint8_t* dy1 = dst_y + static_cast<size_t>(hy * 2 + 1) * static_cast<size_t>(w);
        uint8_t* duv = dst_uv + static_cast<size_t>(hy) * static_cast<size_t>(w);

        for (int hx = 0; hx < hw; ++hx) {
            const int x0 = x0_arr[hx];
            const int x1 = x1_arr[hx];
            const float tx = tx_arr[hx];
            const float gr = row_gr[x0] + (row_gr[x1] - row_gr[x0]) * tx;
            const float gb = row_gb[x0] + (row_gb[x1] - row_gb[x0]) * tx;

            const int px = hx * 2;
            const int cb = suv[px];
            const int cr = suv[px + 1];
            const int y_avg = (static_cast<int>(sy0[px]) + static_cast<int>(sy0[px + 1]) +
                               static_cast<int>(sy1[px]) + static_cast<int>(sy1[px + 1]) + 2) >> 2;

            float r = 0.0f, g = 0.0f, b = 0.0f;
            YuvToRgb(y_avg, cb, cr, r, g, b);
            const float rn = ClampF(r * gr, 0.0f, 255.0f);
            const float bn = ClampF(b * gb, 0.0f, 255.0f);

            const int dy = static_cast<int>(std::lround(0.299f * (rn - r) + 0.114f * (bn - b)));
            dy0[px]     = static_cast<uint8_t>(ClampU8(static_cast<int>(sy0[px]) + dy));
            dy0[px + 1] = static_cast<uint8_t>(ClampU8(static_cast<int>(sy0[px + 1]) + dy));
            dy1[px]     = static_cast<uint8_t>(ClampU8(static_cast<int>(sy1[px]) + dy));
            dy1[px + 1] = static_cast<uint8_t>(ClampU8(static_cast<int>(sy1[px + 1]) + dy));

            duv[px]     = static_cast<uint8_t>(ClampU8(static_cast<int>(
                std::lround(128.0f - 0.168736f * rn - 0.331264f * g + 0.500f * bn))));
            duv[px + 1] = static_cast<uint8_t>(ClampU8(static_cast<int>(
                std::lround(128.0f + 0.500f * rn - 0.418688f * g - 0.081312f * bn))));
        }
    }
    return CAM_RESULT_SUCCESS;
}

domain::LscStatus ColorShadingCorrector::GetStatus() const {
    domain::LscStatus st{};
    st.enabled = enabled_.load(std::memory_order_relaxed);
    st.calibrated = calibrated_.load(std::memory_order_relaxed);
    st.grid_w = kGridW;
    st.grid_h = kGridH;
    st.last_exec_us = last_exec_us_.load(std::memory_order_relaxed);
    st.lut_path = lut_path_;
    std::lock_guard<std::mutex> lock(mtx_);
    st.center_rg = center_rg_;
    st.center_bg = center_bg_;
    st.edge_rg_before = edge_rg_before_;
    st.min_gain_r = min_gain_r_;
    st.max_gain_r = max_gain_r_;
    st.min_gain_b = min_gain_b_;
    st.max_gain_b = max_gain_b_;
    return st;
}

}  // namespace cam::application
