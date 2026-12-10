#include "cam_chi/specular_glare_remover.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include "cam_logger.hpp"

namespace cam::application {

namespace {

uint64_t SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

template <typename T>
T ClampVal(T v, T lo, T hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct DiffuseRingRef {
    float bg_b{140.0f};
    float bg_g{140.0f};
    float bg_r{140.0f};
    float y_ref{145.0f};
    float min_c_ref{125.0f};
    int valid_samples{0};
};

// Sample non-glare pixels along the border ring of the expanded ROI to anchor diffuse color/luma
DiffuseRingRef EstimateDiffuseRing(const cv::Mat& img, const cv::Rect& ext, int ring_thick) {
    DiffuseRingRef ref{};
    double sum_b = 0.0, sum_g = 0.0, sum_r = 0.0, sum_y = 0.0;
    int cnt = 0;

    const int x0 = ext.x;
    const int y0 = ext.y;
    const int x1 = ext.x + ext.width - 1;
    const int y1 = ext.y + ext.height - 1;

    auto sample_px = [&](int x, int y) {
        const cv::Vec3b& px = img.at<cv::Vec3b>(y, x);
        const float yv = 0.114f * px[0] + 0.587f * px[1] + 0.299f * px[2];
        if (yv < 212.0f && yv > 18.0f) {
            sum_b += px[0];
            sum_g += px[1];
            sum_r += px[2];
            sum_y += yv;
            ++cnt;
        }
    };

    const int step = std::max(1, std::min(ext.width, ext.height) / 24);
    for (int t = 0; t < ring_thick; ++t) {
        const int ty = std::min(y1, y0 + t);
        const int by = std::max(y0, y1 - t);
        for (int x = x0; x <= x1; x += step) {
            sample_px(x, ty);
            sample_px(x, by);
        }
        const int lx = std::min(x1, x0 + t);
        const int rx = std::max(x0, x1 - t);
        for (int y = y0; y <= y1; y += step) {
            sample_px(lx, y);
            sample_px(rx, y);
        }
    }

    ref.valid_samples = cnt;
    if (cnt >= 6) {
        ref.bg_b = static_cast<float>(sum_b / cnt);
        ref.bg_g = static_cast<float>(sum_g / cnt);
        ref.bg_r = static_cast<float>(sum_r / cnt);
        ref.y_ref = ClampVal(static_cast<float>(sum_y / cnt), 75.0f, 188.0f);
        ref.min_c_ref = std::min({ref.bg_b, ref.bg_g, ref.bg_r});
    }
    return ref;
}

void ApplyDichromaticRoiPatch(cv::Mat& canvas,
                              const cv::Rect& core,
                              const cv::Rect& ext,
                              const DiffuseRingRef& ref,
                              float strength) {
    const float y_thresh = std::max(182.0f, ref.y_ref + 18.0f);
    const float bg_y = std::max(1.0f, 0.114f * ref.bg_b + 0.587f * ref.bg_g + 0.299f * ref.bg_r);
    const float norm_b = ref.bg_b / bg_y;
    const float norm_g = ref.bg_g / bg_y;
    const float norm_r = ref.bg_r / bg_y;

    const float pad_l = static_cast<float>(std::max(1, core.x - ext.x));
    const float pad_r = static_cast<float>(std::max(1, (ext.x + ext.width) - (core.x + core.width)));
    const float pad_t = static_cast<float>(std::max(1, core.y - ext.y));
    const float pad_b = static_cast<float>(std::max(1, (ext.y + ext.height) - (core.y + core.height)));

    for (int y = ext.y; y < ext.y + ext.height; ++y) {
        float wy = 1.0f;
        if (y < core.y) {
            wy = static_cast<float>(y - ext.y) / pad_t;
        } else if (y >= core.y + core.height) {
            wy = static_cast<float>((ext.y + ext.height - 1) - y) / pad_b;
        }
        wy = ClampVal(wy, 0.0f, 1.0f);
        // Smoothstep feathering to eliminate any rectangular seam
        wy = wy * wy * (3.0f - 2.0f * wy);

        cv::Vec3b* row = canvas.ptr<cv::Vec3b>(y);
        for (int x = ext.x; x < ext.x + ext.width; ++x) {
            float wx = 1.0f;
            if (x < core.x) {
                wx = static_cast<float>(x - ext.x) / pad_l;
            } else if (x >= core.x + core.width) {
                wx = static_cast<float>((ext.x + ext.width - 1) - x) / pad_r;
            }
            wx = ClampVal(wx, 0.0f, 1.0f);
            wx = wx * wx * (3.0f - 2.0f * wx);

            const float w_spatial = wx * wy;
            if (w_spatial <= 0.002f) continue;

            cv::Vec3b& px = row[x];
            const float bf = static_cast<float>(px[0]);
            const float gf = static_cast<float>(px[1]);
            const float rf = static_cast<float>(px[2]);

            const float yv = 0.114f * bf + 0.587f * gf + 0.299f * rf;
            if (yv <= y_thresh) continue;

            const float min_c = std::min({bf, gf, rf});
            const float max_c = std::max({bf, gf, rf});
            const float chroma = max_c - min_c;

            // Specular highlight is bright + low-saturation (achromatic white lobe)
            const float w_luma = ClampVal((yv - y_thresh) / (255.0f - y_thresh + 1.0f), 0.0f, 1.0f);
            const float w_achrom = ClampVal((52.0f - chroma) / 40.0f, 0.15f, 1.0f);
            const float w = ClampVal(w_spatial * w_luma * w_achrom * strength, 0.0f, 0.88f);
            if (w <= 0.005f) continue;

            // Dichromatic model: I = D + beta * [1, 1, 1]
            // Separate white specular excess beta while blending diffuse chromaticity from local ring
            const float beta = std::max(0.0f, min_c - ref.min_c_ref);
            const float db = std::max(0.0f, bf - 0.72f * beta);
            const float dg = std::max(0.0f, gf - 0.72f * beta);
            const float dr = std::max(0.0f, rf - 0.72f * beta);

            const float y_tgt = std::max(ref.y_ref + 8.0f, yv - 0.58f * (yv - ref.y_ref));
            const float ring_b = ClampVal(norm_b * y_tgt, 0.0f, 255.0f);
            const float ring_g = ClampVal(norm_g * y_tgt, 0.0f, 255.0f);
            const float ring_r = ClampVal(norm_r * y_tgt, 0.0f, 255.0f);

            // Mix dichromatic residual with diffuse-ring chromaticity (stronger ring guidance on clipped cores)
            const float clip_mix = ClampVal((yv - 225.0f) / 30.0f, 0.25f, 0.78f);
            const float out_b = (1.0f - clip_mix) * db + clip_mix * ring_b;
            const float out_g = (1.0f - clip_mix) * dg + clip_mix * ring_g;
            const float out_r = (1.0f - clip_mix) * dr + clip_mix * ring_r;

            px[0] = static_cast<uint8_t>(ClampVal(bf * (1.0f - w) + out_b * w, 0.0f, 255.0f));
            px[1] = static_cast<uint8_t>(ClampVal(gf * (1.0f - w) + out_g * w, 0.0f, 255.0f));
            px[2] = static_cast<uint8_t>(ClampVal(rf * (1.0f - w) + out_r * w, 0.0f, 255.0f));
        }
    }
}

}  // namespace

CamResult SpecularGlareRemover::ProcessPreviewBgr(uint8_t* bgr_data,
                                                  int width,
                                                  int height,
                                                  int stride,
                                                  const std::vector<domain::GlareRoi>& rois,
                                                  bool draw_overlay) {
    if (rois.empty()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!bgr_data || width < 16 || height < 16 || stride < width * 3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_GLARE, "Glare::RemoveRoi");
    const uint64_t t0 = SteadyNowUs();

    cv::Mat canvas(height, width, CV_8UC3, bgr_data, static_cast<size_t>(stride));
    int processed_rois = 0;

    for (size_t i = 0; i < rois.size(); ++i) {
        const auto& r = rois[i];
        const int x0 = ClampVal(static_cast<int>(std::floor(r.norm_x * width)), 0, width - 2);
        const int y0 = ClampVal(static_cast<int>(std::floor(r.norm_y * height)), 0, height - 2);
        const int rw = ClampVal(static_cast<int>(std::ceil(r.norm_w * width)), 4, width - x0);
        const int rh = ClampVal(static_cast<int>(std::ceil(r.norm_h * height)), 4, height - y0);
        const cv::Rect core(x0, y0, rw, rh);

        const int pad = ClampVal(std::min(rw, rh) / 4, 6, 14);
        const int ex0 = std::max(0, x0 - pad);
        const int ey0 = std::max(0, y0 - pad);
        const int ex1 = std::min(width, x0 + rw + pad);
        const int ey1 = std::min(height, y0 + rh + pad);
        const cv::Rect ext(ex0, ey0, ex1 - ex0, ey1 - ey0);
        if (ext.width < 8 || ext.height < 8) continue;

        const DiffuseRingRef ref = EstimateDiffuseRing(canvas, ext, std::max(2, pad / 2));
        ApplyDichromaticRoiPatch(canvas, core, ext, ref, 0.90f);
        ++processed_rois;

        if (draw_overlay) {
            cv::rectangle(canvas, core, cv::Scalar(60, 235, 80), 2, cv::LINE_AA);
            char lbl[48];
            std::snprintf(lbl, sizeof(lbl), "G%zu %.0f%%", i, static_cast<double>(r.confidence * 100.0f));
            const int ty = (core.y > 46) ? (core.y - 4) : (core.y + core.height + 14);
            cv::putText(canvas, lbl, cv::Point(core.x, ClampVal(ty, 44, height - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(60, 235, 80), 1, cv::LINE_AA);
        }
    }

    const uint64_t elapsed_us = SteadyNowUs() - t0;
    CAM_TRACE_COUNTER(TRACE_MASK_GLARE, "Glare_Remove_us", static_cast<int64_t>(elapsed_us));
    UMD_LOG_VERBOSE(UMD_LOG_GLARE,
                    "Preview ROI glare removal: rois=%d img=%dx%d exec=%llu us overlay=%d",
                    processed_rois, width, height,
                    static_cast<unsigned long long>(elapsed_us), draw_overlay ? 1 : 0);
    return processed_rois > 0 ? CAM_RESULT_SUCCESS : CAM_RESULT_SCENE_NOT_MATCHED;
}

CamResult SpecularGlareRemover::ProcessPhotoBgr(cv::Mat& bgr,
                                                const std::vector<domain::GlareRoi>& rois) {
    if (rois.empty()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_GLARE, "Glare::RemovePhotoRoi");
    const uint64_t t0 = SteadyNowUs();
    const int width = bgr.cols;
    const int height = bgr.rows;
    int processed = 0;

    for (const auto& r : rois) {
        const int x0 = ClampVal(static_cast<int>(std::floor(r.norm_x * width)), 0, width - 2);
        const int y0 = ClampVal(static_cast<int>(std::floor(r.norm_y * height)), 0, height - 2);
        const int rw = ClampVal(static_cast<int>(std::ceil(r.norm_w * width)), 8, width - x0);
        const int rh = ClampVal(static_cast<int>(std::ceil(r.norm_h * height)), 8, height - y0);
        const cv::Rect core(x0, y0, rw, rh);

        const int pad = ClampVal(std::min(rw, rh) / 4, 12, 28);
        const int ex0 = std::max(0, x0 - pad);
        const int ey0 = std::max(0, y0 - pad);
        const int ex1 = std::min(width, x0 + rw + pad);
        const int ey1 = std::min(height, y0 + rh + pad);
        const cv::Rect ext(ex0, ey0, ex1 - ex0, ey1 - ey0);
        if (ext.width < 12 || ext.height < 12) continue;

        // 1. Identify hard-clipped specular cores BEFORE dichromatic attenuation
        cv::Mat patch = bgr(ext);
        cv::Mat core_mask(ext.height, ext.width, CV_8UC1, cv::Scalar(0));
        int clipped_px = 0;
        const int core_rel_x0 = core.x - ext.x;
        const int core_rel_y0 = core.y - ext.y;
        const int core_rel_x1 = core_rel_x0 + core.width;
        const int core_rel_y1 = core_rel_y0 + core.height;

        for (int py = core_rel_y0; py < core_rel_y1; ++py) {
            const cv::Vec3b* prow = patch.ptr<cv::Vec3b>(py);
            uint8_t* mrow = core_mask.ptr<uint8_t>(py);
            for (int px = core_rel_x0; px < core_rel_x1; ++px) {
                const cv::Vec3b& c = prow[px];
                const float yv = 0.114f * c[0] + 0.587f * c[1] + 0.299f * c[2];
                const int chroma = std::max({c[0], c[1], c[2]}) - std::min({c[0], c[1], c[2]});
                if (yv > 240.0f && chroma < 24) {
                    mrow[px] = 255U;
                    ++clipped_px;
                }
            }
        }

        // 2. Apply smooth dichromatic specular attenuation across the ROI
        const DiffuseRingRef ref = EstimateDiffuseRing(bgr, ext, std::max(4, pad / 2));
        ApplyDichromaticRoiPatch(bgr, core, ext, ref, 0.92f);

        // 3. Multi-scale local Telea inpaint on hard-clipped core + Gaussian feathered seamless blend
        if (clipped_px >= 12 && clipped_px < (ext.width * ext.height) * 65 / 100) {
            cv::Mat dilated_mask;
            cv::dilate(core_mask, dilated_mask,
                       cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
            cv::Mat inpainted;
            cv::inpaint(patch, dilated_mask, inpainted, 3.0, cv::INPAINT_TELEA);

            cv::Mat alpha_u8;
            cv::GaussianBlur(dilated_mask, alpha_u8, cv::Size(7, 7), 1.8);
            for (int py = 0; py < ext.height; ++py) {
                cv::Vec3b* dst_row = patch.ptr<cv::Vec3b>(py);
                const cv::Vec3b* inp_row = inpainted.ptr<cv::Vec3b>(py);
                const uint8_t* a_row = alpha_u8.ptr<uint8_t>(py);
                for (int px = 0; px < ext.width; ++px) {
                    const float a = (static_cast<float>(a_row[px]) / 255.0f) * 0.55f;
                    if (a <= 0.01f) continue;
                    for (int ch = 0; ch < 3; ++ch) {
                        dst_row[px][ch] = static_cast<uint8_t>(
                            ClampVal(dst_row[px][ch] * (1.0f - a) + inp_row[px][ch] * a, 0.0f, 255.0f));
                    }
                }
            }
        }
        ++processed;
    }

    const uint64_t elapsed_us = SteadyNowUs() - t0;
    UMD_LOG(UMD_LOG_GLARE, "High-quality Photo ROI glare removal: rois=%d img=%dx%d exec=%.2fms",
            processed, width, height, static_cast<double>(elapsed_us) / 1000.0);
    return processed > 0 ? CAM_RESULT_SUCCESS : CAM_RESULT_SCENE_NOT_MATCHED;
}

}  // namespace cam::application
