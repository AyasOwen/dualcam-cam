#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "cam_core/domain/camera_types.hpp"
#include "cam_result.h"

namespace cam::application {

/**
 * @brief Lightweight ROI-Only Specular Glare Remover (libcam_chi.so).
 *
 * Strictly operates ONLY inside the Top-K sparse glare ROIs extracted by SceneAnalyzer
 * (total area <= 20% of frame; zero full-frame copy; never mutates read-only DMA-BUF ring):
 *   1. ProcessPreviewBgr() [<2ms target]:
 *      Dichromatic Reflection Model specular component separation + surrounding diffuse-ring
 *      chroma preservation + smooth raised-cosine feather mask blend + optional green ROI box.
 *   2. ProcessPhotoBgr() [Async still-photo path]:
 *      Dichromatic attenuation + targeted multi-scale cv::inpaint (INPAINT_TELEA) on hard-clipped
 *      specular cores (Y > 242) inside each ROI patch + Gaussian feathered seamless blend.
 */
class SpecularGlareRemover {
public:
    static CamResult ProcessPreviewBgr(uint8_t* bgr_data,
                                       int width,
                                       int height,
                                       int stride,
                                       const std::vector<domain::GlareRoi>& rois,
                                       bool draw_overlay = false,
                                       const std::vector<domain::GlareRoi>* light_rois = nullptr);

    static CamResult ProcessPhotoBgr(cv::Mat& bgr,
                                     const std::vector<domain::GlareRoi>& rois);
};

}  // namespace cam::application
