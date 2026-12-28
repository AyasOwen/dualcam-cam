#include "cam_chi/three_a_sync_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

#include "chi_pixel_utils.hpp"
#include "cam_logger.hpp"

namespace cam::application {

namespace {

constexpr uint64_t kMinApplyIntervalUs = 50000ULL;      // Max 20 Hz Argus repeat() rate
constexpr uint64_t kFeedbackSettleUs = 75000ULL;        // Wait >=75ms (~4.5 frames @ 60fps) for sensor I2C settle (fast 2.5s convergence)
constexpr uint64_t kExpDeadbandNs = 150000ULL;          // 0.15 ms exposure deadband
constexpr double kExpDeadbandRel = 0.025;               // 2.5% relative exposure deadband
constexpr float kGainDeadband = 0.12f;                  // Analog gain deadband
constexpr float kAwbDeadband = 0.020f;                  // Tighter Bayer WB gain deadband for zero cyan/pink drift
constexpr float kCcmDeadband = 0.015f;                  // 3x3 CCM element change threshold to trigger HW update
constexpr float kLumaDeadband = 2.5f;                   // Unaligned Y mean deadband (0..255)
constexpr float kAlignedLumaDeadband = 1.5f;            // Aligned-overlap Y mean deadband (keeps |y_mean_diff| well <= 5.0)
constexpr float kChromaDeadband = 0.8f;                 // Tighter Cb/Cr mean deadband (0..255) to eliminate residual tint
constexpr float kWbTrimMin = 0.45f;                     // Allows Tele 3.6mm lower native R/B gains without ceiling/floor clipping
constexpr float kWbTrimMax = 1.35f;                     // Bounded upper trim to prevent chromatic runaway
constexpr uint64_t kUnlockAutoAwbSettleUs = 50000ULL;   // Ignore first ~3 frames after unlock before sampling Auto-AWB ratio

template <typename T>
T ClampVal(T v, T lo, T hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float SafeGreenGain(const float awb[4]) noexcept {
    const float g = 0.5f * (awb[1] + awb[2]);
    return (g > 0.1f) ? g : 1.0f;
}

struct CenterYuvStats {
    bool valid{false};
    float mean_y{0.0f};
    float mean_cb{128.0f};
    float mean_cr{128.0f};
};

// Zero-copy ultra-fast (<5us) center-weighted sparse Y/Cb/Cr sampler directly from DMA-BUF!
// Samples a 24x14 grid inside a centered ROI covering roi_frac of width/height (default 70%,
// avoiding 120-deg wide lens corner vignetting; Wide unaligned fallback scales down by 1/fov_scale
// so Wide & Tele measure the same angular center FOV even before ORB locks).
// When apply_chroma_lsc == false, Tele Cb/Cr are measured strictly from raw ISP output inside the
// central low-CRA core [25%..75%] so post-ISP LSC center gain (>1.0) never biases 3A-Sync WB trim.
CenterYuvStats SampleCenterYuv(const domain::FrameBuffer& fb,
                               const ColorShadingCorrector::LutData* lsc_lut = nullptr,
                               bool apply_chroma_lsc = true,
                               float lsc_strength = 1.0f,
                               float roi_frac = 0.70f) {
    CenterYuvStats out{};
    if (!fb.HasValidPixels() || !detail::IsSupportedColorFormat(fb.format)) {
        return out;
    }

    const int w = fb.width;
    const int h = fb.height;
    if (w < 32 || h < 32) return out;
    const bool use_lsc = (lsc_lut != nullptr && lsc_lut->valid);
    const bool core_chroma_only = (use_lsc && !apply_chroma_lsc);
    const float inv_w = 1.0f / static_cast<float>(std::max(1, w - 1));
    const float inv_h = 1.0f / static_cast<float>(std::max(1, h - 1));

    const float clamped_frac = ClampVal(roi_frac, 0.15f, 0.90f);
    const int roi_w = std::max(8, static_cast<int>(std::lround(static_cast<float>(w) * clamped_frac)));
    const int roi_h = std::max(8, static_cast<int>(std::lround(static_cast<float>(h) * clamped_frac)));
    const int x0 = std::max(0, (w - roi_w) / 2);
    const int x1 = std::min(w, x0 + roi_w);
    const int y0 = std::max(0, (h - roi_h) / 2);
    const int y1 = std::min(h, y0 + roi_h);
    const int step_x = std::max(2, ((x1 - x0) / 24) & ~1);
    const int step_y = std::max(2, ((y1 - y0) / 14) & ~1);

    double sum_y = 0.0;
    double sum_cb = 0.0;
    double sum_cr = 0.0;
    int count = 0;
    double sum_ncb = 0.0;
    double sum_ncr = 0.0;
    int neutral_count = 0;
    double sum_ccb = 0.0;
    double sum_ccr = 0.0;
    int core_count = 0;
    double sum_cncb = 0.0;
    double sum_cncr = 0.0;
    int core_neutral_count = 0;

    for (int y = y0; y < y1; y += step_y) {
        const float ny = static_cast<float>(y) * inv_h;
        for (int x = x0; x < x1; x += step_x) {
            int yv = 0, cbv = 128, crv = 128;
            if (!detail::SamplePixelYuv(fb, x, y, yv, cbv, crv)) continue;
            const float nx = static_cast<float>(x) * inv_w;
            if (use_lsc) {
                if (apply_chroma_lsc) {
                    ColorShadingCorrector::CorrectYuvSampleFast(*lsc_lut, nx, ny, yv, cbv, crv, lsc_strength);
                } else {
                    // Always evaluate true post-LSC rendered luminance (including LSC R/B gain & dehaze
                    // luma attenuation matching ApplyNv12ToCopy) while keeping Cb/Cr raw inside the
                    // central low-CRA core [25%..75%] so LSC center gain never skews 3A-Sync WB trim.
                    int lsc_y = yv, lsc_cb = cbv, lsc_cr = crv;
                    ColorShadingCorrector::CorrectYuvSampleFast(*lsc_lut, nx, ny, lsc_y, lsc_cb, lsc_cr, lsc_strength);
                    yv = lsc_y;
                }
            }
            sum_y += static_cast<double>(yv);
            sum_cb += static_cast<double>(cbv);
            sum_cr += static_cast<double>(crv);
            ++count;
            const bool is_neutral =
                (yv >= 50 && yv <= 235 && std::abs(cbv - 128) <= 22 && std::abs(crv - 128) <= 22);
            // Neutral-pixel filter (Grey-World / White-Patch): ignore saturated colored objects
            // so different FOV content (e.g. yellow box vs red stool) never biases WB matching!
            if (is_neutral) {
                sum_ncb += static_cast<double>(cbv);
                sum_ncr += static_cast<double>(crv);
                ++neutral_count;
            }
            if (core_chroma_only && nx >= 0.25f && nx <= 0.75f && ny >= 0.25f && ny <= 0.75f) {
                sum_ccb += static_cast<double>(cbv);
                sum_ccr += static_cast<double>(crv);
                ++core_count;
                if (is_neutral) {
                    sum_cncb += static_cast<double>(cbv);
                    sum_cncr += static_cast<double>(crv);
                    ++core_neutral_count;
                }
            }
        }
    }

    if (count > 0) {
        out.valid = true;
        out.mean_y = static_cast<float>(sum_y / static_cast<double>(count));
        if (core_chroma_only && core_neutral_count >= 10) {
            out.mean_cb = static_cast<float>(sum_cncb / static_cast<double>(core_neutral_count));
            out.mean_cr = static_cast<float>(sum_cncr / static_cast<double>(core_neutral_count));
        } else if (core_chroma_only && core_count >= 16) {
            out.mean_cb = static_cast<float>(sum_ccb / static_cast<double>(core_count));
            out.mean_cr = static_cast<float>(sum_ccr / static_cast<double>(core_count));
        } else if (neutral_count >= 16) {
            out.mean_cb = static_cast<float>(sum_ncb / static_cast<double>(neutral_count));
            out.mean_cr = static_cast<float>(sum_ncr / static_cast<double>(neutral_count));
        } else {
            out.mean_cb = static_cast<float>(sum_cb / static_cast<double>(count));
            out.mean_cr = static_cast<float>(sum_cr / static_cast<double>(count));
        }
    }
    return out;
}

// Geometrically paired zero-copy Y/Cb/Cr sampler (~6us): inverse-maps Tele grid points
// onto the EXACT SAME physical pixels in Wide using OnlineSpatialAligner's A_w2t matrix!
// Completely eliminates FOV-content brightness/tint bias between Wide (120deg) & Tele (77deg/12mm).
// When apply_chroma_lsc == false, Tele Cb/Cr are sampled raw (without pre-applying post-ISP
// LSC gain_R/gain_B) inside the central low-CRA core [25%..75%] so 3A-Sync WB trim stays neutral.
bool SampleAlignedOverlapYuv(const domain::FrameBuffer& wide,
                             const domain::FrameBuffer& tele,
                             const domain::SpatialAlignment& al,
                             CenterYuvStats& out_w,
                             CenterYuvStats& out_t,
                             const ColorShadingCorrector::LutData* tele_lsc_lut = nullptr,
                             bool apply_chroma_lsc = true,
                             float lsc_strength = 1.0f) {
    out_w = CenterYuvStats{};
    out_t = CenterYuvStats{};
    if (!al.valid || !wide.HasValidPixels() || !tele.HasValidPixels() ||
        !detail::IsSupportedColorFormat(wide.format) || !detail::IsSupportedColorFormat(tele.format)) {
        return false;
    }

    const double a = static_cast<double>(al.affine_w2t[0]);
    const double b = static_cast<double>(al.affine_w2t[1]);
    const double c = static_cast<double>(al.affine_w2t[2]);
    const double d = static_cast<double>(al.affine_w2t[3]);
    const double e = static_cast<double>(al.affine_w2t[4]);
    const double f = static_cast<double>(al.affine_w2t[5]);
    const double det = a * e - b * d;
    if (std::fabs(det) < 1e-6) return false;
    const double inv_det = 1.0 / det;

    const int ww = wide.width, wh = wide.height;
    const int tw = tele.width, th = tele.height;
    const bool use_lsc = (tele_lsc_lut != nullptr && tele_lsc_lut->valid);
    const bool core_chroma_only = (use_lsc && !apply_chroma_lsc);
    const float inv_tw = 1.0f / static_cast<float>(std::max(1, tw - 1));
    const float inv_th = 1.0f / static_cast<float>(std::max(1, th - 1));

    // Sample Tele's central 70% ROI [15%..85%] (matching SampleCenterYuv and offline IQ ROI,
    // excluding outer 5% heavy-CRA/vignetting rim where inverse LSC gain drops below 0.65).
    const int tx0 = (tw * 15) / 100;
    const int tx1 = (tw * 85) / 100;
    const int ty0 = (th * 15) / 100;
    const int ty1 = (th * 85) / 100;
    const int step_x = std::max(2, ((tx1 - tx0) / 24) & ~1);
    const int step_y = std::max(2, ((ty1 - ty0) / 14) & ~1);
    const int w_margin_x = ww / 40;
    const int w_margin_y = wh / 40;

    double sum_wy = 0.0, sum_ty = 0.0;
    double sum_wcb = 0.0, sum_wcr = 0.0, sum_tcb = 0.0, sum_tcr = 0.0;
    double sum_nwcb = 0.0, sum_nwcr = 0.0, sum_ntcb = 0.0, sum_ntcr = 0.0;
    double sum_cwcb = 0.0, sum_cwcr = 0.0, sum_ctcb = 0.0, sum_ctcr = 0.0;
    double sum_cnwcb = 0.0, sum_cnwcr = 0.0, sum_cntcb = 0.0, sum_cntcr = 0.0;
    int pairs = 0;
    int neutral_pairs = 0;
    int core_pairs = 0;
    int core_neutral_pairs = 0;

    for (int yt = ty0; yt < ty1; yt += step_y) {
        const double py_t = static_cast<double>(yt) - f;
        const float nyt = static_cast<float>(yt) * inv_th;
        for (int xt = tx0; xt < tx1; xt += step_x) {
            const double px_t = static_cast<double>(xt) - c;
            const int xw = static_cast<int>(std::lround((e * px_t - b * py_t) * inv_det));
            const int yw = static_cast<int>(std::lround((-d * px_t + a * py_t) * inv_det));
            if (xw < w_margin_x || xw >= ww - w_margin_x || yw < w_margin_y || yw >= wh - w_margin_y) {
                continue;
            }
            int wyv = 0, wcb = 128, wcr = 128;
            int tyv = 0, tcb = 128, tcr = 128;
            if (!detail::SamplePixelYuv(wide, xw, yw, wyv, wcb, wcr) ||
                !detail::SamplePixelYuv(tele, xt, yt, tyv, tcb, tcr)) {
                continue;
            }
            // Exclude clipped lights/deep shadows and strong near-field parallax edge outliers
            if (wyv < 24 || wyv > 235 || tyv < 24 || tyv > 235) continue;
            if (std::abs(tyv - wyv) > 65) continue;

            const float nxt = static_cast<float>(xt) * inv_tw;
            int tyv_c = tyv;
            if (use_lsc) {
                if (apply_chroma_lsc) {
                    ColorShadingCorrector::CorrectYuvSampleFast(*tele_lsc_lut, nxt, nyt, tyv_c, tcb, tcr, lsc_strength);
                } else {
                    int lsc_y = tyv, lsc_cb = tcb, lsc_cr = tcr;
                    ColorShadingCorrector::CorrectYuvSampleFast(*tele_lsc_lut, nxt, nyt, lsc_y, lsc_cb, lsc_cr, lsc_strength);
                    tyv_c = lsc_y;
                }
            }

            sum_wy += static_cast<double>(wyv);
            sum_ty += static_cast<double>(tyv_c);
            sum_wcb += static_cast<double>(wcb);
            sum_wcr += static_cast<double>(wcr);
            sum_tcb += static_cast<double>(tcb);
            sum_tcr += static_cast<double>(tcr);
            ++pairs;

            // Judge physical surface neutrality strictly from Master (Wide), which is already
            // white-balanced; rejecting Tele pixels with |tcb-128|>24 would blind 3A-Sync to the
            // exact neutral surfaces when Tele has a strong initial color cast!
            const bool is_neutral =
                (wyv >= 45 && wyv <= 230 &&
                 std::abs(wcb - 128) <= 24 && std::abs(wcr - 128) <= 24);
            if (is_neutral) {
                sum_nwcb += static_cast<double>(wcb);
                sum_nwcr += static_cast<double>(wcr);
                sum_ntcb += static_cast<double>(tcb);
                sum_ntcr += static_cast<double>(tcr);
                ++neutral_pairs;
            }
            if (core_chroma_only && nxt >= 0.25f && nxt <= 0.75f && nyt >= 0.25f && nyt <= 0.75f) {
                sum_cwcb += static_cast<double>(wcb);
                sum_cwcr += static_cast<double>(wcr);
                sum_ctcb += static_cast<double>(tcb);
                sum_ctcr += static_cast<double>(tcr);
                ++core_pairs;
                if (is_neutral) {
                    sum_cnwcb += static_cast<double>(wcb);
                    sum_cnwcr += static_cast<double>(wcr);
                    sum_cntcb += static_cast<double>(tcb);
                    sum_cntcr += static_cast<double>(tcr);
                    ++core_neutral_pairs;
                }
            }
        }
    }

    if (pairs < 36) return false;
    out_w.valid = true;
    out_t.valid = true;
    out_w.mean_y = static_cast<float>(sum_wy / static_cast<double>(pairs));
    out_t.mean_y = static_cast<float>(sum_ty / static_cast<double>(pairs));
    if (core_chroma_only && core_neutral_pairs >= 10) {
        out_w.mean_cb = static_cast<float>(sum_cnwcb / static_cast<double>(core_neutral_pairs));
        out_w.mean_cr = static_cast<float>(sum_cnwcr / static_cast<double>(core_neutral_pairs));
        out_t.mean_cb = static_cast<float>(sum_cntcb / static_cast<double>(core_neutral_pairs));
        out_t.mean_cr = static_cast<float>(sum_cntcr / static_cast<double>(core_neutral_pairs));
    } else if (core_chroma_only && core_pairs >= 16) {
        out_w.mean_cb = static_cast<float>(sum_cwcb / static_cast<double>(core_pairs));
        out_w.mean_cr = static_cast<float>(sum_cwcr / static_cast<double>(core_pairs));
        out_t.mean_cb = static_cast<float>(sum_ctcb / static_cast<double>(core_pairs));
        out_t.mean_cr = static_cast<float>(sum_ctcr / static_cast<double>(core_pairs));
    } else if (neutral_pairs >= 14) {
        out_w.mean_cb = static_cast<float>(sum_nwcb / static_cast<double>(neutral_pairs));
        out_w.mean_cr = static_cast<float>(sum_nwcr / static_cast<double>(neutral_pairs));
        out_t.mean_cb = static_cast<float>(sum_ntcb / static_cast<double>(neutral_pairs));
        out_t.mean_cr = static_cast<float>(sum_ntcr / static_cast<double>(neutral_pairs));
    } else {
        out_w.mean_cb = static_cast<float>(sum_wcb / static_cast<double>(pairs));
        out_w.mean_cr = static_cast<float>(sum_wcr / static_cast<double>(pairs));
        out_t.mean_cb = static_cast<float>(sum_tcb / static_cast<double>(pairs));
        out_t.mean_cr = static_cast<float>(sum_tcr / static_cast<double>(pairs));
    }
    return true;
}

}  // namespace

uint64_t ThreeASyncController::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

ThreeASyncController::ThreeASyncController(std::shared_ptr<ports::ICameraSource> slave_source,
                                           domain::ThreeASyncMode initial_mode)
    : slave_source_(std::move(slave_source)), mode_(initial_mode) {
    stats_.mode = initial_mode;
    stats_.hw_control_supported = (slave_source_ && slave_source_->Supports3AControl());
}

void ThreeASyncController::SetMasterSource(std::shared_ptr<ports::ICameraSource> master_source) {
    std::lock_guard<std::mutex> lock(mtx_);
    master_source_ = std::move(master_source);
}

void ThreeASyncController::RecordFrame3ALocked(domain::CameraId cam,
                                               uint64_t seq,
                                               const domain::FrameMetadata& meta,
                                               float mean_y) {
    if (meta.exposure_ns == 0ULL || meta.analog_gain <= 0.01f) {
        return;
    }
    constexpr double kAlpha = 0.25;
    if (!last_valid_3a_.valid || last_valid_3a_.source_cam != cam) {
        last_valid_3a_.valid = true;
        last_valid_3a_.source_cam = cam;
        last_valid_3a_.seq = seq;
        last_valid_3a_.exposure_ns = meta.exposure_ns;
        last_valid_3a_.analog_gain = meta.analog_gain;
        last_valid_3a_.isp_digital_gain = std::max(1.0f, meta.isp_digital_gain);
        if (meta.awb_valid) {
            for (int i = 0; i < 4; ++i) last_valid_3a_.awb_gains[i] = meta.awb_gains[i];
            last_valid_3a_.awb_valid = true;
        }
        if (meta.ccm_valid) {
            for (int i = 0; i < 9; ++i) last_valid_3a_.ccm[i] = meta.ccm[i];
            last_valid_3a_.ccm_valid = true;
        }
        if (mean_y > 5.0f) {
            last_valid_3a_.mean_y = mean_y;
        }
        return;
    }
    // Frame(N) temporally smoothed from Frame(N-1)
    last_valid_3a_.seq = seq;
    last_valid_3a_.exposure_ns = static_cast<uint64_t>(
        (1.0 - kAlpha) * static_cast<double>(last_valid_3a_.exposure_ns) +
        kAlpha * static_cast<double>(meta.exposure_ns));
    last_valid_3a_.analog_gain = static_cast<float>(
        (1.0 - kAlpha) * last_valid_3a_.analog_gain + kAlpha * meta.analog_gain);
    last_valid_3a_.isp_digital_gain = static_cast<float>(
        (1.0 - kAlpha) * last_valid_3a_.isp_digital_gain +
        kAlpha * std::max(1.0f, meta.isp_digital_gain));
    if (meta.awb_valid) {
        for (int i = 0; i < 4; ++i) {
            last_valid_3a_.awb_gains[i] = static_cast<float>(
                (1.0 - kAlpha) * last_valid_3a_.awb_gains[i] + kAlpha * meta.awb_gains[i]);
        }
        last_valid_3a_.awb_valid = true;
    }
    if (meta.ccm_valid) {
        for (int i = 0; i < 9; ++i) {
            last_valid_3a_.ccm[i] = static_cast<float>(
                (1.0 - kAlpha) * last_valid_3a_.ccm[i] + kAlpha * meta.ccm[i]);
        }
        last_valid_3a_.ccm_valid = true;
    }
    if (mean_y > 5.0f) {
        last_valid_3a_.mean_y = static_cast<float>((1.0 - kAlpha) * last_valid_3a_.mean_y + kAlpha * mean_y);
    }
}

void ThreeASyncController::RecordFrame3A(domain::CameraId cam,
                                         uint64_t seq,
                                         const domain::FrameMetadata& meta,
                                         float mean_y) {
    std::lock_guard<std::mutex> lock(mtx_);
    RecordFrame3ALocked(cam, seq, meta, mean_y);
}

domain::Frame3ASnapshot ThreeASyncController::GetLastValid3A() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return last_valid_3a_;
}

bool ThreeASyncController::BuildCrossCameraSeed(domain::CameraId target_cam,
                                                domain::Sensor3AControl& out_seed) const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (mode_.load(std::memory_order_relaxed) == domain::ThreeASyncMode::OFF) {
        return false;
    }
    if (!last_valid_3a_.valid) {
        return false;  // Cold boot first stream: let sensor Auto-3A converge freely
    }

    auto target_src = (target_cam == domain::CameraId::WIDE) ? master_source_ : slave_source_;
    auto peer_src = (target_cam == domain::CameraId::WIDE) ? slave_source_ : master_source_;
    domain::Sensor3ACapability cap{};
    if (target_src && target_src->IsOpen()) {
        cap = target_src->Get3ACapability();
    } else if (peer_src && peer_src->IsOpen()) {
        // Unopened cold-start sensor has not queried real HW gain_range yet (e.g. default 16.0x vs
        // real 10.625x); borrow currently open peer's HW capability prior (re-clamped in Open()).
        cap = peer_src->Get3ACapability();
    } else if (target_src) {
        cap = target_src->Get3ACapability();
    }
    if (cap.max_exp_ns <= cap.min_exp_ns) {
        cap.min_exp_ns = 100000ULL;
        cap.max_exp_ns = 16000000ULL;
        cap.min_gain = 1.0f;
        cap.max_gain = 10.625f;
        cap.min_isp_gain = 1.0f;
        cap.max_isp_gain = 8.0f;
    }

    const double src_et = static_cast<double>(last_valid_3a_.exposure_ns) *
                          static_cast<double>(std::max(0.5f, last_valid_3a_.analog_gain)) *
                          static_cast<double>(std::max(1.0f, last_valid_3a_.isp_digital_gain));
    double tgt_et = src_et;
    float r_scale = 1.0f;
    float b_scale = 1.0f;

    if (target_cam == domain::CameraId::TELE && last_valid_3a_.source_cam == domain::CameraId::WIDE) {
        tgt_et = src_et * static_cast<double>(ClampVal(sens_ratio_, 0.25f, 4.0f));
        r_scale = wb_trim_r_;
        b_scale = wb_trim_b_;
    } else if (target_cam == domain::CameraId::WIDE && last_valid_3a_.source_cam == domain::CameraId::TELE) {
        tgt_et = src_et / static_cast<double>(ClampVal(sens_ratio_, 0.25f, 4.0f));
        r_scale = 1.0f / std::max(kWbTrimMin, wb_trim_r_);
        b_scale = 1.0f / std::max(kWbTrimMin, wb_trim_b_);
    }

    uint64_t tgt_exp = 10000000ULL;
    float tgt_gain = 1.0f;
    float tgt_isp = 1.0f;
    AllocateExposureAndGain(tgt_et, last_valid_3a_.exposure_ns, cap,
                            prefer_exp_over_isp_gain_.load(std::memory_order_relaxed),
                            tgt_exp, tgt_gain, tgt_isp);

    out_seed = domain::Sensor3AControl{};
    out_seed.manual_ae = true;
    out_seed.exposure_ns = tgt_exp;
    out_seed.analog_gain = tgt_gain;
    out_seed.isp_digital_gain = tgt_isp;

    const bool want_awb =
        (mode_.load(std::memory_order_relaxed) == domain::ThreeASyncMode::MASTER_SLAVE_ALL) &&
        last_valid_3a_.awb_valid;
    out_seed.manual_awb = want_awb;
    if (want_awb) {
        out_seed.awb_gains[0] = ClampVal(last_valid_3a_.awb_gains[0] * r_scale, 0.5f, 8.0f);
        out_seed.awb_gains[1] = last_valid_3a_.awb_gains[1];
        out_seed.awb_gains[2] = last_valid_3a_.awb_gains[2];
        out_seed.awb_gains[3] = ClampVal(last_valid_3a_.awb_gains[3] * b_scale, 0.5f, 8.0f);
        if (target_cam == domain::CameraId::TELE) {
            const float sat_gain = slave_sat_gain_.load(std::memory_order_relaxed);
            if (has_tele_cal_ccm_) {
                out_seed.apply_ccm = true;
                ApplySaturationToCcm(tele_cal_ccm_, sat_gain, out_seed.ccm);
            } else if (last_valid_3a_.ccm_valid) {
                out_seed.apply_ccm = true;
                ApplySaturationToCcm(last_valid_3a_.ccm, sat_gain, out_seed.ccm);
            } else if (tele_self_ccm_initialized_) {
                out_seed.apply_ccm = true;
                ApplySaturationToCcm(tele_self_ccm_, sat_gain, out_seed.ccm);
            } else {
                out_seed.apply_ccm = false;
            }
        } else {
            out_seed.apply_ccm = last_valid_3a_.ccm_valid;
            for (int i = 0; i < 9; ++i) out_seed.ccm[i] = last_valid_3a_.ccm[i];
        }
    }
    return true;
}

CamResult ThreeASyncController::UpdateStandaloneTele3A(const domain::FrameBuffer& tele_frame,
                                                       const ColorShadingCorrector* tele_lsc) {
    CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "3A::UpdateStandaloneTele");
    if (!tele_frame.HasValidPixels() || !detail::IsSupportedColorFormat(tele_frame.format)) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    const auto lsc_lut = (tele_lsc && tele_lsc->IsActive()) ? tele_lsc->AcquireActiveLut() : nullptr;
    const CenterYuvStats ty = SampleCenterYuv(tele_frame, lsc_lut.get(), /*apply_chroma_lsc=*/false);
    RecordFrame3A(domain::CameraId::TELE, tele_frame.seq, tele_frame.meta, ty.valid ? ty.mean_y : -1.0f);

    if (!slave_source_ || !slave_source_->Supports3AControl()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (mode_.load(std::memory_order_relaxed) == domain::ThreeASyncMode::OFF) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    const uint64_t now_us = SteadyNowUs();
    domain::Sensor3AControl next_ctrl{};
    bool should_apply = false;
    float y_err = 0.0f;
    float cb_err = 0.0f;
    float cr_err = 0.0f;

    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!standalone_tele_relay_ || !hw_locked_ || aeb_suspended_ || !ty.valid) {
            return CAM_RESULT_SCENE_NOT_MATCHED;
        }
        if (last_standalone_ts_us_ > 0ULL && (now_us - last_standalone_ts_us_) < kFeedbackSettleUs) {
            return CAM_RESULT_SUCCESS;
        }
        last_standalone_ts_us_ = now_us;

        next_ctrl = last_applied_;
        domain::Sensor3ACapability cap = slave_source_->Get3ACapability();
        if (cap.max_exp_ns <= cap.min_exp_ns) {
            cap.min_exp_ns = 100000ULL;
            cap.max_exp_ns = 16000000ULL;
            cap.min_gain = 1.0f;
            cap.max_gain = 10.625f;
            cap.min_isp_gain = 1.0f;
            cap.max_isp_gain = 8.0f;
        }
        if (tele_frame.meta.frame_duration_ns > 500000ULL) {
            const uint64_t period_cap = tele_frame.meta.frame_duration_ns - 500000ULL;
            if (cap.max_exp_ns > period_cap) {
                cap.max_exp_ns = std::max(cap.min_exp_ns, period_cap);
            }
        }

        // 1. Smooth Frame(N-1)->Frame(N) AE relay tracking target brightness without dropping EV
        y_err = standalone_target_y_ - ty.mean_y;
        if (std::fabs(y_err) > 5.0f && ty.mean_y > 8.0f) {
            const double cur_et = static_cast<double>(next_ctrl.exposure_ns) *
                                  static_cast<double>(std::max(0.5f, next_ctrl.analog_gain)) *
                                  static_cast<double>(std::max(1.0f, next_ctrl.isp_digital_gain));
            const double desired_ratio = ClampVal(
                static_cast<double>(standalone_target_y_) / static_cast<double>(ty.mean_y), 0.85, 1.18);
            const double max_step = std::exp2(static_cast<double>(std::min(0.15f, max_slew_ev_per_step_)));
            const double step_ratio = ClampVal(1.0 + 0.35 * (desired_ratio - 1.0),
                                               1.0 / max_step, max_step);
            const double tgt_et = cur_et * step_ratio;
            uint64_t tgt_exp = 10000000ULL;
            float tgt_gain = 1.0f;
            float tgt_isp = 1.0f;
            AllocateExposureAndGain(tgt_et, next_ctrl.exposure_ns, cap,
                                    prefer_exp_over_isp_gain_.load(std::memory_order_relaxed),
                                    tgt_exp, tgt_gain, tgt_isp);
            next_ctrl.exposure_ns = tgt_exp;
            next_ctrl.analog_gain = tgt_gain;
            next_ctrl.isp_digital_gain = tgt_isp;
            should_apply = true;
        }

        // 2. Gentle LSC-corrected neutral-pixel AWB tracking (keeps Wide's clean CCM locked,
        //    bounded within +/-18% of synced WB so raw 3.6mm CRA shading can NEVER pull it dark-red!)
        cb_err = ty.mean_cb - 128.0f;
        cr_err = ty.mean_cr - 128.0f;
        if (next_ctrl.manual_awb && (std::fabs(cb_err) > 5.0f || std::fabs(cr_err) > 5.0f)) {
            if (std::fabs(cr_err) > 5.0f) {
                const float r_step = ClampVal(1.0f - 0.005f * cr_err, 0.985f, 1.015f);
                const float lo_r = standalone_base_awb_[0] * 0.85f;
                const float hi_r = standalone_base_awb_[0] * 1.18f;
                next_ctrl.awb_gains[0] = ClampVal(next_ctrl.awb_gains[0] * r_step, lo_r, hi_r);
                should_apply = true;
            }
            if (std::fabs(cb_err) > 5.0f) {
                const float b_step = ClampVal(1.0f - 0.005f * cb_err, 0.985f, 1.015f);
                const float lo_b = standalone_base_awb_[3] * 0.85f;
                const float hi_b = standalone_base_awb_[3] * 1.18f;
                next_ctrl.awb_gains[3] = ClampVal(next_ctrl.awb_gains[3] * b_step, lo_b, hi_b);
                should_apply = true;
            }
        }
        if (should_apply) {
            next_ctrl.seq_id = ++ctrl_seq_;
        }
    }

    if (!should_apply) return CAM_RESULT_SUCCESS;

    CamResult res = slave_source_->Apply3AControl(next_ctrl);
    if (CAM_SUCCEEDED(res)) {
        std::lock_guard<std::mutex> lock(mtx_);
        last_applied_ = next_ctrl;
        last_apply_ts_us_ = SteadyNowUs();
        ++stats_.sync_updates;
        UMD_LOG_VERBOSE(UMD_LOG_3A_SYNC,
                        "SINGLE_TELE relay 3A #%llu: exp=%.2fms g=%.2fx isp=%.2fx awb=(%.2f,%.2f) yErr=%+.1f cb=%+.1f cr=%+.1f",
                        static_cast<unsigned long long>(next_ctrl.seq_id),
                        static_cast<double>(next_ctrl.exposure_ns) / 1e6,
                        next_ctrl.analog_gain, next_ctrl.isp_digital_gain,
                        next_ctrl.awb_gains[0], next_ctrl.awb_gains[3],
                        static_cast<double>(y_err), static_cast<double>(cb_err), static_cast<double>(cr_err));
    }
    return res;
}

CamResult ThreeASyncController::SetMode(domain::ThreeASyncMode mode) {
    domain::ThreeASyncMode prev = domain::ThreeASyncMode::OFF;
    bool unlock_standalone = false;
    domain::Sensor3AControl unlock_ctrl{};
    {
        std::lock_guard<std::mutex> lock(mtx_);
        prev = mode_.exchange(mode, std::memory_order_acq_rel);
        stats_.mode = mode;
        if (prev != mode) {
            // Reset EMA & CCM history on every mode switch (OFF <-> MASTER_SLAVE_*) so stale
            // illuminant state never causes drift, while PRESERVING learned physical optical-path
            // ratios (sens_ratio_ AND wb_trim_r_/b_) so OFF -> MASTER_SLAVE_ALL re-engages on
            // Frame 0 with zero brightness flash and zero purple overshoot!
            ema_initialized_ = false;
            ccm_initialized_ = false;
            last_apply_ts_us_ = 0;
            last_feedback_ts_us_ = 0;
            unconverged_frames_ = 0;
            if (mode == domain::ThreeASyncMode::OFF) {
                tele_self_ccm_initialized_ = false;
                auto_wb_ratio_valid_ = false;
                if (standalone_tele_relay_ && hw_locked_) {
                    unlock_standalone = true;
                    unlock_ctrl = last_applied_;
                    unlock_ctrl.manual_ae = false;
                    unlock_ctrl.manual_awb = false;
                    unlock_ctrl.apply_ccm = false;
                    standalone_tele_relay_ = false;
                    hw_locked_ = false;
                }
            } else if (mode == domain::ThreeASyncMode::MASTER_SLAVE_ALL) {
                // First-frame wb_trim priority:
                //   1) Already-converged physical wb_trim (wb_trim_learned_),
                //   2) Explicit calibrated prior (has_initial_wb_trim_),
                //   3) Live Tele/Wide Auto-AWB ratio observed in OFF/AE (auto_wb_ratio_valid_),
                //   4) Immediate Frame-0 live ratio computation in ComputeMasterDecision().
                if (!wb_trim_learned_) {
                    if (has_initial_wb_trim_) {
                        wb_trim_r_ = ClampVal(initial_wb_trim_r_, kWbTrimMin, kWbTrimMax);
                        wb_trim_b_ = ClampVal(initial_wb_trim_b_, kWbTrimMin, kWbTrimMax);
                    } else if (auto_wb_ratio_valid_) {
                        wb_trim_r_ = ClampVal(auto_wb_ratio_r_, kWbTrimMin, kWbTrimMax);
                        wb_trim_b_ = ClampVal(auto_wb_ratio_b_, kWbTrimMin, kWbTrimMax);
                    } else {
                        wb_trim_r_ = 1.0f;
                        wb_trim_b_ = 1.0f;
                    }
                }
                stats_.wb_trim_r = wb_trim_r_;
                stats_.wb_trim_b = wb_trim_b_;
            } else {
                tele_self_ccm_initialized_ = false;
                auto_wb_ratio_valid_ = false;
            }
        }
    }
    if (unlock_standalone && slave_source_ && slave_source_->Supports3AControl()) {
        (void)slave_source_->Apply3AControl(unlock_ctrl);
    }
    UMD_LOG(UMD_LOG_3A_SYNC, "3A Sync mode changed: %s -> %s (hw_supported=%d)",
            domain::ThreeASyncModeToStr(prev), domain::ThreeASyncModeToStr(mode),
            (slave_source_ && slave_source_->Supports3AControl()) ? 1 : 0);
    return CAM_RESULT_SUCCESS;
}

domain::ThreeASyncMode ThreeASyncController::GetMode() const noexcept {
    return mode_.load(std::memory_order_acquire);
}

void ThreeASyncController::SetMaxSlewEvPerStep(float max_ev) {
    std::lock_guard<std::mutex> lock(mtx_);
    max_slew_ev_per_step_ = ClampVal(max_ev, 0.05f, 2.0f);
    stats_.max_slew_ev_per_step = max_slew_ev_per_step_;
    UMD_LOG(UMD_LOG_3A_SYNC, "3A Sync slew-rate damping set to %.2f EV/step",
            static_cast<double>(max_slew_ev_per_step_));
}

void ThreeASyncController::SetInitialSensRatio(float ratio) {
    if (ratio < 0.25f || ratio > 4.0f) return;
    std::lock_guard<std::mutex> lock(mtx_);
    if (!sens_ratio_learned_) {
        sens_ratio_ = ClampVal(ratio, 0.25f, 4.0f);
        stats_.sens_ratio = sens_ratio_;
        UMD_LOG(UMD_LOG_3A_SYNC, "3A Sync pre-seeded initial sens_ratio=%.2f",
                static_cast<double>(sens_ratio_));
    }
}

void ThreeASyncController::SetExpectedFovScale(float scale) noexcept {
    if (scale < 1.0f || scale > 10.0f) return;
    expected_fov_scale_.store(ClampVal(scale, 1.0f, 10.0f), std::memory_order_relaxed);
}

void ThreeASyncController::SetInitialWbTrim(float r_trim, float b_trim) {
    if (r_trim < kWbTrimMin || r_trim > kWbTrimMax || b_trim < kWbTrimMin || b_trim > kWbTrimMax) {
        return;
    }
    std::lock_guard<std::mutex> lock(mtx_);
    initial_wb_trim_r_ = ClampVal(r_trim, kWbTrimMin, kWbTrimMax);
    initial_wb_trim_b_ = ClampVal(b_trim, kWbTrimMin, kWbTrimMax);
    has_initial_wb_trim_ = true;
    if (!wb_trim_learned_) {
        wb_trim_r_ = initial_wb_trim_r_;
        wb_trim_b_ = initial_wb_trim_b_;
        stats_.wb_trim_r = wb_trim_r_;
        stats_.wb_trim_b = wb_trim_b_;
        UMD_LOG(UMD_LOG_3A_SYNC, "3A Sync pre-seeded initial wb_trim=(R=%.3f, B=%.3f)",
                static_cast<double>(wb_trim_r_), static_cast<double>(wb_trim_b_));
    }
}

void ThreeASyncController::SetPreferExposureOverIspGain(bool enable) {
    const bool prev = prefer_exp_over_isp_gain_.exchange(enable, std::memory_order_relaxed);
    if (prev != enable) {
        UMD_LOG(UMD_LOG_3A_SYNC, "3A Sync photon-first exposure over ISP digital gain: %s",
                enable ? "ENABLED" : "DISABLED");
    }
}

void ThreeASyncController::SetSlaveSaturationGain(float sat_gain) {
    const float clamped = ClampVal(sat_gain, 0.70f, 1.50f);
    const float prev = slave_sat_gain_.exchange(clamped, std::memory_order_relaxed);
    if (std::fabs(prev - clamped) >= 0.01f) {
        UMD_LOG(UMD_LOG_3A_SYNC, "3A Sync Slave HW CCM saturation gain set to %.2f (0%% CPU)",
                static_cast<double>(clamped));
    }
}

void ThreeASyncController::SetTeleCalibratedCcm(const float ccm[9], bool enable) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (enable && ccm != nullptr) {
        for (int i = 0; i < 9; ++i) tele_cal_ccm_[i] = ccm[i];
        has_tele_cal_ccm_ = true;
    } else {
        has_tele_cal_ccm_ = false;
    }
}

bool ThreeASyncController::HasTeleCalibratedCcm() const noexcept {
    std::lock_guard<std::mutex> lock(mtx_);
    return has_tele_cal_ccm_;
}

bool ThreeASyncController::IsAwbRampActive() const noexcept {
    return false;
}

void ThreeASyncController::ApplySaturationToCcm(const float in_ccm[9],
                                                float sat_gain,
                                                float out_ccm[9]) noexcept {
    if (std::fabs(sat_gain - 1.0f) < 0.005f) {
        for (int i = 0; i < 9; ++i) out_ccm[i] = in_ccm[i];
        return;
    }
    // Neutral-gray-preserving Rec.601 RGB saturation matrix S(s), composed as out = S(s) * in_ccm
    const float s = ClampVal(sat_gain, 0.70f, 1.50f);
    const float oms = 1.0f - s;
    const float lr = 0.299f * oms;
    const float lg = 0.587f * oms;
    const float lb = 0.114f * oms;
    const float S[9] = {
        lr + s, lg,     lb,
        lr,     lg + s, lb,
        lr,     lg,     lb + s
    };
    float tmp[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            tmp[r * 3 + c] = S[r * 3 + 0] * in_ccm[0 * 3 + c] +
                             S[r * 3 + 1] * in_ccm[1 * 3 + c] +
                             S[r * 3 + 2] * in_ccm[2 * 3 + c];
        }
    }
    for (int i = 0; i < 9; ++i) out_ccm[i] = tmp[i];
}

void ThreeASyncController::AllocateExposureAndGain(double target_et,
                                                   uint64_t preferred_exp_ns,
                                                   const domain::Sensor3ACapability& cap,
                                                   bool prefer_exp_over_isp,
                                                   uint64_t& out_exp_ns,
                                                   float& out_gain,
                                                   float& out_isp_gain) noexcept {
    const float safe_min_g = std::max(0.01f, cap.min_gain);
    const float safe_max_g = std::max(safe_min_g, cap.max_gain);
    const float safe_min_isp = std::max(1.0f, cap.min_isp_gain);
    const float safe_max_isp = std::max(safe_min_isp, cap.max_isp_gain);
    const uint64_t safe_min_exp = std::max<uint64_t>(1ULL, cap.min_exp_ns);
    const uint64_t safe_max_exp = std::max(safe_min_exp, cap.max_exp_ns);

    uint64_t tgt_exp = ClampVal(preferred_exp_ns, safe_min_exp, safe_max_exp);
    double rem_gain = target_et / static_cast<double>(tgt_exp);
    if (rem_gain < static_cast<double>(safe_min_g)) {
        // Sensor/lens brighter than preferred exposure: shorten exposure first
        tgt_exp = ClampVal(static_cast<uint64_t>(target_et / static_cast<double>(safe_min_g)),
                           safe_min_exp, safe_max_exp);
        rem_gain = target_et / static_cast<double>(tgt_exp);
    } else if (prefer_exp_over_isp && rem_gain > static_cast<double>(safe_max_g)) {
        // Photon-first allocation (cross-sensor compatible): once analog gain reaches this
        // sensor's own cap.max_gain, consume available FPS frame-duration exposure headroom
        // BEFORE spilling into noisy RAW/ISP digital gain!
        tgt_exp = ClampVal(static_cast<uint64_t>(target_et / static_cast<double>(safe_max_g)),
                           safe_min_exp, safe_max_exp);
        rem_gain = target_et / static_cast<double>(tgt_exp);
    } else if (rem_gain > static_cast<double>(safe_max_g) * static_cast<double>(safe_max_isp)) {
        tgt_exp = ClampVal(static_cast<uint64_t>(target_et / static_cast<double>(safe_max_g)),
                           safe_min_exp, safe_max_exp);
        rem_gain = target_et / static_cast<double>(tgt_exp);
    }

    out_exp_ns = tgt_exp;
    out_gain = ClampVal(static_cast<float>(rem_gain), safe_min_g, safe_max_g);
    out_isp_gain = ClampVal(static_cast<float>(rem_gain / static_cast<double>(std::max(0.01f, out_gain))),
                            safe_min_isp, safe_max_isp);
}

float ThreeASyncController::ComputeCeilingIspGainComp(float current_isp_gain,
                                                      float wide_mean_y,
                                                      float tele_mean_y,
                                                      const domain::Sensor3ACapability& cap,
                                                      float max_step_ev) noexcept {
    const float safe_min_isp = std::max(1.0f, cap.min_isp_gain);
    const float safe_max_isp = std::max(safe_min_isp, cap.max_isp_gain);
    const float base_isp = ClampVal(current_isp_gain, safe_min_isp, safe_max_isp);
    if (wide_mean_y <= 15.0f || tele_mean_y <= 15.0f || (wide_mean_y - tele_mean_y) <= 1.5f) {
        return base_isp;
    }
    const float wy_lin = std::max(8.0f, wide_mean_y - 16.0f);
    const float ty_lin = std::max(8.0f, tele_mean_y - 16.0f);
    const float y_ratio = ClampVal(wy_lin / ty_lin, 1.0f, 1.90f);
    // Gamma-aware linear exposure ratio (effective ISP tone curve gamma ~1.6)
    const float linear_boost = std::pow(y_ratio, 1.6f);
    const float max_step = static_cast<float>(
        std::exp2(static_cast<double>(ClampVal(max_step_ev, 0.05f, 1.0f))));
    const float damped_boost = ClampVal(1.0f + 0.65f * (linear_boost - 1.0f), 1.0f, max_step);
    return ClampVal(base_isp * damped_boost, safe_min_isp, safe_max_isp);
}

void ThreeASyncController::SetAebSuspended(bool suspended) {
    std::lock_guard<std::mutex> lock(mtx_);
    aeb_suspended_ = suspended;
    if (!suspended) {
        // Hold Slave 3A steady for 250ms post-AEB while Master sensor I2C & ISP settle back to 0EV
        aeb_resume_ts_us_ = SteadyNowUs() + 250000ULL;
    }
}

void ThreeASyncController::PreparePowerModeTransition(domain::SensorPowerMode target_mode) {
    if (target_mode == domain::SensorPowerMode::SINGLE_TELE) {
        if (!slave_source_) return;
        const bool sync_on = (mode_.load(std::memory_order_relaxed) != domain::ThreeASyncMode::OFF);
        bool keep_relay = false;
        float tgt_y = 122.0f;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (sync_on && hw_locked_ && last_applied_.manual_ae) {
                // Continuous 3A Relay: DO NOT unlock Tele to raw Argus Auto-AWB (which gets
                // corrupted by pre-LSC 3.6mm pink edge shading and drops isp_digital_gain!).
                // Instead, inherit previous synced AE+AWB+CCM on Frame #1 and track smoothly.
                standalone_tele_relay_ = true;
                standalone_target_y_ = ClampVal(last_valid_3a_.valid ? last_valid_3a_.mean_y : 122.0f,
                                                75.0f, 165.0f);
                for (int i = 0; i < 4; ++i) standalone_base_awb_[i] = last_applied_.awb_gains[i];
                last_standalone_ts_us_ = SteadyNowUs();
                tgt_y = standalone_target_y_;
                keep_relay = true;
            }
        }
        if (keep_relay) {
            domain::Sensor3AControl seed{};
            if (BuildCrossCameraSeed(domain::CameraId::TELE, seed)) {
                slave_source_->SetInitial3ASeed(seed, true);
            }
            UMD_LOG(UMD_LOG_3A_SYNC,
                    "Entering SINGLE_TELE continuous 3A relay (inheriting AE+AWB+CCM from previous frame, targetY=%.1f)",
                    static_cast<double>(tgt_y));
            return;
        }
        // Only unlock to raw standalone AUTO 3A when 3A Sync is OFF or never locked
        slave_source_->SetInitial3ASeed(domain::Sensor3AControl{}, false);
        bool was_locked = false;
        domain::Sensor3AControl unlock{};
        {
            std::lock_guard<std::mutex> lock(mtx_);
            was_locked = hw_locked_;
            unlock = last_applied_;
            unlock.manual_ae = false;
            unlock.manual_awb = false;
            unlock.apply_ccm = false;
            hw_locked_ = false;
            standalone_tele_relay_ = false;
            ema_initialized_ = false;
            last_apply_ts_us_ = 0;
            last_feedback_ts_us_ = 0;
        }
        if (was_locked && slave_source_->Supports3AControl()) {
            (void)slave_source_->Apply3AControl(unlock);
            UMD_LOG(UMD_LOG_3A_SYNC, "Unlocked TELE to standalone AUTO 3A for SINGLE_TELE mode");
        }
    } else if (target_mode == domain::SensorPowerMode::DUAL_SYNC ||
               target_mode == domain::SensorPowerMode::WARMUP_TELE ||
               target_mode == domain::SensorPowerMode::WARMUP_WIDE ||
               target_mode == domain::SensorPowerMode::SINGLE_WIDE) {
        // Bidirectional cross-camera first-frame Shadow 3A seed:
        //  - Waking TELE (1x->8x): seed from WIDE's live 3A (x sens_ratio, wb_trim, CCM)
        //  - Waking WIDE (8x->1x): seed from TELE's live 3A (/ sens_ratio, wb_trim, CCM)
        if (slave_source_ && !slave_source_->IsOpen() &&
            (target_mode == domain::SensorPowerMode::DUAL_SYNC ||
             target_mode == domain::SensorPowerMode::WARMUP_TELE)) {
            domain::Sensor3AControl seed{};
            if (BuildCrossCameraSeed(domain::CameraId::TELE, seed)) {
                slave_source_->SetInitial3ASeed(seed, true);
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    pending_slave_seed_ = seed;
                    slave_seeded_pending_ = true;
                }
                UMD_LOG(UMD_LOG_3A_SYNC,
                        "Shadow 3A pre-seeded TELE before wake: exp=%.2fms gain=%.2fx isp=%.2fx awb=(%.2f,%.2f) ccm=%d",
                        static_cast<double>(seed.exposure_ns) / 1e6,
                        static_cast<double>(seed.analog_gain),
                        static_cast<double>(seed.isp_digital_gain),
                        static_cast<double>(seed.awb_gains[0]),
                        static_cast<double>(seed.awb_gains[3]),
                        seed.apply_ccm ? 1 : 0);
            }
        }
        if (master_source_ && !master_source_->IsOpen() &&
            (target_mode == domain::SensorPowerMode::DUAL_SYNC ||
             target_mode == domain::SensorPowerMode::WARMUP_WIDE ||
             target_mode == domain::SensorPowerMode::SINGLE_WIDE)) {
            domain::Sensor3AControl wseed{};
            if (BuildCrossCameraSeed(domain::CameraId::WIDE, wseed)) {
                master_source_->SetInitial3ASeed(wseed, true);
                std::lock_guard<std::mutex> lock(mtx_);
                pending_master_seed_ = wseed;
                master_seeded_locked_ = true;
            }
        }
    }
}

void ThreeASyncController::OnPowerModeChanged(domain::SensorPowerMode new_mode) {
    bool release_master_seed = false;
    domain::Sensor3AControl master_seed_copy{};
    bool committed_slave_seed = false;
    domain::Sensor3AControl committed_seed_copy{};
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (new_mode == domain::SensorPowerMode::SINGLE_WIDE) {
            hw_locked_ = false;
            slave_seeded_pending_ = false;
            wake_fast_converge_until_us_ = 0ULL;
            standalone_tele_relay_ = false;
            last_apply_ts_us_ = 0;
            last_feedback_ts_us_ = 0;
            unconverged_frames_ = 0;
            release_master_seed = master_seeded_locked_;
            master_seed_copy = pending_master_seed_;
            master_seeded_locked_ = false;
        } else if (new_mode == domain::SensorPowerMode::DUAL_SYNC) {
            standalone_tele_relay_ = false;
            unconverged_frames_ = 0;
            release_master_seed = master_seeded_locked_;
            master_seed_copy = pending_master_seed_;
            master_seeded_locked_ = false;

            const bool sync_active =
                (mode_.load(std::memory_order_relaxed) != domain::ThreeASyncMode::OFF);
            const bool slave_live = (slave_source_ && slave_source_->IsOpen());
            if (slave_seeded_pending_ && sync_active && slave_live) {
                // Commit Shadow 3A inheritance immediately on DUAL_SYNC entry so Frame #1
                // starts locked to the pre-seeded exposure/gain/AWB/CCM with zero 120ms blind
                // wait and zero redundant initial unlock/relock bounce!
                hw_locked_ = pending_slave_seed_.manual_ae;
                last_applied_ = pending_slave_seed_;
                last_applied_.seq_id = ++ctrl_seq_;
                committed_slave_seed = true;
                committed_seed_copy = pending_slave_seed_;
                if (last_valid_3a_.valid && last_valid_3a_.source_cam == domain::CameraId::WIDE) {
                    ema_exp_ns_ = last_valid_3a_.exposure_ns;
                    ema_gain_ = last_valid_3a_.analog_gain;
                    ema_isp_gain_ = std::max(1.0f, last_valid_3a_.isp_digital_gain);
                    if (last_valid_3a_.awb_valid) {
                        for (int i = 0; i < 4; ++i) ema_awb_[i] = last_valid_3a_.awb_gains[i];
                    }
                    if (last_valid_3a_.ccm_valid) {
                        for (int i = 0; i < 9; ++i) ema_ccm_[i] = last_valid_3a_.ccm[i];
                        ccm_initialized_ = true;
                    }
                    ema_initialized_ = true;
                } else {
                    ema_initialized_ = false;
                }
                last_apply_ts_us_ = 0ULL;
                last_feedback_ts_us_ = 0ULL;
                wake_fast_converge_until_us_ =
                    (!sens_ratio_learned_) ? (SteadyNowUs() + 350000ULL) : 0ULL;
            } else {
                // Reset EMA so fresh warmed-up Master metadata starts clean, while preserving
                // learned cross-lens/cross-sensor physical trim (sens_ratio_, wb_trim_r_, wb_trim_b_).
                ema_initialized_ = false;
                last_apply_ts_us_ = 0;
                last_feedback_ts_us_ = SteadyNowUs();  // Let first synced lock settle >=120ms before adapting trim
                wake_fast_converge_until_us_ = 0ULL;
            }
            slave_seeded_pending_ = false;
            if (slave_source_) {
                slave_source_->SetInitial3ASeed(domain::Sensor3AControl{}, false);
            }
        }
    }
    if (committed_slave_seed) {
        UMD_LOG(UMD_LOG_3A_SYNC,
                "TELE inherited Shadow 3A on DUAL_SYNC Frame #0: exp=%.2fms gain=%.2fx isp=%.2fx awb=(%.2f,%.2f) ccm=%d",
                static_cast<double>(committed_seed_copy.exposure_ns) / 1e6,
                static_cast<double>(committed_seed_copy.analog_gain),
                static_cast<double>(committed_seed_copy.isp_digital_gain),
                static_cast<double>(committed_seed_copy.awb_gains[0]),
                static_cast<double>(committed_seed_copy.awb_gains[3]),
                committed_seed_copy.apply_ccm ? 1 : 0);
    }
    // Once WIDE has booted & warmed up on Tele's seed, smoothly release WIDE back to Master Auto-3A
    // while carrying forward converged WB gains so Argus Auto-AWB starts without color bounce.
    if (release_master_seed && master_source_) {
        master_source_->SetInitial3ASeed(domain::Sensor3AControl{}, false);
        if (master_source_->IsOpen() && master_source_->Supports3AControl()) {
            domain::Sensor3AControl unlock{};
            unlock.manual_ae = false;
            unlock.manual_awb = false;
            unlock.apply_ccm = false;
            if (master_seed_copy.manual_awb) {
                for (int i = 0; i < 4; ++i) unlock.awb_gains[i] = master_seed_copy.awb_gains[i];
            }
            (void)master_source_->Apply3AControl(unlock);
            UMD_LOG(UMD_LOG_3A_SYNC, "WIDE warmed up on TELE Shadow 3A seed -> smoothly released to Master Auto-3A");
        }
    }
}

void ThreeASyncController::ResetWbTrims() {
    std::lock_guard<std::mutex> lock(mtx_);
    wb_trim_r_ = has_initial_wb_trim_ ? initial_wb_trim_r_ : 1.0f;
    wb_trim_b_ = has_initial_wb_trim_ ? initial_wb_trim_b_ : 1.0f;
    wb_trim_learned_ = false;
    auto_wb_ratio_valid_ = false;
    stats_.wb_trim_r = wb_trim_r_;
    stats_.wb_trim_b = wb_trim_b_;
    last_feedback_ts_us_ = 0;
}

CamResult ThreeASyncController::ComputeMasterAeFast(const domain::SyncedDualFrame& frame,
                                                    ThreeASyncDecision& out_decision,
                                                    ThreeAAeStageState& out_stage,
                                                    const domain::SpatialAlignment* alignment,
                                                    const ColorShadingCorrector* tele_lsc) {
    CAM_TRACE_SCOPE(TRACE_MASK_3A, "3ASyncMaster::AeFast");
    out_decision = ThreeASyncDecision{};
    out_stage = ThreeAAeStageState{};

    const auto& wm = frame.wide.meta;
    const auto& tm = frame.tele.meta;

    const bool dual_meta_valid =
        frame.wide.valid && frame.tele.valid && wm.exposure_ns > 0 && tm.exposure_ns > 0;

    // Acquire active Tele LSC LUT ONCE per frame (0 per-pixel mutex locks / 0 4.6KB copies!)
    std::shared_ptr<const ColorShadingCorrector::LutData> lsc_lut =
        tele_lsc ? tele_lsc->AcquireActiveLut() : nullptr;

    // 1. Zero-copy image-space Y/Cb/Cr measurement (sub-stage traced under TRACE_MASK_3A_DETAIL)
    const float tele_lsc_strength = ColorShadingCorrector::ComputeIspLscStrength(tm.isp_digital_gain);
    CenterYuvStats wy{};
    CenterYuvStats ty{};
    bool aligned_overlap = false;
    {
        CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "3A::OverlapSample");
        aligned_overlap =
            (alignment != nullptr) &&
            SampleAlignedOverlapYuv(frame.wide, frame.tele, *alignment, wy, ty, lsc_lut.get(),
                                    /*apply_chroma_lsc=*/false, tele_lsc_strength);
        if (!aligned_overlap) {
            const float fov_scale = std::max(1.0f, expected_fov_scale_.load(std::memory_order_relaxed));
            const float wide_roi_frac = ClampVal(0.70f / fov_scale, 0.15f, 0.70f);
            wy = SampleCenterYuv(frame.wide, nullptr, /*apply_chroma_lsc=*/false, 1.0f, wide_roi_frac);
            ty = SampleCenterYuv(frame.tele, lsc_lut.get(), /*apply_chroma_lsc=*/false, tele_lsc_strength, 0.70f);
        }
    }
    const bool yuv_valid = wy.valid && ty.valid;
    const float luma_deadband = aligned_overlap ? kAlignedLumaDeadband : kLumaDeadband;
    const float y_delta = yuv_valid ? (ty.mean_y - wy.mean_y) : 0.0f;
    const float cb_delta = yuv_valid ? (ty.mean_cb - wy.mean_cb) : 0.0f;
    const float cr_delta = yuv_valid ? (ty.mean_cr - wy.mean_cr) : 0.0f;

    int64_t exp_delta_us = 0;
    float gain_delta = 0.0f;
    int32_t cct_delta = 0;
    if (dual_meta_valid) {
        exp_delta_us = (static_cast<int64_t>(tm.exposure_ns) - static_cast<int64_t>(wm.exposure_ns)) / 1000LL;
        gain_delta = tm.analog_gain - wm.analog_gain;
        if (wm.awb_cct > 0 && tm.awb_cct > 0) {
            cct_delta = static_cast<int32_t>(tm.awb_cct) - static_cast<int32_t>(wm.awb_cct);
        }
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Exp_us", exp_delta_us);
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Gain_x100", static_cast<int64_t>(gain_delta * 100.0f));
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Cct", cct_delta);
    }
    if (yuv_valid) {
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Y_x10", static_cast<int64_t>(y_delta * 10.0f));
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Cb_x10", static_cast<int64_t>(cb_delta * 10.0f));
        CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_Delta_Cr_x10", static_cast<int64_t>(cr_delta * 10.0f));
    }

    out_decision.exp_delta_us = exp_delta_us;
    out_decision.gain_delta = gain_delta;
    out_decision.cct_delta = cct_delta;
    out_decision.y_delta = y_delta;
    out_decision.cb_delta = cb_delta;
    out_decision.cr_delta = cr_delta;

    std::lock_guard<std::mutex> lock(mtx_);
    // Sample authoritative mode_ AFTER acquiring mtx_ (and after unlocked YUV overlap sampling)
    // so a concurrent SetMode() is never clobbered by a stale pre-sample mode snapshot.
    const auto mode = mode_.load(std::memory_order_acquire);
    const bool converged = yuv_valid
                               ? (std::fabs(y_delta) <= luma_deadband &&
                                  (mode != domain::ThreeASyncMode::MASTER_SLAVE_ALL ||
                                   (std::fabs(cb_delta) <= kChromaDeadband * 1.5f &&
                                    std::fabs(cr_delta) <= kChromaDeadband * 1.5f)))
                               : (dual_meta_valid &&
                                  std::llabs(exp_delta_us) <= 400 &&
                                  std::fabs(gain_delta) <= 0.25f);
    out_decision.converged = converged;

    stats_.mode = mode;
    stats_.hw_control_supported = (slave_source_ && slave_source_->Supports3AControl());
    stats_.exp_delta_us = exp_delta_us;
    stats_.gain_delta = gain_delta;
    stats_.cct_delta = cct_delta;
    stats_.y_delta = y_delta;
    stats_.cb_delta = cb_delta;
    stats_.cr_delta = cr_delta;
    stats_.sens_ratio = sens_ratio_;
    stats_.wb_trim_r = wb_trim_r_;
    stats_.wb_trim_b = wb_trim_b_;
    stats_.converged = converged;

    if (!dual_meta_valid) {
        out_stage.early_done = true;
        return CAM_RESULT_SUCCESS;
    }

    const uint64_t now_us = SteadyNowUs();
    if (aeb_suspended_ || (aeb_resume_ts_us_ > 0ULL && now_us < aeb_resume_ts_us_)) {
        ++stats_.skipped_deadband;
        out_stage.early_done = true;
        return CAM_RESULT_SUCCESS;
    }

    // Record Wide Master 3A for temporal Frame(N-1)->Frame(N) & cross-camera handoff continuity
    if (frame.wide.valid && frame.wide.meta.exposure_ns > 0ULL) {
        RecordFrame3ALocked(domain::CameraId::WIDE, frame.wide.seq, frame.wide.meta,
                            wy.valid ? wy.mean_y : -1.0f);
    }

    out_stage.valid = true;
    out_stage.mode = mode;
    out_stage.wm = wm;
    out_stage.tm = tm;
    out_stage.yuv_valid = yuv_valid;
    out_stage.aligned_overlap = aligned_overlap;
    out_stage.has_lsc_lut = (lsc_lut != nullptr);
    out_stage.converged = converged;
    out_stage.now_us = now_us;
    out_stage.y_delta = y_delta;
    out_stage.cb_delta = cb_delta;
    out_stage.cr_delta = cr_delta;

    if (mode == domain::ThreeASyncMode::OFF) {
        return CAM_RESULT_SUCCESS;
    }

    // 2. Fast AE EMA smoothing + closed-loop sensitivity + slew-rate allocation
    CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "3A::AeSlewAlloc");
    constexpr double kEmaAlpha = 0.40;
    if (!ema_initialized_) {
        ema_exp_ns_ = wm.exposure_ns;
        ema_gain_ = wm.analog_gain;
        ema_isp_gain_ = wm.isp_digital_gain;
        for (int i = 0; i < 4; ++i) ema_awb_[i] = wm.awb_gains[i];
        ema_initialized_ = true;
    } else {
        ema_exp_ns_ = static_cast<uint64_t>(
            (1.0 - kEmaAlpha) * static_cast<double>(ema_exp_ns_) +
            kEmaAlpha * static_cast<double>(wm.exposure_ns));
        ema_gain_ = static_cast<float>((1.0 - kEmaAlpha) * ema_gain_ + kEmaAlpha * wm.analog_gain);
        ema_isp_gain_ = static_cast<float>((1.0 - kEmaAlpha) * ema_isp_gain_ + kEmaAlpha * wm.isp_digital_gain);
    }

    const bool throttled =
        apply_in_flight_ ||
        (hw_locked_ && last_apply_ts_us_ > 0 && (now_us - last_apply_ts_us_) < kMinApplyIntervalUs);
    out_stage.throttled = throttled;
    if (throttled) {
        return CAM_RESULT_SUCCESS;
    }

    // 3a. Luma ratio feedback -> adapts sensitivity ratio between Master & Slave
    bool ae_trim_adjusted = false;
    bool sens_adjusted = false;
    const bool freeze_sens = last_slew_clamped_;
    stats_.sens_ratio_frozen = freeze_sens;
    const uint64_t eff_settle_us =
        (hw_locked_ && last_applied_.isp_digital_gain > 8.0f) ? 120000ULL : kFeedbackSettleUs;
    const bool feedback_settled =
        (last_feedback_ts_us_ == 0 || (now_us - last_feedback_ts_us_) >= eff_settle_us);
    out_stage.feedback_settled = feedback_settled;

    if (hw_locked_ && yuv_valid && feedback_settled) {
        if (!freeze_sens && wy.mean_y > 15.0f && ty.mean_y > 15.0f && std::fabs(y_delta) > luma_deadband) {
            const int cur_sign = (y_delta > 0.0f) ? 1 : -1;
            const bool oscillating = (last_y_delta_sign_ != 0 && cur_sign != last_y_delta_sign_);
            const float wy_lin = std::max(8.0f, wy.mean_y - 16.0f);
            const float ty_lin = std::max(8.0f, ty.mean_y - 16.0f);
            const float ratio_meas = ClampVal(wy_lin / ty_lin, 0.78f, 1.28f);
            const float gamma_ratio = ClampVal(std::pow(ratio_meas, 1.45f), 0.72f, 1.45f);
            float gain_k = (std::fabs(y_delta) > 5.0f) ? 0.42f : 0.32f;
            if (oscillating) {
                gain_k *= 0.50f;
            }
            const float next_sens = ClampVal(sens_ratio_ * (1.0f + gain_k * (gamma_ratio - 1.0f)), 0.25f, 4.0f);
            if (std::fabs(next_sens - sens_ratio_) > 0.004f) {
                sens_ratio_ = next_sens;
                sens_ratio_learned_ = true;
                last_y_delta_sign_ = cur_sign;
                ae_trim_adjusted = true;
                sens_adjusted = true;
            }
        } else if (std::fabs(y_delta) <= luma_deadband) {
            last_y_delta_sign_ = 0;
        }
    }

    // 4. Map Target Total Exposure onto Slave's own Sensor3ACapability
    domain::Sensor3ACapability cap{};
    if (slave_source_) {
        cap = slave_source_->Get3ACapability();
    }
    if (cap.max_exp_ns <= cap.min_exp_ns) {
        cap.min_exp_ns = 100000ULL;
        cap.max_exp_ns = 16000000ULL;
        cap.min_gain = 1.0f;
        cap.max_gain = 16.0f;
        cap.min_isp_gain = 1.0f;
        cap.max_isp_gain = 8.0f;
    }
    const uint64_t active_frame_dur_ns =
        (tm.frame_duration_ns > 500000ULL) ? tm.frame_duration_ns : wm.frame_duration_ns;
    if (active_frame_dur_ns > 500000ULL) {
        const uint64_t period_exp_cap = active_frame_dur_ns - 500000ULL;
        if (cap.max_exp_ns > period_exp_cap) {
            cap.max_exp_ns = std::max(cap.min_exp_ns, period_exp_cap);
        }
    }
    out_stage.cap = cap;

    const double master_et = static_cast<double>(ema_exp_ns_) *
                             static_cast<double>(ema_gain_) *
                             static_cast<double>(std::max(1.0f, ema_isp_gain_));
    const double raw_target_et = master_et * static_cast<double>(sens_ratio_);

    double target_et = raw_target_et;
    bool slew_clamped = false;
    double prev_et = 0.0;
    if (hw_locked_ && last_applied_.manual_ae && last_applied_.exposure_ns > 0) {
        prev_et = static_cast<double>(last_applied_.exposure_ns) *
                  static_cast<double>(std::max(0.1f, last_applied_.analog_gain)) *
                  static_cast<double>(std::max(1.0f, last_applied_.isp_digital_gain));
    } else if (!hw_locked_ && last_applied_.seq_id > 0 && tm.exposure_ns > 0ULL && tm.analog_gain > 0.05f) {
        prev_et = static_cast<double>(tm.exposure_ns) *
                  static_cast<double>(tm.analog_gain) *
                  static_cast<double>(std::max(1.0f, tm.isp_digital_gain));
    }
    if (prev_et > 1.0) {
        const bool in_wake_fast =
            (wake_fast_converge_until_us_ > 0ULL && now_us < wake_fast_converge_until_us_ &&
             yuv_valid && std::fabs(y_delta) > 8.0f);
        const float eff_slew_ev = in_wake_fast
                                      ? std::max(max_slew_ev_per_step_, 0.45f)
                                      : max_slew_ev_per_step_;
        const double max_ratio = std::exp2(static_cast<double>(eff_slew_ev));
        const double min_ratio = 1.0 / max_ratio;
        const double lo_et = prev_et * min_ratio;
        const double hi_et = prev_et * max_ratio;
        if (target_et > hi_et) {
            target_et = hi_et;
            slew_clamped = true;
        } else if (target_et < lo_et) {
            target_et = lo_et;
            slew_clamped = true;
        }
    }
    last_slew_clamped_ = slew_clamped;
    stats_.slew_clamped = slew_clamped;
    stats_.max_slew_ev_per_step = max_slew_ev_per_step_;
    CAM_TRACE_COUNTER(TRACE_MASK_3A, "3A_SlewClamped", slew_clamped ? 1 : 0);

    uint64_t tgt_exp = 10000000ULL;
    float tgt_gain = 1.0f;
    float tgt_isp = 1.0f;
    AllocateExposureAndGain(target_et, ema_exp_ns_, cap,
                            prefer_exp_over_isp_gain_.load(std::memory_order_relaxed),
                            tgt_exp, tgt_gain, tgt_isp);

    const bool at_analog_ceiling =
        (tgt_exp >= (cap.max_exp_ns * 98ULL) / 100ULL) &&
        (tgt_gain >= cap.max_gain * 0.98f);
    if (at_analog_ceiling && !sens_adjusted && (!hw_locked_ || feedback_settled) &&
        yuv_valid && wy.mean_y > 15.0f && ty.mean_y > 15.0f &&
        y_delta < -luma_deadband && cap.max_isp_gain > cap.min_isp_gain + 0.01f) {
        const float cur_isp = std::max(tm.isp_digital_gain,
                                       hw_locked_ ? last_applied_.isp_digital_gain : 1.0f);
        const float comp_isp = ComputeCeilingIspGainComp(
            cur_isp, wy.mean_y, ty.mean_y, cap, max_slew_ev_per_step_);
        if (comp_isp > tgt_isp + 0.015f) {
            tgt_isp = comp_isp;
            if (master_et > 1.0) {
                const double ceiling_et =
                    static_cast<double>(tgt_exp) * static_cast<double>(tgt_gain) *
                    static_cast<double>(tgt_isp);
                sens_ratio_ = ClampVal(static_cast<float>(ceiling_et / master_et), 0.25f, 4.0f);
                sens_ratio_learned_ = true;
            }
            ae_trim_adjusted = true;
        }
    }

    UMD_LOG_VERBOSE(UMD_LOG_3A_SYNC,
                    "masterEt=%.0f rawTgtEt=%.0f dampedEt=%.0f slewClamped=%d sensFrozen=%d tgt=(exp=%.2fms g=%.2fx isp=%.2fx) yDt=%.1f cbDt=%.1f crDt=%.1f",
                    master_et, raw_target_et, target_et,
                    slew_clamped ? 1 : 0, freeze_sens ? 1 : 0,
                    static_cast<double>(tgt_exp) / 1e6,
                    static_cast<double>(tgt_gain), static_cast<double>(tgt_isp),
                    static_cast<double>(y_delta), static_cast<double>(cb_delta), static_cast<double>(cr_delta));

    out_stage.ae_trim_adjusted = ae_trim_adjusted;
    out_stage.tgt_exp = tgt_exp;
    out_stage.tgt_gain = tgt_gain;
    out_stage.tgt_isp = tgt_isp;

    stats_.target_exp_ns = tgt_exp;
    stats_.target_gain = tgt_gain;
    stats_.sens_ratio = sens_ratio_;

    // Pre-populate fast AE decision + current EMA AWB/CCM snapshot so parallel AwbSync
    // can immediately validate AWB mode while Seq2 finishes AWB/CCM coupling & damping!
    out_decision.target_ctrl.manual_ae = true;
    out_decision.target_ctrl.exposure_ns = tgt_exp;
    out_decision.target_ctrl.analog_gain = tgt_gain;
    out_decision.target_ctrl.isp_digital_gain = tgt_isp;
    out_decision.target_ctrl.manual_awb =
        (mode == domain::ThreeASyncMode::MASTER_SLAVE_ALL) && wm.awb_valid;
    out_decision.target_ctrl.apply_ccm =
        out_decision.target_ctrl.manual_awb && cap.supports_hw_ccm &&
        (has_tele_cal_ccm_ || ccm_initialized_ || tele_self_ccm_initialized_ || tm.ccm_valid);
    out_decision.target_ctrl.awb_gains[0] = ClampVal(ema_awb_[0] * wb_trim_r_, 0.5f, 8.0f);
    out_decision.target_ctrl.awb_gains[1] = ClampVal(ema_awb_[1], 0.5f, 8.0f);
    out_decision.target_ctrl.awb_gains[2] = ClampVal(ema_awb_[2], 0.5f, 8.0f);
    out_decision.target_ctrl.awb_gains[3] = ClampVal(ema_awb_[3] * wb_trim_b_, 0.5f, 8.0f);
    for (int i = 0; i < 9; ++i) out_decision.target_ctrl.ccm[i] = ema_ccm_[i];
    return CAM_RESULT_SUCCESS;
}

CamResult ThreeASyncController::ComputeMasterAwbCcmCoupling(const ThreeAAeStageState& stage,
                                                            ThreeASyncDecision& inout_decision) {
    CAM_TRACE_SCOPE(TRACE_MASK_3A_DETAIL, "3A::AwbCcmCoupling");
    if (!stage.valid || stage.early_done) {
        return CAM_RESULT_SUCCESS;
    }

    const auto& wm = stage.wm;
    const auto& tm = stage.tm;
    const auto mode = stage.mode;
    const bool yuv_valid = stage.yuv_valid;
    const float y_delta = stage.y_delta;
    const float cb_delta = stage.cb_delta;
    const float cr_delta = stage.cr_delta;
    const uint64_t now_us = stage.now_us;

    std::lock_guard<std::mutex> lock(mtx_);

    // Track Tele's live native Auto-AWB ratio & CCM whenever Tele is NOT under manual AWB/CCM lock
    constexpr double kEmaAlpha = 0.40;
    const bool tele_in_auto_awb = (!hw_locked_ || !last_applied_.manual_awb);
    const bool unlock_settled =
        (last_unlock_ts_us_ == 0ULL) || (now_us >= last_unlock_ts_us_ + kUnlockAutoAwbSettleUs);
    if (tele_in_auto_awb && unlock_settled) {
        if (tm.ccm_valid) {
            if (!tele_self_ccm_initialized_) {
                for (int i = 0; i < 9; ++i) tele_self_ccm_[i] = tm.ccm[i];
                tele_self_ccm_initialized_ = true;
            } else {
                for (int i = 0; i < 9; ++i) {
                    tele_self_ccm_[i] = static_cast<float>(
                        (1.0 - kEmaAlpha) * tele_self_ccm_[i] + kEmaAlpha * tm.ccm[i]);
                }
            }
        }
        if (wm.awb_valid && tm.awb_valid) {
            const float wg = SafeGreenGain(wm.awb_gains);
            const float tg = SafeGreenGain(tm.awb_gains);
            const float wr = wm.awb_gains[0] / wg;
            const float wb = wm.awb_gains[3] / wg;
            const float tr = tm.awb_gains[0] / tg;
            const float tb = tm.awb_gains[3] / tg;
            if (wr > 0.1f && wb > 0.1f && tr > 0.1f && tb > 0.1f) {
                const float r_corr = yuv_valid ? ClampVal(1.0f - 0.008f * cr_delta, 0.85f, 1.15f) : 1.0f;
                const float b_corr = yuv_valid ? ClampVal(1.0f - 0.008f * cb_delta, 0.85f, 1.15f) : 1.0f;
                const float meas_r = ClampVal((tr / wr) * r_corr, kWbTrimMin, kWbTrimMax);
                const float meas_b = ClampVal((tb / wb) * b_corr, kWbTrimMin, kWbTrimMax);
                if (!auto_wb_ratio_valid_) {
                    auto_wb_ratio_r_ = meas_r;
                    auto_wb_ratio_b_ = meas_b;
                    auto_wb_ratio_valid_ = true;
                } else {
                    constexpr float kAutoRatioAlpha = 0.30f;
                    auto_wb_ratio_r_ = (1.0f - kAutoRatioAlpha) * auto_wb_ratio_r_ + kAutoRatioAlpha * meas_r;
                    auto_wb_ratio_b_ = (1.0f - kAutoRatioAlpha) * auto_wb_ratio_b_ + kAutoRatioAlpha * meas_b;
                }
            }
        }
    }

    // Mode OFF: unlock Slave back to independent AUTO once while preserving converged 3A state
    if (mode == domain::ThreeASyncMode::OFF) {
        if (hw_locked_) {
            inout_decision.should_apply_hw = true;
            inout_decision.target_ctrl = last_applied_;
            const bool last_awb_non_unit =
                (std::fabs(last_applied_.awb_gains[0] - 1.0f) > 0.02f ||
                 std::fabs(last_applied_.awb_gains[3] - 1.0f) > 0.02f);
            if ((!last_applied_.manual_awb || !last_awb_non_unit) && tm.awb_valid) {
                for (int i = 0; i < 4; ++i) {
                    inout_decision.target_ctrl.awb_gains[i] = ClampVal(tm.awb_gains[i], 0.5f, 8.0f);
                }
            } else if (!last_awb_non_unit && wm.awb_valid) {
                inout_decision.target_ctrl.awb_gains[0] = ClampVal(wm.awb_gains[0] * wb_trim_r_, 0.5f, 8.0f);
                inout_decision.target_ctrl.awb_gains[1] = ClampVal(wm.awb_gains[1], 0.5f, 8.0f);
                inout_decision.target_ctrl.awb_gains[2] = ClampVal(wm.awb_gains[2], 0.5f, 8.0f);
                inout_decision.target_ctrl.awb_gains[3] = ClampVal(wm.awb_gains[3] * wb_trim_b_, 0.5f, 8.0f);
            }
            if (!last_applied_.apply_ccm && tm.ccm_valid) {
                for (int i = 0; i < 9; ++i) {
                    inout_decision.target_ctrl.ccm[i] = tm.ccm[i];
                }
            }
            if (!last_applied_.manual_ae && tm.exposure_ns > 0ULL) {
                inout_decision.target_ctrl.exposure_ns = tm.exposure_ns;
                inout_decision.target_ctrl.analog_gain = tm.analog_gain;
                inout_decision.target_ctrl.isp_digital_gain = std::max(1.0f, tm.isp_digital_gain);
            }
            inout_decision.target_ctrl.manual_ae = false;
            inout_decision.target_ctrl.manual_awb = false;
            inout_decision.target_ctrl.apply_ccm = false;
            inout_decision.target_ctrl.seq_id = ++ctrl_seq_;
        }
        return CAM_RESULT_SUCCESS;
    }

    // Damped EMA smoothing for Master AWB gains & 3x3 CCM
    if (wm.awb_valid) {
        for (int i = 0; i < 4; ++i) {
            ema_awb_[i] = static_cast<float>((1.0 - kEmaAlpha) * ema_awb_[i] + kEmaAlpha * wm.awb_gains[i]);
        }
    }
    if (wm.ccm_valid) {
        if (!ccm_initialized_) {
            for (int i = 0; i < 9; ++i) ema_ccm_[i] = wm.ccm[i];
            ccm_initialized_ = true;
        } else {
            for (int i = 0; i < 9; ++i) {
                ema_ccm_[i] = static_cast<float>((1.0 - kEmaAlpha) * ema_ccm_[i] + kEmaAlpha * wm.ccm[i]);
            }
        }
    }
    if (tm.ccm_valid && (!hw_locked_ || !last_applied_.apply_ccm) && !tele_self_ccm_initialized_) {
        for (int i = 0; i < 9; ++i) tele_self_ccm_[i] = tm.ccm[i];
        tele_self_ccm_initialized_ = true;
    }

    // Seed initial wb_trim on first AWB lock so Frame 0 NEVER commits an uncalibrated wb_trim=1.0
    const bool entering_manual_awb = (!hw_locked_ || !last_applied_.manual_awb);
    if (mode == domain::ThreeASyncMode::MASTER_SLAVE_ALL && entering_manual_awb &&
        !wb_trim_learned_ && !has_initial_wb_trim_ && wm.awb_valid && tm.awb_valid) {
        if (auto_wb_ratio_valid_) {
            wb_trim_r_ = ClampVal(auto_wb_ratio_r_, kWbTrimMin, kWbTrimMax);
            wb_trim_b_ = ClampVal(auto_wb_ratio_b_, kWbTrimMin, kWbTrimMax);
        } else {
            const float wg = SafeGreenGain(wm.awb_gains);
            const float tg = SafeGreenGain(tm.awb_gains);
            const float wr = wm.awb_gains[0] / wg;
            const float wb = wm.awb_gains[3] / wg;
            const float tr = tm.awb_gains[0] / tg;
            const float tb = tm.awb_gains[3] / tg;
            if (wr > 0.1f && wb > 0.1f && tr > 0.1f && tb > 0.1f) {
                const float r_corr = yuv_valid ? ClampVal(1.0f - 0.008f * cr_delta, 0.85f, 1.15f) : 1.0f;
                const float b_corr = yuv_valid ? ClampVal(1.0f - 0.008f * cb_delta, 0.85f, 1.15f) : 1.0f;
                wb_trim_r_ = ClampVal((tr / wr) * r_corr, kWbTrimMin, kWbTrimMax);
                wb_trim_b_ = ClampVal((tb / wb) * b_corr, kWbTrimMin, kWbTrimMax);
            }
        }
    }

    if (stage.throttled) {
        ++stats_.skipped_deadband;
        inout_decision.should_apply_hw = false;
        return CAM_RESULT_SUCCESS;
    }

    // 3b. Neutral-pixel chromaticity feedback -> adapts R/B WB trim across lenses/sensors
    bool trim_adjusted = stage.ae_trim_adjusted;
    if (hw_locked_ && yuv_valid && stage.feedback_settled) {
        const bool severe_chroma_cast = (std::fabs(cb_delta) > 8.0f || std::fabs(cr_delta) > 8.0f);
        if (mode == domain::ThreeASyncMode::MASTER_SLAVE_ALL && last_applied_.manual_awb &&
            (severe_chroma_cast || std::fabs(y_delta) <= 5.0f)) {
            const float chroma_db = (stage.has_lsc_lut && !stage.aligned_overlap) ? 1.5f : kChromaDeadband;
            bool wb_trim_changed = false;
            if (std::fabs(cb_delta) > chroma_db) {
                const bool large_cb = (std::fabs(cb_delta) > 8.0f);
                const float k_cb = large_cb ? 0.014f : 0.009f;
                const float step_lo = large_cb ? 0.82f : 0.93f;
                const float step_hi = large_cb ? 1.20f : 1.07f;
                const float b_step = ClampVal(1.0f - k_cb * cb_delta, step_lo, step_hi);
                const float next_b = ClampVal(wb_trim_b_ * b_step, kWbTrimMin, kWbTrimMax);
                if (std::fabs(next_b - wb_trim_b_) > 0.004f) {
                    wb_trim_b_ = next_b;
                    trim_adjusted = true;
                    wb_trim_changed = true;
                }
            }
            if (std::fabs(cr_delta) > chroma_db) {
                const bool large_cr = (std::fabs(cr_delta) > 8.0f);
                const float k_cr = large_cr ? 0.014f : 0.009f;
                const float step_lo = large_cr ? 0.82f : 0.93f;
                const float step_hi = large_cr ? 1.20f : 1.07f;
                const float r_step = ClampVal(1.0f - k_cr * cr_delta, step_lo, step_hi);
                const float next_r = ClampVal(wb_trim_r_ * r_step, kWbTrimMin, kWbTrimMax);
                if (std::fabs(next_r - wb_trim_r_) > 0.004f) {
                    wb_trim_r_ = next_r;
                    trim_adjusted = true;
                    wb_trim_changed = true;
                }
            }
            if (stage.aligned_overlap || wb_trim_changed ||
                (std::fabs(cb_delta) <= chroma_db && std::fabs(cr_delta) <= chroma_db)) {
                wb_trim_learned_ = true;
            }
        }
    }
    if (trim_adjusted) {
        last_feedback_ts_us_ = now_us;
    }

    float tgt_awb[4] = {
        ClampVal(ema_awb_[0] * wb_trim_r_, 0.5f, 8.0f),
        ClampVal(ema_awb_[1], 0.5f, 8.0f),
        ClampVal(ema_awb_[2], 0.5f, 8.0f),
        ClampVal(ema_awb_[3] * wb_trim_b_, 0.5f, 8.0f)
    };

    stats_.wb_trim_r = wb_trim_r_;
    stats_.wb_trim_b = wb_trim_b_;

    const auto& cap = stage.cap;
    const bool want_awb = (mode == domain::ThreeASyncMode::MASTER_SLAVE_ALL) && wm.awb_valid;
    const float sat_gain = slave_sat_gain_.load(std::memory_order_relaxed);
    bool want_ccm = false;
    float chosen_ccm[9]{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    if (want_awb && cap.supports_hw_ccm) {
        if (has_tele_cal_ccm_) {
            ApplySaturationToCcm(tele_cal_ccm_, sat_gain, chosen_ccm);
            want_ccm = true;
        } else if (ccm_initialized_) {
            ApplySaturationToCcm(ema_ccm_, sat_gain, chosen_ccm);
            want_ccm = true;
        } else if (tele_self_ccm_initialized_) {
            ApplySaturationToCcm(tele_self_ccm_, sat_gain, chosen_ccm);
            want_ccm = true;
        } else if (tm.ccm_valid) {
            ApplySaturationToCcm(tm.ccm, sat_gain, chosen_ccm);
            want_ccm = true;
        }
    }

    bool applied_manual_awb = want_awb;
    bool applied_ccm = want_ccm;
    if (cap.supports_hw_ccm && applied_manual_awb && !applied_ccm) {
        applied_manual_awb = false;
    }
    float applied_awb[4] = {tgt_awb[0], tgt_awb[1], tgt_awb[2], tgt_awb[3]};
    float applied_ccm_mat[9];
    for (int i = 0; i < 9; ++i) applied_ccm_mat[i] = chosen_ccm[i];

    const uint64_t tgt_exp = stage.tgt_exp;
    const float tgt_gain = stage.tgt_gain;
    const float tgt_isp = stage.tgt_isp;

    bool need_update = !hw_locked_ || trim_adjusted ||
                       (last_applied_.manual_awb != applied_manual_awb) ||
                       (last_applied_.apply_ccm != applied_ccm);

    if (!need_update) {
        const uint64_t exp_diff = (tgt_exp > last_applied_.exposure_ns)
                                      ? (tgt_exp - last_applied_.exposure_ns)
                                      : (last_applied_.exposure_ns - tgt_exp);
        const double exp_rel = (last_applied_.exposure_ns > 0)
                                   ? (static_cast<double>(exp_diff) /
                                      static_cast<double>(last_applied_.exposure_ns))
                                   : 1.0;
        if (exp_diff > kExpDeadbandNs && exp_rel > kExpDeadbandRel) {
            need_update = true;
        }
        if (std::fabs(tgt_gain - last_applied_.analog_gain) > kGainDeadband ||
            std::fabs(tgt_isp - last_applied_.isp_digital_gain) > 0.025f) {
            need_update = true;
        }
        if (applied_manual_awb) {
            for (int i = 0; i < 4; ++i) {
                if (std::fabs(applied_awb[i] - last_applied_.awb_gains[i]) > kAwbDeadband) {
                    need_update = true;
                    break;
                }
            }
        }
        if (!need_update && applied_ccm) {
            for (int i = 0; i < 9; ++i) {
                if (std::fabs(applied_ccm_mat[i] - last_applied_.ccm[i]) > kCcmDeadband) {
                    need_update = true;
                    break;
                }
            }
        }
    }

    if (!stage.converged) {
        ++unconverged_frames_;
        if (unconverged_frames_ >= 20) {
            need_update = true;
            unconverged_frames_ = 0;
        }
    } else {
        unconverged_frames_ = 0;
    }

    if (!need_update) {
        ++stats_.skipped_deadband;
        inout_decision.should_apply_hw = false;
        return CAM_RESULT_SUCCESS;
    }

    inout_decision.should_apply_hw = true;
    inout_decision.target_ctrl.manual_ae = true;
    inout_decision.target_ctrl.manual_awb = applied_manual_awb;
    inout_decision.target_ctrl.apply_ccm = applied_ccm;
    inout_decision.target_ctrl.exposure_ns = tgt_exp;
    inout_decision.target_ctrl.analog_gain = tgt_gain;
    inout_decision.target_ctrl.isp_digital_gain = tgt_isp;
    for (int i = 0; i < 4; ++i) inout_decision.target_ctrl.awb_gains[i] = applied_awb[i];
    for (int i = 0; i < 9; ++i) inout_decision.target_ctrl.ccm[i] = applied_ccm_mat[i];
    inout_decision.target_ctrl.seq_id = ++ctrl_seq_;
    return CAM_RESULT_SUCCESS;
}

CamResult ThreeASyncController::ComputeMasterDecision(const domain::SyncedDualFrame& frame,
                                                      ThreeASyncDecision& out_decision,
                                                      const domain::SpatialAlignment* alignment,
                                                      const ColorShadingCorrector* tele_lsc) {
    CAM_TRACE_SCOPE(TRACE_MASK_3A, "3ASyncMaster::Compute");
    ThreeAAeStageState stage{};
    CamResult r1 = ComputeMasterAeFast(frame, out_decision, stage, alignment, tele_lsc);
    if (CAM_FAILED(r1)) return r1;
    return ComputeMasterAwbCcmCoupling(stage, out_decision);
}

CamResult ThreeASyncController::ApplySlaveControl(const ThreeASyncDecision& decision) {
    if (!decision.should_apply_hw) {
        return CAM_RESULT_SUCCESS;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_3A, "3ASyncSlave::ApplyHW");
    if (!slave_source_ || !slave_source_->Supports3AControl()) {
        return CAM_RESULT_E_NOT_SUPPORTED;
    }

    {
        std::lock_guard<std::mutex> lock(mtx_);
        apply_in_flight_ = true;
    }
    struct ScopedApplyGuard {
        std::mutex& m;
        bool& flag;
        bool released{false};
        void ReleaseLocked() noexcept {
            flag = false;
            released = true;
        }
        ~ScopedApplyGuard() {
            if (!released) {
                std::lock_guard<std::mutex> lock(m);
                flag = false;
            }
        }
    } apply_guard{mtx_, apply_in_flight_};

    const uint64_t t0 = SteadyNowUs();
    CamResult res = slave_source_->Apply3AControl(decision.target_ctrl);
    const uint64_t apply_us = SteadyNowUs() - t0;

    if (CAM_SUCCEEDED(res)) {
        float log_sens = 1.0f;
        float log_wb_r = 1.0f;
        float log_wb_b = 1.0f;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            const bool was_manual_awb = hw_locked_ && last_applied_.manual_awb;
            const bool now_manual_awb = decision.target_ctrl.manual_ae && decision.target_ctrl.manual_awb;
            hw_locked_ = decision.target_ctrl.manual_ae;
            last_applied_ = decision.target_ctrl;
            const uint64_t applied_now_us = SteadyNowUs();
            last_apply_ts_us_ = applied_now_us;
            apply_guard.ReleaseLocked();
            if (was_manual_awb && !now_manual_awb) {
                last_unlock_ts_us_ = applied_now_us;
            } else if (!was_manual_awb && now_manual_awb) {
                // Wait one sensor/ISP settle interval before closed-loop samples pixels from the new
                // manual AWB+CCM state so stale pre-lock OFF frames never cause double-correction bounce.
                last_feedback_ts_us_ = applied_now_us;
            }
            ++stats_.sync_updates;
            stats_.last_apply_us = apply_us;
            log_sens = sens_ratio_;
            log_wb_r = wb_trim_r_;
            log_wb_b = wb_trim_b_;
        }

        // Emit log strictly outside mtx_ so AeSync::Seq1 never contends with logging!
        UMD_LOG(UMD_LOG_3A_SYNC,
                "Applied Slave 3A #%llu (%s%s): exp=%.2fms gain=%.2fx isp=%.2fx awb=(%.2f,%.2f,%.2f,%.2f) | yuv_dt=(Y=%.1f Cb=%.1f Cr=%.1f) trim=(sens=%.2f R=%.2f B=%.2f) apply=%.2fms",
                static_cast<unsigned long long>(decision.target_ctrl.seq_id),
                decision.target_ctrl.manual_ae ? (decision.target_ctrl.manual_awb ? "LOCK_AE+AWB" : "LOCK_AE") : "UNLOCK_AUTO",
                decision.target_ctrl.apply_ccm ? "+CCM" : "",
                static_cast<double>(decision.target_ctrl.exposure_ns) / 1e6,
                decision.target_ctrl.analog_gain,
                decision.target_ctrl.isp_digital_gain,
                decision.target_ctrl.awb_gains[0], decision.target_ctrl.awb_gains[1],
                decision.target_ctrl.awb_gains[2], decision.target_ctrl.awb_gains[3],
                decision.y_delta, decision.cb_delta, decision.cr_delta,
                log_sens, log_wb_r, log_wb_b,
                static_cast<double>(apply_us) / 1000.0);
    }
    return res;
}

domain::ThreeASyncStats ThreeASyncController::GetStats() const {
    std::lock_guard<std::mutex> lock(mtx_);
    domain::ThreeASyncStats out = stats_;
    out.mode = mode_.load(std::memory_order_acquire);
    return out;
}

}  // namespace cam::application
