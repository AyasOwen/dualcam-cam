#include "cam_chi/scene_analyzer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

#include "cam_logger.hpp"

namespace cam::application {

namespace {

template <typename T>
T ClampVal(T v, T lo, T hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

constexpr float kMaxEvRampRatePerSec = 1.50f;  // 0.15 EV per 100ms
constexpr float kMaxEvStepPerEval = 0.15f;     // Cap single step even after long gap
constexpr float kEvApplyDeadband = 0.04f;

}  // namespace

SceneAnalyzer::SceneAnalyzer() = default;

uint64_t SceneAnalyzer::SteadyNowUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void SceneAnalyzer::SetEnabled(bool enable) {
    std::lock_guard<std::mutex> lock(mtx_);
    state_.enabled = enable;
    UMD_LOG(UMD_LOG_SCENE, "SceneAnalyzer enabled=%d", enable ? 1 : 0);
}

void SceneAnalyzer::SetHighlightAeEnabled(bool enable) {
    std::lock_guard<std::mutex> lock(mtx_);
    state_.highlight_ae_enabled = enable;
    UMD_LOG(UMD_LOG_SCENE, "Highlight-Weighted AE enabled=%d", enable ? 1 : 0);
}

void SceneAnalyzer::SetEvalHz(uint32_t hz) {
    std::lock_guard<std::mutex> lock(mtx_);
    eval_hz_ = ClampVal(hz, 1U, 60U);
}

void SceneAnalyzer::SetConfirmStreak(uint32_t streak) {
    std::lock_guard<std::mutex> lock(mtx_);
    confirm_streak_req_ = std::max(1U, streak);
}

void SceneAnalyzer::SetCooldownMs(uint32_t cooldown_ms) {
    std::lock_guard<std::mutex> lock(mtx_);
    cooldown_us_ = static_cast<uint64_t>(cooldown_ms) * 1000ULL;
}

void SceneAnalyzer::SetGlareMode(domain::GlareMode mode) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (state_.glare_mode != mode) {
        UMD_LOG(UMD_LOG_GLARE, "Glare removal mode changed: %s -> %s",
                domain::GlareModeToStr(state_.glare_mode), domain::GlareModeToStr(mode));
        state_.glare_mode = mode;
        if (mode == domain::GlareMode::OFF) {
            state_.glare_rois.clear();
            state_.total_glare_area_ratio = 0.0f;
        }
    }
}

void SceneAnalyzer::SetGlareOverlay(bool enable) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (state_.glare_overlay != enable) {
        state_.glare_overlay = enable;
        UMD_LOG(UMD_LOG_GLARE, "Glare ROI green overlay box: %s", enable ? "ON" : "OFF");
    }
}

CamResult SceneAnalyzer::GetActiveGlareRois(std::vector<domain::GlareRoi>& out_rois,
                                            bool* out_draw_overlay) const {
    out_rois.clear();
    std::lock_guard<std::mutex> lock(mtx_);
    if (out_draw_overlay) {
        *out_draw_overlay = state_.glare_overlay;
    }
    if (state_.glare_mode == domain::GlareMode::OFF || state_.glare_rois.empty()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    out_rois = state_.glare_rois;
    return CAM_RESULT_SUCCESS;
}

CamResult SceneAnalyzer::ExtractGlareRoisLocked() {
    state_.glare_rois.clear();
    state_.total_glare_area_ratio = 0.0f;

    if (state_.glare_mode == domain::GlareMode::OFF) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    const bool force_mode = (state_.glare_mode == domain::GlareMode::FORCE);
    if (!force_mode &&
        state_.decision != domain::SceneDecision::SPECULAR_GLARE &&
        state_.metrics.specular_candidate_ratio < 0.0015f) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_GLARE, "Glare::ClusterRois");
    constexpr uint32_t kTotalCells = static_cast<uint32_t>(kGridW * kGridH);
    constexpr int kMinCells = 8;               // Filter noise spots (< 0.055% area)
    constexpr float kMaxSingleRoiArea = 0.16f; // Reject huge blown-out sky/wall blocks
    constexpr float kMaxTotalRoiArea = 0.20f;  // Hard real-time guardrail <= 20% of frame
    constexpr size_t kMaxRois = 4U;

    // In FORCE mode, also accept slightly softer bright neutral highlights so live tuning is easy
    if (force_mode) {
        constexpr int kR = 2;
        for (int gy = kR; gy < kGridH - kR; ++gy) {
            const int row_off = gy * kGridW;
            for (int gx = kR; gx < kGridW - kR; ++gx) {
                const int idx = row_off + gx;
                if (grid_spec_[idx]) continue;
                const uint8_t yv = grid_y_[idx];
                if (yv <= 212U || grid_chroma_[idx] >= 24U) continue;
                uint8_t min_nb = 255U;
                const int nbs[4] = {
                    (gy - kR) * kGridW + gx, (gy + kR) * kGridW + gx,
                    gy * kGridW + (gx - kR), gy * kGridW + (gx + kR)};
                for (int nb : nbs) {
                    if (grid_y_[nb] < min_nb) min_nb = grid_y_[nb];
                }
                if (static_cast<int>(yv) - static_cast<int>(min_nb) > 35) {
                    grid_spec_[idx] = 1U;
                }
            }
        }
    }

    bfs_visited_.fill(0U);
    struct Cluster {
        int min_x, max_x, min_y, max_y;
        int cells;
        float score;
        float confidence;
    };
    std::vector<Cluster> clusters;
    clusters.reserve(16);

    for (int gy = 0; gy < kGridH; ++gy) {
        for (int gx = 0; gx < kGridW; ++gx) {
            const int start = gy * kGridW + gx;
            if (!grid_spec_[start] || bfs_visited_[start]) continue;

            int head = 0;
            int tail = 0;
            bfs_queue_[tail++] = start;
            bfs_visited_[start] = 1U;

            int min_x = gx, max_x = gx, min_y = gy, max_y = gy;
            int cells = 0;
            double sum_y = 0.0;

            while (head < tail) {
                const int cur = bfs_queue_[head++];
                const int cy = cur / kGridW;
                const int cx = cur % kGridW;
                ++cells;
                sum_y += static_cast<double>(grid_y_[cur]);
                if (cx < min_x) min_x = cx;
                if (cx > max_x) max_x = cx;
                if (cy < min_y) min_y = cy;
                if (cy > max_y) max_y = cy;

                const int dx[4] = {-1, 1, 0, 0};
                const int dy[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    const int nx = cx + dx[d];
                    const int ny = cy + dy[d];
                    if (nx < 0 || nx >= kGridW || ny < 0 || ny >= kGridH) continue;
                    const int nidx = ny * kGridW + nx;
                    if (grid_spec_[nidx] && !bfs_visited_[nidx]) {
                        bfs_visited_[nidx] = 1U;
                        bfs_queue_[tail++] = nidx;
                    }
                }
            }

            if (cells < kMinCells) continue;
            // Expand compact bbox by 1 grid cell for clean specular halo coverage
            const int ex0 = std::max(0, min_x - 1);
            const int ey0 = std::max(0, min_y - 1);
            const int ex1 = std::min(kGridW - 1, max_x + 1);
            const int ey1 = std::min(kGridH - 1, max_y + 1);
            const float bbox_area = static_cast<float>((ex1 - ex0 + 1) * (ey1 - ey0 + 1)) /
                                    static_cast<float>(kTotalCells);
            if (bbox_area > kMaxSingleRoiArea) continue;

            const float mean_y = static_cast<float>(sum_y / static_cast<double>(cells));
            const float conf = ClampVal((mean_y - 210.0f) / 45.0f, 0.20f, 1.0f);
            clusters.push_back(Cluster{ex0, ex1, ey0, ey1, cells,
                                       static_cast<float>(cells) * conf, conf});
        }
    }

    if (clusters.empty()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    std::sort(clusters.begin(), clusters.end(), [](const Cluster& a, const Cluster& b) {
        return a.score > b.score;
    });

    float acc_area = 0.0f;
    for (const auto& c : clusters) {
        if (state_.glare_rois.size() >= kMaxRois) break;
        const float nw = static_cast<float>(c.max_x - c.min_x + 1) / static_cast<float>(kGridW);
        const float nh = static_cast<float>(c.max_y - c.min_y + 1) / static_cast<float>(kGridH);
        const float area = nw * nh;
        if (acc_area + area > kMaxTotalRoiArea) {
            continue;
        }
        domain::GlareRoi roi{};
        roi.norm_x = static_cast<float>(c.min_x) / static_cast<float>(kGridW);
        roi.norm_y = static_cast<float>(c.min_y) / static_cast<float>(kGridH);
        roi.norm_w = nw;
        roi.norm_h = nh;
        roi.area_ratio = area;
        roi.confidence = c.confidence;
        state_.glare_rois.push_back(roi);
        acc_area += area;
    }
    state_.total_glare_area_ratio = acc_area;

    CAM_TRACE_COUNTER(TRACE_MASK_GLARE, "Glare_RoiCount",
                      static_cast<int64_t>(state_.glare_rois.size()));
    CAM_TRACE_COUNTER(TRACE_MASK_GLARE, "Glare_Area_Pct10",
                      static_cast<int64_t>(acc_area * 1000.0f));

    if (state_.glare_rois.empty()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    UMD_LOG_VERBOSE(UMD_LOG_GLARE,
                    "clustered %zu glare ROIs (totalArea=%.2f%% mode=%s): roi0=(%.2f,%.2f,%.2fx%.2f conf=%.2f)",
                    state_.glare_rois.size(),
                    static_cast<double>(acc_area * 100.0f),
                    domain::GlareModeToStr(state_.glare_mode),
                    static_cast<double>(state_.glare_rois[0].norm_x),
                    static_cast<double>(state_.glare_rois[0].norm_y),
                    static_cast<double>(state_.glare_rois[0].norm_w),
                    static_cast<double>(state_.glare_rois[0].norm_h),
                    static_cast<double>(state_.glare_rois[0].confidence));
    return CAM_RESULT_SUCCESS;
}

void SceneAnalyzer::SetAeRegionState(const domain::AeRegionConfig& region) {
    std::lock_guard<std::mutex> lock(mtx_);
    state_.ae_region = region;
    if (region.active) {
        state_.target_ev_offset = 0.0f;
        UMD_LOG(UMD_LOG_SCENE,
                "Tap-to-AE active (%.2f,%.2f sz=%.2f): pausing automatic Highlight-Weighted AE",
                static_cast<double>(region.norm_x), static_cast<double>(region.norm_y),
                static_cast<double>(region.box_size));
    } else {
        UMD_LOG(UMD_LOG_SCENE, "Tap-to-AE reset: resuming automatic Highlight-Weighted AE");
    }
}

void SceneAnalyzer::SetAebSuspended(bool suspended) {
    std::lock_guard<std::mutex> lock(mtx_);
    aeb_suspended_ = suspended;
}

domain::SceneDecision SceneAnalyzer::ClassifyWithHysteresis(const domain::SceneMetrics& m,
                                                            domain::SceneDecision current) const {
    const bool is_hdr = (current == domain::SceneDecision::HIGHLIGHT_HDR);
    const bool is_glare = (current == domain::SceneDecision::SPECULAR_GLARE);
    const bool is_low = (current == domain::SceneDecision::LOW_LIGHT);

    // 1. Severe global highlight blowout -> HIGHLIGHT_HDR takes priority
    const bool severe_hdr = m.highlight_overflow_ratio >= (is_hdr ? 0.055f : 0.080f);
    if (severe_hdr) {
        return domain::SceneDecision::HIGHLIGHT_HDR;
    }

    // 2. Localized sparse specular glare (bright + low chroma + high local contrast)
    const bool glare_match =
        m.specular_candidate_ratio >= (is_glare ? 0.0008f : 0.0015f) &&
        m.specular_candidate_ratio <= (is_glare ? 0.22f : 0.18f) &&
        m.highlight_overflow_ratio < 0.25f;
    if (glare_match) {
        return domain::SceneDecision::SPECULAR_GLARE;
    }

    // 3. Moderate-to-high dynamic range highlight overflow -> HIGHLIGHT_HDR
    const bool hdr_match =
        (m.highlight_overflow_ratio >= (is_hdr ? 0.022f : 0.045f)) ||
        (m.highlight_overflow_ratio >= (is_hdr ? 0.012f : 0.020f) &&
         m.dynamic_range_span >= (is_hdr ? 170.0f : 190.0f));
    if (hdr_match) {
        return domain::SceneDecision::HIGHLIGHT_HDR;
    }

    // 4. Low light scene
    const bool low_match =
        (m.mean_y <= (is_low ? 52.0f : 42.0f)) &&
        (m.shadow_underexp_ratio >= (is_low ? 0.42f : 0.55f));
    if (low_match) {
        return domain::SceneDecision::LOW_LIGHT;
    }

    return domain::SceneDecision::NORMAL;
}

CamResult SceneAnalyzer::Evaluate(const domain::FrameBuffer& frame,
                                  SceneEvalAction* out_action,
                                  bool force) {
    if (out_action) {
        *out_action = SceneEvalAction{};
    }

    const uint64_t now_us = SteadyNowUs();
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!state_.enabled) {
            return CAM_RESULT_SCENE_NOT_MATCHED;
        }
        const uint64_t min_interval_us = 1000000ULL / static_cast<uint64_t>(std::max(1U, eval_hz_));
        if (!force && last_eval_ts_us_ > 0 && (now_us - last_eval_ts_us_) < min_interval_us) {
            return CAM_RESULT_SCENE_NOT_MATCHED;
        }
    }

    if (!frame.HasValidPixels() || frame.format != domain::PixelFormat::NV12) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const uint8_t* y_plane = frame.YPlane();
    const uint8_t* uv_plane = frame.UvPlane();
    if (!y_plane || !uv_plane || frame.width < 16 || frame.height < 16) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_SCENE, "SceneAnalyzer::Evaluate");
    const uint64_t t0 = SteadyNowUs();

    std::lock_guard<std::mutex> lock(mtx_);
    last_eval_ts_us_ = now_us;

    const int W = frame.width;
    const int H = frame.height;
    const int ys = frame.YStride();
    const int uvs = frame.UvStride();

    // 1. Single-pass zero-copy 160x90 grid sample directly from DMA-BUF Y & UV planes
    uint32_t hist[256] = {};
    uint64_t sum_y = 0;
    uint32_t hi_cnt = 0;
    uint32_t lo_cnt = 0;
    constexpr uint32_t kTotalSamples = static_cast<uint32_t>(kGridW * kGridH);

    for (int gy = 0; gy < kGridH; ++gy) {
        const int sy = (gy * H) / kGridH;
        const uint8_t* y_row = y_plane + static_cast<size_t>(sy) * static_cast<size_t>(ys);
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(sy / 2) * static_cast<size_t>(uvs);
        const int row_off = gy * kGridW;

        for (int gx = 0; gx < kGridW; ++gx) {
            const int sx = (gx * W) / kGridW;
            const uint8_t yv = y_row[sx];
            const int uv_x = sx & ~1;
            const int cb = static_cast<int>(uv_row[uv_x]) - 128;
            const int cr = static_cast<int>(uv_row[uv_x + 1]) - 128;
            const int chroma = std::abs(cb) + std::abs(cr);

            grid_y_[row_off + gx] = yv;
            grid_chroma_[row_off + gx] = static_cast<uint8_t>(std::min(255, chroma));
            grid_spec_[row_off + gx] = 0;

            ++hist[yv];
            sum_y += yv;
            if (yv > 240U) ++hi_cnt;
            if (yv < 35U) ++lo_cnt;
        }
    }

    // 2. Compute exact P05 & P98 percentiles from 256-bin histogram
    const uint32_t target_p05 = (kTotalSamples * 5U) / 100U;
    const uint32_t target_p98 = (kTotalSamples * 98U) / 100U;
    uint32_t acc = 0;
    int p05 = 0;
    int p98 = 255;
    bool got_p05 = false;
    for (int v = 0; v < 256; ++v) {
        acc += hist[v];
        if (!got_p05 && acc >= target_p05) {
            p05 = v;
            got_p05 = true;
        }
        if (acc >= target_p98) {
            p98 = v;
            break;
        }
    }

    // 3. Sparse specular glare candidate pass on 160x90 L1-resident grid:
    //    Y > 225, low chroma |Cb-128|+|Cr-128| < 18, and high local contrast vs surrounding ring
    uint32_t spec_cnt = 0;
    constexpr int kR = 2;  // 5x5 neighborhood on 160x90 (~32px span on 1280x720)
    for (int gy = kR; gy < kGridH - kR; ++gy) {
        const int row_off = gy * kGridW;
        for (int gx = kR; gx < kGridW - kR; ++gx) {
            const int idx = row_off + gx;
            const uint8_t yv = grid_y_[idx];
            if (yv <= 225U || grid_chroma_[idx] >= 18U) continue;

            // Check 8 ring samples at radius kR for strong local contrast against non-glare surround
            uint8_t min_nb = 255U;
            const int offsets[8] = {
                (gy - kR) * kGridW + (gx - kR),
                (gy - kR) * kGridW + gx,
                (gy - kR) * kGridW + (gx + kR),
                gy * kGridW + (gx - kR),
                gy * kGridW + (gx + kR),
                (gy + kR) * kGridW + (gx - kR),
                (gy + kR) * kGridW + gx,
                (gy + kR) * kGridW + (gx + kR),
            };
            for (int nb : offsets) {
                if (grid_y_[nb] < min_nb) min_nb = grid_y_[nb];
            }
            if (static_cast<int>(yv) - static_cast<int>(min_nb) > 45) {
                grid_spec_[idx] = 1U;
                ++spec_cnt;
            }
        }
    }

    domain::SceneMetrics m{};
    m.highlight_overflow_ratio = static_cast<float>(hi_cnt) / static_cast<float>(kTotalSamples);
    m.shadow_underexp_ratio = static_cast<float>(lo_cnt) / static_cast<float>(kTotalSamples);
    m.p05_y = static_cast<float>(p05);
    m.p98_y = static_cast<float>(p98);
    m.dynamic_range_span = m.p98_y - m.p05_y;
    m.mean_y = static_cast<float>(sum_y) / static_cast<float>(kTotalSamples);
    m.specular_candidate_ratio = static_cast<float>(spec_cnt) / static_cast<float>(kTotalSamples);

    // 4. Hysteresis + N-frame consecutive confirmation + Cooldown state machine
    const domain::SceneDecision raw_cand = ClassifyWithHysteresis(m, state_.decision);
    if (raw_cand == state_.decision) {
        state_.candidate = raw_cand;
        state_.candidate_streak = 0;
    } else {
        if (raw_cand == state_.candidate) {
            ++state_.candidate_streak;
        } else {
            state_.candidate = raw_cand;
            state_.candidate_streak = 1;
        }
        const bool cooldown_ok =
            (last_transition_ts_us_ == 0ULL) ||
            ((now_us - last_transition_ts_us_) >= cooldown_us_);
        if (state_.candidate_streak >= confirm_streak_req_ && cooldown_ok) {
            const auto prev = state_.decision;
            state_.decision = raw_cand;
            state_.candidate_streak = 0;
            last_transition_ts_us_ = now_us;
            ++state_.transition_count;
            UMD_LOG(UMD_LOG_SCENE,
                    "Scene transition: %s -> %s | hl=%.2f%% sh=%.2f%% dr=%.0f(P05=%.0f,P98=%.0f) meanY=%.1f spec=%.2f%%",
                    domain::SceneDecisionToStr(prev),
                    domain::SceneDecisionToStr(state_.decision),
                    static_cast<double>(m.highlight_overflow_ratio * 100.0f),
                    static_cast<double>(m.shadow_underexp_ratio * 100.0f),
                    static_cast<double>(m.dynamic_range_span),
                    static_cast<double>(m.p05_y), static_cast<double>(m.p98_y),
                    static_cast<double>(m.mean_y),
                    static_cast<double>(m.specular_candidate_ratio * 100.0f));
        }
    }

    // 5. Highlight-Weighted AE smooth EV offset controller
    //    Priority: AEB burst (P1) > User Tap-to-AE ROI (P2) > Highlight-Weighted AE (P3)
    float target_ev = state_.target_ev_offset;
    if (!state_.highlight_ae_enabled || state_.ae_region.active) {
        target_ev = 0.0f;
    } else if (!aeb_suspended_) {
        if (m.highlight_overflow_ratio > 0.025f ||
            state_.decision == domain::SceneDecision::HIGHLIGHT_HDR) {
            const float norm = ClampVal((m.highlight_overflow_ratio - 0.025f) / 0.155f, 0.0f, 1.0f);
            target_ev = -(0.30f + norm * 1.20f);  // [-0.30 .. -1.50 EV]
        } else if (m.highlight_overflow_ratio < 0.015f) {
            target_ev = 0.0f;
        }
    }
    state_.target_ev_offset = target_ev;

    float dt_s = 0.067f;
    if (last_ev_ramp_ts_us_ > 0 && now_us > last_ev_ramp_ts_us_) {
        dt_s = ClampVal(static_cast<float>(now_us - last_ev_ramp_ts_us_) / 1e6f, 0.01f, 0.25f);
    }
    last_ev_ramp_ts_us_ = now_us;

    const float max_delta = std::min(kMaxEvStepPerEval, kMaxEvRampRatePerSec * dt_s);
    const float diff = target_ev - state_.active_ev_offset;
    if (std::fabs(diff) <= max_delta) {
        state_.active_ev_offset = target_ev;
    } else {
        state_.active_ev_offset += (diff > 0.0f ? max_delta : -max_delta);
    }

    bool should_apply_ev = false;
    if (!aeb_suspended_) {
        const bool snap_zero = (std::fabs(state_.active_ev_offset) < 0.01f &&
                                std::fabs(last_applied_ev_) >= 0.01f);
        if (snap_zero || std::fabs(state_.active_ev_offset - last_applied_ev_) >= kEvApplyDeadband) {
            should_apply_ev = true;
            last_applied_ev_ = state_.active_ev_offset;
        }
    }

    m.eval_us = SteadyNowUs() - t0;
    state_.metrics = m;
    ++state_.eval_count;

    // 6. Sparse Glare ROI clustering (zero-overhead CAM_RESULT_SCENE_NOT_MATCHED skip when inactive)
    (void)ExtractGlareRoisLocked();

    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_Decision", static_cast<int64_t>(state_.decision));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_Highlight_Pct10",
                      static_cast<int64_t>(m.highlight_overflow_ratio * 1000.0f));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_Shadow_Pct10",
                      static_cast<int64_t>(m.shadow_underexp_ratio * 1000.0f));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_DrSpan",
                      static_cast<int64_t>(m.dynamic_range_span));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_EvOffset_x100",
                      static_cast<int64_t>(state_.active_ev_offset * 100.0f));

    UMD_LOG_VERBOSE(UMD_LOG_SCENE,
                    "eval#%llu dec=%s(cand=%s x%u) hl=%.2f%% sh=%.2f%% dr=%.0f(%.0f..%.0f) meanY=%.1f spec=%.2f%% ev=%.2f->%.2f apply=%d us=%llu",
                    static_cast<unsigned long long>(state_.eval_count),
                    domain::SceneDecisionToStr(state_.decision),
                    domain::SceneDecisionToStr(state_.candidate),
                    state_.candidate_streak,
                    static_cast<double>(m.highlight_overflow_ratio * 100.0f),
                    static_cast<double>(m.shadow_underexp_ratio * 100.0f),
                    static_cast<double>(m.dynamic_range_span),
                    static_cast<double>(m.p05_y), static_cast<double>(m.p98_y),
                    static_cast<double>(m.mean_y),
                    static_cast<double>(m.specular_candidate_ratio * 100.0f),
                    static_cast<double>(state_.target_ev_offset),
                    static_cast<double>(state_.active_ev_offset),
                    should_apply_ev ? 1 : 0,
                    static_cast<unsigned long long>(m.eval_us));

    if (out_action) {
        out_action->should_apply_ev = should_apply_ev;
        out_action->target_ev = state_.active_ev_offset;
        out_action->decision = state_.decision;
    }
    return CAM_RESULT_SUCCESS;
}

domain::SceneState SceneAnalyzer::GetState() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return state_;
}

}  // namespace cam::application
