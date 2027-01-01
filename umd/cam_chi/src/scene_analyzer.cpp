#include "cam_chi/scene_analyzer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

#include "chi_pixel_utils.hpp"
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
    if (!enable) {
        state_.decision = domain::SceneDecision::NORMAL;
        state_.candidate = domain::SceneDecision::NORMAL;
        state_.candidate_streak = 0;
        state_.target_ev_offset = 0.0f;
        state_.active_ev_offset = 0.0f;
        last_applied_ev_ = 0.0f;
        state_.glare_rois.clear();
        state_.light_rois.clear();
        state_.total_glare_area_ratio = 0.0f;
        glare_tracks_.clear();
    } else {
        last_eval_ts_us_ = 0;
    }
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
            glare_tracks_.clear();
        } else {
            // Trigger immediate evaluation on the very next frame for responsive UI toggles
            last_eval_ts_us_ = 0;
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

void SceneAnalyzer::ResetGlareTracks() {
    std::lock_guard<std::mutex> lock(mtx_);
    state_.glare_rois.clear();
    state_.light_rois.clear();
    state_.total_glare_area_ratio = 0.0f;
    glare_tracks_.clear();
    last_eval_ts_us_ = 0;
}

CamResult SceneAnalyzer::GetActiveGlareRois(std::vector<domain::GlareRoi>& out_rois,
                                            bool* out_draw_overlay) const {
    out_rois.clear();
    std::lock_guard<std::mutex> lock(mtx_);
    if (out_draw_overlay) {
        *out_draw_overlay = state_.glare_overlay;
    }
    if (!state_.enabled || state_.glare_mode == domain::GlareMode::OFF || state_.glare_rois.empty()) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    out_rois = state_.glare_rois;
    return CAM_RESULT_SUCCESS;
}

void SceneAnalyzer::SnapshotFrameOverlay(std::vector<domain::GlareRoi>& out_rois,
                                         std::vector<domain::GlareRoi>& out_light_rois,
                                         bool& out_overlay,
                                         domain::SceneDecision& out_decision) const {
    std::lock_guard<std::mutex> lock(mtx_);
    out_overlay = state_.glare_overlay;
    out_decision = state_.decision;
    if (!state_.enabled || state_.glare_mode == domain::GlareMode::OFF) {
        out_rois.clear();
        out_light_rois.clear();
    } else {
        out_rois = state_.glare_rois;
        out_light_rois = state_.light_rois;
    }
}

void SceneAnalyzer::UpdateGlareTracksLocked(const std::vector<domain::GlareRoi>& raw_rois,
                                            const std::vector<domain::GlareRoi>& light_rois) {
    auto compute_iou = [](const domain::GlareRoi& a, const domain::GlareRoi& b) -> float {
        const float x0 = std::max(a.norm_x, b.norm_x);
        const float y0 = std::max(a.norm_y, b.norm_y);
        const float x1 = std::min(a.norm_x + a.norm_w, b.norm_x + b.norm_w);
        const float y1 = std::min(a.norm_y + a.norm_h, b.norm_y + b.norm_h);
        if (x1 <= x0 || y1 <= y0) return 0.0f;
        const float inter = (x1 - x0) * (y1 - y0);
        const float uni = a.norm_w * a.norm_h + b.norm_w * b.norm_h - inter;
        return (uni > 1e-6f) ? (inter / uni) : 0.0f;
    };

    // Strict mutual exclusion: if a region is now classified as a protected DIRECT_LIGHT,
    // immediately evict any overlapping glare track so LIGHT and GLASS/SPEC NEVER overlap!
    if (!light_rois.empty() && !glare_tracks_.empty()) {
        glare_tracks_.erase(
            std::remove_if(glare_tracks_.begin(), glare_tracks_.end(),
                           [&](const TrackedGlareRoi& tr) {
                               const float tcx = tr.roi.norm_x + tr.roi.norm_w * 0.5f;
                               const float tcy = tr.roi.norm_y + tr.roi.norm_h * 0.5f;
                               for (const auto& lr : light_rois) {
                                   if (compute_iou(tr.roi, lr) >= 0.12f) return true;
                                   const float lcx = lr.norm_x + lr.norm_w * 0.5f;
                                   const float lcy = lr.norm_y + lr.norm_h * 0.5f;
                                   if (std::hypot(tcx - lcx, tcy - lcy) < 0.08f) return true;
                               }
                               return false;
                           }),
            glare_tracks_.end());
    }

    const int confirm_req = (confirm_streak_req_ <= 1U) ? 1 : 2;
    constexpr int kMaxMissedHold = 4;  // ~270ms grace hold @ 15Hz (eliminates pop-in/out flicker!)
    constexpr float kEmaAlpha = 0.25f;

    std::vector<bool> raw_used(raw_rois.size(), false);
    for (auto& tr : glare_tracks_) {
        int best_j = -1;
        float best_score = 0.0f;
        const float tcx = tr.roi.norm_x + tr.roi.norm_w * 0.5f;
        const float tcy = tr.roi.norm_y + tr.roi.norm_h * 0.5f;
        for (size_t j = 0; j < raw_rois.size(); ++j) {
            if (raw_used[j]) continue;
            const float iou = compute_iou(tr.roi, raw_rois[j]);
            const float rcx = raw_rois[j].norm_x + raw_rois[j].norm_w * 0.5f;
            const float rcy = raw_rois[j].norm_y + raw_rois[j].norm_h * 0.5f;
            const float dist = std::hypot(rcx - tcx, rcy - tcy);
            const float score = (iou >= 0.15f) ? (1.0f + iou) : ((dist < 0.08f) ? (0.5f - dist) : 0.0f);
            if (score > best_score) {
                best_score = score;
                best_j = static_cast<int>(j);
            }
        }
        if (best_j >= 0) {
            raw_used[static_cast<size_t>(best_j)] = true;
            const auto& nr = raw_rois[static_cast<size_t>(best_j)];
            tr.roi.norm_x = (1.0f - kEmaAlpha) * tr.roi.norm_x + kEmaAlpha * nr.norm_x;
            tr.roi.norm_y = (1.0f - kEmaAlpha) * tr.roi.norm_y + kEmaAlpha * nr.norm_y;
            tr.roi.norm_w = (1.0f - kEmaAlpha) * tr.roi.norm_w + kEmaAlpha * nr.norm_w;
            tr.roi.norm_h = (1.0f - kEmaAlpha) * tr.roi.norm_h + kEmaAlpha * nr.norm_h;
            tr.roi.area_ratio = tr.roi.norm_w * tr.roi.norm_h;
            tr.roi.confidence = (1.0f - kEmaAlpha) * tr.roi.confidence + kEmaAlpha * nr.confidence;
            tr.roi.kind = nr.kind;
            tr.roi.clipped_ratio = nr.clipped_ratio;
            tr.roi.surround_chroma = nr.surround_chroma;
            tr.missed_evals = 0;
            ++tr.seen_streak;
            if (tr.seen_streak >= confirm_req) tr.confirmed = true;
        } else {
            ++tr.missed_evals;
        }
    }

    // Prune stale tracks that have been absent beyond the grace hold window
    glare_tracks_.erase(
        std::remove_if(glare_tracks_.begin(), glare_tracks_.end(),
                       [](const TrackedGlareRoi& t) { return t.missed_evals > kMaxMissedHold; }),
        glare_tracks_.end());

    // Add unmatched fresh candidates
    for (size_t j = 0; j < raw_rois.size(); ++j) {
        if (raw_used[j]) continue;
        TrackedGlareRoi nt{};
        nt.roi = raw_rois[j];
        nt.seen_streak = 1;
        nt.missed_evals = 0;
        nt.confirmed = (confirm_req <= 1);
        glare_tracks_.push_back(nt);
    }

    // Emit stable, confirmed Top-4 tracks within the 20% total area guardrail
    std::vector<domain::GlareRoi> stable;
    for (const auto& t : glare_tracks_) {
        if (t.confirmed) stable.push_back(t.roi);
    }
    std::sort(stable.begin(), stable.end(), [](const domain::GlareRoi& a, const domain::GlareRoi& b) {
        return (a.area_ratio * a.confidence) > (b.area_ratio * b.confidence);
    });

    state_.glare_rois.clear();
    float acc_area = 0.0f;
    for (const auto& r : stable) {
        if (state_.glare_rois.size() >= 4U) break;
        if (acc_area + r.area_ratio > 0.20f) continue;
        state_.glare_rois.push_back(r);
        acc_area += r.area_ratio;
    }
    state_.total_glare_area_ratio = acc_area;
}

CamResult SceneAnalyzer::ExtractGlareRoisLocked(domain::EnvironmentType env,
                                                float frame_mean_y,
                                                int frame_p98,
                                                uint32_t* out_non_light_cells,
                                                uint32_t* out_rejected_lights) {
    if (out_non_light_cells) *out_non_light_cells = 0U;
    if (out_rejected_lights) *out_rejected_lights = 0U;

    const bool glare_off = (state_.glare_mode == domain::GlareMode::OFF);
    const bool force_mode = (state_.glare_mode == domain::GlareMode::FORCE);

    CAM_TRACE_SCOPE(TRACE_MASK_GLARE, "Glare::ClusterRois");
    constexpr uint32_t kTotalCells = static_cast<uint32_t>(kGridW * kGridH);
    constexpr int kMinCells = 8;               // Filter noise spots (< 0.055% area)
    constexpr float kMaxSingleRoiArea = 0.06f; // Reject large matte walls/sky (> 6% of frame)
    constexpr float kMinFillRatio = 0.30f;     // Reject thin hollow outlines hugging dark objects
    constexpr float kMaxTotalRoiArea = 0.20f;  // Hard real-time guardrail <= 20% of frame
    constexpr size_t kMaxRois = 4U;

    // In FORCE mode, also accept slightly softer bright neutral peaks ABOVE the white-wall p98 floor
    if (force_mode) {
        const uint8_t force_y_min = static_cast<uint8_t>(
            ClampVal(std::max(218, frame_p98 + 6), 218, 246));
        constexpr int kR = 2;
        for (int gy = kR; gy < kGridH - kR; ++gy) {
            const int row_off = gy * kGridW;
            for (int gx = kR; gx < kGridW - kR; ++gx) {
                const int idx = row_off + gx;
                if (grid_spec_[idx]) continue;
                const uint8_t yv = grid_y_[idx];
                if (yv <= force_y_min || grid_chroma_[idx] >= 22U) continue;
                uint8_t nbs[4] = {
                    grid_y_[(gy - kR) * kGridW + gx], grid_y_[(gy + kR) * kGridW + gx],
                    grid_y_[gy * kGridW + (gx - kR)], grid_y_[gy * kGridW + (gx + kR)]};
                std::sort(nbs, nbs + 4);
                const int med_nb = (static_cast<int>(nbs[1]) + static_cast<int>(nbs[2])) / 2;
                if (static_cast<int>(yv) - med_nb > 32) {
                    grid_spec_[idx] = 1U;
                }
            }
        }
    }

    // Helper: sample concentric inner halo ring (r=1..2) & outer surround ring (r=4..6)
    // outside a cluster bbox to measure position-independent radial optical bloom & diffuse chroma
    auto sample_ring = [&](int x0, int y0, int x1, int y1, int r_in, int r_out,
                           float& out_mean_y, float& out_mean_c) -> int {
        double sy = 0.0;
        double sc = 0.0;
        int cnt = 0;
        const int bx0 = std::max(0, x0 - r_out);
        const int by0 = std::max(0, y0 - r_out);
        const int bx1 = std::min(kGridW - 1, x1 + r_out);
        const int by1 = std::min(kGridH - 1, y1 + r_out);
        for (int y = by0; y <= by1; ++y) {
            const int row = y * kGridW;
            const int dy_out = (y < y0) ? (y0 - y) : ((y > y1) ? (y - y1) : 0);
            for (int x = bx0; x <= bx1; ++x) {
                const int dx_out = (x < x0) ? (x0 - x) : ((x > x1) ? (x - x1) : 0);
                const int dist = std::max(dx_out, dy_out);
                if (dist < r_in || dist > r_out) continue;
                const int idx = row + x;
                if (grid_spec_[idx]) continue;
                sy += static_cast<double>(grid_y_[idx]);
                sc += static_cast<double>(grid_chroma_[idx]);
                ++cnt;
            }
        }
        if (cnt > 0) {
            out_mean_y = static_cast<float>(sy / static_cast<double>(cnt));
            out_mean_c = static_cast<float>(sc / static_cast<double>(cnt));
        } else {
            out_mean_y = 128.0f;
            out_mean_c = 0.0f;
        }
        return cnt;
    };

    bfs_visited_.fill(0U);
    struct Cluster {
        int min_x, max_x, min_y, max_y;
        int cells;
        float score;
        float confidence;
        domain::HighlightKind kind;
        float clipped_ratio;
        float surround_chroma;
    };
    std::vector<Cluster> clusters;
    clusters.reserve(16);
    std::vector<domain::GlareRoi> detected_lights;
    detected_lights.reserve(4);
    uint32_t non_light_cells = 0U;
    uint32_t rejected_lights = 0U;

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
            double sum_y2 = 0.0;
            uint8_t peak_y = 0U;
            int clipped_cells = 0;

            while (head < tail) {
                const int cur = bfs_queue_[head++];
                const int cy = cur / kGridW;
                const int cx = cur % kGridW;
                const uint8_t yv = grid_y_[cur];
                ++cells;
                sum_y += static_cast<double>(yv);
                sum_y2 += static_cast<double>(yv) * static_cast<double>(yv);
                if (yv > peak_y) peak_y = yv;
                if (yv >= 246U) ++clipped_cells;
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
            const int raw_bw = max_x - min_x + 1;
            const int raw_bh = max_y - min_y + 1;
            const float fill_ratio = static_cast<float>(cells) / static_cast<float>(raw_bw * raw_bh);
            if (fill_ratio < kMinFillRatio) continue;

            // Expand compact bbox by 1 grid cell for clean specular halo coverage
            const int ex0 = std::max(0, min_x - 1);
            const int ey0 = std::max(0, min_y - 1);
            const int ex1 = std::min(kGridW - 1, max_x + 1);
            const int ey1 = std::min(kGridH - 1, max_y + 1);
            const float bbox_area = static_cast<float>((ex1 - ex0 + 1) * (ey1 - ey0 + 1)) /
                                    static_cast<float>(kTotalCells);
            if (bbox_area > kMaxSingleRoiArea) continue;

            const float mean_y = static_cast<float>(sum_y / static_cast<double>(cells));
            const float var_y = std::max(0.0f, static_cast<float>(sum_y2 / static_cast<double>(cells)) - mean_y * mean_y);
            const float core_std = std::sqrt(var_y);
            const float clipped_ratio = static_cast<float>(clipped_cells) / static_cast<float>(cells);

            // Compute plateau ratio around cluster peak (handles ISP tone-mapped cores at Y=236..254)
            const uint8_t plateau_thr = static_cast<uint8_t>(std::max(230, static_cast<int>(peak_y) - 6));
            int plateau_cells = 0;
            for (int i = 0; i < tail; ++i) {
                if (grid_y_[bfs_queue_[i]] >= plateau_thr) ++plateau_cells;
            }
            const float plateau_ratio = static_cast<float>(plateau_cells) / static_cast<float>(cells);

            // Sample inner halo ring (r=1..2) & outer surround ring (r=4..6)
            float ring1_y = 128.0f, ring1_c = 0.0f;
            float ring2_y = 128.0f, ring2_c = 0.0f;
            (void)sample_ring(min_x, min_y, max_x, max_y, 1, 2, ring1_y, ring1_c);
            (void)sample_ring(min_x, min_y, max_x, max_y, 4, 6, ring2_y, ring2_c);
            const float bloom_drop = ring1_y - ring2_y;

            // Position-independent & exposure-invariant Direct Light Source discriminator
            // (ceiling panels, desk lamps at ANY position, bulbs, sun — robust across Tap-to-AE swings!):
            const float rel_ring1_min = std::min(115.0f, std::max(65.0f, frame_mean_y * 1.02f));
            const float rel_bloom_min = std::max(7.0f, std::min(10.0f, frame_mean_y * 0.08f));
            const float rel_ceiling_min = std::min(122.0f, std::max(78.0f, frame_mean_y * 1.12f));

            //  1) Radiating radial bloom halo + flat bright emitter core (desk lamp anywhere, bulb, headlight)
            const bool is_bloom_emitter =
                (bloom_drop >= rel_bloom_min) && (ring1_y >= rel_ring1_min) &&
                (plateau_ratio >= 0.40f) && (core_std <= 11.0f) &&
                ((mean_y - ring2_y) >= 48.0f) && (ring1_c < 24.0f);
            //  2) Flush neutral-surround emitter (ceiling panel / wall lamp / backlit white diffuser)
            //     Works even when Tap-to-AE on a bright light darkens the ceiling below Y=122!
            const bool is_neutral_panel_light =
                (ring2_y >= rel_ceiling_min) && (ring1_c < 14.0f) && (ring2_c < 14.0f) &&
                (plateau_ratio >= 0.42f) && (core_std <= 11.5f);
            //  3) Outdoor sky gap or direct sun disc (high EV100 environment)
            const bool is_outdoor_sky_sun =
                (env == domain::EnvironmentType::OUTDOOR) &&
                ((min_y <= 2 && ring1_c < 20.0f) ||
                 (peak_y >= 244U && plateau_ratio >= 0.45f && (bloom_drop >= 8.0f || ring2_y >= 130.0f)));

            const float conf = ClampVal((mean_y - 215.0f) / 40.0f, 0.25f, 1.0f);

            if (is_bloom_emitter || is_neutral_panel_light || is_outdoor_sky_sun) {
                ++rejected_lights;
                if (detected_lights.size() < kMaxRois) {
                    domain::GlareRoi lroi{};
                    lroi.norm_x = static_cast<float>(ex0) / static_cast<float>(kGridW);
                    lroi.norm_y = static_cast<float>(ey0) / static_cast<float>(kGridH);
                    lroi.norm_w = static_cast<float>(ex1 - ex0 + 1) / static_cast<float>(kGridW);
                    lroi.norm_h = static_cast<float>(ey1 - ey0 + 1) / static_cast<float>(kGridH);
                    lroi.area_ratio = lroi.norm_w * lroi.norm_h;
                    lroi.confidence = conf;
                    lroi.kind = domain::HighlightKind::DIRECT_LIGHT;
                    lroi.clipped_ratio = clipped_ratio;
                    lroi.surround_chroma = ring1_c;
                    detected_lights.push_back(lroi);
                }
                continue;  // Protect direct light source: NEVER paint lamps/sun gray!
            }

            // Classify remaining reflection: textured/soft neutral veil -> GLASS_REFLECTION;
            // colored surface or crisp specular dot -> SURFACE_SPECULAR
            const bool is_glass_veil =
                (ring1_c < 14.0f && ring2_c < 14.0f) &&
                (core_std >= 9.0f || peak_y < 242U || (mean_y - ring2_y) < 68.0f);
            const domain::HighlightKind kind = is_glass_veil
                                                   ? domain::HighlightKind::GLASS_REFLECTION
                                                   : domain::HighlightKind::SURFACE_SPECULAR;

            non_light_cells += static_cast<uint32_t>(cells);
            clusters.push_back(Cluster{ex0, ex1, ey0, ey1, cells,
                                       static_cast<float>(cells) * conf, conf,
                                       kind, clipped_ratio, ring1_c});
        }
    }

    if (out_non_light_cells) *out_non_light_cells = non_light_cells;
    if (out_rejected_lights) *out_rejected_lights = rejected_lights;

    if (glare_off) {
        state_.glare_rois.clear();
        state_.light_rois.clear();
        state_.total_glare_area_ratio = 0.0f;
        glare_tracks_.clear();
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    state_.light_rois = std::move(detected_lights);

    std::sort(clusters.begin(), clusters.end(), [](const Cluster& a, const Cluster& b) {
        return a.score > b.score;
    });

    std::vector<domain::GlareRoi> raw_rois;
    float acc_area = 0.0f;
    for (const auto& c : clusters) {
        if (raw_rois.size() >= kMaxRois * 2U) break;
        const float nw = static_cast<float>(c.max_x - c.min_x + 1) / static_cast<float>(kGridW);
        const float nh = static_cast<float>(c.max_y - c.min_y + 1) / static_cast<float>(kGridH);
        const float area = nw * nh;
        if (acc_area + area > kMaxTotalRoiArea) continue;
        domain::GlareRoi roi{};
        roi.norm_x = static_cast<float>(c.min_x) / static_cast<float>(kGridW);
        roi.norm_y = static_cast<float>(c.min_y) / static_cast<float>(kGridH);
        roi.norm_w = nw;
        roi.norm_h = nh;
        roi.area_ratio = area;
        roi.confidence = c.confidence;
        roi.kind = c.kind;
        roi.clipped_ratio = c.clipped_ratio;
        roi.surround_chroma = c.surround_chroma;
        raw_rois.push_back(roi);
        acc_area += area;
    }

    UpdateGlareTracksLocked(raw_rois, state_.light_rois);

    CAM_TRACE_COUNTER(TRACE_MASK_GLARE, "Glare_RoiCount",
                      static_cast<int64_t>(state_.glare_rois.size()));
    CAM_TRACE_COUNTER(TRACE_MASK_GLARE, "Glare_LightRejected",
                      static_cast<int64_t>(rejected_lights));
    CAM_TRACE_COUNTER(TRACE_MASK_GLARE, "Glare_Area_Pct10",
                      static_cast<int64_t>(state_.total_glare_area_ratio * 1000.0f));

    if (state_.glare_rois.empty()) {
        if (rejected_lights > 0U) {
            UMD_LOG_VERBOSE(UMD_LOG_GLARE,
                            "protected %u direct light source(s) (env=%s mode=%s); 0 surface glare ROIs",
                            rejected_lights, domain::EnvironmentTypeToStr(env),
                            domain::GlareModeToStr(state_.glare_mode));
        }
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }

    UMD_LOG_VERBOSE(UMD_LOG_GLARE,
                    "tracked %zu glare ROIs (raw=%zu lightsRejected=%u totalArea=%.2f%% env=%s mode=%s): roi0=[%s](%.2f,%.2f,%.2fx%.2f conf=%.2f sc=%.0f)",
                    state_.glare_rois.size(), raw_rois.size(), rejected_lights,
                    static_cast<double>(state_.total_glare_area_ratio * 100.0f),
                    domain::EnvironmentTypeToStr(env),
                    domain::GlareModeToStr(state_.glare_mode),
                    domain::HighlightKindToStr(state_.glare_rois[0].kind),
                    static_cast<double>(state_.glare_rois[0].norm_x),
                    static_cast<double>(state_.glare_rois[0].norm_y),
                    static_cast<double>(state_.glare_rois[0].norm_w),
                    static_cast<double>(state_.glare_rois[0].norm_h),
                    static_cast<double>(state_.glare_rois[0].confidence),
                    static_cast<double>(state_.glare_rois[0].surround_chroma));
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
                                                            const domain::FrameMetadata& meta,
                                                            domain::SceneDecision current) const {
    const bool is_hdr = (current == domain::SceneDecision::HIGHLIGHT_HDR);
    const bool is_glare = (current == domain::SceneDecision::SPECULAR_GLARE);
    const bool is_low = (current == domain::SceneDecision::LOW_LIGHT);
    const bool is_backlight = (current == domain::SceneDecision::BACKLIGHT);
    const bool is_night = (current == domain::SceneDecision::NIGHT);

    // 1. Backlight scene (dark center foreground subject against bright surround/top background,
    //    wide dynamic range, and non-night EV100 when hardware metadata is available)
    const bool ev_ok_for_backlight =
        (meta.exposure_ns == 0ULL) || (m.ev100 >= (is_backlight ? 2.5f : 3.5f));
    const bool backlight_match =
        ev_ok_for_backlight &&
        (m.backlight_contrast >= (is_backlight ? 52.0f : 65.0f)) &&
        (m.fg_mean_y <= (is_backlight ? 90.0f : 78.0f)) &&
        (m.fg_shadow_ratio >= (is_backlight ? 0.30f : 0.42f)) &&
        (m.bg_highlight_ratio >= (is_backlight ? 0.14f : 0.22f)) &&
        (m.bg_mean_y >= (is_backlight ? 145.0f : 160.0f)) &&
        (m.dynamic_range_span >= (is_backlight ? 145.0f : 165.0f));
    if (backlight_match) {
        return domain::SceneDecision::BACKLIGHT;
    }

    // 2. Severe global highlight blowout -> HIGHLIGHT_HDR
    const bool severe_hdr = m.highlight_overflow_ratio >= (is_hdr ? 0.055f : 0.080f);
    if (severe_hdr) {
        return domain::SceneDecision::HIGHLIGHT_HDR;
    }

    // 3. Localized sparse specular glare (bright + low chroma + high local contrast)
    const bool glare_match =
        m.specular_candidate_ratio >= (is_glare ? 0.0008f : 0.0015f) &&
        m.specular_candidate_ratio <= (is_glare ? 0.22f : 0.18f) &&
        m.highlight_overflow_ratio < 0.25f;
    if (glare_match) {
        return domain::SceneDecision::SPECULAR_GLARE;
    }

    // 4. Moderate-to-high dynamic range highlight overflow -> HIGHLIGHT_HDR
    const bool hdr_match =
        (m.highlight_overflow_ratio >= (is_hdr ? 0.022f : 0.045f)) ||
        (m.highlight_overflow_ratio >= (is_hdr ? 0.012f : 0.020f) &&
         m.dynamic_range_span >= (is_hdr ? 170.0f : 190.0f));
    if (hdr_match) {
        return domain::SceneDecision::HIGHLIGHT_HDR;
    }

    // 5. Extreme dark NIGHT vs moderate LOW_LIGHT (combines hardware exposure/gain/EV100 with Y stats)
    const float total_gain = std::max(1.0f, meta.analog_gain) * std::max(1.0f, meta.isp_digital_gain);
    const bool hw_night_pushed =
        (meta.exposure_ns >= (is_night ? 12000000ULL : 14000000ULL)) &&
        (total_gain >= (is_night ? 6.5f : 8.0f));
    const bool hw_ev_night = (meta.exposure_ns > 0ULL) && (m.ev100 <= (is_night ? 2.8f : 2.0f));
    const bool img_very_dark =
        (m.mean_y <= (is_night ? 28.0f : 22.0f)) &&
        (m.p05_y <= (is_night ? 24.0f : 20.0f)) &&
        (m.shadow_underexp_ratio >= (is_night ? 0.68f : 0.78f));
    const bool img_night_with_hw =
        (m.mean_y <= (is_night ? 40.0f : 34.0f)) &&
        (m.p05_y <= (is_night ? 28.0f : 24.0f)) &&
        (m.shadow_underexp_ratio >= (is_night ? 0.58f : 0.68f)) &&
        (hw_night_pushed || hw_ev_night);
    // Gain-compensated extreme-dark NIGHT detection:
    // In real pitch-dark scenes, Argus pushes isp_digital_gain (e.g. 116x-173x) which lifts
    // post-gain mean_y to ~90-105 and shrinks Y<35 to ~31-40%, masking darkness from raw
    // post-gain Y checks. Anchor on gain-normalized EV100 plus black-floor clipping (p05_y)
    // and persistent shadow tail (shadow_underexp_ratio) to prevent NIGHT->NORMAL oscillation
    // while exiting cleanly once lights turn back on (EV100 ~ +4..+5, ig=1.0, p05~50, sh<1%).
    const bool hw_extreme_night =
        (meta.exposure_ns > 0ULL) &&
        (m.ev100 <= (is_night ? 1.5f : 0.5f)) &&
        (meta.isp_digital_gain >= (is_night ? 2.0f : 3.0f) ||
         total_gain >= (is_night ? 16.0f : 24.0f)) &&
        (m.p05_y <= (is_night ? 32.0f : 24.0f)) &&
        (m.shadow_underexp_ratio >= (is_night ? 0.22f : 0.28f));
    if (img_very_dark || img_night_with_hw || hw_extreme_night) {
        return domain::SceneDecision::NIGHT;
    }

    // 6. Moderate low light scene
    const bool low_match =
        (m.mean_y <= (is_low ? 52.0f : 42.0f)) &&
        (m.shadow_underexp_ratio >= (is_low ? 0.42f : 0.55f));
    if (low_match) {
        return domain::SceneDecision::LOW_LIGHT;
    }

    return domain::SceneDecision::NORMAL;
}

CamResult SceneAnalyzer::EvaluateFastScreen(const domain::FrameBuffer& frame,
                                            SceneFastScreenState& out_fast,
                                            bool force) {
    out_fast = SceneFastScreenState{};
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

    if (!frame.HasValidPixels() || !detail::IsSupportedColorFormat(frame.format)) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const uint8_t* y_plane = frame.YPlane();
    const uint8_t* uv_plane = frame.UvPlane();
    if (!y_plane ||
        ((frame.format == domain::PixelFormat::NV12 || frame.format == domain::PixelFormat::NV21) && !uv_plane) ||
        (frame.format == domain::PixelFormat::I420 && (!uv_plane || !frame.VPlane())) ||
        frame.width < 16 || frame.height < 16) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_SCENE_DETAIL, "Scene::FastScreen");
    const uint64_t t0 = SteadyNowUs();
    const int W = frame.width;
    const int H = frame.height;
    const int ys = frame.YStride();

    // Ultra-fast 32x18 core luma + foreground/background backlight + night EV100 screen (<50us)
    constexpr int kFastW = 32;
    constexpr int kFastH = 18;
    constexpr int kFgX0 = (kFastW * 30) / 100;
    constexpr int kFgX1 = (kFastW * 70) / 100;
    constexpr int kFgY0 = (kFastH * 30) / 100;
    constexpr int kFgY1 = (kFastH * 75) / 100;
    uint64_t sum_y = 0, fg_sum = 0, bg_sum = 0;
    uint32_t fg_cnt = 0, bg_cnt = 0;
    for (int gy = 0; gy < kFastH; ++gy) {
        const int sy = (gy * H) / kFastH;
        const bool in_fg_y = (gy >= kFgY0 && gy < kFgY1);
        if (frame.format == domain::PixelFormat::NV12 || frame.format == domain::PixelFormat::NV21 ||
            frame.format == domain::PixelFormat::I420) {
            const uint8_t* y_row = y_plane + static_cast<size_t>(sy) * static_cast<size_t>(ys);
            for (int gx = 0; gx < kFastW; ++gx) {
                const uint8_t yv = y_row[(gx * W) / kFastW];
                sum_y += yv;
                if (in_fg_y && gx >= kFgX0 && gx < kFgX1) {
                    fg_sum += yv;
                    ++fg_cnt;
                } else {
                    bg_sum += yv;
                    ++bg_cnt;
                }
            }
        } else {
            for (int gx = 0; gx < kFastW; ++gx) {
                int yv_i = 0, cbv = 128, crv = 128;
                (void)detail::SamplePixelYuv(frame, (gx * W) / kFastW, sy, yv_i, cbv, crv);
                sum_y += static_cast<uint8_t>(yv_i);
                if (in_fg_y && gx >= kFgX0 && gx < kFgX1) {
                    fg_sum += static_cast<uint8_t>(yv_i);
                    ++fg_cnt;
                } else {
                    bg_sum += static_cast<uint8_t>(yv_i);
                    ++bg_cnt;
                }
            }
        }
    }

    const float mean_y = static_cast<float>(sum_y) / static_cast<float>(kFastW * kFastH);
    const float fg_y = (fg_cnt > 0U) ? (static_cast<float>(fg_sum) / static_cast<float>(fg_cnt)) : mean_y;
    const float bg_y = (bg_cnt > 0U) ? (static_cast<float>(bg_sum) / static_cast<float>(bg_cnt)) : mean_y;
    float ev100 = 0.0f;
    if (frame.meta.exposure_ns > 0ULL) {
        const double exp_s = static_cast<double>(frame.meta.exposure_ns) * 1e-9;
        const double total_gain = std::max(0.5, static_cast<double>(frame.meta.analog_gain) *
                                                    static_cast<double>(std::max(1.0f, frame.meta.isp_digital_gain)));
        ev100 = ClampVal(static_cast<float>(
            std::log2(4.0 / std::max(1e-7, exp_s * total_gain)) +
            std::log2(std::max(12.0, static_cast<double>(mean_y)) / 118.0)), -4.0f, 20.0f);
    }

    domain::SceneDecision hint = domain::SceneDecision::NORMAL;
    if (bg_y - fg_y >= 65.0f && fg_y < 80.0f) {
        hint = domain::SceneDecision::BACKLIGHT;
    } else if ((frame.meta.exposure_ns > 0ULL && ev100 <= 4.5f) || mean_y < 42.0f) {
        hint = domain::SceneDecision::NIGHT;
    }

    {
        std::lock_guard<std::mutex> lock(mtx_);
        last_eval_ts_us_ = now_us;
    }

    out_fast.should_run_detail = true;
    out_fast.eval_start_us = t0;
    out_fast.now_us = now_us;
    out_fast.fast_mean_y = mean_y;
    out_fast.fast_fg_y = fg_y;
    out_fast.fast_bg_y = bg_y;
    out_fast.fast_ev100 = ev100;
    out_fast.fast_hint = hint;
    return CAM_RESULT_SUCCESS;
}

CamResult SceneAnalyzer::EvaluateDetailStats(const domain::FrameBuffer& frame,
                                             const SceneFastScreenState& fast,
                                             SceneEvalAction* out_action,
                                             bool force) {
    if (out_action) {
        *out_action = SceneEvalAction{};
    }
    if (!fast.should_run_detail) {
        return CAM_RESULT_SCENE_NOT_MATCHED;
    }
    if (!frame.HasValidPixels() || !detail::IsSupportedColorFormat(frame.format)) {
        return CAM_RESULT_E_INVALID_PARAM;
    }
    const uint8_t* y_plane = frame.YPlane();
    const uint8_t* uv_plane = frame.UvPlane();
    if (!y_plane ||
        ((frame.format == domain::PixelFormat::NV12 || frame.format == domain::PixelFormat::NV21) && !uv_plane) ||
        (frame.format == domain::PixelFormat::I420 && (!uv_plane || !frame.VPlane())) ||
        frame.width < 16 || frame.height < 16) {
        return CAM_RESULT_E_INVALID_PARAM;
    }

    CAM_TRACE_SCOPE(TRACE_MASK_SCENE, "SceneAnalyzer::EvaluateDetail");
    const uint64_t t0 = fast.eval_start_us > 0ULL ? fast.eval_start_us : SteadyNowUs();
    const uint64_t now_us = fast.now_us > 0ULL ? fast.now_us : SteadyNowUs();

    std::lock_guard<std::mutex> lock(mtx_);
    last_eval_ts_us_ = now_us;

    const int W = frame.width;
    const int H = frame.height;
    const int ys = frame.YStride();
    const int uvs = frame.UvStride();

    // 1. Single-pass zero-copy 160x90 grid sample directly from DMA-BUF / packed frame
    uint32_t hist[256] = {};
    uint64_t sum_y = 0;
    uint32_t hi_cnt = 0;
    uint32_t lo_cnt = 0;
    constexpr int kFgX0 = (kGridW * 30) / 100;
    constexpr int kFgX1 = (kGridW * 70) / 100;
    constexpr int kFgY0 = (kGridH * 30) / 100;
    constexpr int kFgY1 = (kGridH * 75) / 100;
    uint64_t fg_sum_y = 0;
    uint32_t fg_cnt = 0;
    uint32_t fg_shadow_cnt = 0;
    uint64_t bg_sum_y = 0;
    uint32_t bg_cnt = 0;
    uint32_t bg_hi_cnt = 0;
    constexpr uint32_t kTotalSamples = static_cast<uint32_t>(kGridW * kGridH);
    int sx_lut[kGridW];
    int uvx_lut[kGridW];
    for (int gx = 0; gx < kGridW; ++gx) {
        const int sx = (gx * W) / kGridW;
        sx_lut[gx] = sx;
        uvx_lut[gx] = sx & ~1;
    }

    {
        CAM_TRACE_SCOPE(TRACE_MASK_SCENE_DETAIL, "Scene::GridSample");
        if (frame.format == domain::PixelFormat::NV12 || frame.format == domain::PixelFormat::NV21) {
            const int cb_off = (frame.format == domain::PixelFormat::NV21) ? 1 : 0;
            const int cr_off = 1 - cb_off;
            for (int gy = 0; gy < kGridH; ++gy) {
                const int sy = (gy * H) / kGridH;
                const uint8_t* y_row = y_plane + static_cast<size_t>(sy) * static_cast<size_t>(ys);
                const uint8_t* uv_row = uv_plane + static_cast<size_t>(sy / 2) * static_cast<size_t>(uvs);
                const int row_off = gy * kGridW;
                const bool in_fg_y = (gy >= kFgY0 && gy < kFgY1);

                for (int gx = 0; gx < kGridW; ++gx) {
                    const uint8_t yv = y_row[sx_lut[gx]];
                    const int uv_x = uvx_lut[gx];
                    const int cb = static_cast<int>(uv_row[uv_x + cb_off]) - 128;
                    const int cr = static_cast<int>(uv_row[uv_x + cr_off]) - 128;
                    const int chroma = std::abs(cb) + std::abs(cr);

                    grid_y_[row_off + gx] = yv;
                    grid_chroma_[row_off + gx] = static_cast<uint8_t>(std::min(255, chroma));
                    grid_spec_[row_off + gx] = 0;

                    ++hist[yv];
                    sum_y += yv;
                    if (yv > 240U) ++hi_cnt;
                    if (yv < 35U) ++lo_cnt;
                    if (in_fg_y && gx >= kFgX0 && gx < kFgX1) {
                        fg_sum_y += yv;
                        ++fg_cnt;
                        if (yv < 55U) ++fg_shadow_cnt;
                    } else {
                        bg_sum_y += yv;
                        ++bg_cnt;
                        if (yv > 215U) ++bg_hi_cnt;
                    }
                }
            }
        } else {
            for (int gy = 0; gy < kGridH; ++gy) {
                const int sy = (gy * H) / kGridH;
                const int row_off = gy * kGridW;
                const bool in_fg_y = (gy >= kFgY0 && gy < kFgY1);
                for (int gx = 0; gx < kGridW; ++gx) {
                    int yv_i = 0, cbv = 128, crv = 128;
                    (void)detail::SamplePixelYuv(frame, sx_lut[gx], sy, yv_i, cbv, crv);
                    const uint8_t yv = static_cast<uint8_t>(yv_i);
                    const int chroma = std::abs(cbv - 128) + std::abs(crv - 128);

                    grid_y_[row_off + gx] = yv;
                    grid_chroma_[row_off + gx] = static_cast<uint8_t>(std::min(255, chroma));
                    grid_spec_[row_off + gx] = 0;

                    ++hist[yv];
                    sum_y += yv;
                    if (yv > 240U) ++hi_cnt;
                    if (yv < 35U) ++lo_cnt;
                    if (in_fg_y && gx >= kFgX0 && gx < kFgX1) {
                        fg_sum_y += yv;
                        ++fg_cnt;
                        if (yv < 55U) ++fg_shadow_cnt;
                    } else {
                        bg_sum_y += yv;
                        ++bg_cnt;
                        if (yv > 215U) ++bg_hi_cnt;
                    }
                }
            }
        }
    }

    // 2. Compute exact P05 & P98 percentiles from 256-bin histogram
    int p05 = 0;
    int p98 = 255;
    {
        CAM_TRACE_SCOPE(TRACE_MASK_SCENE_DETAIL, "Scene::HistogramPct");
        const uint32_t target_p05 = (kTotalSamples * 5U) / 100U;
        const uint32_t target_p98 = (kTotalSamples * 98U) / 100U;
        uint32_t acc = 0;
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
    }

    // 2.5 Hardware EV100 & Indoor/Outdoor environment classifier (zero CPU cost, hysteresis)
    const float frame_mean_y = static_cast<float>(sum_y) / static_cast<float>(kTotalSamples);
    float ev100 = state_.metrics.ev100;
    domain::EnvironmentType env = state_.metrics.environment;
    if (frame.meta.exposure_ns > 0ULL) {
        const double exp_s = static_cast<double>(frame.meta.exposure_ns) * 1e-9;
        const double total_gain = std::max(0.5, static_cast<double>(frame.meta.analog_gain) *
                                                    static_cast<double>(std::max(1.0f, frame.meta.isp_digital_gain)));
        const double raw_ev = std::log2(4.0 / std::max(1e-7, exp_s * total_gain)) +
                              std::log2(std::max(12.0, static_cast<double>(frame_mean_y)) / 118.0);
        ev100 = ClampVal(static_cast<float>(raw_ev), -4.0f, 20.0f);
        const bool was_outdoor = (env == domain::EnvironmentType::OUTDOOR);
        const bool cct_daylight = (frame.meta.awb_valid && frame.meta.awb_cct >= 4800U);
        if (was_outdoor) {
            env = (ev100 <= 9.2f) ? domain::EnvironmentType::INDOOR : domain::EnvironmentType::OUTDOOR;
        } else {
            env = (ev100 >= 10.5f || (ev100 >= 9.6f && cct_daylight && frame_mean_y >= 105.0f))
                      ? domain::EnvironmentType::OUTDOOR
                      : domain::EnvironmentType::INDOOR;
        }
    } else {
        ev100 = 0.0f;
        env = domain::EnvironmentType::UNKNOWN;
    }

    // 3. Sparse specular glare candidate pass + BFS clustering
    uint32_t non_light_cells = 0U;
    uint32_t rejected_lights = state_.metrics.rejected_light_sources;
    {
        CAM_TRACE_SCOPE(TRACE_MASK_SCENE_DETAIL, "Scene::GlareCand");
        const int outdoor_bias = (env == domain::EnvironmentType::OUTDOOR) ? 6 : 0;
        const int y_floor_mean = static_cast<int>(std::round(frame_mean_y + 68.0f)) + outdoor_bias;
        const int y_floor_p98 = p98 + 8;
        const uint8_t adaptive_y_min = static_cast<uint8_t>(
            ClampVal(std::max(y_floor_mean, y_floor_p98), 230, 248));

        uint32_t spec_cnt = 0;
        constexpr int kR = 6;
        for (int gy = 1; gy < kGridH - 1; ++gy) {
            const int row_off = gy * kGridW;
            const int y_lo = std::max(0, gy - kR);
            const int y_hi = std::min(kGridH - 1, gy + kR);
            for (int gx = 1; gx < kGridW - 1; ++gx) {
                const int idx = row_off + gx;
                const uint8_t yv = grid_y_[idx];
                if (yv <= adaptive_y_min || grid_chroma_[idx] >= 18U) continue;

                const int x_lo = std::max(0, gx - kR);
                const int x_hi = std::min(kGridW - 1, gx + kR);
                uint8_t nbs[8] = {
                    grid_y_[y_lo * kGridW + x_lo],
                    grid_y_[y_lo * kGridW + gx],
                    grid_y_[y_lo * kGridW + x_hi],
                    grid_y_[gy * kGridW + x_lo],
                    grid_y_[gy * kGridW + x_hi],
                    grid_y_[y_hi * kGridW + x_lo],
                    grid_y_[y_hi * kGridW + gx],
                    grid_y_[y_hi * kGridW + x_hi],
                };
                std::nth_element(nbs, nbs + 4, nbs + 8);
                const int med_nb = static_cast<int>(nbs[4]);
                if (static_cast<int>(yv) - med_nb > 36) {
                    grid_spec_[idx] = 1U;
                    ++spec_cnt;
                }
            }
        }

        const bool ae_transient =
            (!force && prev_mean_y_ > 1.0f && std::fabs(frame_mean_y - prev_mean_y_) > 9.0f);
        prev_mean_y_ = frame_mean_y;

        if (!ae_transient) {
            rejected_lights = 0U;
            if (spec_cnt >= 8U || state_.glare_mode == domain::GlareMode::FORCE || !glare_tracks_.empty()) {
                (void)ExtractGlareRoisLocked(env, frame_mean_y, p98, &non_light_cells, &rejected_lights);
            } else {
                state_.light_rois.clear();
                if (state_.glare_mode == domain::GlareMode::OFF) {
                    state_.glare_rois.clear();
                    state_.total_glare_area_ratio = 0.0f;
                }
            }
        }
    }

    domain::SceneMetrics m{};
    m.highlight_overflow_ratio = static_cast<float>(hi_cnt) / static_cast<float>(kTotalSamples);
    m.shadow_underexp_ratio = static_cast<float>(lo_cnt) / static_cast<float>(kTotalSamples);
    m.p05_y = static_cast<float>(p05);
    m.p98_y = static_cast<float>(p98);
    m.dynamic_range_span = m.p98_y - m.p05_y;
    m.mean_y = frame_mean_y;
    m.specular_candidate_ratio = static_cast<float>(non_light_cells) / static_cast<float>(kTotalSamples);
    m.ev100 = ev100;
    m.environment = env;
    m.rejected_light_sources = rejected_lights;
    m.fg_mean_y = (fg_cnt > 0U) ? (static_cast<float>(fg_sum_y) / static_cast<float>(fg_cnt)) : frame_mean_y;
    m.bg_mean_y = (bg_cnt > 0U) ? (static_cast<float>(bg_sum_y) / static_cast<float>(bg_cnt)) : frame_mean_y;
    m.backlight_contrast = m.bg_mean_y - m.fg_mean_y;
    m.fg_shadow_ratio = (fg_cnt > 0U) ? (static_cast<float>(fg_shadow_cnt) / static_cast<float>(fg_cnt)) : 0.0f;
    m.bg_highlight_ratio = (bg_cnt > 0U) ? (static_cast<float>(bg_hi_cnt) / static_cast<float>(bg_cnt)) : 0.0f;

    // 4 & 5. Hysteresis state machine + Highlight-Weighted AE smooth EV offset controller
    bool should_apply_ev = false;
    {
        CAM_TRACE_SCOPE(TRACE_MASK_SCENE_DETAIL, "Scene::StateMachine");
        const domain::SceneDecision raw_cand = ClassifyWithHysteresis(m, frame.meta, state_.decision);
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

        float target_ev = state_.target_ev_offset;
        if (!state_.highlight_ae_enabled || state_.ae_region.active ||
            state_.decision == domain::SceneDecision::BACKLIGHT) {
            target_ev = 0.0f;
        } else if (!aeb_suspended_) {
            if (m.highlight_overflow_ratio > 0.025f ||
                state_.decision == domain::SceneDecision::HIGHLIGHT_HDR) {
                const float norm = ClampVal((m.highlight_overflow_ratio - 0.025f) / 0.155f, 0.0f, 1.0f);
                target_ev = -(0.30f + norm * 1.20f);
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

        if (!aeb_suspended_) {
            const bool snap_zero = (std::fabs(state_.active_ev_offset) < 0.01f &&
                                    std::fabs(last_applied_ev_) >= 0.01f);
            if (snap_zero || std::fabs(state_.active_ev_offset - last_applied_ev_) >= kEvApplyDeadband) {
                should_apply_ev = true;
                last_applied_ev_ = state_.active_ev_offset;
            }
        }
    }

    m.eval_us = SteadyNowUs() - t0;
    state_.metrics = m;
    ++state_.eval_count;

    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_Decision", static_cast<int64_t>(state_.decision));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_Ev100_x10", static_cast<int64_t>(m.ev100 * 10.0f));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_Highlight_Pct10",
                      static_cast<int64_t>(m.highlight_overflow_ratio * 1000.0f));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_Shadow_Pct10",
                      static_cast<int64_t>(m.shadow_underexp_ratio * 1000.0f));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_DrSpan",
                      static_cast<int64_t>(m.dynamic_range_span));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_EvOffset_x100",
                      static_cast<int64_t>(state_.active_ev_offset * 100.0f));
    CAM_TRACE_COUNTER(TRACE_MASK_SCENE, "Scene_BacklightContrast",
                      static_cast<int64_t>(m.backlight_contrast));

    UMD_LOG_VERBOSE(UMD_LOG_SCENE,
                    "eval#%llu env=%s(EV=%.1f) dec=%s(cand=%s x%u) hl=%.2f%% sh=%.2f%% dr=%.0f(%.0f..%.0f) meanY=%.1f spec=%.2f%% rejLight=%u ev=%.2f->%.2f apply=%d us=%llu",
                    static_cast<unsigned long long>(state_.eval_count),
                    domain::EnvironmentTypeToStr(m.environment),
                    static_cast<double>(m.ev100),
                    domain::SceneDecisionToStr(state_.decision),
                    domain::SceneDecisionToStr(state_.candidate),
                    state_.candidate_streak,
                    static_cast<double>(m.highlight_overflow_ratio * 100.0f),
                    static_cast<double>(m.shadow_underexp_ratio * 100.0f),
                    static_cast<double>(m.dynamic_range_span),
                    static_cast<double>(m.p05_y), static_cast<double>(m.p98_y),
                    static_cast<double>(m.mean_y),
                    static_cast<double>(m.specular_candidate_ratio * 100.0f),
                    m.rejected_light_sources,
                    static_cast<double>(state_.target_ev_offset),
                    static_cast<double>(state_.active_ev_offset),
                    should_apply_ev ? 1 : 0,
                    static_cast<unsigned long long>(m.eval_us));

    if (out_action) {
        out_action->should_apply_ev = should_apply_ev;
        out_action->target_ev = state_.active_ev_offset;
        out_action->decision = state_.decision;
        out_action->ev_compensation = state_.active_ev_offset;
        out_action->ae_region_hint = AeRegionHint{};
        out_action->night_denoise_hint = false;
        out_action->hdr_trigger_hint = false;

        if (state_.decision == domain::SceneDecision::BACKLIGHT) {
            out_action->hdr_trigger_hint = true;
            if (!state_.ae_region.active) {
                out_action->ev_compensation =
                    ClampVal(0.35f + (m.backlight_contrast - 65.0f) * 0.008f, 0.35f, 1.00f);
                out_action->ae_region_hint.active = true;
                out_action->ae_region_hint.norm_x = 0.50f;
                out_action->ae_region_hint.norm_y = 0.525f;
                out_action->ae_region_hint.box_size = 0.40f;
                out_action->ae_region_hint.weight = 1.8f;
            } else {
                out_action->ev_compensation = 0.0f;
            }
        } else if (state_.decision == domain::SceneDecision::HIGHLIGHT_HDR) {
            out_action->hdr_trigger_hint = true;
        } else if (state_.decision == domain::SceneDecision::NIGHT) {
            out_action->night_denoise_hint = true;
            out_action->ev_compensation = 0.0f;
        }
    }
    return CAM_RESULT_SUCCESS;
}

CamResult SceneAnalyzer::Evaluate(const domain::FrameBuffer& frame,
                                  SceneEvalAction* out_action,
                                  bool force) {
    CAM_TRACE_SCOPE(TRACE_MASK_SCENE, "SceneAnalyzer::Evaluate");
    SceneFastScreenState fast{};
    CamResult r1 = EvaluateFastScreen(frame, fast, force);
    if (CAM_FAILED(r1) || CAM_IS_SCENE_NOT_MATCHED(r1)) {
        if (out_action) *out_action = SceneEvalAction{};
        return r1;
    }
    return EvaluateDetailStats(frame, fast, out_action, force);
}

domain::SceneState SceneAnalyzer::GetState() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return state_;
}

}  // namespace cam::application
