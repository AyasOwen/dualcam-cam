#pragma once

#include <array>
#include <cstdint>
#include <mutex>

#include "cam_core/domain/camera_types.hpp"
#include "cam_result.h"

namespace cam::application {

struct AeRegionHint {
    bool active{false};
    float norm_x{0.50f};
    float norm_y{0.52f};
    float box_size{0.40f};
    float weight{1.5f};
};

struct SceneEvalAction {
    bool should_apply_ev{false};
    float target_ev{0.0f};
    float ev_compensation{0.0f};      // Signed EV hint (negative for highlight, positive reserved for BACKLIGHT)
    AeRegionHint ae_region_hint{};    // Foreground metering hint for BACKLIGHT (mutually exclusive with Tap-to-AE)
    bool night_denoise_hint{false};   // Reserved strong denoise hint for NIGHT
    bool hdr_trigger_hint{false};     // Reserved AEB HDR hint for HIGHLIGHT_HDR / BACKLIGHT
    domain::SceneDecision decision{domain::SceneDecision::NORMAL};
};

/**
 * @brief Lightweight Seq1 fast-screen output handed from SceneAnalysisNode::Seq1
 * to SceneAnalysisNode::Seq2 (full 160x90 histogram, glare clustering & FSM).
 */
struct SceneFastScreenState {
    bool should_run_detail{false};
    uint64_t eval_start_us{0};
    uint64_t now_us{0};
    float fast_mean_y{0.0f};
    float fast_fg_y{0.0f};
    float fast_bg_y{0.0f};
    float fast_ev100{0.0f};
    domain::SceneDecision fast_hint{domain::SceneDecision::NORMAL};
};

/**
 * @brief Zero-copy Adaptive Scene Analyzer & Highlight-Weighted AE Controller (libcam_chi.so).
 *
 * Samples a 160x90 grid directly from zero-copy NV12 Y/UV planes (<0.5ms) at throttled
 * frequency (default 15Hz; skipped frames return CAM_RESULT_SCENE_NOT_MATCHED in <1us):
 *   - Highlight overflow ratio (Y > 240)
 *   - Shadow underexposure ratio (Y < 35)
 *   - Dynamic range span (P98 - P05)
 *   - Sparse specular glare candidates (Y > 225, |Cb-128|+|Cr-128| < 18, local contrast > 45)
 *   - Hysteresis + consecutive N-frame confirmation + cooldown state machine
 *   - Smooth Highlight-Weighted AE EV offset ramp (-0.3 .. -1.5 EV), automatically yielding
 *     to user Tap-to-AE ROI or AEB burst priority.
 */
class SceneAnalyzer {
public:
    static constexpr int kGridW = 160;
    static constexpr int kGridH = 90;

    SceneAnalyzer();

    void SetEnabled(bool enable);
    void SetHighlightAeEnabled(bool enable);
    void SetEvalHz(uint32_t hz);
    void SetConfirmStreak(uint32_t streak);
    void SetCooldownMs(uint32_t cooldown_ms);
    void SetGlareMode(domain::GlareMode mode);
    void SetGlareOverlay(bool enable);
    void ResetGlareTracks();

    // Priority gates: user Tap-to-AE ROI & instant AEB burst override automatic Highlight AE
    void SetAeRegionState(const domain::AeRegionConfig& region);
    void SetAebSuspended(bool suspended);

    // Evaluate one zero-copy NV12 frame (throttled to eval_hz unless force == true).
    // Returns CAM_RESULT_SCENE_NOT_MATCHED when disabled or skipped by throttle.
    CamResult Evaluate(const domain::FrameBuffer& frame,
                       SceneEvalAction* out_action = nullptr,
                       bool force = false);

    // Multi-stage CamX DRQ split for SceneAnalysisNode:
    //   Seq1 (CRITICAL): Ultra-fast 32x18 core luma/backlight/night screen (<50us) -> signals Seq1Fence
    //   Seq2 (NORMAL)  : Full 160x90 histogram P05/P98, glare BFS & hysteresis FSM -> publishes EV action
    CamResult EvaluateFastScreen(const domain::FrameBuffer& frame,
                                 SceneFastScreenState& out_fast,
                                 bool force = false);
    CamResult EvaluateDetailStats(const domain::FrameBuffer& frame,
                                  const SceneFastScreenState& fast,
                                  SceneEvalAction* out_action = nullptr,
                                  bool force = false);

    // Fetch active sparse glare ROIs. Returns CAM_RESULT_SCENE_NOT_MATCHED when glare mode
    // is OFF or no specular glare ROIs are active (zero-overhead skip for downstream remover).
    CamResult GetActiveGlareRois(std::vector<domain::GlareRoi>& out_rois,
                                 bool* out_draw_overlay = nullptr) const;

    // Single-lock fast snapshot for DRQ SceneAnalysis -> SyncedDualFrame attachment (60Hz hot path)
    void SnapshotFrameOverlay(std::vector<domain::GlareRoi>& out_rois,
                              std::vector<domain::GlareRoi>& out_light_rois,
                              bool& out_overlay,
                              domain::SceneDecision& out_decision) const;

    domain::SceneState GetState() const;

private:
    struct TrackedGlareRoi {
        domain::GlareRoi roi{};
        int seen_streak{0};
        int missed_evals{0};
        bool confirmed{false};
    };

    static uint64_t SteadyNowUs();
    domain::SceneDecision ClassifyWithHysteresis(const domain::SceneMetrics& m,
                                                 const domain::FrameMetadata& meta,
                                                 domain::SceneDecision current) const;
    CamResult ExtractGlareRoisLocked(domain::EnvironmentType env,
                                     float frame_mean_y,
                                     int frame_p98,
                                     uint32_t* out_non_light_cells,
                                     uint32_t* out_rejected_lights);
    void UpdateGlareTracksLocked(const std::vector<domain::GlareRoi>& raw_rois,
                                 const std::vector<domain::GlareRoi>& light_rois);

    mutable std::mutex mtx_;
    domain::SceneState state_{};

    uint32_t eval_hz_{15};
    uint32_t confirm_streak_req_{5};
    uint64_t cooldown_us_{800000ULL};
    bool aeb_suspended_{false};

    uint64_t last_eval_ts_us_{0};
    uint64_t last_transition_ts_us_{0};
    uint64_t last_ev_ramp_ts_us_{0};
    float last_applied_ev_{0.0f};
    float prev_mean_y_{0.0f};

    // Preallocated 160x90 scratch grids (zero per-frame heap allocation)
    std::array<uint8_t, kGridW * kGridH> grid_y_{};
    std::array<uint8_t, kGridW * kGridH> grid_chroma_{};
    std::array<uint8_t, kGridW * kGridH> grid_spec_{};
    std::array<uint8_t, kGridW * kGridH> bfs_visited_{};
    std::array<int, kGridW * kGridH> bfs_queue_{};
    std::vector<TrackedGlareRoi> glare_tracks_;
};

}  // namespace cam::application
