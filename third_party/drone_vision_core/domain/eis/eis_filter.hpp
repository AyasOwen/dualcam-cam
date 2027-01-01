#pragma once

#include <cstdint>
#include <vector>

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc::eis {

// Baseline EIS defaults verified across 59 real sequences (overridable by caller).
inline constexpr RsTimestampAnchor kBaselineRsAnchor = kDefaultRsTimestampAnchor;
inline constexpr double kBaselineSceneRateThresholdRadS = kDefaultSceneRateThresholdRadS;
inline constexpr double kBaselineLowDynamicCutoffHz = kDefaultLowDynamicCutoffHz;
inline constexpr double kBaselineHighDynamicCutoffHz = kDefaultHighDynamicCutoffHz;
inline constexpr double kBaselineZoomFactor = kDefaultBaselineZoom;

// Convert frame timestamp to Rolling Shutter reference start timestamp.
// Under CENTER anchor (default): t_ref = tsc_sof_ns - 0.5 * readout_time_ns.
constexpr int64_t ComputeRsReferenceTimestampNs(
    int64_t tsc_sof_ns,
    uint64_t readout_time_ns,
    RsTimestampAnchor anchor = kBaselineRsAnchor) noexcept {
  if (anchor == RsTimestampAnchor::kCenter && readout_time_ns > 0ULL) {
    return tsc_sof_ns - static_cast<int64_t>(readout_time_ns / 2ULL);
  }
  return tsc_sof_ns;
}

// Select SceneState baseline cutoff frequency from angular velocity norm (rad/s).
// Default: < 0.51 rad/s -> 1.5 Hz (low dynamic), >= 0.51 rad/s -> 2.0 Hz (high dynamic).
constexpr double SelectSceneCutoffHz(
    double gyro_norm_rad_s,
    double rate_threshold_rad_s = kBaselineSceneRateThresholdRadS,
    double low_dynamic_cutoff_hz = kBaselineLowDynamicCutoffHz,
    double high_dynamic_cutoff_hz = kBaselineHighDynamicCutoffHz) noexcept {
  return (gyro_norm_rad_s >= rate_threshold_rad_s) ? high_dynamic_cutoff_hz
                                                   : low_dynamic_cutoff_hz;
}

// Linear interpolation of raw gyroscope angular velocity at target_ns.
// Returns Result::kOk on interior hit, Result::kClampedToBoundary if clamped
// when allow_clamp == true, or FAILED(rc) if out-of-range / invalid.
Result InterpolateGyroLinear(const std::vector<ImuSample>& samples,
                             int64_t target_ns,
                             Vec3& out_gyro,
                             bool allow_clamp = false) noexcept;

// Slerp interpolation of attitude trajectory at target_ns.
Result InterpolateAttitudeSlerp(const std::vector<AttitudeSample>& trajectory,
                                int64_t target_ns,
                                Quat& out_q,
                                bool allow_clamp = false) noexcept;

// Zoom-Aware cutoff frequency mapping:
//   zoom == 1.0 (wide) -> wide_cutoff_hz (keeps FOV, less aggressive crop)
//   zoom >= zoom_ref_for_tele (tele) -> tele_cutoff_hz (stronger stabilization)
Result ComputeZoomAwareCutoffHz(const EisControlParams& params, double& out_cutoff_hz) noexcept;

// Causal + zero-phase (forward-backward) first-order low-pass filter on SO(3) attitudes,
// blended with raw attitude by params.blend_alpha.
Result FilterAttitudeZoomAware(const std::vector<AttitudeSample>& raw_attitudes,
                               const EisControlParams& params,
                               std::vector<AttitudeSample>& out_smoothed);

}  // namespace dvc::eis
