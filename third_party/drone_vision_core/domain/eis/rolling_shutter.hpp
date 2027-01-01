#pragma once

#include <cstdint>
#include <vector>

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc::eis {

// Validate camera intrinsics & frame metadata (Fail-Closed).
Result ValidateFrameAndIntrinsics(const FrameMeta& frame,
                                  const CameraIntrinsics& intrinsics) noexcept;

// Compute row timestamp according to readout_time_ns and readout_direction.
// Assumes frame.timestamp_ns marks exposure start of the first read-out row.
Result ComputeRowTimestampNs(const FrameMeta& frame,
                             double row_y,
                             int64_t& out_row_ns) noexcept;

// Compute inverse homography (stabilized output pixel -> raw input pixel)
// for pure rotation: H_inv = K_raw * R_raw_from_stab * K_stab^-1
// where K_stab applies zoom_factor around (cx, cy).
Result ComputeInverseHomography(const CameraIntrinsics& intrinsics,
                                const Quat& q_stab_to_raw,
                                double zoom_factor,
                                Mat3& out_h_inv) noexcept;

// Project a 2D pixel coordinate through a row-major 3x3 homography.
Result ProjectPixel(const Mat3& h,
                    double x,
                    double y,
                    double& out_x,
                    double& out_y) noexcept;

// Generate inverse Rolling-Shutter warp grid for a frame.
// For each grid row, interpolates both raw and stabilized attitude at row timestamp,
// then computes stabilized -> raw mapping.
Result GenerateInverseWarpGrid(const FrameMeta& frame,
                               const CameraIntrinsics& intrinsics,
                               const std::vector<AttitudeSample>& raw_attitudes,
                               const std::vector<AttitudeSample>& stab_attitudes,
                               const EisControlParams& params,
                               uint32_t grid_cols,
                               uint32_t grid_rows,
                               WarpGrid& out_grid);

// Solve minimum valid crop ratio (<= 1.0) in the source frame so that every output
// corner remains inside [0, W-1] x [0, H-1] under the given inverse warp grid or
// zoom-1.0 uncropped inverse mapping.
// Also outputs required minimum zoom_factor (= 1.0 / crop_ratio).
Result SolveMinCropRatio(const FrameMeta& frame,
                         const CameraIntrinsics& intrinsics,
                         const std::vector<AttitudeSample>& raw_attitudes,
                         const std::vector<AttitudeSample>& stab_attitudes,
                         double& out_crop_ratio,
                         double& out_min_zoom) noexcept;

struct CropClampStats {
  uint64_t clamped_frames = 0;
  double min_crop_before = 1.0;
  double min_crop_after = 1.0;
};

// Adaptive crop-bounded smoothing clamp:
// Ensures every sample in stab_attitudes keeps valid crop ratio >= params.min_crop_ratio
// by smoothly pulling excessive compensation back toward raw attitude via Slerp.
// Returns Result::kOk if no frame was clamped, Result::kDegraded if any frame was clamped
// (explicitly reported via out_stats.clamped_frames), or FAILED(rc) on invalid input.
Result ClampAttitudeToMinCrop(const FrameMeta& frame_template,
                              const CameraIntrinsics& intrinsics,
                              const std::vector<AttitudeSample>& raw_attitudes,
                              std::vector<AttitudeSample>& io_stab_attitudes,
                              const EisControlParams& params,
                              CropClampStats& out_stats) noexcept;

}  // namespace dvc::eis
