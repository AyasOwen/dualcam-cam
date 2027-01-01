#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc::vpi_vic {

struct VpiVicConfig {
  uint32_t default_interval = 32;         // Power of 2 in [1, 128]
  uint32_t stream_rotate_interval = 512;  // Rotate VPIStream every 512 dynamic payloads (< 1024 VIC slot cap)
  bool allow_nv12_block_linear = true;
};

constexpr bool IsPowerOfTwo(uint32_t v) noexcept {
  return v != 0 && (v & (v - 1U)) == 0;
}

// Align requested WarpGrid control-point interval to a power of 2 in [1, 128].
// Fail-Closed on 0 or > 128 (or if requested is already > 128).
// Returns:
//   Result::kOk        if already a valid power of 2 in [1, 128]
//   Result::kDegraded  if rounded up to next power of 2 in [1, 128]
//   Result::kErrInvalidArg if 0 or > 128
inline Result AlignPowerOfTwoInterval(uint32_t requested, uint32_t& out_aligned) noexcept {
  if (requested == 0 || requested > 128U) {
    out_aligned = 0;
    return Result::kErrInvalidArg;
  }
  if (IsPowerOfTwo(requested)) {
    out_aligned = requested;
    return Result::kOk;
  }
  uint32_t p = 1U;
  while (p < requested && p < 128U) {
    p <<= 1U;
  }
  out_aligned = p;
  return Result::kDegraded;
}

// Strictly validate VPI 3.2.4 VIC + NV12 (PL/BL) frame & warp grid constraints.
// Fail-Closed: rejects odd dimensions, mismatched src/dst, invalid dmabuf_fd, or malformed grid.
inline Result ValidateVicNv12Submission(const FrameMeta& src,
                                        const FrameMeta& dst,
                                        const WarpGrid& grid) noexcept {
  if (src.width == 0 || src.height == 0 || dst.width == 0 || dst.height == 0) {
    return Result::kErrInvalidArg;
  }
  if (src.width != dst.width || src.height != dst.height) {
    return Result::kErrInvalidArg;
  }
  // NV12 (4:2:0) on VPI_BACKEND_VIC requires strictly even width & height
  if ((src.width & 1U) != 0 || (src.height & 1U) != 0) {
    return Result::kErrInvalidArg;
  }
  // Zero-copy DMA-BUF handle required; forbid silent CPU memcpy fallback
  if (src.dmabuf_fd < 0 || dst.dmabuf_fd < 0) {
    return Result::kErrInvalidArg;
  }
  if (grid.image_width != src.width || grid.image_height != src.height) {
    return Result::kErrInvalidArg;
  }
  if (grid.grid_cols < 2 || grid.grid_rows < 2) {
    return Result::kErrInvalidArg;
  }
  const size_t expected_pts =
      static_cast<size_t>(grid.grid_cols) * static_cast<size_t>(grid.grid_rows);
  if (grid.points.size() != expected_pts) {
    return Result::kErrInvalidArg;
  }
  return Result::kOk;
}

// Resample caller's WarpGrid (uniformly spanning [0, width-1] x [0, height-1]) at a
// VPIWarpMap control point's pixel coordinate (x_px, y_px) = (c * horiz_interval, r * vert_interval).
// VPI places sparse warp-map control points at exact multiples of the interval even when
// width/height is not divisible by the interval (e.g. H=720 with vert_interval=64 or 128 puts
// the final row past H-1=719 at y=768). Clamping y_px to H-1 compresses the last cell's slope
// and biases pixels near the bottom edge. Instead, clamp the cell index to [0, grid_dim - 2]
// and linearly extrapolate outside [0, dim - 1] to preserve the exact local Jacobian.
inline void ResampleWarpGridAtPixel(const WarpGrid& grid,
                                    float x_px,
                                    float y_px,
                                    float& out_src_x,
                                    float& out_src_y) noexcept {
  const float max_x = static_cast<float>(grid.image_width > 1U ? grid.image_width - 1U : 1U);
  const float max_y = static_cast<float>(grid.image_height > 1U ? grid.image_height - 1U : 1U);

  const float u = (grid.image_width > 1U)
                      ? (x_px / max_x) * static_cast<float>(grid.grid_cols - 1U)
                      : 0.0F;
  const float v = (grid.image_height > 1U)
                      ? (y_px / max_y) * static_cast<float>(grid.grid_rows - 1U)
                      : 0.0F;

  const uint32_t c0 = (u <= 0.0F)
                          ? 0U
                          : std::min<uint32_t>(static_cast<uint32_t>(std::floor(u)),
                                               grid.grid_cols - 2U);
  const uint32_t c1 = c0 + 1U;
  const float fc = u - static_cast<float>(c0);

  const uint32_t r0 = (v <= 0.0F)
                          ? 0U
                          : std::min<uint32_t>(static_cast<uint32_t>(std::floor(v)),
                                               grid.grid_rows - 2U);
  const uint32_t r1 = r0 + 1U;
  const float fr = v - static_cast<float>(r0);

  const WarpPoint& p00 = grid.points[r0 * grid.grid_cols + c0];
  const WarpPoint& p01 = grid.points[r0 * grid.grid_cols + c1];
  const WarpPoint& p10 = grid.points[r1 * grid.grid_cols + c0];
  const WarpPoint& p11 = grid.points[r1 * grid.grid_cols + c1];

  const float x0 = p00.src_x + fc * (p01.src_x - p00.src_x);
  const float x1 = p10.src_x + fc * (p11.src_x - p10.src_x);
  const float y0 = p00.src_y + fc * (p01.src_y - p00.src_y);
  const float y1 = p10.src_y + fc * (p11.src_y - p10.src_y);

  out_src_x = x0 + fr * (x1 - x0);
  out_src_y = y0 + fr * (y1 - y0);
}

// Pure tracking state for 512-payload VPIStream rotation (prevents VPI 3.2.4 VIC
// single-stream 1,024-slot hard cap OOM).
class StreamRotationTracker {
 public:
  explicit StreamRotationTracker(uint32_t rotate_interval = 512) noexcept
      : rotate_interval_(rotate_interval == 0 ? 512U : rotate_interval) {}

  bool ShouldRotate() const noexcept {
    return current_payloads_ >= rotate_interval_;
  }

  void OnPayloadCreated() noexcept {
    ++current_payloads_;
    ++total_payloads_;
  }

  void OnStreamRotated() noexcept {
    current_payloads_ = 0;
    ++total_rotations_;
  }

  uint32_t current_payloads() const noexcept { return current_payloads_; }
  uint32_t rotate_interval() const noexcept { return rotate_interval_; }
  uint64_t total_payloads() const noexcept { return total_payloads_; }
  uint64_t total_rotations() const noexcept { return total_rotations_; }

 private:
  uint32_t rotate_interval_ = 512;
  uint32_t current_payloads_ = 0;
  uint64_t total_payloads_ = 0;
  uint64_t total_rotations_ = 0;
};

}  // namespace dvc::vpi_vic
