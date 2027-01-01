#pragma once

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc {

// Pure domain port for image warp execution (e.g., VPI 3.2.4 VIC backend).
class IWarpBackend {
 public:
  virtual ~IWarpBackend() = default;

  // Submit inverse warp grid for a given input/output DMA-BUF frame pair.
  // Implementations must enforce Submit-Before-Signal and avoid silent CPU memcpy fallback.
  virtual Result SubmitInverseWarp(const FrameMeta& src_frame,
                                   const FrameMeta& dst_frame,
                                   const WarpGrid& inverse_grid,
                                   const EisControlParams& params) = 0;
};

}  // namespace dvc
