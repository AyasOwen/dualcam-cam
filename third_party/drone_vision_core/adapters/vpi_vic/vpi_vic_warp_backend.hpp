#pragma once

#include <memory>

#include "adapters/vpi_vic/vpi_vic_policy.hpp"
#include "ports/result.hpp"
#include "ports/types.hpp"
#include "ports/warp_backend.hpp"

namespace dvc::vpi_vic {

// Jetson Orin Nano VPI 3.2.4 VIC hardware warp backend implementing IWarpBackend.
// Constraints enforced:
//   - VPI_BACKEND_VIC + NV12 (PL/BL) strictly even dimensions
//   - WarpMap interval aligned to power of 2 in [1, 128]
//   - Double-buffered VPIStream rotation every 512 dynamic payloads (avoids 1,024-slot OOM)
//   - Zero-copy dmabuf_fd via vpiImageCreateWrapper/vpiImageSetWrapper (VPI_IMAGE_BUFFER_NVBUFFER)
//   - Full-path RAII cleanup to prevent fd/Payload/Stream leaks
//
// When built with DRONE_VISION_ENABLE_VPI=OFF (PC default), SubmitInverseWarp fails closed
// with Result::kErrUnsupported.
class VpiVicWarpBackend final : public IWarpBackend {
 public:
  explicit VpiVicWarpBackend(VpiVicConfig config = {});
  ~VpiVicWarpBackend() override;

  VpiVicWarpBackend(const VpiVicWarpBackend&) = delete;
  VpiVicWarpBackend& operator=(const VpiVicWarpBackend&) = delete;
  VpiVicWarpBackend(VpiVicWarpBackend&&) noexcept;
  VpiVicWarpBackend& operator=(VpiVicWarpBackend&&) noexcept;

  // Pre-create active + standby VPIStreams and start the async rotation worker.
  // Call on a background non-render thread pinned to e.g. {0, 4, 5} so VPI worker
  // threads inherit non-render/non-KMD affinity and the frame hot path runs zero vpiStreamCreate.
  Result PrewarmStreams();

  // Prewarm full VIC pipeline off the hot path: streams, NvBuf VPIImage wrappers, cached
  // VPIWarpMap allocation, and one identity vpiCreateRemap + Submit + Sync pass so the first
  // real warped frame on CHI_PrevRender incurs zero lazy allocation or cold shader/VIC setup.
  Result PrewarmPipeline(int32_t src_fd,
                         int32_t dst_fd,
                         uint32_t width,
                         uint32_t height,
                         uint32_t horiz_interval = 32U,
                         uint32_t vert_interval = 32U);

  Result SubmitInverseWarp(const FrameMeta& src_frame,
                           const FrameMeta& dst_frame,
                           const WarpGrid& inverse_grid,
                           const EisControlParams& params) override;

  uint64_t total_payloads() const noexcept;
  uint64_t total_rotations() const noexcept;
  const VpiVicConfig& config() const noexcept { return config_; }

 private:
  struct Impl;
  VpiVicConfig config_{};
  std::unique_ptr<Impl> impl_;
};

}  // namespace dvc::vpi_vic
