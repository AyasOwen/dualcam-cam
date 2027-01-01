#pragma once

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc {

// Pure domain port for camera frame metadata & zero-copy DMA-BUF acquisition.
class IFrameSource {
 public:
  virtual ~IFrameSource() = default;

  virtual Result AcquireNextFrame(FrameMeta& out_meta) = 0;
  virtual Result ReleaseFrame(const FrameMeta& meta) = 0;
  virtual Result GetIntrinsics(CameraIntrinsics& out_intrinsics) const = 0;
  virtual Result GetExtrinsics(ImuCameraExtrinsics& out_extrinsics) const = 0;
};

}  // namespace dvc
