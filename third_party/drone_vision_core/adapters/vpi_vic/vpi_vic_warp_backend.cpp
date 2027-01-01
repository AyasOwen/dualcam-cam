#include "adapters/vpi_vic/vpi_vic_warp_backend.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#if defined(DVC_ENABLE_VPI)
#include <vpi/Image.h>
#include <vpi/Status.h>
#include <vpi/Stream.h>
#include <vpi/VPI.h>
#include <vpi/WarpMap.h>
#include <vpi/algo/Remap.h>
#endif

namespace dvc::vpi_vic {

#if defined(DVC_ENABLE_VPI)
namespace {

struct ScopedVpiStream {
  VPIStream handle = nullptr;
  void Reset() noexcept {
    if (handle != nullptr) {
      vpiStreamSync(handle);
      vpiStreamDestroy(handle);
      handle = nullptr;
    }
  }
  ~ScopedVpiStream() { Reset(); }
  ScopedVpiStream() = default;
  ScopedVpiStream(const ScopedVpiStream&) = delete;
  ScopedVpiStream& operator=(const ScopedVpiStream&) = delete;
};

struct ScopedVpiImage {
  VPIImage handle = nullptr;
  void Reset() noexcept {
    if (handle != nullptr) {
      vpiImageDestroy(handle);
      handle = nullptr;
    }
  }
  ~ScopedVpiImage() { Reset(); }
  ScopedVpiImage() = default;
  ScopedVpiImage(const ScopedVpiImage&) = delete;
  ScopedVpiImage& operator=(const ScopedVpiImage&) = delete;
};

struct ScopedVpiPayload {
  VPIPayload handle = nullptr;
  void Reset() noexcept {
    if (handle != nullptr) {
      vpiPayloadDestroy(handle);
      handle = nullptr;
    }
  }
  ~ScopedVpiPayload() { Reset(); }
  ScopedVpiPayload() = default;
  ScopedVpiPayload(const ScopedVpiPayload&) = delete;
  ScopedVpiPayload& operator=(const ScopedVpiPayload&) = delete;
};

struct ScopedWarpMap {
  VPIWarpMap map{};
  bool allocated = false;
  void Reset() noexcept {
    if (allocated) {
      vpiWarpMapFreeData(&map);
      map = VPIWarpMap{};
      allocated = false;
    }
  }
  ~ScopedWarpMap() { Reset(); }
  ScopedWarpMap() = default;
  ScopedWarpMap(const ScopedWarpMap&) = delete;
  ScopedWarpMap& operator=(const ScopedWarpMap&) = delete;
};

uint32_t ComputeAlignedInterval(uint32_t image_dim, uint32_t grid_count, uint32_t fallback) noexcept {
  if (grid_count < 2 || image_dim < 2) {
    return fallback;
  }
  const uint32_t raw_step = static_cast<uint32_t>(
      std::lround(static_cast<double>(image_dim - 1) / static_cast<double>(grid_count - 1)));
  uint32_t aligned = fallback;
  if (FAILED(AlignPowerOfTwoInterval(raw_step == 0 ? 1U : raw_step, aligned))) {
    return fallback;
  }
  return aligned;
}

}  // namespace

struct VpiVicWarpBackend::Impl {
  // Double-buffered streams for safe 512-payload rotation without stalling or leaking
  ScopedVpiStream active_stream;
  ScopedVpiStream standby_stream;
  ScopedVpiImage src_wrapper;
  ScopedVpiImage dst_wrapper;
  ScopedWarpMap cached_map;
  int32_t cached_src_fd = -1;
  int32_t cached_dst_fd = -1;
  uint32_t cached_width = 0;
  uint32_t cached_height = 0;
  uint32_t cached_horiz_interval = 0;
  uint32_t cached_vert_interval = 0;
  StreamRotationTracker tracker;
  bool initialized = false;

  explicit Impl(uint32_t rotate_interval) : tracker(rotate_interval) {}
  ~Impl() { Reset(); }

  void Reset() noexcept {
    cached_map.Reset();
    cached_width = 0;
    cached_height = 0;
    cached_horiz_interval = 0;
    cached_vert_interval = 0;

    dst_wrapper.Reset();
    src_wrapper.Reset();
    cached_src_fd = -1;
    cached_dst_fd = -1;

    standby_stream.Reset();
    active_stream.Reset();
    initialized = false;
  }

  Result EnsureInitialized(int32_t src_fd, int32_t dst_fd) {
    if (initialized) {
      return Result::kOk;
    }
    if (vpiStreamCreate(VPI_BACKEND_VIC, &active_stream.handle) != VPI_SUCCESS) {
      Reset();
      return Result::kErrIoFailed;
    }
    if (vpiStreamCreate(VPI_BACKEND_VIC, &standby_stream.handle) != VPI_SUCCESS) {
      Reset();
      return Result::kErrIoFailed;
    }

    VPIImageData src_data{};
    src_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    src_data.buffer.fd = src_fd;
    if (vpiImageCreateWrapper(&src_data, nullptr, VPI_BACKEND_VIC, &src_wrapper.handle) !=
        VPI_SUCCESS) {
      Reset();
      return Result::kErrIoFailed;
    }

    VPIImageData dst_data{};
    dst_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    dst_data.buffer.fd = dst_fd;
    if (vpiImageCreateWrapper(&dst_data, nullptr, VPI_BACKEND_VIC, &dst_wrapper.handle) !=
        VPI_SUCCESS) {
      Reset();
      return Result::kErrIoFailed;
    }

    cached_src_fd = src_fd;
    cached_dst_fd = dst_fd;
    initialized = true;
    return Result::kOk;
  }

  Result EnsureWarpMap(uint32_t width, uint32_t height,
                       uint32_t horiz_interval, uint32_t vert_interval) {
    if (cached_map.allocated &&
        cached_width == width &&
        cached_height == height &&
        cached_horiz_interval == horiz_interval &&
        cached_vert_interval == vert_interval) {
      return Result::kOk;
    }
    cached_map.Reset();
    cached_width = 0;
    cached_height = 0;
    cached_horiz_interval = 0;
    cached_vert_interval = 0;

    cached_map.map.grid.numHorizRegions = 1;
    cached_map.map.grid.numVertRegions = 1;
    cached_map.map.grid.regionWidth[0] = static_cast<int16_t>(width);
    cached_map.map.grid.regionHeight[0] = static_cast<int16_t>(height);
    cached_map.map.grid.horizInterval[0] = static_cast<int16_t>(horiz_interval);
    cached_map.map.grid.vertInterval[0] = static_cast<int16_t>(vert_interval);

    if (vpiWarpMapAllocData(&cached_map.map) != VPI_SUCCESS) {
      return Result::kErrIoFailed;
    }
    cached_map.allocated = true;
    cached_width = width;
    cached_height = height;
    cached_horiz_interval = horiz_interval;
    cached_vert_interval = vert_interval;
    return Result::kOk;
  }

  Result RotateStreamIfNeeded() {
    if (!tracker.ShouldRotate()) {
      return Result::kOk;
    }
    // Sync and safely destroy retiring stream, swap in standby, allocate fresh standby
    active_stream.Reset();
    std::swap(active_stream.handle, standby_stream.handle);
    if (vpiStreamCreate(VPI_BACKEND_VIC, &standby_stream.handle) != VPI_SUCCESS) {
      return Result::kErrIoFailed;
    }
    tracker.OnStreamRotated();
    return Result::kOk;
  }
};
#else
struct VpiVicWarpBackend::Impl {
  StreamRotationTracker tracker;
  explicit Impl(uint32_t rotate_interval) : tracker(rotate_interval) {}
};
#endif

VpiVicWarpBackend::VpiVicWarpBackend(VpiVicConfig config)
    : config_(config), impl_(std::make_unique<Impl>(config.stream_rotate_interval)) {}

VpiVicWarpBackend::~VpiVicWarpBackend() = default;
VpiVicWarpBackend::VpiVicWarpBackend(VpiVicWarpBackend&&) noexcept = default;
VpiVicWarpBackend& VpiVicWarpBackend::operator=(VpiVicWarpBackend&&) noexcept = default;

uint64_t VpiVicWarpBackend::total_payloads() const noexcept {
  return impl_ ? impl_->tracker.total_payloads() : 0;
}

uint64_t VpiVicWarpBackend::total_rotations() const noexcept {
  return impl_ ? impl_->tracker.total_rotations() : 0;
}

Result VpiVicWarpBackend::SubmitInverseWarp(const FrameMeta& src_frame,
                                            const FrameMeta& dst_frame,
                                            const WarpGrid& inverse_grid,
                                            const EisControlParams& /*params*/) {
  // Always enforce NV12 even dimensions, zero-copy dmabuf_fd, and WarpGrid validity first
  const Result v_rc = ValidateVicNv12Submission(src_frame, dst_frame, inverse_grid);
  if (FAILED(v_rc)) {
    return v_rc;
  }

  uint32_t default_aligned = 0;
  if (FAILED(AlignPowerOfTwoInterval(config_.default_interval, default_aligned))) {
    return Result::kErrInvalidArg;
  }

#if defined(DVC_ENABLE_VPI)
  const Result init_rc = impl_->EnsureInitialized(src_frame.dmabuf_fd, dst_frame.dmabuf_fd);
  if (FAILED(init_rc)) {
    return init_rc;
  }

  const Result rot_rc = impl_->RotateStreamIfNeeded();
  if (FAILED(rot_rc)) {
    return rot_rc;
  }

  // Update external zero-copy dmabuf wrappers via VPI 3.2.4 Image.h API only when fd changed
  if (src_frame.dmabuf_fd != impl_->cached_src_fd) {
    VPIImageData src_data{};
    src_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    src_data.buffer.fd = src_frame.dmabuf_fd;
    if (vpiImageSetWrapper(impl_->src_wrapper.handle, &src_data) != VPI_SUCCESS) {
      impl_->cached_src_fd = -1;
      return Result::kErrIoFailed;
    }
    impl_->cached_src_fd = src_frame.dmabuf_fd;
  }

  if (dst_frame.dmabuf_fd != impl_->cached_dst_fd) {
    VPIImageData dst_data{};
    dst_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    dst_data.buffer.fd = dst_frame.dmabuf_fd;
    if (vpiImageSetWrapper(impl_->dst_wrapper.handle, &dst_data) != VPI_SUCCESS) {
      impl_->cached_dst_fd = -1;
      return Result::kErrIoFailed;
    }
    impl_->cached_dst_fd = dst_frame.dmabuf_fd;
  }

  // Reuse cached sparse VPIWarpMap with power-of-2 grid intervals in [1, 128]
  const uint32_t horiz_interval =
      ComputeAlignedInterval(src_frame.width, inverse_grid.grid_cols, default_aligned);
  const uint32_t vert_interval =
      ComputeAlignedInterval(src_frame.height, inverse_grid.grid_rows, default_aligned);
  const Result map_rc =
      impl_->EnsureWarpMap(src_frame.width, src_frame.height, horiz_interval, vert_interval);
  if (FAILED(map_rc)) {
    return map_rc;
  }

  // Bilinearly resample caller's WarpGrid onto VPIWarpMap's power-of-2 control points.
  // VPI places control point (c, r) at exact pixel coordinate (c * horiz_interval, r * vert_interval)
  // even when W/H is not a multiple of the interval (e.g. H=720, interval=64/128 -> last row at 768).
  // ResampleWarpGridAtPixel extrapolates linearly beyond W-1/H-1 to preserve the exact slope.
  VPIWarpMap& warp_map = impl_->cached_map.map;
  const int32_t dst_cols = warp_map.numHorizPoints;
  const int32_t dst_rows = warp_map.numVertPoints;
  for (int32_t r = 0; r < dst_rows; ++r) {
    const float y_px = static_cast<float>(static_cast<uint32_t>(r) * vert_interval);
    auto* kp_row = reinterpret_cast<VPIKeypointF32*>(
        reinterpret_cast<uint8_t*>(warp_map.keypoints) + r * warp_map.pitchBytes);
    for (int32_t c = 0; c < dst_cols; ++c) {
      const float x_px = static_cast<float>(static_cast<uint32_t>(c) * horiz_interval);
      ResampleWarpGridAtPixel(inverse_grid, x_px, y_px, kp_row[c].x, kp_row[c].y);
    }
  }

  ScopedVpiPayload payload;
  if (vpiCreateRemap(VPI_BACKEND_VIC, &warp_map, &payload.handle) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }
  impl_->tracker.OnPayloadCreated();

  if (vpiSubmitRemap(impl_->active_stream.handle, VPI_BACKEND_VIC, payload.handle,
                     impl_->src_wrapper.handle, impl_->dst_wrapper.handle,
                     VPI_INTERP_LINEAR, VPI_BORDER_ZERO, 0) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }

  // Submit-Before-Signal: ensure remap finishes on VIC before releasing dynamic payload
  if (vpiStreamSync(impl_->active_stream.handle) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }
  return Result::kOk;
#else
  return Result::kErrUnsupported;
#endif
}

}  // namespace dvc::vpi_vic
