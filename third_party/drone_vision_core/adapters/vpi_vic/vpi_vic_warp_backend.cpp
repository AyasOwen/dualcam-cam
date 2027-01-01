#include "adapters/vpi_vic/vpi_vic_warp_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

#if defined(DVC_ENABLE_VPI)
#include <cstdlib>
#include <dlfcn.h>
#include <pthread.h>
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

// Runtime lazy-loader for libnvvpi.so.3 (eliminates static DT_NEEDED dependency so
// processes with eisEnable=0 avoid ~14.3 MB static ELF PSS overhead).
struct VpiDynamicApi {
  void* handle = nullptr;
  bool loaded = false;
  bool attempted = false;
  std::mutex load_mtx;

  decltype(&::vpiStreamCreate) StreamCreate = nullptr;
  decltype(&::vpiStreamSync) StreamSync = nullptr;
  decltype(&::vpiStreamDestroy) StreamDestroy = nullptr;
  decltype(&::vpiImageCreateWrapper) ImageCreateWrapper = nullptr;
  decltype(&::vpiImageSetWrapper) ImageSetWrapper = nullptr;
  decltype(&::vpiImageDestroy) ImageDestroy = nullptr;
  decltype(&::vpiWarpMapAllocData) WarpMapAllocData = nullptr;
  decltype(&::vpiWarpMapFreeData) WarpMapFreeData = nullptr;
  decltype(&::vpiCreateRemap) CreateRemap = nullptr;
  decltype(&::vpiSubmitRemap) SubmitRemap = nullptr;
  decltype(&::vpiPayloadDestroy) PayloadDestroy = nullptr;

  static VpiDynamicApi& Instance() noexcept {
    static VpiDynamicApi api;
    return api;
  }

  bool EnsureLoaded() noexcept {
    std::lock_guard<std::mutex> lk(load_mtx);
    if (loaded) {
      return true;
    }
    if (attempted) {
      return false;
    }
    attempted = true;

    const char* env_path = std::getenv("CAM_VPI_LIB_PATH");
    if (env_path != nullptr && env_path[0] != '\0') {
      handle = ::dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
    } else {
      handle = ::dlopen("libnvvpi.so.3", RTLD_LAZY | RTLD_LOCAL);
      if (!handle) {
        handle = ::dlopen("/opt/nvidia/vpi3/lib/aarch64-linux-gnu/libnvvpi.so.3",
                          RTLD_LAZY | RTLD_LOCAL);
      }
    }
    if (!handle) {
      return false;
    }

    auto load_sym = [this](const char* name, auto& fn_ptr) -> bool {
      void* sym = ::dlsym(handle, name);
      if (!sym) {
        return false;
      }
      fn_ptr = reinterpret_cast<std::remove_reference_t<decltype(fn_ptr)>>(sym);
      return true;
    };

    const bool ok =
        load_sym("vpiStreamCreate", StreamCreate) &&
        load_sym("vpiStreamSync", StreamSync) &&
        load_sym("vpiStreamDestroy", StreamDestroy) &&
        load_sym("vpiImageCreateWrapper", ImageCreateWrapper) &&
        load_sym("vpiImageSetWrapper", ImageSetWrapper) &&
        load_sym("vpiImageDestroy", ImageDestroy) &&
        load_sym("vpiWarpMapAllocData", WarpMapAllocData) &&
        load_sym("vpiWarpMapFreeData", WarpMapFreeData) &&
        load_sym("vpiCreateRemap", CreateRemap) &&
        load_sym("vpiSubmitRemap", SubmitRemap) &&
        load_sym("vpiPayloadDestroy", PayloadDestroy);

    if (!ok) {
      ::dlclose(handle);
      handle = nullptr;
      StreamCreate = nullptr;
      StreamSync = nullptr;
      StreamDestroy = nullptr;
      ImageCreateWrapper = nullptr;
      ImageSetWrapper = nullptr;
      ImageDestroy = nullptr;
      WarpMapAllocData = nullptr;
      WarpMapFreeData = nullptr;
      CreateRemap = nullptr;
      SubmitRemap = nullptr;
      PayloadDestroy = nullptr;
      return false;
    }

    loaded = true;
    return true;
  }
};

struct ScopedVpiStream {
  VPIStream handle = nullptr;
  void Reset() noexcept {
    if (handle != nullptr) {
      auto& api = VpiDynamicApi::Instance();
      if (api.loaded) {
        api.StreamSync(handle);
        api.StreamDestroy(handle);
      }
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
      auto& api = VpiDynamicApi::Instance();
      if (api.loaded) {
        api.ImageDestroy(handle);
      }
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
      auto& api = VpiDynamicApi::Instance();
      if (api.loaded) {
        api.PayloadDestroy(handle);
      }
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
      auto& api = VpiDynamicApi::Instance();
      if (api.loaded) {
        api.WarpMapFreeData(&map);
      }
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
  // Double-buffered streams with background async destroy/create worker for 512-payload rotation.
  // Hot path swaps active_stream <-> standby_handle in <10us without vpiStreamSync/Destroy/Create.
  ScopedVpiStream active_stream;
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
  bool streams_ready = false;
  bool initialized = false;

  // Async rotation state
  std::mutex rot_mtx;
  std::condition_variable rot_cv;
  std::thread rot_thread;
  std::deque<VPIStream> retiring_streams;
  VPIStream standby_handle = nullptr;
  bool need_standby = false;
  bool rot_stop = false;
  bool rot_failed = false;

  explicit Impl(uint32_t rotate_interval) : tracker(rotate_interval) {}
  ~Impl() { Reset(); }

  void RotationWorkerLoop() {
#if defined(__linux__)
    (void)::pthread_setname_np(::pthread_self(), "EIS_VpiRot");
#endif
    for (;;) {
      std::deque<VPIStream> to_destroy;
      bool create_standby = false;
      {
        std::unique_lock<std::mutex> lk(rot_mtx);
        rot_cv.wait(lk, [this]() {
          return rot_stop || !retiring_streams.empty() || need_standby;
        });
        if (!retiring_streams.empty()) {
          to_destroy.swap(retiring_streams);
        }
        if (!rot_stop && need_standby && standby_handle == nullptr) {
          create_standby = true;
          need_standby = false;
        }
        if (rot_stop && to_destroy.empty()) {
          return;
        }
      }

      // Destroy retired streams completely off the frame hot path
      auto& api = VpiDynamicApi::Instance();
      for (VPIStream s : to_destroy) {
        if (s != nullptr && api.loaded) {
          api.StreamSync(s);
          api.StreamDestroy(s);
        }
      }

      // Pre-create next standby stream off the frame hot path
      if (create_standby && api.loaded) {
        VPIStream fresh = nullptr;
        const bool ok = (api.StreamCreate(VPI_BACKEND_VIC, &fresh) == VPI_SUCCESS && fresh != nullptr);
        {
          std::lock_guard<std::mutex> lk(rot_mtx);
          if (rot_stop) {
            if (fresh != nullptr) {
              api.StreamSync(fresh);
              api.StreamDestroy(fresh);
            }
          } else if (ok) {
            standby_handle = fresh;
            rot_failed = false;
          } else {
            rot_failed = true;
          }
        }
        rot_cv.notify_all();
      }
    }
  }

  void StopRotationWorker() noexcept {
    if (rot_thread.joinable()) {
      {
        std::lock_guard<std::mutex> lk(rot_mtx);
        rot_stop = true;
      }
      rot_cv.notify_all();
      rot_thread.join();
    }
    std::deque<VPIStream> leftover;
    VPIStream sb = nullptr;
    {
      std::lock_guard<std::mutex> lk(rot_mtx);
      leftover.swap(retiring_streams);
      sb = standby_handle;
      standby_handle = nullptr;
      need_standby = false;
      rot_stop = false;
      rot_failed = false;
    }
    auto& api = VpiDynamicApi::Instance();
    if (api.loaded) {
      for (VPIStream s : leftover) {
        if (s != nullptr) {
          api.StreamSync(s);
          api.StreamDestroy(s);
        }
      }
      if (sb != nullptr) {
        api.StreamSync(sb);
        api.StreamDestroy(sb);
      }
    }
  }

  void Reset() noexcept {
    StopRotationWorker();

    cached_map.Reset();
    cached_width = 0;
    cached_height = 0;
    cached_horiz_interval = 0;
    cached_vert_interval = 0;

    dst_wrapper.Reset();
    src_wrapper.Reset();
    cached_src_fd = -1;
    cached_dst_fd = -1;

    active_stream.Reset();
    streams_ready = false;
    initialized = false;
  }

  Result EnsureStreamsPrewarmed() {
    if (streams_ready) {
      return Result::kOk;
    }
    auto& api = VpiDynamicApi::Instance();
    if (!api.EnsureLoaded()) {
      return Result::kErrUnsupported;
    }
    if (api.StreamCreate(VPI_BACKEND_VIC, &active_stream.handle) != VPI_SUCCESS) {
      Reset();
      return Result::kErrIoFailed;
    }
    VPIStream initial_standby = nullptr;
    if (api.StreamCreate(VPI_BACKEND_VIC, &initial_standby) != VPI_SUCCESS) {
      Reset();
      return Result::kErrIoFailed;
    }
    {
      std::lock_guard<std::mutex> lk(rot_mtx);
      standby_handle = initial_standby;
      need_standby = false;
      rot_stop = false;
      rot_failed = false;
    }
    rot_thread = std::thread([this]() { RotationWorkerLoop(); });
    streams_ready = true;
    return Result::kOk;
  }

  Result EnsureInitialized(int32_t src_fd, int32_t dst_fd) {
    if (initialized) {
      return Result::kOk;
    }
    const Result s_rc = EnsureStreamsPrewarmed();
    if (FAILED(s_rc)) {
      return s_rc;
    }
    auto& api = VpiDynamicApi::Instance();

    VPIImageData src_data{};
    src_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    src_data.buffer.fd = src_fd;
    if (api.ImageCreateWrapper(&src_data, nullptr, VPI_BACKEND_VIC, &src_wrapper.handle) !=
        VPI_SUCCESS) {
      Reset();
      return Result::kErrIoFailed;
    }

    VPIImageData dst_data{};
    dst_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    dst_data.buffer.fd = dst_fd;
    if (api.ImageCreateWrapper(&dst_data, nullptr, VPI_BACKEND_VIC, &dst_wrapper.handle) !=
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

    if (VpiDynamicApi::Instance().WarpMapAllocData(&cached_map.map) != VPI_SUCCESS) {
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
    // Hot path: swap active <-> pre-created standby in <10us and enqueue retiring stream
    // for async sync+destroy and fresh standby creation on RotationWorkerLoop.
    VPIStream retiring = active_stream.handle;
    VPIStream next_active = nullptr;
    constexpr size_t kMaxRetiringStreams = 4U;
    VPIStream overflow_retiring = nullptr;
    {
      std::unique_lock<std::mutex> lk(rot_mtx);
      if (standby_handle == nullptr && !rot_failed && !rot_stop) {
        need_standby = true;
        rot_cv.notify_one();
        rot_cv.wait(lk, [this]() {
          return standby_handle != nullptr || rot_failed || rot_stop;
        });
      }
      if (standby_handle == nullptr) {
        return Result::kErrIoFailed;
      }
      next_active = standby_handle;
      standby_handle = nullptr;
      if (retiring != nullptr) {
        retiring_streams.push_back(retiring);
        if (retiring_streams.size() > kMaxRetiringStreams) {
          overflow_retiring = retiring_streams.front();
          retiring_streams.pop_front();
        }
      }
      need_standby = true;
    }
    active_stream.handle = next_active;
    rot_cv.notify_one();
    if (overflow_retiring != nullptr) {
      auto& api = VpiDynamicApi::Instance();
      if (api.loaded) {
        api.StreamSync(overflow_retiring);
        api.StreamDestroy(overflow_retiring);
      }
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

Result VpiVicWarpBackend::PrewarmStreams() {
#if defined(DVC_ENABLE_VPI)
  return impl_ ? impl_->EnsureStreamsPrewarmed() : Result::kErrNotInitialized;
#else
  return Result::kErrUnsupported;
#endif
}

Result VpiVicWarpBackend::PrewarmPipeline(int32_t src_fd,
                                          int32_t dst_fd,
                                          uint32_t width,
                                          uint32_t height,
                                          uint32_t horiz_interval,
                                          uint32_t vert_interval) {
#if defined(DVC_ENABLE_VPI)
  if (!impl_) {
    return Result::kErrNotInitialized;
  }
  if (src_fd < 0 || dst_fd < 0 || width < 2U || height < 2U ||
      ((width & 1U) != 0U) || ((height & 1U) != 0U)) {
    return Result::kErrInvalidArg;
  }
  uint32_t aligned_h = 32U;
  uint32_t aligned_v = 32U;
  if (FAILED(AlignPowerOfTwoInterval(horiz_interval, aligned_h)) ||
      FAILED(AlignPowerOfTwoInterval(vert_interval, aligned_v))) {
    return Result::kErrInvalidArg;
  }
  const Result init_rc = impl_->EnsureInitialized(src_fd, dst_fd);
  if (FAILED(init_rc)) {
    return init_rc;
  }
  const Result map_rc = impl_->EnsureWarpMap(width, height, aligned_h, aligned_v);
  if (FAILED(map_rc)) {
    return map_rc;
  }
  // Fill identity WarpMap and execute one warm-up remap + sync off CHI_PrevRender.
  VPIWarpMap& warp_map = impl_->cached_map.map;
  const int32_t dst_cols = warp_map.numHorizPoints;
  const int32_t dst_rows = warp_map.numVertPoints;
  for (int32_t r = 0; r < dst_rows; ++r) {
    const float y_px = static_cast<float>(static_cast<uint32_t>(r) * aligned_v);
    auto* kp_row = reinterpret_cast<VPIKeypointF32*>(
        reinterpret_cast<uint8_t*>(warp_map.keypoints) + r * warp_map.pitchBytes);
    for (int32_t c = 0; c < dst_cols; ++c) {
      kp_row[c].x = static_cast<float>(static_cast<uint32_t>(c) * aligned_h);
      kp_row[c].y = y_px;
    }
  }
  auto& api = VpiDynamicApi::Instance();
  ScopedVpiPayload payload;
  if (api.CreateRemap(VPI_BACKEND_VIC, &warp_map, &payload.handle) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }
  impl_->tracker.OnPayloadCreated();
  if (api.SubmitRemap(impl_->active_stream.handle, VPI_BACKEND_VIC, payload.handle,
                      impl_->src_wrapper.handle, impl_->dst_wrapper.handle,
                      VPI_INTERP_LINEAR, VPI_BORDER_ZERO, 0) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }
  if (api.StreamSync(impl_->active_stream.handle) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }
  return Result::kOk;
#else
  (void)src_fd;
  (void)dst_fd;
  (void)width;
  (void)height;
  (void)horiz_interval;
  (void)vert_interval;
  return Result::kErrUnsupported;
#endif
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

  auto& api = VpiDynamicApi::Instance();
  // Update external zero-copy dmabuf wrappers via VPI 3.2.4 Image.h API only when fd changed
  if (src_frame.dmabuf_fd != impl_->cached_src_fd) {
    VPIImageData src_data{};
    src_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    src_data.buffer.fd = src_frame.dmabuf_fd;
    if (api.ImageSetWrapper(impl_->src_wrapper.handle, &src_data) != VPI_SUCCESS) {
      impl_->cached_src_fd = -1;
      return Result::kErrIoFailed;
    }
    impl_->cached_src_fd = src_frame.dmabuf_fd;
  }

  if (dst_frame.dmabuf_fd != impl_->cached_dst_fd) {
    VPIImageData dst_data{};
    dst_data.bufferType = VPI_IMAGE_BUFFER_NVBUFFER;
    dst_data.buffer.fd = dst_frame.dmabuf_fd;
    if (api.ImageSetWrapper(impl_->dst_wrapper.handle, &dst_data) != VPI_SUCCESS) {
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
  if (api.CreateRemap(VPI_BACKEND_VIC, &warp_map, &payload.handle) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }
  impl_->tracker.OnPayloadCreated();

  if (api.SubmitRemap(impl_->active_stream.handle, VPI_BACKEND_VIC, payload.handle,
                      impl_->src_wrapper.handle, impl_->dst_wrapper.handle,
                      VPI_INTERP_LINEAR, VPI_BORDER_ZERO, 0) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }

  // Submit-Before-Signal: ensure remap finishes on VIC before releasing dynamic payload
  if (api.StreamSync(impl_->active_stream.handle) != VPI_SUCCESS) {
    return Result::kErrIoFailed;
  }
  return Result::kOk;
#else
  return Result::kErrUnsupported;
#endif
}

}  // namespace dvc::vpi_vic
