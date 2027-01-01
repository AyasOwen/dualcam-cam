#include "adapters/vpi_vic/vpi_vic_policy.hpp"
#include "adapters/vpi_vic/vpi_vic_warp_backend.hpp"
#include "ports/result.hpp"
#include "ports/types.hpp"

#include <cmath>
#include <iostream>
#include <vector>

using namespace dvc;
using namespace dvc::vpi_vic;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void TestIntervalPowerOfTwoAlignment() {
  uint32_t out = 0;
  ExpectTrue(AlignPowerOfTwoInterval(1, out) == Result::kOk && out == 1, "interval 1 ok");
  ExpectTrue(AlignPowerOfTwoInterval(32, out) == Result::kOk && out == 32, "interval 32 ok");
  ExpectTrue(AlignPowerOfTwoInterval(64, out) == Result::kOk && out == 64, "interval 64 ok");
  ExpectTrue(AlignPowerOfTwoInterval(128, out) == Result::kOk && out == 128, "interval 128 ok");

  ExpectTrue(AlignPowerOfTwoInterval(30, out) == Result::kDegraded && out == 32,
             "interval 30 rounds to 32 with kDegraded");
  ExpectTrue(AlignPowerOfTwoInterval(50, out) == Result::kDegraded && out == 64,
             "interval 50 rounds to 64 with kDegraded");

  ExpectTrue(FAILED(AlignPowerOfTwoInterval(0, out)), "interval 0 rejected");
  ExpectTrue(FAILED(AlignPowerOfTwoInterval(129, out)), "interval 129 rejected");
  ExpectTrue(FAILED(AlignPowerOfTwoInterval(256, out)), "interval 256 rejected");
}

void TestVicNv12Validation() {
  FrameMeta src{};
  src.width = 1920;
  src.height = 1080;
  src.dmabuf_fd = 10;

  FrameMeta dst = src;
  dst.dmabuf_fd = 11;

  WarpGrid grid{};
  grid.image_width = 1920;
  grid.image_height = 1080;
  grid.grid_cols = 5;
  grid.grid_rows = 5;
  grid.points.resize(25);

  ExpectTrue(ValidateVicNv12Submission(src, dst, grid) == Result::kOk,
             "valid even NV12 zero-copy submission accepted");

  FrameMeta odd_w = src;
  odd_w.width = 1921;
  ExpectTrue(FAILED(ValidateVicNv12Submission(odd_w, dst, grid)),
             "odd width rejected (NV12 VIC constraint)");

  FrameMeta odd_h = src;
  odd_h.height = 1079;
  ExpectTrue(FAILED(ValidateVicNv12Submission(odd_h, dst, grid)),
             "odd height rejected (NV12 VIC constraint)");

  FrameMeta bad_fd = src;
  bad_fd.dmabuf_fd = -1;
  ExpectTrue(FAILED(ValidateVicNv12Submission(bad_fd, dst, grid)),
             "missing dmabuf_fd rejected (no silent CPU memcpy fallback)");

  WarpGrid bad_grid = grid;
  bad_grid.points.resize(24);
  ExpectTrue(FAILED(ValidateVicNv12Submission(src, dst, bad_grid)),
             "mismatched WarpGrid point count rejected");
}

void TestStreamRotationTracker512() {
  StreamRotationTracker tracker(512);
  for (uint32_t i = 0; i < 511; ++i) {
    tracker.OnPayloadCreated();
    ExpectTrue(!tracker.ShouldRotate(), "no rotate before 512 payloads");
  }
  tracker.OnPayloadCreated();
  ExpectTrue(tracker.ShouldRotate(), "rotate triggered at exactly 512 payloads");
  tracker.OnStreamRotated();
  ExpectTrue(!tracker.ShouldRotate(), "rotate flag cleared after rotation");
  ExpectTrue(tracker.total_rotations() == 1, "total_rotations == 1");

  // Simulate 2,050 dynamic payloads total -> 4 rotations total (never reaches 1,024 slot cap)
  for (uint32_t i = 512; i < 2050; ++i) {
    if (tracker.ShouldRotate()) {
      tracker.OnStreamRotated();
    }
    tracker.OnPayloadCreated();
  }
  ExpectTrue(tracker.total_payloads() == 2050, "total_payloads == 2050");
  ExpectTrue(tracker.total_rotations() == 4, "total_rotations == 4 for 2050 payloads");
  ExpectTrue(tracker.current_payloads() == 2, "current_payloads == 2");
}

void TestNonDivisibleWarpMapResampling() {
  struct Case {
    uint32_t width;
    uint32_t height;
    uint32_t grid_cols;
    uint32_t grid_rows;
    uint32_t horiz_interval;
    uint32_t vert_interval;
    float shift_x;
    float sample_x;
    float sample_y;
    const char* name;
  };

  const Case cases[] = {
      {1280, 720, 13, 13, 64, 64, 16.0F, 640.0F, 0.0F, "720p_i64_y0"},
      {1280, 720, 13, 13, 64, 64, 16.0F, 640.0F, 360.0F, "720p_i64_y360"},
      {1280, 720, 13, 13, 64, 64, 16.0F, 640.0F, 700.0F, "720p_i64_y700"},
      {1280, 720, 13, 13, 64, 64, 16.0F, 640.0F, 719.0F, "720p_i64_y719"},
      {1280, 720, 9, 9, 128, 128, 16.0F, 640.0F, 700.0F, "720p_i128_y700"},
      {1280, 720, 9, 9, 128, 128, 16.0F, 640.0F, 719.0F, "720p_i128_y719"},
      {1000, 700, 11, 11, 64, 64, 16.0F, 990.0F, 690.0F, "1000x700_i64_corner"},
  };

  for (const auto& tc : cases) {
    WarpGrid grid{};
    grid.image_width = tc.width;
    grid.image_height = tc.height;
    grid.grid_cols = tc.grid_cols;
    grid.grid_rows = tc.grid_rows;
    grid.points.resize(static_cast<size_t>(tc.grid_cols) * static_cast<size_t>(tc.grid_rows));
    for (uint32_t r = 0; r < tc.grid_rows; ++r) {
      const float y = static_cast<float>(r) / static_cast<float>(tc.grid_rows - 1U) *
                      static_cast<float>(tc.height - 1U);
      for (uint32_t c = 0; c < tc.grid_cols; ++c) {
        const float x = static_cast<float>(c) / static_cast<float>(tc.grid_cols - 1U) *
                        static_cast<float>(tc.width - 1U);
        WarpPoint& pt = grid.points[r * tc.grid_cols + c];
        pt.src_x = x + tc.shift_x;
        pt.src_y = y;
      }
    }

    // Simulate VPIWarpMap control points placed at exact multiples of interval.
    const uint32_t map_cols = (tc.width + tc.horiz_interval - 1U) / tc.horiz_interval + 1U;
    const uint32_t map_rows = (tc.height + tc.vert_interval - 1U) / tc.vert_interval + 1U;
    std::vector<float> map_x(static_cast<size_t>(map_cols) * static_cast<size_t>(map_rows));
    std::vector<float> map_y(static_cast<size_t>(map_cols) * static_cast<size_t>(map_rows));
    for (uint32_t r = 0; r < map_rows; ++r) {
      const float y_px = static_cast<float>(r * tc.vert_interval);
      for (uint32_t c = 0; c < map_cols; ++c) {
        const float x_px = static_cast<float>(c * tc.horiz_interval);
        ResampleWarpGridAtPixel(grid, x_px, y_px, map_x[r * map_cols + c],
                                map_y[r * map_cols + c]);
      }
    }

    // Simulate VIC bilinear interpolation across the sparse warp map at (sample_x, sample_y).
    const float fc_all = tc.sample_x / static_cast<float>(tc.horiz_interval);
    const float fr_all = tc.sample_y / static_cast<float>(tc.vert_interval);
    const uint32_t c0 = static_cast<uint32_t>(std::floor(fc_all));
    const uint32_t r0 = static_cast<uint32_t>(std::floor(fr_all));
    const uint32_t c1 = std::min(c0 + 1U, map_cols - 1U);
    const uint32_t r1 = std::min(r0 + 1U, map_rows - 1U);
    const float fc = fc_all - static_cast<float>(c0);
    const float fr = fr_all - static_cast<float>(r0);

    const float x0 = map_x[r0 * map_cols + c0] +
                     fc * (map_x[r0 * map_cols + c1] - map_x[r0 * map_cols + c0]);
    const float x1 = map_x[r1 * map_cols + c0] +
                     fc * (map_x[r1 * map_cols + c1] - map_x[r1 * map_cols + c0]);
    const float got_x = x0 + fr * (x1 - x0);

    const float y0 = map_y[r0 * map_cols + c0] +
                     fc * (map_y[r0 * map_cols + c1] - map_y[r0 * map_cols + c0]);
    const float y1 = map_y[r1 * map_cols + c0] +
                     fc * (map_y[r1 * map_cols + c1] - map_y[r1 * map_cols + c0]);
    const float got_y = y0 + fr * (y1 - y0);

    const float err_x = std::fabs(got_x - (tc.sample_x + tc.shift_x));
    const float err_y = std::fabs(got_y - tc.sample_y);
    if (err_x >= 0.01F || err_y >= 0.01F) {
      std::cerr << "[FAIL] " << tc.name << " err_x=" << err_x << " err_y=" << err_y << "\n";
      ++g_failures;
    }
  }
}

void TestBackendStubOnPc() {
#if !defined(DVC_ENABLE_VPI)
  VpiVicWarpBackend backend{};
  FrameMeta src{};
  src.width = 1920;
  src.height = 1080;
  src.dmabuf_fd = 10;
  FrameMeta dst = src;
  dst.dmabuf_fd = 11;
  WarpGrid grid{};
  grid.image_width = 1920;
  grid.image_height = 1080;
  grid.grid_cols = 3;
  grid.grid_rows = 3;
  grid.points.resize(9);

  ExpectTrue(backend.SubmitInverseWarp(src, dst, grid, EisControlParams{}) ==
                 Result::kErrUnsupported,
             "PC build without VPI fails closed with kErrUnsupported");

  FrameMeta odd = src;
  odd.width = 1919;
  ExpectTrue(backend.SubmitInverseWarp(odd, dst, grid, EisControlParams{}) ==
                 Result::kErrInvalidArg,
             "even without VPI, invalid odd NV12 fails closed with kErrInvalidArg");
#endif
}

}  // namespace

int main() {
  TestIntervalPowerOfTwoAlignment();
  TestVicNv12Validation();
  TestStreamRotationTracker512();
  TestNonDivisibleWarpMapResampling();
  TestBackendStubOnPc();

  if (g_failures == 0) {
    std::cout << "[PASS] All VPI VIC policy & rotation tests passed.\n";
    return 0;
  }
  std::cerr << "[FAIL] " << g_failures << " assertion(s) failed.\n";
  return 1;
}
