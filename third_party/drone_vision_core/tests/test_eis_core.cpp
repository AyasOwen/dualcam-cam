#include "adapters/dataset/gyro_parser.hpp"
#include "domain/eis/eis_filter.hpp"
#include "domain/eis/math_so3.hpp"
#include "domain/eis/rolling_shutter.hpp"
#include "ports/result.hpp"
#include "ports/types.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace dvc;
using namespace dvc::eis;
using namespace dvc::dataset;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

void ExpectNear(double a, double b, double tol, const char* msg) {
  if (std::abs(a - b) > tol) {
    std::cerr << "[FAIL] " << msg << " (got=" << a << ", expected=" << b
              << ", tol=" << tol << ")\n";
    ++g_failures;
  }
}

CameraIntrinsics DefaultIntrinsics() {
  return CameraIntrinsics{
      .fx = 1000.0,
      .fy = 1000.0,
      .cx = 960.0,
      .cy = 540.0,
      .width = 1920,
      .height = 1080,
  };
}

// 1. Zero-jitter identity invariant
void TestZeroJitterIdentity() {
  const auto K = DefaultIntrinsics();
  FrameMeta frame{};
  frame.width = K.width;
  frame.height = K.height;
  frame.timestamp_ns = 100'000'000;
  frame.readout_time_ns = 15'000'000;

  std::vector<ImuSample> imu;
  for (int i = 0; i < 20; ++i) {
    imu.push_back(ImuSample{i * 10'000'000LL, Vec3{0.0, 0.0, 0.0}});
  }

  ImuCameraExtrinsics ext{};
  std::vector<AttitudeSample> raw_att;
  ExpectTrue(IntegrateGyroTrapezoid(imu, ext, Quat{}, raw_att) == Result::kOk,
             "zero-jitter integration succeeds");

  EisControlParams params{};
  std::vector<AttitudeSample> stab_att;
  ExpectTrue(FilterAttitudeZoomAware(raw_att, params, stab_att) == Result::kOk,
             "zero-jitter filter succeeds");

  WarpGrid grid{};
  ExpectTrue(GenerateInverseWarpGrid(frame, K, raw_att, stab_att, params, 5, 5,
                                     grid) == Result::kOk,
             "zero-jitter warp grid succeeds");

  // Every grid point must equal its exact output pixel coordinate
  for (uint32_t r = 0; r < 5; ++r) {
    const double dst_y = static_cast<double>(K.height - 1) * (static_cast<double>(r) / 4.0);
    for (uint32_t c = 0; c < 5; ++c) {
      const double dst_x = static_cast<double>(K.width - 1) * (static_cast<double>(c) / 4.0);
      const auto& pt = grid.points[static_cast<size_t>(r) * 5 + c];
      ExpectNear(pt.src_x, dst_x, 1e-4, "identity warp src_x");
      ExpectNear(pt.src_y, dst_y, 1e-4, "identity warp src_y");
    }
  }

  double crop = 0.0;
  double min_zoom = 0.0;
  ExpectTrue(SolveMinCropRatio(frame, K, raw_att, stab_att, crop, min_zoom) == Result::kOk,
             "zero-jitter crop ratio succeeds");
  ExpectNear(crop, 1.0, 1e-9, "zero-jitter crop ratio == 1.0");
  ExpectNear(min_zoom, 1.0, 1e-9, "zero-jitter min zoom == 1.0");
}

// 2. Pure rotation inverse transform reprojection error
void TestPureRotationReprojection() {
  const auto K = DefaultIntrinsics();
  const Vec3 axis_angle{0.08, -0.12, 0.05};
  const Quat q_stab_to_raw = ExpSO3(axis_angle);
  const Quat q_raw_to_stab = QuatConjugate(q_stab_to_raw);

  Mat3 h_inv{};
  Mat3 h_fwd{};
  ExpectTrue(ComputeInverseHomography(K, q_stab_to_raw, 1.0, h_inv) == Result::kOk,
             "inverse homography ok");
  ExpectTrue(ComputeInverseHomography(K, q_raw_to_stab, 1.0, h_fwd) == Result::kOk,
             "forward homography ok");

  const std::vector<std::pair<double, double>> test_pts{
      {0.0, 0.0}, {1919.0, 0.0}, {1919.0, 1079.0}, {0.0, 1079.0}, {960.0, 540.0}, {420.0, 777.0}
  };
  for (const auto& [x, y] : test_pts) {
    double rx = 0.0;
    double ry = 0.0;
    double bx = 0.0;
    double by = 0.0;
    ExpectTrue(ProjectPixel(h_inv, x, y, rx, ry) == Result::kOk, "project inverse");
    ExpectTrue(ProjectPixel(h_fwd, rx, ry, bx, by) == Result::kOk, "project forward");
    ExpectNear(bx, x, 1e-4, "round-trip reprojection x");
    ExpectNear(by, y, 1e-4, "round-trip reprojection y");
  }
}

// 3. Timestamp alignment & linear / Slerp interpolation
void TestTimestampAndInterpolation() {
  std::vector<ImuSample> imu{
      {0, Vec3{0.0, 0.0, 0.0}},
      {10'000'000, Vec3{1.0, 2.0, 3.0}},
      {20'000'000, Vec3{3.0, 2.0, 1.0}},
  };
  Vec3 g{};
  ExpectTrue(InterpolateGyroLinear(imu, 5'000'000, g) == Result::kOk,
             "interior gyro interp");
  ExpectNear(g.x, 0.5, 1e-9, "gyro linear x");
  ExpectNear(g.y, 1.0, 1e-9, "gyro linear y");
  ExpectNear(g.z, 1.5, 1e-9, "gyro linear z");

  ExpectTrue(FAILED(InterpolateGyroLinear(imu, -1, g, false)),
             "out-of-range without clamp fails");
  ExpectTrue(InterpolateGyroLinear(imu, -1, g, true) == Result::kClampedToBoundary,
             "out-of-range with clamp returns kClampedToBoundary");

  const Quat q0 = ExpSO3(Vec3{0.0, 0.0, 0.0});
  const Quat q1 = ExpSO3(Vec3{0.0, 0.0, 0.4});
  std::vector<AttitudeSample> traj{
      {0, q0},
      {10'000'000, q1},
  };
  Quat q_mid{};
  ExpectTrue(InterpolateAttitudeSlerp(traj, 5'000'000, q_mid) == Result::kOk,
             "slerp midpoint ok");
  Vec3 rv{};
  ExpectTrue(LogSO3(q_mid, rv) == Result::kOk, "logSO3 midpoint ok");
  ExpectNear(rv.z, 0.2, 1e-9, "slerp midpoint angle == 0.2 rad");

  // Trapezoidal integration sanity: constant omega_z = 2.0 rad/s over 0.5s -> 1.0 rad
  std::vector<ImuSample> const_imu;
  for (int i = 0; i <= 50; ++i) {
    const_imu.push_back(ImuSample{i * 10'000'000LL, Vec3{0.0, 0.0, 2.0}});
  }
  ImuCameraExtrinsics ext{};
  ext.time_offset_ns = 3'000'000;
  std::vector<AttitudeSample> integrated;
  ExpectTrue(IntegrateGyroTrapezoid(const_imu, ext, Quat{}, integrated) == Result::kOk,
             "constant omega integration ok");
  ExpectTrue(integrated.front().timestamp_ns == 3'000'000,
             "time_offset_ns applied to integrated attitude");
  Vec3 final_rv{};
  ExpectTrue(LogSO3(integrated.back().q_world_to_cam, final_rv) == Result::kOk,
             "logSO3 final ok");
  ExpectNear(final_rv.z, 1.0, 1e-6, "integral of 2 rad/s over 0.5s == 1.0 rad");
}

// 4. Rolling Shutter per-row difference (RS vs GS)
void TestRollingShutterPerRowDiff() {
  const auto K = DefaultIntrinsics();
  std::vector<AttitudeSample> raw_att;
  std::vector<AttitudeSample> stab_att;
  // Constant fast yaw rate creates skew between top and bottom rows under RS
  for (int i = 0; i <= 50; ++i) {
    const int64_t ts = i * 2'000'000LL;  // 0..100ms
    const double yaw = 0.005 * static_cast<double>(i);  // 2.5 rad/s
    raw_att.push_back(AttitudeSample{ts, ExpSO3(Vec3{0.0, yaw, 0.0})});
    stab_att.push_back(AttitudeSample{ts, Quat{}});
  }

  FrameMeta gs_frame{};
  gs_frame.width = K.width;
  gs_frame.height = K.height;
  gs_frame.timestamp_ns = 40'000'000;
  gs_frame.readout_time_ns = 0;

  FrameMeta rs_frame = gs_frame;
  rs_frame.readout_time_ns = 20'000'000;  // 20ms readout

  EisControlParams params{};
  WarpGrid gs_grid{};
  WarpGrid rs_grid{};
  ExpectTrue(GenerateInverseWarpGrid(gs_frame, K, raw_att, stab_att, params, 3, 5,
                                     gs_grid) == Result::kOk,
             "GS warp grid ok");
  ExpectTrue(GenerateInverseWarpGrid(rs_frame, K, raw_att, stab_att, params, 3, 5,
                                     rs_grid) == Result::kOk,
             "RS warp grid ok");

  // Under RS, top row (r=0, col=1) and bottom row (r=4, col=1) differ significantly in src_x
  const float rs_dx_top = rs_grid.points[1].src_x - 959.5F;
  const float rs_dx_bot = rs_grid.points[4 * 3 + 1].src_x - 959.5F;
  const float gs_dx_top = gs_grid.points[1].src_x - 959.5F;
  const float gs_dx_bot = gs_grid.points[4 * 3 + 1].src_x - 959.5F;

  ExpectNear(std::abs(gs_dx_bot - gs_dx_top), 0.0, 1e-3,
             "GS top/bottom horizontal shift identical");
  ExpectTrue(std::abs(rs_dx_bot - rs_dx_top) > 10.0F,
             "RS top/bottom horizontal shift differs significantly");
}

// 5. Zoom-Aware cutoff frequency coupling & stabilization strength
void TestZoomAwareCutoffCoupling() {
  EisControlParams wide{};
  wide.zoom_factor = 1.0;
  wide.wide_cutoff_hz = 3.0;
  wide.tele_cutoff_hz = 0.3;
  wide.zoom_ref_for_tele = 4.0;

  EisControlParams tele = wide;
  tele.zoom_factor = 4.0;

  double fc_wide = 0.0;
  double fc_tele = 0.0;
  ExpectTrue(ComputeZoomAwareCutoffHz(wide, fc_wide) == Result::kOk, "wide cutoff ok");
  ExpectTrue(ComputeZoomAwareCutoffHz(tele, fc_tele) == Result::kOk, "tele cutoff ok");
  ExpectTrue(fc_tele < fc_wide, "telephoto cutoff < wide-angle cutoff");

  // Synthesize high-frequency sinusoidal jitter (~3 Hz)
  std::vector<AttitudeSample> raw;
  for (int i = 0; i < 200; ++i) {
    const double t = static_cast<double>(i) * 0.005;  // 200 Hz
    const double angle = 0.05 * std::sin(2.0 * 3.141592653589793 * 3.0 * t);
    raw.push_back(AttitudeSample{i * 5'000'000LL, ExpSO3(Vec3{angle, 0.0, 0.0})});
  }

  std::vector<AttitudeSample> wide_out;
  std::vector<AttitudeSample> tele_out;
  ExpectTrue(FilterAttitudeZoomAware(raw, wide, wide_out) == Result::kOk, "wide filter ok");
  ExpectTrue(FilterAttitudeZoomAware(raw, tele, tele_out) == Result::kOk, "tele filter ok");

  auto energy = [](const std::vector<AttitudeSample>& seq) {
    double sum = 0.0;
    for (size_t i = 20; i + 20 < seq.size(); ++i) {
      Vec3 rv{};
      if (SUCCEEDED(LogSO3(seq[i].q_world_to_cam, rv))) {
        sum += rv.x * rv.x;
      }
    }
    return sum;
  };
  ExpectTrue(energy(tele_out) < energy(wide_out),
             "telephoto mode attenuates high-frequency jitter more strongly");
}

// 6. Minimum crop ratio solver
void TestMinCropRatioSolver() {
  const auto K = DefaultIntrinsics();
  FrameMeta frame{};
  frame.width = K.width;
  frame.height = K.height;
  frame.timestamp_ns = 10'000'000;
  frame.readout_time_ns = 0;

  std::vector<AttitudeSample> small_raw{{10'000'000, ExpSO3(Vec3{0.02, 0.0, 0.0})}};
  std::vector<AttitudeSample> large_raw{{10'000'000, ExpSO3(Vec3{0.15, 0.0, 0.0})}};
  std::vector<AttitudeSample> stab{{10'000'000, Quat{}}};

  double small_crop = 0.0, small_zoom = 0.0;
  double large_crop = 0.0, large_zoom = 0.0;
  ExpectTrue(SolveMinCropRatio(frame, K, small_raw, stab, small_crop, small_zoom) == Result::kOk,
             "small shake crop ok");
  ExpectTrue(SolveMinCropRatio(frame, K, large_raw, stab, large_crop, large_zoom) == Result::kOk,
             "large shake crop ok");
  ExpectTrue(large_crop < small_crop && large_zoom > small_zoom,
             "larger shake requires smaller crop ratio / larger zoom");
  ExpectTrue(large_crop > 0.0 && large_crop < 1.0, "crop ratio within (0, 1)");
}

// 7. Fail-Closed invalid input interception
void TestFailClosedValidation() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  Quat out_q{};
  ExpectTrue(FAILED(NormalizeQuat(Quat{0.0, 0.0, 0.0, 0.0}, out_q)),
             "zero quaternion rejected");
  ExpectTrue(FAILED(NormalizeQuat(Quat{nan, 0.0, 0.0, 0.0}, out_q)),
             "NaN quaternion rejected");

  std::vector<ImuSample> unsorted{
      {10'000'000, Vec3{0.0, 0.0, 0.0}},
      {5'000'000, Vec3{0.0, 0.0, 0.0}},
  };
  std::vector<AttitudeSample> att;
  ExpectTrue(IntegrateGyroTrapezoid(unsorted, ImuCameraExtrinsics{}, Quat{}, att) ==
                 Result::kErrNonMonotonicTime,
             "unsorted IMU timestamps rejected");

  auto bad_k = DefaultIntrinsics();
  bad_k.fx = -100.0;
  FrameMeta frame{};
  frame.width = bad_k.width;
  frame.height = bad_k.height;
  ExpectTrue(FAILED(ValidateFrameAndIntrinsics(frame, bad_k)),
             "negative focal length rejected");

  auto ok_k = DefaultIntrinsics();
  frame.readout_direction = 9;
  ExpectTrue(FAILED(ValidateFrameAndIntrinsics(frame, ok_k)),
             "invalid readout direction rejected");

  EisControlParams bad_params{};
  bad_params.wide_cutoff_hz = 1.0;
  bad_params.tele_cutoff_hz = 5.0;  // invalid: tele > wide
  double fc = 0.0;
  ExpectTrue(FAILED(ComputeZoomAwareCutoffHz(bad_params, fc)),
             "invalid zoom-aware cutoff ordering rejected");
}

// 8. Dataset parsers (.gcsv & deep_imu_vs gyro_frame.txt)
void TestDatasetParsers() {
  const std::string gcsv_ok =
      "GYROFLOW IMU LOG\n"
      "version,1.3\n"
      "tscale,0.001\n"
      "gscale,0.01\n"
      "frame_readout_time,15.5\n"
      "frame_readout_direction,0\n"
      "orientation,XYZ\n"
      "t,gx,gy,gz\n"
      "0,10,0,-5\n"
      "10,20,5,0\n"
      "20,30,10,5\n";

  GcsvMetadata meta{};
  std::vector<ImuSample> samples;
  ExpectTrue(ParseGcsvString(gcsv_ok, meta, samples) == Result::kOk,
             "valid gcsv parses ok");
  ExpectTrue(samples.size() == 3, "gcsv sample count == 3");
  ExpectTrue(meta.frame_readout_time_ns == 15'500'000ULL,
             "gcsv readout_time_ns == 15.5ms");
  ExpectNear(samples[1].gyro_rad_s.x, 0.2, 1e-9, "gcsv gyro scaling applied");
  ExpectTrue(samples[2].timestamp_ns == 20'000'000LL, "gcsv tscale applied");

  const std::string gcsv_bad =
      "tscale,0.001\n"
      "t,gx,gy,gz\n"
      "10,0,0,0\n"
      "5,0,0,0\n";
  ExpectTrue(ParseGcsvString(gcsv_bad, meta, samples) == Result::kErrNonMonotonicTime,
             "non-monotonic gcsv rejected");

  const std::string gcsv_nan =
      "tscale,0.001\n"
      "t,gx,gy,gz\n"
      "0,nan,0,0\n";
  ExpectTrue(ParseGcsvString(gcsv_nan, meta, samples) == Result::kErrParseFailed,
             "NaN gcsv rejected");

  const std::string deep_ok =
      "# sjtu-medialab/deep_imu_vs sample\n"
      "0.0 0.01 -0.02 0.03\n"
      "16.666 0.02 -0.01 0.04\n"
      "33.333 0.00 0.00 0.01\n";
  ExpectTrue(ParseDeepImuVsGyroString(deep_ok, samples, 1e6, 1.0) == Result::kOk,
             "valid deep_imu_vs gyro_frame.txt parses ok");
  ExpectTrue(samples.size() == 3, "deep_imu_vs sample count == 3");
  ExpectNear(samples[1].gyro_rad_s.z, 0.04, 1e-9, "deep_imu_vs gyro z");

  const std::string deep_bad = "0.0 0.01\n";  // missing column (< 3)
  ExpectTrue(ParseDeepImuVsGyroString(deep_bad, samples) == Result::kErrParseFailed,
             "malformed deep_imu_vs line rejected");

  // Real sjtu-medialab/deep_imu_vs ori_data 3-column tab-separated format (no timestamp col)
  const std::string deep_3col =
      "0.00172126\t0.000390454\t-6.4491e-05\n"
      "0.00443122\t0.00166651\t-0.00113757\n"
      "0.0107499\t0.00254846\t-0.00164309\n";
  ExpectTrue(ParseDeepImuVsGyroString(deep_3col, samples, 1e6, 1.0, 30.0) == Result::kOk,
             "real 3-column deep_imu_vs gyro_frame.txt parses ok");
  ExpectTrue(samples.size() == 3, "3-column deep_imu_vs sample count == 3");
  ExpectNear(samples[0].gyro_rad_s.x, 0.00172126, 1e-8, "3-column gyro x");
  ExpectTrue(samples[1].timestamp_ns > samples[0].timestamp_ns, "3-column synthesized timestamps monotonic");

  const std::string deep_mixed =
      "0.0 0.01 0.02\n"
      "16.666 0.01 0.02 0.03\n";
  ExpectTrue(ParseDeepImuVsGyroString(deep_mixed, samples) == Result::kErrParseFailed,
             "mixed 3/4-column deep_imu_vs rejected");
}

// 9. Adaptive crop-bounded smoothing clamp (sharp turn clamp + zero/small shake non-regression)
void TestAdaptiveCropClamp() {
  const auto K = DefaultIntrinsics();
  FrameMeta frame{};
  frame.width = K.width;
  frame.height = K.height;
  frame.timestamp_ns = 10'000'000;
  frame.readout_time_ns = 0;

  // Large rotation (0.55 rad pitch) exceeds crop >= 0.75 when uncompensated vs identity
  std::vector<AttitudeSample> raw_sharp{{10'000'000, ExpSO3(Vec3{0.55, 0.0, 0.0})}};
  std::vector<AttitudeSample> stab_sharp{{10'000'000, Quat{}}};

  EisControlParams params{};
  params.min_crop_ratio = 0.75;

  CropClampStats stats{};
  const Result rc = ClampAttitudeToMinCrop(frame, K, raw_sharp, stab_sharp, params, stats);
  ExpectTrue(rc == Result::kDegraded, "clamping returns Result::kDegraded explicitly");
  ExpectTrue(stats.clamped_frames == 1, "clamped_frames == 1");
  ExpectTrue(stats.min_crop_before < 0.75, "crop before clamp < 0.75");
  ExpectTrue(stats.min_crop_after >= 0.749, "crop after clamp >= 0.75");

  double crop_check = 0.0, zoom_check = 0.0;
  ExpectTrue(SolveMinCropRatio(frame, K, raw_sharp, stab_sharp, crop_check, zoom_check) ==
                 Result::kOk,
             "SolveMinCropRatio succeeds after clamp");
  ExpectTrue(crop_check >= 0.749, "SolveMinCropRatio confirms crop >= 0.75");

  // Small jitter must NOT be clamped (zero regression)
  std::vector<AttitudeSample> raw_small{{10'000'000, ExpSO3(Vec3{0.01, 0.0, 0.0})}};
  std::vector<AttitudeSample> stab_small{{10'000'000, Quat{}}};
  CropClampStats small_stats{};
  const Result rc_small =
      ClampAttitudeToMinCrop(frame, K, raw_small, stab_small, params, small_stats);
  ExpectTrue(rc_small == Result::kOk, "small jitter returns kOk (unclamped)");
  ExpectTrue(small_stats.clamped_frames == 0, "small jitter clamped_frames == 0");

  // Invalid min_crop_ratio rejected (Fail-Closed)
  EisControlParams bad_params = params;
  bad_params.min_crop_ratio = 0.0;
  ExpectTrue(FAILED(ClampAttitudeToMinCrop(frame, K, raw_small, stab_small, bad_params,
                                           small_stats)),
             "min_crop_ratio == 0 rejected");
  bad_params.min_crop_ratio = 1.5;
  ExpectTrue(FAILED(ClampAttitudeToMinCrop(frame, K, raw_small, stab_small, bad_params,
                                           small_stats)),
             "min_crop_ratio > 1 rejected");
}

// 10. 59-sequence verified baseline contracts (CENTER RS anchor & SceneState cutoffs)
void TestBaselineContracts() {
  ExpectTrue(kDefaultRsTimestampAnchor == RsTimestampAnchor::kCenter,
             "default RS anchor is CENTER");
  ExpectTrue(kBaselineRsAnchor == RsTimestampAnchor::kCenter,
             "eis_filter baseline RS anchor is CENTER");
  ExpectTrue(ComputeRsReferenceTimestampNs(100'000'000LL, 16'000'000ULL) == 92'000'000LL,
             "CENTER anchor shifts t_ref by -0.5 * readout_time_ns");
  ExpectTrue(ComputeRsReferenceTimestampNs(100'000'000LL, 16'000'000ULL,
                                           RsTimestampAnchor::kTop) == 100'000'000LL,
             "explicit TOP anchor override leaves timestamp unchanged");
  ExpectTrue(ComputeRsReferenceTimestampNs(100'000'000LL, 0ULL) == 100'000'000LL,
             "zero readout_time_ns leaves timestamp unchanged");

  ExpectNear(kDefaultSceneRateThresholdRadS, 0.51, 1e-12, "default rate threshold == 0.51 rad/s");
  ExpectNear(kDefaultLowDynamicCutoffHz, 1.5, 1e-12, "low dynamic cutoff == 1.5 Hz");
  ExpectNear(kDefaultHighDynamicCutoffHz, 2.0, 1e-12, "high dynamic cutoff == 2.0 Hz");
  ExpectNear(kDefaultBaselineZoom, 1.05, 1e-12, "baseline zoom == 1.05");
  ExpectNear(kDefaultMinCropRatio, 0.75, 1e-12, "baseline min_crop_ratio == 0.75");

  ExpectNear(SelectSceneCutoffHz(0.50), 1.5, 1e-12, "below 0.51 rad/s selects low dynamic 1.5 Hz");
  ExpectNear(SelectSceneCutoffHz(0.51), 2.0, 1e-12, "at 0.51 rad/s selects high dynamic 2.0 Hz");
  ExpectNear(SelectSceneCutoffHz(1.20), 2.0, 1e-12, "above 0.51 rad/s selects high dynamic 2.0 Hz");
  ExpectNear(SelectSceneCutoffHz(0.8, 1.0, 1.2, 2.5), 1.2, 1e-12,
             "explicit SceneState cutoff override respected");
}

}  // namespace

int main() {
  TestZeroJitterIdentity();
  TestPureRotationReprojection();
  TestTimestampAndInterpolation();
  TestRollingShutterPerRowDiff();
  TestZoomAwareCutoffCoupling();
  TestMinCropRatioSolver();
  TestFailClosedValidation();
  TestDatasetParsers();
  TestAdaptiveCropClamp();
  TestBaselineContracts();

  if (g_failures == 0) {
    std::cout << "[PASS] All 10 EIS core invariant test groups passed.\n";
    return 0;
  }
  std::cerr << "[FAIL] " << g_failures << " assertion(s) failed.\n";
  return 1;
}
