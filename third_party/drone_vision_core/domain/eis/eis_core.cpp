#include "domain/eis/eis_filter.hpp"
#include "domain/eis/math_so3.hpp"
#include "domain/eis/rolling_shutter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace dvc::eis {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 1e-12;
constexpr double kNsToSec = 1e-9;

double QuatDot(const Quat& a, const Quat& b) noexcept {
  return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename SampleT>
Result FindBracket(const std::vector<SampleT>& samples,
                   int64_t target_ns,
                   bool allow_clamp,
                   size_t& out_idx0,
                   size_t& out_idx1,
                   double& out_t) noexcept {
  if (samples.empty()) {
    return Result::kErrInvalidArg;
  }
  if (samples.size() == 1) {
    if (target_ns == samples[0].timestamp_ns) {
      out_idx0 = 0;
      out_idx1 = 0;
      out_t = 0.0;
      return Result::kOk;
    }
    if (!allow_clamp) {
      return Result::kErrOutOfRange;
    }
    out_idx0 = 0;
    out_idx1 = 0;
    out_t = 0.0;
    return Result::kClampedToBoundary;
  }

  for (size_t i = 1; i < samples.size(); ++i) {
    if (samples[i].timestamp_ns <= samples[i - 1].timestamp_ns) {
      return Result::kErrNonMonotonicTime;
    }
  }

  if (target_ns <= samples.front().timestamp_ns) {
    out_idx0 = 0;
    out_idx1 = 0;
    out_t = 0.0;
    if (target_ns == samples.front().timestamp_ns) {
      return Result::kOk;
    }
    return allow_clamp ? Result::kClampedToBoundary : Result::kErrOutOfRange;
  }

  if (target_ns >= samples.back().timestamp_ns) {
    const size_t last = samples.size() - 1;
    out_idx0 = last;
    out_idx1 = last;
    out_t = 0.0;
    if (target_ns == samples.back().timestamp_ns) {
      return Result::kOk;
    }
    return allow_clamp ? Result::kClampedToBoundary : Result::kErrOutOfRange;
  }

  const auto it = std::lower_bound(
      samples.begin(), samples.end(), target_ns,
      [](const SampleT& s, int64_t ts) { return s.timestamp_ns < ts; });
  const size_t hi = static_cast<size_t>(it - samples.begin());
  const size_t lo = hi - 1;
  const int64_t dt_ns = samples[hi].timestamp_ns - samples[lo].timestamp_ns;
  if (dt_ns <= 0) {
    return Result::kErrNonMonotonicTime;
  }

  out_idx0 = lo;
  out_idx1 = hi;
  out_t = static_cast<double>(target_ns - samples[lo].timestamp_ns) /
          static_cast<double>(dt_ns);
  return Result::kOk;
}

bool ValidateControlParams(const EisControlParams& params) noexcept {
  return IsFinite(params.zoom_factor) && params.zoom_factor >= 1.0 &&
         IsFinite(params.blend_alpha) && params.blend_alpha >= 0.0 &&
         params.blend_alpha <= 1.0 &&
         IsFinite(params.wide_cutoff_hz) && params.wide_cutoff_hz > 0.0 &&
         IsFinite(params.tele_cutoff_hz) && params.tele_cutoff_hz > 0.0 &&
         params.tele_cutoff_hz <= params.wide_cutoff_hz &&
         IsFinite(params.zoom_ref_for_tele) && params.zoom_ref_for_tele >= 1.0 &&
         IsFinite(params.min_crop_ratio) && params.min_crop_ratio > 0.0 &&
         params.min_crop_ratio <= 1.0;
}

}  // namespace

Result NormalizeQuat(const Quat& q, Quat& out) noexcept {
  if (!IsFinite(q)) {
    return Result::kErrInvalidArg;
  }
  const double n = QuatNorm(q);
  if (n <= kEps) {
    return Result::kErrNumericalFailure;
  }
  const double inv = 1.0 / n;
  out = Quat{q.w * inv, q.x * inv, q.y * inv, q.z * inv};
  return Result::kOk;
}

Quat QuatConjugate(const Quat& q) noexcept {
  return Quat{q.w, -q.x, -q.y, -q.z};
}

Quat QuatMultiply(const Quat& a, const Quat& b) noexcept {
  return Quat{
      a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
      a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
      a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
      a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  };
}

Vec3 RotateVector(const Quat& q, const Vec3& v) noexcept {
  const Quat p{0.0, v.x, v.y, v.z};
  const Quat r = QuatMultiply(QuatMultiply(q, p), QuatConjugate(q));
  return Vec3{r.x, r.y, r.z};
}

Quat ExpSO3(const Vec3& rot_vec) noexcept {
  const double theta = VecNorm(rot_vec);
  if (theta < 1e-8) {
    const double t2 = theta * theta;
    const double w = 1.0 - t2 / 8.0;
    const double s = 0.5 - t2 / 48.0;
    return Quat{w, rot_vec.x * s, rot_vec.y * s, rot_vec.z * s};
  }
  const double half = 0.5 * theta;
  const double s = std::sin(half) / theta;
  return Quat{std::cos(half), rot_vec.x * s, rot_vec.y * s, rot_vec.z * s};
}

Result LogSO3(const Quat& q_in, Vec3& out_rot_vec) noexcept {
  Quat q{};
  const Result rc = NormalizeQuat(q_in, q);
  if (FAILED(rc)) {
    return rc;
  }
  if (q.w < 0.0) {
    q = Quat{-q.w, -q.x, -q.y, -q.z};
  }
  const double v_norm = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
  if (v_norm < 1e-10) {
    const double scale = 2.0 / q.w;
    out_rot_vec = Vec3{q.x * scale, q.y * scale, q.z * scale};
    return Result::kOk;
  }
  const double angle = 2.0 * std::atan2(v_norm, q.w);
  const double scale = angle / v_norm;
  out_rot_vec = Vec3{q.x * scale, q.y * scale, q.z * scale};
  return Result::kOk;
}

Mat3 QuatToMat3(const Quat& q_in) noexcept {
  const double n = QuatNorm(q_in);
  const double inv = (n > kEps) ? (1.0 / n) : 1.0;
  const double w = q_in.w * inv;
  const double x = q_in.x * inv;
  const double y = q_in.y * inv;
  const double z = q_in.z * inv;

  const double xx = x * x;
  const double yy = y * y;
  const double zz = z * z;
  const double xy = x * y;
  const double xz = x * z;
  const double yz = y * z;
  const double wx = w * x;
  const double wy = w * y;
  const double wz = w * z;

  return Mat3{
      1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
      2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
      2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy),
  };
}

Mat3 Mat3Multiply(const Mat3& a, const Mat3& b) noexcept {
  Mat3 c{};
  for (size_t r = 0; r < 3; ++r) {
    for (size_t col = 0; col < 3; ++col) {
      c[r * 3 + col] = a[r * 3 + 0] * b[0 * 3 + col] +
                       a[r * 3 + 1] * b[1 * 3 + col] +
                       a[r * 3 + 2] * b[2 * 3 + col];
    }
  }
  return c;
}

Mat3 Mat3Transpose(const Mat3& m) noexcept {
  return Mat3{
      m[0], m[3], m[6],
      m[1], m[4], m[7],
      m[2], m[5], m[8],
  };
}

Vec3 Mat3MultiplyVec(const Mat3& m, const Vec3& v) noexcept {
  return Vec3{
      m[0] * v.x + m[1] * v.y + m[2] * v.z,
      m[3] * v.x + m[4] * v.y + m[5] * v.z,
      m[6] * v.x + m[7] * v.y + m[8] * v.z,
  };
}

Result Slerp(const Quat& a_in, const Quat& b_in, double t, Quat& out) noexcept {
  if (!IsFinite(t)) {
    return Result::kErrInvalidArg;
  }
  Quat a{};
  Quat b{};
  if (FAILED(NormalizeQuat(a_in, a)) || FAILED(NormalizeQuat(b_in, b))) {
    return Result::kErrNumericalFailure;
  }
  const double clamped_t = std::clamp(t, 0.0, 1.0);
  double dot = QuatDot(a, b);
  if (dot < 0.0) {
    dot = -dot;
    b = Quat{-b.w, -b.x, -b.y, -b.z};
  }
  if (dot > 0.999999) {
    Quat blended{
        a.w + clamped_t * (b.w - a.w),
        a.x + clamped_t * (b.x - a.x),
        a.y + clamped_t * (b.y - a.y),
        a.z + clamped_t * (b.z - a.z),
    };
    return NormalizeQuat(blended, out);
  }
  dot = std::clamp(dot, -1.0, 1.0);
  const double theta = std::acos(dot);
  const double sin_theta = std::sin(theta);
  if (std::abs(sin_theta) < kEps) {
    out = a;
    return Result::kOk;
  }
  const double w0 = std::sin((1.0 - clamped_t) * theta) / sin_theta;
  const double w1 = std::sin(clamped_t * theta) / sin_theta;
  const Quat res{
      w0 * a.w + w1 * b.w,
      w0 * a.x + w1 * b.x,
      w0 * a.y + w1 * b.y,
      w0 * a.z + w1 * b.z,
  };
  return NormalizeQuat(res, out);
}

Result IntegrateGyroTrapezoid(const std::vector<ImuSample>& samples,
                              const ImuCameraExtrinsics& extrinsics,
                              const Quat& initial_q,
                              std::vector<AttitudeSample>& out_attitudes) {
  out_attitudes.clear();
  if (samples.empty()) {
    return Result::kErrInvalidArg;
  }

  Quat q_ext{};
  Quat q_curr{};
  if (FAILED(NormalizeQuat(extrinsics.q_imu_to_cam, q_ext)) ||
      FAILED(NormalizeQuat(initial_q, q_curr))) {
    return Result::kErrInvalidArg;
  }

  out_attitudes.reserve(samples.size());
  Vec3 prev_omega{};

  for (size_t i = 0; i < samples.size(); ++i) {
    const ImuSample& s = samples[i];
    if (!IsFinite(s.gyro_rad_s)) {
      out_attitudes.clear();
      return Result::kErrInvalidArg;
    }
    if (i > 0 && s.timestamp_ns <= samples[i - 1].timestamp_ns) {
      out_attitudes.clear();
      return Result::kErrNonMonotonicTime;
    }

    const Vec3 omega_cam = RotateVector(q_ext, s.gyro_rad_s);
    if (i > 0) {
      const double dt_s =
          static_cast<double>(s.timestamp_ns - samples[i - 1].timestamp_ns) *
          kNsToSec;
      const Vec3 dtheta{
          0.5 * (prev_omega.x + omega_cam.x) * dt_s,
          0.5 * (prev_omega.y + omega_cam.y) * dt_s,
          0.5 * (prev_omega.z + omega_cam.z) * dt_s,
      };
      const Quat dq = ExpSO3(dtheta);
      if (FAILED(NormalizeQuat(QuatMultiply(q_curr, dq), q_curr))) {
        out_attitudes.clear();
        return Result::kErrNumericalFailure;
      }
    }

    prev_omega = omega_cam;
    out_attitudes.push_back(
        AttitudeSample{s.timestamp_ns + extrinsics.time_offset_ns, q_curr});
  }

  return Result::kOk;
}

Result InterpolateGyroLinear(const std::vector<ImuSample>& samples,
                             int64_t target_ns,
                             Vec3& out_gyro,
                             bool allow_clamp) noexcept {
  size_t i0 = 0;
  size_t i1 = 0;
  double t = 0.0;
  const Result rc = FindBracket(samples, target_ns, allow_clamp, i0, i1, t);
  if (FAILED(rc)) {
    return rc;
  }
  const Vec3& g0 = samples[i0].gyro_rad_s;
  const Vec3& g1 = samples[i1].gyro_rad_s;
  if (!IsFinite(g0) || !IsFinite(g1)) {
    return Result::kErrInvalidArg;
  }
  out_gyro = Vec3{
      g0.x + t * (g1.x - g0.x),
      g0.y + t * (g1.y - g0.y),
      g0.z + t * (g1.z - g0.z),
  };
  return rc;
}

Result InterpolateAttitudeSlerp(const std::vector<AttitudeSample>& trajectory,
                                int64_t target_ns,
                                Quat& out_q,
                                bool allow_clamp) noexcept {
  size_t i0 = 0;
  size_t i1 = 0;
  double t = 0.0;
  const Result rc = FindBracket(trajectory, target_ns, allow_clamp, i0, i1, t);
  if (FAILED(rc)) {
    return rc;
  }
  const Result slerp_rc =
      Slerp(trajectory[i0].q_world_to_cam, trajectory[i1].q_world_to_cam, t, out_q);
  if (FAILED(slerp_rc)) {
    return slerp_rc;
  }
  return rc;
}

Result ComputeZoomAwareCutoffHz(const EisControlParams& params,
                                double& out_cutoff_hz) noexcept {
  if (!ValidateControlParams(params)) {
    return Result::kErrInvalidArg;
  }
  if (params.zoom_ref_for_tele <= 1.0 + kEps) {
    out_cutoff_hz = params.tele_cutoff_hz;
    return Result::kOk;
  }
  const double ratio = std::clamp(
      (params.zoom_factor - 1.0) / (params.zoom_ref_for_tele - 1.0), 0.0, 1.0);
  // Smooth interpolation in frequency domain: wide (ratio=0) -> wide_cutoff_hz,
  // tele (ratio=1) -> tele_cutoff_hz.
  out_cutoff_hz = params.wide_cutoff_hz +
                  ratio * (params.tele_cutoff_hz - params.wide_cutoff_hz);
  return Result::kOk;
}

Result FilterAttitudeZoomAware(const std::vector<AttitudeSample>& raw_attitudes,
                               const EisControlParams& params,
                               std::vector<AttitudeSample>& out_smoothed) {
  out_smoothed.clear();
  if (raw_attitudes.empty()) {
    return Result::kErrInvalidArg;
  }
  double cutoff_hz = 0.0;
  const Result c_rc = ComputeZoomAwareCutoffHz(params, cutoff_hz);
  if (FAILED(c_rc)) {
    return c_rc;
  }

  for (size_t i = 0; i < raw_attitudes.size(); ++i) {
    if (!IsFinite(raw_attitudes[i].q_world_to_cam)) {
      return Result::kErrInvalidArg;
    }
    if (i > 0 && raw_attitudes[i].timestamp_ns <= raw_attitudes[i - 1].timestamp_ns) {
      return Result::kErrNonMonotonicTime;
    }
  }

  out_smoothed = raw_attitudes;
  if (raw_attitudes.size() == 1 || params.blend_alpha == 0.0) {
    return Result::kOk;
  }

  const double tau = 1.0 / (2.0 * kPi * cutoff_hz);

  // Forward pass on SO(3)
  std::vector<Quat> fwd(raw_attitudes.size());
  if (FAILED(NormalizeQuat(raw_attitudes[0].q_world_to_cam, fwd[0]))) {
    return Result::kErrNumericalFailure;
  }
  for (size_t i = 1; i < raw_attitudes.size(); ++i) {
    const double dt_s =
        static_cast<double>(raw_attitudes[i].timestamp_ns -
                            raw_attitudes[i - 1].timestamp_ns) *
        kNsToSec;
    const double alpha = 1.0 - std::exp(-dt_s / tau);
    if (FAILED(Slerp(fwd[i - 1], raw_attitudes[i].q_world_to_cam, alpha, fwd[i]))) {
      return Result::kErrNumericalFailure;
    }
  }

  // Backward pass for zero-phase smoothing
  const size_t n = raw_attitudes.size();
  std::vector<Quat> bwd(n);
  bwd[n - 1] = fwd[n - 1];
  for (size_t i = n - 1; i > 0; --i) {
    const size_t prev = i - 1;
    const double dt_s =
        static_cast<double>(raw_attitudes[i].timestamp_ns -
                            raw_attitudes[prev].timestamp_ns) *
        kNsToSec;
    const double alpha = 1.0 - std::exp(-dt_s / tau);
    if (FAILED(Slerp(bwd[i], fwd[prev], alpha, bwd[prev]))) {
      return Result::kErrNumericalFailure;
    }
  }

  for (size_t i = 0; i < n; ++i) {
    Quat blended{};
    if (FAILED(Slerp(raw_attitudes[i].q_world_to_cam, bwd[i], params.blend_alpha,
                     blended))) {
      return Result::kErrNumericalFailure;
    }
    out_smoothed[i].q_world_to_cam = blended;
  }

  return Result::kOk;
}

Result ValidateFrameAndIntrinsics(const FrameMeta& frame,
                                  const CameraIntrinsics& intrinsics) noexcept {
  if (frame.width == 0 || frame.height == 0 ||
      intrinsics.width == 0 || intrinsics.height == 0) {
    return Result::kErrInvalidArg;
  }
  if (frame.width != intrinsics.width || frame.height != intrinsics.height) {
    return Result::kErrInvalidArg;
  }
  if (frame.readout_direction > 1) {
    return Result::kErrInvalidArg;
  }
  if (!IsFinite(intrinsics.fx) || !IsFinite(intrinsics.fy) ||
      !IsFinite(intrinsics.cx) || !IsFinite(intrinsics.cy)) {
    return Result::kErrInvalidArg;
  }
  if (intrinsics.fx <= 0.0 || intrinsics.fy <= 0.0) {
    return Result::kErrInvalidArg;
  }
  return Result::kOk;
}

Result ComputeRowTimestampNs(const FrameMeta& frame,
                             double row_y,
                             int64_t& out_row_ns) noexcept {
  if (frame.height == 0 || !IsFinite(row_y) || frame.readout_direction > 1) {
    return Result::kErrInvalidArg;
  }
  if (frame.height == 1 || frame.readout_time_ns == 0) {
    out_row_ns = frame.timestamp_ns;
    return Result::kOk;
  }
  const double denom = static_cast<double>(frame.height - 1);
  double norm_y = std::clamp(row_y / denom, 0.0, 1.0);
  if (frame.readout_direction == 1) {
    norm_y = 1.0 - norm_y;
  }
  const double offset_ns = norm_y * static_cast<double>(frame.readout_time_ns);
  out_row_ns = frame.timestamp_ns + static_cast<int64_t>(std::llround(offset_ns));
  return Result::kOk;
}

Result ComputeInverseHomography(const CameraIntrinsics& intrinsics,
                                const Quat& q_stab_to_raw,
                                double zoom_factor,
                                Mat3& out_h_inv) noexcept {
  if (!IsFinite(intrinsics.fx) || !IsFinite(intrinsics.fy) ||
      !IsFinite(intrinsics.cx) || !IsFinite(intrinsics.cy) ||
      intrinsics.fx <= 0.0 || intrinsics.fy <= 0.0 ||
      !IsFinite(zoom_factor) || zoom_factor < 1.0) {
    return Result::kErrInvalidArg;
  }
  Quat q_norm{};
  const Result q_rc = NormalizeQuat(q_stab_to_raw, q_norm);
  if (FAILED(q_rc)) {
    return q_rc;
  }

  const Mat3 R = QuatToMat3(q_norm);
  const double fx = intrinsics.fx;
  const double fy = intrinsics.fy;
  const double cx = intrinsics.cx;
  const double cy = intrinsics.cy;

  const Mat3 K_raw{
      fx,  0.0, cx,
      0.0, fy,  cy,
      0.0, 0.0, 1.0,
  };
  const double inv_fx_s = 1.0 / (fx * zoom_factor);
  const double inv_fy_s = 1.0 / (fy * zoom_factor);
  const Mat3 K_stab_inv{
      inv_fx_s, 0.0,      -cx * inv_fx_s,
      0.0,      inv_fy_s, -cy * inv_fy_s,
      0.0,      0.0,      1.0,
  };

  out_h_inv = Mat3Multiply(Mat3Multiply(K_raw, R), K_stab_inv);
  return Result::kOk;
}

Result ProjectPixel(const Mat3& h,
                    double x,
                    double y,
                    double& out_x,
                    double& out_y) noexcept {
  const Vec3 res = Mat3MultiplyVec(h, Vec3{x, y, 1.0});
  if (!IsFinite(res) || std::abs(res.z) <= kEps) {
    return Result::kErrNumericalFailure;
  }
  out_x = res.x / res.z;
  out_y = res.y / res.z;
  return Result::kOk;
}

Result GenerateInverseWarpGrid(const FrameMeta& frame,
                               const CameraIntrinsics& intrinsics,
                               const std::vector<AttitudeSample>& raw_attitudes,
                               const std::vector<AttitudeSample>& stab_attitudes,
                               const EisControlParams& params,
                               uint32_t grid_cols,
                               uint32_t grid_rows,
                               WarpGrid& out_grid) {
  out_grid = WarpGrid{};
  if (FAILED(ValidateFrameAndIntrinsics(frame, intrinsics)) ||
      !ValidateControlParams(params) ||
      grid_cols < 2 || grid_rows < 2 ||
      raw_attitudes.empty() || stab_attitudes.empty()) {
    return Result::kErrInvalidArg;
  }

  out_grid.grid_cols = grid_cols;
  out_grid.grid_rows = grid_rows;
  out_grid.image_width = frame.width;
  out_grid.image_height = frame.height;
  out_grid.points.resize(static_cast<size_t>(grid_cols) * static_cast<size_t>(grid_rows));

  const double max_x = static_cast<double>(frame.width - 1);
  const double max_y = static_cast<double>(frame.height - 1);
  bool clamped = false;

  // Center-row homography export (compatible with libcam_sdk warp_matrix)
  {
    int64_t center_ns = 0;
    if (FAILED(ComputeRowTimestampNs(frame, 0.5 * max_y, center_ns))) {
      return Result::kErrInvalidArg;
    }
    Quat q_raw{};
    Quat q_stab{};
    const Result r1 = InterpolateAttitudeSlerp(raw_attitudes, center_ns, q_raw, true);
    const Result r2 = InterpolateAttitudeSlerp(stab_attitudes, center_ns, q_stab, true);
    if (FAILED(r1) || FAILED(r2)) {
      return FAILED(r1) ? r1 : r2;
    }
    if (r1 == Result::kClampedToBoundary || r2 == Result::kClampedToBoundary) {
      clamped = true;
    }
    // q_stab_to_raw maps stabilized camera ray -> raw camera ray
    const Quat q_stab_to_raw = QuatMultiply(q_raw, QuatConjugate(q_stab));
    Mat3 h_center{};
    if (FAILED(ComputeInverseHomography(intrinsics, q_stab_to_raw, params.zoom_factor,
                                        h_center))) {
      return Result::kErrNumericalFailure;
    }
    for (size_t i = 0; i < 9; ++i) {
      out_grid.center_warp_matrix[i] = static_cast<float>(h_center[i]);
    }
  }

  // Per-row rolling shutter attitude & inverse warp coordinates
  for (uint32_t gr = 0; gr < grid_rows; ++gr) {
    const double dst_y =
        max_y * (static_cast<double>(gr) / static_cast<double>(grid_rows - 1));
    int64_t row_ns = 0;
    if (FAILED(ComputeRowTimestampNs(frame, dst_y, row_ns))) {
      return Result::kErrInvalidArg;
    }
    Quat q_raw{};
    Quat q_stab{};
    const Result r1 = InterpolateAttitudeSlerp(raw_attitudes, row_ns, q_raw, true);
    const Result r2 = InterpolateAttitudeSlerp(stab_attitudes, row_ns, q_stab, true);
    if (FAILED(r1) || FAILED(r2)) {
      return FAILED(r1) ? r1 : r2;
    }
    if (r1 == Result::kClampedToBoundary || r2 == Result::kClampedToBoundary) {
      clamped = true;
    }

    const Quat q_stab_to_raw = QuatMultiply(q_raw, QuatConjugate(q_stab));
    Mat3 h_row{};
    if (FAILED(ComputeInverseHomography(intrinsics, q_stab_to_raw, params.zoom_factor,
                                        h_row))) {
      return Result::kErrNumericalFailure;
    }

    for (uint32_t gc = 0; gc < grid_cols; ++gc) {
      const double dst_x =
          max_x * (static_cast<double>(gc) / static_cast<double>(grid_cols - 1));
      double src_x = 0.0;
      double src_y = 0.0;
      const Result prc = ProjectPixel(h_row, dst_x, dst_y, src_x, src_y);
      if (FAILED(prc)) {
        return prc;
      }
      const size_t idx = static_cast<size_t>(gr) * grid_cols + gc;
      out_grid.points[idx] =
          WarpPoint{static_cast<float>(src_x), static_cast<float>(src_y)};
    }
  }

  return clamped ? Result::kClampedToBoundary : Result::kOk;
}

Result SolveMinCropRatio(const FrameMeta& frame,
                         const CameraIntrinsics& intrinsics,
                         const std::vector<AttitudeSample>& raw_attitudes,
                         const std::vector<AttitudeSample>& stab_attitudes,
                         double& out_crop_ratio,
                         double& out_min_zoom) noexcept {
  out_crop_ratio = 1.0;
  out_min_zoom = 1.0;
  if (FAILED(ValidateFrameAndIntrinsics(frame, intrinsics)) ||
      raw_attitudes.empty() || stab_attitudes.empty()) {
    return Result::kErrInvalidArg;
  }

  const double w = static_cast<double>(frame.width - 1);
  const double h = static_cast<double>(frame.height - 1);
  const double cx = intrinsics.cx;
  const double cy = intrinsics.cy;

  // Check boundary points around the stabilized image perimeter (4 corners + midpoints)
  const std::array<std::pair<double, double>, 8> samples_px{{
      {0.0, 0.0},
      {0.5 * w, 0.0},
      {w, 0.0},
      {w, 0.5 * h},
      {w, h},
      {0.5 * w, h},
      {0.0, h},
      {0.0, 0.5 * h},
  }};

  // A zoom factor z >= 1 scales stabilized ray offsets from (cx, cy) by 1/z.
  // Use binary search over z in [1.0, 10.0] to find minimum valid zoom keeping all
  // perimeter points inside [0, w] x [0, h].
  auto fits_for_zoom = [&](double z) noexcept -> bool {
    for (const auto& [px, py] : samples_px) {
      int64_t row_ns = 0;
      if (FAILED(ComputeRowTimestampNs(frame, py, row_ns))) {
        return false;
      }
      Quat q_raw{};
      Quat q_stab{};
      if (FAILED(InterpolateAttitudeSlerp(raw_attitudes, row_ns, q_raw, true)) ||
          FAILED(InterpolateAttitudeSlerp(stab_attitudes, row_ns, q_stab, true))) {
        return false;
      }
      const Quat q_stab_to_raw = QuatMultiply(q_raw, QuatConjugate(q_stab));
      Mat3 h_inv{};
      if (FAILED(ComputeInverseHomography(intrinsics, q_stab_to_raw, z, h_inv))) {
        return false;
      }
      double sx = 0.0;
      double sy = 0.0;
      if (FAILED(ProjectPixel(h_inv, px, py, sx, sy))) {
        return false;
      }
      // Small tolerance (1e-6) so identity rotation yields zoom == 1.0 exactly
      if (sx < -1e-6 || sx > w + 1e-6 || sy < -1e-6 || sy > h + 1e-6) {
        return false;
      }
    }
    return true;
  };

  if (!IsFinite(cx) || !IsFinite(cy)) {
    return Result::kErrInvalidArg;
  }

  if (fits_for_zoom(1.0)) {
    out_min_zoom = 1.0;
    out_crop_ratio = 1.0;
    return Result::kOk;
  }

  double lo = 1.0;
  double hi = 10.0;
  if (!fits_for_zoom(hi)) {
    out_min_zoom = hi;
    out_crop_ratio = 1.0 / hi;
    return Result::kDegraded;
  }

  for (int iter = 0; iter < 32; ++iter) {
    const double mid = 0.5 * (lo + hi);
    if (fits_for_zoom(mid)) {
      hi = mid;
    } else {
      lo = mid;
    }
  }

  out_min_zoom = hi;
  out_crop_ratio = 1.0 / hi;
  return Result::kOk;
}

Result ClampAttitudeToMinCrop(const FrameMeta& frame_template,
                              const CameraIntrinsics& intrinsics,
                              const std::vector<AttitudeSample>& raw_attitudes,
                              std::vector<AttitudeSample>& io_stab_attitudes,
                              const EisControlParams& params,
                              CropClampStats& out_stats) noexcept {
  out_stats = CropClampStats{};
  if (FAILED(ValidateFrameAndIntrinsics(frame_template, intrinsics)) ||
      !ValidateControlParams(params) ||
      raw_attitudes.empty() ||
      raw_attitudes.size() != io_stab_attitudes.size()) {
    return Result::kErrInvalidArg;
  }

  const double w = static_cast<double>(frame_template.width - 1);
  const double h = static_cast<double>(frame_template.height - 1);
  const double target_zoom = 1.0 / params.min_crop_ratio;

  const std::array<std::pair<double, double>, 8> samples_px{{
      {0.0, 0.0},
      {0.5 * w, 0.0},
      {w, 0.0},
      {w, 0.5 * h},
      {w, h},
      {0.5 * w, h},
      {0.0, h},
      {0.0, 0.5 * h},
  }};

  auto fits_for_quat = [&](const Quat& q_raw, const Quat& q_stab) noexcept -> bool {
    const Quat q_stab_to_raw = QuatMultiply(q_raw, QuatConjugate(q_stab));
    Mat3 h_inv{};
    if (FAILED(ComputeInverseHomography(intrinsics, q_stab_to_raw, target_zoom, h_inv))) {
      return false;
    }
    for (const auto& [px, py] : samples_px) {
      double sx = 0.0;
      double sy = 0.0;
      if (FAILED(ProjectPixel(h_inv, px, py, sx, sy))) {
        return false;
      }
      if (sx < -1e-6 || sx > w + 1e-6 || sy < -1e-6 || sy > h + 1e-6) {
        return false;
      }
    }
    return true;
  };

  auto compute_crop_for_quat = [&](const Quat& q_raw, const Quat& q_stab) noexcept -> double {
    const Quat q_stab_to_raw = QuatMultiply(q_raw, QuatConjugate(q_stab));
    auto fits_z = [&](double z) noexcept -> bool {
      Mat3 h_inv{};
      if (FAILED(ComputeInverseHomography(intrinsics, q_stab_to_raw, z, h_inv))) {
        return false;
      }
      for (const auto& [px, py] : samples_px) {
        double sx = 0.0;
        double sy = 0.0;
        if (FAILED(ProjectPixel(h_inv, px, py, sx, sy))) {
          return false;
        }
        if (sx < -1e-6 || sx > w + 1e-6 || sy < -1e-6 || sy > h + 1e-6) {
          return false;
        }
      }
      return true;
    };
    if (fits_z(1.0)) {
      return 1.0;
    }
    double lo = 1.0;
    double hi = 10.0;
    if (!fits_z(hi)) {
      return 0.1;
    }
    for (int iter = 0; iter < 20; ++iter) {
      const double mid = 0.5 * (lo + hi);
      if (fits_z(mid)) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    return 1.0 / hi;
  };

  for (size_t i = 0; i < raw_attitudes.size(); ++i) {
    const Quat& q_raw = raw_attitudes[i].q_world_to_cam;
    const Quat& q_stab = io_stab_attitudes[i].q_world_to_cam;
    if (!IsFinite(q_raw) || !IsFinite(q_stab)) {
      return Result::kErrInvalidArg;
    }

    // Fast path 1: negligible rotation difference (< ~0.002 rad) needs zero projection work
    const double dot = std::abs(QuatDot(q_raw, q_stab));
    if (dot > 0.999999) {
      continue;
    }

    // Fast path 2: single 8-point check at target_zoom (avoids 20-iter binary search when unclamped)
    if (fits_for_quat(q_raw, q_stab)) {
      continue;
    }

    const double crop_before = compute_crop_for_quat(q_raw, q_stab);
    out_stats.min_crop_before = std::min(out_stats.min_crop_before, crop_before);

    // Binary search largest blend factor s in [0.0, 1.0] (s=0 -> raw, s=1 -> full stab)
    double lo = 0.0;
    double hi = 1.0;
    Quat best_q = q_raw;
    for (int iter = 0; iter < 24; ++iter) {
      const double mid = 0.5 * (lo + hi);
      Quat cand{};
      if (FAILED(Slerp(q_raw, q_stab, mid, cand))) {
        return Result::kErrNumericalFailure;
      }
      if (fits_for_quat(q_raw, cand)) {
        lo = mid;
        best_q = cand;
      } else {
        hi = mid;
      }
    }

    io_stab_attitudes[i].q_world_to_cam = best_q;
    ++out_stats.clamped_frames;
    const double crop_after = compute_crop_for_quat(q_raw, best_q);
    out_stats.min_crop_after = std::min(out_stats.min_crop_after, crop_after);
  }

  return (out_stats.clamped_frames > 0) ? Result::kDegraded : Result::kOk;
}

}  // namespace dvc::eis
