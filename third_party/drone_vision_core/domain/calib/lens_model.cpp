#include "domain/calib/lens_model.hpp"

#include <cmath>

namespace dvc::calib {
namespace {

constexpr double kEps = 1e-12;
constexpr double kHalfPi = 1.57079632679489661923;
constexpr int kMaxNewtonIters = 15;

bool IsValidIntrinsics(const CameraIntrinsics& K) noexcept {
  if (!std::isfinite(K.fx) || !std::isfinite(K.fy) ||
      !std::isfinite(K.cx) || !std::isfinite(K.cy) ||
      K.fx <= 0.0 || K.fy <= 0.0) {
    return false;
  }
  for (double c : K.dist_coeffs) {
    if (!std::isfinite(c)) {
      return false;
    }
  }
  return true;
}

bool AreFiniteCoeffs(const std::array<double, 4>& k) noexcept {
  for (double c : k) {
    if (!std::isfinite(c)) {
      return false;
    }
  }
  return true;
}

}  // namespace

Result FisheyeDistortNorm(const std::array<double, 4>& k,
                          double x,
                          double y,
                          double& out_xd,
                          double& out_yd) noexcept {
  if (!std::isfinite(x) || !std::isfinite(y) || !AreFiniteCoeffs(k)) {
    return Result::kErrInvalidArg;
  }
  const double r2 = x * x + y * y;
  const double r = std::sqrt(r2);
  if (r < kEps) {
    out_xd = x;
    out_yd = y;
    return Result::kOk;
  }
  const double theta = std::atan(r);
  const double t2 = theta * theta;
  const double t4 = t2 * t2;
  const double t6 = t4 * t2;
  const double t8 = t4 * t4;
  const double theta_d = theta * (1.0 + k[0] * t2 + k[1] * t4 + k[2] * t6 + k[3] * t8);
  const double scale = theta_d / r;
  out_xd = x * scale;
  out_yd = y * scale;
  return Result::kOk;
}

Result FisheyeUndistortNorm(const std::array<double, 4>& k,
                            double xd,
                            double yd,
                            double& out_x,
                            double& out_y) noexcept {
  if (!std::isfinite(xd) || !std::isfinite(yd) || !AreFiniteCoeffs(k)) {
    return Result::kErrInvalidArg;
  }
  const double theta_d = std::sqrt(xd * xd + yd * yd);
  if (theta_d < kEps) {
    out_x = xd;
    out_y = yd;
    return Result::kOk;
  }

  // Matches OpenCV fisheye::undistortPoints Newton-Raphson iteration on theta
  double theta = theta_d;
  bool converged = false;
  for (int i = 0; i < kMaxNewtonIters; ++i) {
    const double t2 = theta * theta;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    const double t8 = t4 * t4;
    const double f = theta * (1.0 + k[0] * t2 + k[1] * t4 + k[2] * t6 + k[3] * t8) - theta_d;
    const double df = 1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4 + 7.0 * k[2] * t6 + 9.0 * k[3] * t8;
    if (std::abs(df) < kEps) {
      return Result::kErrNumericalFailure;
    }
    const double delta = f / df;
    theta -= delta;
    if (std::abs(delta) < 1e-12) {
      converged = true;
      break;
    }
  }

  if (!std::isfinite(theta) || std::abs(theta) >= kHalfPi - 1e-6) {
    return Result::kErrNumericalFailure;
  }
  const double scale = std::tan(theta) / theta_d;
  out_x = xd * scale;
  out_y = yd * scale;
  return converged ? Result::kOk : Result::kDegraded;
}

Result FovDistortNorm(double omega,
                      double wc_x,
                      double wc_y,
                      double x,
                      double y,
                      double& out_xd,
                      double& out_yd) noexcept {
  if (!std::isfinite(omega) || omega <= 0.0 ||
      !std::isfinite(wc_x) || !std::isfinite(wc_y) ||
      !std::isfinite(x) || !std::isfinite(y)) {
    return Result::kErrInvalidArg;
  }
  const double dx = x - wc_x;
  const double dy = y - wc_y;
  const double r_u = std::sqrt(dx * dx + dy * dy);
  if (r_u < kEps) {
    out_xd = x;
    out_yd = y;
    return Result::kOk;
  }
  const double r_d = std::atan(r_u * omega) / omega;
  const double scale = r_d / r_u;
  out_xd = wc_x + dx * scale;
  out_yd = wc_y + dy * scale;
  return Result::kOk;
}

Result FovUndistortNorm(double omega,
                        double wc_x,
                        double wc_y,
                        double xd,
                        double yd,
                        double& out_x,
                        double& out_y) noexcept {
  if (!std::isfinite(omega) || omega <= 0.0 ||
      !std::isfinite(wc_x) || !std::isfinite(wc_y) ||
      !std::isfinite(xd) || !std::isfinite(yd)) {
    return Result::kErrInvalidArg;
  }
  const double dx = xd - wc_x;
  const double dy = yd - wc_y;
  const double r_d = std::sqrt(dx * dx + dy * dy);
  if (r_d < kEps) {
    out_x = xd;
    out_y = yd;
    return Result::kOk;
  }
  const double angle = r_d * omega;
  if (angle >= kHalfPi - 1e-6) {
    return Result::kErrOutOfRange;
  }
  const double r_u = std::tan(angle) / omega;
  const double scale = r_u / r_d;
  out_x = wc_x + dx * scale;
  out_y = wc_y + dy * scale;
  return Result::kOk;
}

Result DistortPointPixel(const CameraIntrinsics& intrinsics,
                         double norm_x,
                         double norm_y,
                         double& out_u,
                         double& out_v) noexcept {
  if (!IsValidIntrinsics(intrinsics) || !std::isfinite(norm_x) || !std::isfinite(norm_y)) {
    return Result::kErrInvalidArg;
  }
  double xd = norm_x;
  double yd = norm_y;
  if (intrinsics.dist_model == DistortionModel::kOpenCvFisheye) {
    const Result rc = FisheyeDistortNorm(intrinsics.dist_coeffs, norm_x, norm_y, xd, yd);
    if (FAILED(rc)) {
      return rc;
    }
  } else if (intrinsics.dist_model == DistortionModel::kFovDevernayFaugeras) {
    const Result rc = FovDistortNorm(intrinsics.dist_coeffs[0],
                                     intrinsics.dist_coeffs[1],
                                     intrinsics.dist_coeffs[2],
                                     norm_x, norm_y, xd, yd);
    if (FAILED(rc)) {
      return rc;
    }
  }
  out_u = intrinsics.fx * xd + intrinsics.cx;
  out_v = intrinsics.fy * yd + intrinsics.cy;
  return Result::kOk;
}

Result UndistortPixelToNorm(const CameraIntrinsics& intrinsics,
                            double u,
                            double v,
                            double& out_norm_x,
                            double& out_norm_y) noexcept {
  if (!IsValidIntrinsics(intrinsics) || !std::isfinite(u) || !std::isfinite(v)) {
    return Result::kErrInvalidArg;
  }
  const double xd = (u - intrinsics.cx) / intrinsics.fx;
  const double yd = (v - intrinsics.cy) / intrinsics.fy;
  if (intrinsics.dist_model == DistortionModel::kOpenCvFisheye) {
    return FisheyeUndistortNorm(intrinsics.dist_coeffs, xd, yd, out_norm_x, out_norm_y);
  }
  if (intrinsics.dist_model == DistortionModel::kFovDevernayFaugeras) {
    return FovUndistortNorm(intrinsics.dist_coeffs[0],
                            intrinsics.dist_coeffs[1],
                            intrinsics.dist_coeffs[2],
                            xd, yd, out_norm_x, out_norm_y);
  }
  out_norm_x = xd;
  out_norm_y = yd;
  return Result::kOk;
}

}  // namespace dvc::calib
