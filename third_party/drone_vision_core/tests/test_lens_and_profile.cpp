#include "adapters/dataset/lens_profile_parser.hpp"
#include "domain/calib/lens_model.hpp"
#include "ports/result.hpp"
#include "ports/types.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

using namespace dvc;
using namespace dvc::calib;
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

double& xd_dummy() {
  static double v = 0.0;
  return v;
}
double& yd_dummy() {
  static double v = 0.0;
  return v;
}

// 1. Exact cross-check against OpenCV 4.10.0 cv2.fisheye.distortPoints / undistortPoints
void TestOpenCvFisheyeCrossCheck() {
  const std::array<double, 4> D{-0.0400, 0.0062, -0.0049, 0.0001};

  struct RefCase {
    double x, y;
    double xd_cv2, yd_cv2;
  };
  const std::array<RefCase, 4> cases{{
      {0.000000, 0.000000, 0.000000000000, 0.000000000000},
      {0.250000, -0.150000, 0.242483424080, -0.145490054448},
      {-0.450000, 0.350000, -0.404743025733, 0.314800131125},
      {0.700000, 0.500000, 0.566962860997, 0.404973472140},
  }};

  for (const auto& c : cases) {
    double xd = 0.0, yd = 0.0;
    ExpectTrue(FisheyeDistortNorm(D, c.x, c.y, xd, yd) == Result::kOk,
               "FisheyeDistortNorm ok");
    ExpectNear(xd, c.xd_cv2, 1e-10, "fisheye distort matches cv2 4.10 xd");
    ExpectNear(yd, c.yd_cv2, 1e-10, "fisheye distort matches cv2 4.10 yd");

    double rx = 0.0, ry = 0.0;
    ExpectTrue(FisheyeUndistortNorm(D, xd, yd, rx, ry) == Result::kOk,
               "FisheyeUndistortNorm ok");
    ExpectNear(rx, c.x, 1e-9, "fisheye round-trip x");
    ExpectNear(ry, c.y, 1e-9, "fisheye round-trip y");
  }

  // Pixel-space round-trip with official Gyroflow camera matrix shape
  CameraIntrinsics K{};
  K.fx = 1765.92;
  K.fy = 1768.60;
  K.cx = 1917.61;
  K.cy = 1051.14;
  K.width = 3840;
  K.height = 2160;
  K.dist_model = DistortionModel::kOpenCvFisheye;
  K.dist_coeffs = D;

  double u = 0.0, v = 0.0;
  double nx = 0.0, ny = 0.0;
  ExpectTrue(DistortPointPixel(K, 0.4, -0.3, u, v) == Result::kOk, "pixel distort ok");
  ExpectTrue(UndistortPixelToNorm(K, u, v, nx, ny) == Result::kOk, "pixel undistort ok");
  ExpectNear(nx, 0.4, 1e-9, "pixel round-trip nx");
  ExpectNear(ny, -0.3, 1e-9, "pixel round-trip ny");

  // Fail-Closed NaN check
  const double nan = std::numeric_limits<double>::quiet_NaN();
  ExpectTrue(FAILED(FisheyeDistortNorm(D, nan, 0.0, xd_dummy(), yd_dummy())),
             "NaN point rejected");
}

// 2. Official Gyroflow lens profile JSON schema parser test
void TestGyroflowLensProfileParser() {
  const std::string sample_json = R"({
    "name": "GoPro_HERO10_4K_Wide",
    "calib_dimension": {
      "w": 3840,
      "h": 2160
    },
    "fisheye_params": {
      "RMS_error": 0.54,
      "camera_matrix": [
        [1765.92, 0.0, 1917.61],
        [0.0, 1768.60, 1051.14],
        [0.0, 0.0, 1.0]
      ],
      "distortion_coeffs": [
        -0.0400,
        0.0062,
        -0.0049,
        0.0001
      ]
    }
  })";

  GyroflowLensProfile profile{};
  ExpectTrue(ParseGyroflowLensProfileJson(sample_json, profile) == Result::kOk,
             "valid gyroflow lens profile parses ok");
  ExpectTrue(profile.name == "GoPro_HERO10_4K_Wide", "profile name matches");
  ExpectTrue(profile.intrinsics.width == 3840 && profile.intrinsics.height == 2160,
             "calib_dimension parsed");
  ExpectNear(profile.intrinsics.fx, 1765.92, 1e-6, "fx parsed");
  ExpectNear(profile.intrinsics.fy, 1768.60, 1e-6, "fy parsed");
  ExpectNear(profile.intrinsics.cx, 1917.61, 1e-6, "cx parsed");
  ExpectNear(profile.intrinsics.cy, 1051.14, 1e-6, "cy parsed");
  ExpectNear(profile.rms_error, 0.54, 1e-6, "RMS_error parsed");
  ExpectTrue(profile.intrinsics.dist_model == DistortionModel::kOpenCvFisheye,
             "dist_model set to kOpenCvFisheye");
  ExpectNear(profile.intrinsics.dist_coeffs[0], -0.0400, 1e-9, "k1 parsed");
  ExpectNear(profile.intrinsics.dist_coeffs[3], 0.0001, 1e-9, "k4 parsed");

  // Malformed JSON missing fisheye_params rejected
  const std::string bad_json = R"({"calib_dimension": {"w": 1920, "h": 1080}})";
  ExpectTrue(FAILED(ParseGyroflowLensProfileJson(bad_json, profile)),
             "missing fisheye_params rejected");
}

// 3. Devernay-Faugeras FOV model (GoPro-Gyro ICRA 2015: omega=0.8894355)
void TestFovDevernayFaugerasModel() {
  const double omega = 0.8894355;
  const double wc_x = 0.00291108;
  const double wc_y = 0.00041897;

  CameraIntrinsics K{};
  K.fx = 853.12703455;
  K.fy = 873.54956631;
  K.cx = 988.06311256;
  K.cy = 525.71056312;
  K.width = 1920;
  K.height = 1080;
  K.dist_model = DistortionModel::kFovDevernayFaugeras;
  K.dist_coeffs = {omega, wc_x, wc_y, 0.0};

  // Round-trip across center, mid, and wide-angle normalized coordinates
  const std::array<std::pair<double, double>, 4> pts{{
      {wc_x, wc_y},
      {0.35, -0.25},
      {-0.85, 0.55},
      {1.10, 0.62},
  }};
  for (const auto& [nx, ny] : pts) {
    double u = 0.0, v = 0.0;
    double rx = 0.0, ry = 0.0;
    ExpectTrue(DistortPointPixel(K, nx, ny, u, v) == Result::kOk, "FOV distort ok");
    ExpectTrue(UndistortPixelToNorm(K, u, v, rx, ry) == Result::kOk, "FOV undistort ok");
    ExpectNear(rx, nx, 1e-10, "FOV round-trip x");
    ExpectNear(ry, ny, 1e-10, "FOV round-trip y");
  }

  // Fail-Closed on omega <= 0 and beyond pi/2 asymptote
  double ox = 0.0, oy = 0.0;
  ExpectTrue(FAILED(FovDistortNorm(0.0, wc_x, wc_y, 0.5, 0.5, ox, oy)),
             "FOV omega == 0 rejected");
  ExpectTrue(FAILED(FovUndistortNorm(omega, wc_x, wc_y, 2.5, 0.0, ox, oy)),
             "FOV r_d * omega >= pi/2 rejected");
}

}  // namespace

int main() {
  TestOpenCvFisheyeCrossCheck();
  TestGyroflowLensProfileParser();
  TestFovDevernayFaugerasModel();

  if (g_failures == 0) {
    std::cout << "[PASS] All lens model (OpenCV 4.10 + FOV) & Gyroflow profile tests passed.\n";
    return 0;
  }
  std::cerr << "[FAIL] " << g_failures << " assertion(s) failed.\n";
  return 1;
}
