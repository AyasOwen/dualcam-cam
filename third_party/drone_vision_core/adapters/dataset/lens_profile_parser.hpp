#pragma once

#include <string>

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc::dataset {

struct GyroflowLensProfile {
  std::string name;
  CameraIntrinsics intrinsics{};
  double rms_error = 0.0;
};

// Lightweight zero-dependency parser for the official Gyroflow lens profile JSON schema:
//   calib_dimension.{w, h}
//   fisheye_params.{RMS_error, camera_matrix (3x3), distortion_coeffs (4+ floats)}
Result ParseGyroflowLensProfileJson(const std::string& json_text,
                                    GyroflowLensProfile& out_profile);

Result ParseGyroflowLensProfileFile(const std::string& path,
                                    GyroflowLensProfile& out_profile);

}  // namespace dvc::dataset
