#pragma once

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc::calib {

// Standard OpenCV Kannala-Brandt equidistant fisheye model:
//   r = sqrt(x^2 + y^2), theta = atan(r)
//   theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
//   x_d = (theta_d / r) * x,  y_d = (theta_d / r) * y
// Zero external dependencies; matches cv2.fisheye.distortPoints / undistortPoints.

// Project normalized camera ray (x, y) -> distorted pixel (u_d, v_d).
Result DistortPointPixel(const CameraIntrinsics& intrinsics,
                         double norm_x,
                         double norm_y,
                         double& out_u,
                         double& out_v) noexcept;

// Unproject distorted pixel (u_d, v_d) -> normalized camera ray (x, y).
Result UndistortPixelToNorm(const CameraIntrinsics& intrinsics,
                            double u,
                            double v,
                            double& out_norm_x,
                            double& out_norm_y) noexcept;

// Evaluate pure distorted normalized coordinate pair (x_d, y_d) for cross-check with OpenCV.
Result FisheyeDistortNorm(const std::array<double, 4>& k,
                          double x,
                          double y,
                          double& out_xd,
                          double& out_yd) noexcept;

// Invert distorted normalized coordinate pair (x_d, y_d) -> (x, y) via Newton-Raphson.
Result FisheyeUndistortNorm(const std::array<double, 4>& k,
                            double xd,
                            double yd,
                            double& out_x,
                            double& out_y) noexcept;

// Standard Devernay-Faugeras FOV model (used in GoPro-Gyro / ICRA 2015):
//   r_u = sqrt((x - wc_x)^2 + (y - wc_y)^2)
//   r_d = atan(r_u * omega) / omega
//   r_u = tan(r_d * omega) / omega
Result FovDistortNorm(double omega,
                      double wc_x,
                      double wc_y,
                      double x,
                      double y,
                      double& out_xd,
                      double& out_yd) noexcept;

Result FovUndistortNorm(double omega,
                        double wc_x,
                        double wc_y,
                        double xd,
                        double yd,
                        double& out_x,
                        double& out_y) noexcept;

}  // namespace dvc::calib
