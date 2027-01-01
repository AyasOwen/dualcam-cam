#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc::eis {

inline bool IsFinite(double v) noexcept {
  return std::isfinite(v);
}

inline bool IsFinite(const Vec3& v) noexcept {
  return IsFinite(v.x) && IsFinite(v.y) && IsFinite(v.z);
}

inline bool IsFinite(const Quat& q) noexcept {
  return IsFinite(q.w) && IsFinite(q.x) && IsFinite(q.y) && IsFinite(q.z);
}

inline double VecNorm(const Vec3& v) noexcept {
  return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

inline double QuatNorm(const Quat& q) noexcept {
  return std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
}

Result NormalizeQuat(const Quat& q, Quat& out) noexcept;
Quat QuatConjugate(const Quat& q) noexcept;
Quat QuatMultiply(const Quat& a, const Quat& b) noexcept;
Vec3 RotateVector(const Quat& q, const Vec3& v) noexcept;

// SO(3) exponential / logarithm maps using rotation vector (axis * angle_rad)
Quat ExpSO3(const Vec3& rot_vec) noexcept;
Result LogSO3(const Quat& q, Vec3& out_rot_vec) noexcept;

// Rotation matrix (row-major 3x3) <-> Quaternion
Mat3 QuatToMat3(const Quat& q) noexcept;
Mat3 Mat3Multiply(const Mat3& a, const Mat3& b) noexcept;
Mat3 Mat3Transpose(const Mat3& m) noexcept;
Vec3 Mat3MultiplyVec(const Mat3& m, const Vec3& v) noexcept;

// Spherical linear interpolation on SO(3) with shortest-path hemisphere check
Result Slerp(const Quat& a, const Quat& b, double t, Quat& out) noexcept;

// Trapezoidal integration of angular velocity samples (rad/s) into camera attitudes.
// Applies extrinsics (q_imu_to_cam and time_offset_ns). Fail-Closed on invalid/unsorted data.
Result IntegrateGyroTrapezoid(const std::vector<ImuSample>& samples,
                              const ImuCameraExtrinsics& extrinsics,
                              const Quat& initial_q,
                              std::vector<AttitudeSample>& out_attitudes);

}  // namespace dvc::eis
