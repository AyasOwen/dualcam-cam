#pragma once

#include <cstdint>

namespace dvc {

// Three-tier Result contract (aligned with aya-eng):
//   == 0 : Success, proceed normally
//   >  0 : Non-fatal controllable state (degraded / skipped / not matched)
//   <  0 : Fatal error, intercept with FAILED(rc)
enum class Result : int32_t {
  kOk = 0,

  // > 0: Non-fatal controllable states
  kDegraded = 1,
  kNotMatched = 2,
  kSkipped = 3,
  kClampedToBoundary = 4,

  // < 0: Fatal errors
  kErrInvalidArg = -1,
  kErrOutOfRange = -2,
  kErrNotInitialized = -3,
  kErrNonMonotonicTime = -4,
  kErrParseFailed = -5,
  kErrIoFailed = -6,
  kErrNumericalFailure = -7,
  kErrUnsupported = -8,
};

constexpr bool FAILED(Result rc) noexcept {
  return static_cast<int32_t>(rc) < 0;
}

constexpr bool SUCCEEDED(Result rc) noexcept {
  return static_cast<int32_t>(rc) >= 0;
}

}  // namespace dvc
