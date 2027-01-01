#pragma once

#include <cstdint>
#include <vector>

#include "ports/result.hpp"
#include "ports/types.hpp"

namespace dvc {

// Pure domain port for IMU / gyroscope motion providers.
class IMotionSource {
 public:
  virtual ~IMotionSource() = default;

  virtual Result GetSamplesInRange(int64_t start_ns,
                                   int64_t end_ns,
                                   std::vector<ImuSample>& out_samples) const = 0;

  virtual Result GetTimeBounds(int64_t& out_first_ns, int64_t& out_last_ns) const = 0;
};

}  // namespace dvc
