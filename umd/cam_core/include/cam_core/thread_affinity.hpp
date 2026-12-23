#pragma once

#include <cstddef>

namespace cam::core {

// Pin calling thread to non-sensor cores ({0, 1, 4, 5} on 6-core Orin Nano, keeping Cores 2/3
// strictly isolated for CAM0_Wide_KMD and CAM1_Tele_KMD). Optionally sets pthread name (<=15 chars).
bool PinCurrentThreadToNonSensorCores(const char* thread_name = nullptr) noexcept;

// Sweep /proc/self/task and pin every non-KMD thread (skipping CAM0_Wide_KMD and CAM1_Tele_KMD)
// to non-sensor cores {0, 1, 4, 5}. Ensures dynamically spawned helper/client threads never
// spill onto Core 2/3 under heavy CPU stress. Returns count of threads pinned.
size_t EnforceProcessNonKmdAffinity() noexcept;

}  // namespace cam::core
