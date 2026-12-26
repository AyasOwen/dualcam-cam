#pragma once

#include <cstddef>

#include "cam_result.h"

namespace cam::core {

/**
 * @brief Optional warm-standby capability mixin for camera sources (outside ports/ ABI).
 *
 * Allows FrameSyncEngine to park an unused sensor via stopRepeat() (0fps CSI output,
 * CaptureSession kept warm, DMA-BUF NvBufSlot ring released to 0 slots) instead of
 * tearing down and recreating the CaptureSession on every zoom power transition.
 */
class IStandbyControl {
public:
    virtual ~IStandbyControl() = default;

    // Stop streaming (0fps), release DMA-BUF ring & transient buffers, keep CaptureSession warm.
    virtual CamResult EnterStandby() = 0;

    // True while CaptureSession is kept warm in 0fps standby (IsOpen() == false).
    virtual bool IsStandby() const noexcept = 0;

    // Number of currently allocated hardware DMA-BUF ring slots (0 in standby).
    virtual size_t GetAllocatedRingSlots() const noexcept { return 0U; }
};

}  // namespace cam::core
