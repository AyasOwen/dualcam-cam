#pragma once

#include <cstdint>
#include <functional>
#include <memory>

namespace cam::adapters::outbound {

/**
 * @brief Bounded, lazily-allocated Pitch-Linear NV12 NvBufSurface finished-preview ring.
 *
 * Strictly hides <nvbufsurface.h> behind a pimpl so callers in cam_chi / cam_sdk stay free
 * of Tegra OS/driver headers.
 *
 * Memory & lifetime contract:
 *   - Fixed cap (default 4 slots; 1280x720 NV12 ~= 1.38 MB/slot -> <= 5.53 MB total DMA-BUF).
 *   - Never blocks producers: if all slots are held by downstream consumers, Acquire() returns
 *     false so the caller can safely fall back to CPU-backed delivery (dmabuf_fd = -1).
 *   - Each acquired Slot carries a ref-counted shared_ptr<void> owner whose custom deleter
 *     returns the slot to the free-list once all readers release it (zero double-close/UAF).
 *   - Shutdown() prevents recycling; any still-borrowed slot destroys its NvBufSurface cleanly
 *     when the consumer's last reference drops.
 */
class NvBufPreviewRing : public std::enable_shared_from_this<NvBufPreviewRing> {
public:
    struct AcquiredSlot {
        int32_t dmabuf_fd{-1};
        uint32_t width{0};
        uint32_t height{0};
        uint32_t y_stride{0};
        uint32_t uv_stride{0};
        uint8_t* y_plane{nullptr};
        uint8_t* uv_plane{nullptr};
        std::shared_ptr<void> owner;
        std::function<void()> sync_for_device;
    };

    explicit NvBufPreviewRing(size_t max_slots = 4U);
    ~NvBufPreviewRing();

    NvBufPreviewRing(const NvBufPreviewRing&) = delete;
    NvBufPreviewRing& operator=(const NvBufPreviewRing&) = delete;

    // Non-blocking acquire of a Pitch-Linear NV12 NvBufSurface slot for (w, h).
    // Returns false when dimensions are invalid/odd, ring is exhausted, shut down,
    // or NvBufSurfaceCreate/Map fails.
    bool Acquire(uint32_t width, uint32_t height, AcquiredSlot& out_slot);

    // Destroy all currently idle (pooled) NvBufSurface slots to reclaim DMA-BUF RAM.
    void ReleaseIdle();

    // Stop accepting recycled slots and destroy all currently idle slots.
    // Still-borrowed slots remain valid until their owner shared_ptr drops.
    void Shutdown();

    size_t MaxSlots() const noexcept;
    size_t AllocatedCount() const noexcept;
    size_t IdleCount() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cam::adapters::outbound
