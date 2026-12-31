#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "cam_core/bufq_diag.hpp"
#include "cam_sdk.h"

namespace cam::sdk {

/**
 * @brief Fixed small NV12 zero-copy borrow/release pool with non-blocking Drop-Oldest.
 *
 * Invariants:
 *   - Slot count is fixed at (max_in_flight + 2) where max_in_flight in [1..4].
 *   - At most max_in_flight slots are BORROWED, at most 1 slot is READY (latest finished frame),
 *     and at most 1 slot is actively written by the single producer -> producer NEVER blocks and
 *     NEVER mutates a borrowed or ready slot.
 *   - Publishing a new frame while an unconsumed READY slot exists evicts the older READY slot
 *     (Drop-Oldest) and increments dropped_frames_.
 *   - Each slot owns either a contiguous pre-allocated CPU NV12 buffer (dmabuf_fd = -1) or an
 *     external zero-copy DMA-BUF owner (dmabuf_fd >= 0), valid strictly until Release().
 */
class SdkNv12FramePool {
public:
    struct Slot {
        std::vector<uint8_t> nv12_buf;
        std::shared_ptr<void> native_owner;
        cam_sdk_frame_t desc{};
        bool in_producer{false};
        bool is_ready{false};
        bool is_borrowed{false};
        int diag_slot{-1};
    };

    SdkNv12FramePool(uint32_t width, uint32_t height, uint32_t max_in_flight)
        : width_(width),
          height_(height),
          max_in_flight_(max_in_flight < 1u ? 1u : (max_in_flight > 4u ? 4u : max_in_flight)),
          diag_("SdkNv12FramePool", max_in_flight_, false) {
        const size_t slot_count = static_cast<size_t>(max_in_flight_) + 2U;
        slots_.reserve(slot_count);
        for (size_t i = 0; i < slot_count; ++i) {
            slots_.push_back(std::make_unique<Slot>());
        }
    }

    ~SdkNv12FramePool() {
        StopAndWake();
    }

    SdkNv12FramePool(const SdkNv12FramePool&) = delete;
    SdkNv12FramePool& operator=(const SdkNv12FramePool&) = delete;

    uint32_t MaxInFlight() const noexcept { return max_in_flight_; }
    size_t SlotCount() const noexcept { return slots_.size(); }

    void Arm() {
        std::lock_guard<std::mutex> lk(mtx_);
        stopped_ = false;
    }

    void StopAndWake() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stopped_ = true;
            if (ready_slot_) {
                ready_slot_->is_ready = false;
                ClearNativeOwner(*ready_slot_);
                ready_slot_ = nullptr;
            }
        }
        cv_.notify_all();
    }

    // Non-blocking producer slot acquisition. Always succeeds for a single producer because
    // slots_.size() == max_in_flight_ + 2 >= borrowed + ready + 1.
    Slot* AcquireProducerSlot() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (stopped_) {
            return nullptr;
        }
        for (auto& sp : slots_) {
            if (!sp->in_producer && !sp->is_ready && !sp->is_borrowed) {
                sp->in_producer = true;
                ClearNativeOwner(*sp);
                return sp.get();
            }
        }
        return nullptr;
    }

    void AbortProducerSlot(Slot* slot) {
        if (!slot) return;
        std::lock_guard<std::mutex> lk(mtx_);
        slot->in_producer = false;
        ClearNativeOwner(*slot);
    }

    // Non-blocking Drop-Oldest publish. Caller populates slot's buffer & metadata fields before call.
    // Returns assigned monotonic frame_seq (> 0), or 0 if pool was stopped mid-produce.
    uint64_t PublishProducerSlot(Slot* slot, bool* out_evicted_oldest = nullptr) {
        if (out_evicted_oldest) *out_evicted_oldest = false;
        if (!slot) return 0ULL;

        uint64_t seq = 0ULL;
        bool evicted = false;
        uint32_t cur_in_flight = 0U;
        uint64_t total_drops = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            slot->in_producer = false;
            if (stopped_) {
                ClearNativeOwner(*slot);
                return 0ULL;
            }
            seq = ++next_seq_;
            slot->desc.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_frame_t));
            slot->desc.frame_seq = seq;
            slot->desc.internal_token = slot;
            slot->is_ready = true;

            if (ready_slot_ != nullptr) {
                ready_slot_->is_ready = false;
                ClearNativeOwner(*ready_slot_);
                total_drops = ++dropped_frames_;
                evicted = true;
                if (out_evicted_oldest) *out_evicted_oldest = true;
            }
            ready_slot_ = slot;
            cur_in_flight = in_flight_;
            ++delivered_frames_;
        }
        if (evicted && cam::core::IsBufqDiagEnabled()) {
            const size_t avail = (max_in_flight_ > cur_in_flight)
                                     ? static_cast<size_t>(max_in_flight_ - cur_in_flight)
                                     : 0U;
            diag_.LogNoBufferDrop(
                "SdkProducer", "DROP_OLDEST_READY_UNCONSUMED",
                avail, cur_in_flight, total_drops);
        }
        cv_.notify_one();
        return seq;
    }

    cam_sdk_status_t Borrow(uint32_t timeout_ms,
                            cam_sdk_frame_t* out_frame,
                            const char* holder_tag = "SdkConsumer") {
        if (!out_frame) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        if (out_frame->struct_size != 0u &&
            out_frame->struct_size != static_cast<uint32_t>(sizeof(cam_sdk_frame_t))) {
            return CAM_SDK_E_ABI_MISMATCH;
        }

        const bool diag_on = cam::core::IsBufqDiagLogEnabled();
        const uint64_t wait_t0 = diag_on ? cam::core::BufferPoolDiagTracker::SteadyNowUs() : 0ULL;
        std::unique_lock<std::mutex> lk(mtx_);
        if (in_flight_ >= max_in_flight_) {
            const uint32_t cur_flt = in_flight_;
            const uint64_t total_drops = dropped_frames_;
            lk.unlock();
            if (diag_on) {
                diag_.LogNoBufferDrop(
                    holder_tag, "POOL_EXHAUSTED_BUSY", 0U, cur_flt, total_drops);
            }
            return CAM_SDK_E_BUSY;
        }
        if (ready_slot_ == nullptr) {
            if (stopped_ || timeout_ms == 0u) {
                return CAM_SDK_E_NOT_READY;
            }
            const bool ready_or_stopped = cv_.wait_for(
                lk, std::chrono::milliseconds(timeout_ms),
                [this]() { return ready_slot_ != nullptr || stopped_; });
            if (in_flight_ >= max_in_flight_) {
                const uint32_t cur_flt = in_flight_;
                const uint64_t total_drops = dropped_frames_;
                lk.unlock();
                if (diag_on) {
                    diag_.LogNoBufferDrop(
                        holder_tag, "POOL_EXHAUSTED_BUSY", 0U, cur_flt, total_drops);
                }
                return CAM_SDK_E_BUSY;
            }
            if (ready_slot_ == nullptr) {
                const bool timed_out = (!stopped_ && !ready_or_stopped);
                const uint32_t cur_flt = in_flight_;
                lk.unlock();
                if (timed_out && diag_on) {
                    const uint64_t waited_us =
                        cam::core::BufferPoolDiagTracker::SteadyNowUs() - wait_t0;
                    const size_t avail = (max_in_flight_ > cur_flt)
                                             ? static_cast<size_t>(max_in_flight_ - cur_flt)
                                             : 0U;
                    diag_.LogLockTimeout(
                        holder_tag, "SdkNv12FramePool::Borrow_cv",
                        timeout_ms, waited_us, "SdkProducer", "CV_WAIT_TIMEOUT",
                        avail, cur_flt);
                }
                return timed_out ? CAM_SDK_E_TIMEOUT : CAM_SDK_E_NOT_READY;
            }
        }

        Slot* s = ready_slot_;
        ready_slot_ = nullptr;
        s->is_ready = false;
        s->is_borrowed = true;
        s->diag_slot = diag_.Acquire(holder_tag);
        ++in_flight_;
        *out_frame = s->desc;
        out_frame->struct_size = static_cast<uint32_t>(sizeof(cam_sdk_frame_t));
        out_frame->internal_token = s;
        return CAM_SDK_OK;
    }

    cam_sdk_status_t Release(cam_sdk_frame_t* frame) {
        if (!frame) {
            return CAM_SDK_E_INVALID_PARAM;
        }
        if (frame->struct_size != static_cast<uint32_t>(sizeof(cam_sdk_frame_t))) {
            return CAM_SDK_E_ABI_MISMATCH;
        }
        if (!frame->internal_token) {
            return CAM_SDK_E_INVALID_PARAM;
        }

        std::lock_guard<std::mutex> lk(mtx_);
        Slot* matched = nullptr;
        for (auto& sp : slots_) {
            if (sp.get() == frame->internal_token) {
                matched = sp.get();
                break;
            }
        }
        if (!matched || !matched->is_borrowed || matched->desc.frame_seq != frame->frame_seq) {
            return CAM_SDK_E_INVALID_PARAM;
        }

        matched->is_borrowed = false;
        ClearNativeOwner(*matched);
        if (matched->diag_slot >= 0) {
            diag_.Release(matched->diag_slot);
            matched->diag_slot = -1;
        }
        if (in_flight_ > 0u) {
            --in_flight_;
        }

        frame->internal_token = nullptr;
        frame->y_plane = nullptr;
        frame->uv_plane = nullptr;
        frame->dmabuf_fd = -1;
        return CAM_SDK_OK;
    }

    void SnapshotStats(uint64_t& delivered,
                       uint64_t& dropped,
                       uint32_t& in_flight,
                       uint32_t& max_in_flight) const {
        std::lock_guard<std::mutex> lk(mtx_);
        delivered = delivered_frames_;
        dropped = dropped_frames_;
        in_flight = in_flight_;
        max_in_flight = max_in_flight_;
    }

    // Ensure slot's contiguous CPU NV12 backing buffer is sized to (w * h * 3 / 2).
    static bool EnsureCpuNv12Buffer(Slot& slot, uint32_t w, uint32_t h) {
        if (w == 0u || h == 0u || (w & 1u) != 0u || (h & 1u) != 0u) {
            return false;
        }
        const size_t y_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
        const size_t total_bytes = y_bytes + y_bytes / 2U;
        if (slot.nv12_buf.size() != total_bytes) {
            slot.nv12_buf.resize(total_bytes);
        }
        slot.desc.width = w;
        slot.desc.height = h;
        slot.desc.y_stride = w;
        slot.desc.uv_stride = w;
        slot.desc.dmabuf_fd = -1;
        slot.desc.y_plane = slot.nv12_buf.data();
        slot.desc.uv_plane = slot.nv12_buf.data() + y_bytes;
        slot.native_owner.reset();
        return true;
    }

    // Attach an external read-only zero-copy NV12 DMA-BUF owner to a producer slot without
    // allocating or copying into slot.nv12_buf. The owner's deleter manages fd lifetime when
    // all references drop (Release(), Drop-Oldest eviction, AbortProducerSlot(), or StopAndWake()).
    static bool AttachNativeNv12Buffer(Slot& slot,
                                       uint32_t w,
                                       uint32_t h,
                                       uint32_t y_stride,
                                       uint32_t uv_stride,
                                       int32_t dmabuf_fd,
                                       const uint8_t* y_plane,
                                       const uint8_t* uv_plane,
                                       std::shared_ptr<void> native_owner) {
        if (w == 0u || h == 0u || (w & 1u) != 0u || (h & 1u) != 0u ||
            dmabuf_fd < 0 || y_stride < w || uv_stride < w || !native_owner) {
            return false;
        }
        slot.desc.width = w;
        slot.desc.height = h;
        slot.desc.y_stride = y_stride;
        slot.desc.uv_stride = uv_stride;
        slot.desc.dmabuf_fd = dmabuf_fd;
        slot.desc.y_plane = y_plane;
        slot.desc.uv_plane = uv_plane;
        slot.native_owner = std::move(native_owner);
        return true;
    }

    uint32_t Width() const noexcept { return width_; }
    uint32_t Height() const noexcept { return height_; }
    cam::core::BufferPoolDiagTracker& DiagTracker() noexcept { return diag_; }
    const cam::core::BufferPoolDiagTracker& DiagTracker() const noexcept { return diag_; }

private:
    static void ClearNativeOwner(Slot& slot) noexcept {
        if (slot.native_owner) {
            slot.desc.dmabuf_fd = -1;
            slot.desc.y_plane = nullptr;
            slot.desc.uv_plane = nullptr;
            slot.native_owner.reset();
        }
    }
    uint32_t width_{1280u};
    uint32_t height_{720u};
    uint32_t max_in_flight_{2u};
    cam::core::BufferPoolDiagTracker diag_;

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<Slot>> slots_;
    Slot* ready_slot_{nullptr};
    bool stopped_{true};
    uint64_t next_seq_{0ULL};
    uint64_t delivered_frames_{0ULL};
    uint64_t dropped_frames_{0ULL};
    uint32_t in_flight_{0u};
};

}  // namespace cam::sdk
