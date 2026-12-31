#include "cam_core/adapters/nvbuf_preview_ring.hpp"

#include <mutex>
#include <vector>

#if defined(__aarch64__) && __has_include(<nvbufsurface.h>)
#define CAM_HAS_NVBUFSURFACE_RING 1
#include <nvbufsurface.h>
#else
#define CAM_HAS_NVBUFSURFACE_RING 0
#endif

namespace cam::adapters::outbound {

struct NvBufPreviewRing::Impl {
    struct NativeSlot {
#if CAM_HAS_NVBUFSURFACE_RING
        NvBufSurface* surf{nullptr};
#endif
        int32_t dmabuf_fd{-1};
        uint32_t width{0};
        uint32_t height{0};
        uint32_t y_stride{0};
        uint32_t uv_stride{0};
        uint8_t* y_plane{nullptr};
        uint8_t* uv_plane{nullptr};
        bool mapped{false};

        ~NativeSlot() {
            Destroy();
        }

        void Destroy() noexcept {
#if CAM_HAS_NVBUFSURFACE_RING
            if (surf != nullptr) {
                if (mapped) {
                    (void)NvBufSurfaceUnMap(surf, 0, -1);
                    mapped = false;
                }
                (void)NvBufSurfaceDestroy(surf);
                surf = nullptr;
            }
#endif
            dmabuf_fd = -1;
            width = 0;
            height = 0;
            y_stride = 0;
            uv_stride = 0;
            y_plane = nullptr;
            uv_plane = nullptr;
        }

        bool Allocate(uint32_t w, uint32_t h) noexcept {
            Destroy();
#if CAM_HAS_NVBUFSURFACE_RING
            NvBufSurfaceCreateParams cp{};
            cp.gpuId = 0;
            cp.width = w;
            cp.height = h;
            cp.size = 0;
            cp.colorFormat = NVBUF_COLOR_FORMAT_NV12;
            cp.layout = NVBUF_LAYOUT_PITCH;
            cp.memType = NVBUF_MEM_SURFACE_ARRAY;
            if (NvBufSurfaceCreate(&surf, 1, &cp) != 0 || surf == nullptr) {
                Destroy();
                return false;
            }
            surf->numFilled = 1;
            if (NvBufSurfaceMap(surf, 0, -1, NVBUF_MAP_READ_WRITE) != 0) {
                Destroy();
                return false;
            }
            mapped = true;
            const auto& params = surf->surfaceList[0];
            dmabuf_fd = static_cast<int32_t>(params.bufferDesc);
            width = w;
            height = h;
            y_stride = params.planeParams.pitch[0];
            uv_stride = params.planeParams.pitch[1];
            y_plane = static_cast<uint8_t*>(params.mappedAddr.addr[0]);
            uv_plane = static_cast<uint8_t*>(params.mappedAddr.addr[1]);
            if (dmabuf_fd < 0 || !y_plane || !uv_plane || y_stride < w || uv_stride < w) {
                Destroy();
                return false;
            }
            return true;
#else
            (void)w;
            (void)h;
            return false;
#endif
        }

        void SyncForDevice() noexcept {
#if CAM_HAS_NVBUFSURFACE_RING
            if (surf != nullptr && mapped) {
                (void)NvBufSurfaceSyncForDevice(surf, 0, -1);
            }
#endif
        }
    };

    explicit Impl(size_t cap) : max_slots(cap > 0U ? (cap > 8U ? 8U : cap) : 1U) {}

    ~Impl() {
        Shutdown();
    }

    void ReleaseIdle() noexcept {
        std::vector<std::unique_ptr<NativeSlot>> to_free;
        {
            std::lock_guard<std::mutex> lk(mtx);
            while (!free_list.empty()) {
                if (allocated_count > 0U) --allocated_count;
                to_free.push_back(std::move(free_list.back()));
                free_list.pop_back();
            }
        }
        to_free.clear();
    }

    void Shutdown() noexcept {
        std::vector<std::unique_ptr<NativeSlot>> to_free;
        {
            std::lock_guard<std::mutex> lk(mtx);
            accepting = false;
            while (!free_list.empty()) {
                if (allocated_count > 0U) --allocated_count;
                to_free.push_back(std::move(free_list.back()));
                free_list.pop_back();
            }
        }
        to_free.clear();
    }

    void RecycleOrDestroy(NativeSlot* raw) noexcept {
        if (!raw) return;
        std::unique_ptr<NativeSlot> slot(raw);
        bool destroy_now = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (accepting && free_list.size() < max_slots) {
                free_list.push_back(std::move(slot));
                return;
            }
            if (allocated_count > 0U) --allocated_count;
            destroy_now = true;
        }
        if (destroy_now) {
            slot.reset();
        }
    }

    const size_t max_slots;
    mutable std::mutex mtx;
    std::vector<std::unique_ptr<NativeSlot>> free_list;
    size_t allocated_count{0};
    bool accepting{true};
};

NvBufPreviewRing::NvBufPreviewRing(size_t max_slots)
    : impl_(std::make_unique<Impl>(max_slots)) {}

NvBufPreviewRing::~NvBufPreviewRing() {
    Shutdown();
}

bool NvBufPreviewRing::Acquire(uint32_t width, uint32_t height, AcquiredSlot& out_slot) {
    out_slot = AcquiredSlot{};
    if (width < 2U || height < 2U || (width & 1U) != 0U || (height & 1U) != 0U) {
        return false;
    }

    std::unique_ptr<Impl::NativeSlot> slot;
    bool need_alloc = false;
    {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        if (!impl_->accepting) {
            return false;
        }
        if (!impl_->free_list.empty()) {
            slot = std::move(impl_->free_list.back());
            impl_->free_list.pop_back();
            if (!slot || slot->width != width || slot->height != height) {
                need_alloc = true;
                if (!slot) {
                    slot = std::make_unique<Impl::NativeSlot>();
                }
            }
        } else if (impl_->allocated_count < impl_->max_slots) {
            slot = std::make_unique<Impl::NativeSlot>();
            ++impl_->allocated_count;
            need_alloc = true;
        } else {
            // Bounded ring exhausted: fail non-blocking so caller falls back safely.
            return false;
        }
    }

    if (need_alloc && !slot->Allocate(width, height)) {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        if (impl_->allocated_count > 0U) --impl_->allocated_count;
        return false;
    }

    Impl::NativeSlot* raw = slot.release();
    std::weak_ptr<NvBufPreviewRing> weak_self = weak_from_this();
    out_slot.dmabuf_fd = raw->dmabuf_fd;
    out_slot.width = raw->width;
    out_slot.height = raw->height;
    out_slot.y_stride = raw->y_stride;
    out_slot.uv_stride = raw->uv_stride;
    out_slot.y_plane = raw->y_plane;
    out_slot.uv_plane = raw->uv_plane;
    out_slot.sync_for_device = [raw]() noexcept {
        raw->SyncForDevice();
    };
    out_slot.owner = std::shared_ptr<void>(raw, [weak_self](void* ptr) noexcept {
        auto* s = static_cast<Impl::NativeSlot*>(ptr);
        if (!s) return;
        if (auto self = weak_self.lock()) {
            self->impl_->RecycleOrDestroy(s);
            return;
        }
        delete s;
    });
    return true;
}

void NvBufPreviewRing::ReleaseIdle() {
    if (impl_) impl_->ReleaseIdle();
}

void NvBufPreviewRing::Shutdown() {
    if (impl_) impl_->Shutdown();
}

size_t NvBufPreviewRing::MaxSlots() const noexcept {
    return impl_ ? impl_->max_slots : 0U;
}

size_t NvBufPreviewRing::AllocatedCount() const noexcept {
    if (!impl_) return 0U;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->allocated_count;
}

size_t NvBufPreviewRing::IdleCount() const noexcept {
    if (!impl_) return 0U;
    std::lock_guard<std::mutex> lk(impl_->mtx);
    return impl_->free_list.size();
}

}  // namespace cam::adapters::outbound
