#pragma once

#include <any>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "cam_core/sync_primitives.hpp"
#include "cam_result.h"

namespace cam::core {

/**
 * @brief Strongly-typed CamX-style Property IDs exchanged between ICamNodes via PropertyBus.
 * Enables decoupled GetId/GetProperty retrieval across both per-request and sticky cross-request
 * state (3A, Scene, SAT Alignment, and future EIS/OIS/AI nodes).
 */
enum class PropertyId : uint32_t {
    kNone                  = 0,
    kPropSceneOverlay      = 1,  // Immutable glare/light ROIs + SceneDecision for current frame
    kPropSceneEvAction     = 2,  // Highlight-Weighted AE EV action for Master sensor
    kPropAeDecision        = 3,  // Split 3A: Master->Slave AE exposure/gain/slew decision
    kPropAwbDecision       = 4,  // Split 3A: Master->Slave AWB/CCM + overlap YUV trim decision
    kPropSpatialAlignment  = 5,  // Sticky 4-DoF Wide->Tele alignment from detached ZoomSatAlignNode
    kPropEisWarpMatrix     = 6,  // Reserved for future EisNode (pure-CPU warp before StreamDispatch)
    kPropOisOffset         = 7,  // Reserved for future OisNode (gyro/VCM hall feedback)
    kPropLastValid3A       = 8,  // Sticky previous-frame 3A snapshot for temporal & cross-cam handoff
};

inline const char* PropertyIdToStr(PropertyId id) noexcept {
    switch (id) {
    case PropertyId::kPropSceneOverlay:     return "PropSceneOverlay";
    case PropertyId::kPropSceneEvAction:    return "PropSceneEvAction";
    case PropertyId::kPropAeDecision:       return "PropAeDecision";
    case PropertyId::kPropAwbDecision:      return "PropAwbDecision";
    case PropertyId::kPropSpatialAlignment: return "PropSpatialAlignment";
    case PropertyId::kPropEisWarpMatrix:    return "PropEisWarpMatrix";
    case PropertyId::kPropOisOffset:        return "PropOisOffset";
    case PropertyId::kPropLastValid3A:      return "PropLastValid3A";
    default:                                return "PropNone";
    }
}

/**
 * @brief Node scheduling priority for CamX DRQ 2.0 Shared Priority Thread Pool.
 * Any idle worker pulls CRITICAL -> NORMAL -> BACKGROUND (capped at max_concurrent_background=1
 * so heavy async nodes like 20ms ORB ZoomSatAlign can NEVER starve 60fps real-time nodes).
 */
enum class NodePriority : uint8_t {
    CRITICAL   = 0,  // <1ms preview critical path: SceneAnalysis, StreamDispatch, future OIS/EIS
    NORMAL     = 1,  // Per-frame 3A & HW IPC: AeSync, AwbSync, Slave3AIpc, Hal3ResultJoin
    BACKGROUND = 2,  // Low-frequency heavy async side-branches: ZoomSatAlign, future AI
};

/**
 * @brief Thread-safe typed key-value PropertyBus (CamX Property / Metadata Store).
 * Supports per-request transient properties and cross-request sticky properties.
 */
class PropertyBus {
public:
    using PublishCallback = std::function<void(PropertyId)>;

    template <typename T>
    void Publish(PropertyId id, T value) {
        std::vector<PublishCallback> cbs;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            auto& slot = entries_[static_cast<uint32_t>(id)];
            slot.value = std::move(value);
            ++slot.version;
            cbs = listeners_;
        }
        for (const auto& cb : cbs) {
            if (cb) cb(id);
        }
    }

    template <typename T>
    bool Get(PropertyId id, T& out_value) const {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = entries_.find(static_cast<uint32_t>(id));
        if (it == entries_.end() || !it->second.value.has_value()) {
            return false;
        }
        const T* ptr = std::any_cast<T>(&it->second.value);
        if (!ptr) return false;
        out_value = *ptr;
        return true;
    }

    bool Has(PropertyId id) const {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = entries_.find(static_cast<uint32_t>(id));
        return it != entries_.end() && it->second.value.has_value();
    }

    uint64_t GetVersion(PropertyId id) const {
        std::lock_guard<std::mutex> lock(mtx_);
        auto it = entries_.find(static_cast<uint32_t>(id));
        return (it != entries_.end()) ? it->second.version : 0ULL;
    }

    void RegisterPublishListener(PublishCallback cb) {
        std::lock_guard<std::mutex> lock(mtx_);
        listeners_.push_back(std::move(cb));
    }

private:
    struct Entry {
        std::any value;
        uint64_t version{0};
    };
    mutable std::mutex mtx_;
    std::unordered_map<uint32_t, Entry> entries_;
    std::vector<PublishCallback> listeners_;
};

/**
 * @brief Execution context passed to ICamNode::Execute().
 * Exposes TFE-style SignalEarlyFence() so a node can release critical downstream consumers
 * as soon as mandatory outputs are ready, while continuing deferred non-critical work.
 */
struct NodeExecContext {
    uint64_t request_id{0};
    PropertyBus* req_props{nullptr};     // Per-request transient PropertyBus
    PropertyBus* sticky_props{nullptr};  // Cross-request sticky PropertyBus (e.g. Alignment, EIS/OIS)
    std::shared_ptr<CamFence> early_fence;

    void SignalEarlyFence(CamResult status = CAM_RESULT_SUCCESS) const {
        if (early_fence && !early_fence->IsSignaled()) {
            (void)early_fence->Signal(status);
        }
    }
};

/**
 * @brief Standard Qualcomm CamX-style Node Contract (3A / Scene / ZoomAlign / future EIS & OIS).
 * All pipeline features implement ICamNode with explicit Priority and non-fatal pass-through
 * semantics (returning CAM_RESULT_SCENE_NOT_MATCHED when disabled/unmatched).
 */
class ICamNode {
public:
    virtual ~ICamNode() = default;
    virtual const char* Name() const noexcept = 0;
    virtual NodePriority Priority() const noexcept { return NodePriority::NORMAL; }
    virtual bool IsDetached() const noexcept { return false; }
    virtual CamResult Execute(NodeExecContext& ctx) = 0;
};

}  // namespace cam::core
