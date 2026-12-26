#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cam_core/domain/camera_types.hpp"
#include "cam_logger.hpp"

namespace cam::core {

struct StreamStatus {
    uint32_t stream_id{0};
    domain::StreamType type{domain::StreamType::PREVIEW};
    domain::PixelFormat format{domain::PixelFormat::NV12};
    std::string name;
    bool enabled{false};
    uint64_t frames_delivered{0};
};

/**
 * @brief Logical Camera Stream (CamX Stream equivalent: Preview / Snapshot / Video / Analysis).
 * Can be enabled/disabled dynamically at runtime without tearing down the pipeline.
 */
class CamStream {
public:
    using FramePtr = std::shared_ptr<domain::SyncedDualFrame>;
    using ConsumerFn = std::function<CamResult(const FramePtr&)>;

    explicit CamStream(domain::StreamConfig cfg, bool initially_enabled = false)
        : cfg_(std::move(cfg)), enabled_(initially_enabled) {}

    void SetEnabled(bool en) noexcept {
        const bool prev = enabled_.exchange(en, std::memory_order_relaxed);
        if (prev != en) {
            UMD_LOG(UMD_LOG_PIPELINE, "Stream[%u:%s] %s -> %s",
                    cfg_.stream_id, cfg_.name.c_str(),
                    prev ? "ENABLED" : "DISABLED",
                    en ? "ENABLED" : "DISABLED");
        }
    }

    bool IsEnabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    void SetConsumer(ConsumerFn fn) {
        std::lock_guard<std::mutex> lock(cb_mtx_);
        consumer_ = std::move(fn);
    }

    CamResult Deliver(const FramePtr& frame) {
        if (!IsEnabled()) return CAM_RESULT_SCENE_NOT_MATCHED;
        CAM_TRACE_SCOPE_FMT(TRACE_MASK_DRQ_DETAIL, "CamStream::Deliver[%s]", cfg_.name.c_str());

        ConsumerFn fn;
        {
            std::lock_guard<std::mutex> lock(cb_mtx_);
            fn = consumer_;
        }
        CamResult res = CAM_RESULT_SUCCESS;
        if (fn) {
            res = fn(frame);
        }
        if (CAM_SUCCEEDED(res)) {
            frames_delivered_.fetch_add(1, std::memory_order_relaxed);
        }
        return res;
    }

    StreamStatus Status() const {
        std::lock_guard<std::mutex> lock(cb_mtx_);
        return StreamStatus{
            cfg_.stream_id, cfg_.type, cfg_.format, cfg_.name,
            IsEnabled(), frames_delivered_.load(std::memory_order_relaxed)
        };
    }

    void UpdateFormat(int width, int height, int fps, domain::PixelFormat fmt) {
        std::lock_guard<std::mutex> lock(cb_mtx_);
        cfg_.width = width;
        cfg_.height = height;
        cfg_.fps = fps;
        cfg_.format = fmt;
    }

    const domain::StreamConfig& Config() const noexcept { return cfg_; }

private:
    domain::StreamConfig cfg_;
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> frames_delivered_{0};
    mutable std::mutex cb_mtx_;
    ConsumerFn consumer_;
};

/**
 * @brief Abstract processing node inside a CamPipeline (future Zoom / EIS / AI nodes).
 */
class IPipelineNode {
public:
    virtual ~IPipelineNode() = default;
    virtual const char* Name() const = 0;
    virtual CamResult Process(domain::SyncedDualFrame& frame) = 0;
};

/**
 * @brief Multi-Stream Camera Pipeline (CamX Pipeline equivalent).
 * Executes ordered IPipelineNodes and fans out pure NV12 frames to enabled CamStreams.
 */
class CamPipeline {
public:
    explicit CamPipeline(std::string name) : name_(std::move(name)) {}

    std::shared_ptr<CamStream> AddStream(domain::StreamConfig cfg, bool enabled = false) {
        std::lock_guard<std::mutex> lock(mtx_);
        auto stream = std::make_shared<CamStream>(std::move(cfg), enabled);
        streams_.push_back(stream);
        UMD_LOG(UMD_LOG_PIPELINE, "Pipeline[%s] registered stream[%u:%s] fmt=%s enabled=%d",
                name_.c_str(), stream->Config().stream_id, stream->Config().name.c_str(),
                domain::PixelFormatToStr(stream->Config().format), enabled ? 1 : 0);
        return stream;
    }

    void AddNode(std::shared_ptr<IPipelineNode> node) {
        std::lock_guard<std::mutex> lock(mtx_);
        nodes_.push_back(std::move(node));
    }

    CamResult SetStreamEnabled(domain::StreamType type, bool enabled) {
        std::lock_guard<std::mutex> lock(mtx_);
        bool found = false;
        for (auto& s : streams_) {
            if (s->Config().type == type) {
                s->SetEnabled(enabled);
                found = true;
            }
        }
        return found ? CAM_RESULT_SUCCESS : CAM_RESULT_E_INVALID_PARAM;
    }

    bool IsStreamEnabled(domain::StreamType type) const {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& s : streams_) {
            if (s->Config().type == type && s->IsEnabled()) return true;
        }
        return false;
    }

    CamResult Dispatch(const std::shared_ptr<domain::SyncedDualFrame>& frame) {
        if (!frame) return CAM_RESULT_E_INVALID_PARAM;
        CAM_TRACE_SCOPE(TRACE_MASK_PIPELINE, "CamPipeline::Dispatch");
        std::vector<std::shared_ptr<IPipelineNode>> nodes_copy;
        std::vector<std::shared_ptr<CamStream>> streams_copy;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            nodes_copy = nodes_;
            streams_copy = streams_;
        }

        for (auto& node : nodes_copy) {
            if (!node) continue;
            CamResult nr = node->Process(*frame);
            if (CAM_FAILED(nr)) {
                UMD_LOG_ERR(UMD_LOG_PIPELINE, nr, "Pipeline[%s] node %s failed",
                            name_.c_str(), node->Name());
                return nr;
            }
        }

        for (auto& stream : streams_copy) {
            if (stream && stream->IsEnabled()) {
                (void)stream->Deliver(frame);
            }
        }
        return CAM_RESULT_SUCCESS;
    }

    std::vector<StreamStatus> GetStreamStatuses() const {
        std::lock_guard<std::mutex> lock(mtx_);
        std::vector<StreamStatus> out;
        out.reserve(streams_.size());
        for (const auto& s : streams_) {
            out.push_back(s->Status());
        }
        return out;
    }

    void UpdateStreamFormats(int width, int height, int fps, domain::PixelFormat fmt) {
        std::lock_guard<std::mutex> lock(mtx_);
        for (auto& s : streams_) {
            if (s) {
                s->UpdateFormat(width, height, fps, fmt);
            }
        }
    }

    const std::string& Name() const noexcept { return name_; }

private:
    std::string name_;
    mutable std::mutex mtx_;
    std::vector<std::shared_ptr<IPipelineNode>> nodes_;
    std::vector<std::shared_ptr<CamStream>> streams_;
};

}  // namespace cam::core
