#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <vector>

namespace cam::domain {

struct GyroSample {
    int64_t timestamp_ns{0};
    double gx{0.0};
    double gy{0.0};
    double gz{0.0};
};

/**
 * @brief Lightweight shared read-only gyroscope ring & time-window query service.
 *
 * Pure domain header (zero OS/driver/VPI/OpenCV dependencies). Owned at the
 * DualCameraService layer so AE, SceneAnalysis, dual-cam alignment, EIS, and
 * future SDK consumers share one consistent IMU timeline independently of VPI.
 *
 * Memory footprint: bounded ring (default 1024 samples ~= 32 KB). When no real
 * IMU provider or explicit test replay adapter is attached, queries return false
 * silently with zero background threads and zero VPI initialization.
 */
class SharedGyroRingService {
public:
    using QueryRangeFn = std::function<bool(int64_t start_ns,
                                            int64_t end_ns,
                                            std::vector<GyroSample>& out_samples)>;
    using TimeBoundsFn = std::function<bool(int64_t& out_first_ns, int64_t& out_last_ns)>;

    static constexpr size_t kDefaultCapacity = 1024U;

    explicit SharedGyroRingService(size_t capacity = kDefaultCapacity) noexcept
        : capacity_(capacity > 0U ? capacity : kDefaultCapacity) {}

    bool PushSample(const GyroSample& sample) {
        if (!std::isfinite(sample.gx) || !std::isfinite(sample.gy) || !std::isfinite(sample.gz)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        if (!ring_.empty() && sample.timestamp_ns <= ring_.back().timestamp_ns) {
            return false;
        }
        if (ring_.size() >= capacity_) {
            ring_.pop_front();
        }
        ring_.push_back(sample);
        return true;
    }

    void SetExternalProvider(QueryRangeFn query_fn, TimeBoundsFn bounds_fn) {
        std::lock_guard<std::mutex> lk(mtx_);
        ext_query_fn_ = std::move(query_fn);
        ext_bounds_fn_ = std::move(bounds_fn);
    }

    void ClearExternalProvider() {
        std::lock_guard<std::mutex> lk(mtx_);
        ext_query_fn_ = nullptr;
        ext_bounds_fn_ = nullptr;
    }

    void ClearSamples() {
        std::lock_guard<std::mutex> lk(mtx_);
        ring_.clear();
    }

    bool GetTimeBounds(int64_t& out_first_ns, int64_t& out_last_ns) const {
        TimeBoundsFn ext;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!ring_.empty()) {
                out_first_ns = ring_.front().timestamp_ns;
                out_last_ns = ring_.back().timestamp_ns;
                return true;
            }
            ext = ext_bounds_fn_;
        }
        return ext ? ext(out_first_ns, out_last_ns) : false;
    }

    bool GetSamplesInRange(int64_t start_ns,
                           int64_t end_ns,
                           std::vector<GyroSample>& out_samples) const {
        out_samples.clear();
        if (end_ns < start_ns) {
            return false;
        }
        QueryRangeFn ext;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (!ring_.empty()) {
                for (const auto& s : ring_) {
                    if (s.timestamp_ns >= start_ns && s.timestamp_ns <= end_ns) {
                        out_samples.push_back(s);
                    }
                }
                if (!out_samples.empty()) {
                    return true;
                }
            }
            ext = ext_query_fn_;
        }
        return ext ? ext(start_ns, end_ns, out_samples) : false;
    }

    bool HasDataSource() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return !ring_.empty() || static_cast<bool>(ext_query_fn_);
    }

    size_t Size() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return ring_.size();
    }

    size_t Capacity() const noexcept { return capacity_; }

private:
    size_t capacity_{kDefaultCapacity};
    mutable std::mutex mtx_;
    std::deque<GyroSample> ring_;
    QueryRangeFn ext_query_fn_;
    TimeBoundsFn ext_bounds_fn_;
};

}  // namespace cam::domain
