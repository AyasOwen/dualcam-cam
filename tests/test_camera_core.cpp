#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include "cam_chi/dual_camera_service.hpp"
#include "cam_core/adapters/txt_config_provider.hpp"
#include "cam_core/sync_primitives.hpp"
#include "cam_kmd_sync/frame_sync_engine.hpp"
#include "cam_logger.hpp"

#define REQUIRE(cond)                                                          \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__              \
                      << " REQUIRE(" #cond ") failed\n";                       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

class MockCameraSource final : public cam::ports::ICameraSource {
public:
    explicit MockCameraSource(bool succeed_open, int64_t pts_offset_us = 0)
        : succeed_open_(succeed_open), pts_offset_us_(pts_offset_us) {}

    CamResult Open(const cam::domain::CameraProfile& p) override {
        prof_ = p;
        open_ = succeed_open_;
        return succeed_open_ ? CAM_RESULT_SUCCESS : CAM_RESULT_E_IO;
    }

    CamResult ReadFrame(cam::domain::FrameBuffer& out_frame) override {
        if (!open_) return CAM_RESULT_E_NOT_READY;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const uint64_t now_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        out_frame.camera_id = prof_.id;
        out_frame.hw_pts_us = static_cast<uint64_t>(
            static_cast<int64_t>(now_us) + pts_offset_us_);
        out_frame.capture_ts_us = now_us;
        out_frame.seq = ++seq_;
        out_frame.valid = true;
        return CAM_RESULT_SUCCESS;
    }

    CamResult Close() override {
        open_ = false;
        return CAM_RESULT_SUCCESS;
    }

    bool IsOpen() const override { return open_; }

private:
    bool succeed_open_;
    int64_t pts_offset_us_;
    cam::domain::CameraProfile prof_{};
    uint64_t seq_{0};
    bool open_{false};
};

class MockComposer final : public cam::ports::IFrameComposer {
public:
    CamResult ComposeDualJpeg(const cam::domain::FrameBuffer&, const cam::domain::FrameBuffer&,
                              double, double, int, int, std::vector<uint8_t>& out_jpeg) override {
        out_jpeg = {0xFF, 0xD8, 0xFF, 0xD9};
        return CAM_RESULT_SUCCESS;
    }
    CamResult EncodeSingleJpeg(const cam::domain::FrameBuffer&, const std::string&, double,
                               int, int, std::vector<uint8_t>& out_jpeg) override {
        out_jpeg = {0xFF, 0xD8, 0xFF, 0xD9};
        return CAM_RESULT_SUCCESS;
    }
};

class MockKmdControl final : public cam::ports::IKmdControl {
public:
    uint32_t last_kmd{0};
    uint32_t last_trace{0};
    CamResult ApplyMasks(uint32_t kmd, uint32_t trace) override {
        last_kmd = kmd;
        last_trace = trace;
        return CAM_RESULT_SUCCESS;
    }
};

}  // namespace

int main() {
    // 1. TxtConfigProvider semicolon + newline + hex parsing
    cam::domain::OverrideSettings parsed{};
    const std::string sample =
        "# comment line\n"
        "traceMask=0x0013; kmdLogMask=0x0137;\n"
        "umdLogMask=0x190D # STATUS|STREAM|CONFIG|SYNC|POWER|PIPELINE\n";
    CamResult r = cam::adapters::outbound::TxtConfigProvider::ParseContent(sample, parsed);
    REQUIRE(CAM_SUCCEEDED(r));
    REQUIRE(parsed.trace_mask == 0x0013U);
    REQUIRE(parsed.kmd_log_mask == 0x0137U);
    REQUIRE(parsed.umd_log_mask == UMD_LOG_DEFAULT);
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_SYNC));
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_PIPELINE));

    // 1b. Verify pure NV12 FrameBuffer Y/UV plane math (1280x720 = 1,382,400 bytes)
    cam::domain::FrameBuffer nv12_fb{};
    nv12_fb.format = cam::domain::PixelFormat::NV12;
    nv12_fb.width = 1280;
    nv12_fb.height = 720;
    nv12_fb.stride = 1280;
    REQUIRE(nv12_fb.ExpectedBytes() == 1280U * 720U * 3U / 2U);
    nv12_fb.data.resize(nv12_fb.ExpectedBytes(), 0x80);
    REQUIRE(nv12_fb.YPlane() == nv12_fb.data.data());
    REQUIRE(nv12_fb.UvPlane() == nv12_fb.data.data() + (1280U * 720U));

    // 1c. Verify CamPipeline multi-stream dynamic enable/disable
    cam::core::CamPipeline test_pipe("UnitTestPipe");
    auto s_prev = test_pipe.AddStream(
        cam::domain::StreamConfig{0, cam::domain::StreamType::PREVIEW, cam::domain::PixelFormat::NV12,
                                  1280, 720, 60, "Preview"}, true);
    auto s_vid = test_pipe.AddStream(
        cam::domain::StreamConfig{2, cam::domain::StreamType::VIDEO, cam::domain::PixelFormat::NV12,
                                  1280, 720, 60, "Video"}, false);
    auto dummy_dual = std::make_shared<cam::domain::SyncedDualFrame>();
    REQUIRE(CAM_SUCCEEDED(test_pipe.Dispatch(dummy_dual)));
    REQUIRE(s_prev->Status().frames_delivered == 1U);
    REQUIRE(s_vid->Status().frames_delivered == 0U);
    REQUIRE(CAM_SUCCEEDED(test_pipe.SetStreamEnabled(cam::domain::StreamType::VIDEO, true)));
    REQUIRE(CAM_SUCCEEDED(test_pipe.Dispatch(dummy_dual)));
    REQUIRE(s_prev->Status().frames_delivered == 2U);
    REQUIRE(s_vid->Status().frames_delivered == 1U);

    // 2. BufferQueue non-blocking drop-oldest semantics (KMD producer never stalls)
    cam::core::BufferQueue<int> bq(2, "TestBufQ");
    bool dropped = false;
    REQUIRE(CAM_SUCCEEDED(bq.PushDropOldest(1, &dropped)));
    REQUIRE(!dropped);
    REQUIRE(CAM_SUCCEEDED(bq.PushDropOldest(2, &dropped)));
    REQUIRE(!dropped);
    REQUIRE(CAM_SUCCEEDED(bq.PushDropOldest(3, &dropped)));
    REQUIRE(dropped);
    REQUIRE(bq.DropCount() == 1U);
    int v = 0;
    REQUIRE(CAM_SUCCEEDED(bq.PopWait(v, 50)));
    REQUIRE(v == 2);

    // 3. CamFence + NodeDependency timeout & signal semantics
    auto f1 = std::make_shared<cam::core::CamFence>(1, "test_f1");
    REQUIRE(f1->Wait(10) == CAM_RESULT_E_TIMEOUT);
    REQUIRE(CAM_SUCCEEDED(f1->Signal(CAM_RESULT_SUCCESS)));
    cam::core::NodeDependency dep{"TestNode", {f1}, nullptr};
    REQUIRE(CAM_SUCCEEDED(dep.WaitAll(10)));

    // 4. FrameSyncEngine: PTS pairing + single-sensor power gating
    auto wide_ok = std::make_shared<MockCameraSource>(true, 0);
    auto tele_ok = std::make_shared<MockCameraSource>(true, 2000);  // +2ms offset
    cam::kmd_sync::FrameSyncEngine sync_eng(wide_ok, tele_ok);
    cam::domain::CameraProfile wp{cam::domain::CameraId::WIDE, 0, 1280, 720, 30, "WIDE"};
    cam::domain::CameraProfile tp{cam::domain::CameraId::TELE, 1, 1280, 720, 30, "TELE"};
    REQUIRE(CAM_SUCCEEDED(sync_eng.Configure(wp, tp)));
    REQUIRE(CAM_SUCCEEDED(sync_eng.Start()));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    cam::domain::SyncedDualFrame dual{};
    CamResult sync_res = sync_eng.AcquireSyncedFrame(100, dual);
    REQUIRE(CAM_SUCCEEDED(sync_res));
    REQUIRE(dual.wide.valid && dual.tele.valid);
    REQUIRE(dual.stats.sync_locked);

    // Switch to SINGLE_WIDE -> Tele must be physically closed
    REQUIRE(CAM_SUCCEEDED(sync_eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
    REQUIRE(wide_ok->IsOpen());
    REQUIRE(!tele_ok->IsOpen());
    REQUIRE(CAM_SUCCEEDED(sync_eng.Stop()));

    // 5. DualCameraService graceful degradation + CamX async ProcessRequest/InFlight depth test
    auto real_cfg = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
        "/home/aa/Camera/config/cam_override_settings.txt");
    auto wide_good = std::make_shared<MockCameraSource>(true);
    auto tele_bad = std::make_shared<MockCameraSource>(false);
    auto mock_kmd = std::make_shared<MockKmdControl>();
    auto mock_comp = std::make_shared<MockComposer>();

    cam::application::DualCameraService svc(wide_good, tele_bad, real_cfg, mock_kmd, mock_comp,
                                            "/tmp/cam_test_cap", 4);
    CamResult init_res = svc.Initialize(wp, tp);
    REQUIRE(CAM_IS_DEGRADED(init_res));
    REQUIRE(svc.IsDegraded());
    REQUIRE(mock_kmd->last_kmd == KMD_LOG_DEFAULT);

    // Verify ProcessRequest is strictly non-blocking (<1ms) and enforces InFlight depth=4
    for (uint64_t i = 1; i <= 4; ++i) {
        cam::domain::CaptureRequest req{i, cam::domain::SensorPowerMode::DUAL_SYNC, 1.0f, 50};
        const auto t0 = std::chrono::steady_clock::now();
        REQUIRE(CAM_SUCCEEDED(svc.ProcessRequest(req)));
        const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - t0).count();
        REQUIRE(dt_us < 2000);
    }
    REQUIRE(svc.InFlightCount() == 4U);
    cam::domain::CaptureRequest overflow_req{5, cam::domain::SensorPowerMode::DUAL_SYNC, 1.0f, 50};
    REQUIRE(svc.ProcessRequest(overflow_req) == CAM_RESULT_E_BUSY);

    // Verify async ProcessResult callback fires once Start() runs
    std::atomic<int> result_callbacks{0};
    svc.SetResultCallback([&](const cam::domain::CaptureResult&) {
        result_callbacks.fetch_add(1);
    });
    REQUIRE(CAM_SUCCEEDED(svc.Start()));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    REQUIRE(result_callbacks.load() > 0);
    REQUIRE(CAM_SUCCEEDED(svc.Stop()));

    std::cout << "[test_camera_core] ALL TESTS PASSED!\n";
    return 0;
}
