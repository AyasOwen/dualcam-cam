#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app_config_cli.hpp"
#include "http_mjpeg_server.hpp"
#include "cam_chi/color_shading_corrector.hpp"
#include "cam_chi/dual_camera_service.hpp"
#include "cam_chi/photo_capture_service.hpp"
#include "cam_chi/scene_analyzer.hpp"
#include "cam_chi/specular_glare_remover.hpp"
#include "cam_chi/three_a_sync_node.hpp"
#include "cam_chi/zoom_sat_controller.hpp"
#include "cam_core/adapters/libargus_source.hpp"
#include "cam_core/adapters/opencv_frame_composer.hpp"
#include "cam_core/adapters/txt_config_provider.hpp"
#include "cam_core/adapters/yuv_file_storage.hpp"
#include "cam_core/drq.hpp"
#include "cam_core/sync_primitives.hpp"
#include "cam_core/thread_affinity.hpp"
#include "cam_kmd_sync/frame_sync_engine.hpp"
#include "cam_logger.hpp"
#include "cam_sdk.h"

#define REQUIRE(cond)                                                          \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__              \
                      << " REQUIRE(" #cond ") failed\n";                       \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace cam::adapters::outbound {
struct Nv12VideoRecorderTestPeer {
    static std::unique_lock<std::mutex> LockIoMutex(Nv12VideoRecorder& rec) {
        return std::unique_lock<std::mutex>(rec.mtx_);
    }
};
}  // namespace cam::adapters::outbound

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
        out_frame.sof_ts_us = static_cast<uint64_t>(
            static_cast<int64_t>(now_us) + pts_offset_us_);
        out_frame.eof_ts_us = now_us;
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
    std::atomic<uint64_t> drop_notify_count{0};
    std::atomic<uint64_t> last_drop_req{0};
    std::atomic<int64_t> last_drop_frame{0};
    CamResult ApplyMasks(uint32_t kmd, uint32_t trace) override {
        last_kmd = kmd;
        last_trace = trace;
        return CAM_RESULT_SUCCESS;
    }
    CamResult NotifyFrameDrop(uint64_t req_id, int64_t frame_id, const char*) override {
        last_drop_req.store(req_id);
        last_drop_frame.store(frame_id);
        drop_notify_count.fetch_add(1);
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
        "umdLogMask=0xDD91D; umdVerboseMask=0x10000; hal3SummaryEveryN=1;\n"
        "sceneEnable=1; sceneHighlightAeEnable=1; sceneEvalHz=15; threeASlewEvPerStep=0.25;\n"
        "glareMode=force; glareOverlay=1; photoMode=hdr; zoomSmoothMs=200; zoomAntiGhost=1; teleLscEnable=0;\n";
    CamResult r = cam::adapters::outbound::TxtConfigProvider::ParseContent(sample, parsed);
    REQUIRE(CAM_SUCCEEDED(r));
    REQUIRE(parsed.trace_mask == 0x0013U);
    REQUIRE(parsed.kmd_log_mask == 0x0137U);
    REQUIRE(parsed.umd_log_mask == UMD_LOG_DEFAULT);
    REQUIRE(parsed.umd_verbose_mask == UMD_LOG_SCENE);
    REQUIRE(parsed.hal3_summary_every_n == 1U);
    REQUIRE(parsed.scene_enable);
    REQUIRE(parsed.scene_highlight_ae_enable);
    REQUIRE(parsed.scene_eval_hz == 15U);
    REQUIRE(std::fabs(parsed.three_a_slew_ev_per_step - 0.25f) < 0.001f);
    REQUIRE(parsed.glare_mode == cam::domain::GlareMode::FORCE);
    REQUIRE(parsed.glare_overlay);
    REQUIRE(parsed.photo_mode == cam::domain::PhotoMode::HDR);
    REQUIRE(parsed.zoom_smooth_ms == 200U);
    REQUIRE(parsed.zoom_anti_ghost);
    REQUIRE(!parsed.tele_lsc_enable);
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_LSC));
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_SYNC));
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_PIPELINE));
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_SCENE));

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
    // With satPowerSave=1 default, Initialize boots cleanly in SINGLE_WIDE (Wide only),
    // and explicitly requesting DUAL_SYNC degrades gracefully when Tele fails to open!
    CamResult init_res = svc.Initialize(wp, tp);
    REQUIRE(CAM_SUCCEEDED(init_res));
    REQUIRE(svc.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_WIDE);
    CamResult dual_res = svc.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC);
    REQUIRE(CAM_IS_DEGRADED(dual_res));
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

    // 6. CamX DRQ Diamond DAG: WaitDep vs Exec + Exact Blocker Attribution + Stall Dump
    {
        cam::core::DeferredRequestQueue drq("UnitTest_DRQ", 2);
        REQUIRE(CAM_SUCCEEDED(drq.Start()));

        auto f_root = std::make_shared<cam::core::CamFence>(100, "Root_Fence");
        auto f_fast = std::make_shared<cam::core::CamFence>(100, "FastBranch_Fence");
        auto f_slow = std::make_shared<cam::core::CamFence>(100, "SlowBranch_Fence");
        auto f_join = std::make_shared<cam::core::CamFence>(100, "JoinDone_Fence");

        std::mutex pmtx;
        cam::core::Hal3RequestProfile hal3{};
        hal3.request_id = 100;
        hal3.submit_ts_us = cam::core::DeferredRequestQueue::SteadyNowUs();
        cam::core::DrqNodeProfile join_prof{};

        cam::core::DrqWorkItem fast_node{};
        fast_node.request_id = 100;
        fast_node.node_name = "FastBranch";
        fast_node.wait_fences = {f_root};
        fast_node.signal_fence = f_fast;
        fast_node.work_fn = []() { return CAM_RESULT_SUCCESS; };
        fast_node.on_complete = [&](const cam::core::DrqNodeProfile& p) {
            std::lock_guard<std::mutex> l(pmtx);
            hal3.nodes.push_back(p);
        };

        cam::core::DrqWorkItem slow_node{};
        slow_node.request_id = 100;
        slow_node.node_name = "SlowBranch";
        slow_node.wait_fences = {f_root};
        slow_node.signal_fence = f_slow;
        slow_node.work_fn = []() {
            std::this_thread::sleep_for(std::chrono::milliseconds(6));
            return CAM_RESULT_SUCCESS;
        };
        slow_node.on_complete = [&](const cam::core::DrqNodeProfile& p) {
            std::lock_guard<std::mutex> l(pmtx);
            hal3.nodes.push_back(p);
        };

        cam::core::DrqWorkItem join_node{};
        join_node.request_id = 100;
        join_node.node_name = "JoinNode";
        join_node.wait_fences = {f_fast, f_slow};
        join_node.signal_fence = f_join;
        join_node.work_fn = []() { return CAM_RESULT_SUCCESS; };
        join_node.on_complete = [&](const cam::core::DrqNodeProfile& p) {
            std::lock_guard<std::mutex> l(pmtx);
            join_prof = p;
            hal3.nodes.push_back(p);
            hal3.Finalize(cam::core::DeferredRequestQueue::SteadyNowUs());
            drq.RecordHal3Profile(hal3, 1);
        };

        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(fast_node))));
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(slow_node))));
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(join_node))));
        REQUIRE(CAM_SUCCEEDED(f_root->Signal(CAM_RESULT_SUCCESS)));
        REQUIRE(CAM_SUCCEEDED(f_join->Wait(500)));

        // JoinNode MUST accurately attribute its ~6ms wait to SlowBranch_Fence!
        REQUIRE(join_prof.blocker_dep_name == "SlowBranch_Fence");
        REQUIRE(join_prof.wait_dep_us >= 4000ULL);
        REQUIRE(hal3.bottleneck_node == "JoinNode" || hal3.bottleneck_node == "SlowBranch");

        // Verify Stall Watchdog DumpPendingStalls catches an unsignaled dependency
        auto f_stuck = std::make_shared<cam::core::CamFence>(101, "MissingSensor_Fence");
        auto f_stuck_done = std::make_shared<cam::core::CamFence>(101, "StuckDone_Fence");
        cam::core::DrqWorkItem stuck_node{};
        stuck_node.request_id = 101;
        stuck_node.node_name = "StuckAlgoNode";
        stuck_node.wait_fences = {f_stuck};
        stuck_node.signal_fence = f_stuck_done;
        stuck_node.work_fn = []() { return CAM_RESULT_SUCCESS; };
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(stuck_node))));

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto stalls = drq.DumpPendingStalls(5000ULL, false);
        REQUIRE(stalls.size() == 1U);
        REQUIRE(stalls[0].node_name == "StuckAlgoNode");
        REQUIRE(stalls[0].unsignaled_deps.size() == 1U);
        REQUIRE(stalls[0].unsignaled_deps[0] == "MissingSensor_Fence");

        (void)f_stuck->Signal(CAM_RESULT_SUCCESS);
        REQUIRE(CAM_SUCCEEDED(f_stuck_done->Wait(500)));
        REQUIRE(CAM_SUCCEEDED(drq.Stop()));
    }

    // 7. Dual-Cam 3A Sync Controller: Master-Slave lock, deadband skip, unlock & graceful degradation
    {
        class Mock3ASource final : public cam::ports::ICameraSource {
        public:
            CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_SUCCESS; }
            CamResult Close() override { return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return true; }
            bool Supports3AControl() const override { return true; }
            CamResult Apply3AControl(const cam::domain::Sensor3AControl& ctrl) override {
                last_ctrl = ctrl;
                ++apply_count;
                return CAM_RESULT_SUCCESS;
            }
            cam::domain::Sensor3AControl last_ctrl{};
            int apply_count{0};
        };

        auto slave_hw = std::make_shared<Mock3ASource>();
        cam::application::ThreeASyncController ctrl(slave_hw, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);

        cam::domain::SyncedDualFrame pair{};
        pair.wide.valid = true;
        pair.tele.valid = true;
        pair.wide.meta.exposure_ns = 10000000ULL;
        pair.wide.meta.analog_gain = 4.0f;
        pair.wide.meta.awb_valid = true;
        pair.wide.meta.awb_gains[0] = 1.8f;
        pair.wide.meta.awb_gains[3] = 1.5f;
        pair.tele.meta.exposure_ns = 14000000ULL;
        pair.tele.meta.analog_gain = 6.0f;

        cam::application::ThreeASyncDecision dec{};
        REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dec)));
        REQUIRE(dec.should_apply_hw);
        REQUIRE(dec.exp_delta_us == 4000);
        REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dec)));
        REQUIRE(slave_hw->apply_count == 1);
        REQUIRE(slave_hw->last_ctrl.manual_ae);
        REQUIRE(slave_hw->last_ctrl.manual_awb);
        REQUIRE(slave_hw->last_ctrl.exposure_ns == 10000000ULL);

        // Steady frame within deadband must NOT spam Argus repeat() IPC
        pair.tele.meta.exposure_ns = 10050000ULL;
        pair.tele.meta.analog_gain = 4.05f;
        REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dec)));
        REQUIRE(!dec.should_apply_hw);
        REQUIRE(dec.converged);

        // Switching mode OFF must unlock Slave back to AUTO
        REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::OFF)));
        REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dec)));
        REQUIRE(dec.should_apply_hw);
        REQUIRE(!dec.target_ctrl.manual_ae);
        REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dec)));
        REQUIRE(slave_hw->apply_count == 2);

        // Graceful degradation when backend doesn't support HW 3A (e.g. GStreamer)
        auto plain_src = std::make_shared<MockCameraSource>(true);
        cam::application::ThreeASyncController degraded_ctrl(plain_src);
        cam::application::ThreeASyncDecision dec2{};
        REQUIRE(CAM_SUCCEEDED(degraded_ctrl.ComputeMasterDecision(pair, dec2)));
        REQUIRE(degraded_ctrl.ApplySlaveControl(dec2) == CAM_RESULT_E_NOT_SUPPORTED);

        // 8. Zero-copy DMA-BUF FrameBuffer view + Cross-sensor Y/Cb/Cr closed-loop adaptation
        std::vector<uint8_t> wide_y(128 * 64, 100);
        std::vector<uint8_t> wide_uv(128 * 32, 128);
        std::vector<uint8_t> tele_y(128 * 64, 145);  // Brighter lens (e.g. F1.4)
        std::vector<uint8_t> tele_uv(128 * 32, 128);
        for (size_t i = 0; i < tele_uv.size(); i += 2) {
            tele_uv[i] = 118;      // Cb lower -> warmer/yellow tint
            tele_uv[i + 1] = 136;  // Cr higher -> redder tint
        }
        auto owner = std::make_shared<int>(42);
        cam::domain::SyncedDualFrame zc_pair{};
        zc_pair.wide.valid = true;
        zc_pair.wide.format = cam::domain::PixelFormat::NV12;
        zc_pair.wide.width = 128;
        zc_pair.wide.height = 64;
        zc_pair.wide.stride = 128;
        zc_pair.wide.uv_stride = 128;
        zc_pair.wide.ext_y_ptr = wide_y.data();
        zc_pair.wide.ext_uv_ptr = wide_uv.data();
        zc_pair.wide.native_owner = owner;
        zc_pair.wide.meta.exposure_ns = 10000000ULL;
        zc_pair.wide.meta.analog_gain = 4.0f;
        zc_pair.wide.meta.awb_valid = true;
        zc_pair.wide.meta.awb_gains[0] = 1.6f;
        zc_pair.wide.meta.awb_gains[3] = 1.5f;
        zc_pair.wide.meta.ccm_valid = true;

        zc_pair.tele = zc_pair.wide;
        zc_pair.tele.ext_y_ptr = tele_y.data();
        zc_pair.tele.ext_uv_ptr = tele_uv.data();
        REQUIRE(zc_pair.wide.IsZeroCopy());
        REQUIRE(zc_pair.wide.HasValidPixels());
        REQUIRE(zc_pair.wide.data.empty());

        auto cross_hw = std::make_shared<Mock3ASource>();
        cam::application::ThreeASyncController cross_ctrl(cross_hw);
        cam::application::ThreeASyncDecision d1{};
        REQUIRE(CAM_SUCCEEDED(cross_ctrl.ComputeMasterDecision(zc_pair, d1)));
        REQUIRE(d1.y_delta > 40.0f);
        REQUIRE(d1.cb_delta < -5.0f);
        REQUIRE(d1.cr_delta > 5.0f);
        REQUIRE(CAM_SUCCEEDED(cross_ctrl.ApplySlaveControl(d1)));

        // After settle window, second evaluation must adapt sens_ratio < 1.0, wb_trim_b > 1.0, wb_trim_r < 1.0
        std::this_thread::sleep_for(std::chrono::milliseconds(130));
        cam::application::ThreeASyncDecision d2{};
        REQUIRE(CAM_SUCCEEDED(cross_ctrl.ComputeMasterDecision(zc_pair, d2)));
        const auto cs = cross_ctrl.GetStats();
        REQUIRE(cs.sens_ratio < 1.0f);
        REQUIRE(cs.wb_trim_b > 1.0f);
        REQUIRE(cs.wb_trim_r < 1.0f);
    }

    // 9. Phase 5: OnlineSpatialAligner (unfixed dual-cam 4-DoF + displacement self-healing) & ZoomSatController
    {
        const int W = 640, H = 360;
        cv::Mat wide_y(H, W, CV_8UC1, cv::Scalar(40));
        // Draw unique non-repeating geometric landmarks (deterministic LCG) so ORB descriptors are distinct
        uint32_t seed = 1234567U;
        auto next_rng = [&]() -> uint32_t {
            seed = seed * 1664525U + 1013904223U;
            return seed;
        };
        for (int i = 0; i < 65; ++i) {
            const int x = 90 + static_cast<int>(next_rng() % (W - 180));
            const int y = 55 + static_cast<int>(next_rng() % (H - 110));
            const int rw = 12 + static_cast<int>(next_rng() % 38);
            const int rh = 10 + static_cast<int>(next_rng() % 30);
            const int lum = 120 + static_cast<int>(next_rng() % 130);
            if (i % 3 == 0) {
                cv::rectangle(wide_y, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(lum), -1);
                cv::line(wide_y, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(20), 2);
            } else if (i % 3 == 1) {
                cv::circle(wide_y, cv::Point(x, y), 6 + (rw % 16), cv::Scalar(lum), -1);
                cv::rectangle(wide_y, cv::Point(x - 4, y - 4), cv::Point(x + 8, y + 3), cv::Scalar(30), -1);
            } else {
                char txt[8];
                std::snprintf(txt, sizeof(txt), "K%02d", i);
                cv::putText(wide_y, txt, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                            0.45 + (rw % 5) * 0.1, cv::Scalar(lum), 2);
            }
        }
        cv::Mat uv_blank(H / 2, W, CV_8UC1, cv::Scalar(128));

        // Build ground-truth similarity transform: scale=1.65x, rot=+2.5deg, center shift (+20, -10)
        auto make_warped_tele = [&](float scale, float rot_deg, float shift_x, float shift_y) {
            cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), -rot_deg, scale);
            M.at<double>(0, 2) += shift_x;
            M.at<double>(1, 2) += shift_y;
            cv::Mat tele_y;
            cv::warpAffine(wide_y, tele_y, M, cv::Size(W, H), cv::INTER_LINEAR);
            return tele_y;
        };

        auto wrap_nv12 = [&](const cv::Mat& y_mat) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = W;
            fb.height = H;
            fb.stride = W;
            fb.uv_stride = W;
            fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U);
            std::memcpy(fb.data.data(), y_mat.data, static_cast<size_t>(W) * H);
            std::memcpy(fb.data.data() + static_cast<size_t>(W) * H, uv_blank.data,
                        static_cast<size_t>(W) * (H / 2));
            return fb;
        };

        cam::application::OnlineSpatialAligner aligner;
        auto wide_fb = wrap_nv12(wide_y);
        auto tele_fb1 = wrap_nv12(make_warped_tele(1.65f, 2.5f, 20.0f, -10.0f));
        REQUIRE(CAM_SUCCEEDED(aligner.Update(wide_fb, tele_fb1, true)));
        const auto al1 = aligner.GetAlignment();
        REQUIRE(al1.valid);
        REQUIRE(al1.locked);
        REQUIRE(std::fabs(al1.scale - 1.65f) < 0.12f);
        REQUIRE(std::fabs(al1.rot_deg - 2.5f) < 2.0f);
        REQUIRE(al1.inliers >= 12);

        // Simulate bumping the unfixed Tele camera (+45px shift):
        // 1 frame alone must NOT trigger false recal (parallax rejection), 3 consistent frames MUST!
        auto tele_fb2 = wrap_nv12(make_warped_tele(1.65f, 2.5f, 65.0f, -10.0f));
        REQUIRE(CAM_SUCCEEDED(aligner.Update(wide_fb, tele_fb2, true)));
        REQUIRE(aligner.GetAlignment().recal_count == 0U);
        REQUIRE(CAM_SUCCEEDED(aligner.Update(wide_fb, tele_fb2, true)));
        REQUIRE(CAM_SUCCEEDED(aligner.Update(wide_fb, tele_fb2, true)));
        const auto al2 = aligner.GetAlignment();
        REQUIRE(al2.recal_count >= 1U);
        REQUIRE(al2.dx > al1.dx + 25.0f);

        // Verify ZoomSatController Early Warm-Up + Hysteresis power-save state machine
        cam::application::ZoomSatController sat;
        REQUIRE(CAM_SUCCEEDED(sat.SetPowerSaveEnabled(true)));
        sat.SetCooldownMs(0);
        cam::domain::SyncedDualFrame pair{};
        pair.wide = wide_fb;
        pair.tele = tele_fb1;
        REQUIRE(CAM_SUCCEEDED(sat.OnSyncedFrame(pair, true)));

        REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(1.0f)));
        REQUIRE(sat.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                cam::domain::SensorPowerMode::SINGLE_WIDE);
        REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(1.50f)));
        REQUIRE(sat.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(2.80f)));
        REQUIRE(sat.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                cam::domain::SensorPowerMode::SINGLE_TELE);
        REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(1.90f)));
        REQUIRE(sat.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::SINGLE_TELE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);

        // Verify aligned continuous zoom JPEG rendering works cleanly in fusion band
        REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(1.70f)));
        std::vector<uint8_t> zoom_jpg;
        REQUIRE(CAM_SUCCEEDED(sat.RenderZoomJpeg(pair, 640, 360, 80, zoom_jpg)));
        REQUIRE(zoom_jpg.size() > 1000U);
    }

    // 10. Sub-Plan A: SceneAnalyzer (metrics + hysteresis + Highlight AE) + 3A Slew Damping + Tap-to-AE
    {
        auto make_nv12_frame = [](int w, int h, uint8_t bg_y, uint8_t cb, uint8_t cr) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = w;
            fb.height = h;
            fb.stride = w;
            fb.uv_stride = w;
            fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
            std::memset(fb.data.data(), bg_y, static_cast<size_t>(w) * static_cast<size_t>(h));
            uint8_t* uv = fb.data.data() + static_cast<size_t>(w) * static_cast<size_t>(h);
            for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h) / 2U; i += 2) {
                uv[i] = cb;
                uv[i + 1] = cr;
            }
            return fb;
        };

        cam::application::SceneAnalyzer sa;
        sa.SetConfirmStreak(3);
        sa.SetCooldownMs(0);

        // Normal mid-gray frame -> stays NORMAL and throttle skips immediate second call
        auto normal_fb = make_nv12_frame(640, 360, 120, 128, 128);
        cam::application::SceneEvalAction act{};
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(normal_fb, &act, true)));
        REQUIRE(sa.GetState().decision == cam::domain::SceneDecision::NORMAL);
        REQUIRE(sa.Evaluate(normal_fb, &act, false) == CAM_RESULT_SCENE_NOT_MATCHED);

        // High-contrast HDR frame (15% blown highlights Y=250 + 30% dark shadows Y=15)
        auto hdr_fb = make_nv12_frame(640, 360, 110, 128, 128);
        for (int y = 0; y < 54; ++y) {
            std::memset(hdr_fb.data.data() + y * 640, 250, 640);  // 15% highlight blowout
        }
        for (int y = 252; y < 360; ++y) {
            std::memset(hdr_fb.data.data() + y * 640, 15, 640);   // 30% shadow
        }
        // 1st & 2nd frames must NOT flicker immediately (streak < 3)
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(hdr_fb, &act, true)));
        REQUIRE(sa.GetState().decision == cam::domain::SceneDecision::NORMAL);
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(hdr_fb, &act, true)));
        REQUIRE(sa.GetState().decision == cam::domain::SceneDecision::NORMAL);
        // 3rd consecutive frame confirms HIGHLIGHT_HDR & begins smooth EV ramp
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(hdr_fb, &act, true)));
        const auto s_hdr = sa.GetState();
        REQUIRE(s_hdr.decision == cam::domain::SceneDecision::HIGHLIGHT_HDR);
        REQUIRE(s_hdr.metrics.highlight_overflow_ratio > 0.10f);
        REQUIRE(s_hdr.metrics.dynamic_range_span >= 220.0f);
        REQUIRE(s_hdr.target_ev_offset <= -1.20f);
        REQUIRE(s_hdr.active_ev_offset < -0.03f);
        // Continued evaluations smoothly ramp EV deeper without abrupt step jumps
        for (int i = 0; i < 10; ++i) {
            REQUIRE(CAM_SUCCEEDED(sa.Evaluate(hdr_fb, &act, true)));
        }
        REQUIRE(sa.GetState().active_ev_offset < -0.15f);

        // Activating Tap-to-AE ROI pauses Highlight AE and ramps EV target back to 0.0
        cam::domain::AeRegionConfig roi{true, 0.3f, 0.4f, 0.2f, 1.0f};
        sa.SetAeRegionState(roi);
        for (int i = 0; i < 20; ++i) {
            REQUIRE(CAM_SUCCEEDED(sa.Evaluate(hdr_fb, &act, true)));
        }
        REQUIRE(std::fabs(sa.GetState().active_ev_offset) < 0.05f);
        sa.SetAeRegionState(cam::domain::AeRegionConfig{});

        // Localized specular glare spot (32x32 bright neutral patch on dark mid background)
        auto glare_fb = make_nv12_frame(640, 360, 85, 128, 128);
        for (int y = 140; y < 180; ++y) {
            std::memset(glare_fb.data.data() + y * 640 + 280, 245, 48);
        }
        for (int i = 0; i < 3; ++i) {
            REQUIRE(CAM_SUCCEEDED(sa.Evaluate(glare_fb, &act, true)));
        }
        REQUIRE(sa.GetState().decision == cam::domain::SceneDecision::SPECULAR_GLARE);
        REQUIRE(sa.GetState().metrics.specular_candidate_ratio > 0.002f);

        // Verify 3A Slew-Rate Damping caps sudden 4x exposure jump and freezes sens_ratio
        class MockAeSource final : public cam::ports::ICameraSource {
        public:
            CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            bool Supports3AControl() const override { return true; }
            CamResult Apply3AControl(const cam::domain::Sensor3AControl& c) override {
                last_3a = c;
                return CAM_RESULT_SUCCESS;
            }
            CamResult SetExposureCompensation(float ev) override {
                last_ev = ev;
                ++ev_calls;
                return CAM_RESULT_SUCCESS;
            }
            CamResult SetAeRegion(float nx, float ny, float sz, float w) override {
                roi_set = true;
                roi_x = nx; roi_y = ny; roi_sz = sz; roi_w = w;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ResetAeRegion() override {
                roi_set = false;
                return CAM_RESULT_SUCCESS;
            }
            bool open_{true};
            cam::domain::Sensor3AControl last_3a{};
            float last_ev{0.0f};
            int ev_calls{0};
            bool roi_set{false};
            float roi_x{0}, roi_y{0}, roi_sz{0}, roi_w{0};
        };

        auto slew_slave = std::make_shared<MockAeSource>();
        cam::application::ThreeASyncController slew_ctrl(slew_slave);
        slew_ctrl.SetMaxSlewEvPerStep(0.20f);

        cam::domain::SyncedDualFrame p1{};
        p1.wide.valid = p1.tele.valid = true;
        p1.wide.meta.exposure_ns = 4000000ULL;
        p1.wide.meta.analog_gain = 2.0f;
        p1.wide.meta.isp_digital_gain = 1.0f;
        p1.tele.meta = p1.wide.meta;

        cam::application::ThreeASyncDecision sd1{};
        REQUIRE(CAM_SUCCEEDED(slew_ctrl.ComputeMasterDecision(p1, sd1)));
        REQUIRE(CAM_SUCCEEDED(slew_ctrl.ApplySlaveControl(sd1)));
        const double init_et = static_cast<double>(slew_slave->last_3a.exposure_ns) *
                               static_cast<double>(slew_slave->last_3a.analog_gain);

        // Sudden 4x Master exposure jump after 60ms -> must be slew-clamped to <= ~1.16x!
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        p1.wide.meta.exposure_ns = 16000000ULL;
        p1.wide.meta.analog_gain = 4.0f;
        cam::application::ThreeASyncDecision sd2{};
        REQUIRE(CAM_SUCCEEDED(slew_ctrl.ComputeMasterDecision(p1, sd2)));
        REQUIRE(sd2.should_apply_hw);
        REQUIRE(slew_ctrl.GetStats().slew_clamped);
        REQUIRE(CAM_SUCCEEDED(slew_ctrl.ApplySlaveControl(sd2)));
        const double next_et = static_cast<double>(slew_slave->last_3a.exposure_ns) *
                               static_cast<double>(slew_slave->last_3a.analog_gain) *
                               static_cast<double>(slew_slave->last_3a.isp_digital_gain);
        REQUIRE(next_et < init_et * 1.25);

        // Verify Tap-to-AE port routing through DualCameraService (3A Sync ON + OFF + cam=wide/tele)
        auto tap_wide = std::make_shared<MockAeSource>();
        auto tap_tele = std::make_shared<MockAeSource>();
        auto tap_cfg = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            "/home/aa/Camera/config/cam_override_settings.txt");
        cam::application::DualCameraService tap_svc(
            tap_wide, tap_tele, tap_cfg, std::make_shared<MockKmdControl>(),
            std::make_shared<MockComposer>());
        // 3A Sync ON + click on WIDE -> meters Wide Master only (Tele follows via 3A Sync)
        REQUIRE(CAM_SUCCEEDED(tap_svc.SetAeRegion(0.25f, 0.75f, 0.18f, 2.0f, 0)));
        REQUIRE(tap_wide->roi_set);
        REQUIRE(!tap_tele->roi_set);
        REQUIRE(std::fabs(tap_wide->roi_x - 0.25f) < 0.001f);
        REQUIRE(tap_svc.GetSceneState().ae_region.active);
        // 3A Sync ON + click on TELE (0.80, 0.50) -> inverse-maps onto Wide Master (~0.68, 0.50)!
        REQUIRE(CAM_SUCCEEDED(tap_svc.SetAeRegion(0.80f, 0.50f, 0.20f, 1.0f, 1)));
        REQUIRE(tap_wide->roi_set);
        REQUIRE(tap_wide->roi_x > 0.55f && tap_wide->roi_x < 0.75f);
        REQUIRE(CAM_SUCCEEDED(tap_svc.ResetAeRegion()));
        REQUIRE(!tap_wide->roi_set);
        REQUIRE(!tap_svc.GetSceneState().ae_region.active);
        // 3A Sync OFF + click on WIDE -> NEVER touches Tele! Click on TELE -> NEVER touches Wide!
        REQUIRE(CAM_SUCCEEDED(tap_svc.SetThreeASyncMode(cam::domain::ThreeASyncMode::OFF)));
        REQUIRE(CAM_SUCCEEDED(tap_svc.SetAeRegion(0.20f, 0.30f, 0.20f, 1.0f, 0)));
        REQUIRE(tap_wide->roi_set);
        REQUIRE(!tap_tele->roi_set);
        REQUIRE(CAM_SUCCEEDED(tap_svc.ResetAeRegion()));
        REQUIRE(CAM_SUCCEEDED(tap_svc.SetAeRegion(0.70f, 0.60f, 0.20f, 1.0f, 1)));
        REQUIRE(!tap_wide->roi_set);
        REQUIRE(tap_tele->roi_set);
        REQUIRE(std::fabs(tap_tele->roi_x - 0.70f) < 0.001f);
        REQUIRE(CAM_SUCCEEDED(tap_svc.ResetAeRegion()));

        // Verify A_w2t aligned-overlap YUV sampling eliminates Wide vs Tele FOV-content bias:
        // Wide has bright ceiling (Y=220) in top 30% & mid scene (Y=100) in center;
        // Tele zooms 2x onto the center (Y=115, i.e. +15 brighter on the same physical object!).
        // Without alignment, Wide's unaligned 70% mean (~135) > Tele (115), wrongly reporting y_delta < 0!
        // With A_w2t alignment, ComputeMasterDecision MUST measure true matched-object y_delta = +15!
        cam::domain::SyncedDualFrame ov_pair{};
        ov_pair.wide = make_nv12_frame(320, 180, 100, 128, 128);
        for (int y = 0; y < 60; ++y) {
            std::memset(ov_pair.wide.data.data() + static_cast<size_t>(y) * 320U, 220, 320U);
        }
        ov_pair.tele = make_nv12_frame(320, 180, 115, 128, 128);
        ov_pair.wide.meta.exposure_ns = ov_pair.tele.meta.exposure_ns = 10000000ULL;
        ov_pair.wide.meta.analog_gain = ov_pair.tele.meta.analog_gain = 4.0f;
        ov_pair.wide.meta.isp_digital_gain = ov_pair.tele.meta.isp_digital_gain = 1.0f;

        cam::domain::SpatialAlignment al_2x{};
        al_2x.valid = true;
        al_2x.scale = 2.0f;
        // Maps Wide center [80..240, 45..135] -> Tele [0..320, 0..180]
        al_2x.affine_w2t[0] = 2.0f; al_2x.affine_w2t[1] = 0.0f; al_2x.affine_w2t[2] = -160.0f;
        al_2x.affine_w2t[3] = 0.0f; al_2x.affine_w2t[4] = 2.0f; al_2x.affine_w2t[5] = -90.0f;

        cam::application::ThreeASyncController ov_ctrl(slew_slave);
        cam::application::ThreeASyncDecision ov_dec{};
        REQUIRE(CAM_SUCCEEDED(ov_ctrl.ComputeMasterDecision(ov_pair, ov_dec, &al_2x)));
        REQUIRE(ov_dec.y_delta > 12.0f && ov_dec.y_delta < 18.0f);  // Exact +15 matched-object delta!
    }

    // 11. Sub-Plan B: Sparse Glare ROI Clustering (Top-K <= 4, area <= 20%) & ROI-Only Dichromatic Removal
    {
        cam::application::SceneAnalyzer sa;
        sa.SetConfirmStreak(1);
        sa.SetCooldownMs(0);
        sa.SetGlareMode(cam::domain::GlareMode::AUTO);

        auto make_nv12 = [](int w, int h, uint8_t yv) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = w;
            fb.height = h;
            fb.stride = w;
            fb.uv_stride = w;
            fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
            std::memset(fb.data.data(), yv, static_cast<size_t>(w) * static_cast<size_t>(h));
            std::memset(fb.data.data() + static_cast<size_t>(w) * static_cast<size_t>(h), 128,
                        static_cast<size_t>(w) * static_cast<size_t>(h) / 2U);
            return fb;
        };

        // Plain frame -> zero-overhead CAM_RESULT_SCENE_NOT_MATCHED skip
        auto plain = make_nv12(640, 360, 110);
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(plain, nullptr, true)));
        std::vector<cam::domain::GlareRoi> rois;
        REQUIRE(sa.GetActiveGlareRois(rois) == CAM_RESULT_SCENE_NOT_MATCHED);
        REQUIRE(rois.empty());

        // Frame with 2 distinct specular glare spots + 1 tiny noise dot
        auto glare_frame = make_nv12(640, 360, 80);
        auto draw_spot = [&](int x0, int y0, int rw, int rh, uint8_t yval) {
            for (int y = y0; y < y0 + rh; ++y) {
                std::memset(glare_frame.data.data() + y * 640 + x0, yval, static_cast<size_t>(rw));
            }
        };
        draw_spot(120, 80, 40, 32, 248);   // Spot 1
        draw_spot(420, 180, 48, 36, 250);  // Spot 2
        draw_spot(300, 300, 4, 4, 250);    // Tiny noise (must be filtered out)

        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(glare_frame, nullptr, true)));
        REQUIRE(CAM_SUCCEEDED(sa.GetActiveGlareRois(rois)));
        REQUIRE(rois.size() == 2U);
        REQUIRE(sa.GetState().total_glare_area_ratio <= 0.20f);

        // Verify ROI-only Dichromatic removal lowers specular core brightness while preserving outside pixels
        cv::Mat test_bgr(360, 640, CV_8UC3, cv::Scalar(150, 90, 50));  // Distinct blue-teal diffuse surface
        cv::rectangle(test_bgr, cv::Rect(120, 80, 40, 32), cv::Scalar(252, 252, 252), cv::FILLED);
        cv::rectangle(test_bgr, cv::Rect(420, 180, 48, 36), cv::Scalar(254, 254, 254), cv::FILLED);
        const cv::Vec3b outside_before = test_bgr.at<cv::Vec3b>(340, 20);
        const cv::Vec3b core_before = test_bgr.at<cv::Vec3b>(96, 140);

        const auto t0 = std::chrono::steady_clock::now();
        REQUIRE(CAM_SUCCEEDED(cam::application::SpecularGlareRemover::ProcessPreviewBgr(
            test_bgr.data, test_bgr.cols, test_bgr.rows, static_cast<int>(test_bgr.step), rois, false)));
        const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - t0).count();
        REQUIRE(dt_us < 10000);  // Plenty of margin in CI/unit test; live target < 2ms

        const cv::Vec3b outside_after = test_bgr.at<cv::Vec3b>(340, 20);
        const cv::Vec3b core_after = test_bgr.at<cv::Vec3b>(96, 140);
        // Outside ROI pixel is strictly untouched (zero full-frame mutation)
        REQUIRE(outside_after == outside_before);
        // Specular core is meaningfully attenuated AND recovers blue-dominant diffuse chroma!
        REQUIRE(core_after[1] < core_before[1] - 40);
        REQUIRE(core_after[0] > core_after[2] + 15);

        // High-quality Photo path (Dichromatic + Telea inpaint) on clipped specular core
        cv::Mat photo_bgr(720, 1280, CV_8UC3, cv::Scalar(150, 90, 50));
        cv::rectangle(photo_bgr, cv::Rect(240, 160, 80, 64), cv::Scalar(255, 255, 255), cv::FILLED);
        REQUIRE(CAM_SUCCEEDED(cam::application::SpecularGlareRemover::ProcessPhotoBgr(photo_bgr, rois)));
        const cv::Vec3b photo_core = photo_bgr.at<cv::Vec3b>(192, 280);
        REQUIRE(photo_core[1] < 190);
        REQUIRE(photo_core[0] > photo_core[2] + 20);

        // Empty ROI list returns CAM_RESULT_SCENE_NOT_MATCHED
        std::vector<cam::domain::GlareRoi> empty_rois;
        REQUIRE(cam::application::SpecularGlareRemover::ProcessPreviewBgr(
                    test_bgr.data, test_bgr.cols, test_bgr.rows,
                    static_cast<int>(test_bgr.step), empty_rois, false) == CAM_RESULT_SCENE_NOT_MATCHED);

        // Regression test: bright matte white wall (Y=232) next to dark monitor (Y=30) after Tap-to-AE
        // must NOT trigger false-positive glare ROIs!
        auto wall_fb = make_nv12(640, 360, 232);
        for (int y = 90; y < 290; ++y) {
            std::memset(wall_fb.data.data() + y * 640 + 180, 30, 140);  // Black monitor occluder
        }
        cam::application::SceneAnalyzer sa_wall;
        sa_wall.SetConfirmStreak(2);
        sa_wall.SetCooldownMs(0);
        sa_wall.SetGlareMode(cam::domain::GlareMode::AUTO);
        for (int i = 0; i < 3; ++i) {
            REQUIRE(CAM_SUCCEEDED(sa_wall.Evaluate(wall_fb, nullptr, true)));
        }
        std::vector<cam::domain::GlareRoi> wall_rois;
        REQUIRE(sa_wall.GetActiveGlareRois(wall_rois) == CAM_RESULT_SCENE_NOT_MATCHED);
        REQUIRE(wall_rois.empty());

        // Regression test: temporal ROI tracker holds confirmed glare ROI across 1 transient miss (zero flicker!)
        for (int i = 0; i < 3; ++i) {
            REQUIRE(CAM_SUCCEEDED(sa_wall.Evaluate(glare_frame, nullptr, true)));
        }
        REQUIRE(CAM_SUCCEEDED(sa_wall.GetActiveGlareRois(wall_rois)));
        REQUIRE(wall_rois.size() == 2U);
        // 1 missed frame must NOT drop the tracked ROIs
        REQUIRE(CAM_SUCCEEDED(sa_wall.Evaluate(plain, nullptr, true)));
        REQUIRE(CAM_SUCCEEDED(sa_wall.GetActiveGlareRois(wall_rois)));
        REQUIRE(wall_rois.size() == 2U);
    }

    // 12. Sub-Plan C: ZSL Best-Frame Selector (Laplacian sharpness + sync delta) & AEB 3-Frame Mertens HDR
    {
        auto make_textured_nv12 = [](int w, int h, bool sharp, uint8_t base_y) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = w;
            fb.height = h;
            fb.stride = w;
            fb.uv_stride = w;
            fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
            uint8_t* yp = fb.data.data();
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    if (sharp) {
                        const bool checker = (((x / 8) + (y / 8)) % 2) == 0;
                        yp[y * w + x] = static_cast<uint8_t>(std::min(255, std::max(0, static_cast<int>(base_y) + (checker ? 45 : -45))));
                    } else {
                        yp[y * w + x] = base_y;  // Blurry/flat
                    }
                }
            }
            std::memset(yp + static_cast<size_t>(w) * static_cast<size_t>(h), 128,
                        static_cast<size_t>(w) * static_cast<size_t>(h) / 2U);
            return fb;
        };

        auto f_blur = std::make_shared<cam::domain::SyncedDualFrame>();
        f_blur->wide = make_textured_nv12(320, 180, false, 120);
        f_blur->wide.seq = 10;
        f_blur->phase_delta_us = 200;

        auto f_sharp_bad_sync = std::make_shared<cam::domain::SyncedDualFrame>();
        f_sharp_bad_sync->wide = make_textured_nv12(320, 180, true, 120);
        f_sharp_bad_sync->wide.seq = 11;
        f_sharp_bad_sync->phase_delta_us = 20000;

        auto f_sharp_good_sync = std::make_shared<cam::domain::SyncedDualFrame>();
        f_sharp_good_sync->wide = make_textured_nv12(320, 180, true, 120);
        f_sharp_good_sync->wide.seq = 12;
        f_sharp_good_sync->phase_delta_us = 150;

        std::shared_ptr<cam::domain::SyncedDualFrame> best;
        double sharp_score = 0.0;
        REQUIRE(CAM_SUCCEEDED(cam::application::PhotoCaptureService::SelectBestZslFrame(
            {f_blur, f_sharp_bad_sync, f_sharp_good_sync}, best, &sharp_score)));
        REQUIRE(best != nullptr);
        REQUIRE(best->wide.seq == 12U);
        REQUIRE(sharp_score > 100.0);

        // Mock StillStream AEB source for testing AUTO->HDR & degraded ZSL fallback
        class MockAebSource final : public cam::ports::ICameraSource {
        public:
            explicit MockAebSource(int frames_to_return) : frames_to_return_(frames_to_return) {}
            CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
            CamResult Close() override { return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return true; }
            bool SupportsStillStream() const override { return true; }
            CamResult CaptureAebBurst(const std::vector<float>& evs,
                                      std::vector<cam::domain::FrameBuffer>& out,
                                      uint32_t) override {
                out.clear();
                const int n = std::min(static_cast<int>(evs.size()), frames_to_return_);
                for (int i = 0; i < n; ++i) {
                    const uint8_t yv = static_cast<uint8_t>(std::min(240, std::max(25, static_cast<int>(120.0 * std::exp2(evs[i] * 0.4)))));
                    cam::domain::FrameBuffer fb{};
                    fb.valid = true;
                    fb.format = cam::domain::PixelFormat::NV12;
                    fb.width = 320;
                    fb.height = 180;
                    fb.stride = 320;
                    fb.uv_stride = 320;
                    fb.data.resize(320U * 180U * 3U / 2U);
                    std::memset(fb.data.data(), yv, 320U * 180U);
                    std::memset(fb.data.data() + 320U * 180U, 128, 320U * 90U);
                    out.push_back(std::move(fb));
                }
                return (n == static_cast<int>(evs.size())) ? CAM_RESULT_SUCCESS : CAM_RESULT_E_DEGRADED;
            }
            int frames_to_return_;
        };

        cam::application::PhotoCaptureService photo_svc("/tmp/cam_test_photo");
        REQUIRE(CAM_SUCCEEDED(photo_svc.Start()));
        photo_svc.PushZslFrame(f_sharp_good_sync);

        // 12a. AUTO + NORMAL -> ZSL capture
        auto aeb_ok = std::make_shared<MockAebSource>(3);
        cam::domain::PhotoCaptureStatus pst{};
        REQUIRE(CAM_SUCCEEDED(photo_svc.TriggerCapture(
            cam::domain::PhotoMode::AUTO, false, cam::domain::SceneDecision::NORMAL,
            {}, aeb_ok, nullptr, true, pst)));
        REQUIRE(pst.executed_mode == "ZSL");
        REQUIRE(pst.selected_seq == 12U);
        REQUIRE(!pst.jpeg_path.empty());

        // 12b. AUTO + HIGHLIGHT_HDR -> 3-frame AEB Mertens HDR
        bool gate_called = false;
        REQUIRE(CAM_SUCCEEDED(photo_svc.TriggerCapture(
            cam::domain::PhotoMode::AUTO, true, cam::domain::SceneDecision::HIGHLIGHT_HDR,
            {}, aeb_ok, [&](bool active) { if (active) gate_called = true; }, true, pst)));
        REQUIRE(gate_called);
        REQUIRE(pst.executed_mode == "HDR_AEB");
        REQUIRE(pst.aeb_frames_used == 3);
        REQUIRE(!pst.nv12_path.empty());

        // 12c. Partial AEB (2/3 frames) -> seamlessly supplemented by ZSL preview ring (DEGRADED)
        auto aeb_partial = std::make_shared<MockAebSource>(2);
        CamResult pr = photo_svc.TriggerCapture(
            cam::domain::PhotoMode::HDR, false, cam::domain::SceneDecision::HIGHLIGHT_HDR,
            {}, aeb_partial, nullptr, true, pst);
        REQUIRE(CAM_IS_DEGRADED(pr));
        REQUIRE(pst.executed_mode == "HDR_AEB_DEGRADED");
        REQUIRE(pst.aeb_frames_used == 3);
        REQUIRE(CAM_SUCCEEDED(photo_svc.Stop()));
    }

    // 13. Sub-Plan D: SAT Anti-Ghosting Fusion (parallax suppression) & S-Curve Smooth Zoom
    {
        cam::application::ZoomSatController sat_d;
        REQUIRE(CAM_SUCCEEDED(sat_d.SetSmoothDurationMs(120)));
        REQUIRE(CAM_SUCCEEDED(sat_d.SetZoomRatio(1.0f)));
        std::this_thread::sleep_for(std::chrono::milliseconds(130));
        REQUIRE(std::fabs(sat_d.GetZoomRatio() - 1.0f) < 0.01f);

        REQUIRE(CAM_SUCCEEDED(sat_d.SetZoomRatio(3.0f)));
        std::this_thread::sleep_for(std::chrono::milliseconds(55));
        const float z_mid = sat_d.GetZoomRatio();
        REQUIRE(z_mid > 1.15f && z_mid < 2.85f);  // Smoothly interpolating along S-Curve
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        REQUIRE(std::fabs(sat_d.GetZoomRatio() - 3.0f) < 0.02f);  // Converged cleanly

        // Anti-ghosting fusion test: identical background + parallax-mismatched foreground box
        cv::Mat w_view(180, 320, CV_8UC3, cv::Scalar(100, 100, 100));
        cv::Mat t_view(180, 320, CV_8UC3, cv::Scalar(100, 100, 100));
        // Shifted foreground object -> wide has bright red box on left, tele has dark blue at same spot
        cv::rectangle(w_view, cv::Rect(110, 50, 90, 80), cv::Scalar(20, 20, 235), cv::FILLED);
        cv::rectangle(t_view, cv::Rect(110, 50, 90, 80), cv::Scalar(230, 40, 20), cv::FILLED);

        cv::Mat blended;
        float ghost_ratio = 0.0f;
        // Dominant lens = TELE (global_alpha = 0.65) -> mismatched box snaps strongly toward Tele (blue)!
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::BlendTransitionAntiGhost(
            w_view, t_view, cv::Mat(), 0.65f, blended, &ghost_ratio)));
        REQUIRE(ghost_ratio > 0.05f);
        const cv::Vec3b px_tele_dom = blended.at<cv::Vec3b>(90, 155);
        REQUIRE(px_tele_dom[0] > 180 && px_tele_dom[2] < 70);  // Snapped cleanly to Tele, not muddy 50/50 purple!

        // Dominant lens = WIDE (global_alpha = 0.35) -> mismatched box snaps strongly toward Wide (red)!
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::BlendTransitionAntiGhost(
            w_view, t_view, cv::Mat(), 0.35f, blended, &ghost_ratio)));
        const cv::Vec3b px_wide_dom = blended.at<cv::Vec3b>(90, 155);
        REQUIRE(px_wide_dom[2] > 180 && px_wide_dom[0] < 70);  // Snapped cleanly to Wide!

        // 13b. Tele valid mask boundary zero-bleed regression (eliminates bottom-right warp wedge)
        cv::Mat tele_mask(180 / 4, 320 / 4, CV_8UC1, cv::Scalar(255));
        cv::rectangle(tele_mask, cv::Rect(60, 30, 20, 15), cv::Scalar(0), cv::FILLED);
        cv::Mat w_clean(180, 320, CV_8UC3, cv::Scalar(180, 180, 180));
        cv::Mat t_black_corner(180, 320, CV_8UC3, cv::Scalar(180, 180, 180));
        cv::rectangle(t_black_corner, cv::Rect(240, 120, 80, 60), cv::Scalar(0, 0, 0), cv::FILLED);
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::BlendTransitionAntiGhost(
            w_clean, t_black_corner, tele_mask, 0.80f, blended, &ghost_ratio)));
        // Inside invalid Tele region (bottom-right), output MUST stay pure Wide (180), zero black bleed!
        const cv::Vec3b px_corner = blended.at<cv::Vec3b>(160, 290);
        REQUIRE(px_corner[0] == 180 && px_corner[1] == 180 && px_corner[2] == 180);
    }

    // 14. DRQ Parallel 6-Node DAG Fence Ordering & Zero IPC Stall on StreamDispatch
    {
        cam::core::DeferredRequestQueue drq("TestDAG_DRQ", 4);
        REQUIRE(CAM_SUCCEEDED(drq.Start()));

        auto f_sync = std::make_shared<cam::core::CamFence>(77, "SyncFrame_Fence");
        auto f_master = std::make_shared<cam::core::CamFence>(77, "Master3A_Fence");
        auto f_scene = std::make_shared<cam::core::CamFence>(77, "SceneAnalysis_Fence");
        auto f_dispatch = std::make_shared<cam::core::CamFence>(77, "StreamDispatch_Fence");
        auto f_slave = std::make_shared<cam::core::CamFence>(77, "Slave3A_Fence");
        auto f_zoom = std::make_shared<cam::core::CamFence>(77, "ZoomAlign_Fence");
        auto f_done = std::make_shared<cam::core::CamFence>(77, "HAL3_ResultDone_Fence");

        std::atomic<bool> scene_done{false};
        std::atomic<bool> dispatch_saw_scene{false};
        std::atomic<bool> dispatch_finished_before_slow_ipc{false};
        std::atomic<bool> slave_ipc_done{false};
        std::atomic<bool> zoom_done{false};
        cam::core::Hal3RequestProfile prof{};
        prof.request_id = 77;
        prof.submit_ts_us = cam::core::DeferredRequestQueue::SteadyNowUs();
        std::mutex pmtx;
        auto rec = [&](const cam::core::DrqNodeProfile& p) {
            std::lock_guard<std::mutex> lk(pmtx);
            prof.nodes.push_back(p);
        };

        cam::core::DrqWorkItem n_scene{77, "SceneAnalysis", {f_sync}, f_scene, [&]() {
            scene_done.store(true, std::memory_order_release);
            return CAM_RESULT_SUCCESS;
        }, rec, false};

        cam::core::DrqWorkItem n_master{77, "3ASyncMaster", {f_sync}, f_master, [&]() {
            return CAM_RESULT_SUCCESS;
        }, rec, false};

        cam::core::DrqWorkItem n_dispatch{77, "StreamDispatch", {f_scene}, f_dispatch, [&]() {
            dispatch_saw_scene.store(scene_done.load(std::memory_order_acquire));
            dispatch_finished_before_slow_ipc.store(!slave_ipc_done.load(std::memory_order_acquire));
            return CAM_RESULT_SUCCESS;
        }, rec, true};

        cam::core::DrqWorkItem n_slave{77, "3ASyncSlave", {f_master, f_scene}, f_slave, [&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(12));  // Simulated Argus HW IPC
            slave_ipc_done.store(true, std::memory_order_release);
            return CAM_RESULT_SUCCESS;
        }, rec, true};

        cam::core::DrqWorkItem n_zoom{77, "ZoomSatAlign", {f_sync}, f_zoom, [&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));  // Simulated ORB align
            zoom_done.store(true, std::memory_order_release);
            return CAM_RESULT_SUCCESS;
        }, rec, false};

        cam::core::DrqWorkItem n_join{77, "Hal3ResultJoin", {f_dispatch, f_slave, f_zoom}, f_done, [&]() {
            return CAM_RESULT_SUCCESS;
        }, [&](const cam::core::DrqNodeProfile& p) {
            rec(p);
            std::lock_guard<std::mutex> lk(pmtx);
            prof.Finalize(cam::core::DeferredRequestQueue::SteadyNowUs());
            drq.RecordHal3Profile(prof, 60);
        }, true};

        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(n_scene))));
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(n_master))));
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(n_dispatch))));
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(n_slave))));
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(n_zoom))));
        REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(n_join))));

        REQUIRE(CAM_SUCCEEDED(f_sync->Signal(CAM_RESULT_SUCCESS)));
        REQUIRE(CAM_SUCCEEDED(f_done->Wait(500)));

        REQUIRE(dispatch_saw_scene.load());
        REQUIRE(dispatch_finished_before_slow_ipc.load());
        REQUIRE(slave_ipc_done.load());
        REQUIRE(zoom_done.load());

        const auto snap = drq.GetSnapshotStats();
        REQUIRE(snap.last_hal3_kpi_line.find("req=#77") != std::string::npos);
        REQUIRE(CAM_SUCCEEDED(drq.Stop()));
    }

    // 15. SceneAnalyzer SetEnabled(false) & ResetGlareTracks state cleanup + SnapshotFrameOverlay
    {
        cam::application::SceneAnalyzer sa;
        sa.SetEnabled(true);
        sa.SetConfirmStreak(1);
        sa.SetCooldownMs(0);
        sa.SetGlareMode(cam::domain::GlareMode::FORCE);
        sa.SetGlareOverlay(true);

        // Synthetic NV12 frame with a compact bright neutral specular spot at center
        cam::domain::FrameBuffer fb{};
        fb.valid = true;
        fb.format = cam::domain::PixelFormat::NV12;
        fb.width = 320;
        fb.height = 180;
        fb.stride = 320;
        fb.uv_stride = 320;
        fb.data.resize(320U * 180U * 3U / 2U);
        std::memset(fb.data.data(), 80, 320U * 180U);
        std::memset(fb.data.data() + 320U * 180U, 128, 320U * 90U);
        for (int y = 78; y < 102; ++y) {
            for (int x = 148; x < 172; ++x) {
                fb.data[static_cast<size_t>(y) * 320U + static_cast<size_t>(x)] = 250;
            }
        }
        cam::application::SceneEvalAction act{};
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(fb, &act, true)));
        std::vector<cam::domain::GlareRoi> rois;
        std::vector<cam::domain::GlareRoi> lights;
        bool ov = false;
        cam::domain::SceneDecision dec = cam::domain::SceneDecision::NORMAL;
        sa.SnapshotFrameOverlay(rois, lights, ov, dec);
        REQUIRE(!rois.empty());
        REQUIRE(ov);

        // ResetGlareTracks must clear active ROIs immediately (e.g., on Wide<->Tele switch)
        sa.ResetGlareTracks();
        sa.SnapshotFrameOverlay(rois, lights, ov, dec);
        REQUIRE(rois.empty());

        // Re-populate then disable -> must clear ROIs, decision, and EV offset
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(fb, &act, true)));
        sa.SnapshotFrameOverlay(rois, lights, ov, dec);
        REQUIRE(!rois.empty());
        sa.SetEnabled(false);
        sa.SnapshotFrameOverlay(rois, lights, ov, dec);
        REQUIRE(rois.empty());
        REQUIRE(dec == cam::domain::SceneDecision::NORMAL);
        REQUIRE(sa.GetState().glare_rois.empty());
    }

    // 16. Position-Independent Light-Source Rejection (Ceiling + Desk Lamp + Outdoor) & Yang/Shen Fidelity
    {
        auto make_nv12_env = [](int w, int h, uint8_t yv, uint8_t cb, uint8_t cr,
                                uint64_t exp_ns, float gain) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = w;
            fb.height = h;
            fb.stride = w;
            fb.uv_stride = w;
            fb.meta.exposure_ns = exp_ns;
            fb.meta.analog_gain = gain;
            fb.meta.isp_digital_gain = 1.0f;
            fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
            std::memset(fb.data.data(), yv, static_cast<size_t>(w) * static_cast<size_t>(h));
            uint8_t* uv = fb.data.data() + static_cast<size_t>(w) * static_cast<size_t>(h);
            for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h) / 2U; i += 2) {
                uv[i] = cb;
                uv[i + 1] = cr;
            }
            return fb;
        };

        cam::application::SceneAnalyzer sa;
        sa.SetConfirmStreak(1);
        sa.SetCooldownMs(0);
        sa.SetGlareMode(cam::domain::GlareMode::AUTO);

        // 16a. Indoor ceiling light on bright neutral ceiling (Y=148, exp=10ms, gain=10x -> EV100 ~ 5.6)
        auto ceiling_fb = make_nv12_env(640, 360, 148, 128, 128, 10000000ULL, 10.0f);
        for (int y = 30; y < 74; ++y) {
            for (int x = 260; x < 340; ++x) {
                ceiling_fb.data[static_cast<size_t>(y) * 640U + static_cast<size_t>(x)] = 244;
            }
        }
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(ceiling_fb, nullptr, true)));
        const auto st_ceil = sa.GetState();
        REQUIRE(st_ceil.metrics.environment == cam::domain::EnvironmentType::INDOOR);
        REQUIRE(st_ceil.metrics.ev100 > 3.5f && st_ceil.metrics.ev100 < 8.0f);
        REQUIRE(st_ceil.metrics.rejected_light_sources >= 1U);
        REQUIRE(st_ceil.glare_rois.empty());
        REQUIRE(st_ceil.decision != cam::domain::SceneDecision::SPECULAR_GLARE);

        // 16b. Indoor desk lamp at BOTTOM-LEFT with radial optical bloom halo (position-independent!)
        auto desk_lamp_fb = make_nv12_env(640, 360, 75, 128, 128, 10000000ULL, 8.0f);
        const int cx = 140, cy = 270;
        for (int y = cy - 44; y <= cy + 44; ++y) {
            for (int x = cx - 44; x <= cx + 44; ++x) {
                const float d = std::hypot(static_cast<float>(x - cx), static_cast<float>(y - cy));
                uint8_t v = 75;
                if (d <= 18.0f) {
                    v = 248;  // Flat bright lamp diffuser core
                } else if (d <= 36.0f) {
                    // Radial optical bloom halo decaying smoothly outward
                    const float t = (d - 18.0f) / 18.0f;
                    v = static_cast<uint8_t>(165.0f * (1.0f - t) + 78.0f * t);
                }
                desk_lamp_fb.data[static_cast<size_t>(y) * 640U + static_cast<size_t>(x)] = v;
            }
        }
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(desk_lamp_fb, nullptr, true)));
        const auto st_lamp = sa.GetState();
        REQUIRE(st_lamp.metrics.rejected_light_sources >= 1U);
        REQUIRE(st_lamp.glare_rois.empty());
        REQUIRE(!st_lamp.light_rois.empty());

        // 16c. Outdoor bright scene (exp=0.5ms, gain=1.0x -> EV100 >= 12.5) + sun disc rejected
        auto outdoor_fb = make_nv12_env(640, 360, 138, 128, 128, 500000ULL, 1.0f);
        for (int y = 40; y < 80; ++y) {
            for (int x = 440; x < 490; ++x) {
                outdoor_fb.data[static_cast<size_t>(y) * 640U + static_cast<size_t>(x)] = 252;
            }
        }
        REQUIRE(CAM_SUCCEEDED(sa.Evaluate(outdoor_fb, nullptr, true)));
        const auto st_out = sa.GetState();
        REQUIRE(st_out.metrics.environment == cam::domain::EnvironmentType::OUTDOOR);
        REQUIRE(st_out.metrics.ev100 >= 11.0f);
        REQUIRE(st_out.metrics.rejected_light_sources >= 1U);
        REQUIRE(st_out.glare_rois.empty());

        // 16d. Yang/Shen exact diffuse color recovery on unclipped colored specular + DIRECT_LIGHT zero mutation
        cv::Mat ys_bgr(240, 320, CV_8UC3, cv::Scalar(150, 90, 50));  // Rich blue-teal diffuse object
        // Add pure white specular beta=+75 -> (225, 165, 125) inside ROI
        cv::rectangle(ys_bgr, cv::Rect(120, 80, 60, 50), cv::Scalar(225, 165, 125), cv::FILLED);
        cam::domain::GlareRoi spec_roi{};
        spec_roi.norm_x = 120.0f / 320.0f;
        spec_roi.norm_y = 80.0f / 240.0f;
        spec_roi.norm_w = 60.0f / 320.0f;
        spec_roi.norm_h = 50.0f / 240.0f;
        spec_roi.kind = cam::domain::HighlightKind::SURFACE_SPECULAR;
        spec_roi.confidence = 0.8f;

        // Also test DIRECT_LIGHT protection: pixels inside a DIRECT_LIGHT ROI must stay 100% untouched!
        cv::Mat lamp_bgr(240, 320, CV_8UC3, cv::Scalar(150, 150, 150));
        cv::rectangle(lamp_bgr, cv::Rect(120, 80, 60, 50), cv::Scalar(252, 252, 252), cv::FILLED);
        cam::domain::GlareRoi light_roi = spec_roi;
        light_roi.kind = cam::domain::HighlightKind::DIRECT_LIGHT;

        REQUIRE(CAM_SUCCEEDED(cam::application::SpecularGlareRemover::ProcessPreviewBgr(
            ys_bgr.data, ys_bgr.cols, ys_bgr.rows, static_cast<int>(ys_bgr.step), {spec_roi}, false)));
        const cv::Vec3b recovered = ys_bgr.at<cv::Vec3b>(105, 150);
        // Must stay vivid blue-teal (B >> R) and strongly attenuate white specular
        REQUIRE(recovered[0] > recovered[2] + 60);
        REQUIRE(recovered[2] < 115);

        (void)cam::application::SpecularGlareRemover::ProcessPreviewBgr(
            lamp_bgr.data, lamp_bgr.cols, lamp_bgr.rows, static_cast<int>(lamp_bgr.step),
            {light_roi}, false);
        const cv::Vec3b lamp_px = lamp_bgr.at<cv::Vec3b>(105, 150);
        REQUIRE(lamp_px[0] == 252 && lamp_px[1] == 252 && lamp_px[2] == 252);

        // 16e. Tap-to-AE regression (overexposed dark-desk tap: meanY~160, p98=235 bright white wall gaps)
        //      Ordinary white wall (Y=235) between dark monitor/desk must NOT trigger false glare ROIs!
        cam::application::SceneAnalyzer sa_tap;
        sa_tap.SetConfirmStreak(1);
        sa_tap.SetCooldownMs(0);
        sa_tap.SetGlareMode(cam::domain::GlareMode::AUTO);
        auto tap_bright_wall = make_nv12_env(640, 360, 235, 128, 128, 12000000ULL, 10.0f);
        // Dark desk in bottom half + black monitor in middle so meanY ~ 155 while wall p98 = 235
        for (int y = 180; y < 360; ++y) {
            std::memset(tap_bright_wall.data.data() + static_cast<size_t>(y) * 640U, 85, 640U);
        }
        for (int y = 60; y < 180; ++y) {
            std::memset(tap_bright_wall.data.data() + static_cast<size_t>(y) * 640U + 220U, 30, 80U);
            std::memset(tap_bright_wall.data.data() + static_cast<size_t>(y) * 640U + 350U, 35, 60U);
        }
        REQUIRE(CAM_SUCCEEDED(sa_tap.Evaluate(tap_bright_wall, nullptr, true)));
        REQUIRE(CAM_SUCCEEDED(sa_tap.Evaluate(tap_bright_wall, nullptr, true)));
        REQUIRE(sa_tap.GetState().glare_rois.empty());

        // 16f. Tap-to-AE regression (underexposed tap on bright light: meanY~80, ceiling Y=102, lamp Y=244)
        //      Ceiling lamp MUST stay classified as DIRECT_LIGHT (never flip to GLASS)!
        cam::application::SceneAnalyzer sa_dark;
        sa_dark.SetConfirmStreak(1);
        sa_dark.SetCooldownMs(0);
        sa_dark.SetGlareMode(cam::domain::GlareMode::AUTO);
        auto tap_light_fb = make_nv12_env(640, 360, 65, 128, 128, 6000000ULL, 6.0f);
        for (int y = 0; y < 120; ++y) {
            std::memset(tap_light_fb.data.data() + static_cast<size_t>(y) * 640U, 102, 640U);  // Darkened ceiling
        }
        for (int y = 30; y < 74; ++y) {
            std::memset(tap_light_fb.data.data() + static_cast<size_t>(y) * 640U + 320U, 244, 64U);  // Ceiling lamp
        }
        REQUIRE(CAM_SUCCEEDED(sa_dark.Evaluate(tap_light_fb, nullptr, true)));
        REQUIRE(CAM_SUCCEEDED(sa_dark.Evaluate(tap_light_fb, nullptr, true)));
        REQUIRE(sa_dark.GetState().metrics.rejected_light_sources >= 1U);
        REQUIRE(sa_dark.GetState().glare_rois.empty());
    }

    // 17. Native Full-Resolution Dual Snapshot Composer (no preview downscale, no HUD bar)
    {
        cam::adapters::outbound::OpenCvFrameComposer composer(72);
        auto make_nat_nv12 = [](int w, int h, uint8_t yv) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = w;
            fb.height = h;
            fb.stride = w;
            fb.uv_stride = w;
            fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
            std::memset(fb.data.data(), yv, static_cast<size_t>(w) * static_cast<size_t>(h));
            std::memset(fb.data.data() + static_cast<size_t>(w) * static_cast<size_t>(h), 128,
                        static_cast<size_t>(w) * static_cast<size_t>(h) / 2U);
            return fb;
        };
        auto w_nat = make_nat_nv12(1280, 720, 180);
        auto t_nat = make_nat_nv12(1280, 720, 140);
        std::vector<uint8_t> nat_jpg;
        REQUIRE(CAM_SUCCEEDED(composer.ComposeNativeDualJpeg(w_nat, t_nat, 95, nat_jpg)));
        cv::Mat dec = cv::imdecode(nat_jpg, cv::IMREAD_COLOR);
        REQUIRE(!dec.empty());
        REQUIRE(dec.cols == 2560 && dec.rows == 720);
        // Verify NO dark HUD bar overwrote top rows (row 5 must preserve true native pixel Y~180 / Y~140)
        const cv::Vec3b top_w = dec.at<cv::Vec3b>(5, 100);
        const cv::Vec3b top_t = dec.at<cv::Vec3b>(5, 1280 + 100);
        REQUIRE(top_w[1] > 165 && top_w[1] < 195);
        REQUIRE(top_t[1] > 125 && top_t[1] < 155);
    }

    // 18. CAM1 Flat-Field Inverse LSC Calibration & Color Shading Removal (12mm CRA mismatch)
    {
        const std::string lut_file = "/tmp/cam_test_tele_lsc_lut.txt";
        cam::application::ColorShadingCorrector lsc(lut_file);
        REQUIRE(!lsc.IsCalibrated());
        REQUIRE(!lsc.IsActive());

        // Uncalibrated corrector MUST zero-cost skip with CAM_RESULT_SCENE_NOT_MATCHED
        cv::Mat dummy_bgr(180, 320, CV_8UC3, cv::Scalar(120, 120, 120));
        REQUIRE(lsc.ApplyBgr(dummy_bgr.data, dummy_bgr.cols, dummy_bgr.rows,
                             static_cast<int>(dummy_bgr.step)) == CAM_RESULT_SCENE_NOT_MATCHED);

        // Build synthetic 1280x720 white-wall NV12 with:
        //   - Uneven room lighting gradient (left Y~165 -> right Y~115)
        //   - Severe radial pink corner LSC mismatch (+50% R/G and +18% B/G in corners)
        const int W = 1280, H = 720;
        cv::Mat synth_bgr(H, W, CV_8UC3);
        for (int y = 0; y < H; ++y) {
            const float ny = (static_cast<float>(y) / static_cast<float>(H - 1)) * 2.0f - 1.0f;
            for (int x = 0; x < W; ++x) {
                const float nx = (static_cast<float>(x) / static_cast<float>(W - 1)) * 2.0f - 1.0f;
                const float r2 = std::min(1.0f, (nx * nx + ny * ny) * 0.5f);
                const float base_g = 155.0f - 35.0f * (static_cast<float>(x) / static_cast<float>(W));
                const float r_val = std::min(240.0f, base_g * (1.0f + 0.50f * r2));
                const float b_val = std::min(240.0f, base_g * (1.0f + 0.18f * r2));
                synth_bgr.at<cv::Vec3b>(y, x) = cv::Vec3b(
                    static_cast<uint8_t>(b_val),
                    static_cast<uint8_t>(base_g),
                    static_cast<uint8_t>(r_val));
            }
        }
        cv::Mat yuv_i420;
        cv::cvtColor(synth_bgr, yuv_i420, cv::COLOR_BGR2YUV_I420);
        cam::domain::FrameBuffer raw_fb{};
        raw_fb.valid = true;
        raw_fb.format = cam::domain::PixelFormat::NV12;
        raw_fb.width = W;
        raw_fb.height = H;
        raw_fb.stride = W;
        raw_fb.uv_stride = W;
        raw_fb.data.resize(static_cast<size_t>(W) * static_cast<size_t>(H) * 3U / 2U);
        std::memcpy(raw_fb.data.data(), yuv_i420.data, static_cast<size_t>(W * H));
        const uint8_t* u_src = yuv_i420.data + W * H;
        const uint8_t* v_src = u_src + (W * H) / 4;
        uint8_t* uv_dst = raw_fb.data.data() + W * H;
        for (int i = 0; i < (W * H) / 4; ++i) {
            uv_dst[i * 2] = u_src[i];
            uv_dst[i * 2 + 1] = v_src[i];
        }

        std::string detail;
        REQUIRE(CAM_SUCCEEDED(lsc.CalibrateFromNv12Frames({raw_fb}, &detail)));
        REQUIRE(lsc.IsCalibrated());
        REQUIRE(lsc.IsActive());
        const auto st = lsc.GetStatus();
        REQUIRE(st.edge_rg_before > 1.35f);
        REQUIRE(st.min_gain_r < 0.75f);

        // Reload LUT from disk in a fresh instance to verify persistence (with neutral tone for exact ratio check)
        lsc.SetToneParams(0.0f, 1.0f);
        cam::application::ColorShadingCorrector lsc_reloaded(lut_file);
        REQUIRE(CAM_SUCCEEDED(lsc_reloaded.LoadFromFile()));
        REQUIRE(lsc_reloaded.IsActive());

        // Apply to BGR copy and verify all 4 pink corners drop from R/G~1.50 down to neutral ~1.00!
        cv::Mat corr_bgr = synth_bgr.clone();
        REQUIRE(CAM_SUCCEEDED(lsc_reloaded.ApplyBgr(
            corr_bgr.data, corr_bgr.cols, corr_bgr.rows, static_cast<int>(corr_bgr.step))));
        auto check_rg = [](const cv::Mat& im, int cx, int cy) {
            const cv::Vec3b px = im.at<cv::Vec3b>(cy, cx);
            return static_cast<float>(px[2]) / std::max(1.0f, static_cast<float>(px[1]));
        };
        REQUIRE(std::fabs(check_rg(corr_bgr, 640, 360) - 1.0f) < 0.018f);
        REQUIRE(std::fabs(check_rg(corr_bgr, 40, 40) - 1.0f) < 0.020f);
        REQUIRE(std::fabs(check_rg(corr_bgr, 1240, 40) - 1.0f) < 0.020f);
        REQUIRE(std::fabs(check_rg(corr_bgr, 40, 680) - 1.0f) < 0.020f);
        REQUIRE(std::fabs(check_rg(corr_bgr, 1240, 680) - 1.0f) < 0.020f);

        // Clipped highlight guard: clipped white corner (R=254, G=215, B=220) must NOT drop R below G!
        cv::Mat clipped_corner(H, W, CV_8UC3, cv::Scalar(220, 215, 254));
        REQUIRE(CAM_SUCCEEDED(lsc_reloaded.ApplyBgr(
            clipped_corner.data, clipped_corner.cols, clipped_corner.rows,
            static_cast<int>(clipped_corner.step))));
        const cv::Vec3b cpx = clipped_corner.at<cv::Vec3b>(10, W - 10);
        REQUIRE(cpx[2] >= 205);  // Protected neutral white (not dragged down to ~165 cyan-green!)

        // Verify ApplyNv12ToCopy also neutralizes corners to <2.5% without mutating raw_fb
        cam::domain::FrameBuffer corr_nv12{};
        REQUIRE(CAM_SUCCEEDED(lsc_reloaded.ApplyNv12ToCopy(raw_fb, corr_nv12)));
        cv::Mat nv12_mat(H * 3 / 2, W, CV_8UC1, corr_nv12.data.data());
        cv::Mat nv12_bgr;
        cv::cvtColor(nv12_mat, nv12_bgr, cv::COLOR_YUV2BGR_NV12);
        REQUIRE(std::fabs(check_rg(nv12_bgr, 1240, 40) - 1.0f) < 0.025f);
        REQUIRE(std::fabs(check_rg(nv12_bgr, 40, 680) - 1.0f) < 0.025f);

        // Verify CorrectYuvSampleFast matches ApplyNv12ToCopy (BT.601 studio-range consistency!)
        auto snap_lut = lsc_reloaded.AcquireActiveLut();
        REQUIRE(snap_lut != nullptr);
        {
            const int tx = 1240, ty = 40;
            int yv = raw_fb.YPlane()[ty * raw_fb.YStride() + tx];
            int cbv = raw_fb.UvPlane()[(ty / 2) * raw_fb.UvStride() + (tx & ~1)];
            int crv = raw_fb.UvPlane()[(ty / 2) * raw_fb.UvStride() + (tx & ~1) + 1];
            cam::application::ColorShadingCorrector::CorrectYuvSampleFast(
                *snap_lut, static_cast<float>(tx) / static_cast<float>(W - 1),
                static_cast<float>(ty) / static_cast<float>(H - 1), yv, cbv, crv);
            const int ref_y = corr_nv12.YPlane()[ty * corr_nv12.YStride() + tx];
            const int ref_cb = corr_nv12.UvPlane()[(ty / 2) * corr_nv12.UvStride() + (tx & ~1)];
            const int ref_cr = corr_nv12.UvPlane()[(ty / 2) * corr_nv12.UvStride() + (tx & ~1) + 1];
            REQUIRE(std::abs(yv - ref_y) <= 2);
            REQUIRE(std::abs(cbv - ref_cb) <= 2);
            REQUIRE(std::abs(crv - ref_cr) <= 2);
        }

        // Verify radial auto-fit from scene white wall patches
        cam::application::ColorShadingCorrector lsc_rad("/tmp/cam_test_tele_lsc_rad.txt");
        REQUIRE(CAM_SUCCEEDED(lsc_rad.CalibrateRadialFromSceneNv12({raw_fb}, &detail)));
        REQUIRE(lsc_rad.IsActive());
        REQUIRE(CAM_SUCCEEDED(lsc_rad.Reset()));

        // Verify Reset cleans LUT file & returns to inactive
        REQUIRE(CAM_SUCCEEDED(lsc_reloaded.Reset()));
        REQUIRE(!lsc_reloaded.IsActive());
    }

    // 19. Main Camera Source + 1.0x-8.0x 12mm SAT Zoom + Config Override Parsing
    {
        cam::application::ZoomSatController zc;
        REQUIRE(CAM_SUCCEEDED(zc.SetSmoothDurationMs(0)));
        zc.SetDefaultOpticalScale(7.75f);

        // AUTO_SAT: 1.0x -> WIDE, 9.0x -> TELE, 14.0x -> clamped 12.0x TELE
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(1.0f)));
        auto st = zc.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(st.main_source == cam::domain::MainCameraSource::AUTO_SAT);
        REQUIRE(st.active_camera == cam::domain::CameraId::WIDE);
        REQUIRE(std::fabs(st.handoff_zoom - 7.75f) < 0.05f);

        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(9.0f)));
        st = zc.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(st.active_camera == cam::domain::CameraId::TELE);
        REQUIRE(st.blend_alpha >= 0.99f);

        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(14.0f)));
        REQUIRE(std::fabs(zc.GetZoomRatio() - 12.0f) < 0.01f);

        // FORCE_WIDE pins active camera to WIDE even at 9.0x; FORCE_TELE pins to TELE even at 1.0x
        REQUIRE(CAM_SUCCEEDED(zc.SetMainCameraSource(cam::domain::MainCameraSource::FORCE_WIDE)));
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(9.0f)));
        st = zc.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(st.active_camera == cam::domain::CameraId::WIDE);
        REQUIRE(st.blend_alpha <= 0.001f);

        REQUIRE(CAM_SUCCEEDED(zc.SetMainCameraSource(cam::domain::MainCameraSource::FORCE_TELE)));
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(1.0f)));
        st = zc.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(st.active_camera == cam::domain::CameraId::TELE);
        REQUIRE(st.blend_alpha >= 0.999f);

        // Verify TxtConfigProvider parses satDefaultScale=7.75, teleStandaloneEvComp, ispDenoiseStrength, satPowerSave, satCooldownMs
        cam::domain::OverrideSettings parsed{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "satDefaultScale=7.75;teleStandaloneEvComp=0.50;ispDenoiseStrength=0.65;ispEdgeEnhanceStrength=0.20;satPowerSave=1;satCooldownMs=2500;",
            parsed)));
        REQUIRE(std::fabs(parsed.sat_default_scale - 7.75f) < 0.01f);
        REQUIRE(std::fabs(parsed.tele_standalone_ev_comp - 0.50f) < 0.01f);
        REQUIRE(std::fabs(parsed.isp_denoise_strength - 0.65f) < 0.01f);
        REQUIRE(std::fabs(parsed.isp_edge_enhance_strength - 0.20f) < 0.01f);
        REQUIRE(parsed.sat_power_save == true);
        REQUIRE(parsed.sat_cooldown_ms == 2500U);
    }

    // 20. Async Single<->Dual Power Transition, StandbyReady_Fence, Hysteresis/Cooldown & Single-Cam DRQ Pass-Through
    {
        // 20a. SAT hysteresis & cooldown prevent sensor open/close ping-pong
        cam::application::ZoomSatController zc;
        zc.SetDefaultOpticalScale(7.75f);
        REQUIRE(zc.IsPowerSaveEnabled());
        zc.SetCooldownMs(120);
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(1.0f)));
        REQUIRE(zc.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE) ==
                cam::domain::SensorPowerMode::SINGLE_WIDE);
        // Crossing ~4.0x pre-warm threshold upgrades immediately to DUAL_SYNC
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(4.2f)));
        REQUIRE(zc.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
        // Rapid drag to 12x DURING WARMUP_TELE must keep DUAL_SYNC (never cancel Tele warmup!)
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(12.0f)));
        REQUIRE(zc.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::WARMUP_TELE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
        // Rapid drag to 1x DURING WARMUP_WIDE must keep DUAL_SYNC (never cancel Wide warmup!)
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(1.0f)));
        REQUIRE(zc.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::WARMUP_WIDE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
        // Dropping back to 1.0x holds DUAL_SYNC during cooldown, then downgrades to SINGLE_WIDE
        REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(1.0f)));
        REQUIRE(zc.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
        std::this_thread::sleep_for(std::chrono::milliseconds(140));
        REQUIRE(zc.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                cam::domain::SensorPowerMode::SINGLE_WIDE);

        // 20b. Async RequestPowerModeAsync + StandbyReady_Fence + Single-Cam DRQ pass-through (0 stalls)
        auto wide_m = std::make_shared<MockCameraSource>(true);
        auto tele_m = std::make_shared<MockCameraSource>(true);
        auto cfg_m = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            "/home/aa/Camera/config/cam_override_settings.txt");
        auto kmd_m = std::make_shared<MockKmdControl>();
        auto comp_m = std::make_shared<MockComposer>();

        cam::application::DualCameraService svc_p(wide_m, tele_m, cfg_m, kmd_m, comp_m,
                                                  "/tmp/cam_test_power", 4);
        REQUIRE(CAM_SUCCEEDED(svc_p.Initialize(wp, tp)));
        REQUIRE(svc_p.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_WIDE);
        REQUIRE(wide_m->IsOpen());
        REQUIRE(!tele_m->IsOpen());
        REQUIRE(CAM_SUCCEEDED(svc_p.Start()));

        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        auto drq0 = svc_p.GetDrqStats();
        REQUIRE(drq0.total_completed > 0U);
        REQUIRE(drq0.total_stalls == 0U);

        // Non-blocking async upgrade to DUAL_SYNC via StandbyReady_Fence
        auto f_ready = svc_p.RequestPowerModeAsync(cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(f_ready != nullptr);
        REQUIRE(CAM_SUCCEEDED(f_ready->Wait(1000)));
        REQUIRE(svc_p.GetPowerMode() == cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(wide_m->IsOpen() && tele_m->IsOpen());

        // Non-blocking async downgrade back to SINGLE_WIDE closes Tele cleanly
        auto f_back = svc_p.RequestPowerModeAsync(cam::domain::SensorPowerMode::SINGLE_WIDE);
        REQUIRE(f_back != nullptr);
        REQUIRE(CAM_SUCCEEDED(f_back->Wait(1000)));
        REQUIRE(svc_p.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_WIDE);
        REQUIRE(wide_m->IsOpen() && !tele_m->IsOpen());

        REQUIRE(CAM_SUCCEEDED(svc_p.Stop()));
    }

    // 21. CamX DRQ 3.0: Priority Shared Pool, PropertyBus CheckDependenciesMet, Early-Fence Split,
    //     Detached BACKGROUND Side-Branch (0 HAL3 stalls) & Single-Cam Topology Pruning
    {
        cam::core::DeferredRequestQueue drq2("CamX_DRQ2_Test", 4, 1);
        REQUIRE(CAM_SUCCEEDED(drq2.Start()));
        cam::core::PropertyBus pbus;
        pbus.RegisterPublishListener([&](cam::core::PropertyId id) {
            drq2.NotifyPropertyPublished(id);
        });

        // 21a. PropertyBus + CheckDependenciesMet + TFE-style Early-Fence Split
        auto f_early = std::make_shared<cam::core::CamFence>(201, "TFE_EarlyFence");
        auto f_prod_done = std::make_shared<cam::core::CamFence>(201, "TFE_DoneFence");
        auto f_cons_done = std::make_shared<cam::core::CamFence>(201, "Consumer_DoneFence");
        std::atomic<uint64_t> cons_start_us{0};
        std::atomic<uint64_t> prod_tail_end_us{0};
        std::atomic<int> read_prop_val{0};

        // Consumer waits ONLY on f_early + kPropSceneOverlay (must run BEFORE producer tail finishes!)
        cam::core::DrqWorkItem cons{};
        cons.request_id = 201;
        cons.node_name = "EarlyConsumer";
        cons.priority = cam::core::NodePriority::CRITICAL;
        cons.wait_fences = {f_early};
        cons.required_properties = {cam::core::PropertyId::kPropSceneOverlay};
        cons.prop_bus = &pbus;
        cons.signal_fence = f_cons_done;
        cons.work_fn = [&]() -> CamResult {
            cons_start_us.store(cam::core::DeferredRequestQueue::SteadyNowUs());
            int v = 0;
            if (pbus.Get(cam::core::PropertyId::kPropSceneOverlay, v)) {
                read_prop_val.store(v);
            }
            return CAM_RESULT_SUCCESS;
        };
        REQUIRE(CAM_SUCCEEDED(drq2.Submit(std::move(cons))));

        // Producer publishes kPropSceneOverlay & signals f_early, then sleeps 25ms in deferred tail
        cam::core::DrqWorkItem prod{};
        prod.request_id = 201;
        prod.node_name = "TfeProducer";
        prod.priority = cam::core::NodePriority::CRITICAL;
        prod.early_fence = f_early;
        prod.signal_fence = f_prod_done;
        prod.work_fn = [&]() -> CamResult {
            pbus.Publish(cam::core::PropertyId::kPropSceneOverlay, 42);
            (void)f_early->Signal(CAM_RESULT_SUCCESS);
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            prod_tail_end_us.store(cam::core::DeferredRequestQueue::SteadyNowUs());
            return CAM_RESULT_SUCCESS;
        };
        REQUIRE(CAM_SUCCEEDED(drq2.Submit(std::move(prod))));

        REQUIRE(CAM_SUCCEEDED(f_cons_done->Wait(500)));
        REQUIRE(read_prop_val.load() == 42);
        REQUIRE(CAM_SUCCEEDED(f_prod_done->Wait(500)));
        REQUIRE(cons_start_us.load() < prod_tail_end_us.load());

        // 21b. Detached BACKGROUND 25ms Side-Branch never blocks CRITICAL node or triggers DRQ stalls
        auto f_bg1 = std::make_shared<cam::core::CamFence>(202, "Bg1_Done");
        auto f_bg2 = std::make_shared<cam::core::CamFence>(202, "Bg2_Done");
        auto f_crit = std::make_shared<cam::core::CamFence>(202, "Crit_Done");
        std::atomic<int> max_bg_seen{0};
        std::atomic<int> cur_bg{0};

        auto make_bg = [&](std::shared_ptr<cam::core::CamFence> f) {
            cam::core::DrqWorkItem it{};
            it.request_id = 202;
            it.node_name = "HeavyBgAlign";
            it.priority = cam::core::NodePriority::BACKGROUND;
            it.detached = true;
            it.signal_fence = std::move(f);
            it.work_fn = [&]() -> CamResult {
                int c = cur_bg.fetch_add(1) + 1;
                if (c > max_bg_seen.load()) max_bg_seen.store(c);
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                cur_bg.fetch_sub(1);
                return CAM_RESULT_SUCCESS;
            };
            return it;
        };
        REQUIRE(CAM_SUCCEEDED(drq2.Submit(make_bg(f_bg1))));
        REQUIRE(CAM_SUCCEEDED(drq2.Submit(make_bg(f_bg2))));

        const uint64_t t_c0 = cam::core::DeferredRequestQueue::SteadyNowUs();
        cam::core::DrqWorkItem crit{};
        crit.request_id = 202;
        crit.node_name = "FastCritDispatch";
        crit.priority = cam::core::NodePriority::CRITICAL;
        crit.signal_fence = f_crit;
        crit.work_fn = []() -> CamResult { return CAM_RESULT_SUCCESS; };
        REQUIRE(CAM_SUCCEEDED(drq2.Submit(std::move(crit))));

        REQUIRE(CAM_SUCCEEDED(f_crit->Wait(500)));
        const uint64_t crit_ms = (cam::core::DeferredRequestQueue::SteadyNowUs() - t_c0) / 1000ULL;
        REQUIRE(crit_ms < 10ULL);  // Unblocked despite 2x 25ms BACKGROUND tasks!
        REQUIRE(drq2.DumpPendingStalls(5000ULL, false).empty());
        REQUIRE(CAM_SUCCEEDED(f_bg1->Wait(500)));
        REQUIRE(CAM_SUCCEEDED(f_bg2->Wait(500)));
        REQUIRE(max_bg_seen.load() == 1);  // Enforced max_concurrent_background = 1!
        REQUIRE(CAM_SUCCEEDED(drq2.Stop()));

        // 21c. Single-Cam Topology Pruning: AeSync / AwbSync / ZoomSatAlign are NOT scheduled in SINGLE_WIDE
        auto w_ok = std::make_shared<MockCameraSource>(true);
        auto t_ok = std::make_shared<MockCameraSource>(true);
        auto cfg_s = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            "/home/aa/Camera/config/cam_override_settings.txt");
        auto kmd_s = std::make_shared<MockKmdControl>();
        auto comp_s = std::make_shared<MockComposer>();
        cam::application::DualCameraService svc_s(w_ok, t_ok, cfg_s, kmd_s, comp_s,
                                                  "/tmp/cam_test_single_topo", 4);
        REQUIRE(CAM_SUCCEEDED(svc_s.Initialize(wp, tp)));
        REQUIRE(CAM_SUCCEEDED(svc_s.Start()));
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        auto snap_s = svc_s.GetDrqStats();
        bool saw_dual_node = false;
        bool saw_dispatch = false;
        for (const auto& n : snap_s.nodes) {
            if (n.node_name == "AeSync" || n.node_name == "AwbSync" || n.node_name == "ZoomSatAlign") {
                saw_dual_node = true;
            }
            if (n.node_name == "StreamDispatch") saw_dispatch = true;
        }
        REQUIRE(saw_dispatch);
        REQUIRE(!saw_dual_node);  // Zero dual-cam 3A/Align DRQ overhead in SINGLE_WIDE!
        REQUIRE(snap_s.total_stalls == 0U);
        REQUIRE(CAM_SUCCEEDED(svc_s.Stop()));
    }

    // 22. Qualcomm CRM Frame-Drop Protocol (UMD->KMD drop signal, frame=-1, DRQ skip) & Burst Suppression
    {
        // 22a. Burst suppression: 4 frames accumulated in ready_q_ -> flushes 3 stale, returns freshest #4!
        auto w_burst = std::make_shared<MockCameraSource>(true);
        auto t_burst = std::make_shared<MockCameraSource>(true);
        cam::kmd_sync::FrameSyncEngine burst_eng(w_burst, t_burst);
        REQUIRE(CAM_SUCCEEDED(burst_eng.Configure(wp, tp)));
        REQUIRE(CAM_SUCCEEDED(burst_eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
        for (uint64_t seq = 1; seq <= 4; ++seq) {
            auto fb = std::make_shared<cam::domain::FrameBuffer>();
            fb->valid = true;
            fb->seq = seq;
            fb->width = 320;
            fb->height = 180;
            fb->format = cam::domain::PixelFormat::NV12;
            fb->data.resize(320U * 180U * 3U / 2U, 100);
            burst_eng.OnSensorFrame(true, fb);
        }
        std::shared_ptr<cam::domain::SyncedDualFrame> freshest;
        REQUIRE(CAM_SUCCEEDED(burst_eng.PopReadySyncedFrame(50, freshest)));
        REQUIRE(freshest != nullptr);
        REQUIRE(freshest->wide.seq == 4U);  // Flushed stale 1,2,3 and delivered freshest 4!
        REQUIRE(burst_eng.GetStats().burst_flushed_frames == 3U);

        // 22b. Deadline frame drop skips DRQ, notifies KMD with frame=-1, and signals E_FRAME_DROP
        class StallingCameraSource final : public cam::ports::ICameraSource {
        public:
            CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                return CAM_RESULT_E_TIMEOUT;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            bool open_{false};
        };

        auto w_stall = std::make_shared<StallingCameraSource>();
        auto t_stall = std::make_shared<StallingCameraSource>();
        auto cfg_d = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            "/home/aa/Camera/config/cam_override_settings.txt");
        auto kmd_d = std::make_shared<MockKmdControl>();
        auto comp_d = std::make_shared<MockComposer>();
        cam::application::DualCameraService svc_d(w_stall, t_stall, cfg_d, kmd_d, comp_d,
                                                  "/tmp/cam_test_drop", 4);
        cam::domain::CameraProfile wp60 = wp;
        wp60.fps = 60;
        REQUIRE(CAM_SUCCEEDED(svc_d.Initialize(wp60, tp)));
        std::atomic<int> drop_cb_cnt{0};
        svc_d.SetResultCallback([&](const cam::domain::CaptureResult& r) {
            if (r.status == CAM_RESULT_E_FRAME_DROP) drop_cb_cnt.fetch_add(1);
        });
        REQUIRE(CAM_SUCCEEDED(svc_d.Start()));
        std::this_thread::sleep_for(std::chrono::milliseconds(110));
        REQUIRE(drop_cb_cnt.load() >= 1);
        REQUIRE(kmd_d->drop_notify_count.load() >= 1U);
        REQUIRE(kmd_d->last_drop_frame.load() == -1);
        REQUIRE(svc_d.GetDrqStats().total_submitted == 0U);  // ZERO DRQ nodes run on dropped frames!
        REQUIRE(svc_d.GetSyncStats().umd_frame_drops >= 1U);
        REQUIRE(CAM_SUCCEEDED(svc_d.Stop()));
    }

    // 23. MEM/Interval Masks, Frame Object Pool Reuse, Stale-Only Drop Flush & LSC DualLease
    {
        REQUIRE(std::string(UmdLogGroupName(UMD_LOG_MEM)) == "MEM");
        REQUIRE(std::string(TraceGroupName(TRACE_MASK_MEM)) == "MEM");

        // 23a. lazyStillStream config parse
        cam::domain::OverrideSettings cfg_mem{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "lazyStillStream=0;sceneEvalHz=10;umdLogMask=0x100000;traceMask=0x8000;", cfg_mem)));
        REQUIRE(!cfg_mem.lazy_still_stream);
        REQUIRE(cfg_mem.scene_eval_hz == 10U);
        REQUIRE(cfg_mem.umd_log_mask == UMD_LOG_MEM);
        REQUIRE(cfg_mem.trace_mask == TRACE_MASK_MEM);

        // 23b. ObjectPool hits accumulate in zero-copy/mock streaming (non-zero pool reuse!)
        auto w_p = std::make_shared<MockCameraSource>(true);
        auto t_p = std::make_shared<MockCameraSource>(true);
        cam::kmd_sync::FrameSyncEngine pool_eng(w_p, t_p);
        REQUIRE(CAM_SUCCEEDED(pool_eng.Configure(wp, tp)));
        REQUIRE(CAM_SUCCEEDED(pool_eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
        REQUIRE(CAM_SUCCEEDED(pool_eng.Start()));
        for (int i = 0; i < 6; ++i) {
            std::shared_ptr<cam::domain::SyncedDualFrame> f;
            (void)pool_eng.PopReadySyncedFrame(80, f);
        }
        const auto bp = pool_eng.GetBufferPoolStats();
        REQUIRE(bp.hits > 0U);
        REQUIRE(bp.returns > 0U);

        // 23c. NotifyUmdFrameDrop flushes ONLY stale frames and preserves brand-new frame!
        REQUIRE(CAM_SUCCEEDED(pool_eng.Stop()));
        auto fresh = std::make_shared<cam::domain::FrameBuffer>();
        fresh->valid = true;
        fresh->seq = 999;
        fresh->width = 320;
        fresh->height = 180;
        fresh->format = cam::domain::PixelFormat::NV12;
        fresh->eof_ts_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        fresh->data.resize(320U * 180U * 3U / 2U, 128);
        pool_eng.OnSensorFrame(true, fresh);
        const uint64_t flushed_fresh = pool_eng.NotifyUmdFrameDrop(500, "TEST_KEEP_FRESH");
        REQUIRE(flushed_fresh == 0U);  // Brand-new frame must NOT be discarded!
        std::shared_ptr<cam::domain::SyncedDualFrame> kept;
        REQUIRE(CAM_SUCCEEDED(pool_eng.PopReadySyncedFrame(20, kept)));
        REQUIRE(kept != nullptr && kept->wide.seq == 999U);
    }

    // 24. High-Compatibility Multi-Lens Profile, Bi-Directional ColorMatch & Single-Sensor Fallback
    {
        // 24a. TxtConfigProvider two-pass profile layering (config/lenses/tele_3.6mm.cfg + override)
        cam::adapters::outbound::TxtConfigProvider prof_cfg(
            "/home/aa/Camera/config/cam_override_settings.txt");
        cam::domain::OverrideSettings loaded{};
        REQUIRE(CAM_SUCCEEDED(prof_cfg.Load(loaded)));
        REQUIRE(loaded.tele_lens_profile == "3.6mm");
        REQUIRE(std::fabs(loaded.sat_default_scale - 2.45f) < 0.05f);
        REQUIRE(std::fabs(loaded.sat_max_zoom - 8.0f) < 0.05f);
        REQUIRE(loaded.sat_color_match);
        REQUIRE(loaded.tele_lsc_lut_path.find("cam1_lsc_3.6mm.txt") != std::string::npos);

        // Explicit override in content beats profile default
        cam::domain::OverrideSettings ov{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "teleLensProfile=3.6mm;satDefaultScale=3.80;satMaxZoom=10.0;satColorMatch=0;", ov)));
        REQUIRE(ov.tele_lens_profile == "3.6mm");
        REQUIRE(std::fabs(ov.sat_default_scale - 3.80f) < 0.01f);
        REQUIRE(std::fabs(ov.sat_max_zoom - 10.0f) < 0.01f);
        REQUIRE(!ov.sat_color_match);

        // 24b. ZoomSatController adaptive 3.6mm handoff & max zoom clamp
        cam::application::ZoomSatController zc36;
        zc36.SetSmoothDurationMs(0);
        zc36.SetCooldownMs(0);
        zc36.SetMaxZoom(8.0f);
        zc36.SetDefaultOpticalScale(2.45f);
        zc36.SetZoomRatio(12.0f);
        REQUIRE(std::fabs(zc36.GetZoomRatio() - 8.0f) < 0.01f);
        REQUIRE(zc36.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                cam::domain::SensorPowerMode::SINGLE_TELE);
        zc36.SetZoomRatio(1.0f);
        REQUIRE(zc36.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE) ==
                cam::domain::SensorPowerMode::SINGLE_WIDE);
        zc36.SetZoomRatio(1.5f);  // Past 3.6mm warmup_tele_on (~1.27x)
        REQUIRE(zc36.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);

        // 24c. Bi-directional MatchTransitionTone: boundary identity at a=0/1 & convergence at a=0.5
        cv::Mat w_img(72, 128, CV_8UC3, cv::Scalar(140, 140, 140));
        cv::Mat t_img(72, 128, CV_8UC3, cv::Scalar(110, 110, 110));
        cv::Mat w0 = w_img.clone(), t0 = t_img.clone();
        REQUIRE(cam::application::ZoomSatController::MatchTransitionTone(w0, t0, cv::Mat(), 0.0f) ==
                CAM_RESULT_SCENE_NOT_MATCHED);
        REQUIRE(cv::mean(w0)[0] == 140.0);
        cv::Mat wm = w_img.clone(), tm = t_img.clone();
        REQUIRE(CAM_SUCCEEDED(
            cam::application::ZoomSatController::MatchTransitionTone(wm, tm, cv::Mat(), 0.5f)));
        const double diff_mid = std::fabs(cv::mean(wm)[0] - cv::mean(tm)[0]);
        REQUIRE(diff_mid < 2.0);

        // 24d. FrameSyncEngine graceful fallback: failing Tele Open() MUST NOT kill active Wide!
        auto w_ok = std::make_shared<MockCameraSource>(true);
        auto t_fail = std::make_shared<MockCameraSource>(false);
        cam::kmd_sync::FrameSyncEngine fb_eng(w_ok, t_fail);
        REQUIRE(CAM_SUCCEEDED(fb_eng.Configure(wp, tp)));
        REQUIRE(CAM_SUCCEEDED(fb_eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
        REQUIRE(CAM_SUCCEEDED(fb_eng.Start()));
        CamResult st_res = fb_eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_TELE);
        REQUIRE(st_res == CAM_RESULT_E_DEGRADED);
        REQUIRE(fb_eng.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_WIDE);
        std::shared_ptr<cam::domain::SyncedDualFrame> alive;
        REQUIRE(CAM_SUCCEEDED(fb_eng.PopReadySyncedFrame(150, alive)));
        REQUIRE(alive != nullptr && alive->wide.valid && alive->wide.seq > 0U);
        REQUIRE(CAM_SUCCEEDED(fb_eng.Stop()));
    }

    // 25. 3-Layer Noise Filtering: Config Parse, Post-LSC UV Smooth & Pre-Upscale Zoom Denoise
    {
        // 25a. Config parse for ispAutoDenoise, teleLscChromaSmooth, zoomDenoise*
        cam::domain::OverrideSettings dn_cfg{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "ispAutoDenoise=0;teleLscChromaSmooth=0;zoomDenoiseEnable=1;zoomDenoiseStart=1.60;zoomDenoiseStrength=0.72;",
            dn_cfg)));
        REQUIRE(!dn_cfg.isp_auto_denoise);
        REQUIRE(!dn_cfg.tele_lsc_chroma_smooth);
        REQUIRE(dn_cfg.zoom_denoise_enable);
        REQUIRE(std::fabs(dn_cfg.zoom_denoise_start - 1.60f) < 0.01f);
        REQUIRE(std::fabs(dn_cfg.zoom_denoise_strength - 0.72f) < 0.01f);

        // 25b. Layer 2: Post-LSC half-res UV smoothing cuts chroma noise >40% with bit-exact Y plane
        const int w = 320, h = 180;
        cam::domain::FrameBuffer flat_white{};
        flat_white.valid = true;
        flat_white.width = w;
        flat_white.height = h;
        flat_white.stride = w;
        flat_white.uv_stride = w;
        flat_white.format = cam::domain::PixelFormat::NV12;
        flat_white.data.assign(static_cast<size_t>(w * h * 3 / 2), 180);
        std::fill(flat_white.data.begin() + w * h, flat_white.data.end(), static_cast<uint8_t>(128));

        cam::application::ColorShadingCorrector lsc_dn("/tmp/test_lsc_uv_smooth.txt");
        lsc_dn.SetToneParams(0.0f, 1.0f);
        REQUIRE(CAM_SUCCEEDED(lsc_dn.CalibrateFromNv12Frames({flat_white})));

        cam::domain::FrameBuffer noisy_uv = flat_white;
        uint8_t* uv = noisy_uv.data.data() + w * h;
        for (int hy = 0; hy < h / 2; ++hy) {
            for (int hx = 0; hx < w / 2; ++hx) {
                const int sign = ((hx + hy) & 1) ? 14 : -14;
                uv[hy * w + hx * 2]     = static_cast<uint8_t>(128 + sign);
                uv[hy * w + hx * 2 + 1] = static_cast<uint8_t>(128 - sign);
            }
        }
        cam::domain::FrameBuffer out_raw{}, out_sm{};
        lsc_dn.SetChromaSmoothEnabled(false);
        REQUIRE(CAM_SUCCEEDED(lsc_dn.ApplyNv12ToCopy(noisy_uv, out_raw)));
        lsc_dn.SetChromaSmoothEnabled(true);
        REQUIRE(CAM_SUCCEEDED(lsc_dn.ApplyNv12ToCopy(noisy_uv, out_sm)));
        // Y plane must remain 100% bit-identical (zero luma blur!)
        REQUIRE(std::memcmp(out_raw.YPlane(), out_sm.YPlane(), static_cast<size_t>(w * h)) == 0);
        auto uv_mad = [&](const cam::domain::FrameBuffer& fb) {
            double sum = 0.0;
            int cnt = 0;
            for (int hy = 2; hy < h / 2 - 2; ++hy) {
                for (int hx = 2; hx < w / 2 - 2; ++hx) {
                    sum += std::fabs(static_cast<double>(fb.UvPlane()[hy * w + hx * 2 + 1]) - 128.0);
                    ++cnt;
                }
            }
            return sum / std::max(1, cnt);
        };
        REQUIRE(uv_mad(out_sm) < uv_mad(out_raw) * 0.55);
        (void)std::remove("/tmp/test_lsc_uv_smooth.txt");

        // 25c. Layer 3: Pre-upscale Zoom Denoise skips below threshold, cuts flat noise >35%, preserves step edge
        cv::Mat test_img(96, 160, CV_8UC3);
        for (int y = 0; y < test_img.rows; ++y) {
            for (int x = 0; x < test_img.cols; ++x) {
                const int base = (x < 80) ? 70 : 195;
                const int n = (((x * 37 + y * 17) & 31) - 16);
                const uint8_t v = static_cast<uint8_t>(std::max(0, std::min(255, base + n)));
                test_img.at<cv::Vec3b>(y, x) = cv::Vec3b(v, v, v);
            }
        }
        cv::Mat skipped = test_img.clone();
        REQUIRE(cam::application::ZoomSatController::ApplyZoomDenoiseAndRefine(
                    skipped, 1.20f, 1.40f, 0.70f) == CAM_RESULT_SCENE_NOT_MATCHED);

        cv::Mat denoised = test_img.clone();
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::ApplyZoomDenoiseAndRefine(
            denoised, 2.80f, 1.40f, 0.70f)));
        cv::Scalar m_before, sd_before, m_after, sd_after;
        cv::meanStdDev(test_img(cv::Rect(10, 10, 55, 76)), m_before, sd_before);
        cv::meanStdDev(denoised(cv::Rect(10, 10, 55, 76)), m_after, sd_after);
        REQUIRE(sd_after[0] < sd_before[0] * 0.65);  // Flat-region noise reduced >35%
        // Sharp step edge across x=79..81 must remain strong (>100 contrast!)
        const double left_m = cv::mean(denoised(cv::Rect(68, 20, 8, 56)))[0];
        const double right_m = cv::mean(denoised(cv::Rect(84, 20, 8, 56)))[0];
        REQUIRE((right_m - left_m) > 100.0);
    }

    // 26. Bidirectional 3A Continuity, SINGLE_TELE Relay (No Raw Unlock) & Zoom-Activity Drag Hold
    {
        class SeedProbeSource final : public cam::ports::ICameraSource {
        public:
            CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_NOT_READY; }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            bool Supports3AControl() const override { return true; }
            cam::domain::Sensor3ACapability Get3ACapability() const override {
                cam::domain::Sensor3ACapability c{};
                c.supports_hw_ae = true; c.supports_hw_awb = true; c.supports_hw_ccm = true;
                c.min_exp_ns = 100000ULL; c.max_exp_ns = 16000000ULL;
                c.min_gain = 1.0f; c.max_gain = 10.625f; c.min_isp_gain = 1.0f; c.max_isp_gain = 8.0f;
                return c;
            }
            CamResult Apply3AControl(const cam::domain::Sensor3AControl& ctrl) override {
                last_ctrl = ctrl;
                ++apply_count;
                return CAM_RESULT_SUCCESS;
            }
            void SetInitial3ASeed(const cam::domain::Sensor3AControl& ctrl, bool enable) override {
                seed_enabled = enable;
                last_seed = ctrl;
            }
            bool open_{false};
            int apply_count{0};
            bool seed_enabled{false};
            cam::domain::Sensor3AControl last_ctrl{};
            cam::domain::Sensor3AControl last_seed{};
        };

        auto w_src = std::make_shared<SeedProbeSource>();
        auto t_src = std::make_shared<SeedProbeSource>();
        cam::application::ThreeASyncController ctrl(t_src, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
        ctrl.SetMasterSource(w_src);

        // 26a. Cold start (Frame #0): BuildCrossCameraSeed returns false (no historical dependency)
        cam::domain::Sensor3AControl seed{};
        REQUIRE(!ctrl.BuildCrossCameraSeed(cam::domain::CameraId::TELE, seed));
        REQUIRE(!ctrl.BuildCrossCameraSeed(cam::domain::CameraId::WIDE, seed));

        // Record Wide Frame #1 -> positive WIDE->TELE seed
        cam::domain::FrameMetadata wm{};
        wm.exposure_ns = 10000000ULL;
        wm.analog_gain = 8.0f;
        wm.isp_digital_gain = 1.2f;
        wm.awb_valid = true;
        wm.awb_gains[0] = 1.60f; wm.awb_gains[1] = 1.0f; wm.awb_gains[2] = 1.0f; wm.awb_gains[3] = 1.45f;
        wm.ccm_valid = true;
        wm.ccm[0] = 1.15f; wm.ccm[4] = 1.05f; wm.ccm[8] = 1.10f;
        ctrl.RecordFrame3A(cam::domain::CameraId::WIDE, 10, wm, 128.0f);
        REQUIRE(ctrl.BuildCrossCameraSeed(cam::domain::CameraId::TELE, seed));
        REQUIRE(seed.manual_ae && seed.manual_awb && seed.apply_ccm);
        REQUIRE(std::fabs(seed.awb_gains[0] - 1.60f) < 0.05f);

        // Apply synced control to Tele -> transition to SINGLE_TELE MUST retain AE+AWB+CCM (NO raw unlock!)
        cam::application::ThreeASyncDecision dec{};
        dec.should_apply_hw = true;
        dec.target_ctrl = seed;
        dec.target_ctrl.seq_id = 1;
        REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dec)));
        const int applies_before = t_src->apply_count;
        ctrl.PreparePowerModeTransition(cam::domain::SensorPowerMode::SINGLE_TELE);
        REQUIRE(t_src->apply_count == applies_before);  // Did NOT unlock to raw Auto-AWB!
        REQUIRE(t_src->last_ctrl.manual_awb && t_src->last_ctrl.apply_ccm);

        // Reverse TELE -> WIDE seed when waking Wide from SINGLE_TELE
        w_src->open_ = false;
        t_src->open_ = true;
        ctrl.RecordFrame3A(cam::domain::CameraId::TELE, 42, wm, 125.0f);
        ctrl.PreparePowerModeTransition(cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(w_src->seed_enabled);
        REQUIRE(w_src->last_seed.manual_ae && w_src->last_seed.manual_awb);

        // 26b. Zoom-Activity Hold blocks mid-drag DUAL_SYNC->SINGLE_* teardown & warmup cancellation
        cam::application::ZoomSatController zdrag;
        zdrag.SetMaxZoom(8.0f);
        zdrag.SetDefaultOpticalScale(2.45f);
        zdrag.SetCooldownMs(1500);
        zdrag.SetZoomRatio(8.0f);
        REQUIRE(zdrag.IsZoomActivelyChanging(1200U));
        REQUIRE(zdrag.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
        REQUIRE(zdrag.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::WARMUP_WIDE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
        // Upgrades (SINGLE_WIDE -> DUAL_SYNC) still fire immediately during drag!
        REQUIRE(zdrag.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE) ==
                cam::domain::SensorPowerMode::DUAL_SYNC);
    }

    // 27. Cross-Sensor Compatible Photon-First Exposure, Normalized Noise Stress & Watercolor-Free Zoom
    {
        // 27a. Photon-first exposure allocation across 3 different sensor capability profiles
        cam::domain::Sensor3ACapability imx219{};
        imx219.min_exp_ns = 100000ULL;
        imx219.max_exp_ns = 16100000ULL;  // 60fps budget
        imx219.min_gain = 1.0f;
        imx219.max_gain = 10.625f;
        imx219.min_isp_gain = 1.0f;
        imx219.max_isp_gain = 8.0f;

        // Target ET equivalent to 10ms * 10.625 * 2.80 (old indoor Tele!)
        const double indoor_et = 10000000.0 * 10.625 * 2.80;
        uint64_t exp_pf = 0, exp_old = 0;
        float g_pf = 0, g_old = 0, isp_pf = 0, isp_old = 0;
        cam::application::ThreeASyncController::AllocateExposureAndGain(
            indoor_et, 10000000ULL, imx219, true, exp_pf, g_pf, isp_pf);
        cam::application::ThreeASyncController::AllocateExposureAndGain(
            indoor_et, 10000000ULL, imx219, false, exp_old, g_old, isp_old);
        REQUIRE(exp_pf == 16100000ULL);              // Consumes 60fps photon budget FIRST!
        REQUIRE(isp_pf < 1.85f && isp_pf > 1.65f);   // Digital gain slashed from 2.80x -> ~1.74x!
        REQUIRE(exp_old == 10000000ULL);             // Legacy mode keeps 10ms strict grid
        REQUIRE(isp_old > 2.75f);

        // High-analog-gain sensor (e.g. IMX477 max_gain=22.25x): handles moderate dark without digital gain
        cam::domain::Sensor3ACapability imx477 = imx219;
        imx477.max_gain = 22.25f;
        uint64_t exp_477 = 0;
        float g_477 = 0, isp_477 = 0;
        cam::application::ThreeASyncController::AllocateExposureAndGain(
            10000000.0 * 18.0, 10000000ULL, imx477, true, exp_477, g_477, isp_477);
        REQUIRE(exp_477 == 10000000ULL);
        REQUIRE(std::fabs(g_477 - 18.0f) < 0.05f);
        REQUIRE(std::fabs(isp_477 - 1.0f) < 0.01f);

        // High-FPS sensor (max_exp=8ms): strictly respects its own cap.max_exp_ns!
        cam::domain::Sensor3ACapability hi_fps = imx219;
        hi_fps.max_exp_ns = 8000000ULL;
        uint64_t exp_hi = 0;
        float g_hi = 0, isp_hi = 0;
        cam::application::ThreeASyncController::AllocateExposureAndGain(
            indoor_et, 10000000ULL, hi_fps, true, exp_hi, g_hi, isp_hi);
        REQUIRE(exp_hi == 8000000ULL);
        REQUIRE(isp_hi > 3.0f);

        // 27b. Normalized noise stress is sensor-agnostic (same gain=8.0x means high stress on IMX219,
        //      moderate stress on IMX477, and 0.0 at min_gain on any sensor)
        cam::domain::FrameMetadata m_low{}, m_mid{}, m_hi{};
        m_low.analog_gain = 1.0f; m_low.isp_digital_gain = 1.0f;
        m_mid.analog_gain = 8.0f; m_mid.isp_digital_gain = 1.0f;
        m_hi.analog_gain = 10.625f; m_hi.isp_digital_gain = 2.80f;
        REQUIRE(cam::application::DualCameraService::ComputeNormalizedNoiseStress(m_low, imx219) < 0.01f);
        const float s219 = cam::application::DualCameraService::ComputeNormalizedNoiseStress(m_mid, imx219);
        const float s477 = cam::application::DualCameraService::ComputeNormalizedNoiseStress(m_mid, imx477);
        const float shi = cam::application::DualCameraService::ComputeNormalizedNoiseStress(m_hi, imx219);
        REQUIRE(s219 > s477 + 0.12f);
        REQUIRE(shi > 0.90f);

        // 27c. OverrideSettings parsing for new RAW ISP & photon-first keys
        cam::domain::OverrideSettings parsed_isp{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "ispDenoiseMode=hq;threeASyncPreferExpOverIspGain=1;ispRawObAuto=1;ispRawObMaxDelta=0.02;ispDefogAmount=0.15;",
            parsed_isp)));
        REQUIRE(parsed_isp.isp_denoise_mode == cam::domain::IspDenoiseMode::HIGH_QUALITY);
        REQUIRE(parsed_isp.three_a_prefer_exp_over_isp_gain == true);
        REQUIRE(parsed_isp.isp_raw_ob_auto == true);
        REQUIRE(std::fabs(parsed_isp.isp_raw_ob_max_delta - 0.02f) < 0.001f);
        REQUIRE(std::fabs(parsed_isp.isp_defog_amount - 0.15f) < 0.001f);

        // 27d. Watercolor-free zoom refine skips luma smoothing when noise_stress <= 0.20 (clean sensor)
        cv::Mat tex_img(64, 96, CV_8UC3);
        for (int y = 0; y < tex_img.rows; ++y) {
            for (int x = 0; x < tex_img.cols; ++x) {
                const uint8_t v = static_cast<uint8_t>(100 + ((x + y) & 1) * 18);
                tex_img.at<cv::Vec3b>(y, x) = cv::Vec3b(v, v, v);
            }
        }
        cv::Mat clean_out = tex_img.clone();
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::ApplyZoomDenoiseAndRefine(
            clean_out, 3.0f, 1.40f, 0.50f, 0.10f)));
        cv::Scalar mean_diff = cv::mean(cv::abs(clean_out - tex_img));
        REQUIRE((mean_diff[0] + mean_diff[1] + mean_diff[2]) / 3.0 < 1.0);  // Micro-texture 100% preserved!
    }

    // 28. UMD_LOG_WARN severity (mask-independent) + BOOTTIME/TID/file:line correlation anchors
    {
        auto& lm = cam::LogManager::Instance();
        const uint32_t prev_mask = lm.GetUmdMask();
        (void)lm.InitFileLogging("/tmp/cam_test_warn_log", false);
        lm.SetUmdMask(0U);  // Disable all INFO mask bits; WARN must STILL be emitted!
        UMD_LOG(UMD_LOG_SYNC, "should_be_filtered_info");
        UMD_LOG_WARN(UMD_LOG_SYNC, "synthetic_warn_anchor_token");
        const std::string log_path = lm.GetUmdLogPath();
        lm.SetUmdMask(prev_mask);

        std::ifstream ifs(log_path);
        REQUIRE(ifs.is_open());
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        REQUIRE(content.find("should_be_filtered_info") == std::string::npos);
        REQUIRE(content.find("synthetic_warn_anchor_token") != std::string::npos);
        REQUIRE(content.find("[B:") != std::string::npos);
        REQUIRE(content.find("[T:") != std::string::npos);
        REQUIRE(content.find("[UMD][SYNC][WARN]") != std::string::npos);
        REQUIRE(content.find("test_camera_core.cpp:") != std::string::npos);
    }

    // 29. Midtone-Preserving Shadow-Toe LUT, Motion-Adaptive TNR, Center Feathered Fusion & HW CCM Saturation
    {
        // 29a. Shadow-Toe LUT preserves v>=128 exactly while deepening washed-out shadows (v=55)
        uint8_t toe_lut[256];
        cam::application::ColorShadingCorrector::BuildShadowToeLut(toe_lut, 0.55f);
        REQUIRE(toe_lut[0] == 0);
        REQUIRE(toe_lut[55] < 42);
        REQUIRE(toe_lut[128] == 128);
        REQUIRE(toe_lut[200] == 200);
        REQUIRE(toe_lut[255] == 255);

        // 29b. HW CCM saturation matrix preserves neutral gray [g,g,g] identically
        const float id_ccm[9] = {1,0,0, 0,1,0, 0,0,1};
        float sat_ccm[9]{};
        cam::application::ThreeASyncController::ApplySaturationToCcm(id_ccm, 1.14f, sat_ccm);
        for (int r = 0; r < 3; ++r) {
            const float row_sum = sat_ccm[r * 3 + 0] + sat_ccm[r * 3 + 1] + sat_ccm[r * 3 + 2];
            REQUIRE(std::fabs(row_sum - 1.0f) < 0.002f);
        }

        // 29c. Motion-Adaptive TNR kills static pixel shimmer (>55% variance drop) with ZERO motion ghosting
        cv::Mat prev_tnr;
        std::vector<double> raw_series, tnr_series;
        for (int f = 0; f < 10; ++f) {
            cv::Mat cur(64, 96, CV_8UC3, cv::Scalar(110, 110, 110));
            const int jitter = ((f & 1) ? 5 : -5);
            cur.setTo(cv::Scalar(110 + jitter, 110 + jitter, 110 + jitter));
            raw_series.push_back(110.0 + jitter);
            (void)cam::application::ZoomSatController::ApplyMotionAdaptiveTnrStep(cur, prev_tnr, 0.70f, 0.80f);
            if (f >= 2) tnr_series.push_back(static_cast<double>(cur.at<cv::Vec3b>(32, 48)[0]));
        }
        auto calc_sd = [](const std::vector<double>& v) {
            double m = 0; for (double x : v) m += x; m /= v.size();
            double s = 0; for (double x : v) s += (x - m) * (x - m);
            return std::sqrt(s / v.size());
        };
        REQUIRE(calc_sd(tnr_series) < calc_sd(raw_series) * 0.45);
        // Moving bright square must snap instantaneously to 220 (zero motion ghost!)
        cv::Mat mov(64, 96, CV_8UC3, cv::Scalar(110, 110, 110));
        mov(cv::Rect(20, 20, 16, 16)).setTo(cv::Scalar(220, 220, 220));
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::ApplyMotionAdaptiveTnrStep(
            mov, prev_tnr, 0.70f, 0.80f)));
        REQUIRE(std::abs(static_cast<int>(mov.at<cv::Vec3b>(28, 28)[0]) - 220) <= 2);

        // 29d. Pre-Handoff Feathered Center Fusion boosts center sharpness smoothly without hard outer seam
        cv::Mat wide_blur(120, 160, CV_8UC3, cv::Scalar(100, 100, 100));
        cv::Mat tele_sharp(120, 160, CV_8UC3, cv::Scalar(100, 100, 100));
        for (int y = 30; y < 90; ++y) {
            for (int x = 40; x < 120; ++x) {
                const uint8_t v = (((x / 3) + (y / 3)) & 1) ? 112 : 88;
                tele_sharp.at<cv::Vec3b>(y, x) = cv::Vec3b(v, v, v);
            }
        }
        cv::Mat valid_mask(30, 40, CV_8UC1, cv::Scalar(0));
        valid_mask(cv::Rect(10, 7, 20, 16)).setTo(cv::Scalar(255));
        cv::Mat fused;
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::BlendCenterFeatheredFusion(
            wide_blur, tele_sharp, valid_mask, 0.75f, fused)));
        cv::Mat lap_w, lap_f;
        cv::Laplacian(wide_blur(cv::Rect(60, 45, 40, 30)), lap_w, CV_32F);
        cv::Laplacian(fused(cv::Rect(60, 45, 40, 30)), lap_f, CV_32F);
        cv::Scalar mw, sw, mf, sf;
        cv::meanStdDev(lap_w, mw, sw);
        cv::meanStdDev(lap_f, mf, sf);
        REQUIRE(sf[0] > sw[0] + 5.0);
        // Outer corners remain 100% untouched Wide
        REQUIRE(fused.at<cv::Vec3b>(2, 2)[0] == 100);

        // 29e. Config parser accepts all 6 new keys
        cam::domain::OverrideSettings parsed_tnr{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "satCenterFusion=1;zoomTnrEnable=1;zoomTnrStrength=0.65;shadowToeEnable=1;shadowToeStrength=0.55;teleHwCcmSatGain=1.14;",
            parsed_tnr)));
        REQUIRE(parsed_tnr.sat_center_fusion && parsed_tnr.zoom_tnr_enable && parsed_tnr.shadow_toe_enable);
        REQUIRE(std::fabs(parsed_tnr.zoom_tnr_strength - 0.65f) < 0.001f);
        REQUIRE(std::fabs(parsed_tnr.shadow_toe_strength - 0.55f) < 0.001f);
        REQUIRE(std::fabs(parsed_tnr.tele_hw_ccm_sat_gain - 1.14f) < 0.001f);
    }

    // 30. High-Pass Center Fusion Anti-Ghosting (Shifted Foreground Rejection) + Optional Stereo Calibration
    {
        // 30a. Shifted foreground dark chair silhouette must NOT produce ghosting, and base tone stays pinned to Wide
        cv::Mat wide_fg(120, 160, CV_8UC3, cv::Scalar(140, 140, 140));
        cv::Mat tele_fg(120, 160, CV_8UC3, cv::Scalar(120, 132, 130));  // Slightly cyan-tinted Tele base
        wide_fg(cv::Rect(30, 20, 45, 80)).setTo(cv::Scalar(55, 68, 62));   // Dark olive chair at x=30..75
        tele_fg(cv::Rect(42, 20, 45, 80)).setTo(cv::Scalar(55, 68, 62));   // 12px parallax shift at x=42..87
        cv::Mat vmask(30, 40, CV_8UC1, cv::Scalar(255));
        cv::Mat fused_fg;
        REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::BlendCenterFeatheredFusion(
            wide_fg, tele_fg, vmask, 0.80f, fused_fg)));
        // At x=80 (inside shifted Tele silhouette, outside Wide silhouette), fused MUST stay near Wide=140 (no dark ghost!)
        const int ghost_px = fused_fg.at<cv::Vec3b>(60, 80)[0];
        REQUIRE(std::abs(ghost_px - 140) <= 6);
        // Base tone outside foreground must remain pinned to Wide (140), NOT dragged toward Tele's 120!
        const int bg_px = fused_fg.at<cv::Vec3b>(60, 130)[0];
        REQUIRE(std::abs(bg_px - 140) <= 4);

        // 30b. Optional stereo calibration loader: graceful fallback on empty/missing + valid YAML load
        cam::application::OnlineSpatialAligner align_cal;
        REQUIRE(align_cal.LoadStereoCalibration("") == CAM_RESULT_SCENE_NOT_MATCHED);
        REQUIRE(!align_cal.HasStereoCalibration());
        REQUIRE(align_cal.LoadStereoCalibration("/tmp/nonexistent_stereo_calib_xyz.yaml") == CAM_RESULT_SCENE_NOT_MATCHED);
        const std::string cal_path = "/tmp/cam_test_stereo_calib.yaml";
        {
            cv::FileStorage fs(cal_path, cv::FileStorage::WRITE);
            cv::Mat K0 = (cv::Mat_<double>(3, 3) << 620.0, 0.0, 640.0, 0.0, 620.0, 360.0, 0.0, 0.0, 1.0);
            cv::Mat D0 = (cv::Mat_<double>(1, 5) << -0.28, 0.08, 0.0, 0.0, 0.0);
            cv::Mat K1 = (cv::Mat_<double>(3, 3) << 1510.0, 0.0, 640.0, 0.0, 1510.0, 360.0, 0.0, 0.0, 1.0);
            cv::Mat D1 = (cv::Mat_<double>(1, 5) << -0.05, 0.01, 0.0, 0.0, 0.0);
            cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
            cv::Mat T = (cv::Mat_<double>(3, 1) << 0.045, 0.0, 0.0);
            fs << "K0" << K0 << "D0" << D0 << "K1" << K1 << "D1" << D1 << "R" << R << "T" << T;
        }
        REQUIRE(CAM_SUCCEEDED(align_cal.LoadStereoCalibration(cal_path)));
        REQUIRE(align_cal.HasStereoCalibration());
        (void)std::remove(cal_path.c_str());

        cam::domain::OverrideSettings parsed_cal{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "stereoCalibPath=/home/aa/Camera/config/stereo_calib.yaml;", parsed_cal)));
        REQUIRE(parsed_cal.stereo_calib_path == "/home/aa/Camera/config/stereo_calib.yaml");
    }

    // 31. FrameSync PLL Sub-Period Jitter Absorption + 3A Sync OFF->ON Smooth Re-Lock & Optical Ratio Preservation
    {
        // 31a. FrameSync PLL: locked at +7.86ms -> 1-frame +5.83ms jitter (+13.69ms < 15.17ms) must NOT drop WIDE;
        //      true 1-frame slip (+24.53ms) MUST still be caught & realigned!
        struct ScriptedSofSource : public cam::ports::ICameraSource {
            std::vector<uint64_t> sofs;
            size_t idx{0};
            explicit ScriptedSofSource(std::vector<uint64_t> s) : sofs(std::move(s)) {}
            CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
            CamResult Close() override { return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return true; }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (idx >= sofs.size()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    return CAM_RESULT_E_TIMEOUT;
                }
                out.valid = true;
                out.seq = idx + 1;
                out.width = 64;
                out.height = 36;
                out.format = cam::domain::PixelFormat::NV12;
                out.sof_ts_us = sofs[idx];
                out.eof_ts_us = sofs[idx] + 2000ULL;
                ++idx;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                return CAM_RESULT_SUCCESS;
            }
        };

        const uint64_t base = 10000000ULL;
        const uint64_t P = 16667ULL;
        // Frames 0..3: steady +7.86ms; Frame 4: 1-frame +5.83ms jitter (+13.69ms); Frame 5: back to +7.86ms
        std::vector<uint64_t> w_sofs = {
            base + 0 * P, base + 1 * P, base + 2 * P, base + 3 * P, base + 4 * P, base + 5 * P
        };
        std::vector<uint64_t> t_sofs = {
            base + 0 * P + 7860ULL,
            base + 1 * P + 7860ULL,
            base + 2 * P + 7860ULL,
            base + 3 * P + 7860ULL,
            base + 4 * P + 13690ULL,  // Transient +5.83ms jitter spike (>12ms abs, but <=8.33ms from +7.86ms!)
            base + 5 * P + 7860ULL
        };
        auto w_src = std::make_shared<ScriptedSofSource>(w_sofs);
        auto t_src = std::make_shared<ScriptedSofSource>(t_sofs);
        cam::kmd_sync::FrameSyncConfig scfg{};
        scfg.sync_window_ms = 12;
        cam::kmd_sync::FrameSyncEngine pll_eng(w_src, t_src, scfg);
        cam::domain::CameraProfile wp{};
        wp.id = cam::domain::CameraId::WIDE;
        wp.width = 64; wp.height = 36; wp.fps = 60;
        cam::domain::CameraProfile tp = wp;
        tp.id = cam::domain::CameraId::TELE;
        REQUIRE(CAM_SUCCEEDED(pll_eng.Configure(wp, tp)));
        REQUIRE(CAM_SUCCEEDED(pll_eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
        REQUIRE(CAM_SUCCEEDED(pll_eng.Start()));
        int matched = 0;
        for (int i = 0; i < 6; ++i) {
            std::shared_ptr<cam::domain::SyncedDualFrame> sf;
            if (CAM_SUCCEEDED(pll_eng.PopReadySyncedFrame(250, sf)) && sf && !sf->degraded) {
                ++matched;
            }
        }
        const auto pst = pll_eng.GetStats();
        pll_eng.Stop();
        REQUIRE(matched == 6);
        REQUIRE(pst.wide_queue_drops == 0);
        REQUIRE(pst.tele_queue_drops == 0);

        // 31b. 3A Sync OFF -> MASTER_SLAVE_ALL preserves learned optical sens_ratio AND smoothly slews exposure!
        struct MockReLockSource : public cam::ports::ICameraSource {
            CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
            CamResult Close() override { return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return true; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
            bool Supports3AControl() const override { return true; }
            cam::domain::Sensor3ACapability Get3ACapability() const override {
                cam::domain::Sensor3ACapability c{};
                c.supports_hw_ae = true;
                c.supports_hw_awb = true;
                c.min_exp_ns = 100000ULL;
                c.max_exp_ns = 16170000ULL;
                c.min_gain = 1.0f;
                c.max_gain = 10.625f;
                c.min_isp_gain = 1.0f;
                c.max_isp_gain = 8.0f;
                return c;
            }
            CamResult Apply3AControl(const cam::domain::Sensor3AControl& c) override {
                last_ctrl = c;
                return CAM_RESULT_SUCCESS;
            }
            cam::domain::Sensor3AControl last_ctrl{};
        };
        auto relock_src = std::make_shared<MockReLockSource>();
        cam::application::ThreeASyncController rl_ctrl(relock_src, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
        rl_ctrl.SetMaxSlewEvPerStep(0.35f);

        cam::domain::SyncedDualFrame f{};
        f.wide.valid = true; f.tele.valid = true;
        f.wide.meta.exposure_ns = 10000000ULL; f.wide.meta.analog_gain = 10.625f; f.wide.meta.isp_digital_gain = 1.0f;
        f.wide.meta.awb_valid = true; f.wide.meta.awb_gains[0] = 1.4f; f.wide.meta.awb_gains[1] = 1.0f;
        f.wide.meta.awb_gains[2] = 1.0f; f.wide.meta.awb_gains[3] = 1.2f;
        f.tele.meta = f.wide.meta;
        cam::application::ThreeASyncDecision d{};
        // Initial lock
        REQUIRE(CAM_SUCCEEDED(rl_ctrl.ComputeMasterDecision(f, d)));
        REQUIRE(d.should_apply_hw);
        REQUIRE(CAM_SUCCEEDED(rl_ctrl.ApplySlaveControl(d)));
        // Toggle OFF -> unlock
        REQUIRE(CAM_SUCCEEDED(rl_ctrl.SetMode(cam::domain::ThreeASyncMode::OFF)));
        REQUIRE(CAM_SUCCEEDED(rl_ctrl.ComputeMasterDecision(f, d)));
        REQUIRE(d.should_apply_hw && !d.target_ctrl.manual_ae);
        REQUIRE(CAM_SUCCEEDED(rl_ctrl.ApplySlaveControl(d)));
        // Simulate Tele auto-AE dropping to 5ms, gain=4x while OFF; re-lock must slew-damp instead of 1-frame jump!
        f.tele.meta.exposure_ns = 5000000ULL;
        f.tele.meta.analog_gain = 4.0f;
        REQUIRE(CAM_SUCCEEDED(rl_ctrl.SetMode(cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL)));
        REQUIRE(CAM_SUCCEEDED(rl_ctrl.ComputeMasterDecision(f, d)));
        REQUIRE(d.should_apply_hw && d.target_ctrl.manual_ae);
        const double applied_et = static_cast<double>(d.target_ctrl.exposure_ns) *
                                  static_cast<double>(d.target_ctrl.analog_gain) *
                                  static_cast<double>(d.target_ctrl.isp_digital_gain);
        const double tele_et = 5000000.0 * 4.0;
        const double wide_et = 10000000.0 * 10.625;
        // Must be slew-clamped between tele_et and wide_et (<= tele_et * 2^0.35 + eps)
        REQUIRE(applied_et < wide_et * 0.5);
        REQUIRE(applied_et <= tele_et * std::exp2(0.36));
    }

    // 32. Multi-Format Compatibility (NV12/NV21/I420/BGRX/RGBA/BGR + RAW10 safety + Mode/Aspect Selection)
    {
        // 32a. PixelFormat string parsing & round-trip
        cam::domain::PixelFormat pf = cam::domain::PixelFormat::NV12;
        REQUIRE(cam::domain::ParsePixelFormatStr("nv12", pf) && pf == cam::domain::PixelFormat::NV12);
        REQUIRE(cam::domain::ParsePixelFormatStr("NV21", pf) && pf == cam::domain::PixelFormat::NV21);
        REQUIRE(cam::domain::ParsePixelFormatStr("i420", pf) && pf == cam::domain::PixelFormat::I420);
        REQUIRE(cam::domain::ParsePixelFormatStr("YUV420", pf) && pf == cam::domain::PixelFormat::I420);
        REQUIRE(cam::domain::ParsePixelFormatStr("bgrx", pf) && pf == cam::domain::PixelFormat::BGRX);
        REQUIRE(cam::domain::ParsePixelFormatStr("BGRA", pf) && pf == cam::domain::PixelFormat::BGRX);
        REQUIRE(cam::domain::ParsePixelFormatStr("rgba", pf) && pf == cam::domain::PixelFormat::RGBA);
        REQUIRE(cam::domain::ParsePixelFormatStr("RGBX", pf) && pf == cam::domain::PixelFormat::RGBA);
        REQUIRE(cam::domain::ParsePixelFormatStr("bgr", pf) && pf == cam::domain::PixelFormat::BGR);
        REQUIRE(cam::domain::ParsePixelFormatStr("RAW10", pf) && pf == cam::domain::PixelFormat::RAW10);
        REQUIRE(!cam::domain::ParsePixelFormatStr("JPEG", pf));
        REQUIRE(!cam::domain::ParsePixelFormatStr("", pf));
        REQUIRE(std::string(cam::domain::PixelFormatToStr(cam::domain::PixelFormat::NV21)) == "NV21");
        REQUIRE(std::string(cam::domain::PixelFormatToStr(cam::domain::PixelFormat::I420)) == "I420");
        REQUIRE(std::string(cam::domain::PixelFormatToStr(cam::domain::PixelFormat::RGBA)) == "RGBA");

        // 32b. Helper to build valid synthetic frames in any of the 6 color formats
        auto make_color_frame = [](cam::domain::PixelFormat fmt, int w, int h,
                                   uint8_t y_val, uint8_t u_val, uint8_t v_val) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = fmt;
            fb.width = w;
            fb.height = h;
            if (fmt == cam::domain::PixelFormat::NV12 || fmt == cam::domain::PixelFormat::NV21) {
                fb.stride = w;
                fb.uv_stride = w;
                fb.channels = 1;
                fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
                std::memset(fb.data.data(), y_val, static_cast<size_t>(w) * static_cast<size_t>(h));
                uint8_t* uv = fb.data.data() + static_cast<size_t>(w) * static_cast<size_t>(h);
                for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h) / 2U; i += 2) {
                    uv[i] = (fmt == cam::domain::PixelFormat::NV12) ? u_val : v_val;
                    uv[i + 1] = (fmt == cam::domain::PixelFormat::NV12) ? v_val : u_val;
                }
            } else if (fmt == cam::domain::PixelFormat::I420) {
                fb.stride = w;
                fb.uv_stride = w / 2;
                fb.v_stride = w / 2;
                fb.channels = 1;
                const size_t y_sz = static_cast<size_t>(w) * static_cast<size_t>(h);
                const size_t c_sz = y_sz / 4U;
                fb.data.resize(y_sz + 2U * c_sz);
                std::memset(fb.data.data(), y_val, y_sz);
                std::memset(fb.data.data() + y_sz, u_val, c_sz);
                std::memset(fb.data.data() + y_sz + c_sz, v_val, c_sz);
            } else if (fmt == cam::domain::PixelFormat::BGR) {
                fb.stride = w * 3;
                fb.channels = 3;
                fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U);
                for (size_t i = 0; i < fb.data.size(); i += 3) {
                    fb.data[i] = y_val;
                    fb.data[i + 1] = y_val;
                    fb.data[i + 2] = y_val;
                }
            } else {
                fb.stride = w * 4;
                fb.channels = 4;
                fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4U);
                for (size_t i = 0; i < fb.data.size(); i += 4) {
                    fb.data[i] = y_val;
                    fb.data[i + 1] = y_val;
                    fb.data[i + 2] = y_val;
                    fb.data[i + 3] = 255;
                }
            }
            return fb;
        };

        const cam::domain::PixelFormat all_color_fmts[6] = {
            cam::domain::PixelFormat::NV12,
            cam::domain::PixelFormat::NV21,
            cam::domain::PixelFormat::I420,
            cam::domain::PixelFormat::BGRX,
            cam::domain::PixelFormat::RGBA,
            cam::domain::PixelFormat::BGR,
        };
        cam::adapters::outbound::OpenCvFrameComposer comp(75);
        for (auto fmt : all_color_fmts) {
            auto fb = make_color_frame(fmt, 320, 240, 128, 128, 128);
            REQUIRE(fb.HasValidPixels());
            REQUIRE(fb.ExpectedBytes() == fb.data.size());
            if (fmt == cam::domain::PixelFormat::I420) {
                REQUIRE(fb.UPlane() == fb.data.data() + 320U * 240U);
                REQUIRE(fb.VPlane() == fb.data.data() + 320U * 240U + 320U * 240U / 4U);
            }

            // Composer encodes single, dual, and native-dual JPEG cleanly for all 6 formats
            std::vector<uint8_t> jpg1, jpg2, jpg3;
            REQUIRE(CAM_SUCCEEDED(comp.EncodeSingleJpeg(fb, "FMT_TEST", 30.0, 160, 120, jpg1)));
            REQUIRE(jpg1.size() > 200U && jpg1[0] == 0xFF && jpg1[1] == 0xD8);
            REQUIRE(CAM_SUCCEEDED(comp.ComposeDualJpeg(fb, fb, 30.0, 30.0, 160, 120, jpg2)));
            REQUIRE(jpg2.size() > 200U);
            REQUIRE(CAM_SUCCEEDED(comp.ComposeNativeDualJpeg(fb, fb, 80, jpg3)));
            REQUIRE(jpg3.size() > 200U);

            // SceneAnalyzer evaluates all 6 formats without failing
            cam::application::SceneAnalyzer sa_fmt;
            cam::application::SceneEvalAction act_fmt{};
            REQUIRE(CAM_SUCCEEDED(sa_fmt.Evaluate(fb, &act_fmt, true)));
            REQUIRE(sa_fmt.GetState().metrics.mean_y > 100.0f && sa_fmt.GetState().metrics.mean_y < 150.0f);

            // YuvFileStorage saves exact byte count & format sidecar for all 6 formats
            const std::string out_path = std::string("/tmp/cam_test_fmt_") +
                                         cam::domain::PixelFormatToStr(fmt) + ".bin";
            REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::YuvFileStorage::SaveFrameNv12(fb, out_path)));
            std::ifstream raw_ifs(out_path, std::ios::binary | std::ios::ate);
            REQUIRE(raw_ifs.is_open());
            REQUIRE(static_cast<size_t>(raw_ifs.tellg()) == fb.ExpectedBytes());
            std::ifstream meta_ifs(out_path + ".meta.txt");
            REQUIRE(meta_ifs.is_open());
            std::string meta_txt((std::istreambuf_iterator<char>(meta_ifs)),
                                 std::istreambuf_iterator<char>());
            REQUIRE(meta_txt.find(std::string("format=") + cam::domain::PixelFormatToStr(fmt)) !=
                    std::string::npos);
            (void)std::remove(out_path.c_str());
            (void)std::remove((out_path + ".meta.txt").c_str());
        }

        // Safe RAW10 preview path must NOT read out of bounds (stride = width*2)
        cam::domain::FrameBuffer raw10_fb{};
        raw10_fb.valid = true;
        raw10_fb.format = cam::domain::PixelFormat::RAW10;
        raw10_fb.width = 160;
        raw10_fb.height = 120;
        raw10_fb.stride = 320;
        raw10_fb.data.resize(320U * 120U, 0x02);
        REQUIRE(raw10_fb.HasValidPixels());
        std::vector<uint8_t> raw_jpg;
        REQUIRE(CAM_SUCCEEDED(comp.EncodeSingleJpeg(raw10_fb, "RAW10", 21.0, 160, 120, raw_jpg)));
        REQUIRE(raw_jpg.size() > 200U);

        // 32c. Sensor mode selection (IMX219 mode table: 8MP@21, 3280x1848@28, 1920x1080@30, 1640x1232@30, 1280x720@60)
        using Cand = cam::adapters::outbound::LibArgusSource::SensorModeCandidate;
        std::vector<Cand> imx219_modes = {
            {3280, 2464, 47619048ULL, 500000000ULL},  // 0: 4:3 8MP @ 21fps
            {3280, 1848, 35714286ULL, 500000000ULL},  // 1: 16:9 @ 28fps
            {1920, 1080, 33333333ULL, 500000000ULL},  // 2: 16:9 1080p @ 30fps
            {1640, 1232, 33333333ULL, 500000000ULL},  // 3: 4:3 @ 30fps
            {1280,  720, 16666667ULL, 500000000ULL},  // 4: 16:9 720p @ 60fps
        };
        REQUIRE(cam::adapters::outbound::LibArgusSource::SelectBestSensorModeIndex(
                    imx219_modes, 1280, 720, 60) == 4);
        REQUIRE(cam::adapters::outbound::LibArgusSource::SelectBestSensorModeIndex(
                    imx219_modes, 1640, 1232, 30) == 3);
        REQUIRE(cam::adapters::outbound::LibArgusSource::SelectBestSensorModeIndex(
                    imx219_modes, 1920, 1080, 30) == 2);
        REQUIRE(cam::adapters::outbound::LibArgusSource::SelectBestSensorModeIndex(
                    imx219_modes, 3280, 2464, 21) == 0);
        // 4:3 downscaled request (800x600@30) picks 4:3 1640x1232 (mode 3), NOT 16:9 1280x720!
        REQUIRE(cam::adapters::outbound::LibArgusSource::SelectBestSensorModeIndex(
                    imx219_modes, 800, 600, 30) == 3);
        // Empty mode list returns -1
        REQUIRE(cam::adapters::outbound::LibArgusSource::SelectBestSensorModeIndex(
                    {}, 1280, 720, 60) == -1);

        // 32d. Aspect-preserving preview tile sizing NEVER inflates past 640x360!
        int tw = 0, th = 0;
        cam::application::DualCameraService::ComputePreviewTileSize(1280, 720, 640, 360, tw, th);
        REQUIRE(tw == 640 && th == 360);
        cam::application::DualCameraService::ComputePreviewTileSize(1920, 1080, 640, 360, tw, th);
        REQUIRE(tw == 640 && th == 360);
        cam::application::DualCameraService::ComputePreviewTileSize(1640, 1232, 640, 360, tw, th);
        REQUIRE(tw == 480 && th == 360);
        cam::application::DualCameraService::ComputePreviewTileSize(3280, 2464, 640, 360, tw, th);
        REQUIRE(tw == 480 && th == 360);
        cam::application::DualCameraService::ComputePreviewTileSize(1080, 1080, 640, 360, tw, th);
        REQUIRE(tw == 360 && th == 360);
    }

    // 33. FPS-Adaptive FrameSyncEngine (30fps/21fps window & period adaptation + 60fps zero regression)
    {
        struct AdaptiveFpsMockSource final : public cam::ports::ICameraSource {
            std::vector<uint64_t> sofs;
            uint64_t frame_dur_ns;
            int active_fps;
            size_t idx{0};
            bool open_{false};
            cam::domain::CameraProfile prof_{};

            AdaptiveFpsMockSource(std::vector<uint64_t> s, uint64_t dur_ns, int eff_fps)
                : sofs(std::move(s)), frame_dur_ns(dur_ns), active_fps(eff_fps) {}

            CamResult Open(const cam::domain::CameraProfile& p) override {
                prof_ = p;
                prof_.fps = active_fps;
                open_ = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (idx >= sofs.size()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    return CAM_RESULT_E_TIMEOUT;
                }
                out.valid = true;
                out.seq = idx + 1;
                out.width = prof_.width;
                out.height = prof_.height;
                out.format = prof_.pixel_format;
                out.sof_ts_us = sofs[idx];
                out.eof_ts_us = sofs[idx] + 2000ULL;
                out.meta.frame_duration_ns = frame_dur_ns;
                ++idx;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                return CAM_RESULT_SUCCESS;
            }
        };

        // 33a. 21fps (period ~47.62ms): +22ms inter-camera phase delta (which exceeds 60fps 12ms window!)
        //      MUST lock cleanly with 0 drops when effective FPS is 21fps!
        const uint64_t base21 = 20000000ULL;
        const uint64_t P21 = 47619ULL;
        std::vector<uint64_t> w21 = {base21 + 0 * P21, base21 + 1 * P21, base21 + 2 * P21, base21 + 3 * P21};
        std::vector<uint64_t> t21 = {
            base21 + 0 * P21 + 22000ULL,
            base21 + 1 * P21 + 22000ULL,
            base21 + 2 * P21 + 22000ULL,
            base21 + 3 * P21 + 22000ULL,
        };
        auto w_src21 = std::make_shared<AdaptiveFpsMockSource>(w21, 47619048ULL, 21);
        auto t_src21 = std::make_shared<AdaptiveFpsMockSource>(t21, 47619048ULL, 21);
        cam::kmd_sync::FrameSyncEngine eng21(w_src21, t_src21);
        cam::domain::CameraProfile p_req{};
        p_req.id = cam::domain::CameraId::WIDE;
        p_req.width = 3280; p_req.height = 2464; p_req.fps = 60;  // Requested 60, sensor clamps to 21!
        cam::domain::CameraProfile p_req_t = p_req;
        p_req_t.id = cam::domain::CameraId::TELE;
        REQUIRE(CAM_SUCCEEDED(eng21.Configure(p_req, p_req_t)));
        REQUIRE(CAM_SUCCEEDED(eng21.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
        REQUIRE(CAM_SUCCEEDED(eng21.Start()));
        int matched21 = 0;
        for (int i = 0; i < 4; ++i) {
            std::shared_ptr<cam::domain::SyncedDualFrame> sf;
            if (CAM_SUCCEEDED(eng21.PopReadySyncedFrame(250, sf)) && sf && !sf->degraded) {
                ++matched21;
            }
        }
        const uint64_t eff_p21 = eng21.GetEffectivePeriodUs();
        const auto st21 = eng21.GetStats();
        (void)eng21.Stop();
        REQUIRE(eff_p21 >= 47000ULL && eff_p21 <= 48000ULL);
        REQUIRE(matched21 == 4);
        REQUIRE(st21.sync_locked);
        REQUIRE(st21.wide_queue_drops == 0U);
        REQUIRE(st21.tele_queue_drops == 0U);

        // 33b. 60fps path zero regression: effective period stays ~16667us and a +22ms 1-frame slip IS dropped!
        const uint64_t base60 = 30000000ULL;
        const uint64_t P60 = 16667ULL;
        std::vector<uint64_t> w60 = {base60 + 0 * P60, base60 + 1 * P60, base60 + 2 * P60};
        std::vector<uint64_t> t60 = {base60 + 0 * P60 + 22000ULL, base60 + 1 * P60 + 22000ULL, base60 + 2 * P60 + 22000ULL};
        auto w_src60 = std::make_shared<AdaptiveFpsMockSource>(w60, 16666667ULL, 60);
        auto t_src60 = std::make_shared<AdaptiveFpsMockSource>(t60, 16666667ULL, 60);
        cam::kmd_sync::FrameSyncEngine eng60(w_src60, t_src60);
        cam::domain::CameraProfile p60{};
        p60.id = cam::domain::CameraId::WIDE;
        p60.width = 1280; p60.height = 720; p60.fps = 60;
        cam::domain::CameraProfile p60_t = p60;
        p60_t.id = cam::domain::CameraId::TELE;
        REQUIRE(CAM_SUCCEEDED(eng60.Configure(p60, p60_t)));
        REQUIRE(CAM_SUCCEEDED(eng60.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
        REQUIRE(CAM_SUCCEEDED(eng60.Start()));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const uint64_t eff_p60 = eng60.GetEffectivePeriodUs();
        const auto st60 = eng60.GetStats();
        (void)eng60.Stop();
        REQUIRE(eff_p60 >= 16500ULL && eff_p60 <= 16700ULL);
        // At 60fps, W[0] is 22ms behind T[0], so W[0] MUST be dropped and W[1] pairs with T[0] (~+5.3ms)!
        REQUIRE(st60.wide_queue_drops >= 1U);

        // 33c. 30fps (1640x1232 / 1920x1080, period ~33.33ms): +15ms phase delta locks cleanly with 0 drops
        const uint64_t base30 = 40000000ULL;
        const uint64_t P30 = 33333ULL;
        std::vector<uint64_t> w30 = {base30 + 0 * P30, base30 + 1 * P30, base30 + 2 * P30};
        std::vector<uint64_t> t30 = {
            base30 + 0 * P30 + 15000ULL,
            base30 + 1 * P30 + 15000ULL,
            base30 + 2 * P30 + 15000ULL,
        };
        auto w_src30 = std::make_shared<AdaptiveFpsMockSource>(w30, 33333333ULL, 30);
        auto t_src30 = std::make_shared<AdaptiveFpsMockSource>(t30, 33333333ULL, 30);
        cam::kmd_sync::FrameSyncEngine eng30(w_src30, t_src30);
        cam::domain::CameraProfile p30{};
        p30.id = cam::domain::CameraId::WIDE;
        p30.width = 1640; p30.height = 1232; p30.fps = 30;
        cam::domain::CameraProfile p30_t = p30;
        p30_t.id = cam::domain::CameraId::TELE;
        REQUIRE(CAM_SUCCEEDED(eng30.Configure(p30, p30_t)));
        REQUIRE(CAM_SUCCEEDED(eng30.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
        REQUIRE(CAM_SUCCEEDED(eng30.Start()));
        int matched30 = 0;
        for (int i = 0; i < 3; ++i) {
            std::shared_ptr<cam::domain::SyncedDualFrame> sf;
            if (CAM_SUCCEEDED(eng30.PopReadySyncedFrame(250, sf)) && sf && !sf->degraded) {
                ++matched30;
            }
        }
        const uint64_t eff_p30 = eng30.GetEffectivePeriodUs();
        const auto st30 = eng30.GetStats();
        (void)eng30.Stop();
        REQUIRE(eff_p30 >= 33000ULL && eff_p30 <= 33700ULL);
        REQUIRE(matched30 == 3);
        REQUIRE(st30.sync_locked);
        REQUIRE(st30.wide_queue_drops == 0U);
        REQUIRE(st30.tele_queue_drops == 0U);
    }

    // 34. Adaptive NvBuf Ring Capacity & Multi-Format BufferQ / ByteBufferPool Strategy
    {
        using Fmt = cam::domain::PixelFormat;
        // <=2.1MP YUV420 preserves exact kNvBufRingSize=8 (zero ZSL/Preview/Video overflow stalls)
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1280, 720, Fmt::NV12) == 8U);
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1280, 720, Fmt::NV21) == 8U);
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1280, 720, Fmt::I420) == 8U);
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1640, 1232, Fmt::NV12) == 8U);
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1920, 1080, Fmt::NV12) == 8U);
        // >2.1MP YUV420 (8MP 3280x2464 ~12.1MB/frame) caps ring to 3 slots (<=38MB budget/cam)
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(3280, 2464, Fmt::NV12) == 3U);
        // 4Bpp (BGRX/RGBA) & 3Bpp (BGR) adaptively scale into [3..4] slots
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1280, 720, Fmt::BGRX) == 4U);
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1280, 720, Fmt::RGBA) == 4U);
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(3280, 2464, Fmt::RGBA) == 3U);
        REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(1920, 1080, Fmt::BGR) == 4U);

        // ByteBufferPool seamlessly grows and recycles buffers across NV12 -> BGRX size transitions
        cam::core::ByteBufferPool pool(4);
        const size_t nv12_sz = 1280U * 720U * 3U / 2U;
        const size_t bgrx_sz = 1280U * 720U * 4U;
        pool.Prewarm(2, nv12_sz);
        auto b1 = pool.Acquire(nv12_sz);
        REQUIRE(b1.size() == nv12_sz);
        pool.Release(std::move(b1));
        auto b2 = pool.Acquire(bgrx_sz);
        REQUIRE(b2.size() == bgrx_sz && b2.capacity() >= bgrx_sz);
        pool.Release(std::move(b2));
        const auto pst = pool.GetStats();
        REQUIRE(pst.hits == 2U && pst.returns == 2U && pst.pooled_now == 2U);

        // BufferQueue drop-oldest preserves latest multi-format frame under backpressure
        cam::core::BufferQueue<cam::domain::FrameBuffer> fmt_bq(2, "MultiFmtTestQ");
        cam::domain::FrameBuffer qf1{}; qf1.seq = 1; qf1.format = Fmt::NV12;
        cam::domain::FrameBuffer qf2{}; qf2.seq = 2; qf2.format = Fmt::NV21;
        cam::domain::FrameBuffer qf3{}; qf3.seq = 3; qf3.format = Fmt::RGBA;
        REQUIRE(CAM_SUCCEEDED(fmt_bq.PushDropOldest(std::move(qf1))));
        REQUIRE(CAM_SUCCEEDED(fmt_bq.PushDropOldest(std::move(qf2))));
        REQUIRE(CAM_SUCCEEDED(fmt_bq.PushDropOldest(std::move(qf3))));
        REQUIRE(fmt_bq.DropCount() == 1U);
        cam::domain::FrameBuffer popped{};
        REQUIRE(CAM_SUCCEEDED(fmt_bq.PopWait(popped, 50)));
        REQUIRE(popped.seq == 2U && popped.format == Fmt::NV21);
        REQUIRE(CAM_SUCCEEDED(fmt_bq.PopWait(popped, 50)));
        REQUIRE(popped.seq == 3U && popped.format == Fmt::RGBA);
    }

    // 35. apps/preview_app CLI/Config Resolution + DualCameraService::ReconfigureFormat + HTTP /format
    {
        // 35a. CLI parsing: defaults, explicit flags, --resolution, --format/--pixel-format aliases, errors
        {
            const char* argv_def[] = {"camera_preview_app"};
            cam::app::AppCliOptions opts{};
            std::string err;
            REQUIRE(CAM_SUCCEEDED(cam::app::ParseAppCliArgs(1, argv_def, opts, err)));
            REQUIRE(opts.port == 8080 && opts.width == 1280 && opts.height == 720 && opts.fps == 30);
            REQUIRE(opts.pixel_format == cam::domain::PixelFormat::NV12);
            REQUIRE(!opts.width_set && !opts.height_set && !opts.fps_set && !opts.pixel_format_set);
        }
        {
            const char* argv_full[] = {
                "camera_preview_app", "--port", "9090", "--resolution", "1640x1232",
                "--fps", "30", "--format", "yuv420", "--backend", "argus", "--console-log"
            };
            cam::app::AppCliOptions opts{};
            std::string err;
            REQUIRE(CAM_SUCCEEDED(cam::app::ParseAppCliArgs(
                static_cast<int>(sizeof(argv_full) / sizeof(argv_full[0])), argv_full, opts, err)));
            REQUIRE(opts.port == 9090 && opts.width == 1640 && opts.height == 1232 && opts.fps == 30);
            REQUIRE(opts.pixel_format == cam::domain::PixelFormat::I420);
            REQUIRE(opts.width_set && opts.height_set && opts.fps_set && opts.pixel_format_set);
            REQUIRE(opts.console_log);
        }
        {
            const char* argv_pf[] = {"camera_preview_app", "--pixel-format", "bgra"};
            cam::app::AppCliOptions opts{};
            std::string err;
            REQUIRE(CAM_SUCCEEDED(cam::app::ParseAppCliArgs(3, argv_pf, opts, err)));
            REQUIRE(opts.pixel_format == cam::domain::PixelFormat::BGRX);
            REQUIRE(opts.pixel_format_set);
        }
        {
            const char* argv_help[] = {"camera_preview_app", "--help"};
            cam::app::AppCliOptions opts{};
            std::string err;
            REQUIRE(CAM_SUCCEEDED(cam::app::ParseAppCliArgs(2, argv_help, opts, err)));
            REQUIRE(opts.show_help);
        }
        // Invalid CLI inputs must fail with non-empty error description
        {
            const char* bad_raw10[] = {"camera_preview_app", "--format", "RAW10"};
            const char* bad_fmt[]   = {"camera_preview_app", "--format", "MJPEG"};
            const char* bad_odd[]   = {"camera_preview_app", "--width", "1281"};
            const char* bad_res[]   = {"camera_preview_app", "--resolution", "1280"};
            const char* bad_fps[]   = {"camera_preview_app", "--fps", "0"};
            const char* bad_port[]  = {"camera_preview_app", "--port", "70000"};
            const char* bad_bknd[]  = {"camera_preview_app", "--backend", "v4l2"};
            const char* bad_flag[]  = {"camera_preview_app", "--unknown-flag"};
            const char* miss_val[]  = {"camera_preview_app", "--format"};
            cam::app::AppCliOptions opts{};
            std::string err;
            REQUIRE(cam::app::ParseAppCliArgs(3, bad_raw10, opts, err) == CAM_RESULT_E_NOT_SUPPORTED && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(3, bad_fmt, opts, err)) && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(3, bad_odd, opts, err)) && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(3, bad_res, opts, err)) && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(3, bad_fps, opts, err)) && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(3, bad_port, opts, err)) && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(3, bad_bknd, opts, err)) && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(2, bad_flag, opts, err)) && !err.empty());
            REQUIRE(CAM_FAILED(cam::app::ParseAppCliArgs(2, miss_val, opts, err)) && !err.empty());
            REQUIRE(cam::app::FormatAppUsage("camera_preview_app").find("--format") != std::string::npos);
            REQUIRE(cam::app::FormatAppUsage("camera_preview_app").find("--resolution") != std::string::npos);
        }

        // 35b. Config loading & CLI-over-Config precedence
        {
            cam::domain::OverrideSettings cfg{};
            REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
                "captureWidth=1640;captureHeight=1232;captureFps=30;pixelFormat=NV21;", cfg)));
            REQUIRE(cfg.capture_width == 1640 && cfg.capture_height == 1232 && cfg.capture_fps == 30);
            REQUIRE(cfg.has_pixel_format && cfg.pixel_format == cam::domain::PixelFormat::NV21);

            // Without CLI flags, config overrides take effect
            cam::app::AppCliOptions opts_cfg{};
            std::string err;
            REQUIRE(CAM_SUCCEEDED(cam::app::ResolveCaptureFormatWithConfig(opts_cfg, cfg, err)));
            REQUIRE(opts_cfg.width == 1640 && opts_cfg.height == 1232 && opts_cfg.fps == 30);
            REQUIRE(opts_cfg.pixel_format == cam::domain::PixelFormat::NV21);

            // Explicit CLI flags strictly win over config values
            const char* argv_ovr[] = {"camera_preview_app", "--fps", "60", "--format", "RGBA"};
            cam::app::AppCliOptions opts_cli{};
            REQUIRE(CAM_SUCCEEDED(cam::app::ParseAppCliArgs(5, argv_ovr, opts_cli, err)));
            REQUIRE(CAM_SUCCEEDED(cam::app::ResolveCaptureFormatWithConfig(opts_cli, cfg, err)));
            REQUIRE(opts_cli.width == 1640 && opts_cli.height == 1232);  // From config
            REQUIRE(opts_cli.fps == 60);                                 // CLI wins
            REQUIRE(opts_cli.pixel_format == cam::domain::PixelFormat::RGBA);  // CLI wins

            // Invalid config format (RAW10) rejected cleanly
            cam::domain::OverrideSettings bad_cfg{};
            bad_cfg.has_pixel_format = true;
            bad_cfg.pixel_format = cam::domain::PixelFormat::RAW10;
            cam::app::AppCliOptions opts_bad{};
            REQUIRE(cam::app::ResolveCaptureFormatWithConfig(opts_bad, bad_cfg, err) ==
                    CAM_RESULT_E_NOT_SUPPORTED);
        }

        // 35c. Socket-free HTTP /format query, full/partial/mode switch, validation errors & rollback
        struct MockFormatSource final : public cam::ports::ICameraSource {
            bool fail_next_open{false};
            bool open_{false};
            cam::domain::CameraProfile active_{};
            size_t ring_cap_{6};
            std::vector<cam::domain::SensorModeInfo> modes_{
                {0, 3280, 2464, 2.0, 21.0, 10},
                {1, 1280,  720, 2.0, 60.0, 10},
                {2, 1640, 1232, 2.0, 30.0, 10},
            };

            MockFormatSource() {
                active_.width = 0; active_.height = 0; active_.fps = 0;
            }
            CamResult Open(const cam::domain::CameraProfile& p) override {
                if (fail_next_open) {
                    fail_next_open = false;
                    open_ = false;
                    return CAM_RESULT_E_IO;
                }
                active_ = p;
                ring_cap_ = cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(
                    p.width, p.height, p.pixel_format);
                open_ = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (!open_) return CAM_RESULT_E_NOT_READY;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                out.valid = true;
                out.camera_id = active_.id;
                out.width = active_.width;
                out.height = active_.height;
                out.format = active_.pixel_format;
                out.seq = ++seq_;
                out.sof_ts_us = 1000000ULL + seq_ * 16667ULL;
                out.eof_ts_us = out.sof_ts_us + 1000ULL;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            cam::domain::CameraProfile GetActiveProfile() const override { return active_; }
            std::vector<cam::domain::SensorModeInfo> GetSupportedModes() const override { return modes_; }
            std::vector<cam::domain::PixelFormat> GetSupportedPixelFormats() const override {
                return {
                    cam::domain::PixelFormat::NV12, cam::domain::PixelFormat::NV21,
                    cam::domain::PixelFormat::I420, cam::domain::PixelFormat::BGRX,
                    cam::domain::PixelFormat::RGBA, cam::domain::PixelFormat::BGR,
                };
            }
            size_t GetActiveRingCapacity() const override { return ring_cap_; }
            uint64_t seq_{0};
        };

        auto w_fmt = std::make_shared<MockFormatSource>();
        auto t_fmt = std::make_shared<MockFormatSource>();
        auto cfg_fmt = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            "/home/aa/Camera/config/cam_override_settings.txt");
        cam::application::DualCameraService svc_fmt(
            w_fmt, t_fmt, cfg_fmt, std::make_shared<MockKmdControl>(),
            std::make_shared<MockComposer>(), "/tmp/cam_test_fmt_svc", 4);
        cam::domain::CameraProfile wp_f{cam::domain::CameraId::WIDE, 0, 1280, 720, 60, "WIDE"};
        cam::domain::CameraProfile tp_f{cam::domain::CameraId::TELE, 1, 1280, 720, 60, "TELE"};
        REQUIRE(CAM_SUCCEEDED(svc_fmt.Initialize(wp_f, tp_f)));
        REQUIRE(CAM_SUCCEEDED(svc_fmt.Start()));

        int http_status = 0;
        std::string json_body;

        // Query current format + supported modes & pixel formats
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format", http_status, json_body);
        REQUIRE(http_status == 200);
        REQUIRE(json_body.find("\"result\":\"SUCCESS\"") != std::string::npos);
        REQUIRE(json_body.find("\"switched\":false") != std::string::npos);
        REQUIRE(json_body.find("\"width\":1280") != std::string::npos);
        REQUIRE(json_body.find("\"height\":720") != std::string::npos);
        REQUIRE(json_body.find("\"fps\":60") != std::string::npos);
        REQUIRE(json_body.find("\"pixelFormat\":\"NV12\"") != std::string::npos);
        REQUIRE(json_body.find("\"supportedModes\":[") != std::string::npos);
        REQUIRE(json_body.find("\"modeIndex\":0") != std::string::npos);
        REQUIRE(json_body.find("\"supportedPixelFormats\":[\"NV12\",\"NV21\",\"I420\",\"BGRX\",\"RGBA\",\"BGR\"]") !=
                std::string::npos);

        // Full switch: 1640x1232 @ 30fps NV21
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?width=1640&height=1232&fps=30&fmt=NV21", http_status, json_body);
        REQUIRE(http_status == 200);
        REQUIRE(json_body.find("\"result\":\"SUCCESS\"") != std::string::npos);
        REQUIRE(json_body.find("\"switched\":true") != std::string::npos);
        REQUIRE(json_body.find("\"width\":1640") != std::string::npos);
        REQUIRE(json_body.find("\"height\":1232") != std::string::npos);
        REQUIRE(json_body.find("\"fps\":30") != std::string::npos);
        REQUIRE(json_body.find("\"pixelFormat\":\"NV21\"") != std::string::npos);
        const auto st_after = svc_fmt.GetFormatStatus();
        REQUIRE(st_after.wide_active.width == 1640 && st_after.wide_active.height == 1232);
        REQUIRE(st_after.wide_active.fps == 30 && st_after.wide_active.pixel_format == cam::domain::PixelFormat::NV21);
        REQUIRE(st_after.wide_ring_capacity == 8U);
        const auto streams_after = svc_fmt.GetStreamStatuses();
        REQUIRE(!streams_after.empty() && streams_after[0].format == cam::domain::PixelFormat::NV21);

        // Idempotent switch to identical format succeeds with switched=false
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?width=1640&height=1232&fps=30&fmt=NV21", http_status, json_body);
        REQUIRE(http_status == 200);
        REQUIRE(json_body.find("\"result\":\"SUCCESS\"") != std::string::npos);
        REQUIRE(json_body.find("\"switched\":false") != std::string::npos);

        // Partial switch: pixel format only -> RGBA (preserves 1640x1232@30, ring scales to 4)
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?fmt=rgba", http_status, json_body);
        REQUIRE(http_status == 200);
        REQUIRE(json_body.find("\"pixelFormat\":\"RGBA\"") != std::string::npos);
        REQUIRE(json_body.find("\"width\":1640") != std::string::npos);
        REQUIRE(svc_fmt.GetFormatStatus().wide_ring_capacity == 4U);

        // Shorthand res= + format= switch -> 3280x2464@21 I420 (ring scales to 3)
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?res=3280x2464&fps=21&format=I420", http_status, json_body);
        REQUIRE(http_status == 200);
        REQUIRE(json_body.find("\"width\":3280") != std::string::npos);
        REQUIRE(json_body.find("\"height\":2464") != std::string::npos);
        REQUIRE(json_body.find("\"fps\":21") != std::string::npos);
        REQUIRE(json_body.find("\"pixelFormat\":\"I420\"") != std::string::npos);
        REQUIRE(svc_fmt.GetFormatStatus().wide_ring_capacity == 3U);

        // Mode index switch -> mode=1 (1280x720@60)
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?mode=1&fmt=NV12", http_status, json_body);
        REQUIRE(http_status == 200);
        REQUIRE(json_body.find("\"width\":1280") != std::string::npos);
        REQUIRE(json_body.find("\"height\":720") != std::string::npos);
        REQUIRE(json_body.find("\"fps\":60") != std::string::npos);
        REQUIRE(svc_fmt.GetFormatStatus().wide_ring_capacity == 8U);

        // Invalid query params return 400 and leave active format intact
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?fmt=RAW10", http_status, json_body);
        REQUIRE(http_status == 400);
        REQUIRE(json_body.find("\"result\":\"E_NOT_SUPPORTED\"") != std::string::npos);
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?width=123", http_status, json_body);
        REQUIRE(http_status == 400);
        REQUIRE(json_body.find("\"result\":\"E_INVALID_PARAM\"") != std::string::npos);
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?mode=99", http_status, json_body);
        REQUIRE(http_status == 400);
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?unknown=1", http_status, json_body);
        REQUIRE(http_status == 400);
        REQUIRE(json_body.find("\"result\":\"E_INVALID_PARAM\"") != std::string::npos);
        REQUIRE(svc_fmt.GetFormatStatus().wide_active.width == 1280);
        REQUIRE(svc_fmt.GetFormatStatus().wide_active.pixel_format == cam::domain::PixelFormat::NV12);

        // Direct ReconfigureFormat API populates out_status and out_detail cleanly
        {
            cam::application::ActiveFormatStatus out_st{};
            std::string out_detail;
            REQUIRE(CAM_SUCCEEDED(svc_fmt.ReconfigureFormat(
                1280, 720, 60, cam::domain::PixelFormat::BGRX, &out_st, &out_detail)));
            REQUIRE(out_st.wide_active.pixel_format == cam::domain::PixelFormat::BGRX);
            REQUIRE(out_st.wide_ring_capacity == 4U);
            REQUIRE(!out_detail.empty());
            REQUIRE(CAM_SUCCEEDED(svc_fmt.ReconfigureFormat(
                1280, 720, 60, cam::domain::PixelFormat::NV12, &out_st, &out_detail)));
            REQUIRE(out_st.wide_active.pixel_format == cam::domain::PixelFormat::NV12);
            REQUIRE(out_st.wide_ring_capacity == 8U);
        }

        // Hardware Open() failure during switch MUST roll back cleanly to previous format!
        w_fmt->fail_next_open = true;
        t_fmt->fail_next_open = true;
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?width=1920&height=1080&fps=30&fmt=NV21", http_status, json_body);
        REQUIRE(http_status == 500);
        REQUIRE(json_body.find("\"result\":\"E_IO\"") != std::string::npos);
        REQUIRE(json_body.find("\"switched\":false") != std::string::npos);
        REQUIRE(svc_fmt.GetFormatStatus().wide_active.width == 1280);
        REQUIRE(svc_fmt.GetFormatStatus().wide_active.height == 720);
        REQUIRE(svc_fmt.GetFormatStatus().wide_active.pixel_format == cam::domain::PixelFormat::NV12);

        // Degraded single-camera switch (DUAL_SYNC where only Tele fails Open) returns 200 E_DEGRADED
        w_fmt->fail_next_open = false;
        t_fmt->fail_next_open = false;
        REQUIRE(CAM_SUCCEEDED(svc_fmt.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
        t_fmt->fail_next_open = true;
        cam::adapters::inbound::HttpMjpegServer::HandleFormatRequest(
            svc_fmt, "/format?width=1640&height=1232&fps=30&fmt=BGR", http_status, json_body);
        REQUIRE(http_status == 200);
        REQUIRE(json_body.find("\"result\":\"E_DEGRADED\"") != std::string::npos);
        REQUIRE(json_body.find("\"switched\":true") != std::string::npos);
        REQUIRE(svc_fmt.GetFormatStatus().wide_active.width == 1640);
        REQUIRE(svc_fmt.GetFormatStatus().wide_active.pixel_format == cam::domain::PixelFormat::BGR);

        REQUIRE(CAM_SUCCEEDED(svc_fmt.Stop()));
    }

    // 36. Phase 3 P0: NEON PackBgrxToBgr Exactness & FrameBuffer/ByteBufferPool Memory Reclaim
    {
        // 36a. Verify PackBgrxToBgr bit-exact parity vs scalar reference across aligned & non-aligned widths + padded strides
        struct PackCase {
            uint32_t w;
            uint32_t h;
            uint32_t src_pad;
            uint32_t dst_pad;
        };
        const PackCase cases[] = {
            {1U, 3U, 0U, 0U},
            {15U, 5U, 12U, 7U},
            {16U, 4U, 0U, 0U},
            {17U, 7U, 20U, 11U},
            {31U, 4U, 4U, 5U},
            {32U, 6U, 64U, 16U},
            {63U, 9U, 28U, 13U},
            {129U, 5U, 36U, 19U},
        };
        for (const auto& c : cases) {
            const uint32_t src_pitch = c.w * 4U + c.src_pad;
            const uint32_t dst_pitch = c.w * 3U + c.dst_pad;
            std::vector<uint8_t> src(static_cast<size_t>(src_pitch) * c.h, 0xCC);
            for (uint32_t y = 0U; y < c.h; ++y) {
                uint8_t* row = src.data() + static_cast<size_t>(y) * src_pitch;
                for (uint32_t x = 0U; x < c.w; ++x) {
                    row[x * 4U + 0U] = static_cast<uint8_t>((x * 7U + y * 13U) & 0xFFU);
                    row[x * 4U + 1U] = static_cast<uint8_t>((x * 11U + y * 5U + 41U) & 0xFFU);
                    row[x * 4U + 2U] = static_cast<uint8_t>((x * 3U + y * 19U + 127U) & 0xFFU);
                    row[x * 4U + 3U] = static_cast<uint8_t>((x + y) & 0xFFU);
                }
            }
            std::vector<uint8_t> dst(static_cast<size_t>(dst_pitch) * c.h, 0xA5);
            std::vector<uint8_t> ref(static_cast<size_t>(dst_pitch) * c.h, 0xA5);
            for (uint32_t y = 0U; y < c.h; ++y) {
                const uint8_t* sr = src.data() + static_cast<size_t>(y) * src_pitch;
                uint8_t* rr = ref.data() + static_cast<size_t>(y) * dst_pitch;
                for (uint32_t x = 0U; x < c.w; ++x) {
                    rr[x * 3U + 0U] = sr[x * 4U + 0U];
                    rr[x * 3U + 1U] = sr[x * 4U + 1U];
                    rr[x * 3U + 2U] = sr[x * 4U + 2U];
                }
            }
            cam::adapters::outbound::LibArgusSource::PackBgrxToBgr(
                src.data(), c.w, c.h, src_pitch, dst.data(), dst_pitch);
            REQUIRE(dst == ref);
        }
        // Invalid argument guards must be safe no-ops
        uint8_t tiny[16] = {};
        cam::adapters::outbound::LibArgusSource::PackBgrxToBgr(nullptr, 4U, 2U, 16U, tiny, 12U);
        cam::adapters::outbound::LibArgusSource::PackBgrxToBgr(tiny, 0U, 2U, 16U, tiny, 12U);
        cam::adapters::outbound::LibArgusSource::PackBgrxToBgr(tiny, 4U, 2U, 8U, tiny, 12U);

        // 36b. Switching back to zero-copy / ReleaseFrameCpuData releases FrameBuffer::data capacity to 0
        cam::domain::FrameBuffer bgr_fb{};
        bgr_fb.format = cam::domain::PixelFormat::BGR;
        bgr_fb.width = 1280;
        bgr_fb.height = 720;
        bgr_fb.data.resize(1280U * 720U * 3U, 0x33);
        REQUIRE(bgr_fb.data.capacity() >= 1280U * 720U * 3U);
        cam::adapters::outbound::LibArgusSource::ReleaseFrameCpuData(bgr_fb);
        REQUIRE(bgr_fb.data.empty());
        REQUIRE(bgr_fb.data.capacity() == 0U);

        // 36c. Unused ByteBufferPool (zero-copy Argus mode) must immediately free released BGR buffers
        //      instead of hoarding up to 24 x 2.76MB = ~66MB forever!
        cam::core::ByteBufferPool zc_pool(24);
        std::vector<uint8_t> leaked_bgr(1280U * 720U * 3U, 0x55);
        REQUIRE(leaked_bgr.capacity() >= 1280U * 720U * 3U);
        zc_pool.Release(std::move(leaked_bgr));
        REQUIRE(leaked_bgr.capacity() == 0U);
        REQUIRE(zc_pool.GetStats().pooled_now == 0U);

        // Active ByteBufferPool releases overflow vector capacity & Clear() empties pool
        cam::core::ByteBufferPool act_pool(2);
        act_pool.Prewarm(2, 4096U);
        std::vector<uint8_t> overflow_buf(8192U, 0x77);
        act_pool.Release(std::move(overflow_buf));
        REQUIRE(overflow_buf.capacity() == 0U);
        REQUIRE(act_pool.GetStats().pooled_now == 2U);
        act_pool.Clear();
        REQUIRE(act_pool.GetStats().pooled_now == 0U);
    }

    // 37. Phase 3 P1: ColorShadingCorrector::ApplyShadowToeBgr Bit-Exact NEON 256-Entry LUT
    {
        // 37a. Arbitrary full-range [0..255] non-monotonic LUT (verifies high half [128..255] preserved!)
        uint8_t full_lut[256];
        for (int v = 0; v < 256; ++v) {
            full_lut[v] = static_cast<uint8_t>(((v * 173 + 59) ^ (v >> 1)) & 0xFF);
        }
        uint8_t toe_55[256];
        uint8_t toe_100[256];
        cam::application::ColorShadingCorrector::BuildShadowToeLut(toe_55, 0.55f);
        cam::application::ColorShadingCorrector::BuildShadowToeLut(toe_100, 1.00f);

        const uint8_t* luts[] = {full_lut, toe_55, toe_100};
        const int widths[] = {1, 3, 5, 7, 11, 15, 16, 17, 31, 32, 33, 63, 64, 640};
        const int pads[] = {0, 13};

        for (const uint8_t* lut : luts) {
            for (int w : widths) {
                const int h = (w >= 640) ? 4 : 5;
                for (int pad : pads) {
                    const int stride = w * 3 + pad;
                    std::vector<uint8_t> img(static_cast<size_t>(stride) * static_cast<size_t>(h), 0x5A);
                    for (int y = 0; y < h; ++y) {
                        uint8_t* row = img.data() + static_cast<size_t>(y) * static_cast<size_t>(stride);
                        for (int i = 0; i < w * 3; ++i) {
                            row[i] = static_cast<uint8_t>((y * 97 + i) & 0xFF);
                        }
                    }
                    std::vector<uint8_t> ref = img;
                    for (int y = 0; y < h; ++y) {
                        uint8_t* row = ref.data() + static_cast<size_t>(y) * static_cast<size_t>(stride);
                        for (int i = 0; i < w * 3; ++i) {
                            row[i] = lut[row[i]];
                        }
                    }
                    cam::application::ColorShadingCorrector::ApplyShadowToeBgr(
                        img.data(), w, h, stride, lut);
                    REQUIRE(img == ref);
                }
            }
        }

        // Exact 0..255 exhaustive single-row check (256 pixels = 768 bytes covering every byte 3x)
        {
            std::vector<uint8_t> row_buf(256U * 3U);
            for (size_t i = 0; i < row_buf.size(); ++i) {
                row_buf[i] = static_cast<uint8_t>(i & 0xFFU);
            }
            std::vector<uint8_t> row_ref = row_buf;
            for (uint8_t& b : row_ref) b = full_lut[b];
            cam::application::ColorShadingCorrector::ApplyShadowToeBgr(
                row_buf.data(), 256, 1, 256 * 3, full_lut);
            REQUIRE(row_buf == row_ref);
        }

        // Safe guard checks
        uint8_t dummy_px[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        cam::application::ColorShadingCorrector::ApplyShadowToeBgr(nullptr, 4, 1, 12, full_lut);
        cam::application::ColorShadingCorrector::ApplyShadowToeBgr(dummy_px, 4, 1, 12, nullptr);
        cam::application::ColorShadingCorrector::ApplyShadowToeBgr(dummy_px, 0, 1, 12, full_lut);
        cam::application::ColorShadingCorrector::ApplyShadowToeBgr(dummy_px, 4, 1, 6, full_lut);
        REQUIRE(dummy_px[0] == 1 && dummy_px[11] == 12);
    }

    // 38. Phase 3 P2: On-Demand MJPEG Preview Gating + Snapshot Demand + YUV-First Zoom Preview
    {
        struct CountingComposer final : public cam::ports::IFrameComposer {
            std::atomic<int> encode_calls{0};
            CamResult ComposeDualJpeg(const cam::domain::FrameBuffer&, const cam::domain::FrameBuffer&,
                                      double, double, int, int, std::vector<uint8_t>& out_jpeg) override {
                encode_calls.fetch_add(1, std::memory_order_relaxed);
                out_jpeg = {0xFF, 0xD8, 0xFF, 0xE0, 0xFF, 0xD9};
                return CAM_RESULT_SUCCESS;
            }
            CamResult EncodeSingleJpeg(const cam::domain::FrameBuffer&, const std::string&, double,
                                       int, int, std::vector<uint8_t>& out_jpeg) override {
                encode_calls.fetch_add(1, std::memory_order_relaxed);
                out_jpeg = {0xFF, 0xD8, 0xFF, 0xE0, 0xFF, 0xD9};
                return CAM_RESULT_SUCCESS;
            }
        };

        struct Nv12MockSource final : public cam::ports::ICameraSource {
            cam::domain::CameraProfile prof_{};
            bool open_{false};
            uint64_t seq_{0};
            CamResult Open(const cam::domain::CameraProfile& p) override {
                prof_ = p;
                open_ = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (!open_) return CAM_RESULT_E_NOT_READY;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                out.camera_id = prof_.id;
                out.format = cam::domain::PixelFormat::NV12;
                out.width = prof_.width;
                out.height = prof_.height;
                out.stride = prof_.width;
                out.uv_stride = prof_.width;
                out.channels = 1;
                const size_t y_bytes = static_cast<size_t>(prof_.width) * static_cast<size_t>(prof_.height);
                out.data.assign(y_bytes + y_bytes / 2U, 128U);
                for (int y = 0; y < prof_.height; ++y) {
                    std::memset(out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(prof_.width),
                                static_cast<int>((40 + (y & 0x7F)) & 0xFF),
                                static_cast<size_t>(prof_.width));
                }
                out.seq = ++seq_;
                out.sof_ts_us = 2000000ULL + seq_ * 16667ULL;
                out.eof_ts_us = out.sof_ts_us + 500ULL;
                out.valid = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
        };

        auto w_od = std::make_shared<Nv12MockSource>();
        auto t_od = std::make_shared<Nv12MockSource>();
        auto cfg_od = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            "/home/aa/Camera/config/cam_override_settings.txt");
        auto comp_od = std::make_shared<CountingComposer>();
        cam::application::DualCameraService svc_od(
            w_od, t_od, cfg_od, std::make_shared<MockKmdControl>(), comp_od,
            "/tmp/cam_test_ondemand_unused", 4);
        cam::domain::CameraProfile wp_od{cam::domain::CameraId::WIDE, 0, 1280, 720, 60, "WIDE"};
        cam::domain::CameraProfile tp_od{cam::domain::CameraId::TELE, 1, 1280, 720, 60, "TELE"};
        REQUIRE(CAM_SUCCEEDED(svc_od.Initialize(wp_od, tp_od)));
        REQUIRE(CAM_SUCCEEDED(svc_od.Start()));

        // Wait briefly for first frame to land in latest_frame_
        std::vector<uint8_t> jpg;
        bool ready = false;
        for (int i = 0; i < 40; ++i) {
            if (CAM_SUCCEEDED(svc_od.GetLatestJpeg(cam::domain::PreviewMode::WIDE_ONLY, jpg, false)) &&
                !jpg.empty()) {
                ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        REQUIRE(ready);
        const int base_calls = comp_od->encode_calls.load();

        // 38a. 0 /stream subscribers + on-demand enabled -> streaming preview is skipped (0 conversion!)
        REQUIRE(svc_od.IsOnDemandPreviewEnabled());
        REQUIRE(svc_od.GetPreviewSubscriberCount() == 0);
        REQUIRE(!svc_od.HasPreviewDemand());
        jpg = {0x01, 0x02};
        REQUIRE(CAM_IS_SCENE_NOT_MATCHED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::DUAL_SIDE_BY_SIDE, jpg, true)));
        REQUIRE(jpg.empty());
        REQUIRE(comp_od->encode_calls.load() == base_calls);
        REQUIRE(svc_od.GetPreviewSkippedCount() == 1U);

        REQUIRE(CAM_IS_SCENE_NOT_MATCHED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::ZOOM_SAT, jpg, true)));
        REQUIRE(jpg.empty());
        REQUIRE(svc_od.GetPreviewSkippedCount() == 2U);

        // 38b. 0 /stream subscribers + /snapshot (streaming=false) -> on-demand render succeeds cleanly!
        REQUIRE(CAM_SUCCEEDED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::DUAL_SIDE_BY_SIDE, jpg, false)));
        REQUIRE(jpg.size() >= 4U && jpg[0] == 0xFF && jpg[1] == 0xD8);
        REQUIRE(comp_od->encode_calls.load() == base_calls + 1);
        REQUIRE(!svc_od.HasPreviewDemand());  // Demand automatically released after snapshot

        // ZOOM_SAT /snapshot/main on 1280x720 NV12 -> exercises YUV-first downscale + valid JPEG
        jpg.clear();
        REQUIRE(CAM_SUCCEEDED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::ZOOM_SAT, jpg, false)));
        REQUIRE(jpg.size() > 100U && jpg[0] == 0xFF && jpg[1] == 0xD8);
        cv::Mat decoded_zoom = cv::imdecode(jpg, cv::IMREAD_COLOR);
        REQUIRE(!decoded_zoom.empty() && decoded_zoom.cols == 960 && decoded_zoom.rows == 540);
        REQUIRE(!svc_od.HasPreviewDemand());

        // 38c. Active /stream subscriber -> preview conversion runs normally (640x360 for streaming SAT)
        svc_od.RegisterPreviewSubscriber();
        REQUIRE(svc_od.GetPreviewSubscriberCount() == 1);
        REQUIRE(svc_od.HasPreviewDemand());
        jpg.clear();
        REQUIRE(CAM_SUCCEEDED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::DUAL_SIDE_BY_SIDE, jpg, true)));
        REQUIRE(!jpg.empty());
        REQUIRE(comp_od->encode_calls.load() == base_calls + 2);

        jpg.clear();
        REQUIRE(CAM_SUCCEEDED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::ZOOM_SAT, jpg, true)));
        REQUIRE(jpg.size() > 100U && jpg[0] == 0xFF && jpg[1] == 0xD8);
        cv::Mat decoded_stream = cv::imdecode(jpg, cv::IMREAD_COLOR);
        REQUIRE(!decoded_stream.empty() && decoded_stream.cols == 640 && decoded_stream.rows == 360);

        // 38d. Subscriber disconnects -> returns to zero-cost skip while /snapshot keeps working
        svc_od.UnregisterPreviewSubscriber();
        REQUIRE(svc_od.GetPreviewSubscriberCount() == 0);
        REQUIRE(!svc_od.HasPreviewDemand());
        const int calls_after_unsub = comp_od->encode_calls.load();
        REQUIRE(CAM_IS_SCENE_NOT_MATCHED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::WIDE_ONLY, jpg, true)));
        REQUIRE(jpg.empty());
        REQUIRE(comp_od->encode_calls.load() == calls_after_unsub);
        REQUIRE(CAM_SUCCEEDED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::WIDE_ONLY, jpg, false)));
        REQUIRE(!jpg.empty());
        REQUIRE(comp_od->encode_calls.load() == calls_after_unsub + 1);

        // 38e. Disabling on-demand gating allows streaming conversion even at 0 subscribers
        svc_od.SetOnDemandPreviewEnabled(false);
        REQUIRE(!svc_od.IsOnDemandPreviewEnabled());
        REQUIRE(svc_od.HasPreviewDemand());
        REQUIRE(CAM_SUCCEEDED(
            svc_od.GetLatestJpeg(cam::domain::PreviewMode::WIDE_ONLY, jpg, true)));
        REQUIRE(!jpg.empty());
        svc_od.SetOnDemandPreviewEnabled(true);
        REQUIRE(!svc_od.HasPreviewDemand());

        REQUIRE(CAM_SUCCEEDED(svc_od.Stop()));
    }

    // 39. P0/P1 Performance Regressions: TNR NEON Bit-Exactness, LSC 2D Gain Cache Hit/Invalidation
    {
        // 39a. ApplyMotionAdaptiveTnrStep NEON + k_lut[256] bit-exactness vs scalar reference across widths & params
        auto scalar_tnr_ref = [](cv::Mat& cur_bgr, cv::Mat& prev_bgr, float str_in, float ns_in) {
            const float str = std::max(0.0f, std::min(0.85f, str_in));
            const float ns = std::max(0.0f, std::min(1.0f, ns_in));
            const int t_lo = std::max(5, static_cast<int>(std::lround(6.0f + 10.0f * ns)));
            const int t_hi = std::max(t_lo + 8, static_cast<int>(std::lround(static_cast<float>(t_lo) * 2.4f)));
            const int t_span = t_hi - t_lo;
            const int k_static = std::max(38, std::min(240, static_cast<int>(std::lround((1.0f - str) * 256.0f))));
            const int k_range = 256 - k_static;
            for (int y = 0; y < cur_bgr.rows; ++y) {
                uint8_t* cr = cur_bgr.ptr<uint8_t>(y);
                uint8_t* pr = prev_bgr.ptr<uint8_t>(y);
                for (int x = 0; x < cur_bgr.cols; ++x) {
                    const int c = x * 3;
                    const int db = std::abs(static_cast<int>(cr[c + 0]) - static_cast<int>(pr[c + 0]));
                    const int dg = std::abs(static_cast<int>(cr[c + 1]) - static_cast<int>(pr[c + 1]));
                    const int dr = std::abs(static_cast<int>(cr[c + 2]) - static_cast<int>(pr[c + 2]));
                    const int d = std::max(db, std::max(dg, dr));
                    if (d >= t_hi) {
                        pr[c + 0] = cr[c + 0];
                        pr[c + 1] = cr[c + 1];
                        pr[c + 2] = cr[c + 2];
                    } else {
                        const int k = (d <= t_lo) ? k_static : (k_static + ((d - t_lo) * k_range) / t_span);
                        const int ik = 256 - k;
                        const uint8_t nb = static_cast<uint8_t>((pr[c + 0] * ik + cr[c + 0] * k + 128) >> 8);
                        const uint8_t ng = static_cast<uint8_t>((pr[c + 1] * ik + cr[c + 1] * k + 128) >> 8);
                        const uint8_t nr = static_cast<uint8_t>((pr[c + 2] * ik + cr[c + 2] * k + 128) >> 8);
                        cr[c + 0] = pr[c + 0] = nb;
                        cr[c + 1] = pr[c + 1] = ng;
                        cr[c + 2] = pr[c + 2] = nr;
                    }
                }
            }
        };

        const int tnr_widths[] = {1, 3, 15, 16, 17, 31, 32, 33, 64, 640};
        const float tnr_strs[] = {0.25f, 0.65f, 0.85f};
        const float tnr_nss[] = {0.0f, 0.50f, 1.0f};
        for (float s_val : tnr_strs) {
            for (float ns_val : tnr_nss) {
                for (int w : tnr_widths) {
                    const int h = (w >= 640) ? 18 : 12;
                    cv::Mat prev(h, w, CV_8UC3);
                    cv::Mat cur(h, w, CV_8UC3);
                    for (int y = 0; y < h; ++y) {
                        uint8_t* pr = prev.ptr<uint8_t>(y);
                        uint8_t* cr = cur.ptr<uint8_t>(y);
                        for (int x = 0; x < w; ++x) {
                            const int idx = y * w + x;
                            // Mix small static diffs (0..t_lo), transition diffs (t_lo..t_hi), and
                            // sparse high-motion spikes (up to 255) while keeping global MAD < 14!
                            const int base_b = (idx * 37 + 19) & 0xFF;
                            const int base_g = (idx * 73 + 41) & 0xFF;
                            const int base_r = (idx * 109 + 83) & 0xFF;
                            int delta = (idx % 23 == 0) ? ((idx * 17) % 180)
                                                        : ((idx % 11 == 0) ? (12 + (idx % 28)) : (idx % 9));
                            if (idx == 0) delta = 255;  // Boundary check for d=255
                            const int sign = ((idx & 1) ? 1 : -1);
                            pr[x * 3 + 0] = static_cast<uint8_t>(base_b);
                            pr[x * 3 + 1] = static_cast<uint8_t>(base_g);
                            pr[x * 3 + 2] = static_cast<uint8_t>(base_r);
                            cr[x * 3 + 0] = static_cast<uint8_t>(std::max(0, std::min(255, base_b + sign * delta)));
                            cr[x * 3 + 1] = static_cast<uint8_t>(std::max(0, std::min(255, base_g + sign * (delta / 2))));
                            cr[x * 3 + 2] = static_cast<uint8_t>(std::max(0, std::min(255, base_r - sign * (delta / 3))));
                        }
                    }
                    // Ensure corner extremes (0->255, 255->0, 255->255, 0->0) are tested on wide rows
                    if (w >= 32) {
                        prev.at<cv::Vec3b>(0, 0) = cv::Vec3b(0, 255, 255);
                        cur.at<cv::Vec3b>(0, 0) = cv::Vec3b(255, 0, 255);
                        prev.at<cv::Vec3b>(0, 1) = cv::Vec3b(0, 0, 255);
                        cur.at<cv::Vec3b>(0, 1) = cv::Vec3b(0, 1, 254);
                    }
                    cv::Mat ref_cur = cur.clone();
                    cv::Mat ref_prev = prev.clone();
                    const CamResult tr = cam::application::ZoomSatController::ApplyMotionAdaptiveTnrStep(
                        cur, prev, s_val, ns_val);
                    if (tr == CAM_RESULT_SUCCESS) {
                        scalar_tnr_ref(ref_cur, ref_prev, s_val, ns_val);
                        REQUIRE(cv::countNonZero(cur.reshape(1) != ref_cur.reshape(1)) == 0);
                        REQUIRE(cv::countNonZero(prev.reshape(1) != ref_prev.reshape(1)) == 0);
                    }
                }
            }
        }

        // 39b. ColorShadingCorrector::ApplyBgr 2D gain table cache hit, tone-param preservation & invalidation
        const std::string cache_lut_a = "/tmp/cam_test_lsc_cache_a.txt";
        const std::string cache_lut_b = "/tmp/cam_test_lsc_cache_b.txt";
        auto write_test_lut = [](const std::string& path, float corner_gr, float corner_gb) {
            std::ofstream ofs(path);
            ofs << "version=2\ngrid_w=32\ngrid_h=18\ncenter_rg=1.0\ncenter_bg=1.0\n"
                << "edge_rg_before=1.3\nblack_floor=0.0\nsat_gain=1.0\n";
            for (int gy = 0; gy < 18; ++gy) {
                const float dy = (static_cast<float>(gy) - 8.5f) / 8.5f;
                for (int gx = 0; gx < 32; ++gx) {
                    const float dx = (static_cast<float>(gx) - 15.5f) / 15.5f;
                    const float r2 = std::min(1.0f, 0.5f * (dx * dx + dy * dy));
                    const float gr = 1.0f + (corner_gr - 1.0f) * r2;
                    const float gb = 1.0f + (corner_gb - 1.0f) * r2;
                    if (gx > 0) ofs << ' ';
                    ofs << gr << ',' << gb;
                }
                ofs << '\n';
            }
        };
        write_test_lut(cache_lut_a, 0.72f, 0.86f);
        write_test_lut(cache_lut_b, 1.28f, 1.12f);

        cam::application::ColorShadingCorrector lsc_cache(cache_lut_a);
        REQUIRE(CAM_SUCCEEDED(lsc_cache.LoadFromFile()));
        REQUIRE(lsc_cache.GetGainCacheHits() == 0U);
        REQUIRE(lsc_cache.GetGainCacheMisses() == 0U);

        cv::Mat bgr1(360, 640, CV_8UC3, cv::Scalar(160, 150, 180));
        cv::Mat bgr2 = bgr1.clone();
        // 1st call: cold miss builds 2D gain map
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr1.data, bgr1.cols, bgr1.rows, static_cast<int>(bgr1.step))));
        REQUIRE(lsc_cache.GetGainCacheMisses() == 1U);
        REQUIRE(lsc_cache.GetGainCacheHits() == 0U);
        // 2nd call with same (w,h,u0,v0,uw,vh,lut_ver): cache hit & bit-exact output
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr2.data, bgr2.cols, bgr2.rows, static_cast<int>(bgr2.step))));
        REQUIRE(lsc_cache.GetGainCacheMisses() == 1U);
        REQUIRE(lsc_cache.GetGainCacheHits() == 1U);
        REQUIRE(cv::countNonZero(bgr1.reshape(1) != bgr2.reshape(1)) == 0);

        // Runtime SetToneParams does not alter 2D gain grid -> cache still hits while tone updates
        lsc_cache.SetToneParams(8.0f, 1.15f, false);
        cv::Mat bgr_tone(360, 640, CV_8UC3, cv::Scalar(160, 150, 180));
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr_tone.data, bgr_tone.cols, bgr_tone.rows, static_cast<int>(bgr_tone.step))));
        REQUIRE(lsc_cache.GetGainCacheMisses() == 1U);
        REQUIRE(lsc_cache.GetGainCacheHits() == 2U);

        // Digital zoom ROI change (u0/v0/uw/vh) -> cache miss, then subsequent call hits
        cv::Mat bgr_roi1(360, 640, CV_8UC3, cv::Scalar(160, 150, 180));
        cv::Mat bgr_roi2 = bgr_roi1.clone();
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr_roi1.data, bgr_roi1.cols, bgr_roi1.rows,
                                                 static_cast<int>(bgr_roi1.step), 0.25f, 0.25f, 0.50f, 0.50f)));
        REQUIRE(lsc_cache.GetGainCacheMisses() == 2U);
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr_roi2.data, bgr_roi2.cols, bgr_roi2.rows,
                                                 static_cast<int>(bgr_roi2.step), 0.25f, 0.25f, 0.50f, 0.50f)));
        REQUIRE(lsc_cache.GetGainCacheHits() == 3U);
        REQUIRE(cv::countNonZero(bgr_roi1.reshape(1) != bgr_roi2.reshape(1)) == 0);

        // Resolution change -> cache miss, then subsequent call hits
        cv::Mat bgr_small(180, 320, CV_8UC3, cv::Scalar(160, 150, 180));
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr_small.data, bgr_small.cols, bgr_small.rows,
                                                 static_cast<int>(bgr_small.step))));
        REQUIRE(lsc_cache.GetGainCacheMisses() == 3U);

        // Reloading a different LUT bumps lut_ver -> cache invalidates and applies new gains!
        lsc_cache.SetToneParams(0.0f, 1.0f, false);
        cv::Mat bgr_before(360, 640, CV_8UC3, cv::Scalar(160, 150, 160));
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr_before.data, bgr_before.cols, bgr_before.rows,
                                                 static_cast<int>(bgr_before.step))));
        const uint64_t misses_before_reload = lsc_cache.GetGainCacheMisses();
        REQUIRE(CAM_SUCCEEDED(lsc_cache.SetLutPathAndReload(cache_lut_b)));
        cv::Mat bgr_after(360, 640, CV_8UC3, cv::Scalar(160, 150, 160));
        REQUIRE(CAM_SUCCEEDED(lsc_cache.ApplyBgr(bgr_after.data, bgr_after.cols, bgr_after.rows,
                                                 static_cast<int>(bgr_after.step))));
        REQUIRE(lsc_cache.GetGainCacheMisses() == misses_before_reload + 1U);
        // Corner R channel should drop under LUT A (0.72) and rise under LUT B (1.28)
        REQUIRE(bgr_before.at<cv::Vec3b>(4, 4)[2] < 130);
        REQUIRE(bgr_after.at<cv::Vec3b>(4, 4)[2] > 180);

        // 39c. RenderZoomJpeg Center Fusion (ROI-scoped warpAffine + fillConvexPoly + shared 1/4-res)
        //      and Cross-Fade end-to-end with Tele LSC 2D cache reuse
        {
            const int W = 1280, H = 720;
            cv::Mat wide_y(H, W, CV_8UC1, cv::Scalar(48));
            uint32_t seed = 9876543U;
            auto next_rng = [&]() -> uint32_t {
                seed = seed * 1664525U + 1013904223U;
                return seed;
            };
            for (int i = 0; i < 120; ++i) {
                const int x = 200 + static_cast<int>(next_rng() % (W - 400));
                const int y = 120 + static_cast<int>(next_rng() % (H - 240));
                const int rw = 16 + static_cast<int>(next_rng() % 48);
                const int rh = 14 + static_cast<int>(next_rng() % 38);
                const int lum = 120 + static_cast<int>(next_rng() % 130);
                if (i % 2 == 0) {
                    cv::rectangle(wide_y, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(lum), -1);
                    cv::line(wide_y, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(20), 2);
                } else {
                    char txt[8];
                    std::snprintf(txt, sizeof(txt), "T%02d", i);
                    cv::putText(wide_y, txt, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                                0.7, cv::Scalar(lum), 2);
                }
            }
            cv::Mat M_w2t = cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), -1.2f, 2.45f);
            M_w2t.at<double>(0, 2) += 12.0;
            M_w2t.at<double>(1, 2) -= 8.0;
            cv::Mat tele_y;
            cv::warpAffine(wide_y, tele_y, M_w2t, cv::Size(W, H), cv::INTER_LINEAR);

            auto make_nv12_fb = [&](cam::domain::CameraId cid, const cv::Mat& ym, uint64_t seq) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cid;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W;
                fb.height = H;
                fb.stride = W;
                fb.uv_stride = W;
                fb.seq = seq;
                fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U, 128U);
                std::memcpy(fb.data.data(), ym.data, static_cast<size_t>(W) * H);
                return fb;
            };

            cam::domain::SyncedDualFrame df{};
            df.wide = make_nv12_fb(cam::domain::CameraId::WIDE, wide_y, 1);
            df.tele = make_nv12_fb(cam::domain::CameraId::TELE, tele_y, 1);

            cam::application::ZoomSatController sat_opt;
            sat_opt.SetSmoothDurationMs(0U);
            sat_opt.SetDefaultOpticalScale(2.45f);
            REQUIRE(CAM_SUCCEEDED(sat_opt.OnSyncedFrame(df, true)));
            const auto al_opt = sat_opt.GetAlignment();
            REQUIRE(al_opt.valid && al_opt.inliers >= 25);

            // Center Fusion zone (z=1.90x < h_start~2.50x): exercises ROI-scoped warpAffine + fillConvexPoly
            REQUIRE(CAM_SUCCEEDED(sat_opt.SetZoomRatio(1.90f)));
            std::vector<uint8_t> jpg_cf1, jpg_cf2, jpg_cf_hi;
            const uint64_t lsc_hits_before = lsc_cache.GetGainCacheHits();
            REQUIRE(CAM_SUCCEEDED(sat_opt.RenderZoomJpeg(df, 640, 360, 72, jpg_cf1, nullptr, &lsc_cache)));
            df.wide.seq = 2;
            df.tele.seq = 2;
            REQUIRE(CAM_SUCCEEDED(sat_opt.RenderZoomJpeg(df, 640, 360, 72, jpg_cf2, nullptr, &lsc_cache)));
            // Both 640x360 Center Fusion renders use 640x360 full-FOV Tele LSC -> at least 1 cache hit!
            REQUIRE(lsc_cache.GetGainCacheHits() > lsc_hits_before);
            cv::Mat dec_cf = cv::imdecode(jpg_cf2, cv::IMREAD_COLOR);
            REQUIRE(!dec_cf.empty() && dec_cf.cols == 640 && dec_cf.rows == 360);

            // Also verify >640px (960x540 snapshot) path with LANCZOS4 + ROI-scoped Center Fusion
            REQUIRE(CAM_SUCCEEDED(sat_opt.RenderZoomJpeg(df, 960, 540, 72, jpg_cf_hi, nullptr, &lsc_cache)));
            cv::Mat dec_hi = cv::imdecode(jpg_cf_hi, cv::IMREAD_COLOR);
            REQUIRE(!dec_hi.empty() && dec_hi.cols == 960 && dec_hi.rows == 540);

            // Cross-Fade zone (z=2.65x in [h_start..h_end]): exercises shared 1/4-res + AntiGhost + ToneMatch
            REQUIRE(CAM_SUCCEEDED(sat_opt.SetZoomRatio(2.65f)));
            std::vector<uint8_t> jpg_xf;
            df.wide.seq = 3;
            df.tele.seq = 3;
            REQUIRE(CAM_SUCCEEDED(sat_opt.RenderZoomJpeg(df, 640, 360, 72, jpg_xf, nullptr, &lsc_cache)));
            cv::Mat dec_xf = cv::imdecode(jpg_xf, cv::IMREAD_COLOR);
            REQUIRE(!dec_xf.empty() && dec_xf.cols == 640 && dec_xf.rows == 360);
        }

        (void)std::remove(cache_lut_a.c_str());
        (void)std::remove(cache_lut_b.c_str());
    }

    // 40. Item 7 Regressions: Fast Mertens HDR, FrameSync Warm-Up Fallback & Thread Affinity,
    //     3A Initial SensRatio & Ceiling ISP Gain + ShadowToe p05 Alignment, Backlight/Night Zero-Copy
    {
        // 40a. Module 1: PhotoCaptureService::FuseMertensFast recovers both highlights & shadows at 1280x720 < 150ms
        {
            const int W = 1280, H = 720;
            // Synthetic HDR scene: left half dark shadow, right half bright highlight, textured center
            cv::Mat ev_neg(H, W, CV_8UC3, cv::Scalar(15, 15, 15));
            cv::Mat ev_zero(H, W, CV_8UC3, cv::Scalar(70, 70, 70));
            cv::Mat ev_pos(H, W, CV_8UC3, cv::Scalar(155, 155, 155));
            // Right half blown out in 0EV & +1.5EV, well-exposed in -1.5EV
            cv::rectangle(ev_neg, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(140, 150, 160), cv::FILLED);
            cv::rectangle(ev_zero, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(255, 255, 255), cv::FILLED);
            cv::rectangle(ev_pos, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(255, 255, 255), cv::FILLED);
            // High-frequency crisp bars on right half in -1.5EV & left half in +1.5EV
            for (int x = W / 2 + 40; x < W - 40; x += 8) {
                cv::line(ev_neg, cv::Point(x, 120), cv::Point(x, H - 120), cv::Scalar(70, 80, 90), 2);
            }
            for (int x = 40; x < W / 2 - 40; x += 8) {
                cv::line(ev_pos, cv::Point(x, 120), cv::Point(x, H - 120), cv::Scalar(220, 220, 220), 2);
            }
            cv::Mat fused;
            const auto t0 = std::chrono::steady_clock::now();
            REQUIRE(CAM_SUCCEEDED(cam::application::PhotoCaptureService::FuseMertensFast(
                {ev_neg, ev_pos, ev_zero}, fused)));
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            REQUIRE(!fused.empty() && fused.cols == W && fused.rows == H && fused.type() == CV_8UC3);
            const cv::Scalar left_m = cv::mean(fused(cv::Rect(80, 180, 200, 200)));
            const cv::Scalar right_m = cv::mean(fused(cv::Rect(W / 2 + 80, 180, 200, 200)));
            // Left shadows lifted above 0EV dark base (70); right highlights recovered below blown 255!
            REQUIRE(left_m[1] > 85.0);
            REQUIRE(right_m[1] < 225.0 && right_m[1] > 100.0);
            // Fast enough to leave plenty of headroom under 450ms total AEB HDR budget
            REQUIRE(ms < 180.0);
            std::cout << "[test_camera_core] FuseMertensFast 1280x720x3 latency = " << ms << " ms\n";
        }

        // 40b. Module 2.1: FrameSyncEngine SINGLE_WIDE -> DUAL_SYNC warm-up TIMEOUT_CONTINUE
        //      MUST keep WIDE flowing (single-cam degraded fallback, ZERO stalls) until TELE first frame arrives!
        {
            struct DelayedZeroCopySource final : public cam::ports::ICameraSource {
                std::atomic<bool> open_{false};
                std::atomic<bool> deliver_{true};
                std::atomic<uint64_t> seq_{0};
                bool is_wide_{true};
                explicit DelayedZeroCopySource(bool is_wide, bool initial_deliver)
                    : deliver_(initial_deliver), is_wide_(is_wide) {}
                CamResult Open(const cam::domain::CameraProfile&) override {
                    open_.store(true);
                    return CAM_RESULT_SUCCESS;
                }
                CamResult Close() override {
                    open_.store(false);
                    return CAM_RESULT_SUCCESS;
                }
                bool IsOpen() const override { return open_.load(); }
                bool SupportsZeroCopy() const override { return true; }
                CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                    std::this_thread::sleep_for(std::chrono::milliseconds(8));
                    if (!deliver_.load(std::memory_order_relaxed)) {
                        return CAM_RESULT_E_TIMEOUT;
                    }
                    const auto now_us = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
                    out.valid = true;
                    out.camera_id = is_wide_ ? cam::domain::CameraId::WIDE : cam::domain::CameraId::TELE;
                    out.format = cam::domain::PixelFormat::NV12;
                    out.width = 64;
                    out.height = 36;
                    out.stride = 64;
                    out.uv_stride = 64;
                    out.seq = seq_.fetch_add(1) + 1;
                    out.sof_ts_us = now_us;
                    out.eof_ts_us = now_us + 500ULL;
                    out.meta.exposure_ns = 10000000ULL;
                    out.meta.analog_gain = 4.0f;
                    out.meta.frame_duration_ns = 16666667ULL;
                    out.data.assign(64U * 36U * 3U / 2U, 128U);
                    return CAM_RESULT_SUCCESS;
                }
            };

            auto w_fast = std::make_shared<DelayedZeroCopySource>(true, true);
            auto t_slow = std::make_shared<DelayedZeroCopySource>(false, false);
            cam::kmd_sync::FrameSyncEngine eng(w_fast, t_slow);
            eng.SetWarmupTimeoutMs(60U);  // Fast deterministic warm-up timeout for unit test
            cam::domain::CameraProfile wp{cam::domain::CameraId::WIDE, 0, 64, 36, 60, "WIDE"};
            cam::domain::CameraProfile tp{cam::domain::CameraId::TELE, 1, 64, 36, 60, "TELE"};
            REQUIRE(CAM_SUCCEEDED(eng.Configure(wp, tp)));
            REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
            REQUIRE(CAM_SUCCEEDED(eng.Start()));
            // Confirm SINGLE_WIDE works
            std::shared_ptr<cam::domain::SyncedDualFrame> sf;
            REQUIRE(CAM_SUCCEEDED(eng.PopReadySyncedFrame(200, sf)));
            REQUIRE(sf && sf->wide.valid && !sf->tele.valid);

            // Switch SINGLE_WIDE -> DUAL_SYNC while TELE delivers 0 frames -> hits warm-up TIMEOUT_CONTINUE!
            REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            // Sleep past the 150ms dual_grace_until_us_ window to prove fallback does NOT stall after grace!
            std::this_thread::sleep_for(std::chrono::milliseconds(180));
            // WIDE MUST STILL flow continuously without CAM_RESULT_E_TIMEOUT!
            int wide_fallback_frames = 0;
            for (int i = 0; i < 4; ++i) {
                std::shared_ptr<cam::domain::SyncedDualFrame> fb;
                CamResult r = eng.PopReadySyncedFrame(80, fb);
                REQUIRE(CAM_IS_DEGRADED(r));
                REQUIRE(fb && fb->wide.valid && !fb->tele.valid && fb->degraded);
                ++wide_fallback_frames;
            }
            REQUIRE(wide_fallback_frames == 4);

            // Now let TELE deliver frames -> after warm-up completes, FrameSyncEngine locks true DUAL_SYNC!
            t_slow->deliver_.store(true, std::memory_order_relaxed);
            bool got_dual = false;
            for (int i = 0; i < 40; ++i) {
                std::shared_ptr<cam::domain::SyncedDualFrame> fb;
                if (CAM_SUCCEEDED(eng.PopReadySyncedFrame(80, fb)) && fb &&
                    fb->wide.valid && fb->tele.valid && !fb->degraded) {
                    got_dual = true;
                    break;
                }
            }
            REQUIRE(got_dual);
            REQUIRE(CAM_SUCCEEDED(eng.Stop()));
        }

        // 40c. Module 2.2: Non-KMD Thread Affinity Enforcement excludes Cores 2 & 3 on >=6-core hosts
        {
            const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpu >= 6) {
                std::atomic<bool> ready{false};
                std::atomic<bool> kmd_ready{false};
                std::atomic<bool> done{false};
                std::atomic<bool> non_kmd_ok{false};
                std::atomic<bool> kmd_preserved{false};
                std::thread worker([&]() {
                    // Simulate an unpinned helper thread (all cores allowed)
                    cpu_set_t all;
                    CPU_ZERO(&all);
                    for (int c = 0; c < 6; ++c) CPU_SET(c, &all);
                    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(all), &all);
                    ready.store(true);
                    while (!done.load()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                    cpu_set_t after;
                    CPU_ZERO(&after);
                    if (::pthread_getaffinity_np(::pthread_self(), sizeof(after), &after) == 0) {
                        non_kmd_ok.store(!CPU_ISSET(2, &after) && !CPU_ISSET(3, &after) &&
                                         CPU_ISSET(0, &after) && CPU_ISSET(1, &after) &&
                                         CPU_ISSET(4, &after) && CPU_ISSET(5, &after));
                    }
                });
                std::thread kmd_sim([&]() {
                    (void)::pthread_setname_np(::pthread_self(), "CAM0_Wide_KMD");
                    cpu_set_t c2;
                    CPU_ZERO(&c2);
                    CPU_SET(2, &c2);
                    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(c2), &c2);
                    kmd_ready.store(true);
                    while (!done.load()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    }
                    cpu_set_t after;
                    CPU_ZERO(&after);
                    if (::pthread_getaffinity_np(::pthread_self(), sizeof(after), &after) == 0) {
                        kmd_preserved.store(CPU_ISSET(2, &after) && !CPU_ISSET(0, &after));
                    }
                });
                while (!ready.load() || !kmd_ready.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                REQUIRE(cam::core::EnforceProcessNonKmdAffinity() >= 1U);
                done.store(true);
                worker.join();
                kmd_sim.join();
                REQUIRE(non_kmd_ok.load());
                REQUIRE(kmd_preserved.load());
            }
        }

        // 40d. Module 3: Initial sens_ratio prior (1.81) + Ceiling ISP Digital Gain compensation
        //      + Shadow-Toe p05 alignment for Tele(+13.0) vs Wide
        {
            // Config parsing & layered lens profile loading of threeAInitialSensRatio (tele_3.6mm.cfg)
            cam::domain::OverrideSettings cfg3a{};
            REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
                "threeAInitialSensRatio=1.81;", cfg3a)));
            REQUIRE(std::fabs(cfg3a.three_a_initial_sens_ratio - 1.81f) < 0.005f);
            cam::adapters::outbound::TxtConfigProvider live_cfg_prov(
                "config/cam_override_settings.txt");
            cam::domain::OverrideSettings live_cfg{};
            if (CAM_SUCCEEDED(live_cfg_prov.Load(live_cfg))) {
                REQUIRE(std::fabs(live_cfg.three_a_initial_sens_ratio - 1.81f) < 0.005f);
            }

            // Ceiling ISP digital gain compensation when Tele hits 16.17ms / 10.625x with -9.30Y gap
            struct CeilingMock3A final : public cam::ports::ICameraSource {
                CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
                CamResult Close() override { return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return true; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
                bool Supports3AControl() const override { return true; }
                cam::domain::Sensor3ACapability Get3ACapability() const override {
                    cam::domain::Sensor3ACapability c{};
                    c.supports_hw_ae = true;
                    c.supports_hw_awb = true;
                    c.supports_hw_ccm = true;
                    c.min_exp_ns = 100000ULL;
                    c.max_exp_ns = 16170000ULL;
                    c.min_gain = 1.0f;
                    c.max_gain = 10.625f;
                    c.min_isp_gain = 1.0f;
                    c.max_isp_gain = 8.0f;
                    return c;
                }
                CamResult Apply3AControl(const cam::domain::Sensor3AControl& c) override {
                    last_ctrl = c;
                    ++applies;
                    return CAM_RESULT_SUCCESS;
                }
                cam::domain::Sensor3AControl last_ctrl{};
                int applies{0};
            };

            auto ceil_slave = std::make_shared<CeilingMock3A>();
            cam::application::ThreeASyncController ctrl_seed(
                ceil_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            ctrl_seed.SetInitialSensRatio(1.81f);
            REQUIRE(std::fabs(ctrl_seed.GetStats().sens_ratio - 1.81f) < 0.01f);

            // Pure helper check: Tele -9.30Y darker at 1.0x isp_gain must boost isp_gain > 1.05x
            const float boosted_isp = cam::application::ThreeASyncController::ComputeCeilingIspGainComp(
                1.0f, 120.0f, 110.7f, ceil_slave->Get3ACapability(), 0.25f);
            REQUIRE(boosted_isp > 1.05f && boosted_isp <= 1.25f);

            // End-to-end ComputeMasterDecision at Tele ceiling (16.17ms / 10.625x) with -9.30Y deficit
            auto make_flat_nv12 = [](uint8_t yv) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = 128;
                fb.height = 64;
                fb.stride = 128;
                fb.uv_stride = 128;
                fb.data.resize(128U * 64U * 3U / 2U);
                std::memset(fb.data.data(), yv, 128U * 64U);
                std::memset(fb.data.data() + 128U * 64U, 128, 128U * 32U);
                return fb;
            };
            cam::domain::SyncedDualFrame cpair{};
            cpair.wide = make_flat_nv12(120);
            cpair.tele = make_flat_nv12(110);  // -10Y darker
            cpair.wide.meta.exposure_ns = 16170000ULL;
            cpair.wide.meta.analog_gain = 6.0f;
            cpair.wide.meta.isp_digital_gain = 1.0f;
            cpair.tele.meta.exposure_ns = 16170000ULL;
            cpair.tele.meta.analog_gain = 10.625f;
            cpair.tele.meta.isp_digital_gain = 1.0f;

            cam::application::ThreeASyncDecision cd1{};
            REQUIRE(CAM_SUCCEEDED(ctrl_seed.ComputeMasterDecision(cpair, cd1)));
            REQUIRE(cd1.should_apply_hw);
            REQUIRE(cd1.target_ctrl.exposure_ns == 16170000ULL);
            REQUIRE(std::fabs(cd1.target_ctrl.analog_gain - 10.625f) < 0.05f);
            // With sens_ratio=1.81 & ceiling compensation, isp_digital_gain MUST engage (> 1.02x)!
            REQUIRE(cd1.target_ctrl.isp_digital_gain > 1.02f);
            REQUIRE(CAM_SUCCEEDED(ctrl_seed.ApplySlaveControl(cd1)));

            // Even if Tele stays -9.3Y darker after first apply, next settled tick boosts isp_digital_gain further!
            const float isp_step1 = cd1.target_ctrl.isp_digital_gain;
            cpair.tele.meta.isp_digital_gain = isp_step1;
            std::this_thread::sleep_for(std::chrono::milliseconds(85));
            cam::application::ThreeASyncDecision cd2{};
            REQUIRE(CAM_SUCCEEDED(ctrl_seed.ComputeMasterDecision(cpair, cd2)));
            REQUIRE(cd2.should_apply_hw);
            REQUIRE(cd2.target_ctrl.isp_digital_gain > isp_step1 + 0.02f);

            // Shadow-Toe analytical p05 alignment: Tele raw p05=48 vs Wide raw p05=35 (+13.0 gap!)
            float w_eff = 0.0f, t_eff = 0.0f;
            cam::application::ZoomSatController::ComputeAlignedShadowToeStrengths(
                35.0f, 48.0f, 0.55f, w_eff, t_eff);
            uint8_t w_lut[256], t_lut[256];
            cam::application::ColorShadingCorrector::BuildShadowToeLut(w_lut, w_eff);
            cam::application::ColorShadingCorrector::BuildShadowToeLut(t_lut, t_eff);
            const int mapped_w_p05 = w_lut[35];
            const int mapped_t_p05 = t_lut[48];
            REQUIRE(std::abs(mapped_t_p05 - mapped_w_p05) <= 2);
        }

        // 40e. Module 4: Zero-copy BACKLIGHT & NIGHT vs LOW_LIGHT detection + Tap-to-AE mutual exclusion
        {
            auto make_nv12 = [](int w, int h, uint8_t yv) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = w;
                fb.height = h;
                fb.stride = w;
                fb.uv_stride = w;
                fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
                std::memset(fb.data.data(), yv, static_cast<size_t>(w) * static_cast<size_t>(h));
                std::memset(fb.data.data() + static_cast<size_t>(w) * static_cast<size_t>(h), 128,
                            static_cast<size_t>(w) * static_cast<size_t>(h) / 2U);
                return fb;
            };

            cam::application::SceneAnalyzer sa_bn;
            sa_bn.SetConfirmStreak(2);
            sa_bn.SetCooldownMs(0);

            // Backlight frame: bright sky/window background (Y=245, >240 overflow!), dark center subject (Y=38)
            auto bl_fb = make_nv12(640, 360, 245);
            for (int y = 108; y < 270; ++y) {
                std::memset(bl_fb.data.data() + y * 640 + 192, 38, 256);
            }
            bl_fb.meta.exposure_ns = 4000000ULL;
            bl_fb.meta.analog_gain = 1.5f;
            bl_fb.meta.isp_digital_gain = 1.0f;

            cam::application::SceneEvalAction act{};
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(bl_fb, &act, true)));
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(bl_fb, &act, true)));
            const auto s_bl = sa_bn.GetState();
            REQUIRE(s_bl.decision == cam::domain::SceneDecision::BACKLIGHT);
            REQUIRE(std::string(cam::domain::SceneDecisionToStr(s_bl.decision)) == "BACKLIGHT");
            // Highlight-Weighted AE MUST NOT pull EV negative on BACKLIGHT (would darken subject!)
            REQUIRE(s_bl.target_ev_offset >= 0.0f);
            REQUIRE(s_bl.metrics.fg_mean_y < 50.0f);
            REQUIRE(s_bl.metrics.bg_mean_y > 220.0f);
            REQUIRE(s_bl.metrics.backlight_contrast > 150.0f);
            REQUIRE(s_bl.metrics.fg_shadow_ratio > 0.80f);
            REQUIRE(s_bl.metrics.bg_highlight_ratio > 0.80f);
            REQUIRE(act.decision == cam::domain::SceneDecision::BACKLIGHT);
            REQUIRE(act.ev_compensation > 0.25f);
            REQUIRE(act.hdr_trigger_hint);
            REQUIRE(act.ae_region_hint.active);
            REQUIRE(!act.night_denoise_hint);

            // Mutual exclusion with user Tap-to-AE: ae_region_hint MUST yield (active=false)
            cam::domain::AeRegionConfig tap_roi{true, 0.25f, 0.25f, 0.20f, 1.0f};
            sa_bn.SetAeRegionState(tap_roi);
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(bl_fb, &act, true)));
            REQUIRE(!act.ae_region_hint.active);
            REQUIRE(std::fabs(act.ev_compensation) < 0.01f);
            sa_bn.SetAeRegionState(cam::domain::AeRegionConfig{});

            // Dim indoor frame -> LOW_LIGHT (NOT NIGHT)
            auto low_fb = make_nv12(640, 360, 32);
            low_fb.meta.exposure_ns = 10000000ULL;
            low_fb.meta.analog_gain = 3.0f;
            low_fb.meta.isp_digital_gain = 1.0f;
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(low_fb, &act, true)));
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(low_fb, &act, true)));
            REQUIRE(sa_bn.GetState().decision == cam::domain::SceneDecision::LOW_LIGHT);
            REQUIRE(!act.night_denoise_hint);

            // Extreme dark + high-gain/long-exposure frame -> NIGHT
            auto night_fb = make_nv12(640, 360, 18);
            night_fb.meta.exposure_ns = 16170000ULL;
            night_fb.meta.analog_gain = 10.625f;
            night_fb.meta.isp_digital_gain = 2.0f;
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(night_fb, &act, true)));
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(night_fb, &act, true)));
            REQUIRE(sa_bn.GetState().decision == cam::domain::SceneDecision::NIGHT);
            REQUIRE(std::string(cam::domain::SceneDecisionToStr(sa_bn.GetState().decision)) == "NIGHT");
            REQUIRE(act.night_denoise_hint);
            REQUIRE(!act.ae_region_hint.active);

            // Item 26 regression: 01:00 real dark-room trajectory where Argus pushes
            // isp_digital_gain to 116x (Wide) / 173.5x (Tele), dragging post-gain meanY to ~94-103
            // while black floor p05 remains pinned at 11-16 and EV100 stays at -3.5..-4.0.
            auto make_high_dg_night_fb = [&](uint8_t shadow_y, uint8_t lifted_y,
                                             int shadow_rows_pct, uint64_t exp_ns,
                                             float ag, float ig) {
                auto fb = make_nv12(640, 360, lifted_y);
                const int shadow_rows = (fb.height * shadow_rows_pct) / 100;
                for (int y = 0; y < shadow_rows; ++y) {
                    std::memset(fb.data.data() + static_cast<size_t>(y) * fb.stride,
                                shadow_y, fb.width);
                }
                fb.meta.exposure_ns = exp_ns;
                fb.meta.analog_gain = ag;
                fb.meta.isp_digital_gain = ig;
                return fb;
            };

            // t=3.03s Wide: 116x digital gain lifts meanY~94, p05=16, Y<35=33%, EV100~-3.54 -> MUST stay NIGHT
            auto wide_116x = make_high_dg_night_fb(16, 133, 33, 30000000ULL, 10.625f, 116.0f);
            for (int k = 0; k < 6; ++k) {
                REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(wide_116x, &act, true)));
            }
            REQUIRE(sa_bn.GetState().decision == cam::domain::SceneDecision::NIGHT);
            REQUIRE(act.night_denoise_hint);

            // Fresh SceneAnalyzer entering directly on Tele 173.5x dark frame -> MUST enter NIGHT
            cam::application::SceneAnalyzer sa_tele_night;
            sa_tele_night.SetEnabled(true);
            sa_tele_night.SetConfirmStreak(2);
            sa_tele_night.SetCooldownMs(0);
            auto tele_173x = make_high_dg_night_fb(11, 144, 31, 32833000ULL, 10.625f, 173.465f);
            REQUIRE(CAM_SUCCEEDED(sa_tele_night.Evaluate(tele_173x, &act, true)));
            REQUIRE(CAM_SUCCEEDED(sa_tele_night.Evaluate(tele_173x, &act, true)));
            REQUIRE(sa_tele_night.GetState().decision == cam::domain::SceneDecision::NIGHT);
            REQUIRE(act.night_denoise_hint);

            // Lights ON (EV100 ~ +4.8, ig=1.0, meanY=130, p05=130) -> MUST exit NIGHT cleanly to NORMAL
            auto bright_fb = make_nv12(640, 360, 130);
            bright_fb.meta.exposure_ns = 30000000ULL;
            bright_fb.meta.analog_gain = 5.0f;
            bright_fb.meta.isp_digital_gain = 1.0f;
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(bright_fb, &act, true)));
            REQUIRE(CAM_SUCCEEDED(sa_bn.Evaluate(bright_fb, &act, true)));
            REQUIRE(sa_bn.GetState().decision == cam::domain::SceneDecision::NORMAL);
            REQUIRE(!act.night_denoise_hint);
        }
    }

    // 41. QA Gate Regressions: Cold-start 3A-Sync Seed Conservation, Aligned BGR Shadow-Toe p05 Bridge,
    //     and S3 Rapid SAT Zoom / Post-Transition CRM Deadline Protection
    {
        // 41a. Issue 1: Cold-start pre-seed MUST preserve total exposure when Tele's real analog gain
        //      ceiling (10.625x) clips an uninitialized seed (e.g. 16.0x -> spills into isp_digital_gain!)
        {
            uint64_t out_exp = 0;
            float out_gain = 0.0f, out_isp = 0.0f;
            // Wide=16.17ms/10.625x * sens_ratio=1.81 -> pre-open seed had gain=16.0x, isp=1.20x
            const double expected_et = 16170000.0 * 16.0 * 1.20;
            cam::adapters::outbound::LibArgusSource::ClampSeedPreservingExposure(
                16170000ULL, 16.0f, 1.20f,
                100000ULL, 16170000ULL, 1.0f, 10.625f, 1.0f, 8.0f,
                out_exp, out_gain, out_isp);
            REQUIRE(out_exp == 16170000ULL);
            REQUIRE(std::fabs(out_gain - 10.625f) < 0.01f);
            REQUIRE(out_isp > 1.75f && out_isp < 1.86f);
            const double actual_et = static_cast<double>(out_exp) *
                                     static_cast<double>(out_gain) *
                                     static_cast<double>(out_isp);
            REQUIRE(std::fabs(actual_et - expected_et) / expected_et < 0.01);

            // BuildCrossCameraSeed when Tele is not yet open MUST use open Master's real 10.625x cap!
            struct ColdCapSource final : public cam::ports::ICameraSource {
                bool open_{false};
                float cap_max_gain_{16.0f};
                explicit ColdCapSource(bool o, float mg) : open_(o), cap_max_gain_(mg) {}
                CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
                CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return open_; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
                bool Supports3AControl() const override { return true; }
                cam::domain::Sensor3ACapability Get3ACapability() const override {
                    cam::domain::Sensor3ACapability c{};
                    c.supports_hw_ae = true;
                    c.min_exp_ns = 100000ULL;
                    c.max_exp_ns = 16170000ULL;
                    c.min_gain = 1.0f;
                    c.max_gain = cap_max_gain_;
                    c.min_isp_gain = 1.0f;
                    c.max_isp_gain = 8.0f;
                    return c;
                }
            };
            auto w_open = std::make_shared<ColdCapSource>(true, 10.625f);
            auto t_closed = std::make_shared<ColdCapSource>(false, 16.0f);  // Unopened default 16.0x!
            cam::application::ThreeASyncController cold_ctrl(t_closed);
            cold_ctrl.SetMasterSource(w_open);
            cold_ctrl.SetInitialSensRatio(1.81f);
            cam::domain::FrameMetadata wm{};
            wm.exposure_ns = 16170000ULL;
            wm.analog_gain = 10.625f;
            wm.isp_digital_gain = 1.0f;
            cold_ctrl.RecordFrame3A(cam::domain::CameraId::WIDE, 1, wm, 81.0f);
            cam::domain::Sensor3AControl seed{};
            REQUIRE(cold_ctrl.BuildCrossCameraSeed(cam::domain::CameraId::TELE, seed));
            REQUIRE(seed.analog_gain <= 10.63f);
            REQUIRE(seed.isp_digital_gain > 1.75f);
        }

        // 41b. Issue 2: Aligned BGR shadow-floor gamma eliminates Tele(2.85x)-Wide(1.80x) p05=+15.0 jump
        {
            // Wide post-LUT BGR p05 = 18.0, Tele washed-out BGR p05 = 33.0 (+15.0 jump!)
            const float g = cam::application::ZoomSatController::SolveShadowToeGamma(18.0f, 33.0f, 2.60f);
            REQUIRE(g > 1.35f && g <= 2.60f);
            const float mapped_t = 128.0f * std::pow(33.0f / 128.0f, g);
            REQUIRE(std::fabs(mapped_t - 18.0f) < 1.5f);

            // End-to-end RenderZoomJpeg handoff (2.30x -> 2.85x): washed-out Tele shadows (+18 higher p05)
            // MUST converge to Wide's p05 in Pure Tele (2.85x) without shifting midtones!
            const int W = 1280, H = 720;
            cv::Mat wy(H, W, CV_8UC1, cv::Scalar(120));
            cv::Mat ty(H, W, CV_8UC1, cv::Scalar(120));
            uint32_t rng = 1234567U;
            auto nxt = [&]() -> uint32_t { rng = rng * 1664525U + 1013904223U; return rng; };
            // Rich ORB texture in central region + dark shadow blocks (Wide Y=32 -> BGR~19, Tele Y=54 -> BGR~44)
            for (int i = 0; i < 100; ++i) {
                const int x = 320 + static_cast<int>(nxt() % 600);
                const int y = 180 + static_cast<int>(nxt() % 340);
                const int rw = 24 + static_cast<int>(nxt() % 44);
                const int rh = 20 + static_cast<int>(nxt() % 36);
                const bool is_dark = (i % 4 == 0);
                cv::rectangle(wy, cv::Rect(x, y, rw, rh), cv::Scalar(is_dark ? 30 : (140 + (i % 60))), -1);
                cv::line(wy, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(220), 2);
            }
            cv::Mat M_245 = cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), 0.0, 2.45);
            cv::warpAffine(wy, ty, M_245, cv::Size(W, H), cv::INTER_LINEAR);
            // Simulate washed-out Tele shadows (+22 haze in dark pixels < 90 while midtones stay ~120!)
            for (int r = 0; r < H; ++r) {
                uint8_t* p = ty.ptr<uint8_t>(r);
                for (int c = 0; c < W; ++c) {
                    if (p[c] < 100) {
                        const float blend = static_cast<float>(100 - p[c]) / 100.0f;
                        p[c] = static_cast<uint8_t>(std::min(235, static_cast<int>(p[c] + 28.0f * blend)));
                    }
                }
            }

            auto make_fb = [&](cam::domain::CameraId cid, const cv::Mat& ym, uint64_t seq) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cid;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W; fb.height = H; fb.stride = W; fb.uv_stride = W;
                fb.seq = seq;
                fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U, 128U);
                std::memcpy(fb.data.data(), ym.data, static_cast<size_t>(W) * H);
                return fb;
            };
            cam::domain::SyncedDualFrame df{};
            df.wide = make_fb(cam::domain::CameraId::WIDE, wy, 1);
            df.tele = make_fb(cam::domain::CameraId::TELE, ty, 1);

            cam::application::ZoomSatController sat_p05;
            sat_p05.SetSmoothDurationMs(0U);
            sat_p05.SetDefaultOpticalScale(2.45f);
            sat_p05.SetShadowToeParams(false, 0.0f, 0.0f);  // Isolate RenderZoomJpeg's aligned p05 bridge!
            REQUIRE(CAM_SUCCEEDED(sat_p05.OnSyncedFrame(df, true)));
            REQUIRE(sat_p05.GetAlignment().valid);

            auto measure_p05 = [](const std::vector<uint8_t>& jpg) -> double {
                cv::Mat im = cv::imdecode(jpg, cv::IMREAD_COLOR);
                cv::Mat roi = im(cv::Rect(im.cols * 20 / 100, im.rows * 18 / 100,
                                          im.cols * 60 / 100, im.rows * 64 / 100));
                cv::Mat ycrcb;
                cv::cvtColor(roi, ycrcb, cv::COLOR_BGR2YCrCb);
                std::vector<uint8_t> ys;
                ys.reserve(static_cast<size_t>(roi.rows) * static_cast<size_t>(roi.cols));
                for (int r = 0; r < ycrcb.rows; ++r) {
                    const cv::Vec3b* p = ycrcb.ptr<cv::Vec3b>(r);
                    for (int c = 0; c < ycrcb.cols; ++c) ys.push_back(p[c][0]);
                }
                std::sort(ys.begin(), ys.end());
                return static_cast<double>(ys[(ys.size() * 5U) / 100U]);
            };

            // Measure Wide at 1.80x, then sweep through handoff (2.30x, 2.65x) so aligned p05 bridge learns,
            // then measure Pure Tele at 2.85x
            std::vector<uint8_t> j180, j230, j265, j285;
            REQUIRE(CAM_SUCCEEDED(sat_p05.SetZoomRatio(1.80f)));
            REQUIRE(CAM_SUCCEEDED(sat_p05.RenderZoomJpeg(df, 640, 360, 85, j180)));
            const double p05_wide = measure_p05(j180);

            REQUIRE(CAM_SUCCEEDED(sat_p05.SetZoomRatio(2.30f)));
            for (int k = 0; k < 4; ++k) {
                df.wide.seq = df.tele.seq = static_cast<uint64_t>(2 + k);
                REQUIRE(CAM_SUCCEEDED(sat_p05.RenderZoomJpeg(df, 640, 360, 85, j230)));
            }
            REQUIRE(CAM_SUCCEEDED(sat_p05.SetZoomRatio(2.65f)));
            for (int k = 0; k < 4; ++k) {
                df.wide.seq = df.tele.seq = static_cast<uint64_t>(10 + k);
                REQUIRE(CAM_SUCCEEDED(sat_p05.RenderZoomJpeg(df, 640, 360, 85, j265)));
            }
            REQUIRE(CAM_SUCCEEDED(sat_p05.SetZoomRatio(2.85f)));
            df.wide.seq = df.tele.seq = 20;
            REQUIRE(CAM_SUCCEEDED(sat_p05.RenderZoomJpeg(df, 640, 360, 85, j285)));
            const double p05_tele = measure_p05(j285);
            REQUIRE(std::fabs(p05_tele - p05_wide) <= 10.0);
        }

        // 41c. Issue 3 & Strict 55ms Steady-State Guardrail:
        // Steady-state 60fps deadline MUST stay strictly 55ms even during active SAT zoom;
        // only genuine sensor power-mode / AEB transitions relax to >=120ms.
        {
            REQUIRE(cam::application::DualCameraService::ComputeEffectiveDeadlineMs(16667ULL, true, false, false) == 55U);
            REQUIRE(cam::application::DualCameraService::ComputeEffectiveDeadlineMs(16667ULL, true, false, true) == 55U);
            REQUIRE(cam::application::DualCameraService::ComputeEffectiveDeadlineMs(33333ULL, true, false, true) == 110U);
            REQUIRE(cam::application::DualCameraService::ComputeEffectiveDeadlineMs(16667ULL, true, true, false) >= 120U);

            // FrameSyncEngine::IsPowerTransitionActive() remains true past 150ms post-switch (covers dual_grace!)
            auto w_ok = std::make_shared<MockCameraSource>(true, 0);
            auto t_ok = std::make_shared<MockCameraSource>(true, 0);
            cam::kmd_sync::FrameSyncEngine tr_eng(w_ok, t_ok);
            REQUIRE(CAM_SUCCEEDED(tr_eng.Configure(wp, tp)));
            REQUIRE(CAM_SUCCEEDED(tr_eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
            REQUIRE(CAM_SUCCEEDED(tr_eng.Start()));
            REQUIRE(CAM_SUCCEEDED(tr_eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            std::this_thread::sleep_for(std::chrono::milliseconds(140));
            REQUIRE(tr_eng.IsPowerTransitionActive());
            REQUIRE(CAM_SUCCEEDED(tr_eng.Stop()));
        }

        // 42. Diagnostic logs (NotifyUmdFrameDrop queue/age/skew, LibArgus >25ms gap),
        //     graceful RT/nice priority elevation, and zero-pin ZoomSatAlign / LSC reuse
        {
            // 42a. FrameSyncEngine::NotifyUmdFrameDrop captures wide_q/tele_q/ages/skew
            class SilentMockSource final : public cam::ports::ICameraSource {
            public:
                CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    return CAM_RESULT_E_TIMEOUT;
                }
                CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return open_; }
            private:
                std::atomic<bool> open_{false};
            };
            auto w_diag = std::make_shared<SilentMockSource>();
            auto t_diag = std::make_shared<SilentMockSource>();
            cam::kmd_sync::FrameSyncEngine diag_eng(w_diag, t_diag);
            REQUIRE(CAM_SUCCEEDED(diag_eng.Configure(wp, tp)));
            REQUIRE(CAM_SUCCEEDED(diag_eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            REQUIRE(CAM_SUCCEEDED(diag_eng.Start()));
            const uint64_t now_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
            auto w_fb = std::make_shared<cam::domain::FrameBuffer>();
            w_fb->valid = true;
            w_fb->camera_id = cam::domain::CameraId::WIDE;
            w_fb->seq = 101;
            w_fb->sof_ts_us = now_us - 10000ULL;
            w_fb->eof_ts_us = now_us - 5000ULL;
            diag_eng.OnSensorFrame(true, w_fb);
            // Single-camera stall: wide_q=1, tele_q=0 -> last_wide_age_ms >= 0, last_tele_age_ms == -1
            (void)diag_eng.NotifyUmdFrameDrop(901ULL, "TEST_SINGLE_STALL");
            const auto d1 = diag_eng.GetLastDropDiag();
            REQUIRE(d1.wide_q_size == 1U);
            REQUIRE(d1.tele_q_size == 0U);
            REQUIRE(d1.last_wide_age_ms >= 0.0 && d1.last_wide_age_ms < 500.0);
            REQUIRE(d1.last_tele_age_ms < 0.0);

            // Skewed pair: feed matching Tele +6.0ms SOF so last_phase_delta_us = +6000us, then verify skew_ms
            auto t_fb = std::make_shared<cam::domain::FrameBuffer>();
            t_fb->valid = true;
            t_fb->camera_id = cam::domain::CameraId::TELE;
            t_fb->seq = 201;
            t_fb->sof_ts_us = w_fb->sof_ts_us + 6000ULL;
            t_fb->eof_ts_us = now_us - 2000ULL;
            diag_eng.OnSensorFrame(false, t_fb);
            (void)diag_eng.NotifyUmdFrameDrop(902ULL, "TEST_SKEW_DIAG");
            const auto d2 = diag_eng.GetLastDropDiag();
            REQUIRE(d2.last_wide_age_ms >= 0.0);
            REQUIRE(d2.last_tele_age_ms >= 0.0);
            REQUIRE(std::fabs(d2.skew_ms - 6.0) < 0.1);
            REQUIRE(CAM_SUCCEEDED(diag_eng.Stop()));

            // 42b. LibArgusSource::CheckFrameIntervalGapMs (>25ms warning trigger)
            double dt_ms = 0.0;
            REQUIRE(!cam::adapters::outbound::LibArgusSource::CheckFrameIntervalGapMs(0ULL, 100000ULL, dt_ms));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::CheckFrameIntervalGapMs(100000ULL, 116667ULL, dt_ms));
            REQUIRE(dt_ms > 16.0 && dt_ms < 17.0);
            REQUIRE(!cam::adapters::outbound::LibArgusSource::CheckFrameIntervalGapMs(100000ULL, 125000ULL, dt_ms));
            REQUIRE(cam::adapters::outbound::LibArgusSource::CheckFrameIntervalGapMs(100000ULL, 128500ULL, dt_ms));
            REQUIRE(std::fabs(dt_ms - 28.5) < 1e-3);

            // 42c. Graceful RT/nice elevation helper never fails/crashes under any privilege level
            std::atomic<int> sched_res{-1};
            std::thread prio_thr([&]() {
                const auto r = cam::core::ElevateCurrentThreadPriority("TEST_RT_PRIO", 15, -20);
                sched_res.store(static_cast<int>(r), std::memory_order_relaxed);
            });
            prio_thr.join();
            const int sr = sched_res.load(std::memory_order_relaxed);
            REQUIRE(sr == static_cast<int>(cam::core::ThreadSchedResult::kRtFifoApplied) ||
                    sr == static_cast<int>(cam::core::ThreadSchedResult::kNiceFallbackApplied) ||
                    sr == static_cast<int>(cam::core::ThreadSchedResult::kUnchangedNoPermission));

            // 42d. OnlineSpatialAligner::ShouldRunNow lock-free throttle & early DMA-BUF release callback
            cam::application::OnlineSpatialAligner fast_al;
            REQUIRE(fast_al.ShouldRunNow(false));
            cam::domain::FrameBuffer wf_al{};
            cam::domain::FrameBuffer tf_al{};
            wf_al.valid = tf_al.valid = true;
            wf_al.format = tf_al.format = cam::domain::PixelFormat::NV12;
            wf_al.width = tf_al.width = 640;
            wf_al.height = tf_al.height = 360;
            wf_al.stride = tf_al.stride = 640;
            wf_al.uv_stride = tf_al.uv_stride = 640;
            wf_al.data.assign(640U * 360U * 3U / 2U, 128U);
            tf_al.data.assign(640U * 360U * 3U / 2U, 128U);
            bool released_early = false;
            (void)fast_al.Update(wf_al, tf_al, false, false, [&]() { released_early = true; });
            REQUIRE(released_early);
            // Immediately after Update(), lock-free throttle skips redundant DRQ submission!
            REQUIRE(!fast_al.ShouldRunNow(false));
            fast_al.Reset();
            REQUIRE(fast_al.ShouldRunNow(false));
        }

        // 43. FrameSyncEngine transient 12.5-20ms SOF jitter tolerance vs true cross-frame eviction
        //     & BoostProcessNiceByName graceful fallback
        {
            class SilentJitSource final : public cam::ports::ICameraSource {
            public:
                CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    return CAM_RESULT_E_TIMEOUT;
                }
                CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return open_; }
            private:
                std::atomic<bool> open_{false};
            };

            auto make_fb = [](cam::domain::CameraId id, uint64_t seq, uint64_t sof_us) {
                auto fb = std::make_shared<cam::domain::FrameBuffer>();
                fb->valid = true;
                fb->camera_id = id;
                fb->seq = seq;
                fb->sof_ts_us = sof_us;
                fb->eof_ts_us = sof_us + 2000ULL;
                fb->meta.frame_duration_ns = 16666667ULL;
                return fb;
            };

            // 43a. Locked transient jitter (+12.56ms, -13.90ms, single-shot +19.96ms) with q=1/1 -> 0 drops!
            {
                auto w_s = std::make_shared<SilentJitSource>();
                auto t_s = std::make_shared<SilentJitSource>();
                cam::kmd_sync::FrameSyncEngine jeng(w_s, t_s);
                REQUIRE(CAM_SUCCEEDED(jeng.Configure(wp, tp)));
                REQUIRE(CAM_SUCCEEDED(jeng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                REQUIRE(CAM_SUCCEEDED(jeng.Start()));
                const uint64_t P = 16667ULL;
                const uint64_t base = 50000000ULL;
                const int64_t deltas[6] = {3020LL, 12560LL, 3020LL, -13900LL, 3020LL, 19960LL};
                for (int i = 0; i < 6; ++i) {
                    const uint64_t ws = base + static_cast<uint64_t>(i) * P;
                    const uint64_t ts = static_cast<uint64_t>(static_cast<int64_t>(ws) + deltas[i]);
                    jeng.OnSensorFrame(true, make_fb(cam::domain::CameraId::WIDE, static_cast<uint64_t>(i + 1), ws));
                    jeng.OnSensorFrame(false, make_fb(cam::domain::CameraId::TELE, static_cast<uint64_t>(i + 1), ts));
                    std::shared_ptr<cam::domain::SyncedDualFrame> sf;
                    REQUIRE(CAM_SUCCEEDED(jeng.PopReadySyncedFrame(100, sf)));
                    REQUIRE(sf && !sf->degraded);
                }
                const auto st = jeng.GetStats();
                REQUIRE(CAM_SUCCEEDED(jeng.Stop()));
                REQUIRE(st.matched_pairs == 6U);
                REQUIRE(st.wide_queue_drops == 0U);
                REQUIRE(st.tele_queue_drops == 0U);
                // PLL anchor must remain pinned to steady-state +3.02ms, NOT +19.96ms!
                REQUIRE(st.last_phase_delta_us == 3020LL);
            }

            // 43b. Persistent 2-frame +19.96ms slip MUST evict on 2nd frame (no permanent 1-frame mis-pair)
            //      and true cross-frame stale (>25ms) MUST evict immediately on 1st frame!
            {
                auto w_s = std::make_shared<SilentJitSource>();
                auto t_s = std::make_shared<SilentJitSource>();
                cam::kmd_sync::FrameSyncEngine seng(w_s, t_s);
                REQUIRE(CAM_SUCCEEDED(seng.Configure(wp, tp)));
                REQUIRE(CAM_SUCCEEDED(seng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                REQUIRE(CAM_SUCCEEDED(seng.Start()));
                const uint64_t P = 16667ULL;
                const uint64_t base = 60000000ULL;
                // Lock at +3.00ms
                seng.OnSensorFrame(true, make_fb(cam::domain::CameraId::WIDE, 1, base));
                seng.OnSensorFrame(false, make_fb(cam::domain::CameraId::TELE, 1, base + 3000ULL));
                std::shared_ptr<cam::domain::SyncedDualFrame> sf;
                REQUIRE(CAM_SUCCEEDED(seng.PopReadySyncedFrame(100, sf)));
                // Frame 2: single-shot +19.96ms absorbed (streak=1)
                seng.OnSensorFrame(true, make_fb(cam::domain::CameraId::WIDE, 2, base + P));
                seng.OnSensorFrame(false, make_fb(cam::domain::CameraId::TELE, 2, base + P + 19960ULL));
                REQUIRE(CAM_SUCCEEDED(seng.PopReadySyncedFrame(100, sf)));
                REQUIRE(seng.GetStats().wide_queue_drops == 0U);
                // Frame 3: 2nd consecutive +19.96ms -> MUST drop stale WIDE #3 and re-lock WIDE #4 to TELE #3!
                seng.OnSensorFrame(true, make_fb(cam::domain::CameraId::WIDE, 3, base + 2 * P));
                seng.OnSensorFrame(false, make_fb(cam::domain::CameraId::TELE, 3, base + 2 * P + 19960ULL));
                REQUIRE(seng.GetStats().wide_queue_drops == 1U);
                seng.OnSensorFrame(true, make_fb(cam::domain::CameraId::WIDE, 4, base + 3 * P));
                REQUIRE(CAM_SUCCEEDED(seng.PopReadySyncedFrame(100, sf)));
                REQUIRE(sf && std::llabs(sf->phase_delta_us - 3293LL) <= 50LL);
                // Frame 5: true cross-frame stale (+26.0ms > 24.17ms) -> dropped immediately on 1st frame!
                seng.OnSensorFrame(true, make_fb(cam::domain::CameraId::WIDE, 5, base + 4 * P));
                seng.OnSensorFrame(false, make_fb(cam::domain::CameraId::TELE, 4, base + 4 * P + 26000ULL));
                REQUIRE(seng.GetStats().wide_queue_drops == 2U);
                REQUIRE(CAM_SUCCEEDED(seng.Stop()));
            }

            // 43c. BoostProcessNiceByName handles nonexistent process gracefully (0 boosted, no error)
            REQUIRE(cam::core::BoostProcessNiceByName("__nonexistent_cam_daemon_xyz__", -10) == 0U);
        }

        // 44. Single-frame verify_zoom_continuity.py sweep (1.0x->4.0x, 1 frame/step, NO warmup loop!):
        //     Wide(1.80x) p05 ~31 + Tele washed-out shadows + FOV center brightness gradient ->
        //     Tele(2.85x)-Wide(1.80x) p05 MUST stay within [-6, +6], Handoff Max Step <= 6, Cr/Cb <= 3.5!
        {
            const int W = 1280, H = 720;
            cv::Mat wy(H, W, CV_8UC1, cv::Scalar(120));
            // Outer dark shadows visible at 1.80x (studio Y=42 -> ~30 BGR)
            cv::rectangle(wy, cv::Rect(220, 130, 170, 460), cv::Scalar(42), cv::FILLED);
            cv::rectangle(wy, cv::Rect(890, 130, 170, 460), cv::Scalar(44), cv::FILLED);
            // Rich unique ORB texture in central region (darks at studio Y=52 -> ~42 BGR)
            uint32_t rng = 9876543U;
            auto nxt = [&]() -> uint32_t { rng = rng * 1664525U + 1013904223U; return rng; };
            for (int i = 0; i < 110; ++i) {
                const int x = 350 + static_cast<int>(nxt() % 560);
                const int y = 180 + static_cast<int>(nxt() % 340);
                const int rw = 24 + static_cast<int>(nxt() % 46);
                const int rh = 20 + static_cast<int>(nxt() % 38);
                const bool is_dark = (i % 4 == 0);
                cv::rectangle(wy, cv::Rect(x, y, rw, rh), cv::Scalar(is_dark ? 52 : (138 + (i % 65))), -1);
                cv::line(wy, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(222), 2);
            }
            cv::Mat ty;
            cv::Mat M_245 = cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), 0.0, 2.45);
            cv::warpAffine(wy, ty, M_245, cv::Size(W, H), cv::INTER_LINEAR);
            // Inject optical veiling glare (+22 studio lift in dark shadows on Tele -> p05 ~65 raw!)
            for (int r = 0; r < H; ++r) {
                uint8_t* p = ty.ptr<uint8_t>(r);
                for (int c = 0; c < W; ++c) {
                    if (p[c] < 105) {
                        const float f = static_cast<float>(105 - p[c]) / 105.0f;
                        p[c] = static_cast<uint8_t>(std::min(235, static_cast<int>(p[c] + 28.0f * f)));
                    }
                }
            }

            auto mk_nv12 = [&](cam::domain::CameraId cid, const cv::Mat& ym, uint64_t seq) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cid;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W; fb.height = H; fb.stride = W; fb.uv_stride = W;
                fb.seq = seq;
                fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U, 128U);
                std::memcpy(fb.data.data(), ym.data, static_cast<size_t>(W) * H);
                return fb;
            };
            cam::domain::SyncedDualFrame df{};
            df.wide = mk_nv12(cam::domain::CameraId::WIDE, wy, 1);
            df.tele = mk_nv12(cam::domain::CameraId::TELE, ty, 1);

            cam::application::ZoomSatController sat_cont;
            sat_cont.SetSmoothDurationMs(0U);
            sat_cont.SetDefaultOpticalScale(2.45f);
            sat_cont.SetShadowToeParams(true, 0.15f, 0.20f);
            REQUIRE(CAM_SUCCEEDED(sat_cont.OnSyncedFrame(df, true)));

            struct SweepMetric { double p05; double cr; double cb; };
            auto sample_m = [](const std::vector<uint8_t>& jpg) -> SweepMetric {
                cv::Mat im = cv::imdecode(jpg, cv::IMREAD_COLOR);
                cv::Mat roi = im(cv::Rect(im.cols * 20 / 100, im.rows * 18 / 100,
                                          im.cols * 60 / 100, im.rows * 64 / 100));
                cv::Mat ycrcb;
                cv::cvtColor(roi, ycrcb, cv::COLOR_BGR2YCrCb);
                std::vector<uint8_t> ys;
                ys.reserve(static_cast<size_t>(roi.rows) * static_cast<size_t>(roi.cols));
                double sum_cr = 0.0, sum_cb = 0.0;
                for (int r = 0; r < ycrcb.rows; ++r) {
                    const cv::Vec3b* p = ycrcb.ptr<cv::Vec3b>(r);
                    for (int c = 0; c < ycrcb.cols; ++c) {
                        ys.push_back(p[c][0]);
                        sum_cr += p[c][1];
                        sum_cb += p[c][2];
                    }
                }
                std::sort(ys.begin(), ys.end());
                const double n = static_cast<double>(ys.size());
                return {static_cast<double>(ys[(ys.size() * 5U) / 100U]), sum_cr / n, sum_cb / n};
            };

            const float ratios[] = {1.00f, 1.80f, 2.15f, 2.30f, 2.45f, 2.55f, 2.70f, 2.85f, 3.20f, 4.00f};
            std::vector<SweepMetric> ms;
            for (size_t i = 0; i < sizeof(ratios) / sizeof(ratios[0]); ++i) {
                REQUIRE(CAM_SUCCEEDED(sat_cont.SetZoomRatio(ratios[i])));
                df.wide.seq = df.tele.seq = static_cast<uint64_t>(2 + i);
                cam::domain::SyncedDualFrame step_df = df;
                if (i == 9U) {
                    // Simulate SINGLE_TELE cooldown at 4.00x (Wide powered off!)
                    step_df.wide = cam::domain::FrameBuffer{};
                }
                std::vector<uint8_t> jpg;
                REQUIRE(CAM_SUCCEEDED(sat_cont.RenderZoomJpeg(step_df, 960, 540, 80, jpg)));
                ms.push_back(sample_m(jpg));
            }
            // Indices 1..8 = 1.80x..3.20x (exact verify_zoom_continuity.py handoff segment)
            double max_p05_step = 0.0, max_cr_step = 0.0, max_cb_step = 0.0;
            for (size_t i = 1; i < 8; ++i) {
                max_p05_step = std::max(max_p05_step, std::fabs(ms[i + 1].p05 - ms[i].p05));
                max_cr_step = std::max(max_cr_step, std::fabs(ms[i + 1].cr - ms[i].cr));
                max_cb_step = std::max(max_cb_step, std::fabs(ms[i + 1].cb - ms[i].cb));
            }
            const double tele_vs_wide_p05 = ms[7].p05 - ms[1].p05;  // 2.85x vs 1.80x
            const double single_tele_vs_wide_p05 = ms[9].p05 - ms[1].p05;  // 4.00x SINGLE_TELE vs 1.80x
            REQUIRE(max_p05_step <= 6.0);
            REQUIRE(max_cr_step <= 3.5);
            REQUIRE(max_cb_step <= 3.5);
            REQUIRE(std::fabs(tele_vs_wide_p05) <= 6.0);
            REQUIRE(std::fabs(single_tele_vs_wide_p05) <= 6.0);
        }
    }

    // 43. Item 8: 3A-Sync LSC Chroma Decoupling, Tele CCM Decoupling, Smooth Ramp Reset & 60fps Auto-AE
    {
        // 43a. 3A-Sync ON must NOT pre-apply tele_lsc chroma gains before cb_delta/cr_delta
        //      (prevents closed-loop from crushing wb_trim_r_/b_ to ~0.83/0.80 and turning Tele green/cyan)
        {
            struct Mock3ACcmSource final : public cam::ports::ICameraSource {
                CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
                CamResult Close() override { return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return true; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
                bool Supports3AControl() const override { return true; }
                cam::domain::Sensor3ACapability Get3ACapability() const override {
                    cam::domain::Sensor3ACapability c{};
                    c.supports_hw_ae = true;
                    c.supports_hw_awb = true;
                    c.supports_hw_ccm = true;
                    c.min_exp_ns = 100000ULL;
                    c.max_exp_ns = 16170000ULL;
                    c.min_gain = 1.0f;
                    c.max_gain = 10.625f;
                    c.min_isp_gain = 1.0f;
                    c.max_isp_gain = 8.0f;
                    return c;
                }
                CamResult Apply3AControl(const cam::domain::Sensor3AControl& c) override {
                    last_ctrl = c;
                    ++applies;
                    return CAM_RESULT_SUCCESS;
                }
                CamResult SetExposureCompensation(float ev) override {
                    last_ev = ev;
                    ++ev_calls;
                    return CAM_RESULT_SUCCESS;
                }
                cam::domain::Sensor3AControl last_ctrl{};
                int applies{0};
                float last_ev{0.0f};
                int ev_calls{0};
            };

            cam::application::ColorShadingCorrector lsc("config/lenses/cam1_lsc_3.6mm.txt");
            if (!lsc.IsCalibrated()) {
                (void)lsc.LoadFromFile("config/lenses/cam1_lsc_3.6mm.txt");
            }
            if (!lsc.IsCalibrated()) {
                (void)lsc.LoadFromFile("/home/aa/Camera/config/lenses/cam1_lsc_3.6mm.txt");
            }
            REQUIRE(lsc.IsActive());

            auto make_nv12_core_edge = [](int w, int h, uint8_t yv, uint8_t cb_c, uint8_t cr_c,
                                          uint8_t cb_e, uint8_t cr_e) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = w;
                fb.height = h;
                fb.stride = w;
                fb.uv_stride = w;
                fb.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U / 2U);
                std::memset(fb.data.data(), yv, static_cast<size_t>(w) * static_cast<size_t>(h));
                uint8_t* uv = fb.data.data() + static_cast<size_t>(w) * static_cast<size_t>(h);
                for (int r = 0; r < h / 2; ++r) {
                    const float ny = static_cast<float>(r * 2) / static_cast<float>(h - 1);
                    for (int c = 0; c < w / 2; ++c) {
                        const float nx = static_cast<float>(c * 2) / static_cast<float>(w - 1);
                        const bool in_core = (nx >= 0.22f && nx <= 0.78f && ny >= 0.22f && ny <= 0.78f);
                        uv[r * w + c * 2 + 0] = in_core ? cb_c : cb_e;
                        uv[r * w + c * 2 + 1] = in_core ? cr_c : cr_e;
                    }
                }
                return fb;
            };

            cam::domain::SyncedDualFrame pair{};
            // Wide is neutral (128,128); Tele is neutral in central core with strong pink CRA at outer edges!
            pair.wide = make_nv12_core_edge(320, 180, 128, 128, 128, 128, 128);
            pair.tele = make_nv12_core_edge(320, 180, 128, 128, 128, 134, 166);
            pair.wide.meta.exposure_ns = 10000000ULL;
            pair.wide.meta.analog_gain = 4.0f;
            pair.wide.meta.isp_digital_gain = 1.0f;
            pair.wide.meta.awb_valid = true;
            pair.wide.meta.awb_gains[0] = 1.75f;
            pair.wide.meta.awb_gains[1] = 1.0f;
            pair.wide.meta.awb_gains[2] = 1.0f;
            pair.wide.meta.awb_gains[3] = 1.55f;
            pair.wide.meta.ccm_valid = true;
            const float wide_ccm[9] = {1.65f, -0.45f, -0.20f, -0.15f, 1.30f, -0.15f, -0.10f, -0.35f, 1.45f};
            for (int i = 0; i < 9; ++i) pair.wide.meta.ccm[i] = wide_ccm[i];
            pair.tele.meta = pair.wide.meta;
            const float tele_native_ccm[9] = {1.20f, -0.10f, -0.10f, -0.05f, 1.10f, -0.05f, -0.05f, -0.10f, 1.15f};
            for (int i = 0; i < 9; ++i) pair.tele.meta.ccm[i] = tele_native_ccm[i];

            cam::domain::SpatialAlignment al{};
            al.valid = true;
            al.scale = 2.0f;
            al.affine_w2t[0] = 2.0f; al.affine_w2t[1] = 0.0f; al.affine_w2t[2] = -160.0f;
            al.affine_w2t[3] = 0.0f; al.affine_w2t[4] = 2.0f; al.affine_w2t[5] = -90.0f;

            auto slave = std::make_shared<Mock3ACcmSource>();
            cam::application::ThreeASyncController ctrl(slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            ctrl.SetSlaveSaturationGain(1.00f);

            cam::application::ThreeASyncDecision dec{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dec, &al, &lsc)));
            REQUIRE(std::fabs(dec.cb_delta) < 1.0f);
            REQUIRE(std::fabs(dec.cr_delta) < 1.0f);
            // Post-LSC luminance tracking: cam1_lsc_3.6mm outer gain_r<1 & dehaze darken post-LSC Y,
            // so 3A-Sync MUST see negative y_delta (< -1.5Y) rather than ignoring LSC luma attenuation!
            REQUIRE(dec.y_delta < -1.5f);
            // Matched-illuminant CCM: MUST apply Master (Wide)'s clean CCM in AWB_MODE_MANUAL
            // (leaving apply_ccm=false in LibArgus AWB_MODE_MANUAL amplifies magenta color cast!).
            REQUIRE(dec.target_ctrl.apply_ccm);
            REQUIRE(std::fabs(dec.target_ctrl.ccm[0] - wide_ccm[0]) < 0.01f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dec)));

            // After settle window, wb_trim_r_/b_ MUST stay ~1.00 (NEVER crushed by center LSC gain!)
            std::this_thread::sleep_for(std::chrono::milliseconds(85));
            cam::application::ThreeASyncDecision dec2{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dec2, &al, &lsc)));
            const auto st = ctrl.GetStats();
            REQUIRE(std::fabs(st.wb_trim_r - 1.0f) < 0.01f);
            REQUIRE(std::fabs(st.wb_trim_b - 1.0f) < 0.01f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dec2)));

            // 43b. Matched-illuminant Tele CCM: non-unity sat_gain composes onto Wide's clean CCM,
            //      explicit SetTeleCalibratedCcm overrides cleanly, and missing Wide CCM falls back
            //      to Tele's own captured CCM.
            ctrl.SetSlaveSaturationGain(1.10f);
            std::this_thread::sleep_for(std::chrono::milliseconds(55));
            cam::application::ThreeASyncDecision dec_wide_sat{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dec_wide_sat, &al, &lsc)));
            REQUIRE(dec_wide_sat.should_apply_hw);
            REQUIRE(dec_wide_sat.target_ctrl.apply_ccm);
            float expected_wide_sat[9]{};
            cam::application::ThreeASyncController::ApplySaturationToCcm(wide_ccm, 1.10f, expected_wide_sat);
            REQUIRE(std::fabs(dec_wide_sat.target_ctrl.ccm[0] - expected_wide_sat[0]) < 0.02f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dec_wide_sat)));

            const float cal_ccm[9] = {1.30f, -0.20f, -0.10f, -0.10f, 1.20f, -0.10f, 0.0f, -0.15f, 1.15f};
            ctrl.SetSlaveSaturationGain(1.00f);
            ctrl.SetTeleCalibratedCcm(cal_ccm, true);
            REQUIRE(ctrl.HasTeleCalibratedCcm());
            std::this_thread::sleep_for(std::chrono::milliseconds(55));
            cam::application::ThreeASyncDecision dec_cal{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dec_cal, &al, &lsc)));
            REQUIRE(dec_cal.should_apply_hw);
            REQUIRE(dec_cal.target_ctrl.apply_ccm);
            REQUIRE(std::fabs(dec_cal.target_ctrl.ccm[0] - 1.30f) < 0.005f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dec_cal)));

            // Fallback when Master has no CCM: uses Tele's own captured CCM cleanly
            {
                auto fb_slave = std::make_shared<Mock3ACcmSource>();
                cam::application::ThreeASyncController fb_ctrl(
                    fb_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
                cam::domain::SyncedDualFrame no_wccm = pair;
                no_wccm.wide.meta.ccm_valid = false;
                cam::application::ThreeASyncDecision dec_fb{};
                REQUIRE(CAM_SUCCEEDED(fb_ctrl.ComputeMasterDecision(no_wccm, dec_fb, &al, &lsc)));
                REQUIRE(dec_fb.target_ctrl.apply_ccm);
                REQUIRE(std::fabs(dec_fb.target_ctrl.ccm[0] - tele_native_ccm[0]) < 0.01f);
            }

            // 43c. Relaxed wb_trim bounds [0.45, 1.35], Wide-only neutral filter on heavy magenta,
            //      unaligned LSC convergence, and zero-purple OFF -> MASTER_SLAVE_ALL AWB+CCM ramp
            // Heavy magenta Tele (cb=162, cr=166 -> |tcb-128|>24!) MUST drive wb_trim BELOW 0.88f
            // and clamp safely at >= 0.45f (no longer pinned at 0.88f!).
            cam::domain::SyncedDualFrame magenta = pair;
            magenta.tele = make_nv12_core_edge(320, 180, 128, 162, 166, 162, 166);
            magenta.tele.meta = pair.tele.meta;
            for (int iter = 0; iter < 5; ++iter) {
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
                cam::application::ThreeASyncDecision dmag{};
                REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(magenta, dmag, &al, &lsc)));
                REQUIRE(dmag.cb_delta > 25.0f);
                REQUIRE(dmag.cr_delta > 25.0f);
                if (dmag.should_apply_hw) {
                    REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dmag)));
                }
            }
            REQUIRE(ctrl.GetStats().wb_trim_r < 0.70f);
            REQUIRE(ctrl.GetStats().wb_trim_b < 0.70f);
            REQUIRE(ctrl.GetStats().wb_trim_r >= 0.45f);
            REQUIRE(ctrl.GetStats().wb_trim_b >= 0.45f);

            // Unaligned + LSC active with strong magenta MUST ALSO converge wb_trim below 0.88f
            {
                auto unal_slave = std::make_shared<Mock3ACcmSource>();
                cam::application::ThreeASyncController unal_ctrl(
                    unal_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
                cam::application::ThreeASyncDecision du0{};
                REQUIRE(CAM_SUCCEEDED(unal_ctrl.ComputeMasterDecision(magenta, du0, nullptr, &lsc)));
                REQUIRE(CAM_SUCCEEDED(unal_ctrl.ApplySlaveControl(du0)));
                for (int iter = 0; iter < 3; ++iter) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    cam::application::ThreeASyncDecision du{};
                    REQUIRE(CAM_SUCCEEDED(unal_ctrl.ComputeMasterDecision(magenta, du, nullptr, &lsc)));
                    if (du.should_apply_hw) {
                        REQUIRE(CAM_SUCCEEDED(unal_ctrl.ApplySlaveControl(du)));
                    }
                }
                REQUIRE(unal_ctrl.GetStats().wb_trim_r < 0.80f);
                REQUIRE(unal_ctrl.GetStats().wb_trim_b < 0.80f);
                REQUIRE(unal_ctrl.GetStats().wb_trim_r >= 0.45f);
            }

            // Green-cast upper bound check: wb_trim never exceeds 1.35f
            {
                auto grn_slave = std::make_shared<Mock3ACcmSource>();
                cam::application::ThreeASyncController grn_ctrl(
                    grn_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
                cam::domain::SyncedDualFrame green_f = pair;
                green_f.tele = make_nv12_core_edge(320, 180, 128, 92, 92, 92, 92);
                green_f.tele.meta = pair.tele.meta;
                cam::application::ThreeASyncDecision dg0{};
                REQUIRE(CAM_SUCCEEDED(grn_ctrl.ComputeMasterDecision(green_f, dg0, &al, &lsc)));
                REQUIRE(CAM_SUCCEEDED(grn_ctrl.ApplySlaveControl(dg0)));
                for (int iter = 0; iter < 5; ++iter) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    cam::application::ThreeASyncDecision dg{};
                    REQUIRE(CAM_SUCCEEDED(grn_ctrl.ComputeMasterDecision(green_f, dg, &al, &lsc)));
                    if (dg.should_apply_hw) {
                        REQUIRE(CAM_SUCCEEDED(grn_ctrl.ApplySlaveControl(dg)));
                    }
                }
                REQUIRE(grn_ctrl.GetStats().wb_trim_r > 1.15f);
                REQUIRE(grn_ctrl.GetStats().wb_trim_r <= 1.3501f);
                REQUIRE(grn_ctrl.GetStats().wb_trim_b > 1.15f);
                REQUIRE(grn_ctrl.GetStats().wb_trim_b <= 1.3501f);
            }

            // Toggle MASTER_SLAVE_ALL -> MASTER_SLAVE_AE -> OFF -> MASTER_SLAVE_ALL:
            // Learned physical wb_trim (< 0.70) MUST be preserved (NEVER reset to 1.00 or overwritten
            // by uncalibrated Auto-AWB ratio), and Frame 0 MUST commit calibrated AWB + CCM atomically!
            const float learned_trim_r = ctrl.GetStats().wb_trim_r;
            const float learned_trim_b = ctrl.GetStats().wb_trim_b;
            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::MASTER_SLAVE_AE)));
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_r - learned_trim_r) < 0.001f);
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_b - learned_trim_b) < 0.001f);
            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::OFF)));
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_r - learned_trim_r) < 0.001f);
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_b - learned_trim_b) < 0.001f);
            REQUIRE(!ctrl.IsAwbRampActive());
            cam::application::ThreeASyncDecision dunlock{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dunlock, &al, &lsc)));
            REQUIRE(dunlock.should_apply_hw && !dunlock.target_ctrl.manual_ae);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dunlock)));

            // Even if Tele Auto-AWB during OFF reports high gains (1.62, 1.54 ~= Wide 1.65, 1.52),
            // re-entering MASTER_SLAVE_ALL MUST keep learned wb_trim and apply calibrated AWB+CCM
            // atomically on Frame 0 (zero 300ms purple transient!).
            std::this_thread::sleep_for(std::chrono::milliseconds(55));
            cam::domain::SyncedDualFrame off_high_auto = pair;
            off_high_auto.wide.meta.awb_gains[0] = 1.65f;
            off_high_auto.wide.meta.awb_gains[3] = 1.52f;
            off_high_auto.tele.meta.awb_gains[0] = 1.62f;
            off_high_auto.tele.meta.awb_gains[3] = 1.54f;
            cam::application::ThreeASyncDecision doff_keep{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(off_high_auto, doff_keep, &al, &lsc)));
            REQUIRE(!doff_keep.should_apply_hw);
            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL)));
            REQUIRE(!ctrl.IsAwbRampActive());
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_r - learned_trim_r) < 0.001f);
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_b - learned_trim_b) < 0.001f);
            cam::application::ThreeASyncDecision r_atomic{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(off_high_auto, r_atomic, &al, &lsc)));
            REQUIRE(r_atomic.should_apply_hw && r_atomic.target_ctrl.manual_ae &&
                    r_atomic.target_ctrl.manual_awb && r_atomic.target_ctrl.apply_ccm);
            REQUIRE(std::fabs(r_atomic.target_ctrl.awb_gains[0] - 1.65f * learned_trim_r) < 0.01f);
            REQUIRE(std::fabs(r_atomic.target_ctrl.awb_gains[3] - 1.52f * learned_trim_b) < 0.01f);
            REQUIRE(std::fabs(r_atomic.target_ctrl.ccm[0] - cal_ccm[0]) < 0.01f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(r_atomic)));

            // Cold-start OFF -> MASTER_SLAVE_ALL (after ResetWbTrims): seeds wb_trim immediately
            // from Tele's live tele_awb/wide_awb ratio (~0.70, NOT 1.00!) and commits AWB+CCM atomically
            // on Frame 0!
            ctrl.ResetWbTrims();
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_r - 1.0f) < 0.001f);
            REQUIRE(std::fabs(ctrl.GetStats().wb_trim_b - 1.0f) < 0.001f);
            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::OFF)));
            cam::application::ThreeASyncDecision dunlock2{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, dunlock2, &al, &lsc)));
            REQUIRE(dunlock2.should_apply_hw && !dunlock2.target_ctrl.manual_ae);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(dunlock2)));

            std::this_thread::sleep_for(std::chrono::milliseconds(55));
            cam::domain::SyncedDualFrame off_f = pair;
            off_f.wide.meta.awb_gains[0] = 2.00f;
            off_f.wide.meta.awb_gains[3] = 1.80f;
            off_f.tele = make_nv12_core_edge(320, 180, 128, 118, 118, 134, 166);
            off_f.tele.meta = pair.tele.meta;
            off_f.tele.meta.awb_gains[0] = 1.30f;
            off_f.tele.meta.awb_gains[3] = 1.20f;
            cam::application::ThreeASyncDecision doff{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(off_f, doff, &al, &lsc)));
            REQUIRE(!doff.should_apply_hw);

            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL)));
            const auto seeded_st = ctrl.GetStats();
            // Expected seed: (1.30/2.00)*(1 + 0.008*10) = 0.702, (1.20/1.80)*(1 + 0.008*10) = 0.720
            REQUIRE(seeded_st.wb_trim_r > 0.65f && seeded_st.wb_trim_r < 0.76f);
            REQUIRE(seeded_st.wb_trim_b > 0.67f && seeded_st.wb_trim_b < 0.78f);
            cam::application::ThreeASyncDecision r0{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(off_f, r0, &al, &lsc)));
            REQUIRE(r0.should_apply_hw && r0.target_ctrl.manual_ae &&
                    r0.target_ctrl.manual_awb && r0.target_ctrl.apply_ccm);
            REQUIRE(r0.target_ctrl.awb_gains[0] > 1.34f && r0.target_ctrl.awb_gains[0] < 1.50f);
            REQUIRE(r0.target_ctrl.awb_gains[3] > 1.24f && r0.target_ctrl.awb_gains[3] < 1.40f);
            REQUIRE(std::fabs(r0.target_ctrl.ccm[0] - cal_ccm[0]) < 0.01f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(r0)));

            // Atomic AWB+CCM guard: on a HW-CCM backend with NO valid CCM yet, NEVER submit
            // desynced manual_awb=true + apply_ccm=false!
            {
                auto noccm_slave = std::make_shared<Mock3ACcmSource>();
                cam::application::ThreeASyncController noccm_ctrl(
                    noccm_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
                cam::domain::SyncedDualFrame no_ccm = pair;
                no_ccm.wide.meta.ccm_valid = false;
                no_ccm.tele.meta.ccm_valid = false;
                cam::application::ThreeASyncDecision d_noccm{};
                REQUIRE(CAM_SUCCEEDED(noccm_ctrl.ComputeMasterDecision(no_ccm, d_noccm, &al, &lsc)));
                REQUIRE(d_noccm.should_apply_hw && d_noccm.target_ctrl.manual_ae);
                REQUIRE(!d_noccm.target_ctrl.manual_awb);
                REQUIRE(!d_noccm.target_ctrl.apply_ccm);
            }

            // SetInitialWbTrim prior validation, cold-start seeding, and preservation across OFF -> ALL
            {
                auto p_slave = std::make_shared<Mock3ACcmSource>();
                cam::application::ThreeASyncController p_ctrl(
                    p_slave, cam::domain::ThreeASyncMode::OFF);
                p_ctrl.SetInitialWbTrim(0.30f, 1.00f);  // Out-of-range (<0.45) rejected
                REQUIRE(std::fabs(p_ctrl.GetStats().wb_trim_r - 1.0f) < 0.001f);
                p_ctrl.SetInitialWbTrim(0.62f, 0.65f);
                REQUIRE(std::fabs(p_ctrl.GetStats().wb_trim_r - 0.62f) < 0.001f);
                REQUIRE(std::fabs(p_ctrl.GetStats().wb_trim_b - 0.65f) < 0.001f);
                cam::application::ThreeASyncDecision p_off{};
                REQUIRE(CAM_SUCCEEDED(p_ctrl.ComputeMasterDecision(off_high_auto, p_off, &al, &lsc)));
                REQUIRE(CAM_SUCCEEDED(p_ctrl.SetMode(cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL)));
                cam::application::ThreeASyncDecision p_on{};
                REQUIRE(CAM_SUCCEEDED(p_ctrl.ComputeMasterDecision(off_high_auto, p_on, &al, &lsc)));
                REQUIRE(p_on.should_apply_hw && p_on.target_ctrl.manual_awb && p_on.target_ctrl.apply_ccm);
                REQUIRE(std::fabs(p_on.target_ctrl.awb_gains[0] - 1.65f * 0.62f) < 0.01f);
                REQUIRE(std::fabs(p_on.target_ctrl.awb_gains[3] - 1.52f * 0.65f) < 0.01f);
            }

            // 43e. Closed-loop brightness convergence (dY=-11.33 -> |y_mean_diff| <= 5.0) with LSC active
            {
                auto lum_slave = std::make_shared<Mock3ACcmSource>();
                cam::application::ThreeASyncController lum_ctrl(
                    lum_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
                lum_ctrl.SetInitialSensRatio(1.81f);
                // Simulate physical plant: Wide meanY=128, Tele starts at raw Y=120 (post-LSC ~114, dY~-14)
                // and scales studio-range luma proportionally to applied exposure^(1/1.6).
                double tele_et_ref = 10000000.0 * 4.0 * 1.81;
                auto make_luma_pair = [&](double applied_et) {
                    cam::domain::SyncedDualFrame lf = pair;
                    lf.wide = make_nv12_core_edge(320, 180, 128, 128, 128, 128, 128);
                    const double scale = std::pow(std::max(0.25, applied_et / tele_et_ref), 1.0 / 1.6);
                    const int raw_ty = std::max(24, std::min(230, static_cast<int>(std::lround(16.0 + (120.0 - 16.0) * scale))));
                    lf.tele = make_nv12_core_edge(320, 180, static_cast<uint8_t>(raw_ty), 128, 128, 128, 128);
                    lf.wide.meta = pair.wide.meta;
                    lf.tele.meta = pair.tele.meta;
                    return lf;
                };
                double cur_et = tele_et_ref;
                cam::application::ThreeASyncDecision dl{};
                for (int step = 0; step < 6; ++step) {
                    if (step > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    }
                    auto lf = make_luma_pair(cur_et);
                    REQUIRE(CAM_SUCCEEDED(lum_ctrl.ComputeMasterDecision(lf, dl, &al, &lsc)));
                    if (dl.should_apply_hw) {
                        REQUIRE(CAM_SUCCEEDED(lum_ctrl.ApplySlaveControl(dl)));
                        cur_et = static_cast<double>(dl.target_ctrl.exposure_ns) *
                                 static_cast<double>(dl.target_ctrl.analog_gain) *
                                 static_cast<double>(dl.target_ctrl.isp_digital_gain);
                    }
                }
                auto lf_final = make_luma_pair(cur_et);
                cam::application::ThreeASyncDecision dl_final{};
                REQUIRE(CAM_SUCCEEDED(lum_ctrl.ComputeMasterDecision(lf_final, dl_final, &al, &lsc)));
                REQUIRE(std::fabs(dl_final.y_delta) <= 5.0f);
                REQUIRE(std::fabs(dl_final.y_delta) <= 2.5f);
            }

            // ZoomSatController::ResetToneMatch() resets learned tele_tone_gain_ & tele_p05_gamma_ to 1.0
            cam::application::ZoomSatController ztone;
            ztone.SetSmoothDurationMs(0U);
            ztone.SetDefaultOpticalScale(2.45f);
            ztone.SetZoomRatio(2.60f);  // Inside cross-fade zone so tele_tone_gain_ learns
            cam::domain::SyncedDualFrame tone_df{};
            tone_df.wide = make_nv12_core_edge(320, 180, 150, 128, 128, 128, 128);
            tone_df.tele = make_nv12_core_edge(320, 180, 105, 118, 138, 118, 138);
            std::vector<uint8_t> tone_jpg;
            REQUIRE(CAM_SUCCEEDED(ztone.RenderZoomJpeg(tone_df, 320, 180, 75, tone_jpg)));
            float tg[3]{1.0f, 1.0f, 1.0f};
            float pg = 1.0f;
            ztone.GetToneMatchState(tg, pg);
            REQUIRE(tg[0] > 1.02f || tg[1] > 1.02f || tg[2] > 1.02f);
            ztone.ResetToneMatch();
            ztone.GetToneMatchState(tg, pg);
            REQUIRE(std::fabs(tg[0] - 1.0f) < 1e-4f);
            REQUIRE(std::fabs(tg[1] - 1.0f) < 1e-4f);
            REQUIRE(std::fabs(tg[2] - 1.0f) < 1e-4f);
            REQUIRE(std::fabs(pg - 1.0f) < 1e-4f);

            // 43d. Tele standalone EV comp & 60fps Auto-AE exposure ceiling (no 10.00ms 50Hz lock!)
            REQUIRE(cam::adapters::outbound::LibArgusSource::ShouldDisable50HzAntibandingForAutoAe(16666667ULL));
            REQUIRE(cam::adapters::outbound::LibArgusSource::ShouldDisable50HzAntibandingForAutoAe(18181818ULL));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::ShouldDisable50HzAntibandingForAutoAe(20000000ULL));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::ShouldDisable50HzAntibandingForAutoAe(33333333ULL));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::ShouldDisable50HzAntibandingForAutoAe(0ULL));

            const uint64_t auto_max_60 = cam::adapters::outbound::LibArgusSource::ComputeAutoAeMaxExposureNs(
                100000ULL, 683000000ULL, 16666667ULL);
            REQUIRE(auto_max_60 == 16166667ULL);
            const uint64_t auto_max_60_30ms = cam::adapters::outbound::LibArgusSource::ComputeAutoAeMaxExposureNs(
                13000ULL, 30000000ULL, 16666667ULL);
            REQUIRE(auto_max_60_30ms == 16166667ULL);
            const uint64_t auto_max_30 = cam::adapters::outbound::LibArgusSource::ComputeAutoAeMaxExposureNs(
                100000ULL, 683000000ULL, 33333333ULL);
            REQUIRE(auto_max_30 == 32833333ULL);
            const uint64_t auto_max_short = cam::adapters::outbound::LibArgusSource::ComputeAutoAeMaxExposureNs(
                100000ULL, 12000000ULL, 16666667ULL);
            REQUIRE(auto_max_short == 12000000ULL);

            // Seed clamping at 60fps ceiling: a 30.00ms exposure seed MUST clamp strictly to ~16.17ms
            // while conserving total exposure in analog/ISP gain (never breaking 60fps!)
            {
                uint64_t out_exp = 0ULL;
                float out_g = 0.0f;
                float out_isp = 0.0f;
                cam::adapters::outbound::LibArgusSource::ClampSeedPreservingExposure(
                    30000000ULL, 5.22f, 1.0f,
                    13000ULL, auto_max_60, 1.0f, 10.625f, 1.0f, 8.0f,
                    out_exp, out_g, out_isp);
                REQUIRE(out_exp == 16166667ULL);
                REQUIRE(out_g > 9.0f && out_g <= 10.625f);
            }

            // ThreeASyncController 60fps defense-in-depth: even if backend capability reports
            // max_exp_ns = 30.00ms or 683ms, 60fps frame_duration_ns=16.67ms MUST strictly clamp
            // Slave target exposure to <= 16.17ms (spilling into gain/ISP gain instead of 30fps!).
            {
                struct LooseCap3ASource final : public cam::ports::ICameraSource {
                    CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
                    CamResult Close() override { return CAM_RESULT_SUCCESS; }
                    bool IsOpen() const override { return true; }
                    CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
                    bool Supports3AControl() const override { return true; }
                    cam::domain::Sensor3ACapability Get3ACapability() const override {
                        cam::domain::Sensor3ACapability c{};
                        c.supports_hw_ae = true;
                        c.supports_hw_awb = true;
                        c.supports_hw_ccm = true;
                        c.min_exp_ns = 13000ULL;
                        c.max_exp_ns = 683709000ULL;
                        c.min_gain = 1.0f;
                        c.max_gain = 10.625f;
                        c.min_isp_gain = 1.0f;
                        c.max_isp_gain = 8.0f;
                        return c;
                    }
                    CamResult Apply3AControl(const cam::domain::Sensor3AControl&) override {
                        return CAM_RESULT_SUCCESS;
                    }
                };
                auto loose_slave = std::make_shared<LooseCap3ASource>();
                cam::application::ThreeASyncController cap60_ctrl(
                    loose_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
                cap60_ctrl.SetInitialSensRatio(1.81f);
                cam::domain::SyncedDualFrame f60 = pair;
                f60.wide.meta.exposure_ns = 16166667ULL;
                f60.wide.meta.analog_gain = 8.0f;
                f60.wide.meta.frame_duration_ns = 16666667ULL;
                f60.tele.meta.exposure_ns = 16166667ULL;
                f60.tele.meta.analog_gain = 10.625f;
                f60.tele.meta.frame_duration_ns = 16666667ULL;
                cam::application::ThreeASyncDecision d60{};
                REQUIRE(CAM_SUCCEEDED(cap60_ctrl.ComputeMasterDecision(f60, d60, &al, &lsc)));
                REQUIRE(d60.should_apply_hw);
                REQUIRE(d60.target_ctrl.exposure_ns <= 16166667ULL);
                REQUIRE(d60.target_ctrl.exposure_ns == 16166667ULL);
                REQUIRE(d60.target_ctrl.isp_digital_gain > 1.05f);
            }

            // Verify tele_3.6mm.cfg profile values & DualCameraService EV routing on 3A-Sync OFF <-> ALL
            const std::string local_cfg_path =
                std::filesystem::exists("config/cam_override_settings.txt")
                    ? "config/cam_override_settings.txt"
                    : "../config/cam_override_settings.txt";
            REQUIRE(std::filesystem::exists(local_cfg_path));
            cam::adapters::outbound::TxtConfigProvider prof_prov(local_cfg_path);
            cam::domain::OverrideSettings prof_cfg{};
            REQUIRE(CAM_SUCCEEDED(prof_prov.Load(prof_cfg)));
            REQUIRE(std::fabs(prof_cfg.tele_hw_ccm_sat_gain - 1.00f) < 0.005f);
            REQUIRE(prof_cfg.tele_standalone_ev_comp >= 0.45f && prof_cfg.tele_standalone_ev_comp <= 0.85f);

            auto ev_wide = std::make_shared<Mock3ACcmSource>();
            auto ev_tele = std::make_shared<Mock3ACcmSource>();
            auto ev_cfg = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(local_cfg_path);
            cam::application::DualCameraService ev_svc(
                ev_wide, ev_tele, ev_cfg, std::make_shared<MockKmdControl>(),
                std::make_shared<MockComposer>());
            REQUIRE(CAM_SUCCEEDED(ev_svc.ReloadConfig()));
            REQUIRE(CAM_SUCCEEDED(ev_svc.SetThreeASyncMode(cam::domain::ThreeASyncMode::OFF)));
            REQUIRE(ev_tele->ev_calls >= 1);
            REQUIRE(ev_tele->last_ev >= 0.45f);
            REQUIRE(CAM_SUCCEEDED(ev_svc.SetThreeASyncMode(cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL)));
            REQUIRE(std::fabs(ev_tele->last_ev) < 0.01f);
        }
    }

    // 46. Item 9: Local 1280x720 Full-Res Preview Decoupling, Lossless NV12 Recording & HTTP Downscale Egress
    {
        const std::string lp_dir = "/tmp/cam_test_local_preview_item9";
        std::error_code ec;
        std::filesystem::remove_all(lp_dir, ec);

        struct Nv12PreviewMockSource final : public cam::ports::ICameraSource {
            cam::domain::CameraProfile prof_{};
            bool open_{false};
            uint64_t seq_{0};
            CamResult Open(const cam::domain::CameraProfile& p) override {
                prof_ = p;
                open_ = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (!open_) return CAM_RESULT_E_NOT_READY;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                out.camera_id = prof_.id;
                out.format = cam::domain::PixelFormat::NV12;
                out.width = prof_.width;
                out.height = prof_.height;
                out.stride = prof_.width;
                out.uv_stride = prof_.width;
                out.channels = 1;
                const size_t y_bytes = static_cast<size_t>(prof_.width) * static_cast<size_t>(prof_.height);
                out.data.assign(y_bytes + y_bytes / 2U, 128U);
                for (int y = 0; y < prof_.height; ++y) {
                    std::memset(out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(prof_.width),
                                static_cast<int>((40 + (y & 0x7F)) & 0xFF),
                                static_cast<size_t>(prof_.width));
                }
                out.seq = ++seq_;
                out.sof_ts_us = 2000000ULL + seq_ * 16667ULL;
                out.eof_ts_us = out.sof_ts_us + 500ULL;
                out.valid = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
        };

        auto w_lp = std::make_shared<Nv12PreviewMockSource>();
        auto t_lp = std::make_shared<Nv12PreviewMockSource>();
        auto cfg_lp = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            std::filesystem::exists("config/cam_override_settings.txt")
                ? "config/cam_override_settings.txt"
                : "../config/cam_override_settings.txt");
        auto comp_lp = std::make_shared<MockComposer>();
        cam::application::DualCameraService svc_lp(
            w_lp, t_lp, cfg_lp, std::make_shared<MockKmdControl>(), comp_lp, lp_dir, 4);
        cam::domain::CameraProfile wp_lp{cam::domain::CameraId::WIDE, 0, 1280, 720, 60, "WIDE"};
        cam::domain::CameraProfile tp_lp{cam::domain::CameraId::TELE, 1, 1280, 720, 60, "TELE"};
        REQUIRE(CAM_SUCCEEDED(svc_lp.Initialize(wp_lp, tp_lp)));
        REQUIRE(CAM_SUCCEEDED(svc_lp.Start()));

        // Wait for first frame
        cam::application::LocalPreviewFrame pf{};
        bool got_frame = false;
        for (int i = 0; i < 40; ++i) {
            if (CAM_SUCCEEDED(svc_lp.GetLatestPreviewFrame(pf)) && pf.width == 1280 && pf.height == 720) {
                got_frame = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        REQUIRE(got_frame);
        REQUIRE(pf.bgr_data.size() == 1280U * 720U * 3U);

        // 46a. LocalPreviewDemand & HTTP subscriber compose HasPreviewDemand()
        REQUIRE(!svc_lp.IsLocalPreviewDemand());
        REQUIRE(!svc_lp.HasPreviewDemand());
        svc_lp.SetLocalPreviewDemand(true);
        REQUIRE(svc_lp.IsLocalPreviewDemand());
        REQUIRE(svc_lp.HasPreviewDemand());

        // Let background PreviewRenderLoop render several 1280x720 frames
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        const auto lp_st = svc_lp.GetLocalPreviewStats();
        REQUIRE(lp_st.demand_active);
        REQUIRE(lp_st.local_demand_enabled);
        REQUIRE(lp_st.rendered_frames >= 2U);
        REQUIRE(lp_st.width == 1280);
        REQUIRE(lp_st.height == 720);

        // 46b. HTTP GetLatestJpeg(ZOOM_SAT) reads 1280x720 cache & downscales only at HTTP egress
        std::vector<uint8_t> jpg_stream, jpg_snap;
        REQUIRE(CAM_SUCCEEDED(svc_lp.GetLatestJpeg(cam::domain::PreviewMode::ZOOM_SAT, jpg_stream, true)));
        cv::Mat dec_stream = cv::imdecode(jpg_stream, cv::IMREAD_COLOR);
        REQUIRE(!dec_stream.empty() && dec_stream.cols == 640 && dec_stream.rows == 360);

        REQUIRE(CAM_SUCCEEDED(svc_lp.GetLatestJpeg(cam::domain::PreviewMode::ZOOM_SAT, jpg_snap, false)));
        cv::Mat dec_snap = cv::imdecode(jpg_snap, cv::IMREAD_COLOR);
        REQUIRE(!dec_snap.empty() && dec_snap.cols == 960 && dec_snap.rows == 540);

        // 46c. Lossless 1280x720 NV12 recording produces valid 1280x720 NV12 frames + .meta.txt
        //      and SetLocalPreviewRecording(false) returns asynchronously (non-blocking).
        std::string rec_path;
        REQUIRE(CAM_SUCCEEDED(svc_lp.SetLocalPreviewRecording(true, &rec_path)));
        REQUIRE(svc_lp.GetLocalPreviewStats().recording_active);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const auto lp_stop_t0 = std::chrono::steady_clock::now();
        REQUIRE(CAM_SUCCEEDED(svc_lp.SetLocalPreviewRecording(false, &rec_path)));
        const auto lp_stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - lp_stop_t0)
                                    .count();
        REQUIRE(lp_stop_ms < 50);
        REQUIRE(!svc_lp.GetLocalPreviewStats().recording_active);
        REQUIRE(CAM_SUCCEEDED(svc_lp.WaitLocalPreviewRecordingFinalized(5000)));
        REQUIRE(svc_lp.GetLocalPreviewStats().recording_state == cam::application::RecordingState::IDLE);
        REQUIRE(!rec_path.empty());
        REQUIRE(std::filesystem::exists(rec_path));
        const size_t nv12_frame_bytes = 1280U * 720U * 3U / 2U;
        const size_t rec_bytes = std::filesystem::file_size(rec_path);
        REQUIRE(rec_bytes >= nv12_frame_bytes);
        REQUIRE((rec_bytes % nv12_frame_bytes) == 0U);
        REQUIRE(std::filesystem::exists(rec_path + ".meta.txt"));

        // 46d. Turning off LocalPreviewDemand with 0 HTTP subscribers clears HasPreviewDemand()
        svc_lp.SetLocalPreviewDemand(false);
        REQUIRE(!svc_lp.IsLocalPreviewDemand());
        REQUIRE(!svc_lp.HasPreviewDemand());

        REQUIRE(CAM_SUCCEEDED(svc_lp.Stop()));
        std::filesystem::remove_all(lp_dir, ec);
    }

    // 47. ThreeASyncController UNLOCK_AUTO preserves converged AWB gains (no 0.3s (1,1,1,1) magenta flash)
    {
        struct MockUnlock3ASource final : public cam::ports::ICameraSource {
            bool Supports3AControl() const noexcept override { return true; }
            cam::domain::Sensor3ACapability Get3ACapability() const noexcept override {
                cam::domain::Sensor3ACapability cap{};
                cap.supports_hw_ae = true;
                cap.supports_hw_awb = true;
                cap.supports_hw_ccm = true;
                cap.min_exp_ns = 100000ULL;
                cap.max_exp_ns = 16166667ULL;
                cap.min_gain = 1.0f;
                cap.max_gain = 10.625f;
                cap.min_isp_gain = 1.0f;
                cap.max_isp_gain = 8.0f;
                return cap;
            }
            CamResult Apply3AControl(const cam::domain::Sensor3AControl& ctrl) override {
                history.push_back(ctrl);
                last_ctrl = ctrl;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_NOT_READY; }
            CamResult Close() override { return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return true; }

            cam::domain::Sensor3AControl last_ctrl{};
            std::vector<cam::domain::Sensor3AControl> history;
        };

        auto make_pair_with_awb = [](float wr, float wb, float tr, float tb) {
            cam::domain::SyncedDualFrame p{};
            auto init_fb = [](cam::domain::FrameBuffer& fb, cam::domain::CameraId id) {
                fb.valid = true;
                fb.camera_id = id;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = 64;
                fb.height = 36;
                fb.stride = 64;
                fb.uv_stride = 64;
                fb.data.assign(64U * 36U * 3U / 2U, 128U);
                fb.meta.exposure_ns = 12000000ULL;
                fb.meta.frame_duration_ns = 16666667ULL;
                fb.meta.analog_gain = 4.0f;
                fb.meta.isp_digital_gain = 1.25f;
                fb.meta.awb_valid = true;
                fb.meta.ccm_valid = true;
                const float ccm[9] = {1.50f, -0.35f, -0.15f, -0.10f, 1.25f, -0.15f, -0.05f, -0.30f, 1.35f};
                for (int i = 0; i < 9; ++i) fb.meta.ccm[i] = ccm[i];
            };
            init_fb(p.wide, cam::domain::CameraId::WIDE);
            init_fb(p.tele, cam::domain::CameraId::TELE);
            p.wide.meta.awb_gains[0] = wr;
            p.wide.meta.awb_gains[1] = 1.0f;
            p.wide.meta.awb_gains[2] = 1.0f;
            p.wide.meta.awb_gains[3] = wb;
            p.tele.meta.awb_gains[0] = tr;
            p.tele.meta.awb_gains[1] = 1.0f;
            p.tele.meta.awb_gains[2] = 1.0f;
            p.tele.meta.awb_gains[3] = tb;
            return p;
        };

        // 47a. Direct MASTER_SLAVE_ALL -> OFF UNLOCK_AUTO preserves converged AWB gains & AE/CCM
        {
            auto slave = std::make_shared<MockUnlock3ASource>();
            cam::application::ThreeASyncController ctrl(slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            auto pair = make_pair_with_awb(1.58f, 1.50f, 1.55f, 1.48f);

            cam::application::ThreeASyncDecision d_lock{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, d_lock)));
            REQUIRE(d_lock.should_apply_hw);
            REQUIRE(d_lock.target_ctrl.manual_ae && d_lock.target_ctrl.manual_awb);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(d_lock)));
            const float locked_r = slave->last_ctrl.awb_gains[0];
            const float locked_b = slave->last_ctrl.awb_gains[3];
            REQUIRE(locked_r > 1.30f && locked_b > 1.30f);

            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::OFF)));
            cam::application::ThreeASyncDecision d_unlock{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, d_unlock)));
            REQUIRE(d_unlock.should_apply_hw);
            REQUIRE(!d_unlock.target_ctrl.manual_ae);
            REQUIRE(!d_unlock.target_ctrl.manual_awb);
            REQUIRE(!d_unlock.target_ctrl.apply_ccm);
            // MUST NOT reset AWB gains to (1.00, 1.00, 1.00, 1.00) on UNLOCK_AUTO!
            REQUIRE(std::fabs(d_unlock.target_ctrl.awb_gains[0] - locked_r) < 0.02f);
            REQUIRE(std::fabs(d_unlock.target_ctrl.awb_gains[3] - locked_b) < 0.02f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(d_unlock)));
            REQUIRE(std::fabs(slave->last_ctrl.awb_gains[0] - locked_r) < 0.02f);
            REQUIRE(std::fabs(slave->last_ctrl.awb_gains[3] - locked_b) < 0.02f);
        }

        // 47b. S5 sequence: MASTER_SLAVE_ALL -> MASTER_SLAVE_AE -> OFF still preserves non-unity AWB gains
        {
            auto slave = std::make_shared<MockUnlock3ASource>();
            cam::application::ThreeASyncController ctrl(slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            auto pair = make_pair_with_awb(1.58f, 1.50f, 1.55f, 1.48f);

            cam::application::ThreeASyncDecision d1{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, d1)));
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(d1)));

            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::MASTER_SLAVE_AE)));
            cam::application::ThreeASyncDecision d2{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, d2)));
            REQUIRE(d2.should_apply_hw);
            REQUIRE(d2.target_ctrl.manual_ae && !d2.target_ctrl.manual_awb);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(d2)));

            REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(cam::domain::ThreeASyncMode::OFF)));
            cam::application::ThreeASyncDecision d3{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(pair, d3)));
            REQUIRE(d3.should_apply_hw);
            REQUIRE(!d3.target_ctrl.manual_ae && !d3.target_ctrl.manual_awb);
            REQUIRE(d3.target_ctrl.awb_gains[0] > 1.30f);
            REQUIRE(d3.target_ctrl.awb_gains[3] > 1.30f);
            REQUIRE(CAM_SUCCEEDED(ctrl.ApplySlaveControl(d3)));
        }
    }

    // 48. 1280x720 ZoomSatController fast render latency budget (Pure Wide / Cross-Fade / Pure Tele)
    {
        cam::domain::SyncedDualFrame f{};
        auto fill_nv12_1280x720 = [](cam::domain::FrameBuffer& fb, cam::domain::CameraId id, uint8_t base_y) {
            fb.valid = true;
            fb.camera_id = id;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = 1280;
            fb.height = 720;
            fb.stride = 1280;
            fb.uv_stride = 1280;
            fb.seq = 10;
            const size_t y_bytes = 1280U * 720U;
            fb.data.assign(y_bytes + y_bytes / 2U, 128U);
            for (int y = 0; y < 720; ++y) {
                uint8_t* row = fb.data.data() + static_cast<size_t>(y) * 1280U;
                for (int x = 0; x < 1280; ++x) {
                    row[x] = static_cast<uint8_t>((base_y + ((x >> 3) ^ (y >> 3))) & 0xFF);
                }
            }
        };
        fill_nv12_1280x720(f.wide, cam::domain::CameraId::WIDE, 90);
        fill_nv12_1280x720(f.tele, cam::domain::CameraId::TELE, 95);

        cam::application::ZoomSatController sat;
        sat.SetSmoothDurationMs(0);
        sat.SetDefaultOpticalScale(2.45f);
        sat.SetShadowToeParams(true, 0.55f, 0.55f);

        // Warm up & measure 1.0x Pure Wide, 2.60x Cross-Fade, 4.0x Pure Tele at 1280x720
        cv::Mat out;
        auto bench_zoom = [&](float z, int iters) -> double {
            REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(z)));
            REQUIRE(CAM_SUCCEEDED(sat.RenderZoomFrame(f, 1280, 720, out)));
            REQUIRE(out.cols == 1280 && out.rows == 720);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                ++f.wide.seq;
                ++f.tele.seq;
                REQUIRE(CAM_SUCCEEDED(sat.RenderZoomFrame(f, 1280, 720, out)));
            }
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
        };

        const double ms_wide = bench_zoom(1.0f, 8);
        const double ms_xfade = bench_zoom(2.60f, 6);
        const double ms_tele = bench_zoom(4.0f, 8);
        std::cout << "[test_camera_core] 1280x720 SAT render avg (unaligned): 1.0x=" << ms_wide
                  << "ms 2.60x=" << ms_xfade << "ms 4.0x=" << ms_tele << "ms\n";
        REQUIRE(ms_wide < 10.0);
        REQUIRE(ms_xfade < 13.0);
        REQUIRE(ms_tele < 12.0);

        // 48b. Realistic S3 aligned (al.valid=true) + active Tele LSC 1280x720 render budget (<13ms):
        //      Covers BOTH pre-handoff Center Fusion (2.20x) and Cross-Fade (2.65x) + Pure Tele (4.0x)!
        {
            const std::string bench_lsc_path = "/tmp/cam_test_bench_lsc_48b.txt";
            {
                std::ofstream ofs(bench_lsc_path);
                ofs << "version=2\ngrid_w=32\ngrid_h=18\ncenter_rg=0.90\ncenter_bg=0.95\n"
                    << "edge_rg_before=1.78\nblack_floor=4.5\nsat_gain=1.00\n";
                for (int gy = 0; gy < 18; ++gy) {
                    for (int gx = 0; gx < 32; ++gx) {
                        const float dx = (static_cast<float>(gx) - 15.5f) / 15.5f;
                        const float dy = (static_cast<float>(gy) - 8.5f) / 8.5f;
                        const float r2 = std::min(1.0f, dx * dx + dy * dy);
                        const float gr = 1.10f - 0.45f * r2;
                        const float gb = 1.04f - 0.18f * r2;
                        if (gx > 0) ofs << ' ';
                        ofs << gr << "," << gb;
                    }
                    ofs << '\n';
                }
            }
            cam::application::ColorShadingCorrector bench_lsc(bench_lsc_path);
            REQUIRE(CAM_SUCCEEDED(bench_lsc.LoadFromFile()));
            bench_lsc.SetEnabled(true);
            REQUIRE(bench_lsc.IsActive());

            const int W = 1280, H = 720;
            cv::Mat wy(H, W, CV_8UC1, cv::Scalar(115));
            uint32_t rng = 777123U;
            auto nxt = [&]() -> uint32_t { rng = rng * 1664525U + 1013904223U; return rng; };
            for (int i = 0; i < 160; ++i) {
                const int x = 220 + static_cast<int>(nxt() % 800);
                const int y = 110 + static_cast<int>(nxt() % 480);
                const int rw = 18 + static_cast<int>(nxt() % 48);
                const int rh = 16 + static_cast<int>(nxt() % 40);
                cv::rectangle(wy, cv::Rect(x, y, rw, rh), cv::Scalar(35 + (i % 180)), -1);
                cv::line(wy, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(230), 2);
            }
            cv::Mat M_245 = cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), 0.5, 2.45);
            cv::Mat ty;
            cv::warpAffine(wy, ty, M_245, cv::Size(W, H), cv::INTER_LINEAR);

            auto make_fb_aligned = [&](cam::domain::CameraId cid, const cv::Mat& ym, uint64_t seq) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cid;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W; fb.height = H; fb.stride = W; fb.uv_stride = W;
                fb.seq = seq;
                fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U, 128U);
                std::memcpy(fb.data.data(), ym.data, static_cast<size_t>(W) * H);
                return fb;
            };
            cam::domain::SyncedDualFrame df_al{};
            df_al.wide = make_fb_aligned(cam::domain::CameraId::WIDE, wy, 1);
            df_al.tele = make_fb_aligned(cam::domain::CameraId::TELE, ty, 1);

            cam::application::ZoomSatController sat_al;
            sat_al.SetSmoothDurationMs(0U);
            sat_al.SetDefaultOpticalScale(2.45f);
            sat_al.SetShadowToeParams(true, 0.55f, 0.55f);
            REQUIRE(CAM_SUCCEEDED(sat_al.OnSyncedFrame(df_al, true)));
            REQUIRE(sat_al.GetAlignment().valid && sat_al.GetAlignment().inliers >= 25);

            cv::Mat out_al;
            auto bench_al = [&](float z, int iters) -> double {
                REQUIRE(CAM_SUCCEEDED(sat_al.SetZoomRatio(z)));
                REQUIRE(CAM_SUCCEEDED(sat_al.RenderZoomFrame(df_al, 1280, 720, out_al, nullptr, &bench_lsc)));
                REQUIRE(out_al.cols == 1280 && out_al.rows == 720);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    ++df_al.wide.seq;
                    ++df_al.tele.seq;
                    // Perturb zoom slightly within band on Pure Tele to exercise smooth-zoom LSC path
                    if (z >= 3.5f) {
                        (void)sat_al.SetZoomRatio(z + 0.02f * static_cast<float>(i));
                    }
                    REQUIRE(CAM_SUCCEEDED(sat_al.RenderZoomFrame(df_al, 1280, 720, out_al, nullptr, &bench_lsc)));
                }
                const auto t1 = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
            };

            const double ms_cf_al = bench_al(2.20f, 6);
            const double ms_xf_al = bench_al(2.65f, 6);
            const double ms_tele_al = bench_al(4.00f, 6);
            std::cout << "[test_camera_core] 1280x720 SAT render avg (aligned+LSC): 2.20x(CF)=" << ms_cf_al
                      << "ms 2.65x(XF)=" << ms_xf_al << "ms 4.00x(Tele)=" << ms_tele_al << "ms\n";
            REQUIRE(ms_cf_al < 13.0);
            REQUIRE(ms_xf_al < 13.0);
            REQUIRE(ms_tele_al < 12.0);
            (void)std::remove(bench_lsc_path.c_str());
        }
    }

    // 49. DemoteCurrentThreadPriority (SCHED_BATCH + nice >= 10) & early DMA-BUF slot release in PreviewRenderLoop
    {
        bool demote_ok = false;
        int observed_nice = 0;
        int observed_policy = SCHED_OTHER;
        std::thread bg_thr([&]() {
            demote_ok = cam::core::DemoteCurrentThreadPriority("TestPrevRender", 10, true);
            errno = 0;
            observed_nice = ::getpriority(PRIO_PROCESS, 0);
            struct sched_param sp{};
            (void)::pthread_getschedparam(::pthread_self(), &observed_policy, &sp);
        });
        bg_thr.join();
        REQUIRE(demote_ok);
        REQUIRE(observed_nice >= 10);
        REQUIRE(observed_policy == SCHED_BATCH);

        // Verify LocalPreviewFrame & GetLatestJpeg(ZOOM_SAT) do NOT pin old native_owner DMA-BUF handles
        const std::string slot_dir = "/tmp/cam_test_preview_slot_release";
        std::error_code ec;
        std::filesystem::remove_all(slot_dir, ec);

        struct OwnerTrackingSource final : public cam::ports::ICameraSource {
            cam::domain::CameraProfile prof_{};
            bool open_{false};
            uint64_t seq_{0};
            std::mutex mtx;
            std::vector<std::weak_ptr<int>> issued_owners;

            CamResult Open(const cam::domain::CameraProfile& p) override {
                prof_ = p;
                open_ = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (!open_) return CAM_RESULT_E_NOT_READY;
                std::this_thread::sleep_for(std::chrono::milliseconds(8));
                out.camera_id = prof_.id;
                out.format = cam::domain::PixelFormat::NV12;
                out.width = prof_.width;
                out.height = prof_.height;
                out.stride = prof_.width;
                out.uv_stride = prof_.width;
                out.channels = 1;
                const size_t y_bytes = static_cast<size_t>(prof_.width) * static_cast<size_t>(prof_.height);
                out.data.assign(y_bytes + y_bytes / 2U, 128U);
                auto owner = std::make_shared<int>(static_cast<int>(seq_ + 1));
                out.native_owner = owner;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    issued_owners.push_back(owner);
                }
                out.seq = ++seq_;
                out.sof_ts_us = 3000000ULL + seq_ * 16667ULL;
                out.eof_ts_us = out.sof_ts_us + 500ULL;
                out.valid = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            size_t LiveOwnerCount() {
                std::lock_guard<std::mutex> lk(mtx);
                size_t live = 0;
                for (const auto& wp : issued_owners) {
                    if (!wp.expired()) ++live;
                }
                return live;
            }
        };

        auto w_tr = std::make_shared<OwnerTrackingSource>();
        auto t_tr = std::make_shared<OwnerTrackingSource>();
        auto cfg_tr = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
            std::filesystem::exists("config/cam_override_settings.txt")
                ? "config/cam_override_settings.txt"
                : "../config/cam_override_settings.txt");
        cam::application::DualCameraService svc_tr(
            w_tr, t_tr, cfg_tr, std::make_shared<MockKmdControl>(),
            std::make_shared<MockComposer>(), slot_dir, 4);
        cam::domain::CameraProfile wp_tr{cam::domain::CameraId::WIDE, 0, 1280, 720, 60, "WIDE"};
        cam::domain::CameraProfile tp_tr{cam::domain::CameraId::TELE, 1, 1280, 720, 60, "TELE"};
        REQUIRE(CAM_SUCCEEDED(svc_tr.Initialize(wp_tr, tp_tr)));
        REQUIRE(CAM_SUCCEEDED(svc_tr.Start()));
        svc_tr.SetLocalPreviewDemand(true);

        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        std::vector<uint8_t> jpg;
        REQUIRE(CAM_SUCCEEDED(svc_tr.GetLatestJpeg(cam::domain::PreviewMode::ZOOM_SAT, jpg, true)));
        REQUIRE(!jpg.empty());

        // Live DMA-BUF owners must stay strictly bounded (<=6 ring capacity: ZSL + latest_frame + in-flight)
        REQUIRE(w_tr->LiveOwnerCount() <= 6U);

        svc_tr.SetLocalPreviewDemand(false);
        REQUIRE(CAM_SUCCEEDED(svc_tr.Stop()));
        std::filesystem::remove_all(slot_dir, ec);
    }

    // 50. Moderate tiered RT priority hierarchy, PinCurrentThreadToCores({4,5}) & CHI_PhotoWorker isolation
    {
        REQUIRE(cam::core::kMaxModerateRtFifoPrio == 10);
        REQUIRE(cam::core::ClampModerateRtPriority(0) == 1);
        REQUIRE(cam::core::ClampModerateRtPriority(4) == 4);
        REQUIRE(cam::core::ClampModerateRtPriority(20) == 10);
        REQUIRE(cam::core::ClampModerateRtPriority(99) == 10);
        REQUIRE(cam::core::kKmdCaptureFifoPrio > cam::core::kResultDispatchFifoPrio);
        REQUIRE(cam::core::kResultDispatchFifoPrio > cam::core::kReqSubmitFifoPrio);
        REQUIRE(cam::core::kReqSubmitFifoPrio > cam::core::kDrqWorkerFifoPrio);
        REQUIRE(cam::core::kDrqWorkerFifoPrio > cam::core::kPreviewRenderFifoPrio);
        REQUIRE(cam::core::kPreviewRenderFifoPrio > 0);
        REQUIRE(cam::core::kPhotoWorkerNice == 5);

        std::atomic<bool> worker_ready{false};
        std::atomic<bool> release_worker{false};
        bool pin_ok = false;
        bool demote_ok = false;
        int obs_policy = -1;
        int obs_nice = 0;
        bool affinity_strict_45_before = false;
        bool affinity_strict_45_after = false;
        const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);

        std::thread photo_thr([&]() {
            constexpr int kCores[2] = {4, 5};
            pin_ok = cam::core::PinCurrentThreadToCores(kCores, 2U, "CHI_PhotoWorker");
            demote_ok = cam::core::DemoteCurrentThreadPriority("CHI_PhotoWorker", cam::core::kPhotoWorkerNice, false);
            struct sched_param sp{};
            (void)::pthread_getschedparam(::pthread_self(), &obs_policy, &sp);
            errno = 0;
            obs_nice = ::getpriority(PRIO_PROCESS, 0);

            auto check_only_45 = [&]() -> bool {
                if (ncpu < 6) return true;
                cpu_set_t set;
                CPU_ZERO(&set);
                if (::pthread_getaffinity_np(::pthread_self(), sizeof(set), &set) != 0) return false;
                return CPU_ISSET(4, &set) && CPU_ISSET(5, &set) &&
                       !CPU_ISSET(0, &set) && !CPU_ISSET(1, &set) &&
                       !CPU_ISSET(2, &set) && !CPU_ISSET(3, &set);
            };
            affinity_strict_45_before = check_only_45();
            worker_ready.store(true, std::memory_order_release);
            while (!release_worker.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            affinity_strict_45_after = check_only_45();
        });

        while (!worker_ready.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // Verify process-wide affinity sweep preserves CHI_PhotoWorker isolation on {4,5}
        (void)cam::core::EnforceProcessNonKmdAffinity();
        release_worker.store(true, std::memory_order_release);
        photo_thr.join();

        REQUIRE(pin_ok);
        REQUIRE(demote_ok);
        REQUIRE(obs_policy == SCHED_OTHER);
        REQUIRE(obs_nice >= cam::core::kPhotoWorkerNice);
        REQUIRE(affinity_strict_45_before);
        REQUIRE(affinity_strict_45_after);
    }

    // 51. PreviewFrameHandoffQueue lock-free double-buffer jitter absorption & immediate ref release
    {
        cam::application::PreviewFrameHandoffQueue<std::shared_ptr<int>, 2> q;
        REQUIRE(q.Capacity() == 2U);
        REQUIRE(!q.HasReady());

        auto f1 = std::make_shared<int>(101);
        auto f2 = std::make_shared<int>(102);
        std::weak_ptr<int> w1 = f1;
        std::weak_ptr<int> w2 = f2;

        // Two back-to-back frames buffered without dropping either (absorbs single-frame render jitter)
        REQUIRE(!q.PushDropOldest(std::move(f1)));
        REQUIRE(!q.PushDropOldest(std::move(f2)));
        REQUIRE(q.HasReady());
        REQUIRE(q.DroppedCount() == 0U);

        std::shared_ptr<int> out;
        REQUIRE(q.TryPop(out) && out && *out == 101);
        out.reset();
        REQUIRE(w1.expired());  // Slot released shared_ptr immediately on TryPop!

        REQUIRE(q.TryPop(out) && out && *out == 102);
        out.reset();
        REQUIRE(w2.expired());
        REQUIRE(!q.HasReady());

        // Overflow (>2 pending frames) evicts oldest lock-free and preserves newest 2 frames
        REQUIRE(!q.PushDropOldest(std::make_shared<int>(201)));
        REQUIRE(!q.PushDropOldest(std::make_shared<int>(202)));
        REQUIRE(q.PushDropOldest(std::make_shared<int>(203)));
        REQUIRE(q.DroppedCount() == 1U);
        REQUIRE(q.TryPop(out) && out && *out == 202);
        REQUIRE(q.TryPop(out) && out && *out == 203);
        REQUIRE(!q.TryPop(out));

        // Concurrent producer/consumer handoff stress (no lost monotonicity or deadlock)
        constexpr int kTotal = 400;
        std::atomic<int> consumed{0};
        std::atomic<bool> monotonic_ok{true};
        std::atomic<bool> prod_done{false};
        std::thread cons([&]() {
            int last = 0;
            while (!prod_done.load(std::memory_order_acquire) || q.HasReady()) {
                std::shared_ptr<int> item;
                if (q.TryPop(item) && item) {
                    if (*item <= last) monotonic_ok.store(false, std::memory_order_relaxed);
                    last = *item;
                    consumed.fetch_add(1, std::memory_order_relaxed);
                } else {
                    std::this_thread::yield();
                }
            }
        });
        for (int i = 1; i <= kTotal; ++i) {
            (void)q.PushDropOldest(std::make_shared<int>(i));
            if ((i % 16) == 0) std::this_thread::yield();
        }
        prod_done.store(true, std::memory_order_release);
        cons.join();
        REQUIRE(monotonic_ok.load());
        REQUIRE(consumed.load() + static_cast<int>(q.DroppedCount()) >= kTotal - 2);
    }

    // 52. Moderate working-set mlock (with silent MADV_WILLNEED fallback) & ByteBufferPool / PreviewPool pin lifecycle
    {
        const size_t baseline_pinned = cam::core::GetPinnedWorkingSetBytes();
        std::vector<uint8_t> buf(256U * 1024U, 0x5AU);
        size_t locked_bytes = 0U;
        const auto pin_res = cam::core::PinWorkingSetPages(buf.data(), buf.capacity(), &locked_bytes);
        REQUIRE(pin_res == cam::core::MemoryPinResult::kMlockApplied ||
                pin_res == cam::core::MemoryPinResult::kMadviseWillNeedFallback);
        if (pin_res == cam::core::MemoryPinResult::kMlockApplied) {
            REQUIRE(locked_bytes > 0U);
            REQUIRE(cam::core::GetPinnedWorkingSetBytes() >= baseline_pinned + locked_bytes);
        } else {
            REQUIRE(locked_bytes == 0U);
        }
        cam::core::UnpinWorkingSetPages(buf.data(), locked_bytes);
        REQUIRE(cam::core::GetPinnedWorkingSetBytes() == baseline_pinned);

        // ByteBufferPool Prewarm -> Acquire -> Release -> Clear restores pinned byte accounting cleanly
        {
            cam::core::ByteBufferPool pool(4U);
            pool.Prewarm(2U, 128U * 1024U);
            auto b1 = pool.Acquire(128U * 1024U);
            REQUIRE(b1.size() == 128U * 1024U);
            REQUIRE(pool.GetStats().hits == 1U);
            pool.Release(std::move(b1));
            pool.Clear();
        }
        REQUIRE(cam::core::GetPinnedWorkingSetBytes() == baseline_pinned);

        // PreviewFrameBufferPool recycles buffers with zero churn & cleans up pins on ReleaseIdleBuffers/Shutdown
        {
            auto ppool = std::make_shared<cam::application::PreviewFrameBufferPool>(3U);
            void* first_ptr = nullptr;
            {
                auto f1 = ppool->Acquire();
                ppool->PrepareBuffer(*f1, 128U * 1024U);
                first_ptr = f1->bgr_data.data();
            }
            {
                auto f2 = ppool->Acquire();
                ppool->PrepareBuffer(*f2, 128U * 1024U);
                REQUIRE(f2->bgr_data.data() == first_ptr);  // Recycled with zero reallocation!
            }
            REQUIRE(ppool->Hits() == 1U);
            ppool->ReleaseIdleBuffers();
            ppool->Shutdown();
        }
        REQUIRE(cam::core::GetPinnedWorkingSetBytes() == baseline_pinned);
    }

    // 53. Item10 Final Pass: NV12 LSC reuse/parity, NEON NV12->BGR parity, VideoWriter Tele LSC & PreviewRec reuse
    {
        // 53a. ApplyNv12ToCopy preserves dst.data capacity (zero heap churn) & fixes CRA pink edge shading
        const std::string lsc_path =
            std::filesystem::exists("config/lenses/cam1_lsc_3.6mm.txt")
                ? "config/lenses/cam1_lsc_3.6mm.txt"
                : "../config/lenses/cam1_lsc_3.6mm.txt";
        cam::application::ColorShadingCorrector lsc;
        REQUIRE(CAM_SUCCEEDED(lsc.LoadFromFile(lsc_path)));
        lsc.SetEnabled(true);

        const int W = 1280, H = 720;
        cv::Mat raw_bgr(H, W, CV_8UC3);
        for (int y = 0; y < H; ++y) {
            const float dy = (static_cast<float>(y) - H * 0.5f) / (H * 0.5f);
            uint8_t* row = raw_bgr.ptr<uint8_t>(y);
            for (int x = 0; x < W; ++x) {
                const float dx = (static_cast<float>(x) - W * 0.5f) / (W * 0.5f);
                const float r2 = std::min(1.0f, dx * dx + dy * dy);
                const uint8_t g = 128;
                const uint8_t r = static_cast<uint8_t>(std::min(230.0f, 128.0f * (1.0f + 0.72f * r2)));
                const uint8_t b = static_cast<uint8_t>(std::min(230.0f, 128.0f * (1.0f + 0.14f * r2)));
                row[x * 3 + 0] = b;
                row[x * 3 + 1] = g;
                row[x * 3 + 2] = r;
            }
        }
        cv::Mat i420;
        cv::cvtColor(raw_bgr, i420, cv::COLOR_BGR2YUV_I420);
        cam::domain::FrameBuffer tele_fb{};
        tele_fb.valid = true;
        tele_fb.camera_id = cam::domain::CameraId::TELE;
        tele_fb.format = cam::domain::PixelFormat::NV12;
        tele_fb.width = W;
        tele_fb.height = H;
        tele_fb.stride = W;
        tele_fb.uv_stride = W;
        tele_fb.seq = 1;
        tele_fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U);
        std::memcpy(tele_fb.data.data(), i420.data, static_cast<size_t>(W) * H);
        const size_t uv_n = static_cast<size_t>(W) * H / 4U;
        const uint8_t* up = i420.data + static_cast<size_t>(W) * H;
        const uint8_t* vp = up + uv_n;
        uint8_t* dst_uv = tele_fb.data.data() + static_cast<size_t>(W) * H;
        for (size_t i = 0; i < uv_n; ++i) {
            dst_uv[i * 2U + 0U] = up[i];
            dst_uv[i * 2U + 1U] = vp[i];
        }

        cam::domain::FrameBuffer nv12_out;
        REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12ToCopy(tele_fb, nv12_out)));
        const uint8_t* ptr_first = nv12_out.data.data();
        const size_t cap_first = nv12_out.data.capacity();
        REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12ToCopy(tele_fb, nv12_out)));
        REQUIRE(nv12_out.data.data() == ptr_first);
        REQUIRE(nv12_out.data.capacity() == cap_first);

        auto measure_edge_rg = [&](const cam::domain::FrameBuffer& fb) -> double {
            cv::Mat ym(fb.height, fb.width, CV_8UC1, const_cast<uint8_t*>(fb.YPlane()),
                       static_cast<size_t>(fb.YStride()));
            cv::Mat uvm(fb.height / 2, fb.width / 2, CV_8UC2, const_cast<uint8_t*>(fb.UvPlane()),
                        static_cast<size_t>(fb.UvStride()));
            cv::Mat bgr;
            cv::cvtColorTwoPlane(ym, uvm, bgr, cv::COLOR_YUV2BGR_NV12);
            cv::Rect edge(20, 20, 120, 120);
            cv::Scalar m = cv::mean(bgr(edge));
            return m[2] / std::max(1.0, m[1]);
        };
        const double raw_edge_rg = measure_edge_rg(tele_fb);
        const double cor_edge_rg = measure_edge_rg(nv12_out);
        REQUIRE(raw_edge_rg > 1.45);
        REQUIRE(cor_edge_rg < 1.15);

        // 53b. NEON NV12->BGR parity via RenderZoomFrame(1.0x) vs OpenCV cvtColorTwoPlane
        cam::application::ZoomSatController sat_parity;
        sat_parity.SetSmoothDurationMs(0);
        sat_parity.SetZoomRatio(1.0f);
        sat_parity.SetShadowToeParams(false, 0.0f, 0.0f);
        cam::domain::SyncedDualFrame df_par{};
        df_par.wide = tele_fb;
        df_par.wide.camera_id = cam::domain::CameraId::WIDE;
        cv::Mat neon_bgr, ref_bgr;
        REQUIRE(CAM_SUCCEEDED(sat_parity.RenderZoomFrame(df_par, W, H, neon_bgr, nullptr, nullptr, false)));
        cv::Mat ym(H, W, CV_8UC1, tele_fb.data.data());
        cv::Mat uvm(H / 2, W / 2, CV_8UC2, tele_fb.data.data() + static_cast<size_t>(W) * H);
        cv::cvtColorTwoPlane(ym, uvm, ref_bgr, cv::COLOR_YUV2BGR_NV12);
        cv::Mat diff_par;
        cv::absdiff(neon_bgr, ref_bgr, diff_par);
        double max_diff = 0.0;
        cv::minMaxLoc(diff_par.reshape(1), nullptr, &max_diff);
        const cv::Scalar mean_diff = cv::mean(diff_par);
        REQUIRE(max_diff <= 3.0);
        REQUIRE((mean_diff[0] + mean_diff[1] + mean_diff[2]) / 3.0 < 1.0);

        // 53c. DualCameraService VideoWriterLoop applies active Tele LSC to _cam1_tele.nv12 +
        //      SetLocalPreviewRecording start/stop/restart succeeds with pre-allocated buffers!
        class PinkTeleMockSource : public cam::ports::ICameraSource {
        public:
            PinkTeleMockSource(cam::domain::CameraId cid, const cam::domain::FrameBuffer& tmpl)
                : cid_(cid), tmpl_(tmpl) {}
            CamResult Open(const cam::domain::CameraProfile& p) override {
                prof_ = p;
                open_ = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (!open_) return CAM_RESULT_E_NOT_READY;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                out = tmpl_;
                out.camera_id = cid_;
                out.seq = ++seq_;
                out.sof_ts_us = 2000000ULL + out.seq * 16667ULL;
                out.eof_ts_us = out.sof_ts_us + 1000ULL;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }
        private:
            cam::domain::CameraId cid_;
            cam::domain::FrameBuffer tmpl_;
            cam::domain::CameraProfile prof_{};
            bool open_{false};
            uint64_t seq_{0};
        };

        cam::domain::FrameBuffer wide_neutral = tele_fb;
        wide_neutral.camera_id = cam::domain::CameraId::WIDE;
        std::memset(wide_neutral.data.data(), 128, static_cast<size_t>(W) * H);
        std::memset(wide_neutral.data.data() + static_cast<size_t>(W) * H, 128, static_cast<size_t>(W) * H / 2U);

        const std::string tmp_rec_dir = "/tmp/cam_test_item10_rec";
        std::error_code ec;
        std::filesystem::remove_all(tmp_rec_dir, ec);
        auto w_src = std::make_shared<PinkTeleMockSource>(cam::domain::CameraId::WIDE, wide_neutral);
        auto t_src = std::make_shared<PinkTeleMockSource>(cam::domain::CameraId::TELE, tele_fb);
        const std::string cfg_override_path =
            std::filesystem::exists("config/cam_override_settings.txt")
                ? "config/cam_override_settings.txt"
                : "../config/cam_override_settings.txt";
        auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_override_path);
        cam::application::DualCameraService svc_rec(
            w_src, t_src, cfg_p, std::make_shared<MockKmdControl>(),
            std::make_shared<MockComposer>(), tmp_rec_dir, 4);
        cam::domain::CameraProfile wp_r{cam::domain::CameraId::WIDE, 0, W, H, 60, "WIDE"};
        cam::domain::CameraProfile tp_r{cam::domain::CameraId::TELE, 1, W, H, 60, "TELE"};
        REQUIRE(CAM_SUCCEEDED(svc_rec.Initialize(wp_r, tp_r)));
        REQUIRE(CAM_SUCCEEDED(svc_rec.Start()));
        REQUIRE(CAM_SUCCEEDED(svc_rec.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
        REQUIRE(svc_rec.GetTeleLscStatus().calibrated);
        REQUIRE(CAM_SUCCEEDED(svc_rec.SetTeleLscEnabled(true)));

        // Record dual NV12 video -> _cam1_tele.nv12 MUST have LSC applied (edge R/G < 1.15)!
        std::string vid_pfx;
        REQUIRE(CAM_SUCCEEDED(svc_rec.SetVideoStreamEnabled(true, &vid_pfx)));
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        REQUIRE(CAM_SUCCEEDED(svc_rec.SetVideoStreamEnabled(false)));
        REQUIRE(CAM_SUCCEEDED(svc_rec.WaitVideoStreamFinalized(5000)));
        const std::string tele_nv12_path = vid_pfx + "_cam1_tele.nv12";
        std::ifstream tif(tele_nv12_path, std::ios::binary);
        REQUIRE(tif.is_open());
        const size_t frame_bytes = static_cast<size_t>(W) * H * 3U / 2U;
        cam::domain::FrameBuffer rec_tele{};
        rec_tele.valid = true;
        rec_tele.format = cam::domain::PixelFormat::NV12;
        rec_tele.width = W;
        rec_tele.height = H;
        rec_tele.stride = W;
        rec_tele.uv_stride = W;
        rec_tele.data.resize(frame_bytes);
        tif.read(reinterpret_cast<char*>(rec_tele.data.data()), static_cast<std::streamsize>(frame_bytes));
        REQUIRE(static_cast<size_t>(tif.gcount()) == frame_bytes);
        const double rec_edge_rg = measure_edge_rg(rec_tele);
        REQUIRE(rec_edge_rg < 1.15);

        // Start/stop/restart local 1280x720 preview NV12 recording (reusing pre-allocated buffers)
        svc_rec.SetLocalPreviewDemand(true);
        std::string lp_path1, lp_path2;
        REQUIRE(CAM_SUCCEEDED(svc_rec.SetLocalPreviewRecording(true, &lp_path1)));
        std::this_thread::sleep_for(std::chrono::milliseconds(140));
        REQUIRE(CAM_SUCCEEDED(svc_rec.SetLocalPreviewRecording(false)));
        REQUIRE(CAM_SUCCEEDED(svc_rec.WaitLocalPreviewRecordingFinalized(5000)));
        REQUIRE(std::filesystem::exists(lp_path1));
        REQUIRE(std::filesystem::file_size(lp_path1) >= frame_bytes);

        REQUIRE(CAM_SUCCEEDED(svc_rec.SetLocalPreviewRecording(true, &lp_path2)));
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        REQUIRE(CAM_SUCCEEDED(svc_rec.SetLocalPreviewRecording(false)));
        REQUIRE(CAM_SUCCEEDED(svc_rec.WaitLocalPreviewRecordingFinalized(5000)));
        REQUIRE(std::filesystem::exists(lp_path2));
        REQUIRE(std::filesystem::file_size(lp_path2) >= frame_bytes);

        svc_rec.SetLocalPreviewDemand(false);
        REQUIRE(CAM_SUCCEEDED(svc_rec.Stop()));
        std::filesystem::remove_all(tmp_rec_dir, ec);
    }

    // 55. Sliding 500ms LocalPreview FPS stability across mode switch + TriggerSnapshot absorbing
    //     delayed TELE first frame after warm-up TIMEOUT_CONTINUE (and fail-closed on missing TELE)
    {
        class DelayedTeleMockSource final : public cam::ports::ICameraSource {
        public:
            DelayedTeleMockSource(cam::domain::CameraId cid, int delay_open_ms, bool stall_forever)
                : cid_(cid), delay_open_ms_(delay_open_ms), stall_forever_(stall_forever) {}

            CamResult Open(const cam::domain::CameraProfile& p) override {
                prof_ = p;
                open_ = true;
                open_tp_ = std::chrono::steady_clock::now();
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override {
                open_ = false;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ReadFrame(cam::domain::FrameBuffer& out_frame) override {
                if (!open_) return CAM_RESULT_E_NOT_READY;
                std::this_thread::sleep_for(std::chrono::milliseconds(16));
                if (stall_forever_) {
                    return CAM_RESULT_E_TIMEOUT;
                }
                if (delay_open_ms_ > 0) {
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                                std::chrono::steady_clock::now() - open_tp_)
                                                .count();
                    if (elapsed_ms < delay_open_ms_) {
                        return CAM_RESULT_E_TIMEOUT;
                    }
                }
                const int w = prof_.width;
                const int h = prof_.height;
                out_frame.camera_id = cid_;
                out_frame.seq = ++seq_;
                out_frame.width = w;
                out_frame.height = h;
                out_frame.stride = w;
                out_frame.uv_stride = w;
                out_frame.format = cam::domain::PixelFormat::NV12;
                out_frame.valid = true;
                const auto now_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
                out_frame.sof_ts_us = now_us;
                out_frame.eof_ts_us = now_us;
                out_frame.data.assign(static_cast<size_t>(w) * h * 3U / 2U, 128U);
                out_frame.meta.exposure_ns = 10000000ULL;
                out_frame.meta.analog_gain = 2.0f;
                out_frame.meta.frame_duration_ns = 16666667ULL;
                return CAM_RESULT_SUCCESS;
            }
            bool IsOpen() const override { return open_; }
            cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }

        private:
            cam::domain::CameraId cid_;
            int delay_open_ms_{0};
            bool stall_forever_{false};
            cam::domain::CameraProfile prof_{};
            std::atomic<bool> open_{false};
            std::chrono::steady_clock::time_point open_tp_{};
            uint64_t seq_{0};
        };

        const int W = 320;
        const int H = 180;
        const std::string tmp_snap_dir = "/tmp/cam_test_item10_snap";
        std::error_code ec;
        std::filesystem::remove_all(tmp_snap_dir, ec);
        const std::string cfg_override_path =
            std::filesystem::exists("config/cam_override_settings.txt")
                ? "config/cam_override_settings.txt"
                : "../config/cam_override_settings.txt";
        auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_override_path);

        // 55a: TELE takes 450ms after Open() to deliver its first frame (simulating warm-up
        //      TIMEOUT_CONTINUE) -> TriggerSnapshot MUST wait and return BOTH W#>0 and T#>0!
        {
            auto w_src = std::make_shared<DelayedTeleMockSource>(cam::domain::CameraId::WIDE, 0, false);
            auto t_src = std::make_shared<DelayedTeleMockSource>(cam::domain::CameraId::TELE, 450, false);
            cam::application::DualCameraService svc_snap(
                w_src, t_src, cfg_p, std::make_shared<MockKmdControl>(),
                std::make_shared<MockComposer>(), tmp_snap_dir, 4);
            cam::domain::CameraProfile wp{cam::domain::CameraId::WIDE, 0, W, H, 60, "WIDE"};
            cam::domain::CameraProfile tp{cam::domain::CameraId::TELE, 1, W, H, 60, "TELE"};
            REQUIRE(CAM_SUCCEEDED(svc_snap.Initialize(wp, tp)));
            REQUIRE(CAM_SUCCEEDED(svc_snap.Start()));
            REQUIRE(svc_snap.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_WIDE);

            // Also verify LocalPreview sliding FPS stays live (~55-65fps) after mode switches
            svc_snap.SetLocalPreviewDemand(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(150));

            cam::application::SnapshotReport rep{};
            CamResult snap_res = svc_snap.TriggerSnapshot(rep);
            REQUIRE(CAM_SUCCEEDED(snap_res));
            REQUIRE(rep.wide_seq > 0ULL);
            REQUIRE(rep.tele_seq > 0ULL);
            REQUIRE(!rep.wide_nv12_path.empty());
            REQUIRE(!rep.tele_nv12_path.empty());
            REQUIRE(std::filesystem::exists(rep.wide_nv12_path));
            REQUIRE(std::filesystem::exists(rep.tele_nv12_path));

            // Switch to DUAL_SYNC and let sliding 500ms window settle -> live FPS > 50fps
            REQUIRE(CAM_SUCCEEDED(svc_snap.SetSatPowerSave(false)));
            REQUIRE(CAM_SUCCEEDED(svc_snap.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            std::this_thread::sleep_for(std::chrono::milliseconds(600));
            const auto lp_st = svc_snap.GetLocalPreviewStats();
            REQUIRE(lp_st.rendered_frames >= 20ULL);
            REQUIRE(lp_st.preview_fps >= 50.0);

            svc_snap.SetLocalPreviewDemand(false);
            REQUIRE(svc_snap.GetLocalPreviewStats().preview_fps == 0.0);
            REQUIRE(CAM_SUCCEEDED(svc_snap.Stop()));
        }

        // 55b: TELE opens cleanly but delivers 0 frames (permanently stalled) -> TriggerSnapshot
        //      MUST fail closed with CAM_RESULT_E_NOT_READY instead of returning empty T#0 ()!
        {
            auto w_src = std::make_shared<DelayedTeleMockSource>(cam::domain::CameraId::WIDE, 0, false);
            auto t_src = std::make_shared<DelayedTeleMockSource>(cam::domain::CameraId::TELE, 0, true);
            cam::application::DualCameraService svc_fail(
                w_src, t_src, cfg_p, std::make_shared<MockKmdControl>(),
                std::make_shared<MockComposer>(), tmp_snap_dir, 4);
            cam::domain::CameraProfile wp{cam::domain::CameraId::WIDE, 0, W, H, 60, "WIDE"};
            cam::domain::CameraProfile tp{cam::domain::CameraId::TELE, 1, W, H, 60, "TELE"};
            REQUIRE(CAM_SUCCEEDED(svc_fail.Initialize(wp, tp)));
            REQUIRE(CAM_SUCCEEDED(svc_fail.Start()));
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            cam::application::SnapshotReport rep{};
            CamResult snap_res = svc_fail.TriggerSnapshot(rep);
            REQUIRE(snap_res == CAM_RESULT_E_NOT_READY);
            REQUIRE(rep.tele_nv12_path.empty());
            REQUIRE(CAM_SUCCEEDED(svc_fail.Stop()));
        }

        std::filesystem::remove_all(tmp_snap_dir, ec);
    }

    // 56. Item 10 final hardening:
    //     (a) LibArgusSource AEB bracket exposure/gain allocation (1.5ms VTS safety margin,
    //         analog-gain-first on +1.5EV preserving 50Hz grid & 60fps period)
    //     (b) FrameSyncEngine sliding ~500ms producer FPS estimator
    //     (c) DualCameraService S4 power-mode serialization & AcquireDualLease/TriggerSnapshot
    //         race protection (queued SAT async SINGLE_WIDE must NEVER preempt DUAL_SYNC or snapshot)
    {
        // 56a: ComputeAebBracketExposure
        {
            using cam::adapters::outbound::LibArgusSource;
            constexpr uint64_t kFrameDur60 = 16666667ULL;
            constexpr uint64_t kMinExp = 13000ULL;
            constexpr uint64_t kMaxExp = 683000000ULL;
            constexpr uint64_t kSafeAebCeil60 = kFrameDur60 - 1500000ULL;  // 15.167ms

            // Case 1: Indoor 50Hz base (10ms, gain=2.0, isp=1.0) -> +1.5EV stays at 10ms via analog gain!
            uint64_t e_pos = 0ULL, e_neg = 0ULL, e_zero = 0ULL;
            float g_pos = 0.0f, g_neg = 0.0f, g_zero = 0.0f;
            float isp_pos = 0.0f, isp_neg = 0.0f, isp_zero = 0.0f;
            LibArgusSource::ComputeAebBracketExposure(
                10000000ULL, 2.0f, 1.0f, +1.5f,
                kMinExp, kMaxExp, kFrameDur60, 1.0f, 10.625f, 1.0f, 8.0f,
                e_pos, g_pos, isp_pos);
            REQUIRE(e_pos == 10000000ULL);
            REQUIRE(std::fabs(g_pos - 2.0f * std::exp2(1.5f)) < 0.05f);
            REQUIRE(std::fabs(isp_pos - 1.0f) < 0.02f);

            // Case 2: Dim scene near max exposure (16.0ms, gain=6.0) -> +1.5EV clamps exp <= 15.17ms
            //         and spills cleanly into max analog gain + ISP digital gain (never exceeds 60fps!)
            uint64_t e_dim = 0ULL;
            float g_dim = 0.0f, isp_dim = 0.0f;
            LibArgusSource::ComputeAebBracketExposure(
                16000000ULL, 6.0f, 1.0f, +1.5f,
                kMinExp, kMaxExp, kFrameDur60, 1.0f, 10.625f, 1.0f, 8.0f,
                e_dim, g_dim, isp_dim);
            REQUIRE(e_dim <= kSafeAebCeil60);
            REQUIRE(std::fabs(g_dim - 10.625f) < 0.02f);
            const double target_et = 16000000.0 * 6.0 * std::exp2(1.5);
            const double actual_et = static_cast<double>(e_dim) * static_cast<double>(g_dim) * static_cast<double>(isp_dim);
            REQUIRE(std::fabs(actual_et - target_et) / target_et < 0.01);

            // Case 3: -1.5EV drops analog gain before shortening exposure; 0EV preserves exact base
            LibArgusSource::ComputeAebBracketExposure(
                10000000ULL, 4.0f, 1.0f, -1.5f,
                kMinExp, kMaxExp, kFrameDur60, 1.0f, 10.625f, 1.0f, 8.0f,
                e_neg, g_neg, isp_neg);
            REQUIRE(e_neg == 10000000ULL);
            REQUIRE(std::fabs(g_neg - 4.0f * std::exp2(-1.5f)) < 0.05f);

            LibArgusSource::ComputeAebBracketExposure(
                10000000ULL, 2.0f, 1.0f, 0.0f,
                kMinExp, kMaxExp, kFrameDur60, 1.0f, 10.625f, 1.0f, 8.0f,
                e_zero, g_zero, isp_zero);
            REQUIRE(e_zero == 10000000ULL);
            REQUIRE(std::fabs(g_zero - 2.0f) < 0.01f);
            REQUIRE(std::fabs(isp_zero - 1.0f) < 0.01f);
        }

        // 56b: FrameSyncEngine sliding ~500ms producer FPS estimator
        {
            std::array<uint64_t, 64> ring{};
            size_t head = 0U;
            size_t count = 0U;
            // Push 40 steady 60fps timestamps (16667us apart)
            uint64_t ts = 1000000ULL;
            for (int i = 0; i < 40; ++i) {
                ring[head] = ts;
                head = (head + 1U) % ring.size();
                if (count < ring.size()) ++count;
                ts += 16667ULL;
            }
            const double fps60 = cam::kmd_sync::FrameSyncEngine::ComputeSlidingProducerFps(
                ring.data(), ring.size(), head, count, ts - 16667ULL);
            REQUIRE(fps60 >= 59.5 && fps60 <= 60.5);
            // Stale (>2s idle) decays honestly to 0.0
            const double fps_idle = cam::kmd_sync::FrameSyncEngine::ComputeSlidingProducerFps(
                ring.data(), ring.size(), head, count, ts + 2500000ULL);
            REQUIRE(fps_idle == 0.0);
        }

        // 56c: S4 power-mode transition race regression:
        //      Queued SAT async downgrade + SetSatPowerSave(false) + explicit SetPowerMode(DUAL_SYNC)
        //      MUST remain DUAL_SYNC and sustain ~60fps producer/preview FPS without rogue teardown!
        {
            class Steady60MockSource final : public cam::ports::ICameraSource {
            public:
                explicit Steady60MockSource(cam::domain::CameraId cid) : cid_(cid) {}
                CamResult Open(const cam::domain::CameraProfile& p) override {
                    prof_ = p;
                    open_ = true;
                    return CAM_RESULT_SUCCESS;
                }
                CamResult Close() override {
                    open_ = false;
                    return CAM_RESULT_SUCCESS;
                }
                CamResult ReadFrame(cam::domain::FrameBuffer& out_frame) override {
                    if (!open_) return CAM_RESULT_E_NOT_READY;
                    std::this_thread::sleep_for(std::chrono::milliseconds(16));
                    const int w = prof_.width;
                    const int h = prof_.height;
                    out_frame.camera_id = cid_;
                    out_frame.seq = ++seq_;
                    out_frame.width = w;
                    out_frame.height = h;
                    out_frame.stride = w;
                    out_frame.uv_stride = w;
                    out_frame.format = cam::domain::PixelFormat::NV12;
                    out_frame.valid = true;
                    const auto now_us = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
                    out_frame.sof_ts_us = now_us;
                    out_frame.eof_ts_us = now_us;
                    out_frame.data.assign(static_cast<size_t>(w) * h * 3U / 2U, 128U);
                    out_frame.meta.exposure_ns = 10000000ULL;
                    out_frame.meta.analog_gain = 2.0f;
                    out_frame.meta.frame_duration_ns = 16666667ULL;
                    return CAM_RESULT_SUCCESS;
                }
                bool IsOpen() const override { return open_; }
                cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }

            private:
                cam::domain::CameraId cid_;
                cam::domain::CameraProfile prof_{};
                std::atomic<bool> open_{false};
                uint64_t seq_{0};
            };

            const std::string cfg_override_path =
                std::filesystem::exists("config/cam_override_settings.txt")
                    ? "config/cam_override_settings.txt"
                    : "../config/cam_override_settings.txt";
            auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_override_path);
            auto w_src = std::make_shared<Steady60MockSource>(cam::domain::CameraId::WIDE);
            auto t_src = std::make_shared<Steady60MockSource>(cam::domain::CameraId::TELE);
            cam::application::DualCameraService svc_s4(
                w_src, t_src, cfg_p, std::make_shared<MockKmdControl>(),
                std::make_shared<MockComposer>(), "/tmp/cam_test_item10_s4", 4);
            cam::domain::CameraProfile wp{cam::domain::CameraId::WIDE, 0, 320, 180, 60, "WIDE"};
            cam::domain::CameraProfile tp{cam::domain::CameraId::TELE, 1, 320, 180, 60, "TELE"};
            REQUIRE(CAM_SUCCEEDED(svc_s4.Initialize(wp, tp)));
            REQUIRE(CAM_SUCCEEDED(svc_s4.Start()));
            svc_s4.SetLocalPreviewDemand(true);

            // Start in DUAL_SYNC with power_save=true, then race an async SINGLE_WIDE request
            // immediately against SetSatPowerSave(false) + explicit SetPowerMode(DUAL_SYNC).
            REQUIRE(CAM_SUCCEEDED(svc_s4.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            REQUIRE(CAM_SUCCEEDED(svc_s4.SetSatPowerSave(true)));
            auto stale_f = svc_s4.RequestPowerModeAsync(cam::domain::SensorPowerMode::SINGLE_WIDE);
            REQUIRE(CAM_SUCCEEDED(svc_s4.SetSatPowerSave(false)));
            REQUIRE(CAM_SUCCEEDED(svc_s4.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            // Let CHI_PowerCtrl loop tick multiple times (>450ms) and verify mode NEVER reverts
            std::this_thread::sleep_for(std::chrono::milliseconds(550));
            REQUIRE(svc_s4.GetPowerMode() == cam::domain::SensorPowerMode::DUAL_SYNC);
            const auto st_s4 = svc_s4.GetSyncStats();
            const auto lp_s4 = svc_s4.GetLocalPreviewStats();
            REQUIRE(st_s4.wide_fps >= 50.0);
            REQUIRE(st_s4.tele_fps >= 50.0);
            REQUIRE(lp_s4.preview_fps >= 50.0);

            // Also verify TriggerSnapshot racing an async SINGLE_WIDE downgrade still captures
            // a complete W#>0 & T#>0 dual pair instead of aborting with T#0!
            REQUIRE(CAM_SUCCEEDED(svc_s4.SetSatPowerSave(true)));
            (void)svc_s4.RequestPowerModeAsync(cam::domain::SensorPowerMode::SINGLE_WIDE);
            cam::application::SnapshotReport race_rep{};
            REQUIRE(CAM_SUCCEEDED(svc_s4.TriggerSnapshot(race_rep)));
            REQUIRE(race_rep.wide_seq > 0ULL);
            REQUIRE(race_rep.tele_seq > 0ULL);

            svc_s4.SetLocalPreviewDemand(false);
            REQUIRE(CAM_SUCCEEDED(svc_s4.Stop()));
            std::error_code ec;
            std::filesystem::remove_all("/tmp/cam_test_item10_s4", ec);
        }
    }

    // 57. Item 10 QA Regression Fixes:
    //     57a: WIDE warm-up 0-frame auto-reopen recovery + fail-closed SINGLE_WIDE refusing to kill healthy TELE
    //     57b: PhotoCaptureService ZSL early DMA-BUF shared_ptr release before JPEG encode/save
    //     57c: High-ISP-gain Tele LSC rolloff + 3A-Sync ceiling double-step & transient wb_trim guard
    {
        // 57a. Wedged 0-frame WIDE recovery & fail-closed SINGLE_WIDE guard
        {
            class FlakyWideSource final : public cam::ports::ICameraSource {
            public:
                FlakyWideSource(cam::domain::CameraId cid, int fail_opens)
                    : cid_(cid), fail_opens_(fail_opens) {}
                bool SupportsZeroCopy() const override { return true; }
                CamResult Open(const cam::domain::CameraProfile& p) override {
                    prof_ = p;
                    open_calls_.fetch_add(1, std::memory_order_relaxed);
                    open_.store(true, std::memory_order_relaxed);
                    return CAM_RESULT_SUCCESS;
                }
                CamResult Close() override {
                    open_.store(false, std::memory_order_relaxed);
                    return CAM_RESULT_SUCCESS;
                }
                bool IsOpen() const override { return open_.load(std::memory_order_relaxed); }
                cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }
                CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                    if (!open_.load(std::memory_order_relaxed)) return CAM_RESULT_E_NOT_READY;
                    std::this_thread::sleep_for(std::chrono::milliseconds(4));
                    if (fail_opens_ < 0 || open_calls_.load(std::memory_order_relaxed) <= fail_opens_) {
                        return CAM_RESULT_E_TIMEOUT;
                    }
                    const auto now_us = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
                    out.valid = true;
                    out.camera_id = cid_;
                    out.format = cam::domain::PixelFormat::NV12;
                    out.width = 64;
                    out.height = 36;
                    out.stride = 64;
                    out.uv_stride = 64;
                    out.seq = ++seq_;
                    out.sof_ts_us = now_us;
                    out.eof_ts_us = now_us + 200ULL;
                    out.meta.exposure_ns = 10000000ULL;
                    out.meta.analog_gain = 4.0f;
                    out.meta.frame_duration_ns = 16666667ULL;
                    out.data.assign(64U * 36U * 3U / 2U, 128U);
                    return CAM_RESULT_SUCCESS;
                }
                std::atomic<int> open_calls_{0};
            private:
                cam::domain::CameraId cid_;
                int fail_opens_{0};
                cam::domain::CameraProfile prof_{};
                std::atomic<bool> open_{false};
                uint64_t seq_{0};
            };

            cam::domain::CameraProfile wp{cam::domain::CameraId::WIDE, 0, 64, 36, 60, "WIDE"};
            cam::domain::CameraProfile tp{cam::domain::CameraId::TELE, 1, 64, 36, 60, "TELE"};

            // (i) 1st Open() wedges with 0 frames -> StartSensorThread auto-reopens (2nd Open() succeeds!)
            {
                auto w_recover = std::make_shared<FlakyWideSource>(cam::domain::CameraId::WIDE, 1);
                auto t_ok = std::make_shared<FlakyWideSource>(cam::domain::CameraId::TELE, 0);
                cam::kmd_sync::FrameSyncEngine eng(w_recover, t_ok);
                eng.SetWarmupTimeoutMs(90U);
                REQUIRE(CAM_SUCCEEDED(eng.Configure(wp, tp)));
                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_TELE)));
                REQUIRE(CAM_SUCCEEDED(eng.Start()));
                std::shared_ptr<cam::domain::SyncedDualFrame> f0;
                REQUIRE(CAM_SUCCEEDED(eng.PopReadySyncedFrame(250, f0)));
                REQUIRE(f0 && f0->tele.valid);

                // SINGLE_TELE -> DUAL_SYNC wakes WIDE: attempt 1 wedges (0 frames), reopen attempt 2 converges!
                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                REQUIRE(w_recover->open_calls_.load() == 2);

                // Subsequent DUAL_SYNC -> SINGLE_WIDE succeeds cleanly with live WIDE frames!
                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
                REQUIRE(eng.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_WIDE);
                std::shared_ptr<cam::domain::SyncedDualFrame> fw;
                bool got_wide = false;
                for (int i = 0; i < 15; ++i) {
                    if (CAM_SUCCEEDED(eng.PopReadySyncedFrame(80, fw)) && fw && fw->wide.valid && !fw->tele.valid) {
                        got_wide = true;
                        break;
                    }
                }
                REQUIRE(got_wide);
                REQUIRE(CAM_SUCCEEDED(eng.Stop()));
            }

            // (ii) Permanently 0-frame WIDE on SINGLE_TELE -> DUAL_SYNC -> SINGLE_WIDE MUST refuse
            //      to power off healthy TELE (graceful fallback returns DEGRADED and TELE keeps streaming!)
            {
                auto w_dead = std::make_shared<FlakyWideSource>(cam::domain::CameraId::WIDE, -1);
                auto t_ok = std::make_shared<FlakyWideSource>(cam::domain::CameraId::TELE, 0);
                cam::kmd_sync::FrameSyncEngine eng(w_dead, t_ok);
                eng.SetWarmupTimeoutMs(50U);
                REQUIRE(CAM_SUCCEEDED(eng.Configure(wp, tp)));
                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_TELE)));
                REQUIRE(CAM_SUCCEEDED(eng.Start()));
                std::shared_ptr<cam::domain::SyncedDualFrame> f0;
                REQUIRE(CAM_SUCCEEDED(eng.PopReadySyncedFrame(250, f0)));
                REQUIRE(f0 && f0->tele.valid);

                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                CamResult sw_res = eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE);
                REQUIRE(CAM_IS_DEGRADED(sw_res));
                REQUIRE(eng.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_TELE);
                REQUIRE(t_ok->IsOpen());
                std::shared_ptr<cam::domain::SyncedDualFrame> ft;
                bool tele_alive = false;
                for (int i = 0; i < 15; ++i) {
                    if (CAM_SUCCEEDED(eng.PopReadySyncedFrame(80, ft)) && ft && ft->tele.valid) {
                        tele_alive = true;
                        break;
                    }
                }
                REQUIRE(tele_alive);
                REQUIRE(CAM_SUCCEEDED(eng.Stop()));
            }
        }

        // 57b. PhotoCaptureService ZSL releases SyncedDualFrame ring refs cleanly (no lingering refcount!)
        {
            const std::string tmp_zsl_dir = "/tmp/cam_test_item10_zsl_release";
            std::error_code ec;
            std::filesystem::remove_all(tmp_zsl_dir, ec);
            cam::application::PhotoCaptureService pcs(tmp_zsl_dir);
            REQUIRE(CAM_SUCCEEDED(pcs.Start()));

            auto make_sync_nv12 = [](uint64_t seq, uint8_t yv) {
                auto sf = std::make_shared<cam::domain::SyncedDualFrame>();
                sf->wide.valid = true;
                sf->wide.camera_id = cam::domain::CameraId::WIDE;
                sf->wide.format = cam::domain::PixelFormat::NV12;
                sf->wide.width = 160;
                sf->wide.height = 90;
                sf->wide.stride = 160;
                sf->wide.uv_stride = 160;
                sf->wide.seq = seq;
                sf->wide.data.assign(160U * 90U * 3U / 2U, yv);
                std::memset(sf->wide.data.data() + 160U * 90U, 128, 160U * 90U / 2U);
                return sf;
            };

            auto f1 = make_sync_nv12(1, 110);
            auto f2 = make_sync_nv12(2, 130);
            pcs.PushZslFrame(f1);
            pcs.PushZslFrame(f2);
            std::weak_ptr<cam::domain::SyncedDualFrame> w1 = f1;
            std::weak_ptr<cam::domain::SyncedDualFrame> w2 = f2;
            // Clear ring right after capture triggers: ExecuteJob must not retain zsl_snapshot!
            cam::domain::PhotoCaptureStatus pst{};
            CamResult cr = pcs.TriggerCapture(
                cam::domain::PhotoMode::ZSL, false, cam::domain::SceneDecision::NORMAL, {},
                nullptr, nullptr, true, pst, cam::domain::CameraId::WIDE, nullptr);
            REQUIRE(CAM_SUCCEEDED(cr));
            REQUIRE(pst.executed_mode == "ZSL");
            REQUIRE(!pst.jpeg_path.empty() && std::filesystem::exists(pst.jpeg_path));
            pcs.ClearZsl();
            f1.reset();
            f2.reset();
            REQUIRE(w1.expired());
            REQUIRE(w2.expired());
            REQUIRE(CAM_SUCCEEDED(pcs.Stop()));
            std::filesystem::remove_all(tmp_zsl_dir, ec);
        }

        // 57c. High-ISP-gain Tele LSC rolloff & 3A-Sync high-ISP ceiling double-step guard
        {
            REQUIRE(std::fabs(cam::application::ColorShadingCorrector::ComputeIspLscStrength(1.0f) - 1.0f) < 1e-4f);
            REQUIRE(std::fabs(cam::application::ColorShadingCorrector::ComputeIspLscStrength(4.0f) - 1.0f) < 1e-4f);
            const float s32 = cam::application::ColorShadingCorrector::ComputeIspLscStrength(32.0f);
            const float s140 = cam::application::ColorShadingCorrector::ComputeIspLscStrength(140.0f);
            REQUIRE(s32 > 0.55f && s32 < 0.75f);
            REQUIRE(std::fabs(s140 - 0.40f) < 0.02f);

            cam::application::ColorShadingCorrector lsc("config/lenses/cam1_lsc_3.6mm.txt");
            if (!lsc.IsCalibrated()) (void)lsc.LoadFromFile("config/lenses/cam1_lsc_3.6mm.txt");
            if (!lsc.IsCalibrated()) (void)lsc.LoadFromFile("/home/aa/Camera/config/lenses/cam1_lsc_3.6mm.txt");
            REQUIRE(lsc.IsActive());

            // Construct weak-CRA neutral NV12 frame (representing dark-room isp=140x where Tegra ISP
            // chroma suppression leaves flat neutral R/G~1.00): high-ISP rolloff must keep 15..85%
            // post-LSC R/G much closer to 1.00 (delta <= 0.04) than unattenuated isp=1.0x!
            const int W = 320, H = 180;
            auto make_flat_nv12 = [&](float isp_gain) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W;
                fb.height = H;
                fb.stride = W;
                fb.uv_stride = W;
                fb.meta.isp_digital_gain = isp_gain;
                fb.data.assign(static_cast<size_t>(W) * H * 3U / 2U, 128U);
                return fb;
            };
            auto roi15_rg = [&](const cam::domain::FrameBuffer& fb) {
                cv::Mat nv12(H * 3 / 2, W, CV_8UC1, const_cast<uint8_t*>(fb.data.data()));
                cv::Mat bgr;
                cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);
                cv::Mat roi = bgr(cv::Rect(W * 15 / 100, H * 15 / 100, W * 70 / 100, H * 70 / 100));
                const cv::Scalar m = cv::mean(roi);
                return m[2] / std::max(1.0, m[1]);
            };
            cam::domain::FrameBuffer low_isp_out{}, high_isp_out{};
            REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12ToCopy(make_flat_nv12(1.5f), low_isp_out)));
            REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12ToCopy(make_flat_nv12(140.0f), high_isp_out)));
            const double rg_low = roi15_rg(low_isp_out);
            const double rg_high = roi15_rg(high_isp_out);
            REQUIRE(std::fabs(rg_high - 1.0) < 0.045);
            REQUIRE(std::fabs(rg_high - 1.0) < std::fabs(rg_low - 1.0));
        }
        // 58. EglStrmComm* RT protection & zero-mmap MertensScratch / HDR DMA-BUF release
        {
            // 58a. EglStrmComm* priority hierarchy & thread-name matcher + affinity isolation
            REQUIRE(cam::core::kEglStreamCommFifoPrio == 9);
            REQUIRE(cam::core::kEglStreamCommFifoPrio < cam::core::kKmdCaptureFifoPrio);
            REQUIRE(cam::core::kEglStreamCommFifoPrio > cam::core::kResultDispatchFifoPrio);
            REQUIRE(cam::core::kEglStreamCommFifoPrio <= cam::core::kMaxModerateRtFifoPrio);
            REQUIRE(cam::core::IsEglStreamCommThreadName("EglStrmComm*021"));
            REQUIRE(cam::core::IsEglStreamCommThreadName("EglStrmComm*A81"));
            REQUIRE(!cam::core::IsEglStreamCommThreadName("CHI_PhotoWorker"));
            REQUIRE(!cam::core::IsEglStreamCommThreadName("CAM0_Wide_KMD"));
            REQUIRE(!cam::core::IsEglStreamCommThreadName(nullptr));

            const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
            std::atomic<bool> egl_ready{false};
            std::atomic<bool> egl_release{false};
            bool egl_off_sensor_cores = false;
            std::thread egl_thr([&]() {
                (void)::pthread_setname_np(::pthread_self(), "EglStrmComm*T99");
                egl_ready.store(true, std::memory_order_release);
                while (!egl_release.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (ncpu < 6) {
                    egl_off_sensor_cores = true;
                } else {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    if (::pthread_getaffinity_np(::pthread_self(), sizeof(set), &set) == 0) {
                        egl_off_sensor_cores = !CPU_ISSET(2, &set) && !CPU_ISSET(3, &set) &&
                                               (CPU_ISSET(0, &set) || CPU_ISSET(1, &set) ||
                                                CPU_ISSET(4, &set) || CPU_ISSET(5, &set));
                    }
                }
            });
            while (!egl_ready.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            (void)cam::core::EnforceProcessNonKmdAffinity();
            egl_release.store(true, std::memory_order_release);
            egl_thr.join();
            REQUIRE(egl_off_sensor_cores);

            // 58b. MertensScratch zero-realloc steady-state reuse at 1280x720x3
            const int W = 1280, H = 720;
            cv::Mat ev_neg(H, W, CV_8UC3, cv::Scalar(15, 15, 15));
            cv::Mat ev_zero(H, W, CV_8UC3, cv::Scalar(70, 70, 70));
            cv::Mat ev_pos(H, W, CV_8UC3, cv::Scalar(155, 155, 155));
            cv::rectangle(ev_neg, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(140, 150, 160), cv::FILLED);
            cv::rectangle(ev_zero, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(255, 255, 255), cv::FILLED);
            cv::rectangle(ev_pos, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(255, 255, 255), cv::FILLED);
            cam::application::PhotoCaptureService::MertensScratch scratch;
            cv::Mat fused;
            REQUIRE(CAM_SUCCEEDED(cam::application::PhotoCaptureService::FuseMertensFastWithScratch(
                {ev_neg, ev_pos, ev_zero}, fused, scratch)));
            const uint8_t* slab_ptr_1 = scratch.slab.data();
            const size_t slab_cap_1 = scratch.slab.capacity();
            const uint8_t* out_ptr_1 = fused.data;
            REQUIRE(slab_ptr_1 != nullptr && slab_cap_1 > 0U && out_ptr_1 != nullptr);

            const auto t_warm0 = std::chrono::steady_clock::now();
            REQUIRE(CAM_SUCCEEDED(cam::application::PhotoCaptureService::FuseMertensFastWithScratch(
                {ev_neg, ev_pos, ev_zero}, fused, scratch)));
            const double warm_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - t_warm0)
                                       .count();
            // Steady-state 2nd HDR fusion MUST reuse slab & output buffer with zero realloc/mmap!
            REQUIRE(scratch.slab.data() == slab_ptr_1);
            REQUIRE(scratch.slab.capacity() == slab_cap_1);
            REQUIRE(fused.data == out_ptr_1);
            const cv::Scalar left_m = cv::mean(fused(cv::Rect(80, 180, 200, 200)));
            const cv::Scalar right_m = cv::mean(fused(cv::Rect(W / 2 + 80, 180, 200, 200)));
            REQUIRE(left_m[1] > 85.0);
            REQUIRE(right_m[1] < 225.0 && right_m[1] > 100.0);
            std::cout << "[test_camera_core] FuseMertensFastWithScratch warm 1280x720x3 latency = "
                      << warm_ms << " ms (slab=" << (slab_cap_1 / (1024U * 1024U)) << " MB)\n";
            scratch.Release();
            REQUIRE(scratch.slab.empty());

            // 58c. HDR_AEB releases all ZSL & AEB DMA-BUF owners cleanly before return
            struct MockAebSource final : public cam::ports::ICameraSource {
                std::vector<std::weak_ptr<int>> issued_owners;
                CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
                CamResult Close() override { return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return true; }
                bool SupportsStillStream() const override { return true; }
                CamResult CaptureAebBurst(const std::vector<float>& evs,
                                          std::vector<cam::domain::FrameBuffer>& out_frames,
                                          uint32_t) override {
                    out_frames.clear();
                    const uint8_t yvals[3] = {50, 180, 110};
                    for (size_t i = 0; i < evs.size(); ++i) {
                        cam::domain::FrameBuffer fb{};
                        fb.valid = true;
                        fb.camera_id = cam::domain::CameraId::WIDE;
                        fb.format = cam::domain::PixelFormat::NV12;
                        fb.width = 160;
                        fb.height = 90;
                        fb.stride = 160;
                        fb.uv_stride = 160;
                        fb.seq = i + 1;
                        fb.data.assign(160U * 90U * 3U / 2U, yvals[i % 3]);
                        std::memset(fb.data.data() + 160U * 90U, 128, 160U * 90U / 2U);
                        auto tok = std::make_shared<int>(static_cast<int>(i + 1));
                        issued_owners.push_back(tok);
                        fb.native_owner = tok;
                        out_frames.push_back(std::move(fb));
                    }
                    return CAM_RESULT_SUCCESS;
                }
            };

            const std::string tmp_hdr_dir = "/tmp/cam_test_item10_hdr_release";
            std::error_code ec;
            std::filesystem::remove_all(tmp_hdr_dir, ec);
            cam::application::PhotoCaptureService pcs_hdr(tmp_hdr_dir);
            REQUIRE(CAM_SUCCEEDED(pcs_hdr.Start()));
            auto mock_src = std::make_shared<MockAebSource>();
            auto zsl_sf = std::make_shared<cam::domain::SyncedDualFrame>();
            zsl_sf->wide.valid = true;
            zsl_sf->wide.camera_id = cam::domain::CameraId::WIDE;
            zsl_sf->wide.format = cam::domain::PixelFormat::NV12;
            zsl_sf->wide.width = 160;
            zsl_sf->wide.height = 90;
            zsl_sf->wide.stride = 160;
            zsl_sf->wide.uv_stride = 160;
            zsl_sf->wide.seq = 10;
            zsl_sf->wide.data.assign(160U * 90U * 3U / 2U, 120);
            std::memset(zsl_sf->wide.data.data() + 160U * 90U, 128, 160U * 90U / 2U);
            auto zsl_tok = std::make_shared<int>(99);
            std::weak_ptr<int> zsl_weak = zsl_tok;
            zsl_sf->wide.native_owner = zsl_tok;
            zsl_tok.reset();
            pcs_hdr.PushZslFrame(zsl_sf);
            zsl_sf.reset();

            cam::domain::PhotoCaptureStatus hst{};
            REQUIRE(CAM_SUCCEEDED(pcs_hdr.TriggerCapture(
                cam::domain::PhotoMode::HDR, false, cam::domain::SceneDecision::BACKLIGHT, {},
                mock_src, nullptr, true, hst, cam::domain::CameraId::WIDE, nullptr)));
            REQUIRE(hst.executed_mode == "HDR_AEB");
            REQUIRE(hst.aeb_frames_used == 3);
            REQUIRE(!hst.jpeg_path.empty() && std::filesystem::exists(hst.jpeg_path));
            REQUIRE(mock_src->issued_owners.size() == 3U);
            for (const auto& w : mock_src->issued_owners) {
                REQUIRE(w.expired());
            }
            pcs_hdr.ClearZsl();
            REQUIRE(zsl_weak.expired());
            REQUIRE(CAM_SUCCEEDED(pcs_hdr.Stop()));
            std::filesystem::remove_all(tmp_hdr_dir, ec);
        }

        // 59. Cold-start acquireFrame timeout & warmup ring prealloc + log-space S-curve zoom
        //     + zero-mmap-churn variable-size SAT scratch buffers
        {
            // 59a. LibArgusSource first-frame cold-start timeout (500ms) vs steady-state (200ms)
            //      and warmup ring pre-population policy (prevents post-warmup DUAL_SYNC mmap_lock stalls)
            REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAcquireTimeoutNs(0ULL) == 500000000ULL);
            REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAcquireTimeoutNs(1ULL) == 200000000ULL);
            REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAcquireTimeoutNs(100ULL) == 200000000ULL);
            REQUIRE(cam::adapters::outbound::LibArgusSource::ShouldPreallocateRingSlot(0U, 8U));
            REQUIRE(cam::adapters::outbound::LibArgusSource::ShouldPreallocateRingSlot(1U, 8U));
            REQUIRE(cam::adapters::outbound::LibArgusSource::ShouldPreallocateRingSlot(7U, 8U));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::ShouldPreallocateRingSlot(8U, 8U));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::ShouldPreallocateRingSlot(8U, 0U));

            // 59b. Logarithmic S-curve zoom interpolation: symmetric perceptual velocity across 8x->1x
            //      (eliminates linear 2.04x-area whip-snap at the 2.2x->1.0x tail!)
            const float z_start = cam::application::ZoomSatController::ComputeSmoothZoomRatio(8.0f, 1.0f, 0.0);
            const float z_mid = cam::application::ZoomSatController::ComputeSmoothZoomRatio(8.0f, 1.0f, 0.5);
            const float z_end = cam::application::ZoomSatController::ComputeSmoothZoomRatio(8.0f, 1.0f, 1.0);
            REQUIRE(std::fabs(z_start - 8.0f) < 1e-4f);
            REQUIRE(std::fabs(z_mid - std::sqrt(8.0f)) < 0.02f);  // Geometric midpoint ~2.828x (not linear 4.5x!)
            REQUIRE(std::fabs(z_end - 1.0f) < 1e-4f);
            const float z_t74 = cam::application::ZoomSatController::ComputeSmoothZoomRatio(8.0f, 1.0f, 0.74);
            const float z_t83 = cam::application::ZoomSatController::ComputeSmoothZoomRatio(8.0f, 1.0f, 0.83);
            const float z_t93 = cam::application::ZoomSatController::ComputeSmoothZoomRatio(8.0f, 1.0f, 0.93);
            REQUIRE((z_t74 / z_t83) < 1.25f);
            REQUIRE((z_t83 / z_t93) < 1.20f);

            // 59c. SAT 1280x720 NV12 variable-size zoom sweep reuses grow-only scratch buffers with
            //      zero shrink/re-mmap churn while active, and reclaims cleanly when idle at 1.0x
            cam::application::ZoomSatController sat_s3;
            sat_s3.SetSmoothDurationMs(0U);
            sat_s3.SetMaxZoom(8.0f);
            sat_s3.SetCooldownMs(2500U);

            const int W = 1280, H = 720;
            cam::domain::SyncedDualFrame sf{};
            sf.wide.valid = true;
            sf.wide.camera_id = cam::domain::CameraId::WIDE;
            sf.wide.format = cam::domain::PixelFormat::NV12;
            sf.wide.width = W;
            sf.wide.height = H;
            sf.wide.stride = W;
            sf.wide.uv_stride = W;
            sf.wide.seq = 1;
            sf.wide.data.assign(static_cast<size_t>(W) * H * 3U / 2U, 120U);
            std::memset(sf.wide.data.data() + static_cast<size_t>(W) * H, 128, static_cast<size_t>(W) * H / 2U);
            sf.tele = sf.wide;
            sf.tele.camera_id = cam::domain::CameraId::TELE;
            sf.tele.seq = 1;

            cv::Mat out_bgr(H, W, CV_8UC3);
            const float sweep[] = {1.50f, 1.75f, 2.05f, 2.30f, 2.65f, 3.20f, 4.00f, 1.00f};
            size_t cap_after_first = 0U;
            for (size_t i = 0; i < sizeof(sweep) / sizeof(sweep[0]); ++i) {
                sf.wide.seq = i + 1;
                sf.tele.seq = i + 1;
                REQUIRE(CAM_SUCCEEDED(sat_s3.SetZoomRatio(sweep[i])));
                REQUIRE(CAM_SUCCEEDED(sat_s3.RenderZoomFrame(sf, W, H, out_bgr)));
                REQUIRE(out_bgr.cols == W && out_bgr.rows == H);
                if (i == 0U) {
                    cap_after_first = sat_s3.GetScratchCapacityBytes();
                    REQUIRE(cap_after_first >= static_cast<size_t>(W) * H);
                }
            }
            // During active rapid drag back to 1.0x, scratch stays warm (zero munmap/re-mmap storm!)
            REQUIRE(sat_s3.GetScratchCapacityBytes() >= cap_after_first);
            // Once zoom cooldown completes (idle at 1.0x), scratch buffers are cleanly reclaimed to 0
            sat_s3.SetCooldownMs(0U);
            sf.wide.seq = 100;
            REQUIRE(CAM_SUCCEEDED(sat_s3.RenderZoomFrame(sf, W, H, out_bgr)));
            REQUIRE(sat_s3.GetScratchCapacityBytes() == 0U);
        }

        // 60. Read-only PROT_READ zero-copy NV12 DMA-BUF regression test:
        //     Simulates real NvBufSurfaceMap(..., NVBUF_MAP_READ) pages across 1.00x->1.50x
        //     smooth ramp, 1.50x->1.00x->1.50x active rapid drag, and FORCE_TELE 1.00x->1.50x.
        //     Ensures persistent scratch slabs NEVER alias read-only FrameBuffer Y/UV pointers
        //     (which previously triggered SIGSEGV in FastResizeU8Linear on frame #2 of load_3core!).
        {
            const int W = 1280, H = 720;
            const size_t y_bytes = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t uv_bytes = y_bytes / 2U;
            const size_t total_bytes = y_bytes + uv_bytes;
            const long ps = ::sysconf(_SC_PAGESIZE);
            const size_t pg = (ps > 0) ? static_cast<size_t>(ps) : 4096U;
            const size_t map_bytes = (total_bytes + pg - 1U) & ~(pg - 1U);

            auto make_ro_nv12_frame = [&](cam::domain::CameraId cid, uint8_t y_fill) {
                void* mem = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                REQUIRE(mem != MAP_FAILED);
                auto* bytes = static_cast<uint8_t*>(mem);
                std::memset(bytes, y_fill, y_bytes);
                std::memset(bytes + y_bytes, 128, uv_bytes);
                REQUIRE(::mprotect(mem, map_bytes, PROT_READ) == 0);
                auto owner = std::shared_ptr<void>(mem, [map_bytes](void* p) {
                    if (p && p != MAP_FAILED) {
                        (void)::munmap(p, map_bytes);
                    }
                });
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cid;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W;
                fb.height = H;
                fb.stride = W;
                fb.uv_stride = W;
                fb.ext_y_ptr = bytes;
                fb.ext_uv_ptr = bytes + y_bytes;
                fb.native_owner = std::move(owner);
                return fb;
            };

            cam::domain::SyncedDualFrame ro_sf{};
            ro_sf.wide = make_ro_nv12_frame(cam::domain::CameraId::WIDE, 110U);
            ro_sf.tele = make_ro_nv12_frame(cam::domain::CameraId::TELE, 140U);
            ro_sf.wide.seq = 1;
            ro_sf.tele.seq = 1;

            cam::application::ZoomSatController sat_ro;
            sat_ro.SetMaxZoom(8.0f);
            sat_ro.SetCooldownMs(2500U);
            sat_ro.SetSmoothDurationMs(180U);
            sat_ro.SetShadowToeParams(false, 0.0f, 0.0f);

            cv::Mat out_bgr(H, W, CV_8UC3);

            // 60a. Exact load_3core S3 trigger: SetZoomRatio(1.0 -> 1.5, smooth=180ms) so
            //      frame #1 renders at cw==1280,ch==720 while IsZoomActivelyChanging()==true,
            //      followed immediately by frame #2+ at z > 1.05x!
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.50f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));
            sat_ro.SetSmoothDurationMs(0U);
            ro_sf.wide.seq = 2;
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.06f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));
            ro_sf.wide.seq = 3;
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.50f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));
            const size_t cap_zoomed = sat_ro.GetScratchCapacityBytes();
            REQUIRE(cap_zoomed >= total_bytes);

            // 60b. Active rapid drag 1.50x -> 1.00x -> 1.50x must keep scratch warm (no munmap
            //      and no PROT_READ aliasing!)
            ro_sf.wide.seq = 4;
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.00f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));
            REQUIRE(sat_ro.GetScratchCapacityBytes() >= cap_zoomed);
            ro_sf.wide.seq = 5;
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.50f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));

            // 60c. Pure Tele (FORCE_TELE) 1.00x -> 1.50x with LSC OFF on PROT_READ Tele buffer
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetMainCameraSource(cam::domain::MainCameraSource::FORCE_TELE)));
            ro_sf.tele.seq = 2;
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.00f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));
            ro_sf.tele.seq = 3;
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.50f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));

            // 60d. Cross-fade (!al.valid) on PROT_READ Wide & Tele followed by Pure Wide idle reclaim
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetMainCameraSource(cam::domain::MainCameraSource::AUTO_SAT)));
            ro_sf.wide.seq = 6;
            ro_sf.tele.seq = 4;
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(2.65f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));
            ro_sf.wide.seq = 7;
            sat_ro.SetCooldownMs(0U);
            REQUIRE(CAM_SUCCEEDED(sat_ro.SetZoomRatio(1.00f)));
            REQUIRE(CAM_SUCCEEDED(sat_ro.RenderZoomFrame(ro_sf, W, H, out_bgr)));
            REQUIRE(sat_ro.GetScratchCapacityBytes() == 0U);
        }

        // 61. Item 10 Final 5-core QA Fixes:
        //     61a: Mid-warmup wedge (rx_frames=2 then STATUS_TIMEOUT) auto-reopens CaptureSession & converges
        //     61b: Permanently mid-warmup-wedged TELE (rx_frames=2) treated as unhealthy/wedged by SetPowerMode
        //     61c: S3 5-core sub-period->mild->sub-period transient SOF ramp (-13.68/-18.04/-14.74ms) -> 0 drops,
        //          while 3x sub-period and sub-period + 2x mild still evict stale frames
        {
            // 61a & 61b helper: delivers `frames_before_wedge` frames on failing opens, then CAM_RESULT_E_TIMEOUT
            class MidWarmupWedgeSource final : public cam::ports::ICameraSource {
            public:
                MidWarmupWedgeSource(cam::domain::CameraId cid, int wedge_opens, uint64_t frames_before_wedge)
                    : cid_(cid), wedge_opens_(wedge_opens), frames_before_wedge_(frames_before_wedge) {}
                bool SupportsZeroCopy() const override { return true; }
                CamResult Open(const cam::domain::CameraProfile& p) override {
                    prof_ = p;
                    open_calls_.fetch_add(1, std::memory_order_relaxed);
                    attempt_frames_.store(0ULL, std::memory_order_relaxed);
                    open_.store(true, std::memory_order_relaxed);
                    return CAM_RESULT_SUCCESS;
                }
                CamResult Close() override {
                    open_.store(false, std::memory_order_relaxed);
                    return CAM_RESULT_SUCCESS;
                }
                bool IsOpen() const override { return open_.load(std::memory_order_relaxed); }
                cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }
                CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                    if (!open_.load(std::memory_order_relaxed)) return CAM_RESULT_E_NOT_READY;
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    const int cur_open = open_calls_.load(std::memory_order_relaxed);
                    const bool is_wedged_open = (wedge_opens_ < 0) || (cur_open <= wedge_opens_);
                    if (is_wedged_open &&
                        attempt_frames_.load(std::memory_order_relaxed) >= frames_before_wedge_) {
                        return CAM_RESULT_E_TIMEOUT;
                    }
                    attempt_frames_.fetch_add(1ULL, std::memory_order_relaxed);
                    const auto now_us = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
                    out.valid = true;
                    out.camera_id = cid_;
                    out.format = cam::domain::PixelFormat::NV12;
                    out.width = 64;
                    out.height = 36;
                    out.stride = 64;
                    out.uv_stride = 64;
                    out.seq = ++seq_;
                    out.sof_ts_us = now_us;
                    out.eof_ts_us = now_us + 200ULL;
                    out.meta.exposure_ns = 16170000ULL;
                    out.meta.analog_gain = 10.62f;
                    out.meta.frame_duration_ns = 16666667ULL;
                    out.data.assign(64U * 36U * 3U / 2U, 128U);
                    return CAM_RESULT_SUCCESS;
                }
                std::atomic<int> open_calls_{0};
            private:
                cam::domain::CameraId cid_;
                int wedge_opens_{0};
                uint64_t frames_before_wedge_{0};
                cam::domain::CameraProfile prof_{};
                std::atomic<bool> open_{false};
                std::atomic<uint64_t> attempt_frames_{0};
                uint64_t seq_{0};
            };

            cam::domain::CameraProfile wp61{cam::domain::CameraId::WIDE, 0, 64, 36, 60, "WIDE"};
            cam::domain::CameraProfile tp61{cam::domain::CameraId::TELE, 1, 64, 36, 60, "TELE"};

            // 61a. Open #1 delivers rx_frames=2 then wedges (STATUS_TIMEOUT); Open #2 converges cleanly!
            {
                auto w_ok = std::make_shared<MidWarmupWedgeSource>(cam::domain::CameraId::WIDE, 0, 0);
                auto t_wedge = std::make_shared<MidWarmupWedgeSource>(cam::domain::CameraId::TELE, 1, 2);
                cam::kmd_sync::FrameSyncEngine eng(w_ok, t_wedge);
                eng.SetWarmupTimeoutMs(120U);
                REQUIRE(CAM_SUCCEEDED(eng.Configure(wp61, tp61)));
                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
                REQUIRE(CAM_SUCCEEDED(eng.Start()));
                std::shared_ptr<cam::domain::SyncedDualFrame> f0;
                REQUIRE(CAM_SUCCEEDED(eng.PopReadySyncedFrame(250, f0)));
                REQUIRE(f0 && f0->wide.valid);

                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                REQUIRE(t_wedge->open_calls_.load() == 2);

                bool got_paired = false;
                for (int i = 0; i < 20; ++i) {
                    std::shared_ptr<cam::domain::SyncedDualFrame> fp;
                    if (CAM_SUCCEEDED(eng.PopReadySyncedFrame(80, fp)) && fp &&
                        fp->wide.valid && fp->tele.valid && !fp->degraded) {
                        got_paired = true;
                        break;
                    }
                }
                REQUIRE(got_paired);
                REQUIRE(CAM_SUCCEEDED(eng.Stop()));
            }

            // 61b. Permanently mid-warmup-wedged TELE (rx_frames=2 on every open) MUST be treated as
            //      unhealthy on SINGLE_TELE (refuse to kill healthy WIDE!) and wedged on retry DUAL_SYNC!
            {
                auto w_ok = std::make_shared<MidWarmupWedgeSource>(cam::domain::CameraId::WIDE, 0, 0);
                auto t_dead = std::make_shared<MidWarmupWedgeSource>(cam::domain::CameraId::TELE, -1, 2);
                cam::kmd_sync::FrameSyncEngine eng(w_ok, t_dead);
                eng.SetWarmupTimeoutMs(70U);
                REQUIRE(CAM_SUCCEEDED(eng.Configure(wp61, tp61)));
                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
                REQUIRE(CAM_SUCCEEDED(eng.Start()));
                std::shared_ptr<cam::domain::SyncedDualFrame> f0;
                REQUIRE(CAM_SUCCEEDED(eng.PopReadySyncedFrame(250, f0)));
                REQUIRE(f0 && f0->wide.valid);

                REQUIRE(CAM_SUCCEEDED(eng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                REQUIRE(t_dead->open_calls_.load() == 2);

                // Requesting SINGLE_TELE while TELE is mid-warmup-wedged (rx_frames=2, !warmed)
                // must force a fresh reopen attempt AND still refuse to power off healthy WIDE!
                CamResult st_res = eng.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_TELE);
                REQUIRE(CAM_IS_DEGRADED(st_res));
                REQUIRE(t_dead->open_calls_.load() >= 3);
                REQUIRE(eng.GetPowerMode() == cam::domain::SensorPowerMode::SINGLE_WIDE);
                REQUIRE(w_ok->IsOpen());
                REQUIRE(CAM_SUCCEEDED(eng.Stop()));
            }

            // 61c. Exact load_5core S3 transient SOF ramp (-3.55 -> -13.68 -> -18.04 -> -14.74 -> -3.47ms)
            //      MUST yield 0 TELE drops and preserve clean lock, while 3x sub-period & sub+2x mild evict!
            {
                class SilentSyncSource61 final : public cam::ports::ICameraSource {
                public:
                    CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
                    CamResult ReadFrame(cam::domain::FrameBuffer&) override {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        return CAM_RESULT_E_TIMEOUT;
                    }
                    CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
                    bool IsOpen() const override { return open_; }
                private:
                    std::atomic<bool> open_{false};
                };

                auto make_fb61 = [](cam::domain::CameraId id, uint64_t seq, uint64_t sof_us) {
                    auto fb = std::make_shared<cam::domain::FrameBuffer>();
                    fb->valid = true;
                    fb->camera_id = id;
                    fb->seq = seq;
                    fb->sof_ts_us = sof_us;
                    fb->eof_ts_us = sof_us + 2000ULL;
                    fb->meta.frame_duration_ns = 16666667ULL;
                    return fb;
                };

                const uint64_t P = 16667ULL;
                // (i) Exact S3 excursion: -3.55ms -> -13.68ms -> -18.04ms -> -14.74ms -> -3.47ms -> 0 drops!
                {
                    auto ws = std::make_shared<SilentSyncSource61>();
                    auto ts = std::make_shared<SilentSyncSource61>();
                    cam::kmd_sync::FrameSyncEngine jeng(ws, ts);
                    REQUIRE(CAM_SUCCEEDED(jeng.Configure(wp61, tp61)));
                    REQUIRE(CAM_SUCCEEDED(jeng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                    REQUIRE(CAM_SUCCEEDED(jeng.Start()));
                    const uint64_t base = 80000000ULL;
                    const int64_t deltas[5] = {-3550LL, -13680LL, -18040LL, -14740LL, -3470LL};
                    for (int i = 0; i < 5; ++i) {
                        const uint64_t w_sof = base + static_cast<uint64_t>(i) * P;
                        const uint64_t t_sof = static_cast<uint64_t>(static_cast<int64_t>(w_sof) + deltas[i]);
                        jeng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, static_cast<uint64_t>(i + 1), t_sof));
                        jeng.OnSensorFrame(true, make_fb61(cam::domain::CameraId::WIDE, static_cast<uint64_t>(i + 1), w_sof));
                        std::shared_ptr<cam::domain::SyncedDualFrame> sf;
                        REQUIRE(CAM_SUCCEEDED(jeng.PopReadySyncedFrame(100, sf)));
                        REQUIRE(sf && !sf->degraded);
                    }
                    const auto st = jeng.GetStats();
                    REQUIRE(CAM_SUCCEEDED(jeng.Stop()));
                    REQUIRE(st.matched_pairs == 5U);
                    REQUIRE(st.wide_queue_drops == 0U);
                    REQUIRE(st.tele_queue_drops == 0U);
                    REQUIRE(st.last_phase_delta_us == -3470LL);
                }

                // (ii) Boundary guards: 3x consecutive sub-period (-14.0ms) MUST evict on 3rd frame,
                //      and sub-period (-13.68ms) + 2x mild (-18.04ms) MUST evict on 2nd mild frame!
                {
                    auto ws = std::make_shared<SilentSyncSource61>();
                    auto ts = std::make_shared<SilentSyncSource61>();
                    cam::kmd_sync::FrameSyncEngine beng(ws, ts);
                    REQUIRE(CAM_SUCCEEDED(beng.Configure(wp61, tp61)));
                    REQUIRE(CAM_SUCCEEDED(beng.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
                    REQUIRE(CAM_SUCCEEDED(beng.Start()));
                    const uint64_t base = 90000000ULL;
                    // Anchor at -3.55ms
                    beng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, 1, base - 3550ULL));
                    beng.OnSensorFrame(true, make_fb61(cam::domain::CameraId::WIDE, 1, base));
                    std::shared_ptr<cam::domain::SyncedDualFrame> sf;
                    REQUIRE(CAM_SUCCEEDED(beng.PopReadySyncedFrame(100, sf)));
                    // 3 consecutive sub-period frames (-14.0ms): 1st & 2nd absorbed, 3rd MUST evict TELE #4!
                    for (int i = 1; i <= 2; ++i) {
                        const uint64_t w_sof = base + static_cast<uint64_t>(i) * P;
                        beng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, static_cast<uint64_t>(i + 1), w_sof - 14000ULL));
                        beng.OnSensorFrame(true, make_fb61(cam::domain::CameraId::WIDE, static_cast<uint64_t>(i + 1), w_sof));
                        REQUIRE(CAM_SUCCEEDED(beng.PopReadySyncedFrame(100, sf)));
                    }
                    REQUIRE(beng.GetStats().tele_queue_drops == 0U);
                    beng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, 4, base + 3 * P - 14000ULL));
                    beng.OnSensorFrame(true, make_fb61(cam::domain::CameraId::WIDE, 4, base + 3 * P));
                    REQUIRE(beng.GetStats().tele_queue_drops == 1U);
                    // Re-lock WIDE #4 with TELE #5 at +2.67ms
                    beng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, 5, base + 3 * P + 2670ULL));
                    REQUIRE(CAM_SUCCEEDED(beng.PopReadySyncedFrame(100, sf)));
                    // Now test sub-period (-13.68ms) + 2x mild (-18.04ms): 2nd mild MUST evict TELE #8!
                    beng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, 6, base + 4 * P - 13680ULL));
                    beng.OnSensorFrame(true, make_fb61(cam::domain::CameraId::WIDE, 5, base + 4 * P));
                    REQUIRE(CAM_SUCCEEDED(beng.PopReadySyncedFrame(100, sf)));
                    beng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, 7, base + 5 * P - 18040ULL));
                    beng.OnSensorFrame(true, make_fb61(cam::domain::CameraId::WIDE, 6, base + 5 * P));
                    REQUIRE(CAM_SUCCEEDED(beng.PopReadySyncedFrame(100, sf)));
                    REQUIRE(beng.GetStats().tele_queue_drops == 1U);
                    beng.OnSensorFrame(false, make_fb61(cam::domain::CameraId::TELE, 8, base + 6 * P - 18040ULL));
                    beng.OnSensorFrame(true, make_fb61(cam::domain::CameraId::WIDE, 7, base + 6 * P));
                    REQUIRE(beng.GetStats().tele_queue_drops == 2U);
                    REQUIRE(CAM_SUCCEEDED(beng.Stop()));
                }
            }
        }
    }

    // 62. Item 13: 2.80x Stationary Stability (OnlineSpatialAligner LOCKED deadband,
    //     FUSION <-> PURE_TELE hysteresis, radial endpoint taper, & tele_tone_gain_ continuity)
    {
        // 62a. OnlineSpatialAligner LOCKED stationary deadband & 2-frame drift confirmation
        {
            const int W = 1280, H = 720;
            cv::Mat wy(H, W, CV_8UC1, cv::Scalar(48));
            uint32_t seed = 20261225U;
            auto rng = [&]() -> uint32_t {
                seed = seed * 1664525U + 1013904223U;
                return seed;
            };
            for (int i = 0; i < 120; ++i) {
                const int x = 220 + static_cast<int>(rng() % (W - 440));
                const int y = 110 + static_cast<int>(rng() % (H - 220));
                const int rw = 16 + static_cast<int>(rng() % 44);
                const int rh = 14 + static_cast<int>(rng() % 36);
                const int lum = 110 + static_cast<int>(rng() % 130);
                if (i % 3 == 0) {
                    cv::rectangle(wy, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(lum), -1);
                    cv::line(wy, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(24), 2);
                } else if (i % 3 == 1) {
                    cv::circle(wy, cv::Point(x, y), 8 + (rw % 18), cv::Scalar(lum), -1);
                    cv::rectangle(wy, cv::Point(x - 5, y - 5), cv::Point(x + 9, y + 4), cv::Scalar(32), -1);
                } else {
                    char txt[8];
                    std::snprintf(txt, sizeof(txt), "S%02d", i);
                    cv::putText(wy, txt, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                                0.55 + (rw % 4) * 0.12, cv::Scalar(lum), 2);
                }
            }
            cv::Mat uv_mid(H / 2, W, CV_8UC1, cv::Scalar(128));
            auto make_tele_fb = [&](float scale, float rot_deg, float shift_x, float shift_y, uint64_t seq) {
                cv::Mat M = cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), -rot_deg, scale);
                M.at<double>(0, 2) += shift_x;
                M.at<double>(1, 2) += shift_y;
                cv::Mat ty;
                cv::warpAffine(wy, ty, M, cv::Size(W, H), cv::INTER_LINEAR);
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cam::domain::CameraId::TELE;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W;
                fb.height = H;
                fb.stride = W;
                fb.uv_stride = W;
                fb.seq = seq;
                fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U);
                std::memcpy(fb.data.data(), ty.data, static_cast<size_t>(W) * H);
                std::memcpy(fb.data.data() + static_cast<size_t>(W) * H, uv_mid.data,
                            static_cast<size_t>(W) * (H / 2));
                return fb;
            };
            cam::domain::FrameBuffer wide_fb{};
            wide_fb.valid = true;
            wide_fb.camera_id = cam::domain::CameraId::WIDE;
            wide_fb.format = cam::domain::PixelFormat::NV12;
            wide_fb.width = W;
            wide_fb.height = H;
            wide_fb.stride = W;
            wide_fb.uv_stride = W;
            wide_fb.seq = 1;
            wide_fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U);
            std::memcpy(wide_fb.data.data(), wy.data, static_cast<size_t>(W) * H);
            std::memcpy(wide_fb.data.data() + static_cast<size_t>(W) * H, uv_mid.data,
                        static_cast<size_t>(W) * (H / 2));

            cam::application::OnlineSpatialAligner al_db;
            al_db.SetExpectedScale(2.41f);
            auto tele_base = make_tele_fb(2.41f, -0.40f, 74.0f, -33.0f, 1);
            REQUIRE(CAM_SUCCEEDED(al_db.Update(wide_fb, tele_base, true)));
            const auto base_st = al_db.GetAlignment();
            REQUIRE(base_st.valid && base_st.locked);
            REQUIRE(std::fabs(base_st.scale - 2.41f) < 0.08f);

            // Micro-jitter inside LOCKED deadband (<=6px, <=2.0% scale, <=0.75deg) MUST hold bit-exact
            const float jit_s[4] = {2.418f, 2.405f, 2.415f, 2.407f};
            const float jit_r[4] = {-0.25f, -0.55f, -0.30f, -0.50f};
            const float jit_x[4] = {75.5f, 72.8f, 75.0f, 73.1f};
            const float jit_y[4] = {-32.0f, -34.2f, -32.4f, -33.8f};
            for (int i = 0; i < 4; ++i) {
                auto tele_j = make_tele_fb(jit_s[i], jit_r[i], jit_x[i], jit_y[i], static_cast<uint64_t>(2 + i));
                REQUIRE(CAM_SUCCEEDED(al_db.Update(wide_fb, tele_j, true)));
                const auto cur = al_db.GetAlignment();
                REQUIRE(cur.scale == base_st.scale);
                REQUIRE(cur.dx == base_st.dx);
                REQUIRE(cur.dy == base_st.dy);
                REQUIRE(cur.rot_deg == base_st.rot_deg);
                for (int k = 0; k < 6; ++k) {
                    REQUIRE(cur.affine_w2t[k] == base_st.affine_w2t[k]);
                }
                REQUIRE(cur.recal_count == 0U);
            }

            // Single-frame moderate outlier (+14px) followed by stationary frame MUST be rejected
            auto tele_out = make_tele_fb(2.41f, -0.40f, 88.0f, -33.0f, 10);
            REQUIRE(CAM_SUCCEEDED(al_db.Update(wide_fb, tele_out, true)));
            REQUIRE(al_db.GetAlignment().dx == base_st.dx);
            REQUIRE(CAM_SUCCEEDED(al_db.Update(wide_fb, tele_base, true)));
            REQUIRE(al_db.GetAlignment().dx == base_st.dx);

            // Persistent moderate drift (+14px across 2 consistent frames) MUST track via EMA
            REQUIRE(CAM_SUCCEEDED(al_db.Update(wide_fb, tele_out, true)));
            REQUIRE(al_db.GetAlignment().dx == base_st.dx);  // Frame 1 confirms pending
            REQUIRE(CAM_SUCCEEDED(al_db.Update(wide_fb, tele_out, true)));
            const auto drifted = al_db.GetAlignment();
            REQUIRE(drifted.dx > base_st.dx + 1.5f);
            REQUIRE(drifted.recal_count == 0U);
            REQUIRE(drifted.locked);
        }

        // 62b & 62c. FUSION <-> PURE_TELE hysteresis, corner taper, & tele_tone_gain_ boundary continuity
        {
            auto make_flat_nv12 = [](cam::domain::CameraId cid, int W, int H, uint8_t y_val, uint64_t seq) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cid;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = W;
                fb.height = H;
                fb.stride = W;
                fb.uv_stride = W;
                fb.seq = seq;
                fb.data.resize(static_cast<size_t>(W) * H * 3U / 2U, 128U);
                std::memset(fb.data.data(), y_val, static_cast<size_t>(W) * H);
                return fb;
            };
            auto mean_bgr_y = [](const cv::Mat& bgr) -> double {
                const cv::Scalar m = cv::mean(bgr);
                return 0.114 * m[0] + 0.587 * m[1] + 0.299 * m[2];
            };

            // Verify corner radial feather tapers cleanly to 100% Tele as global_alpha -> 1.0
            {
                cv::Mat w_c(180, 320, CV_8UC3, cv::Scalar(200, 200, 200));
                cv::Mat t_c(180, 320, CV_8UC3, cv::Scalar(100, 100, 100));
                cv::Mat out_c;
                REQUIRE(CAM_SUCCEEDED(cam::application::ZoomSatController::BlendTransitionAntiGhost(
                    w_c, t_c, cv::Mat(), 0.995f, out_c)));
                const cv::Vec3b corner = out_c.at<cv::Vec3b>(2, 2);
                REQUIRE(std::abs(static_cast<int>(corner[0]) - 100) <= 3);
            }

            // Test BOTH high-res 1280x720 YUV path AND 640x360 BGR path for hysteresis + tone continuity
            const int test_dims[2][2] = {{1280, 720}, {640, 360}};
            for (int di = 0; di < 2; ++di) {
                const int out_w = test_dims[di][0];
                const int out_h = test_dims[di][1];

                cam::application::ZoomSatController sat;
                sat.SetSmoothDurationMs(0U);
                sat.SetDefaultOpticalScale(2.41f);  // h_start=2.4582, h_end=2.8082 (repro 2.80x boundary!)
                sat.SetZoomTnrEnabled(false);
                sat.SetShadowToeParams(false, 0.0f, 0.0f);

                cam::domain::SyncedDualFrame df{};
                // Wide Y=135 vs Tele Y=112 (~1.20x gap, reproducing the ~1.16x flash trigger!)
                df.wide = make_flat_nv12(cam::domain::CameraId::WIDE, 1280, 720, 135, 1);
                df.tele = make_flat_nv12(cam::domain::CameraId::TELE, 1280, 720, 112, 1);

                cv::Mat frame_out;
                // 1) Approach right below h_end (z=2.805 -> lin_a=0.991): MUST stay in FUSION (no early snap!)
                REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(2.805f)));
                REQUIRE(CAM_SUCCEEDED(sat.RenderZoomFrame(df, out_w, out_h, frame_out)));
                REQUIRE(!sat.IsPureTeleLatched());
                REQUIRE(sat.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC).blend_alpha < 0.999f);
                const double y_fusion_pre = mean_bgr_y(frame_out);

                // Near alpha->1.0, recorded tele_tone_gain_ MUST track rendered gt (~1.0), NOT raw Wide/Tele (~1.20)!
                float tg[3]{1.0f, 1.0f, 1.0f};
                float pg = 1.0f;
                sat.GetToneMatchState(tg, pg);
                for (int c = 0; c < 3; ++c) {
                    REQUIRE(std::fabs(tg[c] - 1.0f) < 0.03f);
                }

                // 2) Cross above h_end (z=2.820 -> lin_a>=1.00): enters PURE_TELE with ZERO brightness flash!
                ++df.wide.seq;
                ++df.tele.seq;
                REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(2.820f)));
                REQUIRE(CAM_SUCCEEDED(sat.RenderZoomFrame(df, out_w, out_h, frame_out)));
                REQUIRE(sat.IsPureTeleLatched());
                REQUIRE(sat.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC).blend_alpha >= 0.999f);
                const double y_pure_tele = mean_bgr_y(frame_out);
                REQUIRE(std::fabs(y_pure_tele - y_fusion_pre) <= 3.0);

                // 3) Step back to 2.800x & 2.785x (lin_a=0.977, 0.934 > 0.90): MUST remain latched in PURE_TELE!
                for (float z_hold : {2.800f, 2.785f}) {
                    ++df.wide.seq;
                    ++df.tele.seq;
                    REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(z_hold)));
                    REQUIRE(CAM_SUCCEEDED(sat.RenderZoomFrame(df, out_w, out_h, frame_out)));
                    REQUIRE(sat.IsPureTeleLatched());
                    REQUIRE(sat.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC).blend_alpha >= 0.999f);
                    REQUIRE(std::fabs(mean_bgr_y(frame_out) - y_pure_tele) <= 2.0);
                }

                // 4) Drop below exit threshold (z=2.760 -> lin_a=0.862 <= 0.90): exits to FUSION smoothly!
                ++df.wide.seq;
                ++df.tele.seq;
                REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(2.760f)));
                REQUIRE(CAM_SUCCEEDED(sat.RenderZoomFrame(df, out_w, out_h, frame_out)));
                REQUIRE(!sat.IsPureTeleLatched());
                REQUIRE(sat.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC).blend_alpha < 0.999f);
                const double y_fusion_return = mean_bgr_y(frame_out);
                REQUIRE(std::fabs(y_fusion_return - y_pure_tele) <= 3.5);

                // 5) Step back up to 2.800x (lin_a=0.977 < 1.00): MUST stay in FUSION (hysteresis anti-ping-pong!)
                ++df.wide.seq;
                ++df.tele.seq;
                REQUIRE(CAM_SUCCEEDED(sat.SetZoomRatio(2.800f)));
                REQUIRE(CAM_SUCCEEDED(sat.RenderZoomFrame(df, out_w, out_h, frame_out)));
                REQUIRE(!sat.IsPureTeleLatched());
                REQUIRE(std::fabs(mean_bgr_y(frame_out) - y_pure_tele) <= 3.0);
            }
        }
    }

    // 45. Item 15: Graded Trace Masks, Silent DRQ Alarm Fix, Multi-Stage Seq1/Seq2,
    //     Cross-Frame Stateful Guard, NodeFactory/PipelineTopology & Heavy-Node Split
    {
        // 45a. Graded Trace Mask hierarchy & TxtConfigProvider 20-bit parsing
        REQUIRE(std::string(TraceGroupName(TRACE_MASK_DRQ_DETAIL)) == "DRQ_DETAIL");
        REQUIRE(std::string(TraceGroupName(TRACE_MASK_3A_DETAIL)) == "3A_DETAIL");
        REQUIRE(std::string(TraceGroupName(TRACE_MASK_SAT_DETAIL)) == "SAT_DETAIL");
        REQUIRE(std::string(TraceGroupName(TRACE_MASK_SCENE_DETAIL)) == "SCENE_DETAIL");
        REQUIRE((TRACE_MASK_SKELETON & TRACE_MASK_DRQ) != 0U);
        REQUIRE((TRACE_MASK_SKELETON & TRACE_MASK_DETAIL_ALL) == 0U);
        REQUIRE((TRACE_MASK_ALL & TRACE_MASK_DETAIL_ALL) == TRACE_MASK_DETAIL_ALL);

        cam::domain::OverrideSettings cfg15{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "traceMask=0xF01D4;umdLogMask=0xDD91D;", cfg15)));
        REQUIRE(cfg15.trace_mask == (TRACE_MASK_SKELETON | TRACE_MASK_DRQ_DETAIL |
                                     TRACE_MASK_3A_DETAIL | TRACE_MASK_SAT_DETAIL |
                                     TRACE_MASK_SCENE_DETAIL));
        REQUIRE(cfg15.umd_log_mask == UMD_LOG_DEFAULT);

        // 45b. Silent DRQ >8ms slow-node & >15ms [STALL] alarm fix when UMD_LOG_DRQ is OFF
        const std::string tmp_log_dir = "/tmp/cam_test_item15_logs";
        std::error_code ec;
        std::filesystem::remove_all(tmp_log_dir, ec);
        auto& lm = cam::LogManager::Instance();
        const uint32_t prev_umd_mask = lm.GetUmdMask();
        const uint32_t prev_trace_mask = lm.GetTraceMask();
        REQUIRE(CAM_SUCCEEDED(lm.InitFileLogging(tmp_log_dir, false)));
        lm.SetUmdMask(UMD_LOG_DEFAULT);  // UMD_LOG_DRQ (0x2000) is OFF!
        REQUIRE(!lm.IsUmdEnabled(UMD_LOG_DRQ));
        const std::string log_path = lm.GetUmdLogPath();

        {
            cam::core::DeferredRequestQueue drq_alarm("Item15_AlarmDRQ", 2, 1);
            REQUIRE(CAM_SUCCEEDED(drq_alarm.Start()));

            // Slow non-detached node (>8ms exec) MUST emit mask-independent WARN!
            auto f_slow_done = std::make_shared<cam::core::CamFence>(501, "SlowNode_Done");
            cam::core::DrqWorkItem slow_it{};
            slow_it.request_id = 501;
            slow_it.node_name = "SlowSeqNode";
            slow_it.signal_fence = f_slow_done;
            slow_it.work_fn = []() -> CamResult {
                std::this_thread::sleep_for(std::chrono::milliseconds(11));
                return CAM_RESULT_SUCCESS;
            };
            REQUIRE(CAM_SUCCEEDED(drq_alarm.Submit(std::move(slow_it))));
            REQUIRE(CAM_SUCCEEDED(f_slow_done->Wait(500)));

            // Stalled node (>15ms wait) MUST emit mask-independent [STALL] WARN!
            auto f_missing = std::make_shared<cam::core::CamFence>(502, "MissingBarrier_Fence");
            auto f_stall_done = std::make_shared<cam::core::CamFence>(502, "Stall_Done");
            cam::core::DrqWorkItem stall_it{};
            stall_it.request_id = 502;
            stall_it.node_name = "StalledSeqNode";
            stall_it.wait_fences = {f_missing};
            stall_it.signal_fence = f_stall_done;
            stall_it.work_fn = []() -> CamResult { return CAM_RESULT_SUCCESS; };
            REQUIRE(CAM_SUCCEEDED(drq_alarm.Submit(std::move(stall_it))));
            std::this_thread::sleep_for(std::chrono::milliseconds(18));
            const auto stalls = drq_alarm.DumpPendingStalls(15000ULL, true);
            REQUIRE(stalls.size() == 1U);
            (void)f_missing->Signal(CAM_RESULT_SUCCESS);
            REQUIRE(CAM_SUCCEEDED(f_stall_done->Wait(500)));
            REQUIRE(CAM_SUCCEEDED(drq_alarm.Stop()));
        }

        lm.CloseFiles();
        {
            std::ifstream ifs(log_path);
            REQUIRE(ifs.good());
            std::string content((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
            REQUIRE(content.find("[WARN]") != std::string::npos);
            REQUIRE(content.find("[SLOW_NODE]") != std::string::npos);
            REQUIRE(content.find("req_id=#501") != std::string::npos);
            REQUIRE(content.find("node=SlowSeqNode::Seq1") != std::string::npos);
            REQUIRE(content.find("sched_delay_us=") != std::string::npos);
            REQUIRE(content.find("exec_us=") != std::string::npos);
            REQUIRE(content.find("[STALL]") != std::string::npos);
            REQUIRE(content.find("req_id=#502") != std::string::npos);
            REQUIRE(content.find("node=StalledSeqNode::Seq1") != std::string::npos);
            REQUIRE(content.find("blocker=MissingBarrier_Fence") != std::string::npos);
        }

        // 45c. Multi-Stage Seq1 release + Seq2 lower-priority re-enqueue (1-worker preemption proof)
        {
            cam::core::DeferredRequestQueue drq_seq("Item15_SeqPrioDRQ", 1, 1);
            REQUIRE(CAM_SUCCEEDED(drq_seq.Start()));
            std::vector<std::string> order;
            std::mutex ord_mtx;

            auto f_root = std::make_shared<cam::core::CamFence>(601, "SyncFrame_Fence");
            auto f_s1 = std::make_shared<cam::core::CamFence>(601, "Producer::Seq1");
            auto f_s2 = std::make_shared<cam::core::CamFence>(601, "Producer::Seq2");
            auto f_cons = std::make_shared<cam::core::CamFence>(601, "CriticalConsumer::Seq1");

            cam::core::DrqWorkItem cons{};
            cons.request_id = 601;
            cons.node_name = "CriticalConsumer";
            cons.priority = cam::core::NodePriority::CRITICAL;
            cons.wait_fences = {f_s1};
            cons.signal_fence = f_cons;
            cons.work_fn = [&]() -> CamResult {
                std::lock_guard<std::mutex> l(ord_mtx);
                order.push_back("CriticalConsumer");
                return CAM_RESULT_SUCCESS;
            };

            cam::core::DrqWorkItem prod{};
            prod.request_id = 601;
            prod.node_name = "Producer";
            prod.wait_fences = {f_root};
            cam::core::DrqStage st1{};
            st1.seq_name = "Seq1";
            st1.priority = cam::core::NodePriority::CRITICAL;
            st1.signal_fence = f_s1;
            st1.work_fn = [&]() -> CamResult {
                std::lock_guard<std::mutex> l(ord_mtx);
                order.push_back("Producer::Seq1");
                return CAM_RESULT_SUCCESS;
            };
            cam::core::DrqStage st2{};
            st2.seq_name = "Seq2";
            st2.priority = cam::core::NodePriority::NORMAL;  // Lower tier than CRITICAL!
            st2.signal_fence = f_s2;
            st2.work_fn = [&]() -> CamResult {
                std::lock_guard<std::mutex> l(ord_mtx);
                order.push_back("Producer::Seq2");
                return CAM_RESULT_SUCCESS;
            };
            prod.stages = {st1, st2};

            REQUIRE(CAM_SUCCEEDED(drq_seq.Submit(std::move(cons))));
            REQUIRE(CAM_SUCCEEDED(drq_seq.Submit(std::move(prod))));
            REQUIRE(CAM_SUCCEEDED(f_root->Signal(CAM_RESULT_SUCCESS)));
            REQUIRE(CAM_SUCCEEDED(f_cons->Wait(500)));
            REQUIRE(CAM_SUCCEEDED(f_s2->Wait(500)));
            REQUIRE(order.size() == 3U);
            REQUIRE(order[0] == "Producer::Seq1");
            // Because Seq1 signals f_s1 before Seq2 re-enqueues at NORMAL, CRITICAL consumer runs BEFORE Seq2!
            REQUIRE(order[1] == "CriticalConsumer");
            REQUIRE(order[2] == "Producer::Seq2");
            REQUIRE(CAM_SUCCEEDED(drq_seq.Stop()));
        }

        // 45d. Cross-Frame Stateful Serialization: req(N)::Seq1 waits for req(N-1)::Seq2
        //      and Frame N-1 error does NOT poison Frame N!
        {
            cam::core::DeferredRequestQueue drq_sf("Item15_StatefulDRQ", 4, 1);
            REQUIRE(CAM_SUCCEEDED(drq_sf.Start()));

            std::array<uint64_t, 3> s1_start{};
            std::array<uint64_t, 3> s2_end{};
            std::array<std::string, 3> s1_blocker{};
            std::array<std::shared_ptr<cam::core::CamFence>, 3> f_done;
            std::atomic<int> executed_s1{0};

            for (int i = 0; i < 3; ++i) {
                const uint64_t rid = static_cast<uint64_t>(700 + i);
                f_done[i] = std::make_shared<cam::core::CamFence>(rid, "Stateful3A::Seq2");
                cam::core::DrqWorkItem it{};
                it.request_id = rid;
                it.node_name = "Stateful3A";
                it.stateful = true;
                it.on_complete = [&, i](const cam::core::DrqNodeProfile& p) {
                    if (p.seq_name == "Seq1") {
                        s1_blocker[i] = p.blocker_dep_name;
                    }
                };

                cam::core::DrqStage st1{};
                st1.seq_name = "Seq1";
                st1.priority = cam::core::NodePriority::NORMAL;
                st1.signal_fence = std::make_shared<cam::core::CamFence>(rid, "Stateful3A::Seq1");
                st1.work_fn = [&, i]() -> CamResult {
                    s1_start[i] = cam::core::DeferredRequestQueue::SteadyNowUs();
                    executed_s1.fetch_add(1);
                    return CAM_RESULT_SUCCESS;
                };

                cam::core::DrqStage st2{};
                st2.seq_name = "Seq2";
                st2.priority = cam::core::NodePriority::LOW;
                st2.signal_fence = f_done[i];
                st2.work_fn = [&, i]() -> CamResult {
                    std::this_thread::sleep_for(std::chrono::milliseconds(6));
                    s2_end[i] = cam::core::DeferredRequestQueue::SteadyNowUs();
                    // Inject transient error on Frame 0 Seq2 to verify Frame 1 is NOT poisoned
                    return (i == 0) ? CAM_RESULT_E_FAILED : CAM_RESULT_SUCCESS;
                };

                it.stages = {st1, st2};
                REQUIRE(CAM_SUCCEEDED(drq_sf.Submit(std::move(it))));
            }

            for (int i = 0; i < 3; ++i) {
                (void)f_done[i]->Wait(1000);
            }
            REQUIRE(executed_s1.load() == 3);
            REQUIRE(s2_end[0] <= s1_start[1]);
            REQUIRE(s2_end[1] <= s1_start[2]);
            REQUIRE(s1_blocker[1] == "Stateful3A::Seq2");
            REQUIRE(s1_blocker[2] == "Stateful3A::Seq2");
            REQUIRE(CAM_SUCCEEDED(drq_sf.Stop()));
        }

        // 45e. NodeFactory + PipelineTopology + Hal3ResultJoinNode + Split Heavy Nodes
        {
            cam::core::DeferredRequestQueue drq_topo("Item15_TopoDRQ", 4, 1);
            REQUIRE(CAM_SUCCEEDED(drq_topo.Start()));

            cam::application::SceneAnalyzer scene_an;
            scene_an.SetEvalHz(30);
            auto mock_slave = std::make_shared<MockCameraSource>(true);
            cam::application::ThreeASyncController sync3a(
                mock_slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            cam::application::ZoomSatController zoom_sat;
            cam::core::CamPipeline pipe("Item15_Pipe");
            std::atomic<uint64_t> mseq{1};

            struct TestFrameData {
                std::shared_ptr<cam::domain::SyncedDualFrame> frame;
            };

            cam::core::NodeFactory factory;
            REQUIRE(factory.Register("SceneAnalysis", [&](const cam::core::NodeBuildContext& bc) {
                auto* fd = static_cast<const TestFrameData*>(bc.user_data);
                return std::make_shared<cam::application::SceneAnalysisNode>(&scene_an, fd->frame);
            }));
            REQUIRE(factory.Register("StreamDispatch", [&](const cam::core::NodeBuildContext& bc) {
                auto* fd = static_cast<const TestFrameData*>(bc.user_data);
                return std::make_shared<cam::application::StreamDispatchNode>(
                    &pipe, &zoom_sat, &mseq, cam::domain::SensorPowerMode::DUAL_SYNC,
                    bc.sync_status, fd->frame);
            }));
            REQUIRE(factory.Register("AeSync", [&](const cam::core::NodeBuildContext& bc) {
                auto* fd = static_cast<const TestFrameData*>(bc.user_data);
                return std::make_shared<cam::application::AeSyncNode>(&sync3a, nullptr, fd->frame);
            }));
            REQUIRE(factory.Register("AwbSync", [&](const cam::core::NodeBuildContext&) {
                return std::make_shared<cam::application::AwbSyncNode>(&sync3a);
            }));
            REQUIRE(factory.Register("ZoomSatAlign", [&](const cam::core::NodeBuildContext& bc) {
                auto* fd = static_cast<const TestFrameData*>(bc.user_data);
                return std::make_shared<cam::application::ZoomSatAlignNode>(&zoom_sat, fd->frame);
            }));
            REQUIRE(factory.Register("Slave3AIpc", [&](const cam::core::NodeBuildContext& bc) {
                return std::make_shared<cam::application::Slave3AIpcNode>(
                    bc.dual_topology ? &sync3a : nullptr, nullptr, bc.dual_topology, bc.sync_status);
            }));
            REQUIRE(factory.Register("Hal3ResultJoin", [](const cam::core::NodeBuildContext& bc) {
                return std::make_shared<cam::application::Hal3ResultJoinNode>(bc.sync_status);
            }));
            REQUIRE(factory.Has("Hal3ResultJoin"));

            cam::core::PipelineTopology topo("Item15_TestTopo");
            topo.AddNode({"SceneAnalysis", {"SyncFrame_Fence"}, {}, "SceneAnalysis::Seq1", "SceneAnalysis::Seq2", false, false, nullptr});
            topo.AddNode({"StreamDispatch", {"SceneAnalysis::Seq1"}, {}, "", "StreamDispatch::Seq1", true, false, nullptr});
            topo.AddNode({"AeSync", {"SyncFrame_Fence"}, {}, "AeSync::Seq1", "AeSync::Seq2", false, false,
                          [](const cam::core::NodeBuildContext& bc) { return bc.dual_topology; }});
            topo.AddNode({"AwbSync", {"AeSync::Seq2"}, {cam::core::PropertyId::kPropAeDecision}, "", "AwbSync::Seq1", true, false,
                          [](const cam::core::NodeBuildContext& bc) { return bc.dual_topology; }});
            topo.AddNode({"ZoomSatAlign", {"SyncFrame_Fence"}, {}, "ZoomSatAlign::Seq1", "ZoomSatAlign::Seq2", false, false,
                          [](const cam::core::NodeBuildContext& bc) { return bc.dual_topology && bc.run_zoom_align; }});
            topo.AddNode({"Slave3AIpc", {"AwbSync::Seq1", "AeSync::Seq2", "SceneAnalysis::Seq2"}, {}, "", "Slave3AIpc::Seq1", true, false, nullptr});
            topo.AddNode({"Hal3ResultJoin", {"Slave3AIpc::Seq1", "StreamDispatch::Seq1"}, {}, "", "HAL3_ResultDone_Fence", true, true, nullptr});
            REQUIRE(topo.NodeCount() == 7U);

            auto make_nv12_fb = [](uint64_t seq, uint8_t y_val) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.seq = seq;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = 320;
                fb.height = 180;
                fb.stride = 320;
                fb.data.assign(320U * 180U * 3U / 2U, 128);
                std::fill(fb.data.begin(), fb.data.begin() + 320U * 180U, y_val);
                fb.meta.exposure_ns = 8000000ULL;
                fb.meta.analog_gain = 2.0f;
                fb.meta.awb_valid = true;
                fb.meta.awb_gains[0] = 1.6f;
                fb.meta.awb_gains[1] = 1.0f;
                fb.meta.awb_gains[2] = 1.0f;
                fb.meta.awb_gains[3] = 1.4f;
                return fb;
            };

            // Dual-cam topology run + JSON DRQ Trace emission check (SKELETON vs DRQ_DETAIL)
            REQUIRE(CAM_SUCCEEDED(lm.InitFileLogging(tmp_log_dir, false)));
            lm.SetTraceMask(TRACE_MASK_SKELETON);
            const std::string skel_trace_path = lm.GetTracePath();

            auto dual_f = std::make_shared<cam::domain::SyncedDualFrame>();
            dual_f->wide = make_nv12_fb(1, 120);
            dual_f->tele = make_nv12_fb(1, 110);
            TestFrameData tfd{dual_f};

            cam::core::PropertyBus req_props;
            cam::core::PropertyBus sticky_props;
            req_props.RegisterPublishListener([&](cam::core::PropertyId id) {
                drq_topo.NotifyPropertyPublished(id);
            });
            auto f_root = std::make_shared<cam::core::CamFence>(801, "SyncFrame_Fence");
            auto f_done = std::make_shared<cam::core::CamFence>(801, "HAL3_ResultDone_Fence");

            std::mutex pmtx;
            std::vector<std::string> seen_stages;
            std::atomic<bool> join_done_hook{false};
            cam::core::NodeBuildContext bc{801, true, true, CAM_RESULT_SUCCESS, &tfd};
            REQUIRE(CAM_SUCCEEDED(topo.SubmitRequest(
                drq_topo, factory, bc, &req_props, &sticky_props,
                f_root, "SyncFrame_Fence", f_done,
                [&](const cam::core::DrqNodeProfile& p) {
                    std::lock_guard<std::mutex> l(pmtx);
                    seen_stages.push_back(p.node_name);
                },
                [&](const std::string& ntype, const cam::core::DrqNodeProfile&) {
                    if (ntype == "Hal3ResultJoin") join_done_hook.store(true);
                })));
            REQUIRE(CAM_SUCCEEDED(f_done->Wait(1000)));
            REQUIRE(join_done_hook.load());

            auto has_stage = [&](const std::string& nm) {
                std::lock_guard<std::mutex> l(pmtx);
                return std::find(seen_stages.begin(), seen_stages.end(), nm) != seen_stages.end();
            };
            REQUIRE(has_stage("SceneAnalysis::Seq1"));
            REQUIRE(has_stage("SceneAnalysis::Seq2"));
            REQUIRE(has_stage("StreamDispatch"));
            REQUIRE(has_stage("AeSync::Seq1"));
            REQUIRE(has_stage("AeSync::Seq2"));
            REQUIRE(has_stage("AwbSync"));
            REQUIRE(has_stage("Slave3AIpc"));
            REQUIRE(has_stage("Hal3ResultJoin"));

            // Verify AwbSync received finalized AeSync::Seq2 decision (not pre-Seq2 stale gains)
            cam::application::AeSyncProperty ae_out{};
            cam::application::AwbSyncProperty awb_out{};
            REQUIRE(req_props.Get(cam::core::PropertyId::kPropAeDecision, ae_out));
            REQUIRE(ae_out.valid);
            REQUIRE(ae_out.awb_ccm_finalized);
            REQUIRE(req_props.Get(cam::core::PropertyId::kPropAwbDecision, awb_out));
            REQUIRE(awb_out.active);

            // Verify SKELETON JSON trace has WaitDep/SchedDelay/Exec spans and NO heavy DRQ_Wait_ counters
            lm.SetTraceMask(TRACE_MASK_NONE);
            if (!skel_trace_path.empty() && std::filesystem::exists(skel_trace_path)) {
                std::ifstream tfs(skel_trace_path);
                std::string tjson((std::istreambuf_iterator<char>(tfs)),
                                  std::istreambuf_iterator<char>());
                REQUIRE(tjson.find("DRQ::Exec[AeSync::Seq1;req=801") != std::string::npos);
                REQUIRE(tjson.find("DRQ::Exec[AeSync::Seq2;req=801;blocker=AeSync::Seq1]") != std::string::npos);
                REQUIRE(tjson.find("DRQ::SchedDelay[") != std::string::npos);
                REQUIRE(tjson.find("DRQ::WaitDep[") != std::string::npos);
                REQUIRE(tjson.find("DRQ_Wait_") == std::string::npos);
            }

            // Now enable TRACE_MASK_DRQ_DETAIL and verify per-stage DRQ counters ARE emitted
            lm.SetTraceMask(TRACE_MASK_SKELETON | TRACE_MASK_DRQ_DETAIL);
            const std::string det_trace_path = lm.GetTracePath();
            cam::core::PropertyBus req_props2;
            req_props2.RegisterPublishListener([&](cam::core::PropertyId id) {
                drq_topo.NotifyPropertyPublished(id);
            });
            auto f_root2 = std::make_shared<cam::core::CamFence>(802, "SyncFrame_Fence");
            auto f_done2 = std::make_shared<cam::core::CamFence>(802, "HAL3_ResultDone_Fence");
            cam::core::NodeBuildContext bc2{802, false, false, CAM_RESULT_SUCCESS, &tfd};
            REQUIRE(CAM_SUCCEEDED(topo.SubmitRequest(
                drq_topo, factory, bc2, &req_props2, &sticky_props,
                f_root2, "SyncFrame_Fence", f_done2)));
            REQUIRE(CAM_SUCCEEDED(f_done2->Wait(1000)));
            lm.SetTraceMask(TRACE_MASK_NONE);
            if (!det_trace_path.empty() && std::filesystem::exists(det_trace_path)) {
                std::ifstream tfs(det_trace_path);
                std::string tjson((std::istreambuf_iterator<char>(tfs)),
                                  std::istreambuf_iterator<char>());
                REQUIRE(tjson.find("DRQ_Wait_") != std::string::npos);
                REQUIRE(tjson.find("DRQ_Sched_") != std::string::npos);
                REQUIRE(tjson.find("DRQ_Exec_") != std::string::npos);
            }

            // Direct SceneAnalyzer Seq1/Seq2 & ThreeASyncController Seq1/Seq2 API checks
            cam::application::SceneFastScreenState sc_fast{};
            REQUIRE(CAM_SUCCEEDED(scene_an.EvaluateFastScreen(dual_f->wide, sc_fast, true)));
            REQUIRE(sc_fast.should_run_detail);
            cam::application::SceneEvalAction sc_act{};
            REQUIRE(CAM_SUCCEEDED(scene_an.EvaluateDetailStats(dual_f->wide, sc_fast, &sc_act, true)));

            cam::application::ThreeASyncDecision d_split{};
            cam::application::ThreeAAeStageState st_split{};
            REQUIRE(CAM_SUCCEEDED(sync3a.ComputeMasterAeFast(*dual_f, d_split, st_split)));
            REQUIRE(CAM_SUCCEEDED(sync3a.ComputeMasterAwbCcmCoupling(st_split, d_split)));
            REQUIRE(std::fabs(d_split.y_delta - (-10.0f)) < 2.0f);

            // Direct ZoomSatController/OnlineSpatialAligner Seq1 (ROI copy) + Seq2 (ORB match) check
            const int sw = 640, sh = 360;
            cv::Mat sat_wide_y(sh, sw, CV_8UC1, cv::Scalar(40));
            uint32_t s_seed = 7654321U;
            auto next_r = [&]() -> uint32_t {
                s_seed = s_seed * 1664525U + 1013904223U;
                return s_seed;
            };
            for (int i = 0; i < 90; ++i) {
                const int x = 140 + static_cast<int>(next_r() % (sw - 280));
                const int y = 70 + static_cast<int>(next_r() % (sh - 140));
                const int rw = 10 + static_cast<int>(next_r() % 30);
                const int rh = 8 + static_cast<int>(next_r() % 24);
                const int lum = 120 + static_cast<int>(next_r() % 130);
                if (i % 3 == 0) {
                    cv::rectangle(sat_wide_y, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(lum), -1);
                    cv::line(sat_wide_y, cv::Point(x, y), cv::Point(x + rw, y + rh), cv::Scalar(20), 2);
                } else if (i % 3 == 1) {
                    cv::circle(sat_wide_y, cv::Point(x, y), 5 + (rw % 12), cv::Scalar(lum), -1);
                } else {
                    char txt[8];
                    std::snprintf(txt, sizeof(txt), "S%02d", i);
                    cv::putText(sat_wide_y, txt, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX,
                                0.4 + (rw % 4) * 0.08, cv::Scalar(lum), 2);
                }
            }
            cv::Mat warp_m = cv::getRotationMatrix2D(cv::Point2f(sw * 0.5f, sh * 0.5f), -1.5, 2.45);
            warp_m.at<double>(0, 2) += 12.0;
            warp_m.at<double>(1, 2) -= 8.0;
            cv::Mat sat_tele_y;
            cv::warpAffine(sat_wide_y, sat_tele_y, warp_m, cv::Size(sw, sh), cv::INTER_LINEAR);

            auto wrap_sat_nv12 = [&](const cv::Mat& ym) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.seq = 1;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = sw;
                fb.height = sh;
                fb.stride = sw;
                fb.uv_stride = sw;
                fb.data.assign(static_cast<size_t>(sw * sh * 3 / 2), 128);
                std::memcpy(fb.data.data(), ym.data, static_cast<size_t>(sw * sh));
                return fb;
            };
            cam::domain::SyncedDualFrame sat_df{};
            sat_df.wide = wrap_sat_nv12(sat_wide_y);
            sat_df.tele = wrap_sat_nv12(sat_tele_y);
            cam::application::ZoomSatController sat_split;
            cam::application::OnlineSpatialAligner::PreparedAlignJob job{};
            REQUIRE(CAM_SUCCEEDED(sat_split.PrepareSpatialAlignSeq1(sat_df, job, true)));
            REQUIRE(job.ready);
            // Release source buffers BEFORE running Seq2 to prove zero DMA-BUF dependency in Seq2!
            sat_df.wide.data.clear();
            sat_df.tele.data.clear();
            REQUIRE(CAM_SUCCEEDED(sat_split.RunSpatialAlignSeq2(job)));
            REQUIRE(sat_split.GetAlignment().valid);
            REQUIRE(std::fabs(sat_split.GetAlignment().scale - 2.45f) < 0.20f);

            REQUIRE(CAM_SUCCEEDED(drq_topo.Stop()));
        }

        lm.SetTraceMask(prev_trace_mask);
        lm.SetUmdMask(prev_umd_mask);
        lm.CloseFiles();
        std::filesystem::remove_all(tmp_log_dir, ec);
    }

    // 46. Item 15 S3 Luma-Jump & Seq1/Seq2 Sync Regressions:
    //     46a: AwbSyncNode rejects unfinalized Seq1 kPropAeDecision and reads finalized Seq2 CCM/AWB
    //     46b: Slave3AIpcNode::IsStateful() + apply_in_flight_ guard blocks concurrent 3A double-step
    //     46c: ZoomSatController::StepSmoothedP05Gamma & deep-zoom (>=4.05x) p05_gamma hold
    {
        // 46a. AwbSyncNode fail-closed on awb_ccm_finalized == false, and consumes finalized Seq2
        {
            class Dummy3ASource final : public cam::ports::ICameraSource {
            public:
                CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_NOT_READY; }
                CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return open_; }
                bool Supports3AControl() const override { return true; }
                cam::domain::Sensor3ACapability Get3ACapability() const override {
                    cam::domain::Sensor3ACapability c{};
                    c.min_exp_ns = 100000ULL;
                    c.max_exp_ns = 16000000ULL;
                    c.min_gain = 1.0f;
                    c.max_gain = 10.625f;
                    c.min_isp_gain = 1.0f;
                    c.max_isp_gain = 8.0f;
                    c.supports_hw_ccm = true;
                    return c;
                }
                CamResult Apply3AControl(const cam::domain::Sensor3AControl& ctrl) override {
                    if (block_apply) {
                        entered_apply.store(true, std::memory_order_release);
                        while (block_apply.load(std::memory_order_acquire)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                    }
                    applied_count.fetch_add(1, std::memory_order_relaxed);
                    last_ctrl = ctrl;
                    return CAM_RESULT_SUCCESS;
                }
                std::atomic<bool> block_apply{false};
                std::atomic<bool> entered_apply{false};
                std::atomic<int> applied_count{0};
                cam::domain::Sensor3AControl last_ctrl{};
            private:
                bool open_{true};
            };

            auto mock3a = std::make_shared<Dummy3ASource>();
            cam::application::ThreeASyncController ctrl(mock3a, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            const float cal_ccm[9] = {1.15f, -0.10f, -0.05f, -0.05f, 1.10f, -0.05f, -0.02f, -0.08f, 1.10f};
            ctrl.SetTeleCalibratedCcm(cal_ccm, true);

            auto df = std::make_shared<cam::domain::SyncedDualFrame>();
            auto make_fb = [](uint8_t yv, float r_gain, float b_gain) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.seq = 1;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = 160;
                fb.height = 90;
                fb.stride = 160;
                fb.uv_stride = 160;
                fb.data.assign(160U * 90U * 3U / 2U, 128);
                std::fill(fb.data.begin(), fb.data.begin() + 160U * 90U, yv);
                fb.meta.exposure_ns = 10000000ULL;
                fb.meta.analog_gain = 4.0f;
                fb.meta.isp_digital_gain = 1.0f;
                fb.meta.awb_valid = true;
                fb.meta.awb_gains[0] = r_gain;
                fb.meta.awb_gains[1] = 1.0f;
                fb.meta.awb_gains[2] = 1.0f;
                fb.meta.awb_gains[3] = b_gain;
                fb.meta.ccm_valid = true;
                fb.meta.ccm[0] = 1.0f; fb.meta.ccm[4] = 1.0f; fb.meta.ccm[8] = 1.0f;
                return fb;
            };
            df->wide = make_fb(120, 1.70f, 1.50f);
            df->tele = make_fb(115, 1.55f, 1.40f);

            cam::core::PropertyBus bus;
            cam::core::NodeExecContext nctx{};
            nctx.request_id = 901;
            nctx.req_props = &bus;

            cam::application::AeSyncNode ae_node(&ctrl, nullptr, df);
            cam::application::AwbSyncNode awb_node(&ctrl);
            REQUIRE(CAM_SUCCEEDED(ae_node.Execute(nctx)));

            // Before AeSync::Seq2 finishes, AwbSyncNode MUST fail-closed (active == false)
            REQUIRE(CAM_SUCCEEDED(awb_node.Execute(nctx)));
            cam::application::AwbSyncProperty pre_awb{};
            REQUIRE(bus.Get(cam::core::PropertyId::kPropAwbDecision, pre_awb));
            REQUIRE(!pre_awb.active);

            // After AeSync::Seq2 finishes, AwbSyncNode MUST publish finalized calibrated CCM & AWB
            REQUIRE(CAM_SUCCEEDED(ae_node.ExecuteSeq2(nctx)));
            REQUIRE(CAM_SUCCEEDED(awb_node.Execute(nctx)));
            cam::application::AwbSyncProperty post_awb{};
            REQUIRE(bus.Get(cam::core::PropertyId::kPropAwbDecision, post_awb));
            REQUIRE(post_awb.active);
            REQUIRE(post_awb.manual_awb);
            REQUIRE(post_awb.apply_ccm);
            REQUIRE(std::fabs(post_awb.ccm[0] - cal_ccm[0]) < 1e-3f);

            // 46b. Slave3AIpcNode::IsStateful() == true & apply_in_flight_ throttles overlapping req(N)
            cam::application::Slave3AIpcNode ipc_node(&ctrl, nullptr, true, CAM_RESULT_SUCCESS);
            REQUIRE(ipc_node.IsStateful());

            cam::application::AeSyncProperty finalized_ae{};
            REQUIRE(bus.Get(cam::core::PropertyId::kPropAeDecision, finalized_ae));
            REQUIRE(finalized_ae.full_decision.should_apply_hw);

            mock3a->block_apply.store(true, std::memory_order_release);
            std::thread ipc_thr([&]() {
                (void)ctrl.ApplySlaveControl(finalized_ae.full_decision);
            });
            while (!mock3a->entered_apply.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            // While ApplySlaveControl(req N-1) is blocked in Argus IPC, req(N) MUST throttle cleanly
            cam::application::ThreeASyncDecision d_overlap{};
            cam::application::ThreeAAeStageState st_overlap{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterAeFast(*df, d_overlap, st_overlap)));
            REQUIRE(st_overlap.throttled);
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterAwbCcmCoupling(st_overlap, d_overlap)));
            REQUIRE(!d_overlap.should_apply_hw);

            mock3a->block_apply.store(false, std::memory_order_release);
            ipc_thr.join();
            REQUIRE(mock3a->applied_count.load() == 1);
        }

        // 46c. ZoomSatController::StepSmoothedP05Gamma slew-rate clamp + deep-zoom 8.0x p05 hold
        {
            float g = 1.0f;
            for (int step = 0; step < 12; ++step) {
                const float next_g = cam::application::ZoomSatController::StepSmoothedP05Gamma(g, 2.40f, 0.14f);
                REQUIRE(next_g - g <= 0.1401f);
                REQUIRE(next_g >= g);
                g = next_g;
            }
            REQUIRE(g > 2.25f);  // Converges smoothly within ~12 frames (200ms @ 60fps)

            // Downward release from 2.40 -> 1.00 is equally slew-limited (zero 1-frame luma cliff)
            const float g_down = cam::application::ZoomSatController::StepSmoothedP05Gamma(2.40f, 1.00f, 0.14f);
            REQUIRE(std::fabs((2.40f - g_down) - 0.14f) < 1e-3f);

            // RenderZoomFrame at 8.0x with a shadow-free bright center Tele sub-crop MUST hold
            // converged tele_p05_gamma_ instead of spiking toward 2.40 against Wide's dark shadows!
            cam::application::ZoomSatController zsat;
            zsat.SetSmoothDurationMs(0U);
            zsat.SetDefaultOpticalScale(2.45f);

            auto make_split_nv12 = [](uint8_t outer_y, uint8_t center_y) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.seq = 1;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = 320;
                fb.height = 180;
                fb.stride = 320;
                fb.uv_stride = 320;
                fb.data.assign(320U * 180U * 3U / 2U, 128);
                std::fill(fb.data.begin(), fb.data.begin() + 320U * 180U, outer_y);
                for (int y = 55; y < 125; ++y) {
                    std::fill(fb.data.begin() + y * 320 + 100, fb.data.begin() + y * 320 + 220, center_y);
                }
                return fb;
            };
            cam::domain::SyncedDualFrame df8{};
            // Wide has dark shadows (Y=32) in its center ROI; Tele's center 8x patch is midtone (Y=105)
            df8.wide = make_split_nv12(32, 32);
            df8.tele = make_split_nv12(32, 105);

            // First establish converged gamma at 1.8x (Wide) -> 2.85x (Tele matched)
            cv::Mat out_bgr;
            zsat.SetZoomRatio(1.80f);
            REQUIRE(CAM_SUCCEEDED(zsat.RenderZoomFrame(df8, 320, 180, out_bgr)));
            zsat.SetZoomRatio(2.85f);
            REQUIRE(CAM_SUCCEEDED(zsat.RenderZoomFrame(df8, 320, 180, out_bgr)));
            float tg_before[3]{};
            float pg_before = 1.0f;
            zsat.GetToneMatchState(tg_before, pg_before);
            REQUIRE(pg_before <= 1.20f);  // Slew-limited on first frame (cannot spike to 2.40!)

            // Now jump to 8.0x (pure Tele tiny center crop with Y=105 vs Wide Y=32):
            // tele_p05_gamma_ MUST stay held at pg_before (zero deep-zoom spike!)
            zsat.SetZoomRatio(8.00f);
            for (int k = 0; k < 5; ++k) {
                ++df8.wide.seq;
                ++df8.tele.seq;
                REQUIRE(CAM_SUCCEEDED(zsat.RenderZoomFrame(df8, 320, 180, out_bgr)));
            }
            float tg_after[3]{};
            float pg_after = 1.0f;
            zsat.GetToneMatchState(tg_after, pg_after);
            REQUIRE(std::fabs(pg_after - pg_before) < 1e-4f);
        }
    }

    // 62. Item 14: stopRepeat True Standby, Extreme Memory Slimming, Bidirectional Shadow 3A,
    //     Short Zoom Hot-Standby Cooldown & Forced 4-Frame FUSION Transition
    {
        // 62a. LibArgusSource fast-resume eligibility + active ring capacity invariant (== 8 >= 6)
        //      + FrameSyncEngine stopRepeat Standby enter/resume/0-slot release/hard-close recovery
        {
            cam::domain::CameraProfile p_base{};
            p_base.id = cam::domain::CameraId::TELE;
            p_base.sensor_id = 1;
            p_base.width = 1280;
            p_base.height = 720;
            p_base.fps = 60;
            p_base.pixel_format = cam::domain::PixelFormat::NV12;

            REQUIRE(cam::adapters::outbound::LibArgusSource::ComputeAdaptiveRingCapacity(
                        1280, 720, cam::domain::PixelFormat::NV12) == 8U);
            REQUIRE(cam::adapters::outbound::LibArgusSource::CanFastResumeFromStandby(
                true, false, true, p_base, p_base, cam::domain::PixelFormat::NV12));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::CanFastResumeFromStandby(
                false, false, true, p_base, p_base, cam::domain::PixelFormat::NV12));
            REQUIRE(!cam::adapters::outbound::LibArgusSource::CanFastResumeFromStandby(
                true, true, true, p_base, p_base, cam::domain::PixelFormat::NV12));
            cam::domain::CameraProfile p_diff = p_base;
            p_diff.width = 1920;
            REQUIRE(!cam::adapters::outbound::LibArgusSource::CanFastResumeFromStandby(
                true, false, true, p_base, p_diff, cam::domain::PixelFormat::NV12));

            // Compressed warm-up policy: warm standby resume < cold open
            const auto wp_tele_sb = cam::kmd_sync::FrameSyncEngine::ComputeWarmupPolicy(false, true);
            const auto wp_tele_cold = cam::kmd_sync::FrameSyncEngine::ComputeWarmupPolicy(false, false);
            const auto wp_wide_sb = cam::kmd_sync::FrameSyncEngine::ComputeWarmupPolicy(true, true);
            const auto wp_wide_cold = cam::kmd_sync::FrameSyncEngine::ComputeWarmupPolicy(true, false);
            REQUIRE(wp_tele_sb.min_frames == 2ULL && wp_tele_sb.min_frames < wp_tele_cold.min_frames);
            REQUIRE(wp_wide_sb.min_frames == 3ULL && wp_wide_sb.min_frames < wp_wide_cold.min_frames);
            REQUIRE(wp_tele_cold.min_frames >= 4ULL);  // Preserves 2-frame mid-warmup wedge detection

            class StandbyMockSource final : public cam::ports::ICameraSource,
                                            public cam::core::IStandbyControl {
            public:
                explicit StandbyMockSource(cam::domain::CameraId cid) : cid_(cid) {}
                bool SupportsZeroCopy() const override { return true; }
                size_t GetActiveRingCapacity() const override { return 8U; }
                size_t GetAllocatedRingSlots() const noexcept override {
                    return alloc_slots_.load(std::memory_order_relaxed);
                }
                bool IsStandby() const noexcept override {
                    return standby_.load(std::memory_order_acquire);
                }
                CamResult EnterStandby() override {
                    open_.store(false, std::memory_order_release);
                    standby_.store(true, std::memory_order_release);
                    alloc_slots_.store(0U, std::memory_order_relaxed);  // 0 DMA-BUF slots in standby!
                    ++standby_calls_;
                    return CAM_RESULT_SUCCESS;
                }
                CamResult Open(const cam::domain::CameraProfile& p) override {
                    prof_ = p;
                    if (standby_.exchange(false, std::memory_order_acq_rel)) {
                        ++fast_resumes_;
                    } else {
                        ++cold_opens_;
                    }
                    alloc_slots_.store(8U, std::memory_order_relaxed);
                    seq_.store(0ULL, std::memory_order_relaxed);
                    open_.store(true, std::memory_order_release);
                    return CAM_RESULT_SUCCESS;
                }
                CamResult ReadFrame(cam::domain::FrameBuffer& out_frame) override {
                    if (!open_.load(std::memory_order_acquire)) return CAM_RESULT_E_NOT_READY;
                    std::this_thread::sleep_for(std::chrono::milliseconds(4));
                    const uint64_t s = seq_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
                    const uint64_t now_us = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count());
                    out_frame.camera_id = cid_;
                    out_frame.format = cam::domain::PixelFormat::NV12;
                    out_frame.width = 64;
                    out_frame.height = 64;
                    out_frame.stride = 64;
                    out_frame.uv_stride = 64;
                    out_frame.seq = s;
                    out_frame.sof_ts_us = now_us;
                    out_frame.eof_ts_us = now_us;
                    out_frame.meta.exposure_ns = 10000000ULL;
                    out_frame.meta.analog_gain = 4.0f;
                    out_frame.meta.isp_digital_gain = 1.0f;
                    out_frame.meta.frame_duration_ns = 16666667ULL;
                    out_frame.data.assign(64U * 64U * 3U / 2U, 128U);
                    out_frame.valid = true;
                    return CAM_RESULT_SUCCESS;
                }
                CamResult Close() override {
                    open_.store(false, std::memory_order_release);
                    standby_.store(false, std::memory_order_release);
                    alloc_slots_.store(0U, std::memory_order_relaxed);
                    ++close_calls_;
                    return CAM_RESULT_SUCCESS;
                }
                bool IsOpen() const override { return open_.load(std::memory_order_acquire); }

                std::atomic<int> cold_opens_{0};
                std::atomic<int> fast_resumes_{0};
                std::atomic<int> standby_calls_{0};
                std::atomic<int> close_calls_{0};

            private:
                cam::domain::CameraId cid_;
                cam::domain::CameraProfile prof_{};
                std::atomic<bool> open_{false};
                std::atomic<bool> standby_{false};
                std::atomic<size_t> alloc_slots_{0};
                std::atomic<uint64_t> seq_{0};
            };

            auto w_sb = std::make_shared<StandbyMockSource>(cam::domain::CameraId::WIDE);
            auto t_sb = std::make_shared<StandbyMockSource>(cam::domain::CameraId::TELE);
            cam::kmd_sync::FrameSyncEngine eng_sb(w_sb, t_sb);
            cam::domain::CameraProfile wp_sb = p_base;
            wp_sb.id = cam::domain::CameraId::WIDE;
            wp_sb.sensor_id = 0;
            REQUIRE(CAM_SUCCEEDED(eng_sb.Configure(wp_sb, p_base)));
            REQUIRE(CAM_SUCCEEDED(eng_sb.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
            REQUIRE(CAM_SUCCEEDED(eng_sb.Start()));
            REQUIRE(w_sb->IsOpen() && w_sb->GetAllocatedRingSlots() == 8U);
            REQUIRE(!t_sb->IsOpen() && !t_sb->IsStandby());

            // 1) First wake: cold open TELE
            REQUIRE(CAM_SUCCEEDED(eng_sb.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            REQUIRE(t_sb->IsOpen() && t_sb->cold_opens_.load() == 1 && t_sb->fast_resumes_.load() == 0);
            REQUIRE(t_sb->GetAllocatedRingSlots() == 8U);

            // 2) Downgrade to SINGLE_WIDE: TELE enters stopRepeat Standby with 0 NvBufSlots!
            REQUIRE(CAM_SUCCEEDED(eng_sb.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
            REQUIRE(!t_sb->IsOpen() && t_sb->IsStandby());
            REQUIRE(eng_sb.IsSensorInStandby(false));
            REQUIRE(t_sb->standby_calls_.load() == 1 && t_sb->close_calls_.load() == 0);
            REQUIRE(t_sb->GetAllocatedRingSlots() == 0U);
            REQUIRE(w_sb->IsOpen() && w_sb->GetAllocatedRingSlots() == 8U);

            // 3) Second wake: TELE fast-resumes from Standby (0 extra cold opens!)
            REQUIRE(CAM_SUCCEEDED(eng_sb.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            REQUIRE(t_sb->IsOpen() && !t_sb->IsStandby());
            REQUIRE(t_sb->cold_opens_.load() == 1 && t_sb->fast_resumes_.load() == 1);
            REQUIRE(t_sb->GetAllocatedRingSlots() == 8U);

            // 4) Park TELE back in Standby, then Stop() MUST perform hard Close() on both!
            REQUIRE(CAM_SUCCEEDED(eng_sb.SetPowerMode(cam::domain::SensorPowerMode::SINGLE_WIDE)));
            REQUIRE(t_sb->IsStandby());
            REQUIRE(CAM_SUCCEEDED(eng_sb.Stop()));
            REQUIRE(!w_sb->IsOpen() && !w_sb->IsStandby() && w_sb->close_calls_.load() == 1);
            REQUIRE(!t_sb->IsOpen() && !t_sb->IsStandby() && t_sb->close_calls_.load() == 1);
        }

        // 62b. Bidirectional Shadow 3A inheritance (1x->8x TELE & 8x->1x WIDE) + immediate Frame #0 lock
        {
            class Shadow3AMockSource final : public cam::ports::ICameraSource {
            public:
                CamResult Open(const cam::domain::CameraProfile&) override { open_ = true; return CAM_RESULT_SUCCESS; }
                CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_NOT_READY; }
                CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
                bool IsOpen() const override { return open_; }
                bool Supports3AControl() const override { return true; }
                cam::domain::Sensor3ACapability Get3ACapability() const override {
                    cam::domain::Sensor3ACapability c{};
                    c.supports_hw_ae = c.supports_hw_awb = c.supports_hw_ccm = true;
                    c.min_exp_ns = 100000ULL;
                    c.max_exp_ns = 16170000ULL;
                    c.min_gain = 1.0f;
                    c.max_gain = 10.625f;
                    c.min_isp_gain = 1.0f;
                    c.max_isp_gain = 8.0f;
                    return c;
                }
                void SetInitial3ASeed(const cam::domain::Sensor3AControl& s, bool en) override {
                    seed_enabled = en;
                    if (en) last_seed = s;
                }
                CamResult Apply3AControl(const cam::domain::Sensor3AControl& ctrl) override {
                    last_ctrl = ctrl;
                    ++apply_calls;
                    return CAM_RESULT_SUCCESS;
                }
                bool open_{false};
                bool seed_enabled{false};
                cam::domain::Sensor3AControl last_seed{};
                cam::domain::Sensor3AControl last_ctrl{};
                int apply_calls{0};
            };

            auto w_src = std::make_shared<Shadow3AMockSource>();
            auto t_src = std::make_shared<Shadow3AMockSource>();
            w_src->open_ = true;
            t_src->open_ = false;

            cam::application::ThreeASyncController ctrl(t_src, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            ctrl.SetMasterSource(w_src);
            ctrl.SetInitialSensRatio(1.81f);
            ctrl.SetMaxSlewEvPerStep(0.20f);

            cam::domain::FrameMetadata wm{};
            wm.exposure_ns = 12000000ULL;
            wm.analog_gain = 4.0f;
            wm.isp_digital_gain = 1.0f;
            wm.frame_duration_ns = 16666667ULL;
            wm.awb_valid = true;
            wm.awb_gains[0] = 1.68f; wm.awb_gains[1] = 1.0f;
            wm.awb_gains[2] = 1.0f;  wm.awb_gains[3] = 1.42f;
            wm.ccm_valid = true;
            wm.ccm[0] = 1.25f; wm.ccm[4] = 1.05f; wm.ccm[8] = 1.15f;
            ctrl.RecordFrame3A(cam::domain::CameraId::WIDE, 10, wm, 120.0f);

            // 1x -> 8x: Prepare pre-seeds TELE; OnPowerModeChanged commits hw_locked_ on Frame #0!
            ctrl.PreparePowerModeTransition(cam::domain::SensorPowerMode::DUAL_SYNC);
            REQUIRE(t_src->seed_enabled);
            REQUIRE(t_src->last_seed.manual_ae && t_src->last_seed.manual_awb && t_src->last_seed.apply_ccm);
            t_src->open_ = true;
            ctrl.OnPowerModeChanged(cam::domain::SensorPowerMode::DUAL_SYNC);
            REQUIRE(ctrl.IsHwLocked());

            // Frame #1 with dark Tele residual (-32 Y): immediate closed-loop sens_ratio trim on Frame #1!
            cam::domain::SyncedDualFrame df{};
            auto fill_nv12 = [](uint8_t yv, const cam::domain::FrameMetadata& m) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = 160; fb.height = 90; fb.stride = 160; fb.uv_stride = 160;
                fb.data.assign(160U * 90U * 3U / 2U, 128U);
                std::fill(fb.data.begin(), fb.data.begin() + 160U * 90U, yv);
                fb.meta = m;
                return fb;
            };
            cam::domain::FrameMetadata tm = wm;
            tm.exposure_ns = t_src->last_seed.exposure_ns;
            tm.analog_gain = t_src->last_seed.analog_gain;
            tm.isp_digital_gain = t_src->last_seed.isp_digital_gain;
            df.wide = fill_nv12(120, wm);
            df.tele = fill_nv12(88, tm);

            cam::application::ThreeASyncDecision dec{};
            REQUIRE(CAM_SUCCEEDED(ctrl.ComputeMasterDecision(df, dec)));
            REQUIRE(dec.should_apply_hw);
            // Closed-loop feedback updated sens_ratio_ immediately on Frame #1 (no 120ms wait!)
            REQUIRE(ctrl.GetStats().sens_ratio > 1.85f);

            // 8x -> 1x reverse Shadow 3A seed carries converged WB gains when releasing WIDE to Auto-3A
            w_src->open_ = false;
            t_src->open_ = true;
            ctrl.RecordFrame3A(cam::domain::CameraId::TELE, 30, tm, 120.0f);
            ctrl.PreparePowerModeTransition(cam::domain::SensorPowerMode::DUAL_SYNC);
            REQUIRE(w_src->seed_enabled && w_src->last_seed.manual_ae && w_src->last_seed.manual_awb);
            w_src->open_ = true;
            ctrl.OnPowerModeChanged(cam::domain::SensorPowerMode::DUAL_SYNC);
            REQUIRE(w_src->apply_calls >= 1);
            REQUIRE(!w_src->last_ctrl.manual_ae && !w_src->last_ctrl.manual_awb);
            REQUIRE(w_src->last_ctrl.awb_gains[0] > 1.05f);
        }

        // 62c. Short zoom hot-standby Cooldown (5.5s, no 800ms clamp, preserves SetCooldownMs(0) & non-zoom 2.5s)
        {
            using ZC = cam::application::ZoomSatController;
            REQUIRE(ZC::ComputeEffectiveCooldownMs(0U, true) == 0U);
            REQUIRE(ZC::ComputeEffectiveCooldownMs(120U, true) == 120U);
            REQUIRE(ZC::ComputeEffectiveCooldownMs(2500U, false) == 2500U);
            REQUIRE(ZC::ComputeEffectiveCooldownMs(2500U, true) == ZC::kZoomHotStandbyCooldownMs);
            REQUIRE(ZC::kZoomHotStandbyCooldownMs >= 5000U && ZC::kZoomHotStandbyCooldownMs <= 8000U);
            REQUIRE(ZC::ComputeEffectiveCooldownMs(7000U, true) == 7000U);

            ZC zcd;
            zcd.SetMaxZoom(8.0f);
            zcd.SetDefaultOpticalScale(2.45f);
            zcd.SetCooldownMs(2500U);
            REQUIRE(CAM_SUCCEEDED(zcd.SetZoomRatio(8.0f)));
            // At 8.0x extreme zoom, must hold DUAL_SYNC (no legacy 800ms clamp!)
            REQUIRE(zcd.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                    cam::domain::SensorPowerMode::DUAL_SYNC);
            // SetCooldownMs(0) still downgrades immediately for unit-test compatibility
            zcd.SetCooldownMs(0U);
            REQUIRE(zcd.ComputeDesiredPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC) ==
                    cam::domain::SensorPowerMode::SINGLE_TELE);
        }

        // 62d. Forced 4-frame FUSION transition + active-cam boundary hold (zero 0-frame hard-cut)
        {
            cam::application::ZoomSatController zf;
            zf.SetMaxZoom(8.0f);
            zf.SetDefaultOpticalScale(2.45f);
            zf.SetSmoothDurationMs(0U);
            zf.SetMinFusionFrames(4U);

            auto make_fb = [](cam::domain::CameraId cid, uint64_t seq, uint8_t yv) {
                cam::domain::FrameBuffer fb{};
                fb.valid = true;
                fb.camera_id = cid;
                fb.seq = seq;
                fb.format = cam::domain::PixelFormat::NV12;
                fb.width = 160; fb.height = 90; fb.stride = 160; fb.uv_stride = 160;
                fb.data.assign(160U * 90U * 3U / 2U, 128U);
                std::fill(fb.data.begin(), fb.data.begin() + 160U * 90U, yv);
                return fb;
            };

            // Start at 1.0x WIDE-only -> jump target to 8.0x while TELE is still waking
            cam::domain::SyncedDualFrame f_wonly{};
            f_wonly.wide = make_fb(cam::domain::CameraId::WIDE, 1, 110);
            REQUIRE(CAM_SUCCEEDED(zf.SetZoomRatio(1.0f)));
            auto s0 = zf.StepFrameTransition(f_wonly);
            REQUIRE(!s0.forced_fusion && s0.alpha <= 0.001f);

            REQUIRE(CAM_SUCCEEDED(zf.SetZoomRatio(8.0f)));
            f_wonly.wide.seq = 2;
            auto s_hold = zf.StepFrameTransition(f_wonly);
            // Boundary hold prevents Wide from stalling at blurry 8.0x while Tele wakes!
            REQUIRE(!s_hold.forced_fusion);
            REQUIRE(s_hold.render_zoom < 3.0f && s_hold.render_zoom >= 2.40f);

            // Now TELE arrives in DUAL_SYNC: must execute 4 monotonic FUSION frames before pure TELE!
            cam::domain::SyncedDualFrame f_dual{};
            f_dual.wide = make_fb(cam::domain::CameraId::WIDE, 3, 110);
            f_dual.tele = make_fb(cam::domain::CameraId::TELE, 1, 130);
            float prev_a = 0.0f;
            for (uint64_t step = 0; step < 4U; ++step) {
                f_dual.wide.seq = 3U + step;
                f_dual.tele.seq = 1U + step;
                auto st = zf.StepFrameTransition(f_dual);
                REQUIRE(st.forced_fusion);
                REQUIRE(st.alpha > prev_a && st.alpha > 0.01f && st.alpha < 0.99f);
                REQUIRE(st.render_zoom >= 2.40f && st.render_zoom <= 3.00f);
                // Idempotent on same (wide.seq, tele.seq)
                auto st_dup = zf.StepFrameTransition(f_dual);
                REQUIRE(st_dup.forced_fusion && std::fabs(st_dup.alpha - st.alpha) < 1e-5f);
                const auto zs = zf.GetStats(cam::domain::SensorPowerMode::DUAL_SYNC);
                REQUIRE(zs.blend_alpha > 0.01f && zs.blend_alpha < 0.99f);
                prev_a = st.alpha;
            }
            // Frame 5 releases cleanly to pure TELE at target 8.0x
            f_dual.wide.seq = 7U;
            f_dual.tele.seq = 5U;
            auto s_done = zf.StepFrameTransition(f_dual);
            REQUIRE(!s_done.forced_fusion && s_done.alpha >= 0.999f);
            REQUIRE(std::fabs(s_done.render_zoom - 8.0f) < 1e-3f);

            // Reverse 8.0x -> 1.0x must also execute 4 monotonically decreasing FUSION frames!
            REQUIRE(CAM_SUCCEEDED(zf.SetZoomRatio(1.0f)));
            float prev_rev = 1.0f;
            for (uint64_t step = 0; step < 4U; ++step) {
                f_dual.wide.seq = 8U + step;
                f_dual.tele.seq = 6U + step;
                auto st = zf.StepFrameTransition(f_dual);
                REQUIRE(st.forced_fusion);
                REQUIRE(st.alpha < prev_rev && st.alpha > 0.01f && st.alpha < 0.99f);
                prev_rev = st.alpha;
            }
            f_dual.wide.seq = 12U;
            f_dual.tele.seq = 10U;
            auto s_rev_done = zf.StepFrameTransition(f_dual);
            REQUIRE(!s_rev_done.forced_fusion && s_rev_done.alpha <= 0.001f);
            REQUIRE(std::fabs(s_rev_done.render_zoom - 1.0f) < 1e-3f);
        }

        // 62e. Standby memory slimming: ZoomSatController, ColorShadingCorrector, PhotoCaptureService & PreviewPool
        {
            // PreviewFrameBufferPool bounded trim (5 -> 2 -> 0)
            auto p_pool = std::make_shared<cam::application::PreviewFrameBufferPool>(5U);
            {
                std::vector<std::shared_ptr<cam::application::LocalPreviewFrame>> held;
                for (int i = 0; i < 5; ++i) {
                    auto f = p_pool->Acquire();
                    p_pool->PrepareBuffer(*f, 64U * 64U * 3U);
                    held.push_back(std::move(f));
                }
            }
            REQUIRE(p_pool->PooledCount() == 5U);
            p_pool->TrimIdleBuffers(2U);
            REQUIRE(p_pool->PooledCount() == 2U);
            p_pool->ReleaseIdleBuffers();
            REQUIRE(p_pool->PooledCount() == 0U);
            p_pool->Shutdown();

            // ZoomSatController::ReleaseTransientScratch reclaims all scratch cleanly
            cam::application::ZoomSatController zmem;
            zmem.SetSmoothDurationMs(0U);
            zmem.SetCooldownMs(2500U);
            cam::domain::SyncedDualFrame fmem{};
            fmem.wide.valid = true;
            fmem.wide.format = cam::domain::PixelFormat::NV12;
            fmem.wide.width = 1280; fmem.wide.height = 720;
            fmem.wide.stride = 1280; fmem.wide.uv_stride = 1280;
            fmem.wide.seq = 1;
            fmem.wide.data.assign(1280U * 720U * 3U / 2U, 120U);
            fmem.tele = fmem.wide;
            fmem.tele.camera_id = cam::domain::CameraId::TELE;
            cv::Mat bgr_mem(720, 1280, CV_8UC3);
            REQUIRE(CAM_SUCCEEDED(zmem.SetZoomRatio(2.65f)));
            REQUIRE(CAM_SUCCEEDED(zmem.RenderZoomFrame(fmem, 1280, 720, bgr_mem)));
            REQUIRE(zmem.GetScratchCapacityBytes() > 0U);
            zmem.ReleaseTransientScratch(true);
            REQUIRE(zmem.GetScratchCapacityBytes() == 0U);

            // ColorShadingCorrector::ReleaseExpandedCache + PhotoCaptureService::ReleaseIdleScratch
            cam::application::ColorShadingCorrector lsc("/tmp/nonexistent_lsc_item14.txt");
            lsc.ReleaseExpandedCache();
            REQUIRE(lsc.GetExpandedCacheBytes() == 0U);

            cam::application::PhotoCaptureService photo("/tmp/cam_test_photo_item14");
            photo.ReleaseIdleScratch();
            REQUIRE(photo.GetScratchCapacityBytes() == 0U);
        }

        // 63. Item 14 Fix 2: VI5 HW TSC SOF alignment + Compact MADV_DONTNEED HDR scratch
        {
            // 63a. LibArgusSource::SelectPreferredSofTimestampUs eliminates legacy SW timestamp jitter
            bool used_tsc = false;
            const uint64_t w_tsc_ns = 90000000000000ULL;           // 90,000,000 ms
            const uint64_t t_tsc_ns = w_tsc_ns + 5890000ULL;       // exact +5.89ms hardware crystal phase
            const uint64_t w_legacy_ns = 50000000000000ULL;        // different epoch (CLOCK_MONOTONIC)
            const uint64_t t_legacy_jitter_ns = w_legacy_ns + 15950000ULL;  // +10.06ms scheduling jitter!

            const uint64_t w_sof_us = cam::adapters::outbound::LibArgusSource::SelectPreferredSofTimestampUs(
                true, w_tsc_ns, w_legacy_ns, 999999ULL, false, 0ULL, 16666667ULL, &used_tsc);
            REQUIRE(used_tsc);
            REQUIRE(w_sof_us == (w_tsc_ns / 1000ULL));

            const uint64_t t_sof_us = cam::adapters::outbound::LibArgusSource::SelectPreferredSofTimestampUs(
                true, t_tsc_ns, t_legacy_jitter_ns, 999999ULL, false, 0ULL, 16666667ULL, &used_tsc);
            REQUIRE(used_tsc);
            REQUIRE(t_sof_us == (t_tsc_ns / 1000ULL));
            REQUIRE(static_cast<int64_t>(t_sof_us - w_sof_us) == 5890LL);  // stays +5.89ms (<< 12ms!)

            // Single missing TSC frame mid-stream MUST extrapolate within TSC epoch (never mix monotonic!)
            const uint64_t t_extrap_us = cam::adapters::outbound::LibArgusSource::SelectPreferredSofTimestampUs(
                true, 0ULL, t_legacy_jitter_ns, 999999ULL, true, t_sof_us, 16666667ULL, &used_tsc);
            REQUIRE(used_tsc);
            REQUIRE(t_extrap_us == t_sof_us + 16666ULL);

            // When TSC extension is unavailable, fall back cleanly to legacy sensor_ts -> eof_us
            const uint64_t leg_us = cam::adapters::outbound::LibArgusSource::SelectPreferredSofTimestampUs(
                false, w_tsc_ns, w_legacy_ns, 123456ULL, false, 0ULL, 16666667ULL, &used_tsc);
            REQUIRE(!used_tsc);
            REQUIRE(leg_us == (w_legacy_ns / 1000ULL));

            const uint64_t fb_us = cam::adapters::outbound::LibArgusSource::SelectPreferredSofTimestampUs(
                false, 0ULL, 0ULL, 123456ULL, false, 0ULL, 16666667ULL, &used_tsc);
            REQUIRE(!used_tsc);
            REQUIRE(fb_us == 123456ULL);

            // 63b. TransientPageSlab kernel page-table eviction via mincore() + VA reuse
            cam::core::TransientPageSlab slab;
            constexpr size_t kSlabBytes = 2U * 1024U * 1024U;
            REQUIRE(slab.resize(kSlabBytes));
            REQUIRE(slab.data() != nullptr);
            REQUIRE(slab.capacity() >= kSlabBytes);
            REQUIRE(slab.resident_bytes() == slab.capacity());
            std::memset(slab.data(), 0x5A, kSlabBytes);
            const size_t pages_before = cam::core::TransientPageSlab::CountResidentPages(slab.data(), slab.capacity());
            REQUIRE(pages_before > 0U);
            const uint8_t* ptr_before = slab.data();
            const size_t cap_before = slab.capacity();

            REQUIRE(slab.DontNeed());
            REQUIRE(slab.resident_bytes() == 0U);
            REQUIRE(slab.data() == ptr_before);
            REQUIRE(slab.capacity() == cap_before);
            const size_t pages_after = cam::core::TransientPageSlab::CountResidentPages(slab.data(), slab.capacity());
            REQUIRE(pages_after == 0U);

            // Reuse warm VA mapping with 0 reallocs
            REQUIRE(slab.resize(kSlabBytes));
            REQUIRE(slab.data() == ptr_before);
            REQUIRE(slab.capacity() == cap_before);
            slab.Release();
            REQUIRE(slab.capacity() == 0U && slab.empty());

            // 63c. Compact MertensScratch slab (<= 14.5 MiB @ 1280x720x3) + immediate post-HDR reclaim
            {
                const int W = 1280, H = 720;
                cv::Mat ev_neg(H, W, CV_8UC3, cv::Scalar(15, 15, 15));
                cv::Mat ev_zero(H, W, CV_8UC3, cv::Scalar(70, 70, 70));
                cv::Mat ev_pos(H, W, CV_8UC3, cv::Scalar(155, 155, 155));
                cv::rectangle(ev_neg, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(140, 150, 160), cv::FILLED);
                cv::rectangle(ev_zero, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(255, 255, 255), cv::FILLED);
                cv::rectangle(ev_pos, cv::Rect(W / 2, 0, W / 2, H), cv::Scalar(255, 255, 255), cv::FILLED);
                cam::application::PhotoCaptureService::MertensScratch ms;
                cv::Mat out;
                REQUIRE(CAM_SUCCEEDED(cam::application::PhotoCaptureService::FuseMertensFastWithScratch(
                    {ev_neg, ev_pos, ev_zero}, out, ms)));
                // Disjoint Stage 2/3 overlay keeps slab <= 14.5 MiB (down from ~17.2 MiB)
                REQUIRE(ms.slab.capacity() <= (14U * 1024U * 1024U + 512U * 1024U));
                const cv::Scalar lm = cv::mean(out(cv::Rect(80, 180, 200, 200)));
                const cv::Scalar rm = cv::mean(out(cv::Rect(W / 2 + 80, 180, 200, 200)));
                REQUIRE(lm[1] > 85.0);
                REQUIRE(rm[1] < 225.0 && rm[1] > 100.0);
                ms.DontNeed();
                REQUIRE(ms.slab.resident_bytes() == 0U);
                REQUIRE(cam::core::TransientPageSlab::CountResidentPages(ms.slab.data(), ms.slab.capacity()) == 0U);
                ms.Release();
                REQUIRE(ms.slab.capacity() == 0U);
            }

            // 63d. PhotoCaptureService 720p HDR capture drops resident scratch to 0B immediately after return
            {
                struct Mock720pAebSource final : public cam::ports::ICameraSource {
                    CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
                    CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
                    CamResult Close() override { return CAM_RESULT_SUCCESS; }
                    bool IsOpen() const override { return true; }
                    bool SupportsStillStream() const override { return true; }
                    CamResult CaptureAebBurst(const std::vector<float>& evs,
                                              std::vector<cam::domain::FrameBuffer>& out_frames,
                                              uint32_t) override {
                        out_frames.clear();
                        const uint8_t yvals[3] = {40, 190, 110};
                        for (size_t i = 0; i < evs.size(); ++i) {
                            cam::domain::FrameBuffer fb{};
                            fb.valid = true;
                            fb.camera_id = cam::domain::CameraId::WIDE;
                            fb.format = cam::domain::PixelFormat::NV12;
                            fb.width = 1280;
                            fb.height = 720;
                            fb.stride = 1280;
                            fb.uv_stride = 1280;
                            fb.seq = i + 1;
                            fb.data.assign(1280U * 720U * 3U / 2U, yvals[i % 3]);
                            std::memset(fb.data.data() + 1280U * 720U, 128, 1280U * 720U / 2U);
                            out_frames.push_back(std::move(fb));
                        }
                        return CAM_RESULT_SUCCESS;
                    }
                };

                const std::string tmp_dir = "/tmp/cam_test_item14_fix2_hdr";
                std::error_code ec;
                std::filesystem::remove_all(tmp_dir, ec);
                cam::application::PhotoCaptureService pcs(tmp_dir);
                REQUIRE(CAM_SUCCEEDED(pcs.Start()));
                // Start() pre-reserves demand-paged 720p VA ranges (0 slab physical pages!)
                const size_t cap_after_start = pcs.GetScratchCapacityBytes();
                REQUIRE(cap_after_start >= 25U * 1024U * 1024U);
                REQUIRE(pcs.GetResidentSlabBytes() == 0U);
                auto src = std::make_shared<Mock720pAebSource>();
                cam::domain::PhotoCaptureStatus st{};
                REQUIRE(CAM_SUCCEEDED(pcs.TriggerCapture(
                    cam::domain::PhotoMode::HDR, false, cam::domain::SceneDecision::BACKLIGHT, {},
                    src, nullptr, true, st, cam::domain::CameraId::WIDE, nullptr)));
                REQUIRE(st.executed_mode == "HDR_AEB");
                REQUIRE(st.aeb_frames_used == 3);
                REQUIRE(!st.jpeg_path.empty() && std::filesystem::exists(st.jpeg_path));
                // VA mappings stay warm without runtime remapping while physical slab pages == 0!
                REQUIRE(pcs.GetScratchCapacityBytes() >= cap_after_start);
                REQUIRE(pcs.GetResidentSlabBytes() == 0U);
                // ReleaseIdleScratch() evicts physical pages via MADV_DONTNEED while preserving VA
                // (no runtime munmap/mmap on nice +5 CHI_PhotoWorker); Stop() unmaps cleanly.
                pcs.ReleaseIdleScratch();
                REQUIRE(pcs.GetScratchCapacityBytes() >= cap_after_start);
                REQUIRE(pcs.GetResidentSlabBytes() == 0U);
                REQUIRE(CAM_SUCCEEDED(pcs.Stop()));
                REQUIRE(pcs.GetScratchCapacityBytes() == 0U);
                REQUIRE(pcs.GetResidentScratchBytes() == 0U);
                std::filesystem::remove_all(tmp_dir, ec);
            }
        }

        // 64. Item 14 Fix 3 regressions:
        //     64a: TransientPageSlab::Reserve() 0-page VA reservation + zero-remap reuse across DontNeed
        //     64b: ThreeASyncController SetMode/ComputeMasterAeFast/GetStats concurrent race guard
        //     64c: ZoomSatController monotonic forced-fusion + post-fusion smooth ramp (no 1-frame teleport)
        {
            // 64a. TransientPageSlab::Reserve() maps VA with 0 resident pages and avoids remaps
            {
                cam::core::TransientPageSlab slab;
                constexpr size_t kResBytes = 3U * 1024U * 1024U;
                REQUIRE(slab.Reserve(kResBytes));
                REQUIRE(slab.data() != nullptr);
                REQUIRE(slab.capacity() >= kResBytes);
                REQUIRE(slab.empty());
                REQUIRE(slab.resident_bytes() == 0U);
                REQUIRE(cam::core::TransientPageSlab::CountResidentPages(slab.data(), slab.capacity()) == 0U);

                const uint8_t* va_base = slab.data();
                const size_t va_cap = slab.capacity();
                REQUIRE(slab.resize(2764800U));
                REQUIRE(slab.data() == va_base);
                REQUIRE(slab.capacity() == va_cap);
                std::memset(slab.data(), 0x3C, 2764800U);
                REQUIRE(cam::core::TransientPageSlab::CountResidentPages(slab.data(), slab.capacity()) > 0U);

                REQUIRE(slab.DontNeed());
                REQUIRE(slab.data() == va_base);
                REQUIRE(slab.capacity() == va_cap);
                REQUIRE(slab.resident_bytes() == 0U);
                REQUIRE(cam::core::TransientPageSlab::CountResidentPages(slab.data(), slab.capacity()) == 0U);

                // Subsequent capture reuses exact same VA with zero mmap
                REQUIRE(slab.resize(2764800U));
                REQUIRE(slab.data() == va_base);
                slab.Release();
                REQUIRE(slab.capacity() == 0U && slab.data() == nullptr);
            }

            // 64b. ThreeASyncController concurrent SetMode() + ComputeMasterAeFast() + GetStats()
            //      must NEVER revert stats_.mode to a stale pre-sample mode snapshot
            {
                struct Mock3ASource final : public cam::ports::ICameraSource {
                    CamResult Open(const cam::domain::CameraProfile&) override { return CAM_RESULT_SUCCESS; }
                    CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_TIMEOUT; }
                    CamResult Close() override { return CAM_RESULT_SUCCESS; }
                    bool IsOpen() const override { return true; }
                    bool Supports3AControl() const override { return true; }
                    CamResult Apply3AControl(const cam::domain::Sensor3AControl&) override {
                        return CAM_RESULT_SUCCESS;
                    }
                };

                auto slave = std::make_shared<Mock3ASource>();
                cam::application::ThreeASyncController ctrl(
                    slave, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);

                cam::domain::SyncedDualFrame f{};
                f.wide.valid = true;
                f.wide.camera_id = cam::domain::CameraId::WIDE;
                f.wide.format = cam::domain::PixelFormat::NV12;
                f.wide.width = 640;
                f.wide.height = 360;
                f.wide.stride = 640;
                f.wide.uv_stride = 640;
                f.wide.seq = 1;
                f.wide.data.assign(640U * 360U * 3U / 2U, 128U);
                f.wide.meta.exposure_ns = 10000000ULL;
                f.wide.meta.analog_gain = 4.0f;
                f.wide.meta.isp_digital_gain = 1.0f;
                f.wide.meta.awb_valid = true;
                f.wide.meta.awb_gains[0] = 1.6f;
                f.wide.meta.awb_gains[1] = 1.0f;
                f.wide.meta.awb_gains[2] = 1.0f;
                f.wide.meta.awb_gains[3] = 1.5f;
                f.tele = f.wide;
                f.tele.camera_id = cam::domain::CameraId::TELE;

                std::atomic<bool> stop_worker{false};
                std::thread ae_worker([&]() {
                    cam::application::ThreeASyncDecision dec{};
                    cam::application::ThreeAAeStageState stg{};
                    while (!stop_worker.load(std::memory_order_relaxed)) {
                        (void)ctrl.ComputeMasterAeFast(f, dec, stg, nullptr, nullptr);
                    }
                });

                const cam::domain::ThreeASyncMode seq[3] = {
                    cam::domain::ThreeASyncMode::MASTER_SLAVE_AE,
                    cam::domain::ThreeASyncMode::OFF,
                    cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL,
                };
                for (int iter = 0; iter < 400; ++iter) {
                    const auto target = seq[iter % 3];
                    REQUIRE(CAM_SUCCEEDED(ctrl.SetMode(target)));
                    const auto st = ctrl.GetStats();
                    REQUIRE(st.mode == target);
                    REQUIRE(ctrl.GetMode() == target);
                }
                stop_worker.store(true, std::memory_order_relaxed);
                ae_worker.join();
            }

            // 64c. ZoomSatController rapid 1.0x -> 8.0x -> 1.0x with smooth=180ms & 4-frame fusion:
            //      no backward zoom jerk on forced-fusion entry and no single-frame post-fusion teleport!
            {
                cam::application::ZoomSatController zc;
                zc.SetMaxZoom(8.0f);
                zc.SetDefaultOpticalScale(2.45f);
                zc.SetSmoothDurationMs(180U);
                zc.SetMinFusionFrames(4U);

                auto make_nv12 = [](cam::domain::CameraId cid, uint64_t seq) {
                    cam::domain::FrameBuffer fb{};
                    fb.valid = true;
                    fb.camera_id = cid;
                    fb.seq = seq;
                    fb.format = cam::domain::PixelFormat::NV12;
                    fb.width = 160;
                    fb.height = 90;
                    fb.stride = 160;
                    fb.uv_stride = 160;
                    fb.data.assign(160U * 90U * 3U / 2U, 128U);
                    return fb;
                };

                cam::domain::SyncedDualFrame fd{};
                fd.wide = make_nv12(cam::domain::CameraId::WIDE, 1);
                fd.tele = make_nv12(cam::domain::CameraId::TELE, 1);
                REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(1.0f)));
                auto s_init = zc.StepFrameTransition(fd);
                REQUIRE(s_init.alpha <= 0.001f);

                auto run_sweep = [&](float target_z, bool expect_up) {
                    REQUIRE(CAM_SUCCEEDED(zc.SetZoomRatio(target_z)));
                    float prev_z = s_init.render_zoom;
                    float max_ratio = 1.0f;
                    int fusion_frames = 0;
                    uint64_t seq_base = fd.wide.seq;
                    for (int k = 1; k <= 18; ++k) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(16));
                        fd.wide.seq = seq_base + static_cast<uint64_t>(k);
                        fd.tele.seq = seq_base + static_cast<uint64_t>(k);
                        const auto st = zc.StepFrameTransition(fd);
                        if (st.alpha > 0.001f && st.alpha < 0.999f) {
                            ++fusion_frames;
                        }
                        if (k > 1) {
                            // Strictly monotonic (no backward zoom jerk!)
                            if (expect_up) {
                                REQUIRE(st.render_zoom + 1e-3f >= prev_z);
                            } else {
                                REQUIRE(st.render_zoom <= prev_z + 1e-3f);
                            }
                            const float ratio = (st.render_zoom >= prev_z)
                                                    ? (st.render_zoom / std::max(0.1f, prev_z))
                                                    : (prev_z / std::max(0.1f, st.render_zoom));
                            max_ratio = std::max(max_ratio, ratio);
                        }
                        prev_z = st.render_zoom;
                        s_init = st;
                    }
                    REQUIRE(fusion_frames >= 4);
                    // Post-fusion re-anchor eliminates 2.81x->7.75x (2.76x) / 2.49x->1.00x (2.49x) teleports!
                    REQUIRE(max_ratio <= 1.55f);
                    REQUIRE(std::fabs(prev_z - target_z) < 0.05f);
                };

                run_sweep(8.0f, true);
                run_sweep(1.0f, false);
            }
        }

        // 65. Item 14 Fix 4: non-lighting concurrency regressions
        //     (a) Async LogManager non-blocking enqueue & urgent WARN flush + ApplySlaveControl unlocked log
        //     (b) /zoom (HandleZoomRequest / SetZoomRatio) decoupled from slow Standby Open & slow 3A IPC
        //     (c) StepFrameTransition per-frame memo prevents StreamDispatch vs RenderZoomFrame double-step
        {
            // 65a. Async LogManager + ApplySlaveControl unlocked logging
            {
                const std::string tmp_log_dir = "/tmp/cam_test_item14_fix4_logs";
                std::error_code ec;
                std::filesystem::remove_all(tmp_log_dir, ec);
                auto& lm = cam::LogManager::Instance();
                const uint32_t prev_mask = lm.GetUmdMask();
                REQUIRE(CAM_SUCCEEDED(lm.InitFileLogging(tmp_log_dir, false)));
                REQUIRE(lm.IsAsyncWriterActive());
                lm.SetUmdMask(UMD_LOG_DEFAULT);

                std::atomic<uint64_t> max_call_us{0};
                auto worker_fn = [&](int wid) {
                    for (int i = 0; i < 150; ++i) {
                        const auto t0 = std::chrono::steady_clock::now();
                        if ((i % 15) == 0) {
                            UMD_LOG_WARN(UMD_LOG_SYNC, "fix4_warn_w%d_i%d", wid, i);
                        } else {
                            UMD_LOG(UMD_LOG_3A_SYNC, "fix4_info_w%d_i%d", wid, i);
                        }
                        const uint64_t dt_us = static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0).count());
                        uint64_t cur = max_call_us.load(std::memory_order_relaxed);
                        while (dt_us > cur && !max_call_us.compare_exchange_weak(
                                                  cur, dt_us, std::memory_order_relaxed)) {
                        }
                    }
                };
                std::thread t1(worker_fn, 1);
                std::thread t2(worker_fn, 2);
                std::thread t3(worker_fn, 3);
                t1.join();
                t2.join();
                t3.join();

                const std::string log_path = lm.GetUmdLogPath();  // flushes async queue
                lm.SetUmdMask(prev_mask);
                lm.CloseFiles();
                REQUIRE(!lm.IsAsyncWriterActive());

                std::ifstream ifs(log_path);
                REQUIRE(ifs.good());
                std::string content((std::istreambuf_iterator<char>(ifs)),
                                    std::istreambuf_iterator<char>());
                // Every urgent WARN anchor across all 3 concurrent threads must be durably written
                for (int w = 1; w <= 3; ++w) {
                    for (int i = 0; i < 150; i += 15) {
                        const std::string tok = "fix4_warn_w" + std::to_string(w) + "_i" + std::to_string(i);
                        REQUIRE(content.find(tok) != std::string::npos);
                    }
                }
                std::filesystem::remove_all(tmp_log_dir, ec);
            }

            // 65b. /zoom HTTP handler & SetZoomRatio remain <15ms even while Tele Standby Open (100ms)
            //      and Slave3AIpc Apply3AControl (60ms) are blocked in background threads
            {
                struct SlowWakeAnd3ASource final : public cam::ports::ICameraSource {
                    bool is_tele{false};
                    std::atomic<bool> open{false};
                    std::atomic<bool> in_open{false};
                    std::atomic<int> open_calls{0};
                    std::atomic<int> apply_calls{0};
                    std::atomic<uint64_t> seq{0};
                    cam::domain::CameraProfile prof{};

                    explicit SlowWakeAnd3ASource(bool tele) : is_tele(tele) {}

                    CamResult Open(const cam::domain::CameraProfile& p) override {
                        prof = p;
                        open_calls.fetch_add(1, std::memory_order_relaxed);
                        if (is_tele) {
                            in_open.store(true, std::memory_order_release);
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                            in_open.store(false, std::memory_order_release);
                        }
                        open.store(true, std::memory_order_release);
                        return CAM_RESULT_SUCCESS;
                    }
                    CamResult Close() override {
                        open.store(false, std::memory_order_release);
                        return CAM_RESULT_SUCCESS;
                    }
                    bool IsOpen() const override { return open.load(std::memory_order_acquire); }
                    CamResult ReadFrame(cam::domain::FrameBuffer& out_frame) override {
                        if (!open.load(std::memory_order_acquire)) return CAM_RESULT_E_NOT_READY;
                        std::this_thread::sleep_for(std::chrono::milliseconds(8));
                        const uint64_t s = seq.fetch_add(1, std::memory_order_relaxed) + 1ULL;
                        out_frame = cam::domain::FrameBuffer{};
                        out_frame.valid = true;
                        out_frame.camera_id = prof.id;
                        out_frame.seq = s;
                        out_frame.width = 160;
                        out_frame.height = 90;
                        out_frame.stride = 160;
                        out_frame.uv_stride = 160;
                        out_frame.format = cam::domain::PixelFormat::NV12;
                        out_frame.data.assign(160U * 90U * 3U / 2U, 128U);
                        const uint64_t now_us = static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count());
                        out_frame.sof_ts_us = now_us;
                        out_frame.eof_ts_us = now_us;
                        out_frame.meta.exposure_ns = 10000000ULL;
                        out_frame.meta.analog_gain = 2.0f;
                        out_frame.meta.isp_digital_gain = 1.0f;
                        out_frame.meta.awb_valid = true;
                        out_frame.meta.awb_gains[0] = 1.5f;
                        out_frame.meta.awb_gains[1] = 1.0f;
                        out_frame.meta.awb_gains[2] = 1.0f;
                        out_frame.meta.awb_gains[3] = 1.5f;
                        return CAM_RESULT_SUCCESS;
                    }
                    bool Supports3AControl() const override { return is_tele; }
                    CamResult Apply3AControl(const cam::domain::Sensor3AControl&) override {
                        apply_calls.fetch_add(1, std::memory_order_relaxed);
                        std::this_thread::sleep_for(std::chrono::milliseconds(60));
                        return CAM_RESULT_SUCCESS;
                    }
                };

                auto w_src = std::make_shared<SlowWakeAnd3ASource>(false);
                auto t_src = std::make_shared<SlowWakeAnd3ASource>(true);
                auto cfg_z = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
                    "/tmp/cam_test_zoom_nonblock_cfg.txt");
                cam::application::DualCameraService svc_z(
                    w_src, t_src, cfg_z, std::make_shared<MockKmdControl>(),
                    std::make_shared<MockComposer>(), "/tmp/cam_test_zoom_nonblock", 4);
                cam::domain::CameraProfile wp_z{cam::domain::CameraId::WIDE, 0, 160, 90, 60, "WIDE"};
                cam::domain::CameraProfile tp_z{cam::domain::CameraId::TELE, 1, 160, 90, 60, "TELE"};
                REQUIRE(CAM_SUCCEEDED(svc_z.Initialize(wp_z, tp_z)));
                REQUIRE(CAM_SUCCEEDED(svc_z.SetSatPowerSave(true)));
                REQUIRE(CAM_SUCCEEDED(svc_z.Start()));

                // Trigger Tele wake (100ms Open in CHI_PowerCtrl) via /zoom?ratio=2.30,
                // then fire rapid /zoom queries while Open() & Apply3AControl(60ms) run in background!
                double max_zoom_ms = 0.0;
                const char* zoom_paths[] = {
                    "/zoom?ratio=2.30",
                    "/zoom?ratio=4.00",
                    "/zoom?ratio=6.00",
                    "/zoom?ratio=8.00",
                    "/zoom?ratio=1.00",
                };
                for (const char* p : zoom_paths) {
                    std::string body;
                    const auto t0 = std::chrono::steady_clock::now();
                    cam::adapters::inbound::HttpMjpegServer::HandleZoomRequest(svc_z, p, body);
                    const double dt_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                    max_zoom_ms = std::max(max_zoom_ms, dt_ms);
                    REQUIRE(body.find("\"targetZoom\":") != std::string::npos);
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                REQUIRE(max_zoom_ms < 15.0);
                REQUIRE(CAM_SUCCEEDED(svc_z.Stop()));
            }

            // 65c. StepFrameTransition per-frame memo prevents StreamDispatch (DRQ prio 6) vs
            //      lagging RenderZoomFrame (CHI_PrevRender prio 4) double-stepping or early fusion exit!
            {
                cam::application::ZoomSatController zm;
                zm.SetMaxZoom(8.0f);
                zm.SetDefaultOpticalScale(2.45f);
                zm.SetSmoothDurationMs(0U);
                zm.SetMinFusionFrames(4U);

                auto make_pair = [](uint64_t w_seq, uint64_t t_seq) {
                    cam::domain::SyncedDualFrame f{};
                    auto fill = [](cam::domain::FrameBuffer& fb, cam::domain::CameraId cid, uint64_t s) {
                        fb.valid = true;
                        fb.camera_id = cid;
                        fb.seq = s;
                        fb.format = cam::domain::PixelFormat::NV12;
                        fb.width = 64;
                        fb.height = 36;
                        fb.stride = 64;
                        fb.uv_stride = 64;
                        fb.data.assign(64U * 36U * 3U / 2U, 128U);
                    };
                    fill(f.wide, cam::domain::CameraId::WIDE, w_seq);
                    fill(f.tele, cam::domain::CameraId::TELE, t_seq);
                    return f;
                };

                // Anchor at pure TELE (8.0x), then jump to 1.0x (triggers 4 forced-fusion frames)
                REQUIRE(CAM_SUCCEEDED(zm.SetZoomRatio(8.0f)));
                auto f_anchor = make_pair(100, 50);
                auto s_anchor = zm.StepFrameTransition(f_anchor);
                REQUIRE(!s_anchor.forced_fusion && s_anchor.alpha >= 0.999f);

                REQUIRE(CAM_SUCCEEDED(zm.SetZoomRatio(1.0f)));
                // Simulate StreamDispatch stepping frames 101..105 (4 fusion frames + exit on 105),
                // interleaved with lagging RenderZoomFrame replaying frames 101..104 behind by 1-2 frames!
                std::vector<cam::application::ZoomSatController::TransitionStep> sd_steps;
                auto f101 = make_pair(101, 51);
                auto f102 = make_pair(102, 52);
                auto f103 = make_pair(103, 53);
                auto f104 = make_pair(104, 54);
                auto f105 = make_pair(105, 55);

                sd_steps.push_back(zm.StepFrameTransition(f101));  // step 1
                sd_steps.push_back(zm.StepFrameTransition(f102));  // step 2 (ahead of renderer!)
                // Renderer renders lagging f101 AFTER StreamDispatch already stepped f102!
                auto r101 = zm.StepFrameTransition(f101);
                REQUIRE(r101.forced_fusion == sd_steps[0].forced_fusion);
                REQUIRE(std::fabs(r101.alpha - sd_steps[0].alpha) < 1e-5f);
                REQUIRE(std::fabs(r101.render_zoom - sd_steps[0].render_zoom) < 1e-5f);

                sd_steps.push_back(zm.StepFrameTransition(f103));  // step 3 (must NOT be corrupted by r101!)
                sd_steps.push_back(zm.StepFrameTransition(f104));  // step 4
                sd_steps.push_back(zm.StepFrameTransition(f105));  // exit -> pure WIDE

                // Verify all 4 StreamDispatch steps were exact monotonic forced-fusion frames, exit on #5
                for (int k = 0; k < 4; ++k) {
                    REQUIRE(sd_steps[k].forced_fusion);
                    REQUIRE(sd_steps[k].alpha > 0.01f && sd_steps[k].alpha < 0.99f);
                    if (k > 0) {
                        REQUIRE(sd_steps[k].alpha < sd_steps[k - 1].alpha);
                    }
                }
                REQUIRE(!sd_steps[4].forced_fusion && sd_steps[4].alpha <= 0.001f);

                // Renderer renders lagging f104 AFTER StreamDispatch already exited fusion on f105!
                // Must still return exact f104 FUSION step (NOT f105's pure WIDE)!
                auto r104 = zm.StepFrameTransition(f104);
                REQUIRE(r104.forced_fusion);
                REQUIRE(std::fabs(r104.alpha - sd_steps[3].alpha) < 1e-5f);
                REQUIRE(std::fabs(r104.render_zoom - sd_steps[3].render_zoom) < 1e-5f);

                // Even an old frame evicted from 8-slot memo (lag=10) must NOT advance/corrupt state!
                auto f_old = make_pair(95, 45);
                auto r_old = zm.StepFrameTransition(f_old);
                REQUIRE(!r_old.forced_fusion);
                auto f106 = make_pair(106, 56);
                auto s106 = zm.StepFrameTransition(f106);
                REQUIRE(!s106.forced_fusion && s106.alpha <= 0.001f);
            }
        }
    }

    // 66. PR1: Pure-C11 cam_sdk.h ABI parity + Async Stop Finalization (Nv12VideoRecorder & DualCameraService)
    {
        // 66a. Verify cam_sdk.h enum/status numeric parity with cam_result.h & RecordingState
        static_assert(CAM_SDK_OK == static_cast<int>(CAM_RESULT_SUCCESS), "CAM_SDK_OK mismatch");
        static_assert(CAM_SDK_E_BUSY == static_cast<int>(CAM_RESULT_E_BUSY), "CAM_SDK_E_BUSY mismatch");
        static_assert(CAM_SDK_E_DEGRADED == static_cast<int>(CAM_RESULT_E_DEGRADED), "CAM_SDK_E_DEGRADED mismatch");
        static_assert(CAM_SDK_SCENE_NOT_MATCHED == static_cast<int>(CAM_RESULT_SCENE_NOT_MATCHED),
                      "CAM_SDK_SCENE_NOT_MATCHED mismatch");
        static_assert(CAM_SDK_REC_IDLE == static_cast<int>(cam::application::RecordingState::IDLE),
                      "CAM_SDK_REC_IDLE mismatch");
        static_assert(CAM_SDK_REC_RECORDING == static_cast<int>(cam::application::RecordingState::RECORDING),
                      "CAM_SDK_REC_RECORDING mismatch");
        static_assert(CAM_SDK_REC_FINALIZING == static_cast<int>(cam::application::RecordingState::FINALIZING),
                      "CAM_SDK_REC_FINALIZING mismatch");
        static_assert(CAM_SDK_ABI_VERSION == ((0u << 16) | 1u), "CAM_SDK_ABI_VERSION mismatch");
        cam_sdk_config_t sdk_cfg{};
        sdk_cfg.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_config_t));
        sdk_cfg.abi_version = CAM_SDK_ABI_VERSION;
        REQUIRE(sdk_cfg.struct_size > 0U);
        REQUIRE(sizeof(cam_sdk_frame_t) > 0U);
        REQUIRE(sizeof(cam_sdk_stats_t) > 0U);

        // 66b. Standalone Nv12VideoRecorder async Stop() returns immediately, finalizes on background
        //      thread, supports restart after IDLE, and safely joins inside ~Nv12VideoRecorder()!
        const std::string async_dir = "/tmp/cam_test_pr1_async_stop";
        std::error_code ec;
        std::filesystem::remove_all(async_dir, ec);
        constexpr int kW = 160;
        constexpr int kH = 90;
        constexpr size_t kFrameBytes = static_cast<size_t>(kW) * kH * 3U / 2U;
        cam::domain::FrameBuffer fb_w{};
        fb_w.valid = true;
        fb_w.format = cam::domain::PixelFormat::NV12;
        fb_w.width = kW;
        fb_w.height = kH;
        fb_w.stride = kW;
        fb_w.uv_stride = kW;
        fb_w.data.assign(kFrameBytes, 128U);
        cam::domain::FrameBuffer fb_t = fb_w;

        std::string pfx2;
        {
            cam::adapters::outbound::Nv12VideoRecorder rec;
            REQUIRE(rec.GetState() == cam::adapters::outbound::Nv12VideoRecorder::State::IDLE);
            REQUIRE(CAM_SUCCEEDED(rec.Start(async_dir, kW, kH, 60)));
            REQUIRE(rec.IsRecording());
            for (int i = 0; i < 12; ++i) {
                REQUIRE(CAM_SUCCEEDED(rec.WriteFrames(fb_w, fb_t)));
            }
            const std::string pfx1 = rec.GetOutputPrefix();
            const auto t0 = std::chrono::steady_clock::now();
            REQUIRE(CAM_SUCCEEDED(rec.Stop()));
            const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
            REQUIRE(stop_ms < 50);
            REQUIRE(!rec.IsRecording());
            // Idempotent duplicate Stop() during FINALIZING/IDLE must succeed cleanly
            REQUIRE(CAM_SUCCEEDED(rec.Stop()));
            REQUIRE(CAM_SUCCEEDED(rec.WaitFinalized(5000)));
            REQUIRE(rec.GetState() == cam::adapters::outbound::Nv12VideoRecorder::State::IDLE);
            REQUIRE(std::filesystem::file_size(pfx1 + "_cam0_wide.nv12") == 12U * kFrameBytes);
            REQUIRE(std::filesystem::file_size(pfx1 + "_cam1_tele.nv12") == 12U * kFrameBytes);

            // Second recording left finalizing into ~Nv12VideoRecorder() must join & flush cleanly!
            std::this_thread::sleep_for(std::chrono::milliseconds(1050));  // distinct timestamp
            REQUIRE(CAM_SUCCEEDED(rec.Start(async_dir, kW, kH, 60)));
            for (int i = 0; i < 6; ++i) {
                REQUIRE(CAM_SUCCEEDED(rec.WriteFrames(fb_w, fb_t)));
            }
            pfx2 = rec.GetOutputPrefix();
            REQUIRE(CAM_SUCCEEDED(rec.Stop()));
            // Intentionally drop out of scope without calling WaitFinalized()!
        }
        REQUIRE(std::filesystem::file_size(pfx2 + "_cam0_wide.nv12") == 6U * kFrameBytes);
        REQUIRE(std::filesystem::file_size(pfx2 + "_cam1_tele.nv12") == 6U * kFrameBytes);

        // 66c. DualCameraService teardown right after non-blocking Stop of BOTH finished & dual-raw
        //      streams must cleanly join all background finalizers without leak or dangling ptr!
        class Nv12MockSource final : public cam::ports::ICameraSource {
        public:
            explicit Nv12MockSource(cam::domain::CameraId cid) : cid_(cid) {
                tmpl_.valid = true;
                tmpl_.camera_id = cid;
                tmpl_.format = cam::domain::PixelFormat::NV12;
                tmpl_.width = 1280;
                tmpl_.height = 720;
                tmpl_.stride = 1280;
                tmpl_.uv_stride = 1280;
                tmpl_.data.assign(1280U * 720U * 3U / 2U, 128U);
            }
            CamResult Open(const cam::domain::CameraProfile& p) override {
                prof_ = p;
                open_ = true;
                return CAM_RESULT_SUCCESS;
            }
            CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
                if (!open_) return CAM_RESULT_E_NOT_READY;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                out = tmpl_;
                out.camera_id = cid_;
                out.seq = ++seq_;
                out.sof_ts_us = 3000000ULL + out.seq * 16667ULL;
                out.eof_ts_us = out.sof_ts_us + 1000ULL;
                return CAM_RESULT_SUCCESS;
            }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }
        private:
            cam::domain::CameraId cid_;
            cam::domain::FrameBuffer tmpl_{};
            cam::domain::CameraProfile prof_{};
            bool open_{false};
            uint64_t seq_{0};
        };

        std::string fin_path;
        std::string raw_pfx;
        {
            auto w_src = std::make_shared<Nv12MockSource>(cam::domain::CameraId::WIDE);
            auto t_src = std::make_shared<Nv12MockSource>(cam::domain::CameraId::TELE);
            const std::string cfg_override_path =
                std::filesystem::exists("config/cam_override_settings.txt")
                    ? "config/cam_override_settings.txt"
                    : "../config/cam_override_settings.txt";
            auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_override_path);
            cam::application::DualCameraService svc_fin(
                w_src, t_src, cfg_p, std::make_shared<MockKmdControl>(),
                std::make_shared<MockComposer>(), async_dir, 4);
            cam::domain::CameraProfile wp_f{cam::domain::CameraId::WIDE, 0, 1280, 720, 60, "WIDE"};
            cam::domain::CameraProfile tp_f{cam::domain::CameraId::TELE, 1, 1280, 720, 60, "TELE"};
            REQUIRE(CAM_SUCCEEDED(svc_fin.Initialize(wp_f, tp_f)));
            REQUIRE(CAM_SUCCEEDED(svc_fin.Start()));
            REQUIRE(CAM_SUCCEEDED(svc_fin.SetPowerMode(cam::domain::SensorPowerMode::DUAL_SYNC)));
            svc_fin.SetLocalPreviewDemand(true);

            REQUIRE(CAM_SUCCEEDED(svc_fin.SetLocalPreviewRecording(true, &fin_path)));
            REQUIRE(CAM_SUCCEEDED(svc_fin.SetVideoStreamEnabled(true, &raw_pfx)));
            std::this_thread::sleep_for(std::chrono::milliseconds(180));

            const auto t_stop0 = std::chrono::steady_clock::now();
            REQUIRE(CAM_SUCCEEDED(svc_fin.SetLocalPreviewRecording(false)));
            REQUIRE(CAM_SUCCEEDED(svc_fin.SetVideoStreamEnabled(false)));
            const auto both_stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - t_stop0)
                                          .count();
            REQUIRE(both_stop_ms < 50);
            // Immediately invoke Stop() & destructor while background finalization may be in flight
            REQUIRE(CAM_SUCCEEDED(svc_fin.Stop()));
        }
        REQUIRE(!fin_path.empty());
        REQUIRE(std::filesystem::exists(fin_path));
        REQUIRE(std::filesystem::file_size(fin_path) >= 1280U * 720U * 3U / 2U);
        REQUIRE(std::filesystem::exists(fin_path + ".meta.txt"));
        REQUIRE(!raw_pfx.empty());
        REQUIRE(std::filesystem::exists(raw_pfx + "_cam0_wide.nv12"));
        REQUIRE(std::filesystem::file_size(raw_pfx + "_cam0_wide.nv12") >= 1280U * 720U * 3U / 2U);
        std::filesystem::remove_all(async_dir, ec);
    }

    // 67. Item 22: Dual-cam 3A FOV-ROI luma parity & dual-recording jitter optimizations
    {
        // 67a. ThreeASyncController: unaligned expected_fov_scale center-FOV crop + aligned [15%..85%]
        //      overlap sampling with physical stereo offset (scale=2.42, dx=+78.3, dy=-32.9)
        class Item22Mock3ASource final : public cam::ports::ICameraSource {
        public:
            CamResult Open(const cam::domain::CameraProfile& p) override { prof_ = p; open_ = true; return CAM_RESULT_SUCCESS; }
            CamResult ReadFrame(cam::domain::FrameBuffer&) override { return CAM_RESULT_E_NOT_READY; }
            CamResult Close() override { open_ = false; return CAM_RESULT_SUCCESS; }
            bool IsOpen() const override { return open_; }
            cam::domain::CameraProfile GetActiveProfile() const override { return prof_; }
            cam::domain::Sensor3ACapability Get3ACapability() const override {
                cam::domain::Sensor3ACapability c{};
                c.supports_hw_ae = true;
                c.supports_hw_awb = true;
                c.min_exp_ns = 100000ULL;
                c.max_exp_ns = 16666666ULL;
                c.min_gain = 1.0f;
                c.max_gain = 10.625f;
                c.min_isp_gain = 1.0f;
                c.max_isp_gain = 8.0f;
                return c;
            }
            CamResult Apply3AControl(const cam::domain::Sensor3AControl&) override { return CAM_RESULT_SUCCESS; }
        private:
            cam::domain::CameraProfile prof_{};
            bool open_{false};
        };

        auto make_nv12_solid = [](int w, int h, uint8_t yv, uint8_t cb = 128, uint8_t cr = 128) {
            cam::domain::FrameBuffer fb{};
            fb.valid = true;
            fb.format = cam::domain::PixelFormat::NV12;
            fb.width = w;
            fb.height = h;
            fb.stride = w;
            fb.uv_stride = w;
            const size_t y_sz = static_cast<size_t>(w) * static_cast<size_t>(h);
            fb.data.resize(y_sz + y_sz / 2U);
            std::memset(fb.data.data(), yv, y_sz);
            uint8_t* uv = fb.data.data() + y_sz;
            for (size_t i = 0; i < y_sz / 2U; i += 2U) {
                uv[i] = cb;
                uv[i + 1U] = cr;
            }
            fb.meta.exposure_ns = 10000000ULL;
            fb.meta.analog_gain = 2.0f;
            fb.meta.isp_digital_gain = 1.0f;
            return fb;
        };

        auto slave3a = std::make_shared<Item22Mock3ASource>();
        {
            // Wide has bright periphery (Y=215) + neutral center-FOV (1/2.45x box, Y=120); Tele has Y=120
            const int w = 640, h = 360;
            cam::domain::SyncedDualFrame pair{};
            pair.request_id = 1;
            pair.wide = make_nv12_solid(w, h, 215);
            pair.tele = make_nv12_solid(w, h, 120);
            const int cw = static_cast<int>(w / 2.45f);
            const int ch = static_cast<int>(h / 2.45f);
            const int x0 = (w - cw) / 2;
            const int y0 = (h - ch) / 2;
            for (int y = y0; y < y0 + ch; ++y) {
                std::memset(pair.wide.data.data() + static_cast<size_t>(y) * w + x0, 120,
                            static_cast<size_t>(cw));
            }

            // Default expected_fov_scale=1.0 samples Wide's full 70% FOV -> large negative y_delta
            cam::application::ThreeASyncController ctrl_1x(slave3a, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            cam::application::ThreeASyncDecision dec_1x{};
            REQUIRE(CAM_SUCCEEDED(ctrl_1x.ComputeMasterDecision(pair, dec_1x, nullptr)));
            REQUIRE(dec_1x.y_delta < -40.0f);

            // With expected_fov_scale=2.45, unaligned fallback scales Wide ROI to 0.70/2.45 -> matches Tele!
            cam::application::ThreeASyncController ctrl_fov(slave3a, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            ctrl_fov.SetExpectedFovScale(2.45f);
            REQUIRE(std::fabs(ctrl_fov.GetExpectedFovScale() - 2.45f) < 1e-3f);
            cam::application::ThreeASyncDecision dec_fov{};
            REQUIRE(CAM_SUCCEEDED(ctrl_fov.ComputeMasterDecision(pair, dec_fov, nullptr)));
            REQUIRE(std::fabs(dec_fov.y_delta) <= 2.0f);
        }

        {
            // Stereo-shifted alignment (scale=2.42, dx=+78.3, dy=-32.9) + dark outer 10%..15% Tele rim:
            // SampleAlignedOverlapYuv must sample Tele [15%..85%] and map to the shifted Wide pixels (Y=116),
            // ignoring both Wide's geometric center (Y=170) and Tele's outer 5% rim (Y=60).
            const int w = 1280, h = 720;
            cam::domain::SyncedDualFrame pair{};
            pair.request_id = 2;
            pair.wide = make_nv12_solid(w, h, 170);
            pair.tele = make_nv12_solid(w, h, 60);  // dark outer rim [0..15%] and [85%..100%]
            for (int y = (h * 15) / 100; y < (h * 85) / 100; ++y) {
                const int x0 = (w * 15) / 100;
                const int x1 = (w * 85) / 100;
                std::memset(pair.tele.data.data() + static_cast<size_t>(y) * w + x0, 116,
                            static_cast<size_t>(x1 - x0));
            }
            const float s = 2.42f;
            const float dx = 78.3f;
            const float dy = -32.9f;
            // Forward W->T: xt = (w/2) + s*(xw - w/2) + dx  =>  c = w/2*(1-s) + dx
            const float c = static_cast<float>(w) * 0.5f * (1.0f - s) + dx;
            const float f = static_cast<float>(h) * 0.5f * (1.0f - s) + dy;
            cam::domain::SpatialAlignment al{};
            al.valid = true;
            al.locked = true;
            al.scale = s;
            al.dx = dx;
            al.dy = dy;
            al.affine_w2t[0] = s; al.affine_w2t[1] = 0.0f; al.affine_w2t[2] = c;
            al.affine_w2t[3] = 0.0f; al.affine_w2t[4] = s; al.affine_w2t[5] = f;
            // Paint Wide pixels mapped from Tele [15%..85%] to Y=116
            const int wx0 = std::max(0, static_cast<int>(std::floor(((w * 0.15f) - c) / s)) - 2);
            const int wx1 = std::min(w, static_cast<int>(std::ceil(((w * 0.85f) - c) / s)) + 2);
            const int wy0 = std::max(0, static_cast<int>(std::floor(((h * 0.15f) - f) / s)) - 2);
            const int wy1 = std::min(h, static_cast<int>(std::ceil(((h * 0.85f) - f) / s)) + 2);
            for (int y = wy0; y < wy1; ++y) {
                std::memset(pair.wide.data.data() + static_cast<size_t>(y) * w + wx0, 116,
                            static_cast<size_t>(wx1 - wx0));
            }

            cam::application::ThreeASyncController ctrl_al(slave3a, cam::domain::ThreeASyncMode::MASTER_SLAVE_ALL);
            cam::application::ThreeASyncDecision dec_al{};
            REQUIRE(CAM_SUCCEEDED(ctrl_al.ComputeMasterDecision(pair, dec_al, &al)));
            REQUIRE(std::fabs(dec_al.y_delta) <= 2.0f);
        }

        // 67b. ColorShadingCorrector::ApplyNv12ToCopy single-pass fused NEON matches ApplyNv12PlanesInPlace
        //      bit-for-bit on both tight-stride and padded-stride NV12, without mutating src!
        {
            const int w = 320, h = 180;
            const std::string lut_tmp = "/tmp/cam_test_item22_lsc.txt";
            cam::application::ColorShadingCorrector lsc(lut_tmp);
            // Build synthetic pink-corner calibration frame
            auto cal_fb = make_nv12_solid(w, h, 160, 128, 128);
            uint8_t* uv = cal_fb.data.data() + static_cast<size_t>(w) * h;
            for (int hy = 0; hy < h / 2; ++hy) {
                const float dy = (static_cast<float>(hy) / static_cast<float>(h / 2) - 0.5f) * 2.0f;
                for (int hx = 0; hx < w / 2; ++hx) {
                    const float dx = (static_cast<float>(hx) / static_cast<float>(w / 2) - 0.5f) * 2.0f;
                    const float r2 = std::min(1.0f, dx * dx + dy * dy);
                    uv[static_cast<size_t>(hy) * w + hx * 2] = static_cast<uint8_t>(128 + static_cast<int>(10.0f * r2));
                    uv[static_cast<size_t>(hy) * w + hx * 2 + 1] = static_cast<uint8_t>(128 + static_cast<int>(24.0f * r2));
                }
            }
            REQUIRE(CAM_SUCCEEDED(lsc.CalibrateFromNv12Frames({cal_fb})));
            lsc.SetToneParams(4.5f, 1.08f, false);
            lsc.SetChromaSmoothEnabled(true);

            // Create gradient NV12 frame with both tight and padded stride variants
            auto tight_src = make_nv12_solid(w, h, 128);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    tight_src.data[static_cast<size_t>(y) * w + x] =
                        static_cast<uint8_t>(30 + ((x * 3 + y * 5) % 190));
                }
            }
            uint8_t* tuv = tight_src.data.data() + static_cast<size_t>(w) * h;
            for (int hy = 0; hy < h / 2; ++hy) {
                for (int hx = 0; hx < w / 2; ++hx) {
                    tuv[static_cast<size_t>(hy) * w + hx * 2] = static_cast<uint8_t>(110 + (hx % 36));
                    tuv[static_cast<size_t>(hy) * w + hx * 2 + 1] = static_cast<uint8_t>(112 + (hy % 40));
                }
            }
            const std::vector<uint8_t> orig_copy = tight_src.data;

            // Reference: ApplyNv12PlanesInPlace
            auto ref_fb = tight_src;
            REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12PlanesInPlace(
                ref_fb.data.data(), w,
                ref_fb.data.data() + static_cast<size_t>(w) * h, w,
                w, h, false, 0.0f, 0.0f, 1.0f, 1.0f, true, 1.0f)));

            // Tight-stride single-pass ApplyNv12ToCopy
            cam::domain::FrameBuffer copy_tight{};
            REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12ToCopy(tight_src, copy_tight)));
            REQUIRE(tight_src.data == orig_copy);  // Zero source mutation!
            REQUIRE(copy_tight.data == ref_fb.data);

            // Padded-stride (stride=384 > width=320) external-pointer single-pass ApplyNv12ToCopy
            const int pad_stride = 384;
            std::vector<uint8_t> pad_y(static_cast<size_t>(pad_stride) * h, 0xA5);
            std::vector<uint8_t> pad_uv(static_cast<size_t>(pad_stride) * (h / 2), 0x5A);
            for (int y = 0; y < h; ++y) {
                std::memcpy(pad_y.data() + static_cast<size_t>(y) * pad_stride,
                            orig_copy.data() + static_cast<size_t>(y) * w, w);
            }
            for (int hy = 0; hy < h / 2; ++hy) {
                std::memcpy(pad_uv.data() + static_cast<size_t>(hy) * pad_stride,
                            orig_copy.data() + static_cast<size_t>(w) * h + static_cast<size_t>(hy) * w, w);
            }
            cam::domain::FrameBuffer pad_src{};
            pad_src.valid = true;
            pad_src.format = cam::domain::PixelFormat::NV12;
            pad_src.width = w;
            pad_src.height = h;
            pad_src.stride = pad_stride;
            pad_src.uv_stride = pad_stride;
            pad_src.ext_y_ptr = pad_y.data();
            pad_src.ext_uv_ptr = pad_uv.data();
            pad_src.meta = tight_src.meta;

            cam::domain::FrameBuffer copy_pad{};
            REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12ToCopy(pad_src, copy_pad)));
            REQUIRE(copy_pad.data == ref_fb.data);

            // ApplyNv12ToBuffer into TransientPageSlab must be bit-exact with ApplyNv12ToCopy
            // and reclaim 100% of resident pages via MADV_DONTNEED (zero munmap write-lock).
            cam::core::TransientPageSlab lsc_slab;
            const size_t y_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
            const size_t nv12_bytes = y_bytes + (y_bytes / 2U);
            REQUIRE(lsc_slab.resize(nv12_bytes));
            cam::domain::FrameBuffer view_fb{};
            REQUIRE(CAM_SUCCEEDED(lsc.ApplyNv12ToBuffer(
                pad_src, lsc_slab.data(), lsc_slab.data() + y_bytes, view_fb)));
            REQUIRE(view_fb.HasValidPixels());
            REQUIRE(view_fb.YPlane() == lsc_slab.data());
            REQUIRE(view_fb.UvPlane() == lsc_slab.data() + y_bytes);
            REQUIRE(std::memcmp(lsc_slab.data(), ref_fb.data.data(), nv12_bytes) == 0);
            REQUIRE(lsc_slab.DontNeed());
            REQUIRE(cam::core::TransientPageSlab::CountResidentPages(
                        lsc_slab.data(), lsc_slab.capacity()) == 0U);
            std::error_code lsc_ec;
            std::filesystem::remove(lut_tmp, lsc_ec);
        }

        // 67c. YuvFileStorage::AdviseRollingPageCache two-stage rolling offset progression &
        //      Nv12VideoRecorder split WriteWideFrame / WriteTeleFrame + atomic telemetry
        {
            const std::string rec_dir = "/tmp/cam_test_item22_rec";
            std::error_code rec_ec;
            std::filesystem::remove_all(rec_dir, rec_ec);
            std::filesystem::create_directories(rec_dir, rec_ec);

            const std::string roll_path = rec_dir + "/rolling.bin";
            std::FILE* fp = std::fopen(roll_path.c_str(), "wb");
            REQUIRE(fp != nullptr);
            int64_t synced_off = 0;
            int64_t dropped_off = 0;
            constexpr int64_t kChunk = 64LL * 1024LL;
            std::vector<uint8_t> blk(static_cast<size_t>(kChunk), 0x42);

            // Below threshold -> no advance
            REQUIRE(std::fwrite(blk.data(), 1, static_cast<size_t>(kChunk / 2), fp) == static_cast<size_t>(kChunk / 2));
            cam::adapters::outbound::YuvFileStorage::AdviseRollingPageCache(fp, synced_off, dropped_off, kChunk);
            REQUIRE(synced_off == 0 && dropped_off == 0);

            // Chunk 1 reaches 64KB -> synced_off=64KB, dropped_off=0
            REQUIRE(std::fwrite(blk.data(), 1, static_cast<size_t>(kChunk / 2), fp) == static_cast<size_t>(kChunk / 2));
            cam::adapters::outbound::YuvFileStorage::AdviseRollingPageCache(fp, synced_off, dropped_off, kChunk);
            REQUIRE(synced_off == kChunk && dropped_off == 0);

            // Chunk 2 reaches 128KB -> evicts chunk 1 (dropped_off=64KB), kicks chunk 2 (synced_off=128KB)
            REQUIRE(std::fwrite(blk.data(), 1, static_cast<size_t>(kChunk), fp) == static_cast<size_t>(kChunk));
            cam::adapters::outbound::YuvFileStorage::AdviseRollingPageCache(fp, synced_off, dropped_off, kChunk);
            REQUIRE(synced_off == 2 * kChunk && dropped_off == kChunk);

            // Chunk 3 reaches 192KB -> evicts trailing 2-chunk window (dropped_off=128KB), kicks chunk 3
            REQUIRE(std::fwrite(blk.data(), 1, static_cast<size_t>(kChunk), fp) == static_cast<size_t>(kChunk));
            cam::adapters::outbound::YuvFileStorage::AdviseRollingPageCache(fp, synced_off, dropped_off, kChunk);
            REQUIRE(synced_off == 3 * kChunk && dropped_off == 2 * kChunk);
            // Tail-scoped DropPageCache from last_dropped_off - kChunk must succeed cleanly
            cam::adapters::outbound::YuvFileStorage::DropPageCache(fp, dropped_off - kChunk);
            std::fclose(fp);

            // Staggered initial_phase_bytes (wide/tele/preview phase desynchronization)
            static_assert(cam::adapters::outbound::YuvFileStorage::kDefaultRollingChunkBytes ==
                              8LL * 1024LL * 1024LL,
                          "Default rolling writeback chunk should be 8 MB");
            static_assert(cam::adapters::outbound::YuvFileStorage::kTeleRollingPhaseBytes > 0 &&
                              cam::adapters::outbound::YuvFileStorage::kTeleRollingPhaseBytes <
                                  cam::adapters::outbound::YuvFileStorage::kDefaultRollingChunkBytes,
                          "Tele phase stagger must lie strictly inside (0, chunk_bytes)");
            static_assert(cam::adapters::outbound::YuvFileStorage::kPreviewRollingPhaseBytes >
                              cam::adapters::outbound::YuvFileStorage::kTeleRollingPhaseBytes &&
                              cam::adapters::outbound::YuvFileStorage::kPreviewRollingPhaseBytes <
                                  cam::adapters::outbound::YuvFileStorage::kDefaultRollingChunkBytes,
                          "Preview phase stagger must be distinct from Wide and Tele");
            {
                const std::string stag_path = rec_dir + "/staggered.bin";
                std::FILE* sfp = std::fopen(stag_path.c_str(), "wb");
                REQUIRE(sfp != nullptr);
                int64_t s_sync = 0;
                int64_t s_drop = 0;
                constexpr int64_t kPhase = 24LL * 1024LL;
                std::vector<uint8_t> step(static_cast<size_t>(kPhase), 0x33);
                // First kick fires at initial_phase_bytes (24KB < 64KB)
                REQUIRE(std::fwrite(step.data(), 1, step.size(), sfp) == step.size());
                cam::adapters::outbound::YuvFileStorage::AdviseRollingPageCache(
                    sfp, s_sync, s_drop, kChunk, kPhase);
                REQUIRE(s_sync == kPhase && s_drop == 0);
                // Next 24KB (total 48KB, delta 24KB < 64KB) does NOT fire
                REQUIRE(std::fwrite(step.data(), 1, step.size(), sfp) == step.size());
                cam::adapters::outbound::YuvFileStorage::AdviseRollingPageCache(
                    sfp, s_sync, s_drop, kChunk, kPhase);
                REQUIRE(s_sync == kPhase && s_drop == 0);
                // Adding 40KB reaches delta 64KB -> drops [0..24KB], kicks [24KB..88KB]
                std::vector<uint8_t> rem(40U * 1024U, 0x34);
                REQUIRE(std::fwrite(rem.data(), 1, rem.size(), sfp) == rem.size());
                cam::adapters::outbound::YuvFileStorage::AdviseRollingPageCache(
                    sfp, s_sync, s_drop, kChunk, kPhase);
                REQUIRE(s_sync == kPhase + kChunk && s_drop == kPhase);
                cam::adapters::outbound::YuvFileStorage::DropPageCache(sfp, s_drop);
                std::fclose(sfp);
            }

            // Split WriteWideFrame(..., false) + WriteTeleFrame(..., true, false) + AdviseRollingCache
            // + TransientPageSlab MADV_DONTNEED cleanup across consecutive Start/Stop cycles
            cam::adapters::outbound::Nv12VideoRecorder rec;
            REQUIRE(rec.GetState() == cam::adapters::outbound::Nv12VideoRecorder::State::IDLE);
            REQUIRE(CAM_SUCCEEDED(rec.Start(rec_dir, 64, 36, 60)));
            REQUIRE(rec.IsRecording());
            auto fw = make_nv12_solid(64, 36, 110);
            auto ft = make_nv12_solid(64, 36, 115);
            for (int i = 0; i < 5; ++i) {
                REQUIRE(CAM_SUCCEEDED(rec.WriteWideFrame(fw, false)));
                REQUIRE(CAM_SUCCEEDED(rec.WriteTeleFrame(ft, true, false)));
                rec.AdviseRollingCache();
            }
            REQUIRE(rec.GetRecordedFrames() == 5U);
            const std::string pfx = rec.GetOutputPrefix();
            REQUIRE(CAM_SUCCEEDED(rec.Stop()));
            REQUIRE(CAM_SUCCEEDED(rec.WaitFinalized(5000)));
            REQUIRE(rec.GetState() == cam::adapters::outbound::Nv12VideoRecorder::State::IDLE);
            const size_t exp_bytes = 5U * 64U * 36U * 3U / 2U;
            REQUIRE(std::filesystem::file_size(pfx + "_cam0_wide.nv12") == exp_bytes);
            REQUIRE(std::filesystem::file_size(pfx + "_cam1_tele.nv12") == exp_bytes);
            // Second cycle verifies pre-mapped TransientPageSlab reuse after DontNeed()
            REQUIRE(CAM_SUCCEEDED(rec.Start(rec_dir, 64, 36, 60)));
            REQUIRE(CAM_SUCCEEDED(rec.WriteWideFrame(fw, false)));
            REQUIRE(CAM_SUCCEEDED(rec.WriteTeleFrame(ft, true, false)));
            rec.AdviseRollingCache();
            REQUIRE(CAM_SUCCEEDED(rec.Stop()));
            REQUIRE(CAM_SUCCEEDED(rec.WaitFinalized(5000)));
            REQUIRE(rec.GetState() == cam::adapters::outbound::Nv12VideoRecorder::State::IDLE);
            std::filesystem::remove_all(rec_dir, rec_ec);
        }

        // 67d. EnforceProcessNonKmdAffinity preserves {4, 5} isolation for CHI_VideoRec/CHI_PrevRec/
        //      CHI_VidFin AND dedicated Core {1} isolation for CHI_PrevRender
        {
            const long ncpus = ::sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpus >= 6) {
                std::atomic<bool> ready_v{false};
                std::atomic<bool> ready_p{false};
                std::atomic<bool> ready_f{false};
                std::atomic<bool> ready_r{false};
                std::atomic<bool> check_go{false};
                std::atomic<bool> ok_v{false};
                std::atomic<bool> ok_p{false};
                std::atomic<bool> ok_f{false};
                std::atomic<bool> ok_r{false};

                auto run_bg = [](const char* name, std::atomic<bool>& ready,
                                 std::atomic<bool>& go, std::atomic<bool>& ok) {
                    const int bg_cores[2] = {4, 5};
                    cam::core::PinCurrentThreadToCores(bg_cores, 2, name);
                    ready.store(true, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    if (::pthread_getaffinity_np(::pthread_self(), sizeof(set), &set) == 0) {
                        const bool only_45 = !CPU_ISSET(0, &set) && !CPU_ISSET(1, &set) &&
                                             !CPU_ISSET(2, &set) && !CPU_ISSET(3, &set) &&
                                             (CPU_ISSET(4, &set) || CPU_ISSET(5, &set));
                        ok.store(only_45, std::memory_order_release);
                    }
                };

                auto run_prev_render = [](std::atomic<bool>& ready,
                                          std::atomic<bool>& go, std::atomic<bool>& ok) {
                    const int pr_core[1] = {cam::core::kPreviewRenderCore};
                    cam::core::PinCurrentThreadToCores(pr_core, 1, "CHI_PrevRender");
                    ready.store(true, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    if (::pthread_getaffinity_np(::pthread_self(), sizeof(set), &set) == 0) {
                        const bool only_c1 = !CPU_ISSET(0, &set) &&
                                             CPU_ISSET(cam::core::kPreviewRenderCore, &set) &&
                                             !CPU_ISSET(2, &set) && !CPU_ISSET(3, &set) &&
                                             !CPU_ISSET(4, &set) && !CPU_ISSET(5, &set);
                        ok.store(only_c1, std::memory_order_release);
                    }
                };

                std::thread tv(run_bg, "CHI_VideoRec", std::ref(ready_v), std::ref(check_go), std::ref(ok_v));
                std::thread tp(run_bg, "CHI_PrevRec", std::ref(ready_p), std::ref(check_go), std::ref(ok_p));
                std::thread tf(run_bg, "CHI_VidFin", std::ref(ready_f), std::ref(check_go), std::ref(ok_f));
                std::thread tr(run_prev_render, std::ref(ready_r), std::ref(check_go), std::ref(ok_r));
                while (!ready_v.load(std::memory_order_acquire) ||
                       !ready_p.load(std::memory_order_acquire) ||
                       !ready_f.load(std::memory_order_acquire) ||
                       !ready_r.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                (void)cam::core::EnforceProcessNonKmdAffinity();
                check_go.store(true, std::memory_order_release);
                tv.join();
                tp.join();
                tf.join();
                tr.join();
                REQUIRE(ok_v.load(std::memory_order_acquire));
                REQUIRE(ok_p.load(std::memory_order_acquire));
                REQUIRE(ok_f.load(std::memory_order_acquire));
                REQUIRE(ok_r.load(std::memory_order_acquire));
            }
        }

        // 67e. Lock-free Nv12VideoRecorder::GetOutputPrefix under simulated 60ms I/O mtx_ contention
        {
            const std::string rec_dir = "/tmp/cam_test_item22_fix3_rec";
            std::error_code rec_ec;
            std::filesystem::remove_all(rec_dir, rec_ec);
            std::filesystem::create_directories(rec_dir, rec_ec);

            cam::adapters::outbound::Nv12VideoRecorder rec;
            REQUIRE(rec.GetOutputPrefix().empty());
            REQUIRE(CAM_SUCCEEDED(rec.Start(rec_dir, 64, 36, 60)));
            const std::string expected_prefix = rec.GetOutputPrefix();
            REQUIRE(!expected_prefix.empty());

            std::atomic<bool> io_lock_held{false};
            std::atomic<bool> release_io_lock{false};
            std::thread io_stall_thr([&]() {
                auto lk = cam::adapters::outbound::Nv12VideoRecorderTestPeer::LockIoMutex(rec);
                io_lock_held.store(true, std::memory_order_release);
                const auto hold_until =
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(60);
                while (!release_io_lock.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < hold_until) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });
            while (!io_lock_held.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            // Calling GetOutputPrefix() & status getters while mtx_ is held for 60ms MUST NOT block!
            const auto t0 = std::chrono::steady_clock::now();
            const std::string observed_prefix = rec.GetOutputPrefix();
            const bool is_rec = rec.IsRecording();
            const auto st = rec.GetState();
            const uint64_t frames = rec.GetRecordedFrames();
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
            release_io_lock.store(true, std::memory_order_release);
            io_stall_thr.join();

            REQUIRE(observed_prefix == expected_prefix);
            REQUIRE(is_rec);
            REQUIRE(st == cam::adapters::outbound::Nv12VideoRecorder::State::RECORDING);
            REQUIRE(frames == 0U);
            REQUIRE(elapsed_us < 10000);  // Must finish far below the 60ms mtx_ hold window

            REQUIRE(CAM_SUCCEEDED(rec.Stop()));
            REQUIRE(CAM_SUCCEEDED(rec.WaitFinalized(5000)));
            REQUIRE(rec.GetOutputPrefix() == expected_prefix);
            std::filesystem::remove_all(rec_dir, rec_ec);
        }

        // 67f. DRQ_Worker* affinity excludes Core 1 (CHI_PrevRender) & Cores 2/3,
        //      BACKGROUND jobs (ZoomSatAlign::Seq2) narrow to {4, 5}, and
        //      EnforceProcessNonKmdAffinity preserves {0, 4, 5} for DRQ_Worker*
        {
            const long ncpus = ::sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpus >= 6) {
                cam::core::DeferredRequestQueue drq("TestDRQ_Fix3", 2, 1);
                REQUIRE(CAM_SUCCEEDED(drq.Start()));

                auto check_drq_normal_mask = []() -> bool {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    if (::pthread_getaffinity_np(::pthread_self(), sizeof(set), &set) != 0) {
                        return false;
                    }
                    return !CPU_ISSET(cam::core::kPreviewRenderCore, &set) &&
                           !CPU_ISSET(2, &set) && !CPU_ISSET(3, &set) &&
                           CPU_ISSET(0, &set) && CPU_ISSET(4, &set) && CPU_ISSET(5, &set);
                };

                auto check_drq_bg_mask = []() -> bool {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    if (::pthread_getaffinity_np(::pthread_self(), sizeof(set), &set) != 0) {
                        return false;
                    }
                    return !CPU_ISSET(0, &set) &&
                           !CPU_ISSET(cam::core::kPreviewRenderCore, &set) &&
                           !CPU_ISSET(2, &set) && !CPU_ISSET(3, &set) &&
                           CPU_ISSET(4, &set) && CPU_ISSET(5, &set);
                };

                // 1) NORMAL job runs strictly on {0, 4, 5} (never Core 1 or Cores 2/3)
                std::atomic<bool> norm_ok{false};
                auto f1 = std::make_shared<cam::core::CamFence>(1ULL, "fix3_norm1");
                cam::core::DrqWorkItem item1{};
                item1.request_id = 1;
                item1.node_name = "Fix3Norm1";
                item1.signal_fence = f1;
                item1.priority = cam::core::NodePriority::NORMAL;
                item1.work_fn = [&]() {
                    norm_ok.store(check_drq_normal_mask(), std::memory_order_release);
                    return CAM_RESULT_SUCCESS;
                };
                REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(item1))));
                REQUIRE(CAM_SUCCEEDED(f1->Wait(2000)));
                REQUIRE(norm_ok.load(std::memory_order_acquire));

                // 2) BACKGROUND job (ZoomSatAlign::Seq2 tier) narrows strictly to {4, 5}
                std::atomic<bool> bg_ok{false};
                auto f2 = std::make_shared<cam::core::CamFence>(2ULL, "fix3_bg");
                cam::core::DrqWorkItem item2{};
                item2.request_id = 2;
                item2.node_name = "Fix3BgOrb";
                item2.signal_fence = f2;
                item2.priority = cam::core::NodePriority::BACKGROUND;
                item2.detached = true;
                item2.work_fn = [&]() {
                    bg_ok.store(check_drq_bg_mask(), std::memory_order_release);
                    return CAM_RESULT_SUCCESS;
                };
                REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(item2))));
                REQUIRE(CAM_SUCCEEDED(f2->Wait(2000)));
                REQUIRE(bg_ok.load(std::memory_order_acquire));

                // 3) Process-wide EnforceProcessNonKmdAffinity preserves DRQ_Worker* {0, 4, 5}
                (void)cam::core::EnforceProcessNonKmdAffinity();
                std::atomic<bool> post_sweep_ok{false};
                auto f3 = std::make_shared<cam::core::CamFence>(3ULL, "fix3_norm2");
                cam::core::DrqWorkItem item3{};
                item3.request_id = 3;
                item3.node_name = "Fix3Norm2";
                item3.signal_fence = f3;
                item3.priority = cam::core::NodePriority::NORMAL;
                item3.work_fn = [&]() {
                    post_sweep_ok.store(check_drq_normal_mask(), std::memory_order_release);
                    return CAM_RESULT_SUCCESS;
                };
                REQUIRE(CAM_SUCCEEDED(drq.Submit(std::move(item3))));
                REQUIRE(CAM_SUCCEEDED(f3->Wait(2000)));
                REQUIRE(post_sweep_ok.load(std::memory_order_acquire));

                REQUIRE(CAM_SUCCEEDED(drq.Stop()));
            }
        }
    }

    // 68. Item 24: Per-Node BufferQ/Pool Diagnostics & Independent UMD_LOG_BUFQ_DIAG / TRACE_MASK_BUFQ_DIAG
    {
        // 68a. Independent opt-in Mask contract & TxtConfigProvider parsing
        REQUIRE(UMD_LOG_BUFQ_DIAG == (1U << 21));
        REQUIRE(TRACE_MASK_BUFQ_DIAG == (1U << 20));
        REQUIRE(std::string(UmdLogGroupName(UMD_LOG_BUFQ_DIAG)) == "BUFQ_DIAG");
        REQUIRE(std::string(TraceGroupName(TRACE_MASK_BUFQ_DIAG)) == "BUFQ_DIAG");
        REQUIRE((UMD_LOG_DEFAULT & UMD_LOG_BUFQ_DIAG) == 0U);
        REQUIRE((UMD_LOG_ALL & UMD_LOG_BUFQ_DIAG) == UMD_LOG_BUFQ_DIAG);
        REQUIRE((TRACE_MASK_SKELETON & TRACE_MASK_BUFQ_DIAG) == 0U);
        REQUIRE((TRACE_MASK_DETAIL_ALL & TRACE_MASK_BUFQ_DIAG) == 0U);
        REQUIRE((TRACE_MASK_ALL & TRACE_MASK_BUFQ_DIAG) == TRACE_MASK_BUFQ_DIAG);

        cam::domain::OverrideSettings cfg24{};
        REQUIRE(CAM_SUCCEEDED(cam::adapters::outbound::TxtConfigProvider::ParseContent(
            "umdLogMask=0x200000;traceMask=0x100000;", cfg24)));
        REQUIRE(cfg24.umd_log_mask == UMD_LOG_BUFQ_DIAG);
        REQUIRE(cfg24.trace_mask == TRACE_MASK_BUFQ_DIAG);

        auto& lm = cam::LogManager::Instance();
        const uint32_t prev_umd = lm.GetUmdMask();
        const uint32_t prev_trace = lm.GetTraceMask();
        std::error_code ec;

        // 68b. Mask OFF silence & zero-overhead fast path (0 [BUFQ_DIAG] log lines, 0 tracking)
        {
            const std::string dir_off = "/tmp/cam_test_item24_mask_off";
            std::filesystem::remove_all(dir_off, ec);
            REQUIRE(CAM_SUCCEEDED(lm.InitFileLogging(dir_off, false)));
            lm.SetUmdMask(UMD_LOG_DEFAULT);
            lm.SetTraceMask(TRACE_MASK_NONE);
            REQUIRE(!cam::core::IsBufqDiagEnabled());
            const std::string log_path = lm.GetUmdLogPath();

            cam::core::BufferPoolDiagTracker off_tracker("TestSilentPool", 4U, false);
            {
                cam::core::BufferPoolDiagTracker::ScopedHold h(&off_tracker, "SceneAnalysis");
                REQUIRE(!h.Active());
                REQUIRE(off_tracker.InFlight() == 0U);
                REQUIRE(off_tracker.Available() == 4U);
                off_tracker.LogNoBufferDrop("VideoStream", "NO_AVAILABLE_BUFFER");
                off_tracker.LogHolderState("CHI_ResultPipe");
                off_tracker.LogLockTimeout("AeSync", "biz_mtx", 10U, 10000ULL, "Slave3AIpc");
            }

            cam::core::BufferQueue<int> q_off(2U, "SilentBufQ");
            REQUIRE(CAM_SUCCEEDED(q_off.PushDropOldest(1, nullptr, "VideoStream")));
            REQUIRE(CAM_SUCCEEDED(q_off.PushDropOldest(2, nullptr, "VideoStream")));
            bool dropped = false;
            REQUIRE(CAM_SUCCEEDED(q_off.PushDropOldest(3, &dropped, "VideoStream")));
            REQUIRE(dropped);
            q_off.Clear();
            int dummy = 0;
            REQUIRE(q_off.PopWait(dummy, 10U, "CHI_VideoRec") == CAM_RESULT_E_TIMEOUT);

            cam::core::CamFence f_off(901ULL, "SilentFence");
            REQUIRE(f_off.Wait(10U) == CAM_RESULT_E_TIMEOUT);

            cam::core::DiagTimedMutex m_off("SilentLock");
            std::atomic<bool> held{false};
            std::atomic<bool> release{false};
            std::thread holder_t([&]() {
                cam::core::DiagTimedMutex::ScopedLock lk(m_off, "HolderNode", 100U);
                held.store(true, std::memory_order_release);
                while (!release.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            });
            while (!held.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            {
                cam::core::DiagTimedMutex::ScopedLock lk_to(m_off, "WaiterNode", 10U, &off_tracker);
                REQUIRE(!lk_to.OwnsLock());
                REQUIRE(lk_to.Status() == CAM_RESULT_E_TIMEOUT);
            }
            release.store(true, std::memory_order_release);
            holder_t.join();

            lm.CloseFiles();
            std::ifstream ifs(log_path);
            REQUIRE(ifs.good());
            const std::string content((std::istreambuf_iterator<char>(ifs)),
                                      std::istreambuf_iterator<char>());
            REQUIRE(content.find("[BUFQ_DIAG]") == std::string::npos);
            REQUIRE(content.find("[BUFQ_NO_BUFFER_DROP]") == std::string::npos);
            REQUIRE(content.find("[BUFQ_HOLDER_STATE]") == std::string::npos);
            REQUIRE(content.find("[BUFQ_LOCK_TIMEOUT]") == std::string::npos);
            REQUIRE(content.find("[BUFQ_LOCK_WAIT]") == std::string::npos);
            std::filesystem::remove_all(dir_off, ec);
        }

        // 68c. Normal borrow/release accounting, dynamic mask toggle safety & ZoomSatAlign Seq1 release
        {
            lm.SetUmdMask(UMD_LOG_DEFAULT | UMD_LOG_BUFQ_DIAG);
            lm.SetTraceMask(TRACE_MASK_NONE);

            cam::core::BufferPoolDiagTracker tr("NvBufRing_WIDE", 8U, true);
            {
                cam::core::BufferPoolDiagTracker::ScopedHold h_sc1(&tr, "SceneAnalysis");
                cam::core::BufferPoolDiagTracker::ScopedHold h_sc2(&tr, "SceneAnalysis");
                cam::core::BufferPoolDiagTracker::ScopedHold h_pr(&tr, "CHI_PrevRender");
                tr.AcquireByTag("ZslRing");
                REQUIRE(h_sc1.Active() && h_sc2.Active() && h_pr.Active());
                REQUIRE(tr.InFlight() == 4U);
                REQUIRE(tr.Available() == 4U);
                REQUIRE(tr.HolderCount("SceneAnalysis") == 2U);
                REQUIRE(tr.HolderCount("CHI_PrevRender") == 1U);
                REQUIRE(tr.HolderCount("ZslRing") == 1U);

                h_sc1.Reset();
                h_pr.Reset();
                REQUIRE(tr.InFlight() == 2U);
                REQUIRE(tr.Available() == 6U);
                REQUIRE(tr.HolderCount("SceneAnalysis") == 1U);
                REQUIRE(tr.HolderCount("CHI_PrevRender") == 0U);

                // Toggle mask OFF mid-flight: outstanding releases still drain cleanly to 0 (no leak/underflow)
                lm.SetUmdMask(UMD_LOG_DEFAULT);
                tr.ReleaseByTag("ZslRing");
                tr.ReleaseByTag("ZslRing");  // Extra release must NOT underflow!
            }
            REQUIRE(tr.InFlight() == 0U);
            REQUIRE(tr.Available() == 8U);
            REQUIRE(tr.HolderCount("SceneAnalysis") == 0U);
            REQUIRE(tr.HolderCount("ZslRing") == 0U);

            // ZoomSatAlignNode::Seq1 releases its frame_hold_ immediately before Seq2 runs
            lm.SetUmdMask(UMD_LOG_DEFAULT | UMD_LOG_BUFQ_DIAG);
            cam::application::ZoomSatController zc_diag;
            auto sf_diag = std::make_shared<cam::domain::SyncedDualFrame>();
            sf_diag->wide.valid = true;
            sf_diag->wide.width = 160;
            sf_diag->wide.height = 90;
            sf_diag->wide.format = cam::domain::PixelFormat::NV12;
            sf_diag->wide.data.assign(160U * 90U * 3U / 2U, 128U);
            sf_diag->tele = sf_diag->wide;
            {
                cam::application::ZoomSatAlignNode znode(&zc_diag, sf_diag, &tr);
                REQUIRE(tr.HolderCount("ZoomSatAlign") == 1U);
                cam::core::PropertyBus rprops, sprops;
                cam::core::NodeExecContext nctx{};
                nctx.request_id = 1;
                nctx.req_props = &rprops;
                nctx.sticky_props = &sprops;
                (void)znode.Execute(nctx);
                REQUIRE(tr.HolderCount("ZoomSatAlign") == 0U);  // Released in Seq1 before Seq2!
            }
            REQUIRE(tr.InFlight() == 0U);
        }

        // 68d & 68e. Exhaustion holder attribution ([BUFQ_NO_BUFFER_DROP]) vs Lock Timeout ([BUFQ_LOCK_TIMEOUT]/[BUFQ_LOCK_WAIT])
        {
            const std::string dir_on = "/tmp/cam_test_item24_mask_on";
            std::filesystem::remove_all(dir_on, ec);
            REQUIRE(CAM_SUCCEEDED(lm.InitFileLogging(dir_on, false)));
            lm.SetUmdMask(UMD_LOG_DEFAULT | UMD_LOG_BUFQ_DIAG);
            lm.SetTraceMask(TRACE_MASK_NONE);
            const std::string log_path = lm.GetUmdLogPath();

            // (1) Exhaustion attribution on BufferQueue<int>
            cam::core::BufferQueue<int> vq(2U, "TestVideoRecBufQ");
            {
                cam::core::BufferPoolDiagTracker::ScopedHold busy_consumer(
                    &vq.DiagTracker(), "CHI_VideoRec");
                REQUIRE(CAM_SUCCEEDED(vq.PushDropOldest(10, nullptr, "VideoStream")));
                REQUIRE(CAM_SUCCEEDED(vq.PushDropOldest(20, nullptr, "VideoStream")));
                bool dropped = false;
                REQUIRE(CAM_SUCCEEDED(vq.PushDropOldest(30, &dropped, "VideoStream")));
                REQUIRE(dropped);
                REQUIRE(vq.DiagTracker().NoBufferDropEvents() == 1U);
            }

            // (2) Exhaustion attribution on PreviewFrameBufferPool (holder overflow miss)
            auto pfp = std::make_shared<cam::application::PreviewFrameBufferPool>(2U);
            {
                auto p1 = pfp->Acquire("CHI_PrevRender");
                auto p2 = pfp->Acquire("CHI_PrevRender");
                auto p3 = pfp->Acquire("CHI_PrevRec");  // Triggers miss with CHI_PrevRender:2
                REQUIRE(pfp->DiagTracker().HolderCount("CHI_PrevRender") == 2U);
                REQUIRE(pfp->DiagTracker().HolderCount("CHI_PrevRec") == 1U);
                REQUIRE(pfp->DiagTracker().NoBufferDropEvents() >= 1U);
                p1.reset();
                p2.reset();
                p3.reset();
            }
            REQUIRE(pfp->DiagTracker().InFlight() == 0U);

            // (3) Business-logic lock timeout & contention wait (while buffer pool STILL has avail=6/8!)
            cam::core::BufferPoolDiagTracker pipe_tr("PipelineFrame", 8U, true);
            cam::core::BufferPoolDiagTracker::ScopedHold z1(&pipe_tr, "ZslRing");
            cam::core::BufferPoolDiagTracker::ScopedHold z2(&pipe_tr, "ZslRing");
            REQUIRE(pipe_tr.Available() == 6U);

            cam::core::DiagTimedMutex biz_mtx("ThreeA_Ctrl_Mtx");
            std::atomic<bool> owner_locked{false};
            std::atomic<bool> caller_timed_out{false};
            std::thread owner_thr([&]() {
                cam::core::DiagTimedMutex::ScopedLock lk(biz_mtx, "Slave3AIpc", 200U, &pipe_tr);
                owner_locked.store(true, std::memory_order_release);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
                while (!caller_timed_out.load(std::memory_order_acquire) &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            });
            while (!owner_locked.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            {
                cam::core::DiagTimedMutex::ScopedLock lk_to(biz_mtx, "AeSync", 15U, &pipe_tr);
                REQUIRE(!lk_to.OwnsLock());
                REQUIRE(lk_to.Status() == CAM_RESULT_E_TIMEOUT);
                REQUIRE(pipe_tr.LockTimeoutEvents() == 1U);
            }
            caller_timed_out.store(true, std::memory_order_release);
            {
                // Acquires after ~15ms wait -> logs [BUFQ_LOCK_WAIT]
                cam::core::DiagTimedMutex::ScopedLock lk_wait(biz_mtx, "AwbSync", 200U, &pipe_tr, 2000ULL);
                REQUIRE(lk_wait.OwnsLock());
                REQUIRE(lk_wait.Status() == CAM_RESULT_SUCCESS);
            }
            owner_thr.join();

            // (4) Empty BufferQueue PopWait CV timeout (avail=3/3 -> distinct from no-buffer drop!)
            cam::core::BufferQueue<int> pq(3U, "TestPrevRecBufQ");
            int popped = 0;
            REQUIRE(pq.PopWait(popped, 15U, "CHI_PrevRec") == CAM_RESULT_E_TIMEOUT);
            REQUIRE(pq.DiagTracker().LockTimeoutEvents() == 1U);
            REQUIRE(pq.DiagTracker().NoBufferDropEvents() == 0U);

            // (5) CamFence wait timeout
            cam::core::CamFence f_to(902ULL, "SyncFrame_Fence");
            REQUIRE(f_to.Wait(15U) == CAM_RESULT_E_TIMEOUT);

            // (6) Explicit holder state log
            pipe_tr.LogHolderState("CHI_ResultPipe");

            lm.CloseFiles();
            std::ifstream ifs(log_path);
            REQUIRE(ifs.good());
            const std::string content((std::istreambuf_iterator<char>(ifs)),
                                      std::istreambuf_iterator<char>());

            // Verify (a) NO_BUFFER_DROP with holder attribution
            REQUIRE(content.find("[BUFQ_DIAG]") != std::string::npos);
            REQUIRE(content.find("[BUFQ_NO_BUFFER_DROP] pool=TestVideoRecBufQ node=VideoStream avail=0/2") != std::string::npos);
            REQUIRE(content.find("holders=[CHI_VideoRec:1]") != std::string::npos);
            REQUIRE(content.find("reason=NO_AVAILABLE_BUFFER") != std::string::npos);
            REQUIRE(content.find("[BUFQ_NO_BUFFER_DROP] pool=PreviewFramePool") != std::string::npos);
            REQUIRE(content.find("CHI_PrevRender:2") != std::string::npos);

            // Verify (b) HOLDER_STATE snapshot
            REQUIRE(content.find("[BUFQ_HOLDER_STATE] pool=PipelineFrame node=CHI_ResultPipe avail=6/8 in_flight=2 holders=[ZslRing:2]") != std::string::npos);

            // Verify (c) LOCK_TIMEOUT & LOCK_WAIT clearly distinguished from NO_BUFFER_DROP
            REQUIRE(content.find("[BUFQ_LOCK_TIMEOUT] pool=PipelineFrame node=AeSync lock=ThreeA_Ctrl_Mtx owner=Slave3AIpc") != std::string::npos);
            REQUIRE(content.find("avail=6/8 in_flight=2 holders=[ZslRing:2] reason=MUTEX_LOCK_TIMEOUT") != std::string::npos);
            REQUIRE(content.find("[BUFQ_LOCK_WAIT] pool=PipelineFrame node=AwbSync lock=ThreeA_Ctrl_Mtx") != std::string::npos);
            REQUIRE(content.find("[BUFQ_LOCK_TIMEOUT] pool=TestPrevRecBufQ node=CHI_PrevRec lock=BufferQueue::PopWait_cv") != std::string::npos);
            REQUIRE(content.find("avail=3/3") != std::string::npos);
            REQUIRE(content.find("reason=CV_WAIT_TIMEOUT") != std::string::npos);
            REQUIRE(content.find("[BUFQ_LOCK_TIMEOUT] pool=CamFence node=SyncFrame_Fence") != std::string::npos);
            REQUIRE(content.find("reason=FENCE_WAIT_TIMEOUT") != std::string::npos);

            std::filesystem::remove_all(dir_on, ec);
        }

        lm.SetUmdMask(prev_umd);
        lm.SetTraceMask(prev_trace);
    }

    std::cout << "[test_camera_core] ALL TESTS PASSED!\n";
    return 0;
}
