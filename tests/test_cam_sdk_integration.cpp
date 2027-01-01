#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cam_chi/dual_camera_service.hpp"
#include "cam_core/adapters/nvbuf_preview_ring.hpp"
#include "cam_core/adapters/opencv_frame_composer.hpp"
#include "cam_core/adapters/txt_config_provider.hpp"
#include "cam_core/ports/camera_ports.hpp"
#include "cam_sdk_instance.hpp"

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "[test_cam_sdk_integration] FAIL at " << __FILE__ << ":"          \
                      << __LINE__ << ": " << #cond << "\n";                                \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

class MockSdkCameraSource final : public cam::ports::ICameraSource {
public:
    MockSdkCameraSource(cam::domain::CameraId cid, bool fail_open = false)
        : cid_(cid), fail_open_(fail_open) {}

    CamResult Open(const cam::domain::CameraProfile& p) override {
        if (fail_open_) {
            return CAM_RESULT_E_IO;
        }
        std::lock_guard<std::mutex> lk(mtx_);
        prof_ = p;
        const size_t y_bytes = static_cast<size_t>(p.width) * static_cast<size_t>(p.height);
        tmpl_.valid = true;
        tmpl_.camera_id = cid_;
        tmpl_.format = cam::domain::PixelFormat::NV12;
        tmpl_.width = p.width;
        tmpl_.height = p.height;
        tmpl_.stride = p.width;
        tmpl_.uv_stride = p.width;
        tmpl_.data.assign(y_bytes + y_bytes / 2U, 128U);
        std::memset(tmpl_.data.data(), (cid_ == cam::domain::CameraId::WIDE) ? 140 : 110, y_bytes);
        open_.store(true, std::memory_order_release);
        return CAM_RESULT_SUCCESS;
    }

    CamResult ReadFrame(cam::domain::FrameBuffer& out) override {
        if (!open_.load(std::memory_order_acquire)) {
            return CAM_RESULT_E_NOT_READY;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        std::lock_guard<std::mutex> lk(mtx_);
        out = tmpl_;
        out.camera_id = cid_;
        out.seq = ++seq_;
        out.sof_ts_us = 5000000ULL + out.seq * 16667ULL;
        out.eof_ts_us = out.sof_ts_us + 800ULL;
        out.meta.exposure_ns = 10000000ULL;
        out.meta.analog_gain = 2.5f;
        out.meta.isp_digital_gain = 1.25f;
        out.meta.scene_lux = 320.0f;
        out.meta.awb_gains[0] = 1.8f;
        out.meta.awb_gains[1] = 1.0f;
        out.meta.awb_gains[2] = 1.0f;
        out.meta.awb_gains[3] = 1.4f;
        out.meta.awb_cct = 5200u;
        out.meta.awb_valid = true;
        return CAM_RESULT_SUCCESS;
    }

    CamResult Close() override {
        open_.store(false, std::memory_order_release);
        return CAM_RESULT_SUCCESS;
    }

    bool IsOpen() const override { return open_.load(std::memory_order_acquire); }

    cam::domain::CameraProfile GetActiveProfile() const override {
        std::lock_guard<std::mutex> lk(mtx_);
        return prof_;
    }

    CamResult SetExposureCompensation(float ev) override {
        last_ev_.store(ev, std::memory_order_release);
        ev_calls_.fetch_add(1, std::memory_order_relaxed);
        return CAM_RESULT_SUCCESS;
    }

    CamResult SetAeLock(bool locked) override {
        last_ae_lock_.store(locked, std::memory_order_release);
        ae_lock_calls_.fetch_add(1, std::memory_order_relaxed);
        return CAM_RESULT_SUCCESS;
    }

    CamResult SetAeRegion(float nx, float ny, float box, float w) override {
        (void)nx;
        (void)ny;
        (void)box;
        (void)w;
        ae_roi_calls_.fetch_add(1, std::memory_order_relaxed);
        return CAM_RESULT_SUCCESS;
    }

    CamResult ResetAeRegion() override {
        ae_roi_reset_calls_.fetch_add(1, std::memory_order_relaxed);
        return CAM_RESULT_SUCCESS;
    }

    std::atomic<float> last_ev_{0.0f};
    std::atomic<int> ev_calls_{0};
    std::atomic<bool> last_ae_lock_{false};
    std::atomic<int> ae_lock_calls_{0};
    std::atomic<int> ae_roi_calls_{0};
    std::atomic<int> ae_roi_reset_calls_{0};

private:
    cam::domain::CameraId cid_;
    bool fail_open_{false};
    mutable std::mutex mtx_;
    cam::domain::CameraProfile prof_{};
    cam::domain::FrameBuffer tmpl_{};
    std::atomic<bool> open_{false};
    uint64_t seq_{0};
};

class MockKmd final : public cam::ports::IKmdControl {
public:
    CamResult ApplyMasks(uint32_t, uint32_t) override { return CAM_RESULT_SUCCESS; }
};

std::string FindOverrideConfigPath() {
    if (std::filesystem::exists("config/cam_override_settings.txt")) {
        return "config/cam_override_settings.txt";
    }
    if (std::filesystem::exists("../config/cam_override_settings.txt")) {
        return "../config/cam_override_settings.txt";
    }
    return "config/cam_override_settings.txt";
}

}  // namespace

int main() {
    // 1. Validate DISPLAY premise hygiene helper
    {
        REQUIRE(!cam::sdk::CamSdkInstance::ShouldUnsetDisplay(nullptr));
        REQUIRE(!cam::sdk::CamSdkInstance::ShouldUnsetDisplay(""));
        REQUIRE(cam::sdk::CamSdkInstance::ShouldUnsetDisplay("localhost:10.0"));
        REQUIRE(cam::sdk::CamSdkInstance::ShouldUnsetDisplay("192.168.1.5:0.0"));
        REQUIRE(cam::sdk::CamSdkInstance::ShouldUnsetDisplay(":999"));
        REQUIRE(cam::sdk::CamSdkInstance::ShouldUnsetDisplay(":bad"));
    }

    // 2. White-box SdkNv12FramePool: fixed small pool, Drop-Oldest, max_in_flight, fail-closed release
    {
        cam::sdk::SdkNv12FramePool pool(1280u, 720u, 2u);
        REQUIRE(pool.MaxInFlight() == 2u);
        REQUIRE(pool.SlotCount() == 4u);  // max_in_flight + 2
        pool.Arm();

        auto push_frame = [&](uint64_t sof_ns, uint8_t y_val) -> uint64_t {
            auto* slot = pool.AcquireProducerSlot();
            if (!slot) return 0ULL;
            if (!cam::sdk::SdkNv12FramePool::EnsureCpuNv12Buffer(*slot, 1280u, 720u)) {
                pool.AbortProducerSlot(slot);
                return 0ULL;
            }
            std::memset(slot->nv12_buf.data(), y_val, 1280U * 720U);
            slot->desc.tsc_sof_ns = sof_ns;
            return pool.PublishProducerSlot(slot);
        };

        // Empty non-blocking borrow returns NOT_READY
        cam_sdk_frame_t f0{};
        REQUIRE(pool.Borrow(0u, &f0) == CAM_SDK_E_NOT_READY);

        // Push 6 frames without borrowing -> 5 Drop-Oldest evictions, latest frame is #6
        for (uint64_t i = 1; i <= 6; ++i) {
            REQUIRE(push_frame(i * 16667000ULL, static_cast<uint8_t>(100 + i)) == i);
        }
        uint64_t deliv = 0, dropped = 0;
        uint32_t infl = 0, max_infl = 0;
        pool.SnapshotStats(deliv, dropped, infl, max_infl);
        REQUIRE(deliv == 6ULL);
        REQUIRE(dropped == 5ULL);
        REQUIRE(infl == 0u);
        REQUIRE(max_infl == 2u);

        // Borrow #1 -> gets latest frame #6
        cam_sdk_frame_t b1{};
        REQUIRE(pool.Borrow(0u, &b1) == CAM_SDK_OK);
        REQUIRE(b1.frame_seq == 6ULL);
        REQUIRE(b1.y_plane != nullptr && b1.y_plane[0] == 106u);
        REQUIRE(b1.uv_plane == b1.y_plane + 1280U * 720U);
        REQUIRE(b1.dmabuf_fd == -1);

        // Push #7 & Borrow #2 -> hits max_in_flight == 2
        REQUIRE(push_frame(7ULL * 16667000ULL, 107u) == 7ULL);
        cam_sdk_frame_t b2{};
        REQUIRE(pool.Borrow(0u, &b2) == CAM_SDK_OK);
        REQUIRE(b2.frame_seq == 7ULL);

        // Push #8, #9, #10 while max_in_flight=2 borrowed -> producer NEVER blocks, drops #8 and #9
        REQUIRE(push_frame(8ULL * 16667000ULL, 108u) == 8ULL);
        REQUIRE(push_frame(9ULL * 16667000ULL, 109u) == 9ULL);
        REQUIRE(push_frame(10ULL * 16667000ULL, 110u) == 10ULL);
        // Borrow #3 must fail-closed with CAM_SDK_E_BUSY
        cam_sdk_frame_t b3{};
        REQUIRE(pool.Borrow(0u, &b3) == CAM_SDK_E_BUSY);

        // Verify borrowed buffers b1 & b2 were NEVER overwritten by producer!
        REQUIRE(b1.y_plane[0] == 106u);
        REQUIRE(b2.y_plane[0] == 107u);

        // Wrong struct_size on borrow/release -> ABI mismatch
        cam_sdk_frame_t bad_sz{};
        bad_sz.struct_size = 12u;
        REQUIRE(pool.Borrow(0u, &bad_sz) == CAM_SDK_E_ABI_MISMATCH);
        REQUIRE(pool.Release(&bad_sz) == CAM_SDK_E_ABI_MISMATCH);

        // Release b1 -> double-release fails closed; b3 now borrows latest #10
        REQUIRE(pool.Release(&b1) == CAM_SDK_OK);
        REQUIRE(b1.internal_token == nullptr && b1.y_plane == nullptr);
        REQUIRE(pool.Release(&b1) == CAM_SDK_E_INVALID_PARAM);

        REQUIRE(pool.Borrow(0u, &b3) == CAM_SDK_OK);
        REQUIRE(b3.frame_seq == 10ULL);
        REQUIRE(b3.y_plane[0] == 110u);

        REQUIRE(pool.Release(&b2) == CAM_SDK_OK);
        REQUIRE(pool.Release(&b3) == CAM_SDK_OK);

        // StopAndWake wakes a blocking consumer promptly
        std::atomic<cam_sdk_status_t> wait_res{CAM_SDK_OK};
        std::thread waiter([&]() {
            cam_sdk_frame_t fw{};
            wait_res.store(pool.Borrow(2000u, &fw), std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const auto t_stop = std::chrono::steady_clock::now();
        pool.StopAndWake();
        waiter.join();
        const auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - t_stop)
                                 .count();
        REQUIRE(wake_ms < 300);
        REQUIRE(wait_res.load(std::memory_order_acquire) == CAM_SDK_E_NOT_READY);
    }

    // 3. Full CamSdkInstance lifecycle + 1280x720 NV12 stream + metadata + controls + async stop rec
    const std::string tmp_dir = "/tmp/cam_test_pr2_sdk_integration";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    {
        cam_sdk_config_t cfg{};
        cfg.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_config_t));
        cfg.abi_version = CAM_SDK_ABI_VERSION;
        cfg.max_in_flight = 2u;
        cfg.capture_dir = tmp_dir.c_str();
        cam::sdk::ResolvedSdkConfig resolved{};
        REQUIRE(cam::sdk::CamSdkInstance::ValidateConfig(&cfg, resolved) == CAM_SDK_OK);
        REQUIRE(resolved.width == 1280u && resolved.height == 720u && resolved.fps == 60u);
        REQUIRE(resolved.max_in_flight == 2u);

        auto w_src = std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE);
        auto t_src = std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE);
        auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(FindOverrideConfigPath());
        auto svc = std::make_shared<cam::application::DualCameraService>(
            w_src, t_src, cfg_p, std::make_shared<MockKmd>(),
            std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);

        cam_sdk_status_t open_st = CAM_SDK_E_FAILED;
        auto sdk = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc, true, open_st);
        REQUIRE(sdk != nullptr);
        REQUIRE(open_st == CAM_SDK_OK);

        std::atomic<uint64_t> notify_count{0};
        std::atomic<uint64_t> notify_last_seq{0};
        auto notify_cb = [](uint64_t seq, uint64_t sof_ns, void* ud) {
            auto* arr = static_cast<std::atomic<uint64_t>*>(ud);
            if (sof_ns > 0ULL) {
                arr[0].fetch_add(1, std::memory_order_relaxed);
                arr[1].store(seq, std::memory_order_release);
            }
        };
        std::atomic<uint64_t> cb_state[2]{{0}, {0}};
        REQUIRE(sdk->SetFrameNotifyCallback(notify_cb, cb_state) == CAM_SDK_OK);

        REQUIRE(sdk->Start() == CAM_SDK_OK);
        // Idempotent second Start()
        REQUIRE(sdk->Start() == CAM_SDK_OK);

        // Borrow first finished 1280x720 NV12 frame & inspect metadata
        cam_sdk_frame_t frame{};
        REQUIRE(sdk->BorrowFrame(2000u, &frame) == CAM_SDK_OK);
        REQUIRE(frame.struct_size == sizeof(cam_sdk_frame_t));
        REQUIRE(frame.frame_seq >= 1ULL);
        REQUIRE(frame.tsc_sof_ns > 0ULL);
        REQUIRE(frame.width == 1280u && frame.height == 720u);
        REQUIRE(frame.y_stride == 1280u && frame.uv_stride == 1280u);
        REQUIRE(frame.y_plane != nullptr && frame.uv_plane != nullptr);
        REQUIRE(frame.active_sensor == CAM_SDK_SENSOR_WIDE);
        REQUIRE(frame.ae.exposure_ns == 10000000ULL);
        REQUIRE(std::fabs(frame.ae.analog_gain - 2.5f) < 0.01f);
        REQUIRE(std::fabs(frame.ae.isp_digital_gain - 1.25f) < 0.01f);
        REQUIRE(std::fabs(frame.ae.scene_lux - 320.0f) < 0.1f);
        REQUIRE(frame.wb.valid == 1u);
        REQUIRE(frame.wb.cct_kelvin == 5200u);
        REQUIRE(std::fabs(frame.wb.gains[0] - 1.8f) < 0.01f);
        REQUIRE(sdk->ReleaseFrame(&frame) == CAM_SDK_OK);

        // Wait briefly to confirm notify callback fired
        for (int i = 0; i < 30 && cb_state[0].load(std::memory_order_relaxed) == 0ULL; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        notify_count.store(cb_state[0].load());
        notify_last_seq.store(cb_state[1].load());
        REQUIRE(notify_count.load() >= 1ULL);
        REQUIRE(notify_last_seq.load() >= 1ULL);

        // Control contract checks
        REQUIRE(sdk->SetZoom(std::numeric_limits<float>::quiet_NaN(), 0u) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk->SetZoom(0.5f, 0u) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk->SetZoom(2.0f, 0x80u) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk->SetZoom(2.0f, CAM_SDK_ZOOM_FLAG_NONE) == CAM_SDK_OK);
        REQUIRE(sdk->SetZoom(1.0f, CAM_SDK_ZOOM_FLAG_LOCK_1X) == CAM_SDK_OK);
        REQUIRE(svc->GetMainCameraSource() == cam::domain::MainCameraSource::FORCE_WIDE);
        REQUIRE(sdk->SetZoom(1.5f, CAM_SDK_ZOOM_FLAG_NONE) == CAM_SDK_OK);
        REQUIRE(svc->GetMainCameraSource() == cam::domain::MainCameraSource::AUTO_SAT);

        REQUIRE(sdk->SetAeRoi(-0.1f, 0.5f, 0.2f, 1.0f) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk->SetAeRoi(0.4f, 0.6f, 0.2f, 1.0f) == CAM_SDK_OK);
        REQUIRE(w_src->ae_roi_calls_.load() >= 1);
        REQUIRE(sdk->SetAeRoi(0.5f, 0.5f, 0.0f, 1.0f) == CAM_SDK_OK);
        REQUIRE(w_src->ae_roi_reset_calls_.load() >= 1);

        REQUIRE(sdk->SetAeLock(1u) == CAM_SDK_OK);
        REQUIRE(w_src->ae_lock_calls_.load() >= 1 && w_src->last_ae_lock_.load());
        REQUIRE(sdk->SetEv(std::numeric_limits<float>::infinity()) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk->SetEv(10.0f) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk->SetEv(-0.75f) == CAM_SDK_OK);
        REQUIRE(std::fabs(w_src->last_ev_.load() - (-0.75f)) < 0.01f);

        // Borrow a subsequent frame after controls and verify ae_locked + ev_offset propagation
        bool saw_controls_in_meta = false;
        for (int attempt = 0; attempt < 25; ++attempt) {
            cam_sdk_frame_t cf{};
            if (sdk->BorrowFrame(200u, &cf) == CAM_SDK_OK) {
                if (cf.ae.ae_locked == 1u && std::fabs(cf.ae.ev_offset - (-0.75f)) < 0.02f) {
                    saw_controls_in_meta = true;
                }
                REQUIRE(sdk->ReleaseFrame(&cf) == CAM_SDK_OK);
                if (saw_controls_in_meta) break;
            }
        }
        REQUIRE(saw_controls_in_meta);
        REQUIRE(sdk->SetAeLock(0u) == CAM_SDK_OK);

        // Photo capture (ZSL)
        char photo_path[512]{};
        REQUIRE(sdk->CapturePhoto(static_cast<cam_sdk_photo_mode_t>(99), photo_path, sizeof(photo_path)) ==
                CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk->CapturePhoto(CAM_SDK_PHOTO_ZSL, photo_path, sizeof(photo_path)) == CAM_SDK_OK);
        REQUIRE(photo_path[0] != '\0');
        REQUIRE(std::filesystem::exists(photo_path));

        // Recording start + non-blocking async stop finalization
        const std::string rec_dir = tmp_dir + "/sdk_video";
        char rec_path[512]{};
        REQUIRE(sdk->StartRecording(rec_dir.c_str(), rec_path, sizeof(rec_path)) == CAM_SDK_OK);
        REQUIRE(rec_path[0] != '\0');

        cam_sdk_stats_t st_rec{};
        REQUIRE(sdk->GetStats(&st_rec) == CAM_SDK_OK);
        REQUIRE(st_rec.rec_state == CAM_SDK_REC_RECORDING);
        REQUIRE(st_rec.max_in_flight == 2u);
        REQUIRE(st_rec.degraded == 0);
        REQUIRE(st_rec.delivered_frames >= 1ULL);

        std::this_thread::sleep_for(std::chrono::milliseconds(140));
        const auto t_rec_stop = std::chrono::steady_clock::now();
        REQUIRE(sdk->StopRecording() == CAM_SDK_OK);
        const auto stop_rec_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - t_rec_stop)
                                     .count();
        REQUIRE(stop_rec_ms < 50);

        bool reached_idle = false;
        for (int i = 0; i < 100; ++i) {
            cam_sdk_stats_t st{};
            REQUIRE(sdk->GetStats(&st) == CAM_SDK_OK);
            if (st.rec_state == CAM_SDK_REC_IDLE) {
                reached_idle = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        REQUIRE(reached_idle);
        REQUIRE(std::filesystem::exists(rec_path));
        REQUIRE(std::filesystem::file_size(rec_path) >= 1280U * 720U * 3U / 2U);
        REQUIRE(std::filesystem::exists(std::string(rec_path) + ".meta.txt"));

        REQUIRE(sdk->Stop() == CAM_SDK_OK);
        // Idempotent second Stop()
        REQUIRE(sdk->Stop() == CAM_SDK_OK);
    }

    // 4. Degraded single-sensor open returns CAM_SDK_E_DEGRADED (> 0) and reports degraded == 1
    {
        cam_sdk_config_t cfg{};
        cfg.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_config_t));
        cfg.abi_version = CAM_SDK_ABI_VERSION;
        cfg.capture_dir = tmp_dir.c_str();
        cam::sdk::ResolvedSdkConfig resolved{};
        REQUIRE(cam::sdk::CamSdkInstance::ValidateConfig(&cfg, resolved) == CAM_SDK_OK);

        auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(FindOverrideConfigPath());
        // If WIDE fails to open and TELE succeeds, DualCameraService enters single-sensor DEGRADED mode.
        auto w_bad = std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE, true);
        auto t_ok = std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE, false);
        auto svc_deg = std::make_shared<cam::application::DualCameraService>(
            w_bad, t_ok, cfg_p, std::make_shared<MockKmd>(),
            std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);

        cam_sdk_status_t deg_st = CAM_SDK_OK;
        auto sdk_deg = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc_deg, true, deg_st);
        REQUIRE(sdk_deg != nullptr);
        REQUIRE(deg_st == CAM_SDK_E_DEGRADED);
        cam_sdk_stats_t st{};
        REQUIRE(sdk_deg->GetStats(&st) == CAM_SDK_OK);
        REQUIRE(st.degraded == 1);
        REQUIRE(sdk_deg->Stop() == CAM_SDK_OK);
    }

    // 5. Item 24: SdkNv12FramePool per-holder attribution, lock-timeout distinction & mask-OFF silence
    {
        auto& lm = cam::LogManager::Instance();
        const uint32_t prev_umd = lm.GetUmdMask();
        const uint32_t prev_trace = lm.GetTraceMask();
        const std::string diag_dir = "/tmp/cam_test_item24_sdk_pool";
        std::filesystem::remove_all(diag_dir, ec);

        // 5a. Mask ON: borrow/release accounting, E_BUSY holder attribution, and empty Borrow CV timeout
        REQUIRE(CAM_SUCCEEDED(lm.InitFileLogging(diag_dir, false)));
        lm.SetUmdMask(UMD_LOG_DEFAULT | UMD_LOG_BUFQ_DIAG);
        lm.SetTraceMask(TRACE_MASK_NONE);
        const std::string log_path = lm.GetUmdLogPath();

        cam::sdk::SdkNv12FramePool dpool(1280u, 720u, 2u);
        dpool.Arm();

        auto push_one = [&](uint64_t sof_ns) -> uint64_t {
            auto* s = dpool.AcquireProducerSlot();
            if (!s) return 0ULL;
            if (!cam::sdk::SdkNv12FramePool::EnsureCpuNv12Buffer(*s, 1280u, 720u)) {
                dpool.AbortProducerSlot(s);
                return 0ULL;
            }
            s->desc.tsc_sof_ns = sof_ns;
            return dpool.PublishProducerSlot(s);
        };

        // Empty Borrow timeout -> [BUFQ_LOCK_TIMEOUT] with avail=2/2 (NOT buffer exhaustion!)
        cam_sdk_frame_t f_to{};
        REQUIRE(dpool.Borrow(15u, &f_to, "Node_Consumer") == CAM_SDK_E_TIMEOUT);

        // Borrow 2 frames by distinct holders -> exhaust pool (avail=0/2)
        REQUIRE(push_one(1000ULL) == 1ULL);
        cam_sdk_frame_t b_ai{};
        REQUIRE(dpool.Borrow(0u, &b_ai, "Node_AI") == CAM_SDK_OK);
        REQUIRE(push_one(2000ULL) == 2ULL);
        cam_sdk_frame_t b_prev{};
        REQUIRE(dpool.Borrow(0u, &b_prev, "Node_Preview") == CAM_SDK_OK);
        REQUIRE(dpool.DiagTracker().InFlight() == 2U);
        REQUIRE(dpool.DiagTracker().Available() == 0U);
        REQUIRE(dpool.DiagTracker().HolderCount("Node_AI") == 1U);
        REQUIRE(dpool.DiagTracker().HolderCount("Node_Preview") == 1U);

        // 3rd borrow fails with E_BUSY and attributes Node_AI & Node_Preview
        cam_sdk_frame_t b_busy{};
        REQUIRE(dpool.Borrow(0u, &b_busy, "Node_Recorder") == CAM_SDK_E_BUSY);

        // Release both -> avail accurately returns to 2/2, in_flight=0
        REQUIRE(dpool.Release(&b_ai) == CAM_SDK_OK);
        REQUIRE(dpool.Release(&b_prev) == CAM_SDK_OK);
        REQUIRE(dpool.DiagTracker().InFlight() == 0U);
        REQUIRE(dpool.DiagTracker().Available() == 2U);

        lm.CloseFiles();
        {
            std::ifstream ifs(log_path);
            REQUIRE(ifs.good());
            const std::string content((std::istreambuf_iterator<char>(ifs)),
                                      std::istreambuf_iterator<char>());
            REQUIRE(content.find("[BUFQ_LOCK_TIMEOUT] pool=SdkNv12FramePool node=Node_Consumer") != std::string::npos);
            REQUIRE(content.find("avail=2/2 in_flight=0") != std::string::npos);
            REQUIRE(content.find("reason=CV_WAIT_TIMEOUT") != std::string::npos);
            REQUIRE(content.find("[BUFQ_NO_BUFFER_DROP] pool=SdkNv12FramePool node=Node_Recorder avail=0/2 in_flight=2") != std::string::npos);
            REQUIRE(content.find("Node_AI:1") != std::string::npos);
            REQUIRE(content.find("Node_Preview:1") != std::string::npos);
            REQUIRE(content.find("reason=POOL_EXHAUSTED_BUSY") != std::string::npos);
        }

        // 5b. Mask OFF: zero [BUFQ_DIAG] log lines emitted
        std::filesystem::remove_all(diag_dir, ec);
        REQUIRE(CAM_SUCCEEDED(lm.InitFileLogging(diag_dir, false)));
        lm.SetUmdMask(UMD_LOG_DEFAULT);
        lm.SetTraceMask(TRACE_MASK_NONE);
        const std::string silent_path = lm.GetUmdLogPath();
        REQUIRE(dpool.Borrow(10u, &f_to, "Node_Consumer") == CAM_SDK_E_TIMEOUT);
        lm.CloseFiles();
        {
            std::ifstream ifs(silent_path);
            REQUIRE(ifs.good());
            const std::string content((std::istreambuf_iterator<char>(ifs)),
                                      std::istreambuf_iterator<char>());
            REQUIRE(content.find("[BUFQ_DIAG]") == std::string::npos);
        }

        lm.SetUmdMask(prev_umd);
        lm.SetTraceMask(prev_trace);
        std::filesystem::remove_all(diag_dir, ec);
    }

    // 6. Zero-copy dmabuf_fd pass-through lifecycle: owner refcounting, Drop-Oldest, double-release,
    //    StopAndWake cleanup, invalid descriptor fail-closed, and CPU fallback co-existence.
    {
        struct FakeDmaOwner {
            int fd{-1};
            std::atomic<int>* release_count{nullptr};
            std::vector<uint8_t> backing_y;
            std::vector<uint8_t> backing_uv;
            ~FakeDmaOwner() {
                if (release_count) {
                    release_count->fetch_add(1, std::memory_order_relaxed);
                }
            }
        };

        // 6a. SdkNv12FramePool AttachNativeNv12Buffer lifecycle
        std::atomic<int> rel_1{0}, rel_2{0}, rel_3{0};
        cam::sdk::SdkNv12FramePool zpool(1280u, 720u, 2u);
        zpool.Arm();

        auto make_owner = [](int fd, uint8_t yv, std::atomic<int>* rc) {
            auto o = std::make_shared<FakeDmaOwner>();
            o->fd = fd;
            o->release_count = rc;
            o->backing_y.assign(1280U * 720U, yv);
            o->backing_uv.assign(1280U * 360U, 128U);
            return o;
        };

        // Reject invalid descriptors (negative fd, short stride, null owner)
        {
            std::atomic<int> rel_bad{0};
            auto* bad_slot = zpool.AcquireProducerSlot();
            REQUIRE(bad_slot != nullptr);
            auto o = make_owner(42, 10, &rel_bad);
            REQUIRE(!cam::sdk::SdkNv12FramePool::AttachNativeNv12Buffer(
                *bad_slot, 1280u, 720u, 1280u, 1280u, -1, o->backing_y.data(), o->backing_uv.data(), o));
            REQUIRE(!cam::sdk::SdkNv12FramePool::AttachNativeNv12Buffer(
                *bad_slot, 1280u, 720u, 640u, 1280u, 42, o->backing_y.data(), o->backing_uv.data(), o));
            REQUIRE(!cam::sdk::SdkNv12FramePool::AttachNativeNv12Buffer(
                *bad_slot, 1280u, 720u, 1280u, 1280u, 42, o->backing_y.data(), o->backing_uv.data(), nullptr));
            REQUIRE(bad_slot->nv12_buf.empty());
            zpool.AbortProducerSlot(bad_slot);
        }

        // Publish frame #1 (fd=101), then evict via Drop-Oldest with frame #2 (fd=102)
        {
            auto* s1 = zpool.AcquireProducerSlot();
            auto o1 = make_owner(101, 55, &rel_1);
            REQUIRE(cam::sdk::SdkNv12FramePool::AttachNativeNv12Buffer(
                *s1, 1280u, 720u, 1280u, 1280u, o1->fd, o1->backing_y.data(), o1->backing_uv.data(), o1));
            REQUIRE(s1->nv12_buf.empty());  // Zero CPU allocation!
            REQUIRE(zpool.PublishProducerSlot(s1) == 1ULL);
        }
        REQUIRE(rel_1.load() == 0);  // Held alive in READY slot
        {
            auto* s2 = zpool.AcquireProducerSlot();
            auto o2 = make_owner(102, 77, &rel_2);
            REQUIRE(cam::sdk::SdkNv12FramePool::AttachNativeNv12Buffer(
                *s2, 1280u, 720u, 1280u, 1280u, o2->fd, o2->backing_y.data(), o2->backing_uv.data(), o2));
            bool evicted = false;
            REQUIRE(zpool.PublishProducerSlot(s2, &evicted) == 2ULL);
            REQUIRE(evicted);
        }
        REQUIRE(rel_1.load() == 1);  // Evicted owner released exactly once
        REQUIRE(rel_2.load() == 0);

        // Borrow #2 (slow consumer), verify zero-copy fd/pointers, double-release safety
        cam_sdk_frame_t zf{};
        REQUIRE(zpool.Borrow(0u, &zf) == CAM_SDK_OK);
        REQUIRE(zf.dmabuf_fd == 102);
        REQUIRE(zf.y_plane != nullptr && zf.y_plane[0] == 77u);
        REQUIRE(zf.uv_plane != nullptr && zf.uv_plane[0] == 128u);
        REQUIRE(rel_2.load() == 0);  // Still alive while borrowed

        REQUIRE(zpool.Release(&zf) == CAM_SDK_OK);
        REQUIRE(zf.dmabuf_fd == -1 && zf.y_plane == nullptr && zf.uv_plane == nullptr);
        REQUIRE(rel_2.load() == 1);  // Released exactly once
        REQUIRE(zpool.Release(&zf) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(rel_2.load() == 1);  // No double-release / double-close

        // StopAndWake releases unconsumed ready DMA-BUF owner cleanly
        {
            auto* s3 = zpool.AcquireProducerSlot();
            auto o3 = make_owner(103, 99, &rel_3);
            REQUIRE(cam::sdk::SdkNv12FramePool::AttachNativeNv12Buffer(
                *s3, 1280u, 720u, 1280u, 1280u, o3->fd, o3->backing_y.data(), o3->backing_uv.data(), o3));
            REQUIRE(zpool.PublishProducerSlot(s3) == 3ULL);
        }
        REQUIRE(rel_3.load() == 0);
        zpool.StopAndWake();
        REQUIRE(rel_3.load() == 1);

        // 6b. CamSdkInstance::SubmitPreviewFrameForTest zero-copy path (empty bgr_data!) + fallback
        cam_sdk_config_t cfg{};
        cfg.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_config_t));
        cfg.abi_version = CAM_SDK_ABI_VERSION;
        cfg.capture_dir = tmp_dir.c_str();
        cam::sdk::ResolvedSdkConfig resolved{};
        REQUIRE(cam::sdk::CamSdkInstance::ValidateConfig(&cfg, resolved) == CAM_SDK_OK);
        auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(FindOverrideConfigPath());
        auto svc_zc = std::make_shared<cam::application::DualCameraService>(
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE),
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE),
            cfg_p, std::make_shared<MockKmd>(),
            std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);
        cam_sdk_status_t st_zc = CAM_SDK_E_FAILED;
        auto sdk_zc = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc_zc, false, st_zc);
        REQUIRE(sdk_zc != nullptr && st_zc == CAM_SDK_OK);
        sdk_zc->Pool().Arm();

        std::atomic<int> pf_rel{0};
        {
            auto pf = std::make_shared<cam::application::LocalPreviewFrame>();
            auto owner = make_owner(205, 123, &pf_rel);
            pf->width = 1280;
            pf->height = 720;
            pf->sof_ts_us = 123456ULL;
            pf->zoom_ratio = 2.0f;
            pf->native_dmabuf_fd = owner->fd;
            pf->native_y_stride = 1280u;
            pf->native_uv_stride = 1280u;
            pf->native_y_plane = owner->backing_y.data();
            pf->native_uv_plane = owner->backing_uv.data();
            pf->native_nv12_owner = owner;
            // bgr_data intentionally empty -> proves zero-copy bypasses BGR->NV12 entirely!
            sdk_zc->SubmitPreviewFrameForTest(pf);
        }
        REQUIRE(pf_rel.load() == 0);
        cam_sdk_frame_t zout{};
        REQUIRE(sdk_zc->BorrowFrame(0u, &zout) == CAM_SDK_OK);
        REQUIRE(zout.dmabuf_fd == 205);
        REQUIRE(zout.tsc_sof_ns == 123456000ULL);
        REQUIRE(std::fabs(zout.zoom - 2.0f) < 0.01f);
        REQUIRE(zout.y_plane != nullptr && zout.y_plane[0] == 123u);
        REQUIRE(sdk_zc->ReleaseFrame(&zout) == CAM_SDK_OK);
        REQUIRE(pf_rel.load() == 1);

        // CPU fallback (dmabuf_fd == -1) continues working seamlessly
        {
            auto pf_cpu = std::make_shared<cam::application::LocalPreviewFrame>();
            pf_cpu->width = 1280;
            pf_cpu->height = 720;
            pf_cpu->bgr_data.assign(1280U * 720U * 3U, 80U);
            sdk_zc->SubmitPreviewFrameForTest(pf_cpu);
        }
        cam_sdk_frame_t cout{};
        REQUIRE(sdk_zc->BorrowFrame(0u, &cout) == CAM_SDK_OK);
        REQUIRE(cout.dmabuf_fd == -1);
        REQUIRE(cout.y_plane != nullptr && cout.uv_plane != nullptr);
        REQUIRE(sdk_zc->ReleaseFrame(&cout) == CAM_SDK_OK);
        sdk_zc->Pool().StopAndWake();
    }

    // 7. Step 3: Bounded NvBufPreviewRing (4 slots) & end-to-end RenderFullResPreviewForFrame ->
    //    CamSdkInstance zero-copy dmabuf_fd pass-through + safe exhaustion fallback + zero leak.
    {
        auto ring = std::make_shared<cam::adapters::outbound::NvBufPreviewRing>(4U);
        REQUIRE(ring->MaxSlots() == 4U);
        REQUIRE(ring->AllocatedCount() == 0U);
        REQUIRE(ring->IdleCount() == 0U);

        std::vector<cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot> held;
        bool alloc_ok = true;
        for (size_t i = 0; i < 4U; ++i) {
            cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot s{};
            if (!ring->Acquire(1280u, 720u, s)) {
                alloc_ok = false;
                break;
            }
            REQUIRE(s.dmabuf_fd >= 0);
            REQUIRE(s.y_plane != nullptr && s.uv_plane != nullptr);
            REQUIRE(s.y_stride >= 1280u && s.uv_stride >= 1280u);
            held.push_back(std::move(s));
        }

        if (alloc_ok) {
            REQUIRE(ring->AllocatedCount() == 4U);
            REQUIRE(ring->IdleCount() == 0U);
            // 5th acquire fails non-blocking when bounded ring is exhausted
            cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot extra{};
            REQUIRE(!ring->Acquire(1280u, 720u, extra));

            // Releasing 1 slot returns it immediately to idle list
            held.pop_back();
            REQUIRE(ring->IdleCount() == 1U);
            REQUIRE(ring->AllocatedCount() == 4U);

            // Odd dimensions rejected fail-closed
            cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot odd{};
            REQUIRE(!ring->Acquire(1279u, 720u, odd));

            held.clear();
            REQUIRE(ring->IdleCount() == 4U);
            ring->ReleaseIdle();
            REQUIRE(ring->IdleCount() == 0U);
            REQUIRE(ring->AllocatedCount() == 0U);
        } else {
            // Non-Jetson / no NvBufSurface runtime: verify clean fail-closed teardown
            held.clear();
            ring->Shutdown();
            REQUIRE(ring->AllocatedCount() == 0U);
        }

        // End-to-end CamSdkInstance Start() -> BorrowFrame() -> ReleaseFrame() -> Stop()
        if (alloc_ok) {
            cam_sdk_config_t cfg{};
            cfg.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_config_t));
            cfg.abi_version = CAM_SDK_ABI_VERSION;
            cfg.max_in_flight = 2u;
            cfg.capture_dir = tmp_dir.c_str();
            cam::sdk::ResolvedSdkConfig resolved{};
            REQUIRE(cam::sdk::CamSdkInstance::ValidateConfig(&cfg, resolved) == CAM_SDK_OK);

            auto w_src = std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE);
            auto t_src = std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE);
            auto cfg_p = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(FindOverrideConfigPath());
            auto svc_e2e = std::make_shared<cam::application::DualCameraService>(
                w_src, t_src, cfg_p, std::make_shared<MockKmd>(),
                std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);
            cam_sdk_status_t st_e2e = CAM_SDK_E_FAILED;
            auto sdk_e2e = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc_e2e, true, st_e2e);
            REQUIRE(sdk_e2e != nullptr && st_e2e == CAM_SDK_OK);
            REQUIRE(sdk_e2e->Start() == CAM_SDK_OK);

            cam_sdk_frame_t ef{};
            REQUIRE(sdk_e2e->BorrowFrame(2000u, &ef) == CAM_SDK_OK);
            REQUIRE(ef.dmabuf_fd >= 0);  // Real NvBufSurface DMA-BUF pass-through!
            REQUIRE(ef.width == 1280u && ef.height == 720u);
            REQUIRE(ef.y_stride >= 1280u && ef.uv_stride >= 1280u);
            REQUIRE(ef.y_plane != nullptr && ef.uv_plane != nullptr);
            REQUIRE(sdk_e2e->ReleaseFrame(&ef) == CAM_SDK_OK);
            REQUIRE(ef.dmabuf_fd == -1);
            REQUIRE(sdk_e2e->Stop() == CAM_SDK_OK);
        }
    }

    // 8. Dual-layer EIS switch: override eisEnable=0 hard-blocks C API; eisEnable=1 allows toggle.
    {
        const std::string cfg_off = tmp_dir + "/override_eis_off.txt";
        const std::string cfg_on = tmp_dir + "/override_eis_on.txt";
        std::filesystem::create_directories(tmp_dir, ec);
        {
            std::ofstream ofs(cfg_off);
            ofs << "eisEnable=0;\n";
        }
        {
            std::ofstream ofs(cfg_on);
            ofs << "eisEnable=1;\n";
        }

        cam_sdk_config_t cfg{};
        cfg.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_config_t));
        cfg.abi_version = CAM_SDK_ABI_VERSION;
        cfg.capture_dir = tmp_dir.c_str();
        cam::sdk::ResolvedSdkConfig resolved{};
        REQUIRE(cam::sdk::CamSdkInstance::ValidateConfig(&cfg, resolved) == CAM_SDK_OK);

        // 8a. Override eisEnable=0 (master gate OFF): SetEisEnabled(1) rejected, stays 0
        auto cfg_p_off = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_off);
        auto svc_off = std::make_shared<cam::application::DualCameraService>(
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE),
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE),
            cfg_p_off, std::make_shared<MockKmd>(),
            std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);
        cam_sdk_status_t st_off = CAM_SDK_E_FAILED;
        auto sdk_off = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc_off, true, st_off);
        REQUIRE(sdk_off != nullptr && st_off == CAM_SDK_OK);

        uint8_t eis_state = 1u;
        REQUIRE(sdk_off->GetEisEnabled(&eis_state) == CAM_SDK_OK && eis_state == 0u);
        REQUIRE(sdk_off->GetEisEnabled(nullptr) == CAM_SDK_E_INVALID_PARAM);
        REQUIRE(sdk_off->SetEisEnabled(1u) == CAM_SDK_E_NOT_SUPPORTED);
        REQUIRE(sdk_off->GetEisEnabled(&eis_state) == CAM_SDK_OK && eis_state == 0u);
        REQUIRE(sdk_off->SetEisEnabled(0u) == CAM_SDK_OK);
        // Before any eisEnable=1 in this process, libnvvpi.so.3 MUST NOT be mapped!
        {
            std::ifstream maps_f("/proc/self/maps");
            std::string line;
            bool vpi_mapped = false;
            while (std::getline(maps_f, line)) {
                if (line.find("libnvvpi.so") != std::string::npos) {
                    vpi_mapped = true;
                    break;
                }
            }
            REQUIRE(!vpi_mapped);
        }
        // Missing libnvvpi.so.3 (dlopen failure) degrades gracefully without crashing
        if (cam::sdk::EisRuntimeAdapter::IsCompiledWithEis()) {
            const pid_t pid = ::fork();
            REQUIRE(pid >= 0);
            if (pid == 0) {
                ::setenv("CAM_VPI_LIB_PATH", "/tmp/nonexistent_libnvvpi_xyz.so", 1);
                cam::sdk::EisRuntimeAdapter adapter;
                adapter.SetActive(true);
                const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                while (std::chrono::steady_clock::now() < dl) {
                    const auto st = adapter.GetStats();
                    if (!st.streams_prewarmed && st.create_count >= 1ULL && !st.backend_ready) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                const auto st = adapter.GetStats();
                adapter.SetActive(false);
                ::_exit((!st.streams_prewarmed && !st.backend_ready) ? 0 : 1);
            }
            int wstatus = 0;
            REQUIRE(::waitpid(pid, &wstatus, 0) == pid);
            REQUIRE(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
        }
        REQUIRE(sdk_off->Stop() == CAM_SDK_OK);

        // 8b. Override eisEnable=1 (master gate ON): runtime toggle ON/OFF succeeds freely
        auto cfg_p_on = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_on);
        auto svc_on = std::make_shared<cam::application::DualCameraService>(
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE),
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE),
            cfg_p_on, std::make_shared<MockKmd>(),
            std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);
        cam_sdk_status_t st_on = CAM_SDK_E_FAILED;
        auto sdk_on = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc_on, true, st_on);
        REQUIRE(sdk_on != nullptr && st_on == CAM_SDK_OK);

        REQUIRE(sdk_on->GetEisEnabled(&eis_state) == CAM_SDK_OK && eis_state == 0u);
        REQUIRE(sdk_on->SetEisEnabled(1u) == CAM_SDK_OK);
        REQUIRE(sdk_on->GetEisEnabled(&eis_state) == CAM_SDK_OK && eis_state == 1u);
        REQUIRE(sdk_on->SetEisEnabled(0u) == CAM_SDK_OK);
        REQUIRE(sdk_on->GetEisEnabled(&eis_state) == CAM_SDK_OK && eis_state == 0u);

        // ReloadConfig back to eisEnable=0 immediately forces effective EIS off
        REQUIRE(sdk_on->SetEisEnabled(1u) == CAM_SDK_OK);
        {
            std::ofstream ofs(cfg_on);
            ofs << "eisEnable=0;\n";
        }
        REQUIRE(CAM_SUCCEEDED(svc_on->ReloadConfig()));
        REQUIRE(sdk_on->GetEisEnabled(&eis_state) == CAM_SDK_OK && eis_state == 0u);
        REQUIRE(sdk_on->SetEisEnabled(1u) == CAM_SDK_E_NOT_SUPPORTED);
        REQUIRE(sdk_on->Stop() == CAM_SDK_OK);
    }

    // -------------------------------------------------------------------------
    // 9. Stage 2: EisNode + ReplayGyroMotionSource + VPI 3.2.4 VIC closed loop
    // -------------------------------------------------------------------------
    {
        const std::string cfg_off = tmp_dir + "/eis_s2_off.txt";
        const std::string cfg_on = tmp_dir + "/eis_s2_on.txt";
        {
            std::ofstream ofs(cfg_off);
            ofs << "eisEnable=0;\n";
        }
        {
            std::ofstream ofs(cfg_on);
            ofs << "eisEnable=1;\n";
        }

        cam_sdk_config_t cfg{};
        cfg.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_config_t));
        cfg.abi_version = CAM_SDK_ABI_VERSION;
        cfg.width = 1280u;
        cfg.height = 720u;
        cfg.fps = 60u;
        cfg.max_in_flight = 2u;
        cfg.capture_dir = tmp_dir.c_str();
        cam::sdk::ResolvedSdkConfig resolved{};
        REQUIRE(cam::sdk::CamSdkInstance::ValidateConfig(&cfg, resolved) == CAM_SDK_OK);

        // 9a. eisEnable=0 -> zero VPI init, while shared DualCameraService gyro ring still works!
        auto svc_off = std::make_shared<cam::application::DualCameraService>(
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE),
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE),
            std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_off),
            std::make_shared<MockKmd>(),
            std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);
        cam_sdk_status_t st_off = CAM_SDK_E_FAILED;
        auto sdk_off = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc_off, true, st_off);
        REQUIRE(sdk_off != nullptr && st_off == CAM_SDK_OK);
        // Production default: no hardcoded /tmp replay CSV loaded automatically
        auto shared_gyro_off = svc_off->GetSharedGyroService();
        REQUIRE(shared_gyro_off != nullptr);
        REQUIRE(!shared_gyro_off->HasDataSource());
        // Shared gyro ring accepts IMU samples & serves time-window queries even when eisEnable=0
        REQUIRE(shared_gyro_off->PushSample({1000000LL, 0.1, 0.2, 0.3}));
        REQUIRE(shared_gyro_off->PushSample({2000000LL, 0.4, 0.5, 0.6}));
        std::vector<cam::domain::GyroSample> q_out;
        REQUIRE(shared_gyro_off->GetSamplesInRange(500000LL, 2500000LL, q_out));
        REQUIRE(q_out.size() == 2U);
        int64_t g_first = 0, g_last = 0;
        REQUIRE(shared_gyro_off->GetTimeBounds(g_first, g_last));
        REQUIRE(g_first == 1000000LL && g_last == 2000000LL);
        // Rejecting EIS enable still leaves zero VPI construction
        REQUIRE(sdk_off->SetEisEnabled(1u) == CAM_SDK_E_NOT_SUPPORTED);
        const auto s_off = sdk_off->EisAdapter().GetStats();
        REQUIRE(!s_off.backend_constructed);
        REQUIRE(s_off.create_count == 0ULL);
        REQUIRE(s_off.destroy_count == 0ULL);
        REQUIRE(sdk_off->Stop() == CAM_SDK_OK);

        // 9b. eisEnable=1 -> explicit replay adapter + prewarmed 2-slot NvBuf + VPI VIC closed loop
        auto svc_on = std::make_shared<cam::application::DualCameraService>(
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::WIDE),
            std::make_shared<MockSdkCameraSource>(cam::domain::CameraId::TELE),
            std::make_shared<cam::adapters::outbound::TxtConfigProvider>(cfg_on),
            std::make_shared<MockKmd>(),
            std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72), tmp_dir, 4);
        cam_sdk_status_t st_on = CAM_SDK_E_FAILED;
        auto sdk_on = cam::sdk::CamSdkInstance::CreateWithService(resolved, svc_on, true, st_on);
        REQUIRE(sdk_on != nullptr && st_on == CAM_SDK_OK);
        REQUIRE(!svc_on->GetSharedGyroService()->HasDataSource());
        if (cam::sdk::EisRuntimeAdapter::IsCompiledWithEis()) {
            REQUIRE(sdk_on->EisAdapter().EnableReplayGyroFromCsv(
                "/tmp/cam_handoff/replay_gyro_sample.csv"));
            REQUIRE(svc_on->GetSharedGyroService()->HasDataSource());
        }

        // Before SetEisEnabled(1): still lazy (no VPI context constructed)
        REQUIRE(!sdk_on->EisAdapter().GetStats().backend_constructed);
        REQUIRE(sdk_on->EisAdapter().GetStats().create_count == 0ULL);

        REQUIRE(sdk_on->SetEisEnabled(1u) == CAM_SDK_OK);
        REQUIRE(sdk_on->EisAdapter().IsActive());

        // Verify PipelineTopology / EisNode contract & async cold-init + async toggle
        if (cam::sdk::EisRuntimeAdapter::IsCompiledWithEis()) {
            // Immediately after SetEisEnabled(1), CreateTopologyNode must return a non-null noop
            // EisNode (never nullptr -> zero drq.cpp "NodeFactory missing type EisNode" errors).
            {
                cam::core::NodeBuildContext bc_warm{};
                bc_warm.request_id = 41ULL;
                bc_warm.eis_enabled = true;
                auto warm_node = sdk_on->EisAdapter().CreateTopologyNode(bc_warm);
                REQUIRE(warm_node != nullptr);
                REQUIRE(std::string(warm_node->Name()) == "EisNode");
                REQUIRE(warm_node->IsDetached());
                cam::core::NodeExecContext wctx{};
                wctx.request_id = 41ULL;
                REQUIRE(warm_node->Execute(wctx) == CAM_RESULT_SCENE_NOT_MATCHED);
            }
            auto wait_for_stats = [&](auto pred, int timeout_ms) {
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(timeout_ms);
                while (std::chrono::steady_clock::now() < deadline) {
                    const auto st = sdk_on->EisAdapter().GetStats();
                    if (pred(st)) return true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                return pred(sdk_on->EisAdapter().GetStats());
            };

            // Async cold init completes off caller/hot path WITH streams + 2-slot NvBuf + VIC pipeline prewarmed
            REQUIRE(wait_for_stats(
                [](const cam::sdk::EisRuntimeStats& s) {
                    return s.backend_ready && s.streams_prewarmed &&
                           s.pipeline_prewarmed && s.prewarmed_dst_slots == 2U &&
                           s.dst_ring_allocated == 2U &&
                           s.backend_constructed && s.gyro_loaded;
                },
                3000));

            // Verify EIS_Worker, EIS_VpiRot, and any VPI "Work queue" threads are isolated
            // off Core 1 (PrevRender) & Cores 2/3 (KMD)
            if (::sysconf(_SC_NPROCESSORS_ONLN) >= 6) {
                DIR* tdir = ::opendir("/proc/self/task");
                REQUIRE(tdir != nullptr);
                int checked_eis_threads = 0;
                while (struct dirent* ent = ::readdir(tdir)) {
                    if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
                    std::ifstream comm_f(std::string("/proc/self/task/") + ent->d_name + "/comm");
                    std::string comm;
                    if (!std::getline(comm_f, comm)) continue;
                    if (comm == "EIS_Worker" || comm == "EIS_VpiRot" || comm == "Work queue") {
                        cpu_set_t mask;
                        CPU_ZERO(&mask);
                        const pid_t tid = static_cast<pid_t>(std::atoi(ent->d_name));
                        REQUIRE(::sched_getaffinity(tid, sizeof(mask), &mask) == 0);
                        REQUIRE(!CPU_ISSET(1, &mask));
                        REQUIRE(!CPU_ISSET(2, &mask));
                        REQUIRE(!CPU_ISSET(3, &mask));
                        if (comm == "EIS_Worker" || comm == "EIS_VpiRot") {
                            ++checked_eis_threads;
                        }
                    }
                }
                ::closedir(tdir);
                REQUIRE(checked_eis_threads == 2);
            }

            cam::core::NodeBuildContext bc{};
            bc.request_id = 42ULL;
            bc.eis_enabled = true;
            auto eis_node = sdk_on->EisAdapter().CreateTopologyNode(bc);
            REQUIRE(eis_node != nullptr);
            REQUIRE(std::string(eis_node->Name()) == "EisNode");
            REQUIRE(eis_node->IsDetached());

            cam::core::PropertyBus req_props;
            cam::core::PropertyBus sticky_props;
            cam::core::NodeExecContext nctx{};
            nctx.request_id = 42ULL;
            nctx.req_props = &req_props;
            nctx.sticky_props = &sticky_props;
            const CamResult nrc = eis_node->Execute(nctx);
            REQUIRE(nrc == CAM_RESULT_SUCCESS);
            REQUIRE(req_props.Has(cam::core::PropertyId::kPropEisWarpMatrix));
            REQUIRE(sticky_props.Has(cam::core::PropertyId::kPropEisWarpMatrix));

            const auto s_node = sdk_on->EisAdapter().GetStats();
            REQUIRE(s_node.gyro_loaded);
            REQUIRE(s_node.gyro_sample_count == 10000ULL);
            REQUIRE(s_node.last_cutoff_hz == 1.5 || s_node.last_cutoff_hz == 2.0);
            REQUIRE(s_node.node_exec_count == 1ULL);

            // Feed real NvBufPreviewRing 1280x720 NV12 dmabuf_fd through EisRuntimeAdapter -> VPI VIC
            cam::adapters::outbound::NvBufPreviewRing src_ring(2U);
            cam::adapters::outbound::NvBufPreviewRing::AcquiredSlot src_slot{};
            if (src_ring.Acquire(1280u, 720u, src_slot)) {
                auto pf = std::make_shared<cam::application::LocalPreviewFrame>();
                pf->width = 1280;
                pf->height = 720;
                pf->wide_seq = 10ULL;
                pf->sof_ts_us = 100000ULL;
                pf->zoom_ratio = 1.0f;
                pf->native_dmabuf_fd = src_slot.dmabuf_fd;
                pf->native_y_stride = src_slot.y_stride;
                pf->native_uv_stride = src_slot.uv_stride;
                pf->native_y_plane = src_slot.y_plane;
                pf->native_uv_plane = src_slot.uv_plane;
                pf->native_nv12_owner = src_slot.owner;

                sdk_on->Pool().Arm();
                sdk_on->SubmitPreviewFrameForTest(pf);
                cam_sdk_frame_t borrowed{};
                borrowed.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_frame_t));
                REQUIRE(sdk_on->BorrowFrame(500u, &borrowed) == CAM_SDK_OK);
                REQUIRE(borrowed.dmabuf_fd >= 0);

                const auto s_after_on = sdk_on->EisAdapter().GetStats();
                REQUIRE(s_after_on.backend_constructed);
                REQUIRE(s_after_on.create_count == 1ULL);
                REQUIRE(s_after_on.destroy_count == 0ULL);
                REQUIRE(s_after_on.processed_frames == 1ULL);
                REQUIRE(s_after_on.backend_total_payloads == 2ULL);  // 1 prewarm + 1 frame
                REQUIRE(s_after_on.dst_ring_allocated == 2U);        // zero lazy allocation on frame 1
                REQUIRE(sdk_on->ReleaseFrame(&borrowed) == CAM_SDK_OK);

                // Toggle 1 -> 0: returns non-blocking and tears down asynchronously (no leak)
                const auto t_off0 = std::chrono::steady_clock::now();
                REQUIRE(sdk_on->SetEisEnabled(0u) == CAM_SDK_OK);
                const auto off_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_off0).count();
                REQUIRE(off_ms < 20);
                REQUIRE(wait_for_stats(
                    [](const cam::sdk::EisRuntimeStats& s) {
                        return !s.backend_constructed && !s.backend_ready &&
                               s.create_count == 1ULL && s.destroy_count == 1ULL &&
                               s.dst_ring_allocated == 0U;
                    },
                    3000));

                // Toggle 0 -> 1: async re-init, then warp frame #2 cleanly
                REQUIRE(sdk_on->SetEisEnabled(1u) == CAM_SDK_OK);
                REQUIRE(wait_for_stats(
                    [](const cam::sdk::EisRuntimeStats& s) {
                        return s.backend_ready && s.backend_constructed && s.create_count == 2ULL;
                    },
                    3000));
                pf->wide_seq = 11ULL;
                pf->sof_ts_us = 116667ULL;
                sdk_on->SubmitPreviewFrameForTest(pf);
                borrowed = cam_sdk_frame_t{};
                borrowed.struct_size = static_cast<uint32_t>(sizeof(cam_sdk_frame_t));
                REQUIRE(sdk_on->BorrowFrame(500u, &borrowed) == CAM_SDK_OK);
                REQUIRE(borrowed.dmabuf_fd >= 0);
                REQUIRE(sdk_on->ReleaseFrame(&borrowed) == CAM_SDK_OK);

                const auto s_re_on = sdk_on->EisAdapter().GetStats();
                REQUIRE(s_re_on.backend_constructed);
                REQUIRE(s_re_on.create_count == 2ULL);
                REQUIRE(s_re_on.destroy_count == 1ULL);
                REQUIRE(s_re_on.processed_frames == 2ULL);
                REQUIRE(s_re_on.backend_total_payloads == 4ULL);  // 2*(1 prewarm + 1 frame)

                // Final OFF cleans up second backend instance asynchronously
                REQUIRE(sdk_on->SetEisEnabled(0u) == CAM_SDK_OK);
                REQUIRE(wait_for_stats(
                    [](const cam::sdk::EisRuntimeStats& s) {
                        return !s.backend_constructed && s.create_count == s.destroy_count &&
                               s.dst_ring_allocated == 0U;
                    },
                    3000));
            }
            src_ring.Shutdown();
        }
        REQUIRE(sdk_on->Stop() == CAM_SDK_OK);
    }

    // -------------------------------------------------------------------------
    // 10. Stage 3 (Item 29): Hard-cap enforcement across pools & rings
    // -------------------------------------------------------------------------
    {
        // 10a. PreviewFrameBufferPool hard cap prevents unbounded overflow allocations
        auto pf_pool = std::make_shared<cam::application::PreviewFrameBufferPool>(5U);
        REQUIRE(pf_pool->MaxBuffers() == 5U);
        REQUIRE(pf_pool->HardCap() == 7U);
        std::vector<std::shared_ptr<cam::application::LocalPreviewFrame>> held;
        for (size_t i = 0; i < 7U; ++i) {
            auto f = pf_pool->Acquire("TestCap");
            REQUIRE(f != nullptr);
            held.push_back(std::move(f));
        }
        REQUIRE(pf_pool->LiveCount() == 7U);
        REQUIRE(pf_pool->Acquire("TestCap") == nullptr);
        REQUIRE(pf_pool->HardCapRejects() == 1ULL);
        held.pop_back();
        auto reacquired = pf_pool->Acquire("TestCap");
        REQUIRE(reacquired != nullptr);
        reacquired.reset();
        held.clear();
        REQUIRE(pf_pool->LiveCount() == 5U);
        pf_pool->Shutdown();
        REQUIRE(pf_pool->LiveCount() == 0U);

        // 10b. ByteBufferPool hard-clamps caller capacity to [1, 16]
        cam::core::ByteBufferPool bb_pool(1000U);
        REQUIRE(bb_pool.GetStats().max_buffers == 16U);

        // 10c. SharedGyroRingService strictly bounds ring depth
        cam::domain::SharedGyroRingService gyro_cap(4U);
        for (int64_t i = 1; i <= 10; ++i) {
            REQUIRE(gyro_cap.PushSample({i * 1000000LL, 0.0, 0.0, static_cast<double>(i)}));
        }
        REQUIRE(gyro_cap.Size() == 4U);
        int64_t gf = 0, gl = 0;
        REQUIRE(gyro_cap.GetTimeBounds(gf, gl));
        REQUIRE(gf == 7000000LL && gl == 10000000LL);

        // 10d. NvBufPreviewRing hard-clamps max_slots to [1, 8]
        cam::adapters::outbound::NvBufPreviewRing nv_cap(99U);
        REQUIRE(nv_cap.MaxSlots() == 8U);
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::cout << "[test_cam_sdk_integration] ALL SDK INTEGRATION CHECKS PASSED!\n";
    return 0;
}
