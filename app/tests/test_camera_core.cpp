#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#include "adapters/outbound/txt_config_provider.hpp"
#include "application/dual_camera_service.hpp"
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
    explicit MockCameraSource(bool succeed_open) : succeed_open_(succeed_open) {}
    CamResult Open(const cam::domain::CameraProfile&) override {
        open_ = succeed_open_;
        return succeed_open_ ? CAM_RESULT_SUCCESS : CAM_RESULT_E_IO;
    }
    CamResult ReadFrame(cam::domain::FrameBuffer& out_frame) override {
        if (!open_) return CAM_RESULT_E_NOT_READY;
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
    // 1. Verify semicolon + newline + hex parsing in TxtConfigProvider
    cam::domain::OverrideSettings parsed{};
    const std::string sample =
        "# comment line\n"
        "traceMask=0x0003; kmdLogMask=0x12345;\n"
        "umdLogMask=0x0003 # 0b11 = STATUS | AE\n";
    CamResult r = cam::adapters::outbound::TxtConfigProvider::ParseContent(sample, parsed);
    REQUIRE(CAM_SUCCEEDED(r));
    REQUIRE(parsed.trace_mask == 0x0003U);
    REQUIRE(parsed.kmd_log_mask == 0x12345U);
    REQUIRE(parsed.umd_log_mask == (UMD_LOG_STATUS | UMD_LOG_AE));
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_STATUS));
    REQUIRE(CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_AE));
    REQUIRE(!CAM_MASK_ENABLED(parsed.umd_log_mask, UMD_LOG_ZOOM));

    // 2. Verify actual workspace config file loads cleanly
    auto real_cfg = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(
        "/home/aa/Camera/config/cam_override_settings.txt");
    cam::domain::OverrideSettings real_settings{};
    REQUIRE(CAM_SUCCEEDED(real_cfg->Load(real_settings)));
    REQUIRE(real_settings.kmd_log_mask == KMD_LOG_DEFAULT);
    REQUIRE(real_settings.umd_log_mask == UMD_LOG_DEFAULT);

    // 3. Verify Hexagonal DualCameraService graceful degradation (Wide OK, Tele fails -> E_DEGRADED)
    auto wide_ok = std::make_shared<MockCameraSource>(true);
    auto tele_fail = std::make_shared<MockCameraSource>(false);
    auto mock_kmd = std::make_shared<MockKmdControl>();
    auto mock_comp = std::make_shared<MockComposer>();

    cam::application::DualCameraService svc(wide_ok, tele_fail, real_cfg, mock_kmd, mock_comp);
    cam::domain::CameraProfile wp{cam::domain::CameraId::WIDE, 0, 1280, 720, 30, "WIDE"};
    cam::domain::CameraProfile tp{cam::domain::CameraId::TELE, 1, 1280, 720, 30, "TELE"};
    CamResult init_res = svc.Initialize(wp, tp);
    REQUIRE(CAM_IS_DEGRADED(init_res));
    REQUIRE(svc.IsDegraded());
    REQUIRE(mock_kmd->last_kmd == KMD_LOG_DEFAULT);

    // 4. Verify CamResult scene gating macro
    CamResult night_res = CAM_RESULT_SCENE_NOT_MATCHED;
    REQUIRE(CAM_IS_SCENE_NOT_MATCHED(night_res));
    REQUIRE(!CAM_FAILED(night_res));

    std::cout << "[test_camera_core] ALL TESTS PASSED!\n";
    return 0;
}
