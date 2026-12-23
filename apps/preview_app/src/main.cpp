#include <malloc.h>
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include "app_config_cli.hpp"
#include "http_mjpeg_server.hpp"
#ifdef CAM_HAS_GST_BACKEND
#include "cam_core/adapters/gst_appsink_source.hpp"
#endif
#include "cam_core/adapters/kmd_sysfs_adapter.hpp"
#include "cam_core/adapters/libargus_source.hpp"
#include "cam_core/adapters/opencv_frame_composer.hpp"
#include "cam_core/adapters/txt_config_provider.hpp"
#include "cam_core/thread_affinity.hpp"
#include "cam_chi/dual_camera_service.hpp"
#include "cam_logger.hpp"

namespace {

std::atomic<bool> g_stop_requested{false};

void SignalHandler(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

}  // namespace

int main(int argc, char** argv) {
    cam::app::AppCliOptions opts{};
    std::string cli_err;
    const CamResult cli_res = cam::app::ParseAppCliArgs(argc, argv, opts, cli_err);
    if (CAM_FAILED(cli_res)) {
        std::cerr << "[ERROR] " << cli_err << "\n" << cam::app::FormatAppUsage(argv[0]);
        return 1;
    }
    if (opts.show_help) {
        std::cout << cam::app::FormatAppUsage(argv[0]);
        return 0;
    }

    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);

    // Embedded 4GB RAM allocator & CUDA lazy-loading hygiene: single glibc arena + 64KB mmap/trim
    // + lazy CUDA module loading so HDR/SAT bursts & Argus client libs leave minimal RSS bloat!
    (void)::mallopt(M_ARENA_MAX, 1);
    (void)::mallopt(M_TRIM_THRESHOLD, 64 * 1024);
    (void)::mallopt(M_MMAP_THRESHOLD, 64 * 1024);
    (void)::setenv("CUDA_MODULE_LOADING", "LAZY", 1);
    (void)::setenv("CUDA_ENABLE_MODULE_LAZY_LOADING", "1", 1);

    // Prevent SSH X11 forwarding (e.g. DISPLAY=localhost:10.0) from breaking headless Tegra
    // EGLStream::FrameConsumer::create() with BadParameter!
    (void)::unsetenv("DISPLAY");

    // Pin main thread & any early library helper threads away from dedicated 60fps sensor cores
    // (Core 2=CAM0, Core 3=CAM1) BEFORE creating LibArgusSource / DualCameraService.
    (void)cam::core::PinCurrentThreadToNonSensorCores();
    (void)cam::core::EnforceProcessNonKmdAffinity();

    (void)cam::LogManager::Instance().InitFileLogging(opts.log_dir, opts.console_log);
    // Opportunistically protect nvargus-daemon (moderate CFS nice -10, zero clock locking) so
    // background CPU stress cannot starve Argus capture/ISP threads into 25-35ms frame gaps.
    (void)cam::core::BoostProcessNiceByName("nvargus-daemon", -10);

    auto cfg_provider = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(opts.config_path);
    {
        cam::domain::OverrideSettings startup_cfg{};
        const CamResult cfg_res = cfg_provider->Load(startup_cfg);
        if (CAM_SUCCEEDED(cfg_res)) {
            std::string cfg_err;
            const CamResult fmt_res =
                cam::app::ResolveCaptureFormatWithConfig(opts, startup_cfg, cfg_err);
            if (CAM_FAILED(fmt_res)) {
                UMD_LOG_ERR(UMD_LOG_CONFIG, fmt_res, "Startup capture format invalid: %s",
                            cfg_err.c_str());
                std::cerr << "[ERROR] " << cfg_err << "\n";
                return 1;
            }
        } else {
            UMD_LOG(UMD_LOG_CONFIG,
                    "startup config pre-load skipped (%s); using CLI/default capture format",
                    CamResultToStr(cfg_res));
        }
    }

    // Composition Root: plug LibArgusSource (true HW SOF + 3A meta) or GstAppsinkSource
    std::shared_ptr<cam::ports::ICameraSource> wide_src;
    std::shared_ptr<cam::ports::ICameraSource> tele_src;
    if (opts.backend == "gst") {
#ifdef CAM_HAS_GST_BACKEND
        wide_src = std::make_shared<cam::adapters::outbound::GstAppsinkSource>();
        tele_src = std::make_shared<cam::adapters::outbound::GstAppsinkSource>();
#else
        std::cerr << "[WARN] GStreamer backend disabled at build time (-DCAM_ENABLE_GST_BACKEND=OFF); using argus.\n";
        wide_src = std::make_shared<cam::adapters::outbound::LibArgusSource>();
        tele_src = std::make_shared<cam::adapters::outbound::LibArgusSource>();
#endif
    } else {
        wide_src = std::make_shared<cam::adapters::outbound::LibArgusSource>();
        tele_src = std::make_shared<cam::adapters::outbound::LibArgusSource>();
    }
    auto kmd_ctrl = std::make_shared<cam::adapters::outbound::KmdSysfsAdapter>();
    auto composer = std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72);

    auto service = std::make_shared<cam::application::DualCameraService>(
        wide_src, tele_src, cfg_provider, kmd_ctrl, composer);

    cam::domain::CameraProfile wide_prof{
        cam::domain::CameraId::WIDE, 0, opts.width, opts.height, opts.fps, "CAM0: WIDE (120deg)",
        opts.still_width, opts.still_height, true, true, opts.pixel_format};
    cam::domain::CameraProfile tele_prof{
        cam::domain::CameraId::TELE, 1, opts.width, opts.height, opts.fps, "CAM1: TELE (77deg+12mm)",
        opts.still_width, opts.still_height, false, true, opts.pixel_format};

    CamResult init_res = service->Initialize(wide_prof, tele_prof);
    if (CAM_FAILED(init_res)) {
        UMD_LOG_ERR(UMD_LOG_STATUS, init_res, "DualCameraService initialization failed");
        return 1;
    }

    if (CAM_IS_DEGRADED(init_res)) {
        UMD_LOG(UMD_LOG_STATUS, "Continuing in DEGRADED mode (one camera available)");
    }

    (void)service->Start();

    cam::adapters::inbound::HttpMjpegServer server(service, opts.port);
    CamResult srv_res = server.Start();
    if (CAM_FAILED(srv_res)) {
        UMD_LOG_ERR(UMD_LOG_STATUS, srv_res, "Failed to start HTTP server on port %u", opts.port);
        (void)service->Stop();
        return 1;
    }
    (void)cam::core::EnforceProcessNonKmdAffinity();

    std::cout << "Dual IMX219 preview running on port " << opts.port
              << " (" << opts.width << "x" << opts.height << "@" << opts.fps << "fps "
              << cam::domain::PixelFormatToStr(opts.pixel_format) << ")"
              << " | UMD log: " << cam::LogManager::Instance().GetUmdLogPath() << "\n";

    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    (void)server.Stop();
    (void)service->Stop();
    cam::LogManager::Instance().CloseFiles();
    return 0;
}
