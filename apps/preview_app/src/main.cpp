#include <malloc.h>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include "http_mjpeg_server.hpp"
#ifdef CAM_HAS_GST_BACKEND
#include "cam_core/adapters/gst_appsink_source.hpp"
#endif
#include "cam_core/adapters/kmd_sysfs_adapter.hpp"
#include "cam_core/adapters/libargus_source.hpp"
#include "cam_core/adapters/opencv_frame_composer.hpp"
#include "cam_core/adapters/txt_config_provider.hpp"
#include "cam_chi/dual_camera_service.hpp"
#include "cam_logger.hpp"

namespace {

std::atomic<bool> g_stop_requested{false};

void SignalHandler(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

void PrintUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --port <N>          HTTP MJPEG port (default: 8080)\n"
              << "  --width <N>         Capture width per sensor (default: 1280)\n"
              << "  --height <N>        Capture height per sensor (default: 720)\n"
              << "  --still-width <N>   Optional dedicated StillStream width (0 = mode native)\n"
              << "  --still-height <N>  Optional dedicated StillStream height (0 = mode native)\n"
              << "  --fps <N>           Capture FPS (default: 30)\n"
              << "  --backend argus|gst Camera backend (default: argus = native libargus HW SOF)\n"
              << "  --config <path>     Override settings txt\n"
              << "  --log-dir <dir>     Offline log directory (default: /home/aa/Camera/logs)\n"
              << "  --console-log       Also echo UMD logs to stderr (default: file only)\n"
              << "  --help              Show this help\n";
}

}  // namespace

int main(int argc, char** argv) {
    uint16_t port = 8080;
    int width = 1280;
    int height = 720;
    int still_width = 0;
    int still_height = 0;
    int fps = 30;
    std::string backend = "argus";
    std::string config_path = "/home/aa/Camera/config/cam_override_settings.txt";
    std::string log_dir = "/home/aa/Camera/logs";
    bool console_log = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--port" && i + 1 < argc) {
            port = static_cast<uint16_t>(std::atoi(argv[++i]));
        } else if (arg == "--width" && i + 1 < argc) {
            width = std::atoi(argv[++i]);
        } else if (arg == "--height" && i + 1 < argc) {
            height = std::atoi(argv[++i]);
        } else if (arg == "--still-width" && i + 1 < argc) {
            still_width = std::atoi(argv[++i]);
        } else if (arg == "--still-height" && i + 1 < argc) {
            still_height = std::atoi(argv[++i]);
        } else if (arg == "--fps" && i + 1 < argc) {
            fps = std::atoi(argv[++i]);
        } else if (arg == "--backend" && i + 1 < argc) {
            backend = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--log-dir" && i + 1 < argc) {
            log_dir = argv[++i];
        } else if (arg == "--console-log") {
            console_log = true;
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return 0;
        }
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

    (void)cam::LogManager::Instance().InitFileLogging(log_dir, console_log);

    // Composition Root: plug LibArgusSource (true HW SOF + 3A meta) or GstAppsinkSource
    std::shared_ptr<cam::ports::ICameraSource> wide_src;
    std::shared_ptr<cam::ports::ICameraSource> tele_src;
    if (backend == "gst") {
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
    auto cfg_provider = std::make_shared<cam::adapters::outbound::TxtConfigProvider>(config_path);
    auto kmd_ctrl = std::make_shared<cam::adapters::outbound::KmdSysfsAdapter>();
    auto composer = std::make_shared<cam::adapters::outbound::OpenCvFrameComposer>(72);

    auto service = std::make_shared<cam::application::DualCameraService>(
        wide_src, tele_src, cfg_provider, kmd_ctrl, composer);

    cam::domain::CameraProfile wide_prof{
        cam::domain::CameraId::WIDE, 0, width, height, fps, "CAM0: WIDE (120deg)",
        still_width, still_height, true};
    cam::domain::CameraProfile tele_prof{
        cam::domain::CameraId::TELE, 1, width, height, fps, "CAM1: TELE (77deg+12mm)",
        still_width, still_height, false};

    CamResult init_res = service->Initialize(wide_prof, tele_prof);
    if (CAM_FAILED(init_res)) {
        UMD_LOG_ERR(UMD_LOG_STATUS, init_res, "DualCameraService initialization failed");
        return 1;
    }

    if (CAM_IS_DEGRADED(init_res)) {
        UMD_LOG(UMD_LOG_STATUS, "Continuing in DEGRADED mode (one camera available)");
    }

    (void)service->Start();

    cam::adapters::inbound::HttpMjpegServer server(service, port);
    CamResult srv_res = server.Start();
    if (CAM_FAILED(srv_res)) {
        UMD_LOG_ERR(UMD_LOG_STATUS, srv_res, "Failed to start HTTP server on port %u", port);
        (void)service->Stop();
        return 1;
    }

    std::cout << "Dual IMX219 preview running on port " << port
              << " | UMD log: " << cam::LogManager::Instance().GetUmdLogPath() << "\n";

    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    (void)server.Stop();
    (void)service->Stop();
    cam::LogManager::Instance().CloseFiles();
    return 0;
}
