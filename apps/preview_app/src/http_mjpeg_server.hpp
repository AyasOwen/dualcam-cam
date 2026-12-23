#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

#include "cam_chi/dual_camera_service.hpp"

namespace cam::adapters::inbound {

class HttpMjpegServer {
public:
    HttpMjpegServer(std::shared_ptr<application::DualCameraService> service,
                    uint16_t port = 8080);
    ~HttpMjpegServer();

    CamResult Start();
    CamResult Stop();
    uint16_t GetPort() const noexcept { return port_; }
    int ActiveMjpegClients() const noexcept { return active_mjpeg_clients_.load(std::memory_order_relaxed); }

    // Unit-testable HTTP /format query & runtime switch handler (socket-free)
    static void HandleFormatRequest(application::DualCameraService& service,
                                    const std::string& path,
                                    int& out_http_status,
                                    std::string& out_json_body);

private:
    void AcceptLoop();
    void HandleClient(int client_fd);
    void ServeHtmlIndex(int client_fd);
    void ServeMjpegStream(int client_fd, domain::PreviewMode mode);
    void ServeSnapshot(int client_fd);
    void ServeReloadConfig(int client_fd);
    void ServeStats(int client_fd);
    void ServeModeSwitch(int client_fd, const std::string& path);
    void ServeCaptureYuv(int client_fd);
    void ServeVideoStream(int client_fd, const std::string& path);
    void ServeStreams(int client_fd);
    void ServeThreeASync(int client_fd, const std::string& path);
    void ServeDrqStats(int client_fd);
    void ServeZoom(int client_fd, const std::string& path);
    void ServeMainCam(int client_fd, const std::string& path);
    void ServeScene(int client_fd, const std::string& path);
    void ServeAeRoi(int client_fd, const std::string& path);
    void ServeLsc(int client_fd, const std::string& path);
    void ServeFormat(int client_fd, const std::string& path);
    void ServeCapturePhoto(int client_fd, const std::string& path);
    void ServeSnapshotMode(int client_fd, domain::PreviewMode mode);
    void ServeLocalPreview(int client_fd, const std::string& path);
    static bool SendAll(int fd, const void* data, size_t len);

    std::shared_ptr<application::DualCameraService> service_;
    uint16_t port_;
    int listen_fd_{-1};
    std::atomic<bool> running_{false};
    std::atomic<int> active_mjpeg_clients_{0};
    std::thread accept_thread_;
};

}  // namespace cam::adapters::inbound
