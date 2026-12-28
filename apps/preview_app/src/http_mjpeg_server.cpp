#include "http_mjpeg_server.hpp"
#include "cam_core/thread_affinity.hpp"
#include "app_config_cli.hpp"

#include <arpa/inet.h>
#include <malloc.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "cam_logger.hpp"

namespace cam::adapters::inbound {

namespace {

constexpr int kMaxMjpegClients = 4;

double ReadSelfRssMb() {
    std::ifstream ifs("/proc/self/statm");
    unsigned long size_pages = 0, rss_pages = 0;
    if (!(ifs >> size_pages >> rss_pages)) return 0.0;
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    return static_cast<double>(rss_pages) * static_cast<double>(page_sz > 0 ? page_sz : 4096L) /
           (1024.0 * 1024.0);
}

void ReadSelfSmapsMb(double& out_rss_mb, double& out_pss_mb) {
    out_rss_mb = ReadSelfRssMb();
    out_pss_mb = out_rss_mb;
    std::ifstream ifs("/proc/self/smaps_rollup");
    if (!ifs.is_open()) return;
    std::string line;
    while (std::getline(ifs, line)) {
        unsigned long kb = 0;
        if (line.rfind("Rss:", 0) == 0 && std::sscanf(line.c_str() + 4, "%lu", &kb) == 1) {
            out_rss_mb = static_cast<double>(kb) / 1024.0;
        } else if (line.rfind("Pss:", 0) == 0 && std::sscanf(line.c_str() + 4, "%lu", &kb) == 1) {
            out_pss_mb = static_cast<double>(kb) / 1024.0;
        }
    }
}

}  // namespace

HttpMjpegServer::HttpMjpegServer(
    std::shared_ptr<application::DualCameraService> service,
    uint16_t port)
    : service_(std::move(service)), port_(port) {}

HttpMjpegServer::~HttpMjpegServer() {
    (void)Stop();
}

CamResult HttpMjpegServer::Start() {
    if (running_.exchange(true)) {
        return CAM_RESULT_SUCCESS;
    }

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        running_.store(false);
        return CAM_RESULT_E_IO;
    }

    int opt = 1;
    (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port_);

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        running_.store(false);
        return CAM_RESULT_E_IO;
    }

    if (::listen(listen_fd_, 16) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        running_.store(false);
        return CAM_RESULT_E_IO;
    }

    busy_workers_.store(0U, std::memory_order_relaxed);
    http_workers_.clear();
    http_workers_.reserve(kHttpWorkerCount);
    for (size_t i = 0; i < kHttpWorkerCount; ++i) {
        http_workers_.emplace_back(&HttpMjpegServer::HttpWorkerLoop, this);
    }
    accept_thread_ = std::thread(&HttpMjpegServer::AcceptLoop, this);
    UMD_LOG(UMD_LOG_STATUS, "HTTP MJPEG preview server listening on 0.0.0.0:%u", port_);
    return CAM_RESULT_SUCCESS;
}

CamResult HttpMjpegServer::Stop() {
    if (!running_.exchange(false)) {
        return CAM_RESULT_SUCCESS;
    }
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lk(worker_mtx_);
        worker_cv_.notify_all();
    }
    for (auto& w : http_workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    http_workers_.clear();
    {
        std::lock_guard<std::mutex> lk(worker_mtx_);
        while (!client_q_.empty()) {
            ::close(client_q_.front());
            client_q_.pop_front();
        }
    }
    UMD_LOG(UMD_LOG_STATUS, "HTTP MJPEG preview server stopped");
    return CAM_RESULT_SUCCESS;
}

bool HttpMjpegServer::SendAll(int fd, const void* data, size_t len) {
    const auto* ptr = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void HttpMjpegServer::AcceptLoop() {
    // Isolate HTTP server & all spawned MJPEG worker threads off sensor cores (Core 2 & Core 3)
    (void)core::PinCurrentThreadToNonSensorCores("HTTP_MjpegSrv");
    while (running_.load(std::memory_order_relaxed)) {
        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        const int client_fd = ::accept(
            listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd < 0) {
            if (!running_.load(std::memory_order_relaxed)) break;
            continue;
        }
        int nodelay = 1;
        (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        // Dispatch to pre-spawned persistent HTTP worker pool (zero per-request clone()/8MB mmap/
        // sched_setaffinity under 5-core stress); overflow to detached thread only if all workers
        // are busy on slow photo/mode requests so /zoom is NEVER head-of-line blocked.
        bool queued = false;
        if (busy_workers_.load(std::memory_order_acquire) < kHttpWorkerCount) {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            if (client_q_.size() < kHttpWorkerCount * 4U) {
                client_q_.push_back(client_fd);
                queued = true;
            }
        }
        if (queued) {
            worker_cv_.notify_one();
        } else {
            std::thread(&HttpMjpegServer::HandleClient, this, client_fd, false).detach();
        }
    }
}

void HttpMjpegServer::HttpWorkerLoop() {
    (void)core::PinCurrentThreadToNonSensorCores("HTTP_Worker");
    while (true) {
        int client_fd = -1;
        {
            std::unique_lock<std::mutex> lk(worker_mtx_);
            worker_cv_.wait(lk, [this]() {
                return !client_q_.empty() || !running_.load(std::memory_order_relaxed);
            });
            if (client_q_.empty()) {
                if (!running_.load(std::memory_order_relaxed)) break;
                continue;
            }
            client_fd = client_q_.front();
            client_q_.pop_front();
        }
        busy_workers_.fetch_add(1U, std::memory_order_acq_rel);
        HandleClient(client_fd, true);
        busy_workers_.fetch_sub(1U, std::memory_order_release);
    }
}

void HttpMjpegServer::HandleClient(int client_fd, bool from_pool) {
    // Explicitly pin dynamically spawned overflow threads off sensor cores (Core 2/3)
    if (!from_pool) {
        (void)core::PinCurrentThreadToNonSensorCores("HTTP_Client");
    }
    // Bound socket I/O so stalled clients never leak threads under load
    timeval tv{};
    tv.tv_sec = 3;
    tv.tv_usec = 0;
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    char req_buf[1024];
    const ssize_t n = ::recv(client_fd, req_buf, sizeof(req_buf) - 1, 0);
    if (n <= 0) {
        ::close(client_fd);
        return;
    }
    req_buf[n] = '\0';

    std::istringstream iss(req_buf);
    std::string method, path;
    iss >> method >> path;

    CAM_TRACE(TRACE_MASK_HTTP_IO, "%s %s", method.c_str(), path.c_str());

    auto dispatch_mjpeg = [this, client_fd, from_pool](domain::PreviewMode mode) {
        if (from_pool) {
            // Long-lived MJPEG streams must not occupy persistent control-plane pool workers
            std::thread([this, client_fd, mode]() {
                (void)core::PinCurrentThreadToNonSensorCores("HTTP_MjpegCli");
                ServeMjpegStream(client_fd, mode);
                ::close(client_fd);
            }).detach();
            return true;
        }
        ServeMjpegStream(client_fd, mode);
        return false;
    };

    bool handoff_closed_async = false;
    if (path == "/" || path == "/index.html") {
        ServeHtmlIndex(client_fd);
    } else if (path == "/stream") {
        handoff_closed_async = dispatch_mjpeg(domain::PreviewMode::DUAL_SIDE_BY_SIDE);
    } else if (path == "/stream/wide") {
        handoff_closed_async = dispatch_mjpeg(domain::PreviewMode::WIDE_ONLY);
    } else if (path == "/stream/tele") {
        handoff_closed_async = dispatch_mjpeg(domain::PreviewMode::TELE_ONLY);
    } else if (path == "/stream/zoom" || path == "/stream/main") {
        handoff_closed_async = dispatch_mjpeg(domain::PreviewMode::ZOOM_SAT);
    } else if (path == "/snapshot") {
        ServeSnapshot(client_fd);
    } else if (path == "/snapshot/zoom" || path == "/snapshot/main") {
        ServeSnapshotMode(client_fd, domain::PreviewMode::ZOOM_SAT);
    } else if (path == "/reload-config") {
        ServeReloadConfig(client_fd);
    } else if (path == "/stats") {
        ServeStats(client_fd);
    } else if (path == "/streams") {
        ServeStreams(client_fd);
    } else if (path == "/capture-yuv") {
        ServeCaptureYuv(client_fd);
    } else if (path.rfind("/capture/photo", 0) == 0) {
        ServeCapturePhoto(client_fd, path);
    } else if (path.rfind("/video", 0) == 0) {
        ServeVideoStream(client_fd, path);
    } else if (path.rfind("/mode", 0) == 0) {
        ServeModeSwitch(client_fd, path);
    } else if (path.rfind("/3a-sync", 0) == 0) {
        ServeThreeASync(client_fd, path);
    } else if (path == "/drq-stats") {
        ServeDrqStats(client_fd);
    } else if (path.rfind("/zoom", 0) == 0) {
        ServeZoom(client_fd, path);
    } else if (path.rfind("/main-cam", 0) == 0) {
        ServeMainCam(client_fd, path);
    } else if (path.rfind("/scene", 0) == 0) {
        ServeScene(client_fd, path);
    } else if (path.rfind("/ae-roi", 0) == 0) {
        ServeAeRoi(client_fd, path);
    } else if (path.rfind("/lsc", 0) == 0) {
        ServeLsc(client_fd, path);
    } else if (path == "/format" || path.rfind("/format?", 0) == 0) {
        ServeFormat(client_fd, path);
    } else if (path == "/local-preview" || path.rfind("/local-preview?", 0) == 0) {
        ServeLocalPreview(client_fd, path);
    } else {
        const char* resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\n\r\nNot Found";
        (void)SendAll(client_fd, resp, std::strlen(resp));
    }

    if (!handoff_closed_async) {
        ::close(client_fd);
    }
}

void HttpMjpegServer::ServeHtmlIndex(int client_fd) {
    const std::string body =
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Orin Nano Dual IMX219 (Wide + Tele)</title>"
        "<style>"
        "body{margin:0;background:#111418;color:#e6edf3;font-family:sans-serif;text-align:center;}"
        "header{padding:12px 20px;background:#1b2028;border-bottom:1px solid #2d333b;}"
        ".bar{margin:10px 0;} .bar a,.bar button{color:#e6edf3;background:#238636;border:none;"
        "padding:6px 12px;margin:2px 4px;border-radius:6px;text-decoration:none;cursor:pointer;font-size:13px;}"
        ".bar a.sec,.bar button.sec{background:#30363d;} .bar button.preset{background:#1f6feb;font-weight:bold;}"
        ".badges{display:flex;flex-wrap:wrap;justify-content:center;gap:8px;margin:8px auto;max-width:96vw;}"
        ".badge{padding:4px 10px;border-radius:12px;font-size:12px;font-weight:600;background:#21262d;border:1px solid #30363d;color:#c9d1d9;}"
        ".badge.hdr{background:#5a1e02;border-color:#d29922;color:#f0c040;}"
        ".badge.glare{background:#0d3a23;border-color:#3fb950;color:#7ee787;}"
        ".badge.low{background:#1c2541;border-color:#58a6ff;color:#79c0ff;}"
        "img{max-width:96vw;border:1px solid #30363d;border-radius:6px;}"
        "#status{margin-top:8px;font-size:12px;color:#8b949e;}"
        "</style></head><body>"
        "<header><h3>Jetson Orin Nano Dual IMX219 &mdash; CAM0 Wide (120&deg;) | CAM1 Tele (77&deg; + 12mm)</h3></header>"
        "<div class='bar'>"
        "<button style='background:#1f6feb;font-weight:bold;' onclick=\"setView('/stream/main')\">Main Camera (SAT)</button>"
        "<button onclick=\"setView('/stream')\">Dual (Wide|Tele)</button>"
        "<button class='sec' onclick=\"setView('/stream/wide')\">Wide Only</button>"
        "<button class='sec' onclick=\"setView('/stream/tele')\">Tele Only</button>"
        "<button class='sec' onclick=\"setMainSrc('auto')\">Main: AUTO(SAT)</button>"
        "<button class='sec' onclick=\"setMainSrc('wide')\">Main: WIDE</button>"
        "<button class='sec' onclick=\"setMainSrc('tele')\">Main: TELE</button>"
        "<a class='sec' href='/snapshot/main' target='_blank'>Main Snap</a>"
        "<button onclick=\"fetch('/capture-yuv').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Capture NV12+JPG</button>"
        "<button style='background:#d29922;color:#0d1117;font-weight:bold;' onclick=\"fetch('/capture/photo?mode=auto').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Photo (AUTO ZSL/HDR)</button>"
        "<button onclick=\"fetch('/capture/photo?mode=zsl').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Photo ZSL</button>"
        "<button onclick=\"fetch('/capture/photo?mode=hdr').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Photo HDR</button>"
        "<button onclick=\"fetch('/mode?m=dual').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Dual Sync</button>"
        "<button onclick=\"fetch('/mode?m=wide').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Single Wide</button>"
        "<button onclick=\"fetch('/mode?m=tele').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Single Tele</button>"
        "<button onclick=\"fetch('/3a-sync?mode=all').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">3A Sync ON</button>"
        "<button class='sec' onclick=\"fetch('/3a-sync?mode=ae_only').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">3A AE-Only</button>"
        "<button onclick=\"fetch('/3a-sync?mode=off').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">3A Sync OFF</button>"
        "<button onclick=\"fetch('/drq-stats').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">DRQ/HAL3 Stats</button>"
        "<button onclick=\"fetch('/reload-config').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Reload LogMask</button>"
        "</div>"
        "<div class='bar' style='color:#e6edf3;'>"
        "Main Camera Zoom (<span id='zrange'>1x-12x</span>): "
        "<button class='preset' onclick='setZoom(1.0)'>1.0x</button>"
        "<button class='preset' onclick='setZoom(2.5)'>2.5x</button>"
        "<button class='preset' onclick='setZoom(4.0)'>4.0x</button>"
        "<button class='preset' onclick='setZoom(6.0)'>6.0x</button>"
        "<button class='preset' onclick='setZoom(8.0)'>8.0x</button>"
        "<button class='preset' onclick='setZoom(12.0)'>12.0x</button>"
        "<input id='zslider' type='range' min='1.0' max='12.0' step='0.05' value='1.0' style='width:240px;vertical-align:middle;' "
        "oninput=\"setZoom(parseFloat(this.value))\"/> "
        "<span id='zval'>1.00x</span> "
        "<button class='sec' onclick=\"fetch('/zoom?anti_ghost=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Anti-Ghost ON</button>"
        "<button class='sec' onclick=\"fetch('/zoom?anti_ghost=0').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Anti-Ghost OFF</button>"
        "<button class='sec' onclick=\"fetch('/zoom?color_match=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">ColorMatch ON</button>"
        "<button class='sec' onclick=\"fetch('/zoom?color_match=0').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">ColorMatch OFF</button>"
        "<button class='sec' onclick=\"fetch('/zoom?zoom_denoise=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">ZoomDenoise ON</button>"
        "<button class='sec' onclick=\"fetch('/zoom?zoom_denoise=0').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">ZoomDenoise OFF</button>"
        "<button class='sec' onclick=\"fetch('/zoom?power_save=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">SAT PowerSave ON</button>"
        "<button class='sec' onclick=\"fetch('/zoom?power_save=0').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">SAT PowerSave OFF</button>"
        "<button class='sec' onclick=\"fetch('/zoom?recal=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Re-Align</button>"
        "<button class='sec' onclick=\"fetch('/ae-roi?reset=1').then(r=>r.json()).then(d=>{document.getElementById('aebox').style.display='none';document.getElementById('action').innerText=JSON.stringify(d);})\">Reset AE ROI</button>"
        "<button class='sec' onclick=\"fetch('/scene?highlight_ae=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Highlight AE ON</button>"
        "<button class='sec' onclick=\"fetch('/scene?highlight_ae=0').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Highlight AE OFF</button>"
        "<button class='sec' onclick=\"fetch('/scene?glare=auto').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Glare AUTO</button>"
        "<button class='sec' onclick=\"fetch('/scene?glare=force').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Glare FORCE</button>"
        "<button class='sec' onclick=\"fetch('/scene?glare=off').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Glare OFF</button>"
        "<button class='sec' onclick=\"fetch('/scene?overlay=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">ROI Box ON</button>"
        "<button class='sec' onclick=\"fetch('/scene?overlay=0').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">ROI Box OFF</button>"
        "<button style='background:#8957e5;color:#fff;font-weight:bold;' onclick=\"fetch('/lsc?cal=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">Calibrate CAM1 LSC (White Wall)</button>"
        "<button class='sec' onclick=\"fetch('/lsc?enable=1').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">CAM1 LSC ON</button>"
        "<button class='sec' onclick=\"fetch('/lsc?enable=0').then(r=>r.text()).then(t=>document.getElementById('action').innerText=t)\">CAM1 LSC OFF</button>"
        "</div>"
        "<div class='badges'>"
        "<span id='b_main' class='badge low'>Main: AUTO_SAT (WIDE 1.00x)</span>"
        "<span id='b_scene' class='badge'>Scene: NORMAL</span>"
        "<span id='b_hl' class='badge'>HL: 0.0%</span>"
        "<span id='b_ev' class='badge'>EV: +0.00</span>"
        "<span id='b_glare' class='badge'>Glare: AUTO (0 ROIs)</span>"
        "<span id='b_3a' class='badge'>3A Sync: ON</span>"
        "<span id='b_lsc' class='badge'>CAM1 LSC: UNCAL</span>"
        "<span id='b_photo' class='badge'>Photo AUTO: ZSL</span>"
        "</div>"
        "<div id='viewwrap' style='position:relative;display:inline-block;'>"
        "<img id='liveimg' src='/stream/main' alt='Main Camera Live Stream' style='display:block;cursor:crosshair;' onclick='tapAe(event)'/>"
        "<div id='aebox' style='display:none;position:absolute;border:2px solid #f0c040;box-shadow:0 0 6px #000;pointer-events:none;'></div>"
        "</div>"
        "<div id='scene_bar' style='margin-top:6px;font-size:13px;color:#7ee787;'>Scene: Loading...</div>"
        "<div id='status'>Loading sync stats...</div>"
        "<div id='action' style='margin-top:6px;font-size:12px;color:#58a6ff;'>Pipeline: Main Camera (SAT) Active &mdash; drag Zoom slider (1x-8x) or click for Tap-to-AE</div>"
        "<script>"
        "let curView='/stream/main';"
        "let activeMainCam='wide';"
        "function setView(v){curView=v;document.getElementById('liveimg').src=v;}"
        "function setMainSrc(s){"
        "if(curView!=='/stream/main')setView('/stream/main');"
        "fetch('/main-cam?src='+s).then(r=>r.text()).then(t=>document.getElementById('action').innerText=t);"
        "}"
        "function setZoom(z){"
        "document.getElementById('zslider').value=z;"
        "document.getElementById('zval').innerText=z.toFixed(2)+'x';"
        "if(z>1.01&&curView==='/stream')setView('/stream/main');"
        "fetch('/zoom?ratio='+z.toFixed(2)).then(r=>r.text()).then(t=>document.getElementById('action').innerText=t);"
        "}"
        "function tapAe(e){"
        "const img=document.getElementById('liveimg');const r=img.getBoundingClientRect();"
        "let rx=(e.clientX-r.left)/r.width,ry=(e.clientY-r.top)/r.height;"
        "const isDual=(curView==='/stream');"
        "let cam=activeMainCam;let nx=rx;let boxW=0.20;let minL=0.0,maxL=1.0-boxW;"
        "if(isDual){"
        "boxW=0.10;"
        "if(rx<0.5){cam='wide';nx=rx*2.0;minL=0.0;maxL=0.5-boxW;}"
        "else{cam='tele';nx=(rx-0.5)*2.0;minL=0.5;maxL=1.0-boxW;}"
        "}else if(curView==='/stream/tele'){cam='tele';}else if(curView==='/stream/wide'){cam='wide';}"
        "const boxL=Math.max(minL,Math.min(maxL,rx-boxW*0.5));"
        "const box=document.getElementById('aebox');"
        "box.style.left=(boxL*100)+'%';"
        "box.style.top=(Math.max(0,Math.min(0.8,ry-0.10))*100)+'%';"
        "box.style.width=(boxW*100)+'%';box.style.height='20%';box.style.display='block';"
        "fetch('/ae-roi?cam='+cam+'&x='+nx.toFixed(3)+'&y='+ry.toFixed(3)+'&size=0.20&weight=1.0')"
        ".then(res=>res.text()).then(t=>document.getElementById('action').innerText=t);"
        "}"
        "setInterval(()=>{"
        "fetch('/stats').then(r=>r.json()).then(st=>{"
        "document.getElementById('status').innerText=JSON.stringify(st);"
        "const b3=document.getElementById('b_3a');"
        "const on=(st.threeASync&&st.threeASync!=='OFF');"
        "b3.innerText='3A Sync: '+(on?st.threeASync:'OFF');"
        "b3.className='badge '+(on?'glare':'hdr');"
        "}).catch(()=>{});"
        "fetch('/scene').then(r=>r.json()).then(s=>{"
        "const bs=document.getElementById('b_scene');"
        "bs.innerText='Scene: '+s.decision;"
        "bs.className='badge '+(s.decision==='HIGHLIGHT_HDR'?'hdr':(s.decision==='SPECULAR_GLARE'?'glare':(s.decision==='LOW_LIGHT'?'low':'')));"
        "document.getElementById('b_hl').innerText='HL: '+s.highlightOverflowPct.toFixed(1)+'% | DR: '+s.drSpan.toFixed(0);"
        "document.getElementById('b_ev').innerText='EV: '+(s.activeEvOffset>=0?'+':'')+s.activeEvOffset.toFixed(2);"
        "document.getElementById('b_glare').innerText='Glare: '+s.glareMode+' ('+s.glareRoiCount+' ROIs, '+s.rejectedLights+' Lights)';"
        "document.getElementById('b_photo').innerText='Photo AUTO: '+(s.decision==='HIGHLIGHT_HDR'?'AEB HDR':'ZSL');"
        "document.getElementById('scene_bar').innerText="
        "'Scene: '+s.decision+' ['+s.environment+' EV'+s.ev100.toFixed(1)+'] | HL: '+(s.highlightOverflowPct).toFixed(1)+'% | SH: '+(s.shadowUnderexpPct).toFixed(1)+"
        "'% | DR: '+s.drSpan.toFixed(0)+' | EV: '+s.activeEvOffset.toFixed(2)+' | Glare: '+s.glareMode+'('+s.glareRoiCount+' ROIs,'+s.rejectedLights+' Lights) | AE-ROI: '+(s.aeRoiActive?'CUSTOM':'AUTO')+' | eval: '+s.evalUs+'us';"
        "}).catch(()=>{});"
        "fetch('/zoom').then(r=>r.json()).then(z=>{"
        "activeMainCam=(z.activeCamera==='TELE')?'tele':'wide';"
        "if(z.maxZoom){const sl=document.getElementById('zslider');if(parseFloat(sl.max)!==z.maxZoom){sl.max=z.maxZoom;document.getElementById('zrange').innerText='1x-'+z.maxZoom.toFixed(0)+'x';}}"
        "const bm=document.getElementById('b_main');"
        "const lp=z.lensProfile?(' ['+z.lensProfile+']'):'';"
        "bm.innerText='Main: '+z.mainSource+' -> '+z.activeCamera+' '+z.zoomRatio.toFixed(2)+'x'+lp+' (H:'+z.handoffZoom.toFixed(1)+'x)';"
        "}).catch(()=>{});"
        "fetch('/lsc').then(r=>r.json()).then(l=>{"
        "const bl=document.getElementById('b_lsc');"
        "if(!l.calibrated){bl.innerText='CAM1 LSC: UNCAL';bl.className='badge';}"
        "else if(l.enabled){bl.innerText='CAM1 LSC: ON (R:'+l.minGainR.toFixed(2)+'-'+l.maxGainR.toFixed(2)+')';bl.className='badge glare';}"
        "else{bl.innerText='CAM1 LSC: OFF';bl.className='badge hdr';}"
        "}).catch(()=>{});"
        "},1000);"
        "</script>"
        "</body></html>";

    std::ostringstream hdr;
    hdr << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/html; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    const std::string header = hdr.str();
    (void)SendAll(client_fd, header.data(), header.size());
    (void)SendAll(client_fd, body.data(), body.size());
}

void HttpMjpegServer::ServeMjpegStream(int client_fd, domain::PreviewMode mode) {
    const int cur_clients = active_mjpeg_clients_.fetch_add(1, std::memory_order_relaxed) + 1;
    struct ClientCountGuard {
        std::atomic<int>& cnt;
        ~ClientCountGuard() { cnt.fetch_sub(1, std::memory_order_relaxed); }
    } cnt_guard{active_mjpeg_clients_};

    if (cur_clients > kMaxMjpegClients) {
        const char* resp =
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 21\r\nConnection: close\r\n\r\nTooManyMjpegClients\n";
        (void)SendAll(client_fd, resp, std::strlen(resp));
        return;
    }

    const std::string header =
        "HTTP/1.1 200 OK\r\n"
        "Cache-Control: no-cache\r\n"
        "Pragma: no-cache\r\n"
        "Connection: close\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
    if (!SendAll(client_fd, header.data(), header.size())) {
        return;
    }

    // Register active MJPEG subscriber with DualCameraService for on-demand preview gating
    struct ScopedPreviewSubscriber {
        application::DualCameraService* svc{nullptr};
        explicit ScopedPreviewSubscriber(application::DualCameraService* s) noexcept : svc(s) {
            if (svc) svc->RegisterPreviewSubscriber();
        }
        ~ScopedPreviewSubscriber() {
            if (svc) svc->UnregisterPreviewSubscriber();
        }
    } preview_sub{service_.get()};

    // Automatically hold a Dual-Cam lease while a dual side-by-side debug client is connected
    struct ScopedDualStreamLease {
        application::DualCameraService* svc{nullptr};
        ~ScopedDualStreamLease() { if (svc) svc->ReleaseDualLease(); }
    } dual_lease{(mode == domain::PreviewMode::DUAL_SIDE_BY_SIDE) ? service_.get() : nullptr};
    if (dual_lease.svc) {
        (void)dual_lease.svc->AcquireDualLease();
    }

    const int sleep_ms = (mode == domain::PreviewMode::ZOOM_SAT) ? 66 : 50;  // 15fps SAT / 20fps Dual debug UI
    std::vector<uint8_t> jpeg;
    while (running_.load(std::memory_order_relaxed)) {
        CamResult res = service_->GetLatestJpeg(mode, jpeg, true);
        if (CAM_SUCCEEDED(res) && !jpeg.empty()) {
            char part_hdr[128];
            const int hlen = std::snprintf(
                part_hdr, sizeof(part_hdr),
                "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                jpeg.size());
            if (!SendAll(client_fd, part_hdr, static_cast<size_t>(hlen)) ||
                !SendAll(client_fd, jpeg.data(), jpeg.size()) ||
                !SendAll(client_fd, "\r\n", 2)) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    jpeg.clear();
    jpeg.shrink_to_fit();
    (void)::malloc_trim(0);
}

void HttpMjpegServer::ServeSnapshot(int client_fd) {
    ServeSnapshotMode(client_fd, domain::PreviewMode::DUAL_SIDE_BY_SIDE);
}

void HttpMjpegServer::ServeSnapshotMode(int client_fd, domain::PreviewMode mode) {
    std::vector<uint8_t> jpeg;
    CamResult res = service_->GetLatestJpeg(mode, jpeg);
    if (CAM_FAILED(res) || jpeg.empty()) {
        const char* resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 14\r\n\r\nFrameNotReady\n";
        (void)SendAll(client_fd, resp, std::strlen(resp));
        return;
    }
    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        jpeg.size());
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, jpeg.data(), jpeg.size());
}

void HttpMjpegServer::ServeReloadConfig(int client_fd) {
    domain::OverrideSettings applied{};
    CamResult res = service_->ReloadConfig(&applied);
    char body[384];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"kmdLogMask\":\"0x%04x\",\"umdLogMask\":\"0x%05x\","
        "\"umdVerboseMask\":\"0x%05x\",\"traceMask\":\"0x%04x\",\"hal3SummaryEveryN\":%u}\n",
        CamResultToStr(res), applied.kmd_log_mask, applied.umd_log_mask,
        applied.umd_verbose_mask, applied.trace_mask, applied.hal3_summary_every_n);

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeStats(int client_fd) {
    const auto st = service_->GetSyncStats();
    const auto mode = service_->GetPowerMode();
    const auto a3 = service_->GetThreeASyncStats();
    const auto bp = service_->GetBufferPoolStats();
    double rss_mb = 0.0, pss_mb = 0.0;
    ReadSelfSmapsMb(rss_mb, pss_mb);
    if (cam::LogManager::Instance().IsTraceEnabled(TRACE_MASK_MEM)) {
        CAM_TRACE_COUNTER(TRACE_MASK_MEM, "App_RSS_KB", static_cast<int64_t>(rss_mb * 1024.0));
        CAM_TRACE_COUNTER(TRACE_MASK_MEM, "App_PSS_KB", static_cast<int64_t>(pss_mb * 1024.0));
    }
    const auto lp = service_->GetLocalPreviewStats();
    char body[1536];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"mode\":\"%s\",\"wideFps\":%.1f,\"teleFps\":%.1f,\"deltaMs\":%.3f,"
        "\"syncLocked\":%s,\"matchedPairs\":%llu,\"wideDrops\":%llu,\"teleDrops\":%llu,"
        "\"umdDrops\":%llu,\"burstFlushed\":%llu,"
        "\"appRssMb\":%.1f,\"appPssMb\":%.1f,\"framePoolHits\":%llu,\"framePoolMisses\":%llu,"
        "\"wideExpMs\":%.2f,\"teleExpMs\":%.2f,\"wideGain\":%.2f,\"teleGain\":%.2f,"
        "\"readoutMs\":%.2f,\"wideLux\":%.1f,"
        "\"threeASync\":\"%s\",\"threeAConverged\":%s,\"threeAUpdates\":%llu,"
        "\"expDeltaUs\":%lld,\"gainDelta\":%.2f,\"cctDelta\":%d,"
        "\"yDelta\":%.1f,\"cbDelta\":%.1f,\"crDelta\":%.1f,"
        "\"previewClients\":%d,\"previewOnDemand\":%s,\"previewSkipped\":%llu,"
        "\"localPreviewDemand\":%s,\"localPreviewFps\":%.1f,\"localPreviewRenderMs\":%.2f,"
        "\"localPreviewFrames\":%llu}\n",
        domain::SensorPowerModeToStr(mode), st.wide_fps, st.tele_fps,
        static_cast<double>(st.last_phase_delta_us) / 1000.0,
        st.sync_locked ? "true" : "false",
        static_cast<unsigned long long>(st.matched_pairs),
        static_cast<unsigned long long>(st.wide_queue_drops),
        static_cast<unsigned long long>(st.tele_queue_drops),
        static_cast<unsigned long long>(st.umd_frame_drops),
        static_cast<unsigned long long>(st.burst_flushed_frames),
        rss_mb, pss_mb,
        static_cast<unsigned long long>(bp.hits),
        static_cast<unsigned long long>(bp.misses),
        static_cast<double>(st.wide_meta.exposure_ns) / 1e6,
        static_cast<double>(st.tele_meta.exposure_ns) / 1e6,
        static_cast<double>(st.wide_meta.analog_gain),
        static_cast<double>(st.tele_meta.analog_gain),
        static_cast<double>(st.wide_meta.readout_time_ns) / 1e6,
        static_cast<double>(st.wide_meta.scene_lux),
        domain::ThreeASyncModeToStr(a3.mode),
        a3.converged ? "true" : "false",
        static_cast<unsigned long long>(a3.sync_updates),
        static_cast<long long>(a3.exp_delta_us),
        static_cast<double>(a3.gain_delta),
        a3.cct_delta,
        static_cast<double>(a3.y_delta),
        static_cast<double>(a3.cb_delta),
        static_cast<double>(a3.cr_delta),
        active_mjpeg_clients_.load(std::memory_order_relaxed),
        service_->IsOnDemandPreviewEnabled() ? "true" : "false",
        static_cast<unsigned long long>(service_->GetPreviewSkippedCount()),
        lp.local_demand_enabled ? "true" : "false",
        lp.preview_fps,
        lp.last_render_ms,
        static_cast<unsigned long long>(lp.rendered_frames));

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeModeSwitch(int client_fd, const std::string& path) {
    domain::SensorPowerMode target = domain::SensorPowerMode::DUAL_SYNC;
    if (path.find("m=wide") != std::string::npos) {
        target = domain::SensorPowerMode::SINGLE_WIDE;
    } else if (path.find("m=tele") != std::string::npos) {
        target = domain::SensorPowerMode::SINGLE_TELE;
    }
    CamResult res = service_->SetPowerMode(target);
    char body[192];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"mode\":\"%s\"}\n",
        CamResultToStr(res), domain::SensorPowerModeToStr(service_->GetPowerMode()));

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeCaptureYuv(int client_fd) {
    application::SnapshotReport rep{};
    CamResult res = service_->TriggerSnapshot(rep);
    char body[768];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"wideNv12\":\"%s\",\"teleNv12\":\"%s\",\"dualJpg\":\"%s\","
        "\"wideSeq\":%llu,\"teleSeq\":%llu,\"deltaMs\":%.2f}\n",
        CamResultToStr(res), rep.wide_nv12_path.c_str(), rep.tele_nv12_path.c_str(),
        rep.dual_jpg_path.c_str(),
        static_cast<unsigned long long>(rep.wide_seq),
        static_cast<unsigned long long>(rep.tele_seq),
        static_cast<double>(rep.phase_delta_us) / 1000.0);

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeVideoStream(int client_fd, const std::string& path) {
    const bool has_start = (path.find("action=start") != std::string::npos);
    const bool has_stop = (path.find("action=stop") != std::string::npos);
    const bool is_status_only = (!has_start && !has_stop && path.find("action=status") != std::string::npos);
    std::string prefix;
    CamResult res = CAM_RESULT_SUCCESS;
    if (!is_status_only) {
        res = service_->SetVideoStreamEnabled(has_start, &prefix);
    }
    const auto rec_st = service_->GetVideoStreamRecordingState();
    const char* action_str = is_status_only ? application::RecordingStateToStr(rec_st)
                                            : (has_start ? "STARTED" : "STOPPED");
    char body[640];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"videoStream\":\"%s\",\"recordingState\":\"%s\","
        "\"finalizing\":%s,\"outputPrefix\":\"%s\"}\n",
        CamResultToStr(res), action_str,
        application::RecordingStateToStr(rec_st),
        (rec_st == application::RecordingState::FINALIZING) ? "true" : "false",
        prefix.c_str());

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeLocalPreview(int client_fd, const std::string& path) {
    CamResult res = CAM_RESULT_SUCCESS;
    if (path.find("demand=1") != std::string::npos || path.find("demand=true") != std::string::npos) {
        service_->SetLocalPreviewDemand(true);
    } else if (path.find("demand=0") != std::string::npos || path.find("demand=false") != std::string::npos) {
        service_->SetLocalPreviewDemand(false);
    }
    std::string rec_path;
    if (path.find("record=start") != std::string::npos) {
        res = service_->SetLocalPreviewRecording(true, &rec_path);
    } else if (path.find("record=stop") != std::string::npos) {
        res = service_->SetLocalPreviewRecording(false, &rec_path);
    }
    const auto st = service_->GetLocalPreviewStats();
    const std::string& rpath = rec_path.empty() ? st.recording_path : rec_path;
    char body[896];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"demandActive\":%s,\"localDemand\":%s,\"recording\":%s,"
        "\"recordingState\":\"%s\",\"finalizing\":%s,"
        "\"httpSubscribers\":%d,\"renderedFrames\":%llu,\"previewFps\":%.2f,"
        "\"lastRenderMs\":%.2f,\"avgRenderMs\":%.2f,\"maxRenderMs\":%.2f,"
        "\"width\":%d,\"height\":%d,\"recordingPath\":\"%s\"}\n",
        CamResultToStr(res),
        st.demand_active ? "true" : "false",
        st.local_demand_enabled ? "true" : "false",
        st.recording_active ? "true" : "false",
        application::RecordingStateToStr(st.recording_state),
        st.recording_finalizing ? "true" : "false",
        st.http_subscribers,
        static_cast<unsigned long long>(st.rendered_frames),
        st.preview_fps,
        st.last_render_ms,
        st.avg_render_ms,
        st.max_render_ms,
        st.width,
        st.height,
        rpath.c_str());

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeStreams(int client_fd) {
    const auto streams = service_->GetStreamStatuses();
    std::ostringstream oss;
    oss << "{\"pipeline\":\"DualCamNv12Pipeline\",\"streams\":[";
    for (size_t i = 0; i < streams.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"id\":" << streams[i].stream_id
            << ",\"type\":\"" << domain::StreamTypeToStr(streams[i].type) << "\""
            << ",\"format\":\"" << domain::PixelFormatToStr(streams[i].format) << "\""
            << ",\"name\":\"" << streams[i].name << "\""
            << ",\"enabled\":" << (streams[i].enabled ? "true" : "false")
            << ",\"frames\":" << streams[i].frames_delivered << "}";
    }
    oss << "]}\n";
    const std::string body = oss.str();

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        body.size());
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body.data(), body.size());
}

void HttpMjpegServer::ServeThreeASync(int client_fd, const std::string& path) {
    if (path.find("mode=off") != std::string::npos) {
        (void)service_->SetThreeASyncMode(domain::ThreeASyncMode::OFF);
    } else if (path.find("mode=ae_only") != std::string::npos ||
               path.find("mode=ae") != std::string::npos) {
        if (path.find("mode=all") != std::string::npos) {
            (void)service_->SetThreeASyncMode(domain::ThreeASyncMode::MASTER_SLAVE_ALL);
        } else {
            (void)service_->SetThreeASyncMode(domain::ThreeASyncMode::MASTER_SLAVE_AE);
        }
    } else if (path.find("mode=all") != std::string::npos ||
               path.find("mode=on") != std::string::npos) {
        (void)service_->SetThreeASyncMode(domain::ThreeASyncMode::MASTER_SLAVE_ALL);
    }

    const auto a3 = service_->GetThreeASyncStats();
    char body[768];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"mode\":\"%s\",\"hwSupported\":%s,\"converged\":%s,"
        "\"syncUpdates\":%llu,\"skippedDeadband\":%llu,"
        "\"expDeltaUs\":%lld,\"gainDelta\":%.3f,\"cctDelta\":%d,"
        "\"yDelta\":%.2f,\"cbDelta\":%.2f,\"crDelta\":%.2f,"
        "\"sensRatio\":%.3f,\"wbTrimR\":%.3f,\"wbTrimB\":%.3f,"
        "\"lastApplyMs\":%.2f,\"targetExpMs\":%.2f,\"targetGain\":%.2f,"
        "\"maxSlewEv\":%.2f,\"slewClamped\":%s,\"sensFrozen\":%s}\n",
        domain::ThreeASyncModeToStr(a3.mode),
        a3.hw_control_supported ? "true" : "false",
        a3.converged ? "true" : "false",
        static_cast<unsigned long long>(a3.sync_updates),
        static_cast<unsigned long long>(a3.skipped_deadband),
        static_cast<long long>(a3.exp_delta_us),
        static_cast<double>(a3.gain_delta),
        a3.cct_delta,
        static_cast<double>(a3.y_delta),
        static_cast<double>(a3.cb_delta),
        static_cast<double>(a3.cr_delta),
        static_cast<double>(a3.sens_ratio),
        static_cast<double>(a3.wb_trim_r),
        static_cast<double>(a3.wb_trim_b),
        static_cast<double>(a3.last_apply_us) / 1000.0,
        static_cast<double>(a3.target_exp_ns) / 1e6,
        static_cast<double>(a3.target_gain),
        static_cast<double>(a3.max_slew_ev_per_step),
        a3.slew_clamped ? "true" : "false",
        a3.sens_ratio_frozen ? "true" : "false");

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeDrqStats(int client_fd) {
    const auto d = service_->GetDrqStats();
    const auto pool = service_->GetBufferPoolStats();
    std::ostringstream oss;
    oss << "{\"pending\":" << d.pending_count
        << ",\"submitted\":" << d.total_submitted
        << ",\"completed\":" << d.total_completed
        << ",\"stalls\":" << d.total_stalls
        << ",\"bufferPool\":{\"hits\":" << pool.hits
        << ",\"misses\":" << pool.misses
        << ",\"returns\":" << pool.returns
        << ",\"pooledNow\":" << pool.pooled_now << "}"
        << ",\"jpegCacheHits\":" << service_->GetJpegCacheHits()
        << ",\"lastHal3LatencyMs\":" << (static_cast<double>(d.last_hal3_latency_us) / 1000.0)
        << ",\"bottleneckNode\":\"" << d.last_bottleneck_node << "\""
        << ",\"bottleneckReason\":\"" << d.last_bottleneck_reason << "\""
        << ",\"lastHal3Kpi\":\"" << d.last_hal3_kpi_line << "\""
        << ",\"nodes\":[";
    for (size_t i = 0; i < d.nodes.size(); ++i) {
        if (i > 0) oss << ",";
        const auto& n = d.nodes[i];
        oss << "{\"name\":\"" << n.node_name << "\""
            << ",\"count\":" << n.count
            << ",\"avgWaitDepMs\":" << (n.avg_wait_dep_us / 1000.0)
            << ",\"maxWaitDepMs\":" << (static_cast<double>(n.max_wait_dep_us) / 1000.0)
            << ",\"avgSchedMs\":" << (n.avg_sched_us / 1000.0)
            << ",\"avgExecMs\":" << (n.avg_exec_us / 1000.0)
            << ",\"maxExecMs\":" << (static_cast<double>(n.max_exec_us) / 1000.0)
            << ",\"lastBlocker\":\"" << n.last_blocker << "\"}";
    }
    oss << "]}\n";
    const std::string body = oss.str();

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        body.size());
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body.data(), body.size());
}

void HttpMjpegServer::HandleZoomRequest(application::DualCameraService& service,
                                        const std::string& path,
                                        std::string& out_json_body) {
    if (path.find("recal=1") != std::string::npos) {
        service.ResetZoomAlignment();
    }
    if (path.find("anti_ghost=1") != std::string::npos) {
        (void)service.SetZoomAntiGhost(true);
    } else if (path.find("anti_ghost=0") != std::string::npos) {
        (void)service.SetZoomAntiGhost(false);
    }
    if (path.find("color_match=1") != std::string::npos) {
        (void)service.SetZoomColorMatch(true);
    } else if (path.find("color_match=0") != std::string::npos) {
        (void)service.SetZoomColorMatch(false);
    }
    if (path.find("zoom_denoise=1") != std::string::npos) {
        (void)service.SetZoomDenoise(true);
    } else if (path.find("zoom_denoise=0") != std::string::npos) {
        (void)service.SetZoomDenoise(false);
    }
    const auto smpos = path.find("smooth_ms=");
    if (smpos != std::string::npos) {
        const long ms = std::strtol(path.c_str() + smpos + 10, nullptr, 10);
        if (ms >= 0 && ms <= 2000) {
            (void)service.SetZoomSmoothMs(static_cast<uint32_t>(ms));
        }
    }
    // Apply power_save=0 BEFORE ratio so ?ratio=1.0&power_save=0 never triggers a spurious
    // SAT power-save downgrade during SetZoomRatio; apply power_save=1 AFTER ratio so
    // ?power_save=1&ratio=1.0 evaluates desired power mode using the newly requested zoom!
    const bool disable_power_save = (path.find("power_save=0") != std::string::npos);
    const bool enable_power_save = (path.find("power_save=1") != std::string::npos);
    if (disable_power_save) {
        (void)service.SetSatPowerSave(false);
    }
    const auto rpos = path.find("ratio=");
    if (rpos != std::string::npos) {
        const float r = std::strtof(path.c_str() + rpos + 6, nullptr);
        if (r >= 0.5f && r <= 12.0f) {
            (void)service.SetZoomRatio(r);
        }
    }
    if (enable_power_save) {
        (void)service.SetSatPowerSave(true);
    }

    const auto z = service.GetZoomStats();
    const auto& al = z.alignment;
    char body[896];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"zoomRatio\":%.2f,\"targetZoom\":%.2f,\"maxZoom\":%.1f,\"handoffZoom\":%.2f,\"blendAlpha\":%.2f,"
        "\"smoothMs\":%u,\"antiGhost\":%s,\"colorMatch\":%s,\"zoomDenoise\":%s,\"ghostRatioPct\":%.1f,\"lensProfile\":\"%s\","
        "\"mainSource\":\"%s\",\"activeCamera\":\"%s\",\"powerMode\":\"%s\",\"satPowerSave\":%s,"
        "\"alignValid\":%s,\"alignLocked\":%s,\"scale\":%.3f,"
        "\"dx\":%.1f,\"dy\":%.1f,\"rotDeg\":%.2f,\"inliers\":%d,\"inlierRatio\":%.2f,"
        "\"updates\":%llu,\"recalCount\":%llu,\"lastAlignMs\":%.2f}\n",
        static_cast<double>(z.zoom_ratio), static_cast<double>(z.target_zoom),
        static_cast<double>(z.max_zoom),
        static_cast<double>(z.handoff_zoom),
        static_cast<double>(z.blend_alpha),
        z.smooth_ms, z.anti_ghost_enabled ? "true" : "false",
        z.color_match_enabled ? "true" : "false",
        z.zoom_denoise_enabled ? "true" : "false",
        static_cast<double>(z.last_ghost_ratio * 100.0f),
        z.lens_profile.c_str(),
        domain::MainCameraSourceToStr(z.main_source),
        (z.active_camera == domain::CameraId::WIDE) ? "WIDE" : "TELE",
        domain::SensorPowerModeToStr(z.power_mode),
        z.sat_power_save ? "true" : "false",
        al.valid ? "true" : "false", al.locked ? "true" : "false",
        static_cast<double>(al.scale), static_cast<double>(al.dx),
        static_cast<double>(al.dy), static_cast<double>(al.rot_deg),
        al.inliers, static_cast<double>(al.inlier_ratio),
        static_cast<unsigned long long>(al.updates),
        static_cast<unsigned long long>(al.recal_count),
        static_cast<double>(al.last_align_us) / 1000.0);
    if (blen > 0) {
        const size_t safe_len = std::min(static_cast<size_t>(blen), sizeof(body) - 1U);
        out_json_body.assign(body, safe_len);
    } else {
        out_json_body = "{}\n";
    }
}

void HttpMjpegServer::ServeZoom(int client_fd, const std::string& path) {
    std::string body;
    HandleZoomRequest(*service_, path, body);

    // Send header + JSON body in ONE contiguous buffer to avoid split-write TCP Nagle / delayed-ACK
    char resp[1152];
    const int rlen = std::snprintf(
        resp, sizeof(resp),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
        body.size(), body.c_str());
    if (rlen > 0 && static_cast<size_t>(rlen) < sizeof(resp)) {
        (void)SendAll(client_fd, resp, static_cast<size_t>(rlen));
    } else {
        char hdr[160];
        const int hlen = std::snprintf(
            hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
            body.size());
        (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
        (void)SendAll(client_fd, body.data(), body.size());
    }
}

void HttpMjpegServer::ServeMainCam(int client_fd, const std::string& path) {
    if (path.find("src=wide") != std::string::npos) {
        (void)service_->SetMainCameraSource(domain::MainCameraSource::FORCE_WIDE);
    } else if (path.find("src=tele") != std::string::npos) {
        (void)service_->SetMainCameraSource(domain::MainCameraSource::FORCE_TELE);
    } else if (path.find("src=auto") != std::string::npos) {
        (void)service_->SetMainCameraSource(domain::MainCameraSource::AUTO_SAT);
    }
    const auto z = service_->GetZoomStats();
    char body[256];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"mainSource\":\"%s\",\"activeCamera\":\"%s\",\"zoomRatio\":%.2f,\"handoffZoom\":%.2f}\n",
        domain::MainCameraSourceToStr(z.main_source),
        (z.active_camera == domain::CameraId::WIDE) ? "WIDE" : "TELE",
        static_cast<double>(z.zoom_ratio),
        static_cast<double>(z.handoff_zoom));
    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeScene(int client_fd, const std::string& path) {
    if (path.find("enable=1") != std::string::npos) {
        (void)service_->SetSceneEnabled(true);
    } else if (path.find("enable=0") != std::string::npos) {
        (void)service_->SetSceneEnabled(false);
    }
    if (path.find("highlight_ae=1") != std::string::npos) {
        (void)service_->SetHighlightAeEnabled(true);
    } else if (path.find("highlight_ae=0") != std::string::npos) {
        (void)service_->SetHighlightAeEnabled(false);
    }
    if (path.find("glare=auto") != std::string::npos) {
        (void)service_->SetGlareMode(domain::GlareMode::AUTO);
    } else if (path.find("glare=force") != std::string::npos) {
        (void)service_->SetGlareMode(domain::GlareMode::FORCE);
    } else if (path.find("glare=off") != std::string::npos) {
        (void)service_->SetGlareMode(domain::GlareMode::OFF);
    }
    if (path.find("overlay=1") != std::string::npos) {
        (void)service_->SetGlareOverlay(true);
    } else if (path.find("overlay=0") != std::string::npos) {
        (void)service_->SetGlareOverlay(false);
    }

    const auto s = service_->GetSceneState();
    std::ostringstream oss;
    char head[1280];
    std::snprintf(
        head, sizeof(head),
        "{\"enabled\":%s,\"highlightAeEnabled\":%s,\"decision\":\"%s\",\"candidate\":\"%s\","
        "\"environment\":\"%s\",\"ev100\":%.1f,\"rejectedLights\":%u,"
        "\"streak\":%u,\"highlightOverflowPct\":%.2f,\"shadowUnderexpPct\":%.2f,"
        "\"p05\":%.1f,\"p98\":%.1f,\"drSpan\":%.1f,\"meanY\":%.1f,"
        "\"fgMeanY\":%.1f,\"bgMeanY\":%.1f,\"backlightContrast\":%.1f,"
        "\"fgShadowPct\":%.2f,\"bgHighlightPct\":%.2f,\"isBacklight\":%s,\"isNight\":%s,"
        "\"specularPct\":%.2f,\"targetEvOffset\":%.2f,\"activeEvOffset\":%.2f,"
        "\"aeRoiActive\":%s,\"aeRoiX\":%.3f,\"aeRoiY\":%.3f,\"aeRoiSize\":%.2f,"
        "\"glareMode\":\"%s\",\"glareOverlay\":%s,\"glareRoiCount\":%zu,\"glareAreaPct\":%.2f,"
        "\"evalUs\":%llu,\"evalCount\":%llu,\"transitions\":%llu,\"glareRois\":[",
        s.enabled ? "true" : "false",
        s.highlight_ae_enabled ? "true" : "false",
        domain::SceneDecisionToStr(s.decision),
        domain::SceneDecisionToStr(s.candidate),
        domain::EnvironmentTypeToStr(s.metrics.environment),
        static_cast<double>(s.metrics.ev100),
        s.metrics.rejected_light_sources,
        s.candidate_streak,
        static_cast<double>(s.metrics.highlight_overflow_ratio * 100.0f),
        static_cast<double>(s.metrics.shadow_underexp_ratio * 100.0f),
        static_cast<double>(s.metrics.p05_y),
        static_cast<double>(s.metrics.p98_y),
        static_cast<double>(s.metrics.dynamic_range_span),
        static_cast<double>(s.metrics.mean_y),
        static_cast<double>(s.metrics.fg_mean_y),
        static_cast<double>(s.metrics.bg_mean_y),
        static_cast<double>(s.metrics.backlight_contrast),
        static_cast<double>(s.metrics.fg_shadow_ratio * 100.0f),
        static_cast<double>(s.metrics.bg_highlight_ratio * 100.0f),
        (s.decision == domain::SceneDecision::BACKLIGHT) ? "true" : "false",
        (s.decision == domain::SceneDecision::NIGHT) ? "true" : "false",
        static_cast<double>(s.metrics.specular_candidate_ratio * 100.0f),
        static_cast<double>(s.target_ev_offset),
        static_cast<double>(s.active_ev_offset),
        s.ae_region.active ? "true" : "false",
        static_cast<double>(s.ae_region.norm_x),
        static_cast<double>(s.ae_region.norm_y),
        static_cast<double>(s.ae_region.box_size),
        domain::GlareModeToStr(s.glare_mode),
        s.glare_overlay ? "true" : "false",
        s.glare_rois.size(),
        static_cast<double>(s.total_glare_area_ratio * 100.0f),
        static_cast<unsigned long long>(s.metrics.eval_us),
        static_cast<unsigned long long>(s.eval_count),
        static_cast<unsigned long long>(s.transition_count));
    oss << head;
    for (size_t i = 0; i < s.glare_rois.size(); ++i) {
        if (i > 0) oss << ",";
        char rb[160];
        std::snprintf(rb, sizeof(rb),
                      "{\"kind\":\"%s\",\"x\":%.3f,\"y\":%.3f,\"w\":%.3f,\"h\":%.3f,\"areaPct\":%.2f,\"conf\":%.2f}",
                      domain::HighlightKindToStr(s.glare_rois[i].kind),
                      static_cast<double>(s.glare_rois[i].norm_x),
                      static_cast<double>(s.glare_rois[i].norm_y),
                      static_cast<double>(s.glare_rois[i].norm_w),
                      static_cast<double>(s.glare_rois[i].norm_h),
                      static_cast<double>(s.glare_rois[i].area_ratio * 100.0f),
                      static_cast<double>(s.glare_rois[i].confidence));
        oss << rb;
    }
    oss << "]}\n";
    const std::string body = oss.str();

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        body.size());
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body.data(), body.size());
}

void HttpMjpegServer::ServeAeRoi(int client_fd, const std::string& path) {
    CamResult res = CAM_RESULT_SUCCESS;
    if (path.find("reset=1") != std::string::npos) {
        res = service_->ResetAeRegion();
    } else {
        auto parse_param = [&](const char* key, float def_val) -> float {
            const std::string pat = std::string(key) + "=";
            const auto pos = path.find(pat);
            if (pos == std::string::npos) return def_val;
            return std::strtof(path.c_str() + pos + pat.size(), nullptr);
        };
        if (path.find("x=") != std::string::npos && path.find("y=") != std::string::npos) {
            const float x = parse_param("x", 0.5f);
            const float y = parse_param("y", 0.5f);
            const float sz = parse_param("size", 0.20f);
            const float w = parse_param("weight", 1.0f);
            int target_cam = -1;
            if (path.find("cam=wide") != std::string::npos) target_cam = 0;
            else if (path.find("cam=tele") != std::string::npos) target_cam = 1;
            res = service_->SetAeRegion(x, y, sz, w, target_cam);
        }
    }

    const auto s = service_->GetSceneState();
    char body[320];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"active\":%s,\"x\":%.3f,\"y\":%.3f,\"size\":%.2f,\"weight\":%.2f,\"activeEvOffset\":%.2f}\n",
        CamResultToStr(res),
        s.ae_region.active ? "true" : "false",
        static_cast<double>(s.ae_region.norm_x),
        static_cast<double>(s.ae_region.norm_y),
        static_cast<double>(s.ae_region.box_size),
        static_cast<double>(s.ae_region.weight),
        static_cast<double>(s.active_ev_offset));

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeCapturePhoto(int client_fd, const std::string& path) {
    domain::PhotoCaptureStatus st{};
    CamResult res = CAM_RESULT_SUCCESS;

    if (path.find("status=1") != std::string::npos) {
        st = service_->GetLastPhotoStatus();
    } else {
        bool use_default = true;
        domain::PhotoMode mode = domain::PhotoMode::AUTO;
        if (path.find("mode=zsl") != std::string::npos) {
            mode = domain::PhotoMode::ZSL;
            use_default = false;
        } else if (path.find("mode=hdr") != std::string::npos) {
            mode = domain::PhotoMode::HDR;
            use_default = false;
        } else if (path.find("mode=auto") != std::string::npos) {
            mode = domain::PhotoMode::AUTO;
            use_default = false;
        }
        const bool save_nv12 = (path.find("save_nv12=1") != std::string::npos);
        const bool wait_done = (path.find("async=1") == std::string::npos);
        res = service_->TriggerPhotoCapture(mode, use_default, save_nv12, wait_done, st);
    }

    char body[1024];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"busy\":%s,\"captureId\":%llu,\"requestedMode\":\"%s\","
        "\"executedMode\":\"%s\",\"width\":%d,\"height\":%d,\"selectedSeq\":%llu,"
        "\"syncDeltaMs\":%.2f,\"sharpness\":%.1f,\"aebFrames\":%d,\"glareRois\":%d,"
        "\"totalMs\":%.1f,\"jpegPath\":\"%s\",\"nv12Path\":\"%s\",\"detail\":\"%s\"}\n",
        CamResultToStr(res),
        st.busy ? "true" : "false",
        static_cast<unsigned long long>(st.capture_id),
        domain::PhotoModeToStr(st.requested_mode),
        st.executed_mode.c_str(),
        st.width, st.height,
        static_cast<unsigned long long>(st.selected_seq),
        static_cast<double>(st.sync_delta_us) / 1000.0,
        st.sharpness_score,
        st.aeb_frames_used,
        st.glare_rois_applied,
        st.total_ms,
        st.jpeg_path.c_str(),
        st.nv12_path.c_str(),
        st.detail.c_str());

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

void HttpMjpegServer::ServeLsc(int client_fd, const std::string& path) {
    CamResult res = CAM_RESULT_SUCCESS;
    domain::LscStatus st{};
    std::string detail;

    if (path.find("cal_radial=1") != std::string::npos) {
        res = service_->CalibrateTeleLsc(st, &detail, true);
    } else if (path.find("cal=1") != std::string::npos) {
        res = service_->CalibrateTeleLsc(st, &detail, false);
    } else if (path.find("reset=1") != std::string::npos) {
        res = service_->ResetTeleLsc();
        st = service_->GetTeleLscStatus();
        detail = "CAM1 inverse LSC LUT cleared";
    } else {
        if (path.find("enable=1") != std::string::npos) {
            res = service_->SetTeleLscEnabled(true);
        } else if (path.find("enable=0") != std::string::npos) {
            res = service_->SetTeleLscEnabled(false);
        }
        const auto cur = service_->GetTeleLscStatus();
        float bf = cur.black_floor;
        float sg = cur.sat_gain;
        bool tone_changed = false;
        const size_t bp = path.find("black=");
        if (bp != std::string::npos) {
            bf = std::strtof(path.c_str() + bp + 6, nullptr);
            tone_changed = true;
        }
        const size_t sp = path.find("sat=");
        if (sp != std::string::npos) {
            sg = std::strtof(path.c_str() + sp + 4, nullptr);
            tone_changed = true;
        }
        if (tone_changed) {
            res = service_->SetTeleLscToneParams(bf, sg);
        }
        st = service_->GetTeleLscStatus();
    }

    char body[896];
    const int blen = std::snprintf(
        body, sizeof(body),
        "{\"result\":\"%s\",\"enabled\":%s,\"calibrated\":%s,\"gridW\":%d,\"gridH\":%d,"
        "\"centerRg\":%.3f,\"centerBg\":%.3f,\"edgeRgBefore\":%.3f,"
        "\"minGainR\":%.3f,\"maxGainR\":%.3f,\"minGainB\":%.3f,\"maxGainB\":%.3f,"
        "\"blackFloor\":%.1f,\"satGain\":%.2f,"
        "\"execUs\":%llu,\"lutPath\":\"%s\",\"detail\":\"%s\"}\n",
        CamResultToStr(res),
        st.enabled ? "true" : "false",
        st.calibrated ? "true" : "false",
        st.grid_w, st.grid_h,
        static_cast<double>(st.center_rg), static_cast<double>(st.center_bg),
        static_cast<double>(st.edge_rg_before),
        static_cast<double>(st.min_gain_r), static_cast<double>(st.max_gain_r),
        static_cast<double>(st.min_gain_b), static_cast<double>(st.max_gain_b),
        static_cast<double>(st.black_floor), static_cast<double>(st.sat_gain),
        static_cast<unsigned long long>(st.last_exec_us),
        st.lut_path.c_str(), detail.c_str());

    char hdr[160];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n",
        blen);
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body, static_cast<size_t>(blen));
}

namespace {

bool ParseStrictQueryInt(const std::string& raw, int& out_val) noexcept {
    if (raw.empty()) return false;
    for (char c : raw) {
        if (c < '0' || c > '9') return false;
    }
    char* end_ptr = nullptr;
    const long v = std::strtol(raw.c_str(), &end_ptr, 10);
    if (end_ptr == raw.c_str() || *end_ptr != '\0' || v < 0 || v > INT_MAX) {
        return false;
    }
    out_val = static_cast<int>(v);
    return true;
}

std::string JsonEscapeString(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

std::string SerializeFormatJson(CamResult res,
                                bool switched,
                                const application::ActiveFormatStatus& st,
                                const std::string& detail) {
    const auto& act = (st.wide_active.width > 0 && st.wide_active.height > 0)
                          ? st.wide_active
                          : st.wide_requested;
    const int act_fps = (act.fps > 0) ? act.fps : st.wide_requested.fps;
    const auto& tele_act = (st.tele_active.width > 0 && st.tele_active.height > 0)
                               ? st.tele_active
                               : st.tele_requested;
    const int tele_fps = (tele_act.fps > 0) ? tele_act.fps : st.tele_requested.fps;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1);
    oss << "{\"result\":\"" << CamResultToStr(res) << "\""
        << ",\"switched\":" << (switched ? "true" : "false")
        << ",\"width\":" << act.width
        << ",\"height\":" << act.height
        << ",\"fps\":" << act_fps
        << ",\"pixelFormat\":\"" << domain::PixelFormatToStr(act.pixel_format) << "\""
        << ",\"requestedWidth\":" << st.wide_requested.width
        << ",\"requestedHeight\":" << st.wide_requested.height
        << ",\"requestedFps\":" << st.wide_requested.fps
        << ",\"requestedPixelFormat\":\"" << domain::PixelFormatToStr(st.wide_requested.pixel_format) << "\""
        << ",\"teleWidth\":" << tele_act.width
        << ",\"teleHeight\":" << tele_act.height
        << ",\"teleFps\":" << tele_fps
        << ",\"telePixelFormat\":\"" << domain::PixelFormatToStr(tele_act.pixel_format) << "\""
        << ",\"effectivePeriodUs\":" << st.effective_period_us
        << ",\"wideRingCapacity\":" << st.wide_ring_capacity
        << ",\"teleRingCapacity\":" << st.tele_ring_capacity
        << ",\"detail\":\"" << JsonEscapeString(detail) << "\""
        << ",\"supportedModes\":[";
    for (size_t i = 0; i < st.supported_modes.size(); ++i) {
        const auto& m = st.supported_modes[i];
        if (i > 0) oss << ",";
        oss << "{\"modeIndex\":" << m.mode_index
            << ",\"width\":" << m.width
            << ",\"height\":" << m.height
            << ",\"minFps\":" << m.min_fps
            << ",\"maxFps\":" << m.max_fps
            << ",\"rawBitDepth\":" << m.raw_bit_depth << "}";
    }
    oss << "],\"supportedPixelFormats\":[";
    for (size_t i = 0; i < st.supported_pixel_formats.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << domain::PixelFormatToStr(st.supported_pixel_formats[i]) << "\"";
    }
    oss << "]}\n";
    return oss.str();
}

}  // namespace

void HttpMjpegServer::HandleFormatRequest(application::DualCameraService& service,
                                          const std::string& path,
                                          int& out_http_status,
                                          std::string& out_json_body) {
    const application::ActiveFormatStatus cur = service.GetFormatStatus();
    const auto& cur_act = (cur.wide_active.width > 0 && cur.wide_active.height > 0)
                              ? cur.wide_active
                              : cur.wide_requested;

    const size_t qpos = path.find('?');
    if (qpos == std::string::npos || qpos + 1 >= path.size()) {
        out_http_status = 200;
        out_json_body = SerializeFormatJson(CAM_RESULT_SUCCESS, false, cur, "active format");
        return;
    }

    const std::string query = path.substr(qpos + 1);
    bool has_switch_param = false;
    bool mode_set = false;
    int mode_idx = -1;
    bool res_set = false;
    int res_w = 0;
    int res_h = 0;
    bool width_set = false;
    int req_w = 0;
    bool height_set = false;
    int req_h = 0;
    bool fps_set = false;
    int req_fps = 0;
    bool fmt_set = false;
    domain::PixelFormat req_fmt = cur_act.pixel_format;

    auto fail_bad_request = [&](CamResult code, const std::string& msg) {
        out_http_status = 400;
        out_json_body = SerializeFormatJson(code, false, cur, msg);
    };

    size_t start = 0;
    while (start <= query.size()) {
        const size_t amp = query.find('&', start);
        const std::string pair = (amp == std::string::npos)
                                     ? query.substr(start)
                                     : query.substr(start, amp - start);
        start = (amp == std::string::npos) ? (query.size() + 1) : (amp + 1);
        if (pair.empty()) continue;

        const size_t eq = pair.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= pair.size()) {
            fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "malformed query parameter: " + pair);
            return;
        }
        const std::string key = pair.substr(0, eq);
        const std::string val = pair.substr(eq + 1);

        if (key == "mode") {
            if (!ParseStrictQueryInt(val, mode_idx)) {
                fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "invalid mode index: " + val);
                return;
            }
            mode_set = true;
            has_switch_param = true;
        } else if (key == "res" || key == "resolution") {
            if (!app::ParseResolutionWxH(val, res_w, res_h)) {
                fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "invalid resolution (expected even WxH): " + val);
                return;
            }
            res_set = true;
            has_switch_param = true;
        } else if (key == "width" || key == "w") {
            if (!ParseStrictQueryInt(val, req_w) || req_w < 64 || req_w > 8192 || (req_w & 1) != 0) {
                fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "invalid width (expected even 64..8192): " + val);
                return;
            }
            width_set = true;
            has_switch_param = true;
        } else if (key == "height" || key == "h") {
            if (!ParseStrictQueryInt(val, req_h) || req_h < 64 || req_h > 8192 || (req_h & 1) != 0) {
                fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "invalid height (expected even 64..8192): " + val);
                return;
            }
            height_set = true;
            has_switch_param = true;
        } else if (key == "fps") {
            if (!ParseStrictQueryInt(val, req_fps) || req_fps < 1 || req_fps > 240) {
                fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "invalid fps (expected 1..240): " + val);
                return;
            }
            fps_set = true;
            has_switch_param = true;
        } else if (key == "fmt" || key == "format" || key == "pixel_format" || key == "pixelFormat") {
            domain::PixelFormat parsed = domain::PixelFormat::NV12;
            if (!domain::ParsePixelFormatStr(val, parsed)) {
                fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "unknown pixel format: " + val);
                return;
            }
            if (!app::IsRuntimeSupportedPixelFormat(parsed)) {
                fail_bad_request(CAM_RESULT_E_NOT_SUPPORTED,
                                 std::string("unsupported pixel format: ") + domain::PixelFormatToStr(parsed));
                return;
            }
            bool backend_ok = cur.supported_pixel_formats.empty();
            for (auto sf : cur.supported_pixel_formats) {
                if (sf == parsed) {
                    backend_ok = true;
                    break;
                }
            }
            if (!backend_ok) {
                fail_bad_request(CAM_RESULT_E_NOT_SUPPORTED,
                                 std::string("backend does not support pixel format: ") +
                                     domain::PixelFormatToStr(parsed));
                return;
            }
            req_fmt = parsed;
            fmt_set = true;
            has_switch_param = true;
        } else {
            fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "unknown query parameter: " + key);
            return;
        }
    }

    if (!has_switch_param) {
        out_http_status = 200;
        out_json_body = SerializeFormatJson(CAM_RESULT_SUCCESS, false, cur, "active format");
        return;
    }

    int target_w = (cur_act.width > 0) ? cur_act.width : 1280;
    int target_h = (cur_act.height > 0) ? cur_act.height : 720;
    int target_fps = (cur_act.fps > 0) ? cur_act.fps : ((cur.wide_requested.fps > 0) ? cur.wide_requested.fps : 30);
    domain::PixelFormat target_fmt = cur_act.pixel_format;

    if (mode_set) {
        const domain::SensorModeInfo* matched = nullptr;
        for (const auto& m : cur.supported_modes) {
            if (m.mode_index == mode_idx) {
                matched = &m;
                break;
            }
        }
        if (!matched) {
            fail_bad_request(CAM_RESULT_E_INVALID_PARAM, "sensor mode index not found");
            return;
        }
        target_w = static_cast<int>(matched->width);
        target_h = static_cast<int>(matched->height);
        if (matched->max_fps >= 1.0) {
            target_fps = std::max(1, std::min(240, static_cast<int>(std::lround(matched->max_fps))));
        }
    }
    if (res_set) {
        target_w = res_w;
        target_h = res_h;
    }
    if (width_set) target_w = req_w;
    if (height_set) target_h = req_h;
    if (fps_set) target_fps = req_fps;
    if (fmt_set) target_fmt = req_fmt;

    application::ActiveFormatStatus updated{};
    std::string detail;
    const CamResult res =
        service.ReconfigureFormat(target_w, target_h, target_fps, target_fmt, &updated, &detail);

    if (!CAM_FAILED(res)) {
        out_http_status = 200;
        const bool switched = (detail != "format unchanged");
        out_json_body = SerializeFormatJson(res, switched, updated, detail);
        return;
    }

    out_http_status = (res == CAM_RESULT_E_INVALID_PARAM || res == CAM_RESULT_E_NOT_SUPPORTED) ? 400 : 500;
    out_json_body = SerializeFormatJson(res, false, updated, detail);
}

void HttpMjpegServer::ServeFormat(int client_fd, const std::string& path) {
    int status = 200;
    std::string body;
    HandleFormatRequest(*service_, path, status, body);
    const char* status_text = (status == 200) ? "OK"
                                              : ((status == 400) ? "Bad Request"
                                                                 : ((status == 501) ? "Not Implemented"
                                                                                    : "Internal Server Error"));
    char hdr[192];
    const int hlen = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        status, status_text, body.size());
    (void)SendAll(client_fd, hdr, static_cast<size_t>(hlen));
    (void)SendAll(client_fd, body.data(), body.size());
}

}  // namespace cam::adapters::inbound
