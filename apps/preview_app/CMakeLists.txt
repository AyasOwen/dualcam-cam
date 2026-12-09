# camera_preview_app (Thin Inbound App linking libcam_chi.so & libcam_core.so)
add_executable(camera_preview_app
    src/http_mjpeg_server.cpp
    src/main.cpp
)

target_compile_options(camera_preview_app PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(camera_preview_app
    PRIVATE
        cam_chi
        cam_core
        Threads::Threads
)
