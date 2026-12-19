# Reusable preview app logic (CLI/config parser + HTTP server) for app & unit tests
add_library(preview_app_core STATIC
    src/app_config_cli.cpp
    src/http_mjpeg_server.cpp
)
target_include_directories(preview_app_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(preview_app_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(preview_app_core
    PUBLIC
        cam_chi
        cam_core
        Threads::Threads
)

# camera_preview_app (Thin Inbound App linking libcam_chi.so & libcam_core.so)
add_executable(camera_preview_app
    src/main.cpp
)

target_compile_options(camera_preview_app PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(camera_preview_app
    PRIVATE
        preview_app_core
)
