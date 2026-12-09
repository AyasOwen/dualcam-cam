# libcam_kmd_sync.so (KMD-domain Driver Control Library built as user-space .so for safe fast iteration)
add_library(cam_kmd_sync SHARED
    src/frame_sync_engine.cpp
)

set_target_properties(cam_kmd_sync PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

target_include_directories(cam_kmd_sync
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_options(cam_kmd_sync PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(cam_kmd_sync
    PUBLIC
        cam_core
        Threads::Threads
)
