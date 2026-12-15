# libcam_chi.so (CHI-style UMD Orchestration & Algorithms: Dual-Cam, FrameSync, future Zoom/EIS/AI)
add_library(cam_chi SHARED
    src/chi_nodes.cpp
    src/color_shading_corrector.cpp
    src/dual_camera_service.cpp
    src/three_a_sync_node.cpp
    src/scene_analyzer.cpp
    src/specular_glare_remover.cpp
    src/photo_capture_service.cpp
    src/online_spatial_aligner.cpp
    src/zoom_sat_controller.cpp
)

set_target_properties(cam_chi PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

target_include_directories(cam_chi
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_options(cam_chi PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(cam_chi
    PUBLIC
        cam_kmd_sync
        cam_core
        Threads::Threads
    PRIVATE
        opencv_photo
        opencv_features2d
        opencv_calib3d
        opencv_imgcodecs
        opencv_imgproc
        opencv_core
)
