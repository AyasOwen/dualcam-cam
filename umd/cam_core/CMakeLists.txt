# libcam_core.so (CamX-style UMD Core: Domain, Ports, HW/Config/KMD Adapters)
if(CAM_ENABLE_GST_BACKEND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GST REQUIRED gstreamer-1.0 gstreamer-app-1.0)
endif()

set(JETSON_MMAPI_INC "/usr/src/jetson_multimedia_api/include")
set(JETSON_NV_LIB_DIR "/usr/lib/aarch64-linux-gnu/nvidia")

set(CAM_CORE_SOURCES
    src/txt_config_provider.cpp
    src/kmd_sysfs_adapter.cpp
    src/libargus_source.cpp
    src/nvbuf_preview_ring.cpp
    src/opencv_frame_composer.cpp
    src/yuv_file_storage.cpp
    src/drq.cpp
    src/thread_affinity.cpp
)
if(CAM_ENABLE_GST_BACKEND)
    list(APPEND CAM_CORE_SOURCES src/gst_appsink_source.cpp)
endif()

add_library(cam_core SHARED ${CAM_CORE_SOURCES})

set_target_properties(cam_core PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

target_include_directories(cam_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/common/include>
        ${OpenCV_INCLUDE_DIRS}
    PRIVATE
        ${JETSON_MMAPI_INC}
)

if(CAM_ENABLE_GST_BACKEND)
    target_compile_definitions(cam_core PUBLIC CAM_HAS_GST_BACKEND=1)
    target_include_directories(cam_core PRIVATE ${GST_INCLUDE_DIRS})
endif()

target_compile_options(cam_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(cam_core
    PUBLIC
        Threads::Threads
    PRIVATE
        # Ensure standard libjpeg.so.8 (LIBJPEG_8.0) precedes NVIDIA libnvargus_socketclient.so
        # in DT_NEEDED so its transitive libnvjpeg.so does not interpose OpenCV's cv::imencode.
        -Wl,--no-as-needed
        /usr/lib/aarch64-linux-gnu/libjpeg.so.8
        -Wl,--as-needed
        opencv_imgcodecs
        opencv_imgproc
        opencv_core
        ${JETSON_NV_LIB_DIR}/libnvargus_socketclient.so
        ${JETSON_NV_LIB_DIR}/libnvbufsurface.so
)
if(CAM_ENABLE_GST_BACKEND)
    target_link_libraries(cam_core PRIVATE ${GST_LIBRARIES})
endif()
