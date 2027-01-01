# libcam_sdk.so (Pure-C11 ABI facade over libcam_chi.so + libcam_core.so)
# Internal static library reused by white-box mock integration tests without leaking
# any C++/STL/OpenCV symbols out of libcam_sdk.so.
add_library(cam_sdk_internal STATIC
    src/cam_sdk_instance.cpp
    src/eis_runtime_adapter.cpp
)
target_include_directories(cam_sdk_internal
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/common/include>
)
target_compile_options(cam_sdk_internal PRIVATE
    -Wall -Wextra -Wpedantic
    -fvisibility=hidden
    -fvisibility-inlines-hidden
)
target_link_libraries(cam_sdk_internal
    PUBLIC
        cam_chi
        cam_kmd_sync
        cam_core
        opencv_imgproc
        opencv_core
        Threads::Threads
)
if(CAM_ENABLE_EIS)
    target_compile_definitions(cam_sdk_internal PRIVATE CAM_ENABLE_EIS=1)
    target_link_libraries(cam_sdk_internal PRIVATE dvc_adapter_vpi_vic dvc_eis_core)
endif()

# Public shared library: strictly exports ONLY cam_sdk_* C symbols via -fvisibility=hidden
# and linker version script.
add_library(cam_sdk SHARED
    src/cam_sdk_c_api.cpp
    src/cam_sdk_instance.cpp
    src/eis_runtime_adapter.cpp
)

set_target_properties(cam_sdk PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    BUILD_RPATH "$ORIGIN;$ORIGIN/../lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/libcam_sdk.map"
)

# Public consumers see ONLY pure-C11 common/include (zero C++/OpenCV/Argus header leakage).
target_include_directories(cam_sdk
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/common/include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(cam_sdk PRIVATE
    -Wall -Wextra -Wpedantic
    -fvisibility=hidden
    -fvisibility-inlines-hidden
)

target_link_options(cam_sdk PRIVATE
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libcam_sdk.map"
    "-Wl,--exclude-libs,ALL"
)

target_link_libraries(cam_sdk
    PRIVATE
        # Strict DT_NEEDED order: standard libjpeg.so.8 (LIBJPEG_8.0) MUST precede
        # libnvargus_socketclient.so (direct or transitive via libcam_core.so) so NVIDIA's
        # transitive libnvjpeg.so never interposes OpenCV JPEG encode/decode.
        -Wl,--no-as-needed
        /usr/lib/aarch64-linux-gnu/libjpeg.so.8
        -Wl,--as-needed
        cam_chi
        cam_kmd_sync
        cam_core
        opencv_imgproc
        opencv_core
        Threads::Threads
)
if(CAM_ENABLE_EIS)
    target_compile_definitions(cam_sdk PRIVATE CAM_ENABLE_EIS=1)
    target_link_libraries(cam_sdk PRIVATE dvc_adapter_vpi_vic dvc_eis_core)
endif()
