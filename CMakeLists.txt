cmake_minimum_required(VERSION 3.16)
project(jetson_camera_platform VERSION 0.2.0 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release, RelWithDebInfo, Debug)" FORCE)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Unified output directories under build/{lib,bin}
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# Embed $ORIGIN/../lib RPATH so binaries find libcam_core.so & libcam_chi.so cleanly
set(CMAKE_BUILD_RPATH "$ORIGIN/../lib")
set(CMAKE_INSTALL_RPATH "$ORIGIN/../lib")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d photo)
find_package(Threads REQUIRED)

option(CAM_ENABLE_GST_BACKEND "Build legacy GStreamer appsink backend (adds ~3-4MB GLib/Gst RSS)" OFF)
option(CAM_ENABLE_EIS "Enable DroneVisionCore EisNode + VPI 3.2.4 VIC hardware warp" OFF)

# Optional DroneVisionCore EIS + VPI 3.2.4 VIC static targets (isolated from umd/cam_chi/)
# VPI runtime (libnvvpi.so.3) is loaded lazily via dlopen/dlsym on EIS_Worker when eisEnable=1
# so libcam_sdk.so and camera_preview_app carry ZERO DT_NEEDED dependency on libnvvpi.so.3.
if(CAM_ENABLE_EIS)
    set(DVC_ROOT "${CMAKE_SOURCE_DIR}/third_party/drone_vision_core")
    find_package(vpi REQUIRED)

    add_library(dvc_eis_core STATIC
        "${DVC_ROOT}/domain/eis/eis_core.cpp"
        "${DVC_ROOT}/domain/calib/lens_model.cpp"
    )
    set_target_properties(dvc_eis_core PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_include_directories(dvc_eis_core PUBLIC "${DVC_ROOT}")
    target_compile_options(dvc_eis_core PRIVATE -Wall -Wextra -Wpedantic)

    add_library(dvc_adapter_vpi_vic STATIC
        "${DVC_ROOT}/adapters/vpi_vic/vpi_vic_warp_backend.cpp"
    )
    set_target_properties(dvc_adapter_vpi_vic PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_include_directories(dvc_adapter_vpi_vic PUBLIC "${DVC_ROOT}")
    target_include_directories(dvc_adapter_vpi_vic PRIVATE "/opt/nvidia/vpi3/include")
    target_compile_definitions(dvc_adapter_vpi_vic PRIVATE DVC_ENABLE_VPI=1)
    target_compile_options(dvc_adapter_vpi_vic PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(dvc_adapter_vpi_vic PUBLIC dvc_eis_core ${CMAKE_DL_LIBS})
endif()

# 1. UMD Core + KMD-domain Sync (.so) + CHI Orchestration (.so) + Pure-C11 SDK (.so)
add_subdirectory(umd/cam_core)
add_subdirectory(driver/sync)
add_subdirectory(umd/cam_chi)
add_subdirectory(cam_sdk)

# 2. Thin Client Apps (link .so only)
add_subdirectory(apps/preview_app)

# 3. Unit Tests
enable_testing()
add_executable(test_camera_core tests/test_camera_core.cpp)
target_compile_options(test_camera_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_camera_core PRIVATE preview_app_core cam_chi cam_kmd_sync cam_core /usr/lib/aarch64-linux-gnu/libjpeg.so.8 opencv_imgcodecs opencv_imgproc opencv_core)
add_test(NAME test_camera_core COMMAND test_camera_core)

# Pure-C11 minimal caller test linking ONLY libcam_sdk.so
add_executable(test_cam_sdk_c11 tests/test_cam_sdk_c11.c)
target_compile_options(test_cam_sdk_c11 PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(test_cam_sdk_c11 PRIVATE cam_sdk)
add_test(NAME test_cam_sdk_c11 COMMAND test_cam_sdk_c11)

# White-box mock integration test for CamSdkInstance + SdkNv12FramePool (no CSI hardware)
add_executable(test_cam_sdk_integration tests/test_cam_sdk_integration.cpp)
target_compile_options(test_cam_sdk_integration PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_cam_sdk_integration PRIVATE cam_sdk_internal)
add_test(NAME test_cam_sdk_integration COMMAND test_cam_sdk_integration)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(
    NAME test_cam_iq_video_analyzer
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_cam_iq_video_analyzer.py
  )
  add_test(
    NAME test_cam_trace_analyzer
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_cam_trace_analyzer.py
  )
  add_test(
    NAME test_cam_qa_tools
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_cam_qa_tools.py
  )
  add_test(
    NAME test_cam_cts
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_cam_cts.py
  )
endif()
