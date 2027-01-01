cmake_minimum_required(VERSION 3.16)
project(DroneVisionCore VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DRONE_VISION_ENABLE_VPI "Enable Jetson VPI 3.2.4 VIC hardware warp backend" OFF)

# Shared strict warning flags (zero third-party heavy dependencies)
add_library(dvc_warnings INTERFACE)
if(MSVC)
  target_compile_options(dvc_warnings INTERFACE /W4 /permissive-)
else()
  target_compile_options(dvc_warnings INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

# Domain core library (pure C++20, zero OS/OpenCV/VPI/TRT/CUDA dependencies)
add_library(dvc_eis_core STATIC
  domain/eis/eis_core.cpp
  domain/calib/lens_model.cpp
)
target_include_directories(dvc_eis_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(dvc_eis_core PRIVATE dvc_warnings)

# Dataset adapter library (lightweight file/stream parsers for .gcsv, gyro_frame.txt, lens profiles)
add_library(dvc_adapter_dataset STATIC
  adapters/dataset/gyro_parser.cpp
  adapters/dataset/lens_profile_parser.cpp
)
target_include_directories(dvc_adapter_dataset
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(dvc_adapter_dataset
  PUBLIC
    dvc_eis_core
  PRIVATE
    dvc_warnings
)

# VPI 3.2.4 VIC warp backend adapter (PC builds policy + Fail-Closed stub when DRONE_VISION_ENABLE_VPI=OFF)
add_library(dvc_adapter_vpi_vic STATIC
  adapters/vpi_vic/vpi_vic_warp_backend.cpp
)
target_include_directories(dvc_adapter_vpi_vic
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(dvc_adapter_vpi_vic
  PUBLIC
    dvc_eis_core
  PRIVATE
    dvc_warnings
)
if(DRONE_VISION_ENABLE_VPI)
  find_package(vpi REQUIRED)
  target_compile_definitions(dvc_adapter_vpi_vic PRIVATE DVC_ENABLE_VPI=1)
  target_link_libraries(dvc_adapter_vpi_vic PUBLIC vpi)
endif()

# Lightweight regression CLI for real gyro trajectories (.gcsv / deep_imu_vs)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/eis_regression_cli.cpp")
  add_executable(eis_regression_cli
    tools/eis_regression_cli.cpp
  )
  target_link_libraries(eis_regression_cli
    PRIVATE
      dvc_eis_core
      dvc_adapter_dataset
      dvc_warnings
  )
endif()

# Offline per-frame inverse warp exporter for real video verification (cv2.remap)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/eis_warp_export_cli.cpp")
  add_executable(eis_warp_export_cli
    tools/eis_warp_export_cli.cpp
  )
  target_link_libraries(eis_warp_export_cli
    PRIVATE
      dvc_eis_core
      dvc_adapter_dataset
      dvc_warnings
  )
endif()

# High-rate .gcsv Rolling Shutter per-video-frame warp exporter (e.g. GoPro-Gyro 855Hz)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/eis_gcsv_warp_export_cli.cpp")
  add_executable(eis_gcsv_warp_export_cli
    tools/eis_gcsv_warp_export_cli.cpp
  )
  target_link_libraries(eis_gcsv_warp_export_cli
    PRIVATE
      dvc_eis_core
      dvc_adapter_dataset
      dvc_warnings
  )
endif()

# Unit & mathematical invariant tests
include(CTest)
if(BUILD_TESTING)
  add_executable(test_eis_core
    tests/test_eis_core.cpp
  )
  target_link_libraries(test_eis_core
    PRIVATE
      dvc_eis_core
      dvc_adapter_dataset
      dvc_warnings
  )
  add_test(NAME eis_core_invariants COMMAND test_eis_core)

  add_executable(test_lens_and_profile
    tests/test_lens_and_profile.cpp
  )
  target_link_libraries(test_lens_and_profile
    PRIVATE
      dvc_eis_core
      dvc_adapter_dataset
      dvc_warnings
  )
  add_test(NAME lens_and_profile_checks COMMAND test_lens_and_profile)

  add_executable(test_vpi_vic_backend
    tests/test_vpi_vic_backend.cpp
  )
  target_link_libraries(test_vpi_vic_backend
    PRIVATE
      dvc_adapter_vpi_vic
      dvc_warnings
  )
  if(DRONE_VISION_ENABLE_VPI)
    target_compile_definitions(test_vpi_vic_backend PRIVATE DVC_ENABLE_VPI=1)
  endif()
  add_test(NAME vpi_vic_policy_checks COMMAND test_vpi_vic_backend)
endif()
