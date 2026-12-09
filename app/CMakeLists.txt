cmake_minimum_required(VERSION 3.16)
project(camera_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)
find_package(Threads REQUIRED)

# Pure Hexagonal Core + non-HW adapters (unit-testable without camera hardware)
add_library(camera_core STATIC
    src/application/dual_camera_service.cpp
    src/adapters/outbound/txt_config_provider.cpp
    src/adapters/outbound/kmd_sysfs_adapter.cpp
)

target_include_directories(camera_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/include
)

target_compile_options(camera_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(camera_core PUBLIC Threads::Threads)

# Main executable (Composition Root + HW/HTTP adapters)
add_executable(camera_app
    src/adapters/outbound/argus_gstreamer_source.cpp
    src/adapters/outbound/opencv_frame_composer.cpp
    src/adapters/inbound/http_mjpeg_server.cpp
    src/adapters/inbound/main.cpp
)

target_include_directories(camera_app PRIVATE ${OpenCV_INCLUDE_DIRS})
target_compile_options(camera_app PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(camera_app PRIVATE camera_core ${OpenCV_LIBS} Threads::Threads)

# Automated unit test for CamResult, LogMask, TxtConfigProvider & degradation flow
enable_testing()
add_executable(test_camera_core
    tests/test_camera_core.cpp
)
target_compile_options(test_camera_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(test_camera_core PRIVATE camera_core)
add_test(NAME test_camera_core COMMAND test_camera_core)
