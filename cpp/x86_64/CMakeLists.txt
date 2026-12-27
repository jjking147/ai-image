cmake_minimum_required(VERSION 3.16)
project(ai_image_stitcher LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED)
message(STATUS "Found OpenCV ${OpenCV_VERSION}: ${OpenCV_INCLUDE_DIRS}")

# Prefer self-contained official ONNX Runtime SDK (pure-ASCII path for MinGW ld on Windows)
set(LOCAL_ORT_ROOT "E:/msys64/opt/onnxruntime")
if(DEFINED ENV{ONNXRUNTIME_ROOT} AND EXISTS "$ENV{ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
    set(LOCAL_ORT_ROOT "$ENV{ONNXRUNTIME_ROOT}")
endif()
if(EXISTS "${LOCAL_ORT_ROOT}/include/onnxruntime_cxx_api.h")
    set(ORT_INCLUDE_DIRS "${LOCAL_ORT_ROOT}/include")
    set(ORT_DLL "${LOCAL_ORT_ROOT}/lib/onnxruntime.dll")
    set(ORT_LIB "${LOCAL_ORT_ROOT}/lib/onnxruntime.dll")
    message(STATUS "Using local ONNX Runtime SDK: ${LOCAL_ORT_ROOT}")
else()
    find_package(onnxruntime CONFIG REQUIRED)
    set(ORT_INCLUDE_DIRS "")
    set(ORT_LIB onnxruntime::onnxruntime)
    set(ORT_DLL $<TARGET_FILE:onnxruntime::onnxruntime>)
    message(STATUS "Using system ONNX Runtime")
endif()

set(STITCHER_OPENCV_LIBS opencv_core opencv_imgproc opencv_imgcodecs opencv_photo opencv_stitching opencv_video)
if(OpenCV_VERSION_MAJOR GREATER_EQUAL 5)
    list(APPEND STITCHER_OPENCV_LIBS opencv_features opencv_calib)
else()
    list(APPEND STITCHER_OPENCV_LIBS opencv_features2d opencv_calib3d)
endif()

add_executable(image_stitcher image_stitcher.cpp xfeat_onnx.cpp)
target_include_directories(image_stitcher PRIVATE ${OpenCV_INCLUDE_DIRS} ${ORT_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(image_stitcher PRIVATE ${STITCHER_OPENCV_LIBS} ${ORT_LIB})

add_executable(kpdump kpdump.cpp xfeat_onnx.cpp)
target_include_directories(kpdump PRIVATE ${OpenCV_INCLUDE_DIRS} ${ORT_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kpdump PRIVATE ${STITCHER_OPENCV_LIBS} ${ORT_LIB})

add_executable(simple_stitcher simple_stitcher.cpp)
target_include_directories(simple_stitcher PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(simple_stitcher PRIVATE ${STITCHER_OPENCV_LIBS})

if(MINGW)
    target_compile_options(image_stitcher PRIVATE -O3 -march=native -fopenmp -Wall -Wextra)
    target_link_options(image_stitcher PRIVATE -fopenmp)
    target_compile_options(kpdump PRIVATE -O3 -march=native -Wall -Wextra)
    target_compile_options(simple_stitcher PRIVATE -O3 -march=native -Wall -Wextra)
endif()

# Copy matching onnxruntime.dll beside executables so Windows never loads old System32/onnxruntime.dll
if(WIN32)
    add_custom_command(TARGET image_stitcher POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_DLL}"
            "$<TARGET_FILE_DIR:image_stitcher>/onnxruntime.dll"
    )
    add_custom_command(TARGET kpdump POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ORT_DLL}"
            "$<TARGET_FILE_DIR:kpdump>/onnxruntime.dll"
    )
endif()
