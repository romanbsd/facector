cmake_minimum_required(VERSION 3.24)

project(facector LANGUAGES CXX)

include(FetchContent)
include(ExternalProject)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FACECTOR_DOWNLOAD_MODEL "Download the default InsightFace ONNX model during the build" ON)
if(UNIX AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(FACECTOR_DEFAULT_USE_CUDA ON)
else()
    set(FACECTOR_DEFAULT_USE_CUDA OFF)
endif()
if(APPLE)
    set(FACECTOR_DEFAULT_USE_COREML ON)
else()
    set(FACECTOR_DEFAULT_USE_COREML OFF)
endif()
option(FACECTOR_USE_CUDA "Use the ONNX Runtime CUDA execution provider on Linux x64" ${FACECTOR_DEFAULT_USE_CUDA})
option(FACECTOR_USE_COREML "Use the ONNX Runtime CoreML execution provider on macOS" ${FACECTOR_DEFAULT_USE_COREML})
set(FACECTOR_MODEL_URL
    "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_l/w600k_r50.onnx"
    CACHE STRING "URL for the InsightFace recognition ONNX model")
set(FACECTOR_MODEL_FILE
    "${CMAKE_BINARY_DIR}/models/w600k_r50.onnx"
    CACHE FILEPATH "Path where the default ONNX model is stored")
set(FACECTOR_DETECTOR_MODEL_URL
    "https://huggingface.co/deepghs/insightface/resolve/main/buffalo_l/det_10g.onnx"
    CACHE STRING "URL for the InsightFace SCRFD detector ONNX model")
set(FACECTOR_DETECTOR_MODEL_FILE
    "${CMAKE_BINARY_DIR}/models/det_10g.onnx"
    CACHE FILEPATH "Path where the default SCRFD detector ONNX model is stored")
get_filename_component(FACECTOR_MODEL_DIR "${FACECTOR_MODEL_FILE}" DIRECTORY)
get_filename_component(FACECTOR_DETECTOR_MODEL_DIR "${FACECTOR_DETECTOR_MODEL_FILE}" DIRECTORY)

set(FACECTOR_ORT_VERSION "1.26.0" CACHE STRING "ONNX Runtime binary release version")
set(FACECTOR_ORT_CUDA_MAJOR "12" CACHE STRING "ONNX Runtime CUDA package major version. Supported values: 12, 13")

if(APPLE)
    if(FACECTOR_USE_CUDA)
        message(FATAL_ERROR "FACECTOR_USE_CUDA is only supported for the ONNX Runtime linux-x64-gpu binary package")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(FACECTOR_ORT_PLATFORM "osx-arm64")
    else()
        set(FACECTOR_ORT_PLATFORM "osx-x86_64")
    endif()
    set(FACECTOR_ORT_ARCHIVE_EXT "tgz")
    set(FACECTOR_ORT_LIB_NAME "${CMAKE_SHARED_LIBRARY_PREFIX}onnxruntime${CMAKE_SHARED_LIBRARY_SUFFIX}")
elseif(UNIX)
    if(FACECTOR_USE_COREML)
        message(FATAL_ERROR "FACECTOR_USE_COREML is only supported on macOS")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        if(FACECTOR_USE_CUDA)
            message(FATAL_ERROR "FACECTOR_USE_CUDA is only wired to ONNX Runtime's linux-x64-gpu binary package")
        endif()
        set(FACECTOR_ORT_PLATFORM "linux-aarch64")
    else()
        if(FACECTOR_USE_CUDA)
            if(FACECTOR_ORT_CUDA_MAJOR STREQUAL "13")
                set(FACECTOR_ORT_PLATFORM "linux-x64-gpu_cuda13")
            elseif(FACECTOR_ORT_CUDA_MAJOR STREQUAL "12")
                set(FACECTOR_ORT_PLATFORM "linux-x64-gpu")
            else()
                message(FATAL_ERROR "FACECTOR_ORT_CUDA_MAJOR must be 12 or 13")
            endif()
        else()
            set(FACECTOR_ORT_PLATFORM "linux-x64")
        endif()
    endif()
    set(FACECTOR_ORT_ARCHIVE_EXT "tgz")
    set(FACECTOR_ORT_LIB_NAME "${CMAKE_SHARED_LIBRARY_PREFIX}onnxruntime${CMAKE_SHARED_LIBRARY_SUFFIX}")
elseif(WIN32)
    set(FACECTOR_ORT_PLATFORM "win-x64")
    set(FACECTOR_ORT_ARCHIVE_EXT "zip")
    set(FACECTOR_ORT_LIB_NAME "onnxruntime.lib")
else()
    message(FATAL_ERROR "Unsupported platform for ONNX Runtime binary download")
endif()

set(FACECTOR_ORT_PACKAGE "onnxruntime-${FACECTOR_ORT_PLATFORM}-${FACECTOR_ORT_VERSION}")
set(FACECTOR_ORT_URL
    "https://github.com/microsoft/onnxruntime/releases/download/v${FACECTOR_ORT_VERSION}/${FACECTOR_ORT_PACKAGE}.${FACECTOR_ORT_ARCHIVE_EXT}")
set(FACECTOR_ORT_PREFIX "${CMAKE_BINARY_DIR}/_deps/onnxruntime")
set(FACECTOR_ORT_ROOT "${FACECTOR_ORT_PREFIX}/src/onnxruntime")

ExternalProject_Add(onnxruntime_external
    URL "${FACECTOR_ORT_URL}"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
    SOURCE_DIR "${FACECTOR_ORT_ROOT}")

file(MAKE_DIRECTORY "${FACECTOR_ORT_ROOT}/include")
add_library(onnxruntime SHARED IMPORTED GLOBAL)
add_dependencies(onnxruntime onnxruntime_external)
set_target_properties(onnxruntime PROPERTIES
    IMPORTED_LOCATION "${FACECTOR_ORT_ROOT}/lib/${FACECTOR_ORT_LIB_NAME}"
    IMPORTED_IMPLIB "${FACECTOR_ORT_ROOT}/lib/${FACECTOR_ORT_LIB_NAME}"
    INTERFACE_INCLUDE_DIRECTORIES "${FACECTOR_ORT_ROOT}/include")

set(FACECTOR_TURBOJPEG_PREFIX "${CMAKE_BINARY_DIR}/_deps/libjpeg-turbo-install")
set(FACECTOR_TURBOJPEG_LIB "${FACECTOR_TURBOJPEG_PREFIX}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}turbojpeg${CMAKE_STATIC_LIBRARY_SUFFIX}")
ExternalProject_Add(libjpeg_turbo_external
    GIT_REPOSITORY https://github.com/libjpeg-turbo/libjpeg-turbo.git
    GIT_TAG 3.0.3
    GIT_SHALLOW TRUE
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${FACECTOR_TURBOJPEG_PREFIX}
        -DENABLE_SHARED=OFF
        -DENABLE_STATIC=ON
        -DWITH_JPEG8=OFF
        -DWITH_TURBOJPEG=ON
        -DWITH_TOOLS=OFF
        -DWITH_TESTS=OFF
    BUILD_BYPRODUCTS "${FACECTOR_TURBOJPEG_LIB}"
    INSTALL_DIR "${FACECTOR_TURBOJPEG_PREFIX}")

file(MAKE_DIRECTORY "${FACECTOR_TURBOJPEG_PREFIX}/include")
add_library(turbojpeg STATIC IMPORTED GLOBAL)
add_dependencies(turbojpeg libjpeg_turbo_external)
set_target_properties(turbojpeg PROPERTIES
    IMPORTED_LOCATION "${FACECTOR_TURBOJPEG_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${FACECTOR_TURBOJPEG_PREFIX}/include")

FetchContent_Declare(
    cpp-httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG v0.18.3
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(cpp-httplib)

if(FACECTOR_DOWNLOAD_MODEL)
    add_custom_command(
        OUTPUT "${FACECTOR_MODEL_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${FACECTOR_MODEL_DIR}"
        COMMAND "${CMAKE_COMMAND}" "-Durl=${FACECTOR_MODEL_URL}" "-Doutput=${FACECTOR_MODEL_FILE}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/download_file.cmake"
        COMMENT "Downloading InsightFace ONNX model"
        VERBATIM)
    add_custom_command(
        OUTPUT "${FACECTOR_DETECTOR_MODEL_FILE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${FACECTOR_DETECTOR_MODEL_DIR}"
        COMMAND "${CMAKE_COMMAND}" "-Durl=${FACECTOR_DETECTOR_MODEL_URL}" "-Doutput=${FACECTOR_DETECTOR_MODEL_FILE}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/download_file.cmake"
        COMMENT "Downloading InsightFace SCRFD detector ONNX model"
        VERBATIM)
    add_custom_target(download_model ALL DEPENDS "${FACECTOR_MODEL_FILE}" "${FACECTOR_DETECTOR_MODEL_FILE}")
endif()

add_executable(facector
    src/face_detector.cpp
    src/face_embedder.cpp
    src/image_preprocess.cpp
    src/onnx_session.cpp
    src/main.cpp)

target_include_directories(facector PRIVATE src)
target_link_libraries(facector PRIVATE httplib::httplib turbojpeg onnxruntime)

if(FACECTOR_DOWNLOAD_MODEL)
    add_dependencies(facector download_model)
endif()

target_compile_definitions(facector PRIVATE
    FACECTOR_DEFAULT_MODEL_PATH="$<SHELL_PATH:${FACECTOR_MODEL_FILE}>"
    FACECTOR_DEFAULT_DETECTOR_MODEL_PATH="$<SHELL_PATH:${FACECTOR_DETECTOR_MODEL_FILE}>")

if(FACECTOR_USE_CUDA)
    target_compile_definitions(facector PRIVATE FACECTOR_USE_CUDA=1)
endif()
if(FACECTOR_USE_COREML)
    target_compile_definitions(facector PRIVATE FACECTOR_USE_COREML=1)
endif()

if(APPLE)
    set_target_properties(facector PROPERTIES
        BUILD_RPATH "${FACECTOR_ORT_ROOT}/lib")
elseif(UNIX)
    set_target_properties(facector PROPERTIES
        BUILD_RPATH "$ORIGIN;${FACECTOR_ORT_ROOT}/lib")
endif()

add_custom_command(TARGET facector POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${FACECTOR_ORT_ROOT}/lib/${FACECTOR_ORT_LIB_NAME}"
        "$<TARGET_FILE_DIR:facector>"
    VERBATIM)
