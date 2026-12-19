# Builds the voxcpm_audiocpp Python extension against a checkout of audio.cpp.
# AUDIOCPP_SOURCE_DIR must point at audio.cpp at the commit in AUDIOCPP_COMMIT (native/README.md).
cmake_minimum_required(VERSION 3.20)
project(voxcpm_audiocpp LANGUAGES C CXX)

set(AUDIOCPP_SOURCE_DIR "$ENV{AUDIOCPP_SOURCE_DIR}" CACHE PATH "audio.cpp source checkout")
if (NOT EXISTS "${AUDIOCPP_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Set AUDIOCPP_SOURCE_DIR to an audio.cpp checkout (see native/README.md)")
endif()

# Only the VoxCPM2 family, position-independent so it links into a shared module, and portable
# CPU kernels: the image is built on another machine than the GPU host that runs it. The model
# specs are compiled in, so loading a GGUF needs no model_specs/ directory at run time.
set(AUDIOCPP_DEPLOYMENT_BUILD ON CACHE BOOL "" FORCE)
set(AUDIOCPP_MODEL_SET custom CACHE STRING "" FORCE)
set(AUDIOCPP_MODELS voxcpm2 CACHE STRING "" FORCE)
set(ENGINE_ENABLE_NATIVE_CPU OFF CACHE BOOL "" FORCE)
set(ENGINE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ENGINE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${AUDIOCPP_SOURCE_DIR}" audiocpp EXCLUDE_FROM_ALL)

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(voxcpm_audiocpp src/voxcpm_audiocpp.cpp)
target_compile_features(voxcpm_audiocpp PRIVATE cxx_std_17)
target_link_libraries(voxcpm_audiocpp PRIVATE engine_runtime)
install(TARGETS voxcpm_audiocpp LIBRARY DESTINATION .)
