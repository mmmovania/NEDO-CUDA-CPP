cmake_minimum_required(VERSION 3.20)
project(nedo_cuda_app LANGUAGES C CXX)

option(NEDO_CUDA "Simulate on the GPU with CUDA (OFF builds a slow CPU version for testing)" ON)
option(NEDO_BUILD_TESTS "Build nedo_selftest" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- simulation library
if(NEDO_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    if(MSVC)
      message(FATAL_ERROR "CMake could not use CUDA with this Visual Studio (MSVC ${CMAKE_CXX_COMPILER_VERSION}).\n"
        "Each CUDA version supports only certain Visual Studio versions:\n"
        "  CUDA 12.0 - 12.3: Visual Studio 2019, or early 2022 (MSVC below 19.40)\n"
        "  CUDA 13.2 and newer: Visual Studio 2019, 2022 or 2026\n"
        "Delete the build folder, then choose a matching one, for example:\n"
        "  cmake -S . -B build -G \"Visual Studio 16 2019\" -A x64\n"
        "If a supported version still fails, see 'Windows problems' in README.md.\n")
    else()
      message(FATAL_ERROR "No CUDA compiler found. Install the CUDA Toolkit (nvcc must be on PATH), "
                          "pass -DCMAKE_CUDA_COMPILER=/path/to/nvcc, or use -DNEDO_CUDA=OFF for the CPU version.")
    endif()
  endif()
  set(user_architectures "${CMAKE_CUDA_ARCHITECTURES}")
  enable_language(CUDA)
  if(NOT user_architectures)
    # CUDA 13 dropped everything before Turing (GTX 16 / RTX 20). Older toolkits also cover GTX 900 and 10.
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
      set(CMAKE_CUDA_ARCHITECTURES 52 75)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
  endif()
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  add_library(nedo_sim STATIC src/sim/solver.cu src/sim/world.cpp)
  if(MSVC AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    # The CUDA 13 headers require the standard-conforming preprocessor.
    target_compile_options(nedo_sim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
  endif()
else()
  set(CMAKE_CXX_STANDARD 20)
  add_library(nedo_sim STATIC src/sim/solver_cpu.cpp src/sim/world.cpp)
  find_package(OpenMP COMPONENTS CXX)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(nedo_sim PUBLIC OpenMP::OpenMP_CXX)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nedo_sim PRIVATE -O3 -march=native)
  endif()
endif()
target_include_directories(nedo_sim PUBLIC src src/sim)
if(WIN32)
  # The CUDA headers include windows.h, which otherwise defines min and max as macros.
  target_compile_definitions(nedo_sim PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# ---- GLFW: use an installed copy, otherwise download it
find_package(glfw3 3.3 QUIET)
if(NOT glfw3_FOUND)
  include(FetchContent)
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)   # X11 also runs under Wayland desktops, with fewer packages
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  FetchContent_Declare(glfw URL https://github.com/glfw/glfw/archive/refs/tags/3.4.tar.gz)
  FetchContent_MakeAvailable(glfw)
endif()

# ---- viewer
add_executable(nedo_app src/app/main.cpp src/app/renderer.cpp src/app/scenes.cpp src/app/original_scenes.cpp src/app/npz.cpp)
target_include_directories(nedo_app PRIVATE third_party)
target_link_libraries(nedo_app PRIVATE nedo_sim glfw ${CMAKE_DL_LIBS})
target_compile_definitions(nedo_app PRIVATE NEDO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(WIN32)
  target_compile_definitions(nedo_app PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()
add_custom_command(TARGET nedo_app POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/shaders $<TARGET_FILE_DIR:nedo_app>/shaders
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_CURRENT_SOURCE_DIR}/assets $<TARGET_FILE_DIR:nedo_app>/assets)

if(NEDO_BUILD_TESTS)
  enable_testing()
  add_executable(nedo_selftest tests/selftest.cpp)
  target_link_libraries(nedo_selftest PRIVATE nedo_sim)
  add_test(NAME matches_original_nedo
    COMMAND nedo_selftest ${CMAKE_CURRENT_SOURCE_DIR}/assets/nedo-2026-12-28.bin ${CMAKE_CURRENT_SOURCE_DIR}/tests/reference.txt)
endif()
