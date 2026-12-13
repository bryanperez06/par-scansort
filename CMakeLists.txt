# Dependencies are pulled automatically via vcpkg manifest mode.
# Build with:
#   VCPKG_ROOT=/path/to/vcpkg cmake --preset default
#   cmake --build build
cmake_minimum_required(VERSION 3.24)
project(par-scansort LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA is optional: if the CUDA Toolkit is installed, the GPU algorithms are
# compiled in; otherwise the project still builds with only the CPU ones.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  # "native" compiles for the GPU(s) found in this machine at configure time
  # (sm_120 for an RTX 50-series card). Override with -DCMAKE_CUDA_ARCHITECTURES
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(SCANSORT_CUDA ON)
  message(STATUS "par-scansort: CUDA ${CMAKE_CUDA_COMPILER_VERSION} found, GPU algorithms enabled")
else()
  set(SCANSORT_CUDA OFF)
  message(STATUS "par-scansort: CUDA not found, building CPU algorithms only")
endif()

# include all optimizations
set(CMAKE_BUILD_TYPE Release)

# export the compile_commands.json file to the build directory for clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# glm (header-only, ships a CMake config package via vcpkg)
find_package(glm CONFIG REQUIRED)

# add the TIRA library (Git submodule of this project)
add_subdirectory(tira)

# Find everything needed to run ImGui using OpenGL with GLFW3
find_package(imgui CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(OpenGL REQUIRED)

# Windows only exposes OpenGL 1.1 in its headers and in opengl32.dll, so
# anything newer has to be loaded at runtime. glad does that; see cpp/opengl.h.
find_package(glad CONFIG REQUIRED)

# OpenMP for the multithreaded CPU algorithms. MSVC's default /openmp only
# implements OpenMP 2.0 (parallel for with signed loop indices, single, barrier,
# critical, atomic; no tasks), so the CPU code sticks to those features.
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(scansort
                            cpp/scansort.cpp
                            cpp/cpu/cpu_algorithms.cpp
                            cpp/display.cpp
                            cpp/imgui_manager.cpp
)

# tira_images carries the tira and stb include roots, so neither is repeated
# here. cpp/stb_image_impl.cpp is gone with it: the tira_stb target inside
# tira/ is the same two #defines, compiled once.
target_include_directories(scansort PRIVATE
          ${CMAKE_SOURCE_DIR}
)

target_link_libraries(scansort PRIVATE
                                        tira_images
                                        glm::glm
                                        imgui::imgui
                                        glfw
                                        glad::glad
                                        OpenGL::GL
                                        OpenMP::OpenMP_CXX
)

if(SCANSORT_CUDA)
  target_sources(scansort PRIVATE cpp/cuda/gpu.cu cpp/cuda/scan.cu cpp/cuda/bitonic.cu)
  target_compile_definitions(scansort PRIVATE SCANSORT_CUDA)

  if(MSVC)
    # CCCL (Thrust/CUB) requires MSVC's standards-conforming preprocessor, and
    # __cplusplus has to report the real language version
    target_compile_options(scansort PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor,/Zc:__cplusplus>
      $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor /Zc:__cplusplus>
    )
  endif()
endif()
