# Parallel Scan & Sort

A heterogeneous (CPU + GPU) programming project that implements and compares
parallel prefix scan and sorting algorithms, with an ImGui front end that
visualizes the data, animates the algorithms step by step, and reports
performance. The GUI infrastructure comes from the `par-raytrace` course
template.

## Requirements
- Visual Studio 2022 or 2026 with the C++ workload
- CMake 3.24+ and vcpkg (`VCPKG_ROOT` set); dependencies are pulled
  automatically through vcpkg manifest mode
- Optional: CUDA Toolkit 12.8+ (13.x for Visual Studio 2026). Without it the
  project builds with the CPU algorithms only.

Clone with the `tira` submodule:
```
git clone --recurse-submodules https://github.com/bryanperez06/par-scansort.git
```

## Building and running (any PowerShell)
```
cmake --preset vs2026            # or vs2022
cmake --build --preset vs2026
.\build\vs2026\Release\scansort.exe
.\build\vs2026\Release\scansort.exe --benchmark
```
Each preset builds into its own folder under `build/`. The `default` (Ninja)
preset is what Visual Studio uses when you open the folder; from a terminal it
only builds inside a *Developer PowerShell for VS*.

`--benchmark` runs a correctness self-test, then times every algorithm from
64K to 16M keys, splitting GPU time into upload, kernel, and download.

## Layout
- `cpp/display.cpp`: `main()`, which creates the windows and runs the render
  loop (or the benchmark).
- `cpp/imgui_manager.*`, `cpp/imgui_window.h`, `cpp/viewport_window.h`: the
  GLFW/OpenGL/ImGui setup from the template.
- `cpp/control_window.h`: sort/scan choice, array size, algorithm, timings.
- `cpp/playback_window.h`: the step-through player.
- `cpp/scansort.h`, `cpp/scansort.cpp`: app state, the algorithm lists,
  correctness checks, drawing, and the benchmark.
- `cpp/cpu/`: serial baselines and the OpenMP merge sort and scan.
- `cpp/cuda/`: GPU code: Hillis-Steele and Blelloch scans (`scan.cu`),
  bitonic sort (`bitonic.cu`), CUB baselines and device setup (`gpu.cu`).

## Adding an algorithm
Write a sort `void MySort(std::vector<uint32_t>& keys)` or a scan
`void MyScan(const std::vector<uint32_t>& in, std::vector<uint32_t>& out)` and
add it in `RegisterAlgorithms()` in `cpp/scansort.cpp`. It then shows up in the
control panel and the benchmark, and every run is timed and checked. To make
it recordable, also pass a function returning a `Frames` list (see
`cpp/frame.h`).
