# Parallel Scan & Sort

A heterogeneous (CPU + GPU) programming project that implements and compares
parallel prefix scan and sorting algorithms, with an ImGui front end that
visualizes the data and reports performance. The GUI infrastructure comes from
the `par-raytrace` course template.

## Building
Dependencies are pulled automatically through vcpkg manifest mode.
```
cmake --preset vs2026      # or vs2022, or default (Ninja)
cmake --build build --config Release
```
The executable is `build/Release/scansort.exe`.

## Layout
- `cpp/display.cpp`: `main()`, which creates the windows and runs the render loop.
- `cpp/imgui_manager.*`, `cpp/imgui_window.h`: the GLFW/OpenGL/ImGui setup and
  window base class (unchanged from the template).
- `cpp/viewport_window.h`: shows `image_buffer` as a texture.
- `cpp/control_window.h`: array size, algorithm choice, and timing results.
- `cpp/scansort.h`, `cpp/scansort.cpp`: the array, the list of sorting
  algorithms, and the bar-chart visualization.

## Adding an algorithm
Write a function `void MySort(std::vector<uint32_t>& keys)` and add it to the
list in `Algorithms()` in `cpp/scansort.cpp`. It then shows up in the control
panel's algorithm menu, and every run is timed and checked for correctness.
