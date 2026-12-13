// Standard library includes
#include <string>
#include <vector>

// Project includes
#include "control_window.h"
#include "imgui_manager.h"
#include "playback_window.h"
#include "scansort.h"
#include "viewport_window.h"

// The image shown in the viewport (interleaved 8-bit RGB), 2^s_exp pixels wide
std::vector<unsigned char> image_buffer;
size_t s_exp = 9;

int main(int argc, char **argv) {

  // command-line benchmark mode: no window, just a timing table
  if (argc > 1 && std::string(argv[1]) == "--benchmark")
    return RunBenchmark();

  // initialize OpenGL, GLFW and ImGui
  ImguiManager manager("par-scansort");

  // Add the ViewportWindow, which displays the contents of image_buffer
  manager.AddWindow(std::make_unique<ViewportWindow>());

  // Add the ControlWindow, which selects and runs the sorting algorithms
  manager.AddWindow(std::make_unique<ControlWindow>());

  // Add the step-through player, which animates an algorithm step by step
  manager.AddWindow(std::make_unique<PlaybackWindow>());

  // Generate the initial array
  InitializeApp();

  // enter the render loop
  while (manager.Running()) {

    // Render the ImGui interface (displaying the image_buffer)
    manager.Render();

    // Redraw the image_buffer if the array changed
    UpdateApp();
  }
}
