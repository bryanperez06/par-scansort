#pragma once

// C++ standard libraries
#include <cstddef>

// Library includes
#include <imgui.h>

// Project includes
#include "imgui_window.h"
#include "scansort.h"

/**
 * @brief Provides ImGui widgets to choose the array size and sorting
 * algorithm, run the sort, and report how long it took.
 */
class ControlWindow : public ImguiWindow {
public:
  void Render() override {
    ImGui::Begin("Controls");

    // array size, as a power of two
    int n_exp = static_cast<int>(state.n_exp);
    if (ImGui::SliderInt("log2(N)", &n_exp, 4, 24)) {
      state.n_exp = static_cast<size_t>(n_exp);
      GenerateKeys();
    }
    ImGui::Text("N = %zu keys", state.keys.size());

    // algorithm selection
    const auto &algorithms = Algorithms();
    if (ImGui::BeginCombo("algorithm", algorithms[state.algorithm].name)) {
      for (size_t i = 0; i < algorithms.size(); i++) {
        const bool selected = (i == state.algorithm);
        if (ImGui::Selectable(algorithms[i].name, selected))
          state.algorithm = i;
        if (selected)
          ImGui::SetItemDefaultFocus();
      }
      ImGui::EndCombo();
    }

    if (ImGui::Button("Shuffle"))
      GenerateKeys();
    ImGui::SameLine();
    if (ImGui::Button("Sort"))
      RunSort();

    ImGui::Separator();
    ImGui::TextWrapped("GPU: %s", state.device.c_str());
    if (!state.error.empty())
      ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "error: %s",
                         state.error.c_str());
    ImGui::Text("sorted: %s", state.sorted ? "yes" : "no");
    if (state.last_ms >= 0.0) {
      ImGui::Text("last run: %s", state.last_name.c_str());
      ImGui::Text("time: %.3f ms", state.last_ms);
      const double mkeys_per_s =
          state.last_ms > 0.0 ? state.keys.size() / (state.last_ms * 1e3) : 0.0;
      ImGui::Text("throughput: %.1f Mkeys/s", mkeys_per_s);
    }

    ImGui::End();
  }
};
