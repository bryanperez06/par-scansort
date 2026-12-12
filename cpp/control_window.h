#pragma once

// C++ standard libraries
#include <cstddef>
#include <vector>

// Library includes
#include <imgui.h>

// Project includes
#include "imgui_window.h"
#include "scansort.h"

/**
 * @brief Provides ImGui widgets to choose the operation (sort or scan), array
 * size and algorithm, run it, and report how long it took.
 */
class ControlWindow : public ImguiWindow {
protected:
  // A combo box over any list of algorithms with a `name` member
  template <typename Algorithm>
  static void AlgorithmCombo(const std::vector<Algorithm> &algorithms,
                             size_t &selected) {
    if (ImGui::BeginCombo("algorithm", algorithms[selected].name)) {
      for (size_t i = 0; i < algorithms.size(); i++) {
        const bool is_selected = (i == selected);
        if (ImGui::Selectable(algorithms[i].name, is_selected))
          selected = i;
        if (is_selected)
          ImGui::SetItemDefaultFocus();
      }
      ImGui::EndCombo();
    }
  }

public:
  void Render() override {
    ImGui::Begin("Controls");

    // operation: switching regenerates the keys, since sort and scan use
    // different value ranges
    int operation = static_cast<int>(state.operation);
    bool changed = ImGui::RadioButton("sort", &operation, 0);
    ImGui::SameLine();
    changed |= ImGui::RadioButton("scan", &operation, 1);
    if (changed && operation != static_cast<int>(state.operation)) {
      state.operation = static_cast<Operation>(operation);
      state.last_ms = -1.0;
      GenerateKeys();
    }

    // array size, as a power of two
    int n_exp = static_cast<int>(state.n_exp);
    if (ImGui::SliderInt("log2(N)", &n_exp, 4, 24)) {
      state.n_exp = static_cast<size_t>(n_exp);
      GenerateKeys();
    }
    ImGui::Text("N = %zu keys", state.keys.size());

    if (state.operation == Operation::Sort)
      AlgorithmCombo(SortAlgorithms(), state.sort_algorithm);
    else
      AlgorithmCombo(ScanAlgorithms(), state.scan_algorithm);

    if (ImGui::Button("Shuffle"))
      GenerateKeys();
    ImGui::SameLine();
    if (ImGui::Button(state.operation == Operation::Sort ? "Sort" : "Scan"))
      Run();

    if (state.operation == Operation::Scan && !state.result.empty()) {
      ImGui::SameLine();
      if (ImGui::Checkbox("show result", &state.show_result))
        state.dirty = true;
    }

    ImGui::Separator();
    ImGui::TextWrapped("GPU: %s", state.device.c_str());
    if (!state.error.empty())
      ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "error: %s",
                         state.error.c_str());
    if (state.last_ms >= 0.0) {
      ImGui::Text("last run: %s", state.last_name.c_str());
      ImGui::Text("correct: %s", state.correct ? "yes" : "NO");
      ImGui::Text("time: %.3f ms", state.last_ms);
      const double mkeys_per_s =
          state.last_ms > 0.0 ? state.keys.size() / (state.last_ms * 1e3) : 0.0;
      ImGui::Text("throughput: %.1f Mkeys/s", mkeys_per_s);

      // GPU runs: break the time into copies and kernels
      if (state.gpu_phases) {
        ImGui::Separator();
        ImGui::Text("upload:   %8.3f ms", state.upload_ms);
        ImGui::Text("kernels:  %8.3f ms", state.kernel_ms);
        ImGui::Text("download: %8.3f ms", state.download_ms);
        const double kernel_mkeys =
            state.kernel_ms > 0.0f
                ? state.keys.size() / (state.kernel_ms * 1e3)
                : 0.0;
        ImGui::Text("kernel throughput: %.1f Mkeys/s", kernel_mkeys);
        const double total = state.last_ms;
        if (total > 0.0)
          ImGui::Text("time in kernels: %.0f%%",
                      100.0 * state.kernel_ms / total);
      }
    }

    ImGui::End();
  }
};
