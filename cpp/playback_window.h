#pragma once

// C++ standard libraries
#include <cstddef>

// Library includes
#include <imgui.h>

// Project includes
#include "imgui_window.h"
#include "scansort.h"

/**
 * @brief The step-through player: records the selected algorithm one step at
 * a time and plays the steps back in the viewport, with controls to pause,
 * scrub, and change the speed.
 */
class PlaybackWindow : public ImguiWindow {
public:
  void Render() override {
    ImGui::Begin("Step-through");
    Playback &pb = state.playback;

    // recording
    const bool can_record = CanRecord();
    const bool small_enough = state.n_exp <= kMaxRecordExp;
    ImGui::BeginDisabled(!can_record || !small_enough);
    if (ImGui::Button("Record"))
      Record();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (!can_record)
      ImGui::TextDisabled("(this algorithm can't be recorded)");
    else if (!small_enough)
      ImGui::TextDisabled("(set log2(N) <= %zu)", kMaxRecordExp);
    else
      ImGui::TextDisabled("(steps of the selected algorithm)");

    if (!pb.active || pb.frames.empty()) {
      ImGui::TextWrapped(
          "Recordable: merge sort (OpenMP), bitonic sort, Hillis-Steele and "
          "Blelloch scans. Tip: log2(N) between 5 and 9 is easiest to follow.");
      ImGui::End();
      return;
    }

    ImGui::Separator();
    ImGui::TextWrapped("%s", pb.algorithm.c_str());

    // transport controls
    const size_t last = pb.frames.size() - 1;
    if (ImGui::Button("|<"))
      SetFrame(0);
    ImGui::SameLine();
    if (ImGui::Button("<") && pb.current > 0) {
      pb.playing = false;
      SetFrame(pb.current - 1);
    }
    ImGui::SameLine();
    if (ImGui::Button(pb.playing ? "Pause" : "Play")) {
      if (!pb.playing && pb.current == last)
        SetFrame(0); // play again from the start
      pb.playing = !pb.playing;
      SetFrame(pb.current);
    }
    ImGui::SameLine();
    if (ImGui::Button(">") && pb.current < last) {
      pb.playing = false;
      SetFrame(pb.current + 1);
    }
    ImGui::SameLine();
    if (ImGui::Button(">|"))
      SetFrame(last);

    int frame = static_cast<int>(pb.current);
    if (ImGui::SliderInt("step", &frame, 0, static_cast<int>(last))) {
      pb.playing = false;
      SetFrame(static_cast<size_t>(frame));
    }
    ImGui::SliderFloat("steps/s", &pb.steps_per_second, 0.5f, 60.0f, "%.1f",
                       ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("loop", &pb.loop);
    ImGui::SameLine();
    if (ImGui::Checkbox("highlight changes", &pb.highlight))
      state.dirty = true;

    // what the current step did
    ImGui::Separator();
    ImGui::Text("step %zu of %zu", pb.current, last);
    ImGui::TextWrapped("%s", pb.frames[pb.current].label.c_str());
    if (pb.current == last)
      ImGui::Text("final result correct: %s", pb.correct ? "yes" : "NO");

    ImGui::Separator();
    if (ImGui::Button("Exit step-through"))
      ExitPlayback();

    ImGui::End();
  }
};
