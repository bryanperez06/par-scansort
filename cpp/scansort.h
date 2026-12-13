#pragma once

/**
 * @file Shared state between the algorithm backend (scansort.cpp) and the
 * ImGui control panel (control_window.h).
 */

// C++ standard libraries
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "frame.h"

// The two kinds of operation the app can run
enum class Operation { Sort, Scan };

/**
 * A sorting implementation that can be selected from the control panel.
 * Sorts the keys in place. If record is set, the algorithm can also be
 * recorded step by step for the player.
 */
struct SortAlgorithm {
  const char *name;
  void (*sort)(std::vector<uint32_t> &keys);
  RecordFn record = nullptr;
};

/**
 * An exclusive prefix scan implementation that can be selected from the
 * control panel: out[i] = in[0] + ... + in[i-1], with out[0] = 0.
 */
struct ScanAlgorithm {
  const char *name;
  void (*scan)(const std::vector<uint32_t> &in, std::vector<uint32_t> &out);
  RecordFn record = nullptr;
};

// Largest array that can be recorded: 2^12 keys (each step stores a copy)
constexpr size_t kMaxRecordExp = 12;

/**
 * The step-through player: frames recorded from one run of an algorithm,
 * shown in the viewport one at a time.
 */
struct Playback {
  bool active = false;          ///< the viewport shows frames, not the keys
  Frames frames;                ///< frames[0] is the input
  std::string algorithm;        ///< name of the recorded algorithm
  size_t current = 0;           ///< frame being shown
  bool playing = false;         ///< advance automatically
  bool loop = false;            ///< restart at the end
  bool highlight = true;        ///< draw keys that just changed in white
  float steps_per_second = 4.0f;
  double last_step_time = 0.0;  ///< when the current frame was shown (s)
  uint32_t max_value = 0;       ///< largest value in any frame (fixed scale)
  bool correct = false;         ///< the last frame matches the reference
};

// Every algorithm the control panel can choose from (filled in at startup;
// GPU algorithms are only listed if a CUDA device was found)
const std::vector<SortAlgorithm> &SortAlgorithms();
const std::vector<ScanAlgorithm> &ScanAlgorithms();

/**
 * Everything the GUI needs to know about the current array and the last run.
 */
struct AppState {
  Operation operation = Operation::Sort;
  size_t n_exp = 16;             ///< the array holds 2^n_exp keys
  std::vector<uint32_t> keys;    ///< input (sorted in place by a sort)
  std::vector<uint32_t> result;  ///< output of the last scan
  size_t sort_algorithm = 0;     ///< index into SortAlgorithms()
  size_t scan_algorithm = 0;     ///< index into ScanAlgorithms()

  double last_ms = -1.0;         ///< duration of the last run (ms), < 0 if none

  // Phases of the last run if it was on the GPU, measured with CUDA events.
  // last_ms also includes device allocation, which is in none of the phases.
  bool gpu_phases = false;       ///< the fields below are valid
  float upload_ms = 0.0f;        ///< host -> device copy
  float kernel_ms = 0.0f;        ///< kernels only
  float download_ms = 0.0f;      ///< device -> host copy

  std::string last_name;         ///< algorithm used for the last run
  bool correct = false;          ///< result of the last correctness check
  bool show_result = false;      ///< draw the scan result instead of the keys
  bool dirty = true;             ///< the visualization needs to be redrawn
  std::string error;             ///< error from the last run, empty if none
  std::string device;            ///< description of the CUDA device

  Playback playback;             ///< step-through recording, if any
};

extern AppState state;

// Name of the algorithm currently selected for the current operation
const char *SelectedAlgorithmName();

/**
 * Fills state.keys with 2^state.n_exp random keys: full 32-bit values for
 * sorting, and values in [0, 255] for scanning (so sums of up to 2^24 keys
 * don't overflow and the scanned result is easy to read).
 */
void GenerateKeys();

// Runs the selected algorithm for the current operation, timing it and
// checking the result
void Run();

// Whether the selected algorithm can be recorded step by step
bool CanRecord();

// Records the selected algorithm on the current keys and starts playback
// (the keys themselves are left unchanged, so it can be recorded again)
void Record();

// Leaves the player and shows the keys again
void ExitPlayback();

// Shows a given frame of the recording
void SetFrame(size_t index);

// Called once at startup and every frame by display.cpp
void InitializeApp();
void UpdateApp();

// Times every algorithm over a range of array sizes and prints a table to
// stdout without opening the GUI (run with --benchmark). Returns 0 if every
// result was correct.
int RunBenchmark();
