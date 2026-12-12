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

// The two kinds of operation the app can run
enum class Operation { Sort, Scan };

/**
 * A sorting implementation that can be selected from the control panel.
 * Sorts the keys in place.
 */
struct SortAlgorithm {
  const char *name;
  void (*sort)(std::vector<uint32_t> &keys);
};

/**
 * An exclusive prefix scan implementation that can be selected from the
 * control panel: out[i] = in[0] + ... + in[i-1], with out[0] = 0.
 */
struct ScanAlgorithm {
  const char *name;
  void (*scan)(const std::vector<uint32_t> &in, std::vector<uint32_t> &out);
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

// Called once at startup and every frame by display.cpp
void InitializeApp();
void UpdateApp();

// Times every algorithm over a range of array sizes and prints a table to
// stdout without opening the GUI (run with --benchmark). Returns 0 if every
// result was correct.
int RunBenchmark();
