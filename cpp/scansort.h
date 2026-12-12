#pragma once

/**
 * @file Shared state between the sorting backend (scansort.cpp) and the
 * ImGui control panel (control_window.h).
 */

// C++ standard libraries
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

/**
 * A sorting implementation that can be selected from the control panel.
 * Add new CPU, OpenMP, CUDA, or hybrid sorts to the list in Algorithms().
 */
struct SortAlgorithm {
  const char *name;
  void (*sort)(std::vector<uint32_t> &keys);
};

// Every algorithm the control panel can choose from
const std::vector<SortAlgorithm> &Algorithms();

/**
 * Everything the GUI needs to know about the current array and the last run.
 */
struct SortState {
  size_t n_exp = 16;           ///< the array holds 2^n_exp keys
  std::vector<uint32_t> keys;  ///< the keys being sorted
  size_t algorithm = 0;        ///< index into Algorithms()
  double last_ms = -1.0;       ///< duration of the last sort (ms), < 0 if none
  std::string last_name;       ///< algorithm used for the last sort
  bool sorted = false;         ///< result of the last correctness check
  bool dirty = true;           ///< the visualization needs to be redrawn
  std::string error;           ///< error from the last sort, empty if none
  std::string device;          ///< description of the CUDA device
};

extern SortState state;

// Fills state.keys with 2^state.n_exp random keys
void GenerateKeys();

// Sorts state.keys with the selected algorithm, timing and verifying the result
void RunSort();

// Called once at startup and every frame by display.cpp
void InitializeApp();
void UpdateApp();

// Times every algorithm over a range of array sizes and prints a table to
// stdout without opening the GUI (run with --benchmark). Returns 0 if every
// result was correctly sorted.
int RunBenchmark();
