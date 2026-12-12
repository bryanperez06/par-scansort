// Standard library includes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <vector>

// Project includes
#include "scansort.h"

#ifdef SCANSORT_CUDA
#include "cuda/gpu.h"
#endif

extern std::vector<unsigned char> image_buffer;
extern size_t s_exp;

SortState state;

// ---------------------------------------------------------------------------
// Sorting algorithms
// ---------------------------------------------------------------------------

namespace {

// Baseline: the serial C++ standard library sort
void StdSort(std::vector<uint32_t> &keys) { std::sort(keys.begin(), keys.end()); }

// The algorithms shown in the control panel, filled in by RegisterAlgorithms()
std::vector<SortAlgorithm> algorithms;

/**
 * Builds the list of algorithms shown in the control panel. Add new
 * implementations here (OpenMP merge sort, CUDA radix sort, CUDA bitonic sort,
 * hybrid, ...). GPU algorithms are only listed if a CUDA device was found.
 */
void RegisterAlgorithms([[maybe_unused]] bool gpu_available) {
  algorithms.clear();
  algorithms.push_back({"std::sort (CPU, serial)", StdSort});

#ifdef SCANSORT_CUDA
  if (gpu_available)
    algorithms.push_back({"thrust::sort (GPU, incl. transfers)", ThrustSort});
#endif
}

} // namespace

const std::vector<SortAlgorithm> &Algorithms() { return algorithms; }

// ---------------------------------------------------------------------------
// Array management
// ---------------------------------------------------------------------------

void GenerateKeys() {
  static std::mt19937 rng(std::random_device{}());
  std::uniform_int_distribution<uint32_t> dist;

  state.keys.resize(size_t(1) << state.n_exp);
  for (uint32_t &k : state.keys)
    k = dist(rng);

  state.sorted = std::is_sorted(state.keys.begin(), state.keys.end());
  state.dirty = true;
}

void RunSort() {
  const SortAlgorithm &algorithm = Algorithms()[state.algorithm];

  state.error.clear();
  auto start = std::chrono::steady_clock::now();
  try {
    algorithm.sort(state.keys);
  } catch (const std::exception &e) {
    // e.g. a CUDA error reported by Thrust: show it instead of crashing
    state.error = e.what();
  }
  auto end = std::chrono::steady_clock::now();

  state.last_ms = std::chrono::duration<double, std::milli>(end - start).count();
  state.last_name = algorithm.name;
  state.sorted = std::is_sorted(state.keys.begin(), state.keys.end());
  state.dirty = true;
}

// ---------------------------------------------------------------------------
// Visualization
// ---------------------------------------------------------------------------

namespace {

// Maps a value in [0, 1] to a blue -> cyan -> green -> yellow -> red ramp
void Colormap(float v, unsigned char rgb[3]) {
  float r = std::clamp(1.5f - std::abs(4.0f * v - 3.0f), 0.0f, 1.0f);
  float g = std::clamp(1.5f - std::abs(4.0f * v - 2.0f), 0.0f, 1.0f);
  float b = std::clamp(1.5f - std::abs(4.0f * v - 1.0f), 0.0f, 1.0f);
  rgb[0] = static_cast<unsigned char>(r * 255);
  rgb[1] = static_cast<unsigned char>(g * 255);
  rgb[2] = static_cast<unsigned char>(b * 255);
}

/**
 * Draws the array as a bar chart: one column per sample of the array, with
 * the bar height and color given by the key value. Larger arrays are sampled
 * evenly so the whole array always fits in the image.
 */
void DrawKeys() {
  const size_t s = size_t(1) << s_exp;
  image_buffer.assign(s * s * 3, 20); // dark gray background

  const size_t n = state.keys.size();
  if (n == 0)
    return;

  for (size_t xi = 0; xi < s; xi++) {
    const uint32_t key = state.keys[xi * n / s];
    const float v = static_cast<float>(key) / 4294967295.0f;
    const size_t height = static_cast<size_t>(v * (s - 1)) + 1;

    unsigned char rgb[3];
    Colormap(v, rgb);

    // row 0 is the top of the image, so bars grow up from the last row
    for (size_t yi = s - height; yi < s; yi++) {
      unsigned char *pixel = &image_buffer[(yi * s + xi) * 3];
      pixel[0] = rgb[0];
      pixel[1] = rgb[1];
      pixel[2] = rgb[2];
    }
  }
}

} // namespace

// ---------------------------------------------------------------------------
// Hooks called from display.cpp
// ---------------------------------------------------------------------------

void InitializeApp() {
  bool gpu_available = false;
#ifdef SCANSORT_CUDA
  gpu_available = GpuInitialize(state.device);
#else
  state.device = "not built (CMake did not find the CUDA Toolkit)";
#endif
  RegisterAlgorithms(gpu_available);
  GenerateKeys();
}

int RunBenchmark() {
  InitializeApp();
  std::printf("GPU: %s\n\n", state.device.c_str());
  std::printf("%-40s %10s %12s %12s %7s\n", "algorithm", "N", "median ms",
              "Mkeys/s", "sorted");

  constexpr int runs = 5;
  int failures = 0;

  for (size_t n_exp = 16; n_exp <= 24; n_exp += 2) {
    state.n_exp = n_exp;

    for (size_t a = 0; a < Algorithms().size(); a++) {
      state.algorithm = a;
      std::vector<double> times;
      bool all_sorted = true;

      for (int r = 0; r < runs; r++) {
        GenerateKeys();
        RunSort();
        times.push_back(state.last_ms);
        all_sorted = all_sorted && state.sorted && state.error.empty();
      }

      std::sort(times.begin(), times.end());
      const double median = times[runs / 2];
      const size_t n = state.keys.size();
      std::printf("%-40s %10zu %12.3f %12.1f %7s\n", Algorithms()[a].name, n,
                  median, n / (median * 1e3), all_sorted ? "yes" : "NO");
      if (!state.error.empty())
        std::printf("  error: %s\n", state.error.c_str());
      if (!all_sorted)
        failures++;
    }
  }
  return failures == 0 ? 0 : 1;
}

void UpdateApp() {
  if (state.dirty) {
    DrawKeys();
    state.dirty = false;
  }
}
