// Standard library includes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <string>
#include <utility>
#include <vector>

// Project includes
#include "cpu/cpu_algorithms.h"
#include "scansort.h"

#ifdef SCANSORT_CUDA
#include "cuda/gpu.h"
#endif

extern std::vector<unsigned char> image_buffer;
extern size_t s_exp;

AppState state;

// ---------------------------------------------------------------------------
// Algorithm lists
// ---------------------------------------------------------------------------

namespace {

std::vector<SortAlgorithm> sort_algorithms;
std::vector<ScanAlgorithm> scan_algorithms;

/**
 * Builds the lists of algorithms shown in the control panel. Add new
 * implementations here. GPU algorithms are only listed if a CUDA device was
 * found. The first entry of each list is the serial reference.
 */
void RegisterAlgorithms([[maybe_unused]] bool gpu_available) {
  // {name, function, step-through recorder (optional)}
  sort_algorithms = {
      {"std::sort (CPU, serial)", StdSort},
      {"merge sort (CPU, OpenMP)", OmpMergeSort, RecordMergeSort},
  };
  scan_algorithms = {
      {"std::exclusive_scan (CPU, serial)", SerialScan},
      {"reduce-then-scan (CPU, OpenMP)", OmpScan},
  };

#ifdef SCANSORT_CUDA
  if (gpu_available) {
    sort_algorithms.push_back(
        {"bitonic sort (GPU)", BitonicSort, RecordBitonicSort});
    sort_algorithms.push_back({"CUB radix sort (GPU)", CubRadixSort});

    scan_algorithms.push_back({"Hillis-Steele (GPU)", GpuHillisSteeleScan,
                               RecordHillisSteeleScan});
    scan_algorithms.push_back(
        {"Blelloch (GPU)", GpuBlellochScan, RecordBlellochScan});
    scan_algorithms.push_back({"CUB ExclusiveSum (GPU)", CubScan});
  }
#endif
}

} // namespace

const std::vector<SortAlgorithm> &SortAlgorithms() { return sort_algorithms; }
const std::vector<ScanAlgorithm> &ScanAlgorithms() { return scan_algorithms; }

const char *SelectedAlgorithmName() {
  return state.operation == Operation::Sort
             ? sort_algorithms[state.sort_algorithm].name
             : scan_algorithms[state.scan_algorithm].name;
}

// ---------------------------------------------------------------------------
// Array management
// ---------------------------------------------------------------------------

void GenerateKeys() {
  static std::mt19937 rng(std::random_device{}());
  const uint32_t max_key = state.operation == Operation::Sort ? UINT32_MAX : 255;
  std::uniform_int_distribution<uint32_t> dist(0, max_key);

  state.keys.resize(size_t(1) << state.n_exp);
  for (uint32_t &k : state.keys)
    k = dist(rng);

  state.result.clear();
  state.show_result = false;
  state.correct = false;
  ExitPlayback();
  state.dirty = true;
}

void Run() {
  ExitPlayback();
  state.error.clear();
  state.last_name = SelectedAlgorithmName();
#ifdef SCANSORT_CUDA
  ClearGpuTiming();
#endif

  std::chrono::steady_clock::time_point start, end;
  try {
    if (state.operation == Operation::Sort) {
      // keep a copy so the result can be checked against std::sort (a
      // result that is sorted but lost or duplicated keys would fail)
      std::vector<uint32_t> reference = state.keys;

      start = std::chrono::steady_clock::now();
      sort_algorithms[state.sort_algorithm].sort(state.keys);
      end = std::chrono::steady_clock::now();

      std::sort(reference.begin(), reference.end());
      state.correct = (state.keys == reference);
      state.show_result = false;
    } else {
      start = std::chrono::steady_clock::now();
      scan_algorithms[state.scan_algorithm].scan(state.keys, state.result);
      end = std::chrono::steady_clock::now();

      // check against the serial scan (not timed)
      std::vector<uint32_t> reference;
      SerialScan(state.keys, reference);
      state.correct = (state.result == reference);
      state.show_result = true;
    }
  } catch (const std::exception &e) {
    // e.g. a CUDA error: show it instead of crashing
    end = std::chrono::steady_clock::now();
    state.error = e.what();
    state.correct = false;
  }

  state.last_ms = std::chrono::duration<double, std::milli>(end - start).count();

  state.gpu_phases = false;
#ifdef SCANSORT_CUDA
  const GpuTiming timing = LastGpuTiming();
  if (timing.valid && state.error.empty()) {
    state.gpu_phases = true;
    state.upload_ms = timing.upload_ms;
    state.kernel_ms = timing.compute_ms;
    state.download_ms = timing.download_ms;
  }
#endif

  state.dirty = true;
}

// ---------------------------------------------------------------------------
// Step-through playback
// ---------------------------------------------------------------------------

namespace {

double Now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

RecordFn SelectedRecorder() {
  return state.operation == Operation::Sort
             ? sort_algorithms[state.sort_algorithm].record
             : scan_algorithms[state.scan_algorithm].record;
}

} // namespace

bool CanRecord() { return SelectedRecorder() != nullptr; }

void Record() {
  Playback &pb = state.playback;
  const RecordFn record = SelectedRecorder();
  if (record == nullptr)
    return;

  state.error.clear();
  if (state.keys.size() > (size_t(1) << kMaxRecordExp)) {
    state.error = "recording needs log2(N) <= " + std::to_string(kMaxRecordExp);
    return;
  }

  Frames frames;
  try {
    frames = record(state.keys);
  } catch (const std::exception &e) {
    state.error = e.what();
    return;
  }
  if (frames.empty())
    return;

  // check the last frame against the reference result
  std::vector<uint32_t> reference;
  if (state.operation == Operation::Sort) {
    reference = state.keys;
    std::sort(reference.begin(), reference.end());
  } else {
    SerialScan(state.keys, reference);
  }
  pb.correct = (frames.back().values == reference);

  // one fixed vertical scale for the whole recording, so bars visibly grow
  // during a scan instead of each frame being rescaled
  pb.max_value = 0;
  for (const Frame &f : frames)
    for (uint32_t v : f.values)
      pb.max_value = std::max(pb.max_value, v);

  pb.frames = std::move(frames);
  pb.algorithm = SelectedAlgorithmName();
  pb.active = true;
  pb.playing = true;
  pb.current = 0;
  pb.last_step_time = Now();
  state.dirty = true;
}

void ExitPlayback() {
  Playback &pb = state.playback;
  if (pb.active)
    state.dirty = true;
  pb.active = false;
  pb.playing = false;
  pb.frames.clear();
}

void SetFrame(size_t index) {
  Playback &pb = state.playback;
  if (pb.frames.empty())
    return;
  pb.current = std::min(index, pb.frames.size() - 1);
  pb.last_step_time = Now();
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
 * Draws an array as a bar chart: one column per evenly spaced sample of the
 * array, with bar height and color given by the value relative to max_value.
 * When there are fewer keys than pixel columns, each key gets a wide bar with
 * a one-pixel gap. If previous is given, keys whose value differs from it are
 * drawn in white, to show what the last step changed.
 */
void DrawArray(const std::vector<uint32_t> &values, uint32_t max_value,
               const std::vector<uint32_t> *previous = nullptr) {
  const size_t s = size_t(1) << s_exp;
  image_buffer.assign(s * s * 3, 20); // dark gray background

  const size_t n = values.size();
  if (n == 0 || max_value == 0)
    return;

  const size_t bar_width = n < s ? s / n : 1;

  for (size_t xi = 0; xi < s; xi++) {
    if (bar_width >= 3 && xi % bar_width == bar_width - 1)
      continue; // gap between wide bars

    const size_t index = xi * n / s;
    const uint32_t value = values[index];
    const float v = static_cast<float>(static_cast<double>(value) / max_value);
    const size_t height = static_cast<size_t>(v * (s - 1)) + 1;

    unsigned char rgb[3];
    if (previous != nullptr && (*previous)[index] != value)
      rgb[0] = rgb[1] = rgb[2] = 255; // changed in the last step
    else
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

void UpdateApp() {
  Playback &pb = state.playback;

  // advance the player at the chosen speed
  if (pb.active && pb.playing && !pb.frames.empty()) {
    const double now = Now();
    if (now - pb.last_step_time >= 1.0 / pb.steps_per_second) {
      pb.last_step_time = now;
      if (pb.current + 1 < pb.frames.size())
        pb.current++;
      else if (pb.loop)
        pb.current = 0;
      else
        pb.playing = false;
      state.dirty = true;
    }
  }

  if (!state.dirty)
    return;

  if (pb.active && !pb.frames.empty()) {
    const Frame &frame = pb.frames[pb.current];
    const std::vector<uint32_t> *previous =
        (pb.highlight && pb.current > 0) ? &pb.frames[pb.current - 1].values
                                         : nullptr;
    DrawArray(frame.values, pb.max_value, previous);
  } else {
    const std::vector<uint32_t> &values =
        state.show_result ? state.result : state.keys;
    const uint32_t max_value =
        values.empty() ? 0 : *std::max_element(values.begin(), values.end());
    DrawArray(values, max_value);
  }
  state.dirty = false;
}

namespace {

/**
 * Checks every algorithm on awkward sizes (not powers of two, partial GPU
 * blocks, sizes just past a block or a recursion level). Returns the number of
 * failures.
 */
int RunSelfTest() {
  const size_t sizes[] = {1,    2,    7,      511,    512,    513,     1023,
                          1024, 1025, 100000, 524289, 1048577, 3000017};
  int failures = 0;

  std::mt19937 rng(12345);
  for (size_t n : sizes) {
    std::vector<uint32_t> keys(n);
    std::uniform_int_distribution<uint32_t> full;
    for (uint32_t &k : keys)
      k = full(rng);

    std::vector<uint32_t> sorted_ref = keys;
    std::sort(sorted_ref.begin(), sorted_ref.end());
    for (const SortAlgorithm &a : sort_algorithms) {
      std::vector<uint32_t> result = keys;
      try {
        a.sort(result);
      } catch (const std::exception &e) {
        std::printf("  %s, N=%zu: error: %s\n", a.name, n, e.what());
      }
      if (result != sorted_ref) {
        std::printf("  FAILED: %s, N=%zu\n", a.name, n);
        failures++;
      }
    }

    std::vector<uint32_t> scan_ref;
    SerialScan(keys, scan_ref); // full-range keys: also tests wraparound
    for (const ScanAlgorithm &a : scan_algorithms) {
      std::vector<uint32_t> result;
      try {
        a.scan(keys, result);
      } catch (const std::exception &e) {
        std::printf("  %s, N=%zu: error: %s\n", a.name, n, e.what());
      }
      if (result != scan_ref) {
        std::printf("  FAILED: %s, N=%zu\n", a.name, n);
        failures++;
      }
    }
  }

  // step-through recorders: the last frame must be the correct result, on
  // the power-of-two sizes the player allows
  for (size_t n_exp : {size_t(1), size_t(5), kMaxRecordExp}) {
    const size_t n = size_t(1) << n_exp;
    std::vector<uint32_t> sort_keys(n), scan_keys(n);
    std::uniform_int_distribution<uint32_t> full, small(0, 255);
    for (size_t i = 0; i < n; i++) {
      sort_keys[i] = full(rng);
      scan_keys[i] = small(rng);
    }

    std::vector<uint32_t> sorted_ref = sort_keys, scan_ref;
    std::sort(sorted_ref.begin(), sorted_ref.end());
    SerialScan(scan_keys, scan_ref);

    auto check = [&](const char *name, RecordFn record,
                     const std::vector<uint32_t> &input,
                     const std::vector<uint32_t> &expected) {
      if (record == nullptr)
        return;
      try {
        const Frames frames = record(input);
        if (!frames.empty() && frames.back().values == expected)
          return;
      } catch (const std::exception &e) {
        std::printf("  %s recording, N=%zu: error: %s\n", name, n, e.what());
      }
      std::printf("  FAILED: %s recording, N=%zu\n", name, n);
      failures++;
    };
    for (const SortAlgorithm &a : sort_algorithms)
      check(a.name, a.record, sort_keys, sorted_ref);
    for (const ScanAlgorithm &a : scan_algorithms)
      check(a.name, a.record, scan_keys, scan_ref);
  }
  return failures;
}

} // namespace

int RunBenchmark() {
  InitializeApp();
  std::printf("GPU: %s\n", state.device.c_str());

  std::printf("self-test on odd sizes... ");
  int failures = RunSelfTest();
  std::printf("%s\n", failures == 0 ? "all passed" : "FAILURES above");

  constexpr int runs = 5;

  for (Operation op : {Operation::Sort, Operation::Scan}) {
    state.operation = op;
    const size_t count = op == Operation::Sort ? sort_algorithms.size()
                                               : scan_algorithms.size();

    // total = wall clock for the whole call (allocation + copies + kernels);
    // up/kernel/down = GPU phases from CUDA events; kernel GB/s (scan only) =
    // the 8 bytes per key a scan must read and write, over the kernel time
    std::printf("\n%-34s %9s %9s %9s | %7s %9s %7s %9s %8s | %7s\n",
                op == Operation::Sort ? "SORT" : "EXCLUSIVE SCAN", "N",
                "total ms", "Mkeys/s", "up ms", "kernel ms", "down ms",
                "kMkeys/s", "kGB/s", "correct");

    for (size_t n_exp = 16; n_exp <= 24; n_exp += 2) {
      state.n_exp = n_exp;

      for (size_t a = 0; a < count; a++) {
        if (op == Operation::Sort)
          state.sort_algorithm = a;
        else
          state.scan_algorithm = a;

        std::vector<double> times, ups, kernels, downs;
        bool all_correct = true;
        bool gpu = true;
        std::string error;

        for (int r = 0; r < runs; r++) {
          GenerateKeys();
          Run();
          times.push_back(state.last_ms);
          ups.push_back(state.upload_ms);
          kernels.push_back(state.kernel_ms);
          downs.push_back(state.download_ms);
          gpu = gpu && state.gpu_phases;
          all_correct = all_correct && state.correct;
          if (!state.error.empty())
            error = state.error;
        }

        // median of each column on its own
        auto median = [](std::vector<double> v) {
          std::sort(v.begin(), v.end());
          return v[v.size() / 2];
        };
        const double total = median(times);
        const size_t n = state.keys.size();
        std::printf("%-34s %9zu %9.3f %9.1f |", SelectedAlgorithmName(), n,
                    total, n / (total * 1e3));
        if (gpu) {
          const double kernel = median(kernels);
          std::printf(" %7.3f %9.3f %7.3f %9.1f", median(ups), kernel,
                      median(downs), n / (kernel * 1e3));
          if (op == Operation::Scan)
            std::printf(" %8.1f", 8.0 * n / (kernel * 1e6));
          else
            std::printf(" %8s", "-");
        } else {
          std::printf(" %7s %9s %7s %9s %8s", "-", "-", "-", "-", "-");
        }
        std::printf(" | %7s\n", all_correct ? "yes" : "NO");
        if (!error.empty())
          std::printf("  error: %s\n", error.c_str());
        if (!all_correct)
          failures++;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}
