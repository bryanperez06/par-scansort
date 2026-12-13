/**
 * @file Bitonic sort on the GPU.
 *
 * Bitonic sort is a sorting network: a fixed sequence of compare-and-swap
 * steps that doesn't depend on the data, which makes it a natural fit for the
 * GPU (no branches that diverge on the data, perfectly regular memory access).
 * For n = 2^m keys it runs m(m+1)/2 steps:
 *
 *   for k = 2, 4, ..., n          (size of the bitonic sequences being merged)
 *     for j = k/2, k/4, ..., 1    (distance between compared elements)
 *       every i is compared with i XOR j; the pair is put in ascending order
 *       if bit k of i is 0, and in descending order otherwise
 *
 * After the inner loop for a given k, the array is made of sorted runs of
 * length k that alternate between ascending and descending, which is exactly
 * what the next k needs. Each step is one kernel launch here, which also lets
 * the recorder download the array after every step.
 *
 * It does O(n log^2 n) work, more than radix or merge sort, but every step is
 * fully parallel. This version keeps everything in global memory; a faster one
 * would do the small-j steps of each k inside shared memory.
 */

#include "gpu.h"

// C++ standard libraries
#include <stdexcept>
#include <string>

// CUDA
#include <cuda_runtime.h>

#include "cuda_util.h"

namespace {

constexpr int kThreads = 256;

// One compare-and-swap step over the whole array (n must be a power of two)
__global__ void BitonicStep(uint32_t *data, size_t n, size_t k, size_t j) {
  const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i >= n)
    return;

  const size_t partner = i ^ j;
  if (partner > i) { // each pair is handled once, by its lower index
    const bool ascending = (i & k) == 0;
    const uint32_t a = data[i];
    const uint32_t b = data[partner];
    if ((a > b) == ascending) {
      data[i] = b;
      data[partner] = a;
    }
  }
}

size_t NextPowerOfTwo(size_t n) {
  size_t p = 1;
  while (p < n)
    p <<= 1;
  return p;
}

// Runs every step of the network on n (a power of two) keys on the device,
// calling after_step(k, j) after each launch
template <typename AfterStep>
void BitonicDevice(uint32_t *d_data, size_t n, AfterStep after_step) {
  const unsigned blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
  for (size_t k = 2; k <= n; k <<= 1) {
    for (size_t j = k >> 1; j > 0; j >>= 1) {
      BitonicStep<<<blocks, kThreads>>>(d_data, n, k, j);
      Check(cudaGetLastError(), "bitonic step launch");
      after_step(k, j);
    }
  }
}

} // namespace

void BitonicSort(std::vector<uint32_t> &keys) {
  const size_t n = keys.size();
  if (n < 2)
    return;

  // the network needs a power of two; pad with the largest key, which sorts
  // to the end and is dropped when copying back
  const size_t padded = NextPowerOfTwo(n);
  DeviceBuffer<uint32_t> d_data(padded);
  if (padded > n)
    Check(cudaMemset(d_data.get() + n, 0xFF, (padded - n) * sizeof(uint32_t)),
          "pad with UINT32_MAX");

  PhaseTimer timer;
  timer.Mark();
  Check(cudaMemcpy(d_data.get(), keys.data(), n * sizeof(uint32_t),
                   cudaMemcpyHostToDevice),
        "copy to device");
  timer.Mark();
  BitonicDevice(d_data.get(), padded, [](size_t, size_t) {});
  timer.Mark();
  Check(cudaMemcpy(keys.data(), d_data.get(), n * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "copy to host");
  timer.Mark();
  timer.Finish();
}

Frames RecordBitonicSort(const std::vector<uint32_t> &input) {
  const size_t n = input.size();
  if (n == 0 || NextPowerOfTwo(n) != n)
    throw std::invalid_argument("bitonic recording needs a power-of-two size");

  Frames frames;
  frames.push_back({input, "input"});

  DeviceBuffer<uint32_t> d_data(n);
  Check(cudaMemcpy(d_data.get(), input.data(), n * sizeof(uint32_t),
                   cudaMemcpyHostToDevice),
        "copy to device");

  BitonicDevice(d_data.get(), n, [&](size_t k, size_t j) {
    Frame frame;
    frame.values.resize(n);
    Check(cudaMemcpy(frame.values.data(), d_data.get(), n * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost),
          "copy step to host");
    frame.label = "merging runs of " + std::to_string(k / 2) +
                  " into runs of " + std::to_string(k) +
                  ": compare keys " + std::to_string(j) + " apart";
    if (j == 1)
      frame.label += k == n ? " (sorted)"
                            : " (now alternating up/down runs of " +
                                  std::to_string(k) + ")";
    frames.push_back(std::move(frame));
  });

  return frames;
}
