/**
 * @file Exclusive prefix scan on the GPU (Hillis-Steele), written from scratch.
 *
 * The scan is hierarchical, so it handles arrays of any size:
 *   1) every thread block scans its own chunk in shared memory and writes the
 *      chunk's total to a block_sums array,
 *   2) block_sums is scanned by calling the same function recursively,
 *   3) each block's scanned sum is added to every element of its chunk.
 * For 16M elements the recursion is three levels deep.
 *
 * The per-block scan (step 1) is Hillis-Steele: log2(B) steps, each adding the
 * element `offset` positions back. Few steps, but O(B log B) additions per
 * block (not work-efficient).
 */

#include "gpu.h"

// C++ standard libraries
#include <stdexcept>
#include <string>
#include <utility>

// CUDA
#include <cuda_runtime.h>

#include "cuda_util.h"

namespace {

// threads per block, and elements each block scans (one per thread)
constexpr int kThreads = 512;

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

/**
 * Hillis-Steele scan of one chunk of kThreads elements. Uses two shared
 * buffers so each step reads the previous step's values while writing new
 * ones. in and out may be the same array.
 */
__global__ void HillisSteeleBlockScan(const uint32_t *in, uint32_t *out,
                                      uint32_t *block_sums, size_t n) {
  __shared__ uint32_t temp[2][kThreads];

  const int tid = threadIdx.x;
  const size_t gi = blockIdx.x * size_t(kThreads) + tid;

  const uint32_t x = gi < n ? in[gi] : 0;
  temp[0][tid] = x;
  __syncthreads();

  int pin = 0;
  for (int offset = 1; offset < kThreads; offset <<= 1) {
    const int pout = 1 - pin;
    uint32_t v = temp[pin][tid];
    if (tid >= offset)
      v += temp[pin][tid - offset];
    temp[pout][tid] = v;
    __syncthreads();
    pin = pout;
  }

  // the buffer now holds an inclusive scan; subtract x for exclusive
  const uint32_t inclusive = temp[pin][tid];
  if (gi < n)
    out[gi] = inclusive - x;
  if (block_sums != nullptr && tid == kThreads - 1)
    block_sums[blockIdx.x] = inclusive;
}

// Adds each chunk's scanned block sum to every element of the chunk
__global__ void AddBlockOffsets(uint32_t *data, const uint32_t *offsets,
                                size_t n) {
  const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i < n)
    data[i] += offsets[i / kThreads];
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

/**
 * Number of block-sum entries needed by every level of the recursion, so they
 * can be allocated once, outside the timed region. (Allocating inside would
 * charge cudaMalloc to the kernels.)
 */
size_t ScratchSize(size_t n) {
  size_t total = 0;
  size_t blocks = (n + kThreads - 1) / kThreads;
  while (blocks > 1) {
    total += blocks;
    blocks = (blocks + kThreads - 1) / kThreads;
  }
  return total;
}

/**
 * Scans n elements already on the device, in place. scratch must hold
 * ScratchSize(n) elements; each recursion level uses the front of it for its
 * block sums and passes the rest down.
 */
void ScanDevice(uint32_t *d_data, size_t n, uint32_t *scratch) {
  const size_t blocks = (n + kThreads - 1) / kThreads;

  // one block's worth of data: scan it and stop
  if (blocks == 1) {
    HillisSteeleBlockScan<<<1, kThreads>>>(d_data, d_data, nullptr, n);
    Check(cudaGetLastError(), "scan kernel launch");
    return;
  }

  // 1) scan each chunk, saving its total
  uint32_t *block_sums = scratch;
  HillisSteeleBlockScan<<<static_cast<unsigned>(blocks), kThreads>>>(
      d_data, d_data, block_sums, n);
  Check(cudaGetLastError(), "scan kernel launch");

  // 2) scan the chunk totals (recursively, since there may be many)
  ScanDevice(block_sums, blocks, scratch + blocks);

  // 3) add each chunk's offset to its elements
  constexpr int add_threads = 256;
  const unsigned add_blocks =
      static_cast<unsigned>((n + add_threads - 1) / add_threads);
  AddBlockOffsets<<<add_blocks, add_threads>>>(d_data, block_sums, n);
  Check(cudaGetLastError(), "add offsets kernel launch");
}

} // namespace

// Copies the input to the GPU, scans it, and copies the result back, timing
// each phase
void GpuHillisSteeleScan(const std::vector<uint32_t> &in,
                         std::vector<uint32_t> &out) {
  const size_t n = in.size();
  out.resize(n);
  if (n == 0)
    return;

  DeviceBuffer<uint32_t> d_data(n);
  DeviceBuffer<uint32_t> d_scratch(ScratchSize(n));

  PhaseTimer timer;
  timer.Mark();
  Check(cudaMemcpy(d_data.get(), in.data(), n * sizeof(uint32_t),
                   cudaMemcpyHostToDevice),
        "copy to device");
  timer.Mark();
  ScanDevice(d_data.get(), n, d_scratch.get());
  timer.Mark();
  Check(cudaMemcpy(out.data(), d_data.get(), n * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "copy to host");
  timer.Mark();
  timer.Finish();
}

// ---------------------------------------------------------------------------
// Step-through recording
//
// This runs the same algorithm over the whole (small) array in global memory,
// one kernel launch per step, so the array can be downloaded after each step.
// It is for visualization, not speed.
// ---------------------------------------------------------------------------

namespace {

constexpr int kStepThreads = 256;

unsigned StepBlocks(size_t count) {
  return static_cast<unsigned>((count + kStepThreads - 1) / kStepThreads);
}

// One Hillis-Steele step: every element adds the element `offset` back
__global__ void HillisSteeleStep(const uint32_t *in, uint32_t *out, size_t n,
                                 size_t offset) {
  const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i < n)
    out[i] = in[i] + (i >= offset ? in[i - offset] : 0);
}

// Inclusive -> exclusive: shift right by one and insert 0
__global__ void ShiftRight(const uint32_t *in, uint32_t *out, size_t n) {
  const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i < n)
    out[i] = i > 0 ? in[i - 1] : 0;
}

std::vector<uint32_t> Download(const uint32_t *d_data, size_t n) {
  std::vector<uint32_t> values(n);
  Check(cudaMemcpy(values.data(), d_data, n * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "copy step to host");
  return values;
}

void RequirePowerOfTwo(size_t n) {
  if (n == 0 || (n & (n - 1)) != 0)
    throw std::invalid_argument("scan recording needs a power-of-two size");
}

} // namespace

Frames RecordHillisSteeleScan(const std::vector<uint32_t> &input) {
  const size_t n = input.size();
  RequirePowerOfTwo(n);

  Frames frames;
  frames.push_back({input, "input"});

  DeviceBuffer<uint32_t> d_a(n), d_b(n);
  Check(cudaMemcpy(d_a.get(), input.data(), n * sizeof(uint32_t),
                   cudaMemcpyHostToDevice),
        "copy to device");

  uint32_t *src = d_a.get();
  uint32_t *dst = d_b.get();
  for (size_t offset = 1; offset < n; offset <<= 1) {
    HillisSteeleStep<<<StepBlocks(n), kStepThreads>>>(src, dst, n, offset);
    Check(cudaGetLastError(), "Hillis-Steele step launch");
    std::swap(src, dst);
    frames.push_back({Download(src, n),
                      "every key adds the key " + std::to_string(offset) +
                          " back: each holds the sum of the last " +
                          std::to_string(2 * offset) + " inputs"});
  }

  ShiftRight<<<StepBlocks(n), kStepThreads>>>(src, dst, n);
  Check(cudaGetLastError(), "shift launch");
  frames.push_back({Download(dst, n),
                    "inclusive scan done; shift right by one for the "
                    "exclusive scan"});
  return frames;
}
