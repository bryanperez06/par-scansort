/**
 * @file Exclusive prefix scan on the GPU, written from scratch.
 *
 * Both versions are hierarchical, so they handle arrays of any size:
 *   1) every thread block scans its own chunk in shared memory and writes the
 *      chunk's total to a block_sums array,
 *   2) block_sums is scanned by calling the same function recursively,
 *   3) each block's scanned sum is added to every element of its chunk.
 * For 16M elements the recursion is three levels deep.
 *
 * The two versions differ only in the per-block scan (step 1):
 *   - Hillis-Steele: log2(B) steps, each adding the element `offset` positions
 *     back. Few steps, but O(B log B) additions per block (not work-efficient).
 *   - Blelloch: an up-sweep (reduce) tree, then a down-sweep that pushes
 *     partial sums back down. O(B) additions; each thread handles 2 elements,
 *     and the shared-memory indices are padded to avoid bank conflicts.
 */

#include "gpu.h"

// CUDA
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include "cuda_util.h"

namespace {

// threads per block for both scan kernels
constexpr int kThreads = 512;

// elements each block scans
constexpr int kHillisSteeleElems = kThreads;     // one per thread
constexpr int kBlellochElems = 2 * kThreads;     // two per thread

// Shared memory has 32 banks. Padding an index by one slot every 32 entries
// keeps the strided accesses of the Blelloch tree from hitting the same bank.
__host__ __device__ constexpr int ConflictFree(int i) { return i + (i >> 5); }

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
  __shared__ uint32_t temp[2][kHillisSteeleElems];

  const int tid = threadIdx.x;
  const size_t gi = blockIdx.x * size_t(kHillisSteeleElems) + tid;

  const uint32_t x = gi < n ? in[gi] : 0;
  temp[0][tid] = x;
  __syncthreads();

  int pin = 0;
  for (int offset = 1; offset < kHillisSteeleElems; offset <<= 1) {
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
  if (block_sums != nullptr && tid == kHillisSteeleElems - 1)
    block_sums[blockIdx.x] = inclusive;
}

/**
 * Blelloch (work-efficient) scan of one chunk of 2 * kThreads elements, as in
 * GPU Gems 3, chapter 39. in and out may be the same array.
 */
__global__ void BlellochBlockScan(const uint32_t *in, uint32_t *out,
                                  uint32_t *block_sums, size_t n) {
  __shared__ uint32_t temp[ConflictFree(kBlellochElems - 1) + 1];

  const int tid = threadIdx.x;
  const size_t base = blockIdx.x * size_t(kBlellochElems);
  const int ai = tid;
  const int bi = tid + kThreads;

  temp[ConflictFree(ai)] = base + ai < n ? in[base + ai] : 0;
  temp[ConflictFree(bi)] = base + bi < n ? in[base + bi] : 0;

  // up-sweep: build a reduction tree in place
  int offset = 1;
  for (int d = kBlellochElems >> 1; d > 0; d >>= 1) {
    __syncthreads();
    if (tid < d) {
      const int a = offset * (2 * tid + 1) - 1;
      const int b = offset * (2 * tid + 2) - 1;
      temp[ConflictFree(b)] += temp[ConflictFree(a)];
    }
    offset <<= 1;
  }

  // the root holds the chunk's total; save it and clear it
  __syncthreads();
  if (tid == 0) {
    const int last = ConflictFree(kBlellochElems - 1);
    if (block_sums != nullptr)
      block_sums[blockIdx.x] = temp[last];
    temp[last] = 0;
  }

  // down-sweep: each node passes its value to its left child and
  // (its value + the left child's old value) to its right child
  for (int d = 1; d < kBlellochElems; d <<= 1) {
    offset >>= 1;
    __syncthreads();
    if (tid < d) {
      const int a = offset * (2 * tid + 1) - 1;
      const int b = offset * (2 * tid + 2) - 1;
      const uint32_t t = temp[ConflictFree(a)];
      temp[ConflictFree(a)] = temp[ConflictFree(b)];
      temp[ConflictFree(b)] += t;
    }
  }
  __syncthreads();

  if (base + ai < n)
    out[base + ai] = temp[ConflictFree(ai)];
  if (base + bi < n)
    out[base + bi] = temp[ConflictFree(bi)];
}

// Adds each chunk's scanned block sum to every element of the chunk
__global__ void AddBlockOffsets(uint32_t *data, const uint32_t *offsets,
                                size_t n, int elems_per_block) {
  const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i < n)
    data[i] += offsets[i / elems_per_block];
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------

enum class Variant { HillisSteele, Blelloch };

int ElemsPerBlock(Variant variant) {
  return variant == Variant::HillisSteele ? kHillisSteeleElems : kBlellochElems;
}

/**
 * Number of block-sum entries needed by every level of the recursion, so they
 * can be allocated once, outside the timed region. (Allocating inside would
 * charge cudaMalloc to the kernels.)
 */
size_t ScratchSize(size_t n, Variant variant) {
  const size_t per_block = ElemsPerBlock(variant);
  size_t total = 0;
  size_t blocks = (n + per_block - 1) / per_block;
  while (blocks > 1) {
    total += blocks;
    blocks = (blocks + per_block - 1) / per_block;
  }
  return total;
}

/**
 * Scans n elements already on the device, in place. scratch must hold
 * ScratchSize(n, variant) elements; each recursion level uses the front of it
 * for its block sums and passes the rest down.
 */
void ScanDevice(uint32_t *d_data, size_t n, Variant variant, uint32_t *scratch) {
  const int per_block = ElemsPerBlock(variant);
  const size_t blocks = (n + per_block - 1) / per_block;

  // one block's worth of data: scan it and stop
  if (blocks == 1) {
    if (variant == Variant::HillisSteele)
      HillisSteeleBlockScan<<<1, kThreads>>>(d_data, d_data, nullptr, n);
    else
      BlellochBlockScan<<<1, kThreads>>>(d_data, d_data, nullptr, n);
    Check(cudaGetLastError(), "scan kernel launch");
    return;
  }

  // 1) scan each chunk, saving its total
  uint32_t *block_sums = scratch;
  if (variant == Variant::HillisSteele)
    HillisSteeleBlockScan<<<static_cast<unsigned>(blocks), kThreads>>>(
        d_data, d_data, block_sums, n);
  else
    BlellochBlockScan<<<static_cast<unsigned>(blocks), kThreads>>>(
        d_data, d_data, block_sums, n);
  Check(cudaGetLastError(), "scan kernel launch");

  // 2) scan the chunk totals (recursively, since there may be many)
  ScanDevice(block_sums, blocks, variant, scratch + blocks);

  // 3) add each chunk's offset to its elements
  constexpr int add_threads = 256;
  const unsigned add_blocks =
      static_cast<unsigned>((n + add_threads - 1) / add_threads);
  AddBlockOffsets<<<add_blocks, add_threads>>>(d_data, block_sums, n,
                                               per_block);
  Check(cudaGetLastError(), "add offsets kernel launch");
}

// Copies the input to the GPU, scans it, and copies the result back, timing
// each phase
void GpuScan(const std::vector<uint32_t> &in, std::vector<uint32_t> &out,
             Variant variant) {
  const size_t n = in.size();
  out.resize(n);
  if (n == 0)
    return;

  DeviceBuffer<uint32_t> d_data(n);
  DeviceBuffer<uint32_t> d_scratch(ScratchSize(n, variant));

  PhaseTimer timer;
  timer.Mark();
  Check(cudaMemcpy(d_data.get(), in.data(), n * sizeof(uint32_t),
                   cudaMemcpyHostToDevice),
        "copy to device");
  timer.Mark();
  ScanDevice(d_data.get(), n, variant, d_scratch.get());
  timer.Mark();
  Check(cudaMemcpy(out.data(), d_data.get(), n * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "copy to host");
  timer.Mark();
  timer.Finish();
}

} // namespace

void GpuHillisSteeleScan(const std::vector<uint32_t> &in,
                         std::vector<uint32_t> &out) {
  GpuScan(in, out, Variant::HillisSteele);
}

void GpuBlellochScan(const std::vector<uint32_t> &in,
                     std::vector<uint32_t> &out) {
  GpuScan(in, out, Variant::Blelloch);
}

void CubScan(const std::vector<uint32_t> &in, std::vector<uint32_t> &out) {
  const size_t n = in.size();
  out.resize(n);
  if (n == 0)
    return;

  // separate input and output buffers, plus CUB's temporary storage, all
  // allocated before timing
  DeviceBuffer<uint32_t> d_in(n), d_out(n);
  size_t temp_bytes = 0;
  Check(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, d_in.get(),
                                      d_out.get(), n),
        "CUB scan (size query)");
  DeviceBuffer<unsigned char> d_temp(temp_bytes);

  PhaseTimer timer;
  timer.Mark();
  Check(cudaMemcpy(d_in.get(), in.data(), n * sizeof(uint32_t),
                   cudaMemcpyHostToDevice),
        "copy to device");
  timer.Mark();
  Check(cub::DeviceScan::ExclusiveSum(d_temp.get(), temp_bytes, d_in.get(),
                                      d_out.get(), n),
        "CUB scan");
  timer.Mark();
  Check(cudaMemcpy(out.data(), d_out.get(), n * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "copy to host");
  timer.Mark();
  timer.Finish();
}
