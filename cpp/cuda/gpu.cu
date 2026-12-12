#include "gpu.h"

// C++ standard libraries
#include <cstdio>

// CUDA
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include "cuda_util.h"

namespace {
GpuTiming last_timing;
} // namespace

GpuTiming LastGpuTiming() { return last_timing; }
void SetLastGpuTiming(const GpuTiming &timing) { last_timing = timing; }
void ClearGpuTiming() { last_timing = GpuTiming{}; }

bool GpuInitialize(std::string &description) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) {
    description = std::string("no CUDA device (") + cudaGetErrorString(err) + ")";
    return false;
  }
  if (count == 0) {
    description = "no CUDA device";
    return false;
  }

  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
      cudaSetDevice(0) != cudaSuccess) {
    description = "failed to query CUDA device 0";
    return false;
  }

  // the first CUDA runtime call that needs a context creates it; do that now
  // instead of inside the first timed run
  err = cudaFree(nullptr);
  if (err != cudaSuccess) {
    description = std::string("failed to create CUDA context (") +
                  cudaGetErrorString(err) + ")";
    return false;
  }

  char buffer[256];
  std::snprintf(buffer, sizeof(buffer), "%s (sm_%d%d, %d SMs, %.1f GB)",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  description = buffer;
  return true;
}

void CubRadixSort(std::vector<uint32_t> &keys) {
  const size_t n = keys.size();
  if (n == 0)
    return;

  // allocate everything up front: two key buffers (radix sort ping-pongs
  // between them) and CUB's temporary storage, whose size CUB reports when
  // called with a null pointer
  DeviceBuffer<uint32_t> d_a(n), d_b(n);
  cub::DoubleBuffer<uint32_t> d_keys(d_a.get(), d_b.get());
  size_t temp_bytes = 0;
  Check(cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, d_keys, n),
        "CUB radix sort (size query)");
  DeviceBuffer<unsigned char> d_temp(temp_bytes);

  PhaseTimer timer;
  timer.Mark();
  Check(cudaMemcpy(d_keys.Current(), keys.data(), n * sizeof(uint32_t),
                   cudaMemcpyHostToDevice),
        "copy to device");
  timer.Mark();
  Check(cub::DeviceRadixSort::SortKeys(d_temp.get(), temp_bytes, d_keys, n),
        "CUB radix sort");
  timer.Mark();
  Check(cudaMemcpy(keys.data(), d_keys.Current(), n * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "copy to host");
  timer.Mark();
  timer.Finish();
}
