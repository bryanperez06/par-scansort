#include "gpu.h"

// C++ standard libraries
#include <cstdio>

// CUDA
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>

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
  // instead of inside the first timed sort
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

void ThrustSort(std::vector<uint32_t> &keys) {
  thrust::device_vector<uint32_t> d_keys(keys.begin(), keys.end());
  thrust::sort(d_keys.begin(), d_keys.end());
  thrust::copy(d_keys.begin(), d_keys.end(), keys.begin());
}
