#pragma once

/**
 * @file Helpers shared by the CUDA source files: error checking, an owning
 * device buffer, and a CUDA-event timer that splits a GPU call into its
 * upload, compute, and download phases. Only included from .cu files.
 */

// C++ standard libraries
#include <cstddef>
#include <stdexcept>
#include <string>

// CUDA
#include <cuda_runtime.h>

#include "gpu.h"

// Throws std::runtime_error if a CUDA call failed
inline void Check(cudaError_t err, const char *what) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

/**
 * Owns a device array of n elements of type T, freed automatically (also when
 * an exception is thrown).
 */
template <typename T> class DeviceBuffer {
public:
  explicit DeviceBuffer(size_t n) {
    if (n > 0)
      Check(cudaMalloc(&ptr_, n * sizeof(T)), "cudaMalloc");
  }
  ~DeviceBuffer() { cudaFree(ptr_); }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  T *get() const { return ptr_; }

private:
  T *ptr_ = nullptr;
};

/**
 * Times the three phases of a GPU call with CUDA events, which measure time
 * on the GPU itself (CPU timers can't see when asynchronous work finishes).
 * Call Mark() at the start, after the upload, after the compute, and after
 * the download; Finish() waits for the GPU and stores the result so the app
 * can read it with LastGpuTiming().
 *
 * Allocations happen before the first mark, so they count toward the total
 * wall-clock time but not toward any phase.
 */
class PhaseTimer {
public:
  PhaseTimer() {
    for (cudaEvent_t &e : events_)
      Check(cudaEventCreate(&e), "cudaEventCreate");
  }
  ~PhaseTimer() {
    for (cudaEvent_t e : events_)
      cudaEventDestroy(e);
  }
  PhaseTimer(const PhaseTimer &) = delete;
  PhaseTimer &operator=(const PhaseTimer &) = delete;

  void Mark() {
    if (marks_ < 4)
      Check(cudaEventRecord(events_[marks_++]), "cudaEventRecord");
  }

  void Finish() {
    if (marks_ != 4)
      throw std::logic_error("PhaseTimer: expected 4 marks");
    Check(cudaEventSynchronize(events_[3]), "cudaEventSynchronize");

    GpuTiming timing;
    Check(cudaEventElapsedTime(&timing.upload_ms, events_[0], events_[1]),
          "cudaEventElapsedTime");
    Check(cudaEventElapsedTime(&timing.compute_ms, events_[1], events_[2]),
          "cudaEventElapsedTime");
    Check(cudaEventElapsedTime(&timing.download_ms, events_[2], events_[3]),
          "cudaEventElapsedTime");
    timing.valid = true;
    SetLastGpuTiming(timing);
  }

private:
  cudaEvent_t events_[4] = {};
  int marks_ = 0;
};
