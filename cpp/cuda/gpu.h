#pragma once

/**
 * @file Plain C++ interface to the CUDA code in gpu.cu and scan.cu, so that
 * the rest of the project can call GPU algorithms without including any CUDA
 * headers. Only compiled when SCANSORT_CUDA is defined (the CUDA Toolkit was
 * found).
 */

// C++ standard libraries
#include <cstdint>
#include <string>
#include <vector>

#include "../frame.h"

/**
 * Selects the first CUDA device and creates its context, so the first timed
 * GPU run doesn't pay the (large) one-time startup cost. Returns false if no
 * usable device was found. Either way, description says what was found.
 */
bool GpuInitialize(std::string &description);

/**
 * How long each phase of the most recent GPU call took, measured on the GPU
 * with CUDA events. Device allocations are not part of any phase.
 */
struct GpuTiming {
  float upload_ms = 0.0f;   ///< host -> device copy
  float compute_ms = 0.0f;  ///< kernels only
  float download_ms = 0.0f; ///< device -> host copy
  bool valid = false;       ///< false until a GPU algorithm has run
};

// Timing of the most recent GPU algorithm call
GpuTiming LastGpuTiming();
void SetLastGpuTiming(const GpuTiming &timing);
void ClearGpuTiming();

/**
 * GPU sorting baseline: CUB's device radix sort (the library Thrust uses for
 * sorting integers), with its temporary storage allocated before timing.
 */
void CubRadixSort(std::vector<uint32_t> &keys);

// Bitonic sorting network, one kernel launch per step (bitonic.cu). Any size;
// pads to a power of two internally.
void BitonicSort(std::vector<uint32_t> &keys);

// Step-through recordings for the player: each runs the algorithm on the GPU
// and downloads the array after every step. Power-of-two sizes only.
Frames RecordBitonicSort(const std::vector<uint32_t> &input);
Frames RecordHillisSteeleScan(const std::vector<uint32_t> &input);
Frames RecordBlellochScan(const std::vector<uint32_t> &input);

// Exclusive prefix scans (scan.cu): Hillis-Steele and Blelloch written from
// scratch, and CUB's device scan as the baseline
void GpuHillisSteeleScan(const std::vector<uint32_t> &in,
                         std::vector<uint32_t> &out);
void GpuBlellochScan(const std::vector<uint32_t> &in,
                     std::vector<uint32_t> &out);
void CubScan(const std::vector<uint32_t> &in, std::vector<uint32_t> &out);
