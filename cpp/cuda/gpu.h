#pragma once

/**
 * @file Plain C++ interface to the CUDA code in gpu.cu, so that the rest of
 * the project can call GPU algorithms without including any CUDA headers.
 * Only compiled when SCANSORT_CUDA is defined (the CUDA Toolkit was found).
 */

// C++ standard libraries
#include <cstdint>
#include <string>
#include <vector>

/**
 * Selects the first CUDA device and creates its context, so the first timed
 * GPU run doesn't pay the (large) one-time startup cost. Returns false if no
 * usable device was found. Either way, description says what was found.
 */
bool GpuInitialize(std::string &description);

/**
 * GPU baseline: copies the keys to the device, sorts them with thrust::sort
 * (a CUB radix sort for 32-bit keys), and copies them back. The time includes
 * the allocation and both transfers.
 */
void ThrustSort(std::vector<uint32_t> &keys);
