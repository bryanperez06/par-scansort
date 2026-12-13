#pragma once

/**
 * @file CPU implementations of sorting and exclusive prefix scan, both serial
 * baselines and OpenMP-parallel versions.
 *
 * All scans are exclusive: out[i] = in[0] + ... + in[i-1], and out[0] = 0.
 * Sums wrap around modulo 2^32, so every implementation gives the same result.
 */

// C++ standard libraries
#include <cstdint>
#include <vector>

#include "../frame.h"

// Serial baselines
void StdSort(std::vector<uint32_t> &keys);
void SerialScan(const std::vector<uint32_t> &in, std::vector<uint32_t> &out);

/**
 * OpenMP merge sort: each thread sorts one contiguous run with std::sort,
 * then the runs are merged pairwise. Every merge is split evenly across all
 * threads using merge-path partitioning, so the last rounds (a few large
 * merges) still use every core.
 */
void OmpMergeSort(std::vector<uint32_t> &keys);

// Step-through recording of OmpMergeSort: the array after the per-thread run
// sort and after every merge round
Frames RecordMergeSort(const std::vector<uint32_t> &input);

/**
 * OpenMP reduce-then-scan: each thread sums its chunk, the per-thread sums are
 * scanned serially (there are only as many as there are threads), and then
 * each thread scans its chunk starting from its offset.
 */
void OmpScan(const std::vector<uint32_t> &in, std::vector<uint32_t> &out);
