#include "cpu_algorithms.h"

// C++ standard libraries
#include <algorithm>
#include <numeric>
#include <string>
#include <utility>

// OpenMP
#include <omp.h>

// ---------------------------------------------------------------------------
// Serial baselines
// ---------------------------------------------------------------------------

void StdSort(std::vector<uint32_t> &keys) { std::sort(keys.begin(), keys.end()); }

void SerialScan(const std::vector<uint32_t> &in, std::vector<uint32_t> &out) {
  out.resize(in.size());
  std::exclusive_scan(in.begin(), in.end(), out.begin(), uint32_t(0));
}

// ---------------------------------------------------------------------------
// OpenMP merge sort
// ---------------------------------------------------------------------------

namespace {

// Merges smaller than this are done by one thread; splitting them costs more
// than it saves.
constexpr size_t kParallelMergeMin = size_t(1) << 16;

/**
 * Merge path / co-rank: when sorted arrays a and b are merged (with a's
 * elements first on ties, like std::merge), returns how many of the first
 * `diag` outputs come from a. The rest, diag minus the result, come from b.
 * Found by binary search along the diagonal, in O(log(min(na, nb))) time.
 */
size_t CoRank(size_t diag, const uint32_t *a, size_t na, const uint32_t *b,
              size_t nb) {
  size_t lo = diag > nb ? diag - nb : 0;
  size_t hi = std::min(diag, na);
  while (lo < hi) {
    const size_t i = lo + (hi - lo) / 2; // candidate count taken from a
    const size_t j = diag - i - 1;       // last element taken from b
    if (a[i] <= b[j])
      lo = i + 1; // a[i] comes before b[j], so more of a is taken
    else
      hi = i;
  }
  return lo;
}

/**
 * Merges a and b into out using `threads` threads. The output is cut into
 * equal pieces; CoRank finds where each piece starts in a and b, so every
 * thread runs an independent std::merge over its piece.
 */
void ParallelMerge(const uint32_t *a, size_t na, const uint32_t *b, size_t nb,
                   uint32_t *out, int threads) {
  const size_t n = na + nb;
  if (n < kParallelMergeMin || threads < 2) {
    std::merge(a, a + na, b, b + nb, out);
    return;
  }

#pragma omp parallel for num_threads(threads)
  for (int t = 0; t < threads; t++) {
    const size_t d0 = n * t / threads;
    const size_t d1 = n * (t + 1) / threads;
    const size_t i0 = CoRank(d0, a, na, b, nb);
    const size_t i1 = CoRank(d1, a, na, b, nb);
    std::merge(a + i0, a + i1, b + (d0 - i0), b + (d1 - i1), out + d0);
  }
}

/**
 * The merge sort itself: sorts `runs` contiguous runs in parallel, then merges
 * them pairwise using `threads` threads per merge. If frames is not null, a
 * copy of the array is saved after the run sort and after every merge round.
 */
void MergeSort(std::vector<uint32_t> &keys, int runs, int threads,
               Frames *frames) {
  const size_t n = keys.size();

  // 1) split the array into runs and sort each one
  std::vector<size_t> bounds(runs + 1);
  for (int r = 0; r <= runs; r++)
    bounds[r] = n * r / runs;

#pragma omp parallel for num_threads(threads)
  for (int r = 0; r < runs; r++)
    std::sort(keys.begin() + bounds[r], keys.begin() + bounds[r + 1]);

  if (frames != nullptr)
    frames->push_back({keys, "each thread sorts one of " +
                                 std::to_string(runs) + " runs"});

  // 2) merge pairs of runs until one run is left, ping-ponging between the
  //    array and a buffer
  std::vector<uint32_t> buffer(n);
  uint32_t *src = keys.data();
  uint32_t *dst = buffer.data();

  while (bounds.size() > 2) {
    const size_t count = bounds.size() - 1;
    std::vector<size_t> next = {0};

    for (size_t r = 0; r < count; r += 2) {
      const size_t a0 = bounds[r];
      const size_t a1 = bounds[r + 1];
      const size_t b1 = (r + 1 < count) ? bounds[r + 2] : a1; // odd run out
      ParallelMerge(src + a0, a1 - a0, src + a1, b1 - a1, dst + a0, threads);
      next.push_back(b1);
    }

    bounds = std::move(next);
    std::swap(src, dst);

    if (frames != nullptr) {
      const size_t left = bounds.size() - 1;
      frames->push_back(
          {std::vector<uint32_t>(src, src + n),
           "merge pairs of runs: " + std::to_string(left) +
               (left == 1 ? " run left (sorted)" : " runs left")});
    }
  }

  if (src != keys.data())
    std::copy(src, src + n, keys.data());
}

} // namespace

void OmpMergeSort(std::vector<uint32_t> &keys) {
  const int threads = omp_get_max_threads();
  if (keys.size() < kParallelMergeMin || threads < 2) {
    std::sort(keys.begin(), keys.end());
    return;
  }
  MergeSort(keys, threads, threads, nullptr);
}

Frames RecordMergeSort(const std::vector<uint32_t> &input) {
  // one run per thread, as in the timed version (but at least 2, so there is
  // something to merge)
  const int threads = std::max(omp_get_max_threads(), 2);

  Frames frames;
  frames.push_back({input, "input"});
  std::vector<uint32_t> keys = input;
  MergeSort(keys, threads, threads, &frames);
  return frames;
}

// ---------------------------------------------------------------------------
// OpenMP scan
// ---------------------------------------------------------------------------

void OmpScan(const std::vector<uint32_t> &in, std::vector<uint32_t> &out) {
  const size_t n = in.size();
  out.resize(n);

  const int max_threads = omp_get_max_threads();
  std::vector<uint32_t> offsets(max_threads + 1, 0);

#pragma omp parallel num_threads(max_threads)
  {
    const int t = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    const size_t begin = n * t / nt;
    const size_t end = n * (t + 1) / nt;

    // 1) reduce: sum this thread's chunk
    uint32_t sum = 0;
    for (size_t i = begin; i < end; i++)
      sum += in[i];
    offsets[t + 1] = sum;

#pragma omp barrier

    // 2) scan the per-thread sums (only nt of them) to get each offset
#pragma omp single
    for (int k = 1; k <= nt; k++)
      offsets[k] += offsets[k - 1];
    // (implicit barrier at the end of single)

    // 3) scan: exclusive scan of this chunk, starting from its offset
    uint32_t running = offsets[t];
    for (size_t i = begin; i < end; i++) {
      out[i] = running;
      running += in[i];
    }
  }
}
