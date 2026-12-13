#pragma once

/**
 * @file A recorded snapshot of an array partway through an algorithm, used by
 * the step-through player. Plain C++ so both the CPU and CUDA code can
 * produce frames.
 */

// C++ standard libraries
#include <cstdint>
#include <string>
#include <vector>

struct Frame {
  std::vector<uint32_t> values; ///< the whole array at this step
  std::string label;            ///< what the algorithm just did
};

using Frames = std::vector<Frame>;

/**
 * Records an algorithm step by step: given the input array, returns the
 * array after every step, starting with the input itself. The last frame is
 * the final result (the sorted array, or the exclusive scan).
 */
using RecordFn = Frames (*)(const std::vector<uint32_t> &input);
