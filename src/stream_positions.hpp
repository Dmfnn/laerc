#pragma once
#include "common.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace ngrc {

// Read positions of the parallel training streams inside [start, end). `consumed` is the
// number of tokens every stream has already read in earlier sessions, so a resumed run
// continues through the data instead of starting over.
inline std::vector<int> stream_positions(
    int start, int end, int streams, uint64_t seed, int64_t consumed)
{
    const int span = std::max(1, end - start);
    RNG rng(seed + 1337);
    std::vector<int> positions(static_cast<size_t>(streams));
    for (int b = 0; b < streams; ++b) {
        const int base = static_cast<int>((static_cast<int64_t>(b) * span) / streams);
        const int jitter = (span > streams * 4) ? rng.below(span / streams) : 0;
        const int64_t offset = (base + jitter) % span;
        positions[static_cast<size_t>(b)] = start + static_cast<int>((offset + consumed) % span);
    }
    return positions;
}

} // namespace ngrc
