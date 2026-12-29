#pragma once
#include <cstdint>
#include <vector>

namespace ngrc {

// Copies the next window of a training stream out of the corpus held in host memory.
// The corpus itself never has to fit into GPU memory.
class BatchAssembler {
public:
    BatchAssembler(const std::vector<int32_t>& ids, const std::vector<uint8_t>* reset_flags,
                   const std::vector<uint8_t>* loss_mask)
        : ids_(ids),
          reset_(reset_flags && reset_flags->size() == ids.size() ? reset_flags : nullptr),
          loss_(loss_mask && loss_mask->size() == ids.size() ? loss_mask : nullptr) {}

    // Reads `length` tokens of [start, end) from `cursor`, wrapping around with a state reset.
    // Returns the number of targets that take part in the loss.
    int fill(int start, int end, int& cursor, int length, int32_t* inputs, int32_t* targets,
             uint8_t* resets, uint8_t* active) const
    {
        int active_count = 0;
        for (int t = 0; t < length; ++t) {
            bool wrapped = false;
            if (cursor >= end) {
                cursor = start;
                wrapped = true;
            }
            const size_t pos = static_cast<size_t>(cursor);
            inputs[t]  = ids_[pos];
            targets[t] = ids_[pos + 1];
            resets[t]  = static_cast<uint8_t>(wrapped || (reset_ && (*reset_)[pos]));
            active[t]  = static_cast<uint8_t>(!loss_ || (*loss_)[pos]);
            active_count += active[t];
            ++cursor;
        }
        return active_count;
    }

private:
    const std::vector<int32_t>& ids_;
    const std::vector<uint8_t>* reset_;
    const std::vector<uint8_t>* loss_;
};

} // namespace ngrc
