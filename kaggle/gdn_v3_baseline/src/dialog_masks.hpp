#pragma once
#include "tokenizer.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace ngrc {

// Per-token training annotations derived from the control tokens.
struct DialogMasks {
    std::vector<uint8_t> reset; // 1: recurrent state is zeroed before this token
    std::vector<uint8_t> loss;  // 1: predicting the next token is trained (SFT only)
    int64_t reset_count = 0;
    int64_t loss_count  = 0;
};

class DialogMaskBuilder {
public:
    explicit DialogMaskBuilder(const BPETokenizer& tokenizer) : tokenizer_(tokenizer) {}

    // In SFT mode only text the model itself has to produce is trained: assistant replies,
    // tool calls and turn terminators. System, user and tool result content is context.
    DialogMasks build(const std::vector<int32_t>& ids, bool assistant_loss_only) const {
        DialogMasks masks;
        if (!tokenizer_.has_specials) {
            if (assistant_loss_only) throw std::runtime_error("--sft-mask needs a tokenizer with control tokens");
            return masks;
        }
        masks.reset.assign(ids.size(), 0);
        if (assistant_loss_only) masks.loss.assign(ids.size(), 0);

        const int32_t assistant  = tokenizer_.special_id(SpecialToken::Assistant);
        const int32_t end        = tokenizer_.special_id(SpecialToken::End);
        const int32_t eod        = tokenizer_.special_id(SpecialToken::EndOfDialog);
        const int32_t call_end   = tokenizer_.special_id(SpecialToken::CallEnd);
        const int32_t result_end = tokenizer_.special_id(SpecialToken::ResultEnd);
        const int32_t user       = tokenizer_.special_id(SpecialToken::User);
        const int32_t system     = tokenizer_.special_id(SpecialToken::System);
        const int32_t result     = tokenizer_.special_id(SpecialToken::Result);

        bool generating = false;
        bool reset_pending = false;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t id = ids[i];
            // Line breaks between documents belong to the finished one, so that every
            // document starts from a clean state with its first meaningful token.
            if (reset_pending && !is_line_break(id)) {
                masks.reset[i] = 1;
                ++masks.reset_count;
                reset_pending = false;
            }
            if (id == eod) reset_pending = true;

            if (!assistant_loss_only) continue;
            if (id == assistant || id == result_end) generating = true;
            else if (id == end || id == eod || id == call_end || id == user ||
                     id == system || id == result) generating = false;
            if (generating) {
                masks.loss[i] = 1;
                ++masks.loss_count;
            }
        }
        return masks;
    }

private:
    const BPETokenizer& tokenizer_;

    bool is_line_break(int32_t id) const {
        if (tokenizer_.is_special(id)) return false;
        const std::string text = tokenizer_.decode(id);
        return !text.empty() && std::all_of(text.begin(), text.end(),
                                            [](char c) { return c == '\n' || c == '\r'; });
    }
};

} // namespace ngrc
