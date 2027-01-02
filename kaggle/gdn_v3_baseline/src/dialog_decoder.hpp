#pragma once
#include "common.hpp"
#include "features.hpp"
#include "gdn.hpp"
#include "special_tokens.hpp"
#include "thread_pool.hpp"
#include "tokenizer.hpp"
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace ngrc {

// Recurrent state of one dialogue together with everything needed to sample from it.
// Front ends (console chat, web server) build their reply loops on top of this class.
template <typename ModelT, typename ScratchT>
class DialogDecoder {
public:
    DialogDecoder(const ModelT& model, const BPETokenizer& tokenizer, ThreadPool& pool, uint64_t seed)
        : model_(model), tokenizer_(tokenizer), pool_(pool), rng_(seed)
    {
        state_.init(model_.cfg);
        scratch_.init(model_.cfg);
    }

    void reset() {
        state_.reset();
        history_.clear();
    }

    size_t state_bytes() const { return state_.memory_bytes(); }

    // Encodes untrusted text (never producing control tokens) and counts it for the repetition penalty.
    void append_text(const std::string& text, std::vector<int32_t>& ids) {
        const std::vector<int32_t> encoded = tokenizer_.encode_ordinary(text);
        ids.insert(ids.end(), encoded.begin(), encoded.end());
        history_.insert(history_.end(), encoded.begin(), encoded.end());
    }

    void remember(int32_t token) { history_.push_back(token); }

    void feed(int32_t token) { model_.feed_token_only(token, state_, scratch_, &pool_); }

    // Feeds `last` and samples its continuation, never producing markers only the runtime may write.
    int32_t predict(int32_t last, const SamplingConfig& sampling, bool in_call, bool allow_call) {
        model_.forward_token(last, state_, scratch_, true, &pool_);
        if (tokenizer_.has_specials) {
            forbid(SpecialToken::System);
            forbid(SpecialToken::User);
            forbid(SpecialToken::Assistant);
            forbid(SpecialToken::Result);
            forbid(SpecialToken::ResultEnd);
            forbid(in_call ? SpecialToken::Call : SpecialToken::CallEnd);
            if (!allow_call) forbid(SpecialToken::Call);
        }
        return sample_from_logits(scratch_.logits.data(), model_.cfg.vocab_size, sampling, &history_, &rng_);
    }

    bool is_control(int32_t token, SpecialToken expected) const {
        return tokenizer_.has_specials && token == tokenizer_.special_id(expected);
    }

    void trim_history(const SamplingConfig& sampling) {
        const size_t keep = static_cast<size_t>(std::max(256, sampling.rep_window * 2));
        if (history_.size() > keep) {
            history_.erase(history_.begin(), history_.end() - static_cast<std::ptrdiff_t>(keep));
        }
    }

private:
    const ModelT&        model_;
    const BPETokenizer&  tokenizer_;
    ThreadPool&          pool_;
    GDNState             state_;
    ScratchT             scratch_;
    RNG                  rng_;
    std::vector<int32_t> history_; // ordinary tokens only, for the repetition penalty

    void forbid(SpecialToken token) {
        scratch_.logits[static_cast<size_t>(tokenizer_.special_id(token))] =
            std::numeric_limits<float>::lowest() / 4.0f;
    }
};

} // namespace ngrc
