#pragma once
#include <array>
#include <cstddef>
#include <string>

namespace ngrc {

// Control tokens of the dialogue format. They occupy the ids right after the BPE merges
// and can never be produced by encoding untrusted text.
enum class SpecialToken : int {
    System = 0,
    User,
    Assistant,
    End,         // end of one turn
    EndOfDialog, // end of a document or dialogue: recurrent state is reset after it
    Call,
    CallEnd,
    Result,
    ResultEnd,
    Count
};

constexpr int kSpecialTokenCount = static_cast<int>(SpecialToken::Count);

inline const std::array<std::string, kSpecialTokenCount>& special_token_texts() {
    static const std::array<std::string, kSpecialTokenCount> texts = {
        "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|eod|>",
        "<|call|>", "<|/call|>", "<|result|>", "<|/result|>"};
    return texts;
}

inline const std::string& special_text(SpecialToken token) {
    return special_token_texts()[static_cast<size_t>(token)];
}

// Removes every control marker from content that must stay ordinary text.
inline std::string strip_special_texts(std::string text) {
    bool removed = true;
    while (removed) { // a removal may splice a new marker together
        removed = false;
        for (const std::string& marker : special_token_texts()) {
            size_t pos = text.find(marker);
            while (pos != std::string::npos) {
                text.erase(pos, marker.size());
                removed = true;
                pos = text.find(marker, pos);
            }
        }
    }
    return text;
}

} // namespace ngrc
