#pragma once
#include "common.hpp"
#include "special_tokens.hpp"
#include "tokenizer.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace ngrc {

enum class SourceFormat {
    Docs,   // plain documents separated by <|end|> or <|eod|>
    Dialog, // System:/User:/Assistant:/Call:/Result: lines, dialogues separated the same way
    Tagged  // already marked up with control tokens, dialogues end with <|eod|>
};

inline SourceFormat parse_source_format(const std::string& name) {
    if (name == "docs") return SourceFormat::Docs;
    if (name == "dialog") return SourceFormat::Dialog;
    if (name == "tagged") return SourceFormat::Tagged;
    throw std::runtime_error("unknown source format: " + name + " (expected docs|dialog|tagged)");
}

// Buffered line reader without a line length limit.
class LineReader {
public:
    explicit LineReader(const std::string& path)
        : path_(path), file_(fopen(path.c_str(), "rb")), buffer_(kBufferBytes)
    {
        if (!file_) throw std::runtime_error("cannot open " + path);
    }

    // Returns the next line including its '\n'; false at end of file.
    bool next(std::string& line) {
        line.clear();
        while (true) {
            if (pos_ == size_) {
                size_ = fread(buffer_.data(), 1, buffer_.size(), file_.get());
                pos_ = 0;
                if (ferror(file_.get())) throw std::runtime_error("read failed: " + path_);
                if (size_ == 0) return !line.empty();
            }
            const char* begin = buffer_.data() + pos_;
            const void* newline = std::memchr(begin, '\n', size_ - pos_);
            const size_t taken = newline
                ? static_cast<size_t>(static_cast<const char*>(newline) - begin) + 1
                : size_ - pos_;
            line.append(begin, taken);
            pos_ += taken;
            if (newline) return true;
        }
    }

    void rewind() {
        if (fseeko(file_.get(), 0, SEEK_SET) != 0) throw std::runtime_error("fseeko failed: " + path_);
        pos_ = size_ = 0;
    }

private:
    static constexpr size_t kBufferBytes = 1 << 20;

    std::string       path_;
    FileGuard         file_;
    std::vector<char> buffer_;
    size_t            pos_  = 0;
    size_t            size_ = 0;
};

// One raw document: lines of a text between two separators.
using RawDocument = std::vector<std::string>;

// Splits a file into documents at the given markers, which may stand anywhere in a line.
// Very long stretches without a marker are cut at line ends.
class DocumentReader {
public:
    DocumentReader(const std::string& path, std::vector<std::string> separators)
        : lines_(path), separators_(std::move(separators)) {}

    bool next(RawDocument& document) {
        document.clear();
        size_t bytes = 0;
        std::string line;
        while (bytes < kMaxDocumentBytes && next_line(line)) {
            const bool separated = split_at_separator(line);
            if (!is_blank(line) || !document.empty()) {
                bytes += line.size();
                document.push_back(line);
            }
            if (separated && !document.empty()) return true;
        }
        return !document.empty();
    }

    void rewind() {
        lines_.rewind();
        carry_.clear();
    }

private:
    static constexpr size_t kMaxDocumentBytes = 256 * 1024;

    LineReader               lines_;
    std::vector<std::string> separators_;
    std::string              carry_; // rest of a line that followed a separator

    static bool is_blank(const std::string& line) {
        return line.find_first_not_of(" \t\r\n") == std::string::npos;
    }

    bool next_line(std::string& line) {
        if (carry_.empty()) return lines_.next(line);
        line.swap(carry_);
        carry_.clear();
        return true;
    }

    // Keeps the part before the first separator and stores the rest for the next document.
    bool split_at_separator(std::string& line) {
        size_t first = std::string::npos, length = 0;
        for (const std::string& separator : separators_) {
            const size_t pos = line.find(separator);
            if (pos < first) {
                first = pos;
                length = separator.size();
            }
        }
        if (first == std::string::npos) return false;
        carry_ = line.substr(first + length);
        if (is_blank(carry_)) carry_.clear();
        line.erase(first);
        return true;
    }
};

// Tagged dialogues use <|end|> between turns, so only <|eod|> separates their documents.
inline std::vector<std::string> document_separators(SourceFormat format) {
    if (format == SourceFormat::Tagged) return {special_text(SpecialToken::EndOfDialog)};
    return {special_text(SpecialToken::EndOfDialog), special_text(SpecialToken::End)};
}

// Turns a raw document into token ids following the dialogue format of the model.
class DocumentEncoder {
public:
    virtual ~DocumentEncoder() = default;
    // Appends the encoded document including its end-of-document token.
    virtual void encode(const RawDocument& document, std::vector<int32_t>& out) const = 0;

protected:
    explicit DocumentEncoder(const BPETokenizer& tokenizer) : tokenizer_(tokenizer) {}

    void control(SpecialToken token, std::vector<int32_t>& out) const {
        out.push_back(tokenizer_.special_id(token));
    }

    void text(const std::string& content, std::vector<int32_t>& out) const {
        const std::vector<int32_t> ids = tokenizer_.encode_ordinary(content);
        out.insert(out.end(), ids.begin(), ids.end());
    }

    const BPETokenizer& tokenizer() const { return tokenizer_; }

    static std::string join(const RawDocument& document) {
        std::string joined;
        for (const std::string& line : document) joined += line;
        return joined;
    }

    static std::string trimmed(const std::string& value) {
        const size_t begin = value.find_first_not_of(" \t\r\n");
        if (begin == std::string::npos) return {};
        return value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1);
    }

private:
    const BPETokenizer& tokenizer_;
};

class PlainDocumentEncoder final : public DocumentEncoder {
public:
    explicit PlainDocumentEncoder(const BPETokenizer& tokenizer) : DocumentEncoder(tokenizer) {}

    void encode(const RawDocument& document, std::vector<int32_t>& out) const override {
        const std::string content = trimmed(strip_special_texts(join(document)));
        if (content.empty()) return;
        text(content, out);
        control(SpecialToken::EndOfDialog, out);
    }
};

class TaggedDocumentEncoder final : public DocumentEncoder {
public:
    explicit TaggedDocumentEncoder(const BPETokenizer& tokenizer) : DocumentEncoder(tokenizer) {}

    void encode(const RawDocument& document, std::vector<int32_t>& out) const override {
        const std::string content = trimmed(join(document));
        if (content.empty()) return;
        const std::vector<int32_t> ids = tokenizer().encode(content);
        out.insert(out.end(), ids.begin(), ids.end());
        control(SpecialToken::EndOfDialog, out);
    }
};

// Converts role-prefixed transcripts. A tool call and its result stay inside one
// assistant turn: <|assistant|> text <|call|>..<|/call|> <|result|>..<|/result|> text <|end|>
class DialogDocumentEncoder final : public DocumentEncoder {
public:
    explicit DialogDocumentEncoder(const BPETokenizer& tokenizer) : DocumentEncoder(tokenizer) {}

    void encode(const RawDocument& document, std::vector<int32_t>& out) const override {
        const std::vector<Message> messages = parse(document);
        // A dialogue without any reply teaches nothing and usually means a broken record.
        bool has_reply = false;
        for (const Message& message : messages) {
            has_reply = has_reply || message.role == Role::Assistant || message.role == Role::Call;
        }
        if (!has_reply) return;

        bool assistant_open = false;
        auto close_assistant = [&] {
            if (assistant_open) control(SpecialToken::End, out);
            assistant_open = false;
        };
        auto open_assistant = [&] {
            if (!assistant_open) control(SpecialToken::Assistant, out);
            assistant_open = true;
        };
        auto wrapped = [&](SpecialToken open, const std::string& content, SpecialToken close) {
            control(open, out);
            text(content, out);
            control(close, out);
        };

        for (const Message& message : messages) {
            const std::string content = trimmed(strip_special_texts(message.content));
            switch (message.role) {
                case Role::System:
                    close_assistant();
                    wrapped(SpecialToken::System, content, SpecialToken::End);
                    break;
                case Role::User:
                    close_assistant();
                    wrapped(SpecialToken::User, content, SpecialToken::End);
                    break;
                case Role::Assistant:
                    open_assistant();
                    text(content, out);
                    break;
                case Role::Call:
                    open_assistant();
                    wrapped(SpecialToken::Call, content, SpecialToken::CallEnd);
                    break;
                case Role::Result:
                    open_assistant();
                    wrapped(SpecialToken::Result, content, SpecialToken::ResultEnd);
                    break;
            }
        }
        close_assistant();
        control(SpecialToken::EndOfDialog, out);
    }

private:
    enum class Role { System, User, Assistant, Call, Result };

    struct Message {
        Role        role;
        std::string content;
    };

    static std::vector<Message> parse(const RawDocument& document) {
        static const std::array<std::pair<const char*, Role>, 5> prefixes = {{
            {"System:", Role::System}, {"User:", Role::User}, {"Assistant:", Role::Assistant},
            {"Call:", Role::Call}, {"Result:", Role::Result}}};

        std::vector<Message> messages;
        for (const std::string& line : document) {
            bool started = false;
            for (const auto& prefix : prefixes) {
                const size_t length = std::strlen(prefix.first);
                if (line.compare(0, length, prefix.first) == 0) {
                    messages.push_back({prefix.second, line.substr(length)});
                    started = true;
                    break;
                }
            }
            if (!started && !messages.empty()) messages.back().content += line;
        }
        return messages;
    }
};

inline std::unique_ptr<DocumentEncoder> make_document_encoder(SourceFormat format, const BPETokenizer& tokenizer) {
    switch (format) {
        case SourceFormat::Docs:   return std::make_unique<PlainDocumentEncoder>(tokenizer);
        case SourceFormat::Dialog: return std::make_unique<DialogDocumentEncoder>(tokenizer);
        case SourceFormat::Tagged: return std::make_unique<TaggedDocumentEncoder>(tokenizer);
    }
    throw std::runtime_error("unsupported source format");
}

} // namespace ngrc
