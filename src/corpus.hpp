#pragma once
#include "bpe_sampler.hpp"
#include "common.hpp"
#include "thread_pool.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ngrc {

// TOK1 stores 32 bit ids; TOK2 stores 16 bit ids and halves the size of large corpora.
enum class TokenWidth : int { Wide = 4, Compact = 2 };

inline bool token_width_of(const char magic[4], TokenWidth& width) {
    if (memcmp(magic, "TOK1", 4) == 0) width = TokenWidth::Wide;
    else if (memcmp(magic, "TOK2", 4) == 0) width = TokenWidth::Compact;
    else return false;
    return true;
}

struct TokenCorpusHeader {
    TokenWidth width = TokenWidth::Wide;
    int32_t vocab_size = 0;
    int64_t num_tokens = 0;
};

inline bool is_tokenized_file(const std::string& path) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) return false;
    char magic[4] = {};
    if (fread(magic, 1, 4, guard.get()) != 4) return false;
    TokenWidth width;
    return token_width_of(magic, width);
}

inline TokenCorpusHeader inspect_token_corpus(const std::string& path) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);
    char magic[4] = {};
    read_exact(guard.get(), magic, 4);
    TokenCorpusHeader hdr;
    if (!token_width_of(magic, hdr.width)) throw std::runtime_error("not a token corpus");
    hdr.vocab_size = read_i32(guard.get());
    hdr.num_tokens = read_i64(guard.get());
    return hdr;
}

// Reads a batch of newline-aligned text chunks (each up to chunk_bytes) from an open stream.
inline std::vector<std::string> read_chunk_batch(
    FILE* f, std::string& carry, int max_chunks, size_t chunk_bytes)
{
    std::vector<std::string> chunks;
    chunks.reserve(static_cast<size_t>(max_chunks));
    std::string raw(chunk_bytes, '\0');

    for (int idx = 0; idx < max_chunks; ++idx) {
        size_t got = fread(&raw[0], 1, chunk_bytes, f);
        if (got == 0) {
            if (!carry.empty()) {
                chunks.push_back(std::move(carry));
                carry.clear();
            }
            break;
        }
        carry.append(raw.data(), got);

        if (got < chunk_bytes) {
            // Reached EOF: emit everything remaining.
            chunks.push_back(std::move(carry));
            carry.clear();
            break;
        }

        // Split at the last newline so words/lines are not torn across chunks.
        size_t nl = carry.rfind('\n');
        if (nl != std::string::npos && nl + 1 < carry.size()) {
            chunks.push_back(carry.substr(0, nl + 1));
            carry.erase(0, nl + 1);
        } else {
            chunks.push_back(std::move(carry));
            carry.clear();
        }
    }
    return chunks;
}

// Trains BPE on a script-balanced sample drawn from the whole file.
inline BPETokenizer train_tokenizer_from_file(
    const std::string& path, int target_vocab, const BpeSampleOptions& options)
{
    BpeSample sample = BpeSampleBuilder(options).build(path);
    printf("[bpe] corpus Cyrillic share %.1f%% | sample: %.2f MB Cyrillic + %.2f MB other\n",
           100.0 * sample.file_cyrillic_share,
           static_cast<double>(sample.cyrillic_bytes) / (1024.0 * 1024.0),
           static_cast<double>(sample.other_bytes) / (1024.0 * 1024.0));
    BPETokenizer tok;
    const std::string text = strip_special_texts(std::move(sample.text));
    tok.train(text, std::max(257 + kSpecialTokenCount, target_vocab), static_cast<int>(text.size()));
    return tok;
}

// Streaming writer of the TOK1 and TOK2 formats. The file appears under its final name only after
// finish() has patched the token count, so an interrupted run never leaves a torn corpus.
class Tok1Writer {
public:
    Tok1Writer(const std::string& path, const BPETokenizer& tok, TokenWidth width = TokenWidth::Wide)
        : path_(path), tmp_path_(path + ".tmp"), file_(fopen(tmp_path_.c_str(), "wb")), width_(width)
    {
        if (width_ == TokenWidth::Compact && tok.vocab_size() > 65536)
            throw std::runtime_error("TOK2 holds vocabularies of at most 65536 tokens");
        if (!file_) throw std::runtime_error("cannot open " + tmp_path_ + " for writing");
        write_exact(file_.get(), width_ == TokenWidth::Compact ? "TOK2" : "TOK1", 4);
        write_i32(file_.get(), tok.vocab_size());
        write_i64(file_.get(), 0); // patched by finish()
        tok.save(file_.get());
    }

    ~Tok1Writer() {
        if (file_) {
            file_.close();
            std::remove(tmp_path_.c_str());
        }
    }

    Tok1Writer(const Tok1Writer&) = delete;
    Tok1Writer& operator=(const Tok1Writer&) = delete;

    void append(const std::vector<int32_t>& ids) {
        if (ids.empty()) return;
        if (width_ == TokenWidth::Compact) {
            const std::vector<uint16_t> narrow(ids.begin(), ids.end());
            write_exact(file_.get(), narrow.data(), narrow.size() * sizeof(uint16_t));
        } else {
            write_exact(file_.get(), ids.data(), ids.size() * sizeof(int32_t));
        }
        count_ += static_cast<int64_t>(ids.size());
    }

    int64_t token_count() const { return count_; }

    void finish() {
        if (fseeko(file_.get(), kCountOffset, SEEK_SET) != 0)
            throw std::runtime_error("fseeko failed patching TOK1 header");
        write_i64(file_.get(), count_);
        if (fflush(file_.get()) != 0) throw std::runtime_error("fflush failed on " + tmp_path_);
        file_.close();
        if (std::rename(tmp_path_.c_str(), path_.c_str()) != 0) {
            std::remove(tmp_path_.c_str());
            throw std::runtime_error("cannot rename " + tmp_path_ + " to " + path_);
        }
    }

private:
    static constexpr off_t kCountOffset = 8; // magic + vocab size

    std::string path_;
    std::string tmp_path_;
    FileGuard   file_;
    TokenWidth  width_;
    int64_t     count_ = 0;
};

// Encodes a text file chunk by chunk in parallel and hands the ids to `sink` in file order.
template <typename Sink>
inline void encode_text_file(FILE* in, const BPETokenizer& tok, ThreadPool& pool, Sink&& sink) {
    constexpr size_t CHUNK_BYTES = 2 * 1024 * 1024;
    constexpr int64_t REPORT_BYTES = 50LL * 1024 * 1024;
    const int64_t total_bytes = file_size_bytes(in);
    const int batch_chunks = std::max(1, pool.num_threads());
    std::string carry;
    int64_t bytes_done = 0;
    int64_t next_report = REPORT_BYTES;

    while (true) {
        const auto chunks = read_chunk_batch(in, carry, batch_chunks, CHUNK_BYTES);
        if (chunks.empty()) break;

        std::vector<std::vector<int32_t>> encoded(chunks.size());
        pool.parallel_for(0, static_cast<int64_t>(chunks.size()), [&](int64_t idx) {
            encoded[static_cast<size_t>(idx)] = tok.encode(chunks[static_cast<size_t>(idx)]);
        }, 1);

        for (size_t idx = 0; idx < chunks.size(); ++idx) {
            sink(encoded[idx]);
            bytes_done += static_cast<int64_t>(chunks[idx].size());
        }
        if (bytes_done >= next_report) {
            printf("[tokenize] %.1f%% (%.1f MB)\n",
                   total_bytes > 0 ? 100.0 * static_cast<double>(bytes_done) / total_bytes : 100.0,
                   static_cast<double>(bytes_done) / (1024.0 * 1024.0));
            fflush(stdout);
            next_report = bytes_done + REPORT_BYTES;
        }
    }
}

// Encodes a text file into TOK1 with a ready tokenizer.
inline void tokenize_file_with_existing_tokenizer(
    const std::string& in_path,
    const std::string& out_path,
    const BPETokenizer& tok,
    ThreadPool& pool)
{
    const auto t0 = std::chrono::steady_clock::now();
    FileGuard in_guard(fopen(in_path.c_str(), "rb"));
    if (!in_guard) throw std::runtime_error("cannot open " + in_path);
    const int64_t total_bytes = file_size_bytes(in_guard.get());
    printf("[tokenize] input: %s (%.2f MB), vocab=%d\n",
           in_path.c_str(), static_cast<double>(total_bytes) / (1024.0 * 1024.0), tok.vocab_size());

    Tok1Writer writer(out_path, tok);
    encode_text_file(in_guard.get(), tok, pool,
                     [&](const std::vector<int32_t>& part) { writer.append(part); });
    writer.finish();

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int64_t tokens = writer.token_count();
    printf("[tokenize] saved %s: %lld tokens (%.2f bytes/tok, %.2fs)\n",
           out_path.c_str(), static_cast<long long>(tokens),
           tokens > 0 ? static_cast<double>(total_bytes) / static_cast<double>(tokens) : 0.0, sec);
}

// Trains BPE on the file and encodes it into TOK1.
inline void tokenize_file_to_bin(
    const std::string& text_path,
    const std::string& out_path,
    int target_vocab,
    const BpeSampleOptions& bpe_options,
    ThreadPool& pool)
{
    const BPETokenizer tok = train_tokenizer_from_file(text_path, target_vocab, bpe_options);
    tokenize_file_with_existing_tokenizer(text_path, out_path, tok, pool);
}

inline void load_token_corpus(
    const std::string& path,
    BPETokenizer& tok,
    std::vector<int32_t>& ids)
{
    auto t0 = std::chrono::steady_clock::now();
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);

    char magic[4] = {};
    read_exact(guard.get(), magic, 4);
    TokenWidth width;
    if (!token_width_of(magic, width)) throw std::runtime_error("invalid token corpus: " + path);

    int32_t vocab_size = read_i32(guard.get());
    int64_t num_tokens = read_i64(guard.get());
    if (vocab_size <= 0 || num_tokens < 0) throw std::runtime_error("corrupted TOK1 header");

    tok.load(guard.get());
    if (tok.vocab_size() != vocab_size) {
        throw std::runtime_error("TOK1 vocab_size mismatch");
    }

    ids.resize(static_cast<size_t>(num_tokens));
    if (width == TokenWidth::Wide) {
        if (num_tokens > 0) read_exact(guard.get(), ids.data(), ids.size() * sizeof(int32_t));
    } else {
        std::vector<uint16_t> block(1 << 20);
        for (size_t done = 0; done < ids.size();) {
            const size_t count = std::min(block.size(), ids.size() - done);
            read_exact(guard.get(), block.data(), count * sizeof(uint16_t));
            std::copy(block.begin(), block.begin() + static_cast<std::ptrdiff_t>(count),
                      ids.begin() + static_cast<std::ptrdiff_t>(done));
            done += count;
        }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[corpus] loaded %s: %zu tokens, vocab=%d (%.2fs)\n",
           path.c_str(), ids.size(), vocab_size, sec);
}

// Encodes a whole text file into memory.
inline void encode_corpus_file(
    const std::string& path,
    const BPETokenizer& tok,
    ThreadPool& pool,
    std::vector<int32_t>& ids)
{
    const auto t0 = std::chrono::steady_clock::now();
    FileGuard in_guard(fopen(path.c_str(), "rb"));
    if (!in_guard) throw std::runtime_error("cannot open " + path);
    const int64_t total_bytes = file_size_bytes(in_guard.get());
    printf("[corpus] text input: %s (%.2f MB), vocab=%d\n",
           path.c_str(), static_cast<double>(total_bytes) / (1024.0 * 1024.0), tok.vocab_size());

    ids.clear();
    ids.reserve(static_cast<size_t>(total_bytes / 3 + 1024));
    encode_text_file(in_guard.get(), tok, pool, [&](const std::vector<int32_t>& part) {
        ids.insert(ids.end(), part.begin(), part.end());
    });

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[corpus] encoded: %zu tokens (%.2fs, threads=%d)\n", ids.size(), sec, pool.num_threads());
}

// Loads a TOK1 file, or trains BPE on a plain text file and encodes it.
inline void load_corpus_auto(
    const std::string& path,
    int target_vocab,
    const BpeSampleOptions& bpe_options,
    ThreadPool& pool,
    BPETokenizer& tok,
    std::vector<int32_t>& ids)
{
    if (is_tokenized_file(path)) {
        load_token_corpus(path, tok, ids);
        return;
    }
    tok = train_tokenizer_from_file(path, target_vocab, bpe_options);
    encode_corpus_file(path, tok, pool, ids);
}

// Loads TOK1 (verifying tokenizer compatibility) or encodes a plain text file with `existing_tok`.
inline void load_corpus_with_tokenizer(
    const std::string& path,
    const BPETokenizer& existing_tok,
    ThreadPool& pool,
    std::vector<int32_t>& ids)
{
    if (!is_tokenized_file(path)) {
        encode_corpus_file(path, existing_tok, pool, ids);
        return;
    }
    BPETokenizer file_tok;
    load_token_corpus(path, file_tok, ids);
    if (file_tok.merges != existing_tok.merges || file_tok.has_specials != existing_tok.has_specials) {
        throw std::runtime_error(
            "TOK1 tokenizer does not match the model tokenizer; rebuild the corpus with --tokenizer <model>");
    }
}

} // namespace ngrc
