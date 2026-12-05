#pragma once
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

struct TokenCorpusHeader {
    int32_t vocab_size = 0;
    int64_t num_tokens = 0;
};

inline bool is_tokenized_file(const std::string& path) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) return false;
    char magic[4] = {};
    if (fread(magic, 1, 4, guard.get()) != 4) return false;
    return memcmp(magic, "TOK1", 4) == 0;
}

inline TokenCorpusHeader inspect_token_corpus(const std::string& path) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);
    char magic[4] = {};
    read_exact(guard.get(), magic, 4);
    if (memcmp(magic, "TOK1", 4) != 0) throw std::runtime_error("not a TOK1 file");
    TokenCorpusHeader hdr;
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

// Streams an arbitrarily large text file (e.g. 1 GB+), trains BPE on prefix,
// encodes in parallel newline-aligned chunks, and atomically writes TOK1 file.
inline void tokenize_file_to_bin(
    const std::string& text_path,
    const std::string& out_path,
    int target_vocab,
    int bpe_bytes,
    ThreadPool& pool)
{
    auto t0 = std::chrono::steady_clock::now();

    FileGuard in_guard(fopen(text_path.c_str(), "rb"));
    if (!in_guard) throw std::runtime_error("cannot open " + text_path);
    int64_t total_bytes = file_size_bytes(in_guard.get());
    printf("[tokenize] input: %s (%.2f MB)\n",
           text_path.c_str(), static_cast<double>(total_bytes) / (1024.0 * 1024.0));

    std::string bpe_sample = read_file_prefix(text_path, static_cast<size_t>(std::max(1, bpe_bytes)));
    BPETokenizer tok;
    tok.train(bpe_sample, std::max(257, target_vocab), bpe_bytes);
    std::string().swap(bpe_sample);

    std::string tmp_path = out_path + ".tmp";
    int64_t total_tokens = 0;

    {
        FileGuard out_guard(fopen(tmp_path.c_str(), "wb"));
        if (!out_guard) throw std::runtime_error("cannot open " + tmp_path + " for writing");

        const char magic[4] = {'T', 'O', 'K', '1'};
        write_exact(out_guard.get(), magic, 4);
        write_i32(out_guard.get(), tok.vocab_size());
        write_i64(out_guard.get(), 0); // placeholder for total_tokens
        tok.save(out_guard.get());

        constexpr size_t CHUNK_BYTES = 2 * 1024 * 1024; // 2 MB per chunk
        int batch_chunks = std::max(1, pool.num_threads());
        std::string carry;
        int64_t bytes_done = 0;
        int64_t next_log_mb = 50;

        while (true) {
            auto chunks = read_chunk_batch(in_guard.get(), carry, batch_chunks, CHUNK_BYTES);
            if (chunks.empty()) break;

            int n_chunks = static_cast<int>(chunks.size());
            std::vector<std::vector<int32_t>> encoded(static_cast<size_t>(n_chunks));

            pool.parallel_for(0, n_chunks, [&](int64_t idx) {
                encoded[static_cast<size_t>(idx)] = tok.encode(chunks[static_cast<size_t>(idx)]);
            }, 1);

            for (int idx = 0; idx < n_chunks; ++idx) {
                bytes_done += static_cast<int64_t>(chunks[static_cast<size_t>(idx)].size());
                const auto& ids = encoded[static_cast<size_t>(idx)];
                if (!ids.empty()) {
                    write_exact(out_guard.get(), ids.data(), ids.size() * sizeof(int32_t));
                    total_tokens += static_cast<int64_t>(ids.size());
                }
            }

            int64_t mb_done = bytes_done / (1024 * 1024);
            if (mb_done >= next_log_mb || bytes_done >= total_bytes) {
                double pct = (total_bytes > 0) ? (100.0 * bytes_done / total_bytes) : 100.0;
                printf("[tokenize] %.1f%% (%.1f MB -> %lld tokens)\n",
                       pct, static_cast<double>(bytes_done) / (1024.0 * 1024.0),
                       static_cast<long long>(total_tokens));
                fflush(stdout);
                next_log_mb = mb_done + 50;
            }
        }

        // Patch final token count at offset 8 (4 magic + 4 vocab_size)
        if (fseeko(out_guard.get(), 8, SEEK_SET) != 0)
            throw std::runtime_error("fseeko failed patching TOK1 header");
        write_i64(out_guard.get(), total_tokens);
        if (fflush(out_guard.get()) != 0) throw std::runtime_error("fflush failed on " + tmp_path);
    }

    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        throw std::runtime_error("cannot rename " + tmp_path + " to " + out_path);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double bpt = (total_tokens > 0) ? (static_cast<double>(total_bytes) / total_tokens) : 0.0;
    double mbps = (sec > 0.0) ? (static_cast<double>(total_bytes) / (1024.0 * 1024.0) / sec) : 0.0;
    printf("[tokenize] saved %s: %lld tokens (%.2f bytes/tok, %.2fs, %.1f MB/s)\n",
           out_path.c_str(), static_cast<long long>(total_tokens), bpt, sec, mbps);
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
    if (memcmp(magic, "TOK1", 4) != 0) throw std::runtime_error("invalid TOK1 file: " + path);

    int32_t vocab_size = read_i32(guard.get());
    int64_t num_tokens = read_i64(guard.get());
    if (vocab_size <= 0 || num_tokens < 0) throw std::runtime_error("corrupted TOK1 header");

    tok.load(guard.get());
    if (tok.vocab_size() != vocab_size) {
        throw std::runtime_error("TOK1 vocab_size mismatch");
    }

    ids.resize(static_cast<size_t>(num_tokens));
    if (num_tokens > 0) {
        read_exact(guard.get(), ids.data(), static_cast<size_t>(num_tokens) * sizeof(int32_t));
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[corpus] loaded TOK1 %s: %zu tokens, vocab=%d (%.2fs)\n",
           path.c_str(), ids.size(), vocab_size, sec);
}

// Loads either pre-tokenized TOK1 file or streams & parallel-encodes a plain text file.
inline void load_corpus_auto(
    const std::string& path,
    int target_vocab,
    int bpe_bytes,
    ThreadPool& pool,
    BPETokenizer& tok,
    std::vector<int32_t>& ids)
{
    if (is_tokenized_file(path)) {
        load_token_corpus(path, tok, ids);
        return;
    }

    FileGuard in_guard(fopen(path.c_str(), "rb"));
    if (!in_guard) throw std::runtime_error("cannot open " + path);
    int64_t total_bytes = file_size_bytes(in_guard.get());
    printf("[corpus] text input: %s (%.2f MB)\n",
           path.c_str(), static_cast<double>(total_bytes) / (1024.0 * 1024.0));

    std::string bpe_sample = read_file_prefix(path, static_cast<size_t>(std::max(1, bpe_bytes)));
    tok.train(bpe_sample, std::max(257, target_vocab), bpe_bytes);
    std::string().swap(bpe_sample);

    auto t0 = std::chrono::steady_clock::now();
    ids.clear();
    ids.reserve(static_cast<size_t>(total_bytes / 3 + 1024));

    constexpr size_t CHUNK_BYTES = 2 * 1024 * 1024;
    int batch_chunks = std::max(1, pool.num_threads());
    std::string carry;

    while (true) {
        auto chunks = read_chunk_batch(in_guard.get(), carry, batch_chunks, CHUNK_BYTES);
        if (chunks.empty()) break;

        int n_chunks = static_cast<int>(chunks.size());
        std::vector<std::vector<int32_t>> encoded(static_cast<size_t>(n_chunks));
        pool.parallel_for(0, n_chunks, [&](int64_t idx) {
            encoded[static_cast<size_t>(idx)] = tok.encode(chunks[static_cast<size_t>(idx)]);
        }, 1);

        for (int idx = 0; idx < n_chunks; ++idx) {
            const auto& part = encoded[static_cast<size_t>(idx)];
            ids.insert(ids.end(), part.begin(), part.end());
        }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[corpus] encoded: %zu tokens (%.2fs, threads=%d)\n",
           ids.size(), sec, pool.num_threads());
}


// Loads TOK1 (verifying tokenizer compatibility) or encodes a plain text file with an existing tokenizer.
inline void load_corpus_with_tokenizer(
    const std::string& path,
    const BPETokenizer& existing_tok,
    ThreadPool& pool,
    std::vector<int32_t>& ids)
{
    if (is_tokenized_file(path)) {
        BPETokenizer file_tok;
        load_token_corpus(path, file_tok, ids);
        bool match = (file_tok.vocab_size() == existing_tok.vocab_size()) &&
                     (file_tok.merges == existing_tok.merges);
        if (!match) {
            throw std::runtime_error(
                "TOK1 tokenizer does not match checkpoint tokenizer; pass raw .txt file directly to encode with checkpoint's BPE");
        }
        return;
    }

    FileGuard in_guard(fopen(path.c_str(), "rb"));
    if (!in_guard) throw std::runtime_error("cannot open " + path);
    int64_t total_bytes = file_size_bytes(in_guard.get());
    printf("[corpus] text input (using checkpoint BPE, vocab=%d): %s (%.2f MB)\n",
           existing_tok.vocab_size(), path.c_str(),
           static_cast<double>(total_bytes) / (1024.0 * 1024.0));

    auto t0 = std::chrono::steady_clock::now();
    ids.clear();
    ids.reserve(static_cast<size_t>(total_bytes / 3 + 1024));

    constexpr size_t CHUNK_BYTES = 2 * 1024 * 1024;
    int batch_chunks = std::max(1, pool.num_threads());
    std::string carry;

    while (true) {
        auto chunks = read_chunk_batch(in_guard.get(), carry, batch_chunks, CHUNK_BYTES);
        if (chunks.empty()) break;

        int n_chunks = static_cast<int>(chunks.size());
        std::vector<std::vector<int32_t>> encoded(static_cast<size_t>(n_chunks));
        pool.parallel_for(0, n_chunks, [&](int64_t idx) {
            encoded[static_cast<size_t>(idx)] = existing_tok.encode(chunks[static_cast<size_t>(idx)]);
        }, 1);

        for (int idx = 0; idx < n_chunks; ++idx) {
            const auto& part = encoded[static_cast<size_t>(idx)];
            ids.insert(ids.end(), part.begin(), part.end());
        }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[corpus] encoded with checkpoint BPE: %zu tokens (%.2fs, threads=%d)\n",
           ids.size(), sec, pool.num_threads());
}

// Streams a text file and encodes it into a TOK1 binary corpus using an existing BPE tokenizer.
inline void tokenize_file_with_existing_tokenizer(
    const std::string& in_path,
    const std::string& out_path,
    const BPETokenizer& tok,
    ThreadPool& pool)
{
    auto t0 = std::chrono::steady_clock::now();

    FileGuard in_guard(fopen(in_path.c_str(), "rb"));
    if (!in_guard) throw std::runtime_error("cannot open " + in_path);
    int64_t total_bytes = file_size_bytes(in_guard.get());
    printf("[tokenize] input: %s (%.2f MB) using existing BPE (vocab=%d)\n",
           in_path.c_str(), static_cast<double>(total_bytes) / (1024.0 * 1024.0), tok.vocab_size());

    std::string tmp_path = out_path + ".tmp";
    int64_t total_tokens = 0;
    {
        FileGuard out_guard(fopen(tmp_path.c_str(), "wb"));
        if (!out_guard) throw std::runtime_error("cannot open " + tmp_path + " for writing");

        const char magic[4] = {'T', 'O', 'K', '1'};
        write_exact(out_guard.get(), magic, 4);
        write_i32(out_guard.get(), tok.vocab_size());
        write_i64(out_guard.get(), 0);
        tok.save(out_guard.get());

        constexpr size_t CHUNK_BYTES = 2 * 1024 * 1024;
        int batch_chunks = std::max(1, pool.num_threads());
        std::string carry;
        int64_t bytes_done = 0;
        int64_t next_report = 50LL * 1024 * 1024;

        while (true) {
            auto chunks = read_chunk_batch(in_guard.get(), carry, batch_chunks, CHUNK_BYTES);
            if (chunks.empty()) break;

            int n_chunks = static_cast<int>(chunks.size());
            std::vector<std::vector<int32_t>> encoded(static_cast<size_t>(n_chunks));
            pool.parallel_for(0, n_chunks, [&](int64_t idx) {
                encoded[static_cast<size_t>(idx)] = tok.encode(chunks[static_cast<size_t>(idx)]);
            }, 1);

            for (int idx = 0; idx < n_chunks; ++idx) {
                const auto& part = encoded[static_cast<size_t>(idx)];
                if (!part.empty()) {
                    write_exact(out_guard.get(), part.data(), part.size() * sizeof(int32_t));
                    total_tokens += static_cast<int64_t>(part.size());
                }
                bytes_done += static_cast<int64_t>(chunks[static_cast<size_t>(idx)].size());
            }

            if (bytes_done >= next_report) {
                double pct = (total_bytes > 0) ? (100.0 * static_cast<double>(bytes_done) / total_bytes) : 100.0;
                printf("[tokenize] %.1f%% (%.1f / %.1f MB, %lld tokens)\n",
                       pct, static_cast<double>(bytes_done) / (1024.0 * 1024.0),
                       static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                       static_cast<long long>(total_tokens));
                fflush(stdout);
                next_report += 50LL * 1024 * 1024;
            }
        }

        if (fseeko(out_guard.get(), 8, SEEK_SET) != 0)
            throw std::runtime_error("fseeko failed patching TOK1 header");
        write_i64(out_guard.get(), total_tokens);
        if (fflush(out_guard.get()) != 0) throw std::runtime_error("fflush failed on " + tmp_path);
    }

    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        throw std::runtime_error("cannot rename " + tmp_path + " to " + out_path);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double bpt = (total_tokens > 0) ? (static_cast<double>(total_bytes) / total_tokens) : 0.0;
    double mbps = (sec > 0.0) ? (static_cast<double>(total_bytes) / (1024.0 * 1024.0) / sec) : 0.0;
    printf("[tokenize] saved %s: %lld tokens (%.2f bytes/tok, %.2fs, %.1f MB/s)\n",
           out_path.c_str(), static_cast<long long>(total_tokens), bpt, sec, mbps);
}

// Builds per-token reset flags (zeroing recurrent state right after reset_str, e.g. "<|end|>")
// and optional SFT loss masks (1 only while predicting Assistant replies up to reset_str/User:).
// Handles arbitrary BPE splits by scanning decoded token byte strings with a small rolling window.
inline void build_corpus_masks(
    const std::vector<int32_t>& ids,
    const BPETokenizer& tok,
    const std::string& reset_str,
    bool enable_sft_mask,
    const std::string& user_prefix,
    const std::string& asst_prefix,
    std::vector<uint8_t>& out_reset_flags,
    std::vector<uint8_t>& out_loss_mask)
{
    size_t n = ids.size();
    out_reset_flags.clear();
    out_loss_mask.clear();
    if (n == 0) return;
    if (reset_str.empty() && !enable_sft_mask) return;

    auto t0 = std::chrono::steady_clock::now();
    if (!reset_str.empty()) out_reset_flags.assign(n, 0);
    if (enable_sft_mask)    out_loss_mask.assign(n, 0);

    size_t max_pat = std::max(reset_str.size(),
                              enable_sft_mask ? std::max(user_prefix.size(), asst_prefix.size()) : size_t(0));
    size_t keep_tail = max_pat + 32;
    std::string ring;
    ring.reserve(keep_tail * 4);

    bool in_asst = false;
    int64_t reset_count = 0;
    int64_t active_loss_count = 0;
    int V = tok.vocab_size();

    auto find_latest_end = [](const std::string& buf, size_t prev_len, const std::string& pat) -> size_t {
        if (pat.empty() || buf.size() < pat.size()) return std::string::npos;
        size_t start = (prev_len >= pat.size()) ? (prev_len - pat.size() + 1) : 0;
        size_t best_end = std::string::npos;
        size_t pos = buf.find(pat, start);
        while (pos != std::string::npos) {
            size_t end_pos = pos + pat.size();
            if (end_pos > prev_len) best_end = end_pos;
            pos = buf.find(pat, pos + 1);
        }
        return best_end;
    };

    for (size_t i = 0; i < n; ++i) {
        int32_t id = ids[i];
        const std::string& piece = (id >= 0 && id < V) ? tok.byte_strings[static_cast<size_t>(id)] : std::string();
        size_t prev_len = ring.size();
        ring.append(piece);

        size_t end_rst  = !reset_str.empty() ? find_latest_end(ring, prev_len, reset_str) : std::string::npos;
        size_t end_usr  = (enable_sft_mask && !user_prefix.empty()) ? find_latest_end(ring, prev_len, user_prefix) : std::string::npos;
        size_t end_asst = (enable_sft_mask && !asst_prefix.empty()) ? find_latest_end(ring, prev_len, asst_prefix) : std::string::npos;

        if (end_rst != std::string::npos) {
            if (i + 1 < n) {
                out_reset_flags[i + 1] = 1;
                reset_count++;
            }
        }

        if (enable_sft_mask) {
            size_t best_pos = 0;
            int best_kind = 0; // 1 = turn off, 2 = turn on
            if (end_rst != std::string::npos && end_rst >= best_pos) { best_pos = end_rst; best_kind = 1; }
            if (end_usr != std::string::npos && end_usr >= best_pos) { best_pos = end_usr; best_kind = 1; }
            if (end_asst != std::string::npos && end_asst >= best_pos) { best_pos = end_asst; best_kind = 2; }
            if (best_kind == 1) in_asst = false;
            else if (best_kind == 2) in_asst = true;

            if (in_asst) {
                out_loss_mask[i] = 1;
                active_loss_count++;
            }
        }

        if (ring.size() > keep_tail * 2) {
            ring.erase(0, ring.size() - keep_tail);
        }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!reset_str.empty()) {
        printf("[corpus] reset boundaries ('%s'): %lld resets (%.2fs)\n",
               reset_str.c_str(), static_cast<long long>(reset_count), sec);
    }
    if (enable_sft_mask) {
        double pct = 100.0 * static_cast<double>(active_loss_count) / static_cast<double>(n);
        printf("[corpus] SFT loss mask ('%s' -> '%s'/'%s'): %lld / %zu active tokens (%.1f%%)\n",
               asst_prefix.c_str(), user_prefix.c_str(), reset_str.c_str(),
               static_cast<long long>(active_loss_count), n, pct);
        if (active_loss_count == 0) {
            throw std::runtime_error("SFT loss mask matched 0 tokens! Check --asst-prefix / --user-prefix");
        }
    }
}

} // namespace ngrc
