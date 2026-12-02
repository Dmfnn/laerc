#pragma once
#include "common.hpp"
#include <unordered_map>
#include <algorithm>

namespace ngrc {

struct BPETokenizer {
    std::vector<std::pair<int32_t,int32_t>> merges;
    std::vector<std::string> byte_strings;

    int vocab_size() const { return 256 + (int)merges.size(); }

    void rebuild_decode_table() {
        byte_strings.assign(vocab_size(), std::string());
        for (int i = 0; i < 256; ++i) byte_strings[i] = std::string(1, (char)(uint8_t)i);
        for (size_t m = 0; m < merges.size(); ++m) {
            int a = merges[m].first, b = merges[m].second;
            byte_strings[256 + m] = byte_strings[a] + byte_strings[b];
        }
    }

    void train(const std::string& text, int target_vocab, int max_train_bytes) {
        if (target_vocab <= 256) throw std::runtime_error("target_vocab must be > 256");
        size_t n_train = std::min((size_t)max_train_bytes, text.size());
        printf("[bpe] training on %zu bytes, target vocab = %d\n", n_train, target_vocab);

        std::vector<int32_t> ids;
        ids.reserve(n_train);
        for (size_t i = 0; i < n_train; ++i) ids.push_back((uint8_t)text[i]);

        int n_merges = target_vocab - 256;
        merges.clear();
        merges.reserve(n_merges);

        for (int m = 0; m < n_merges; ++m) {
            if (ids.size() < 2) break;
            std::unordered_map<uint64_t, int32_t> counts;
            counts.reserve(ids.size());
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                uint64_t key = ((uint64_t)(uint32_t)ids[i] << 32) | (uint32_t)ids[i + 1];
                counts[key]++;
            }
            if (counts.empty()) break;
            uint64_t best_key = 0;
            int32_t best_cnt = 0;
            for (auto& kv : counts)
                if (kv.second > best_cnt) { best_cnt = kv.second; best_key = kv.first; }
            if (best_cnt < 2) break;

            int32_t a = (int32_t)(best_key >> 32);
            int32_t b = (int32_t)(best_key & 0xFFFFFFFFu);
            int32_t new_id = 256 + m;
            merges.push_back({a, b});

            std::vector<int32_t> next;
            next.reserve(ids.size());
            for (size_t i = 0; i < ids.size(); ) {
                if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) {
                    next.push_back(new_id); i += 2;
                } else { next.push_back(ids[i]); i += 1; }
            }
            ids.swap(next);
            if ((m + 1) % 500 == 0 || m + 1 == n_merges)
                printf("[bpe] merge %d/%d (best pair count = %d)\n", m + 1, n_merges, best_cnt);
        }
        rebuild_decode_table();
        printf("[bpe] done: vocab=%d\n", vocab_size());
    }

    std::vector<int32_t> encode(const std::string& s) const {
        std::vector<int32_t> ids;
        ids.reserve(s.size());
        for (unsigned char c : s) ids.push_back((int32_t)c);
        for (size_t m = 0; m < merges.size(); ++m) {
            if (ids.size() < 2) break;
            int32_t a = merges[m].first, b = merges[m].second;
            int32_t nid = 256 + (int32_t)m;
            std::vector<int32_t> next;
            next.reserve(ids.size());
            for (size_t i = 0; i < ids.size(); ) {
                if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) {
                    next.push_back(nid); i += 2;
                } else { next.push_back(ids[i]); i += 1; }
            }
            ids.swap(next);
        }
        return ids;
    }

    std::string decode(int id) const {
        if (id < 0 || id >= (int)byte_strings.size()) return {};
        return byte_strings[id];
    }

    std::string decode_seq(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int id : ids) out += decode(id);
        return out;
    }

    void save(FILE* f) const {
        int32_t n = (int32_t)merges.size();
        fwrite(&n, 4, 1, f);
        for (auto& m : merges) {
            int32_t ab[2] = {m.first, m.second};
            fwrite(ab, 4, 2, f);
        }
    }

    void load(FILE* f) {
        int32_t n = 0;
        if (fread(&n, 4, 1, f) != 1 || n < 0 || n > 1000000)
            throw std::runtime_error("bad merge count");
        merges.resize(n);
        for (int32_t i = 0; i < n; ++i) {
            int32_t ab[2];
            if (fread(ab, 4, 2, f) != 2) throw std::runtime_error("truncated merges");
            merges[i] = {ab[0], ab[1]};
        }
        rebuild_decode_table();
    }
};

} // namespace ngrc