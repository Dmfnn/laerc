#pragma once
#include "common.hpp"
#include "special_tokens.hpp"
#include <algorithm>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ngrc {

struct BPETokenizer {
    std::vector<std::pair<int32_t, int32_t>> merges;
    std::vector<std::string> byte_strings;
    std::unordered_map<uint64_t, int32_t> merge_rank;

    static inline uint64_t pack_pair(int32_t left, int32_t right) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
               static_cast<uint32_t>(right);
    }

    bool has_specials = false;

    int ordinary_vocab_size() const { return 256 + static_cast<int>(merges.size()); }
    int vocab_size() const { return ordinary_vocab_size() + (has_specials ? kSpecialTokenCount : 0); }

    int32_t special_id(SpecialToken token) const {
        if (!has_specials) throw std::runtime_error("tokenizer has no dialogue control tokens");
        return ordinary_vocab_size() + static_cast<int32_t>(token);
    }

    bool is_special(int32_t id) const {
        return has_specials && id >= ordinary_vocab_size() && id < vocab_size();
    }

    // Encodes text, mapping control markers to their dedicated ids.
    std::vector<int32_t> encode(const std::string& text) const {
        if (!has_specials) return encode_ordinary(text);
        std::vector<int32_t> out;
        out.reserve(text.size() / 2 + 1);
        size_t begin = 0;
        auto append = [&](size_t end) {
            const std::vector<int32_t> part = encode_ordinary(text.substr(begin, end - begin));
            out.insert(out.end(), part.begin(), part.end());
        };
        for (size_t pos = text.find("<|"); pos != std::string::npos; pos = text.find("<|", pos)) {
            int matched = -1;
            for (int index = 0; index < kSpecialTokenCount; ++index) {
                const std::string& marker = special_token_texts()[static_cast<size_t>(index)];
                if (text.compare(pos, marker.size(), marker) == 0) { matched = index; break; }
            }
            if (matched < 0) { pos += 2; continue; }
            append(pos);
            out.push_back(special_id(static_cast<SpecialToken>(matched)));
            pos += special_token_texts()[static_cast<size_t>(matched)].size();
            begin = pos;
        }
        append(text.size());
        return out;
    }

    void rebuild_tables() {
        byte_strings.assign(static_cast<size_t>(vocab_size()), std::string());
        for (int byte_val = 0; byte_val < 256; ++byte_val) {
            byte_strings[static_cast<size_t>(byte_val)] =
                std::string(1, static_cast<char>(static_cast<uint8_t>(byte_val)));
        }
        if (has_specials) {
            for (int index = 0; index < kSpecialTokenCount; ++index) {
                byte_strings[static_cast<size_t>(ordinary_vocab_size() + index)] =
                    special_token_texts()[static_cast<size_t>(index)];
            }
        }
        merge_rank.clear();
        merge_rank.reserve(merges.size() * 2 + 16);
        for (size_t idx = 0; idx < merges.size(); ++idx) {
            int32_t left  = merges[idx].first;
            int32_t right = merges[idx].second;
            int32_t limit = 256 + static_cast<int32_t>(idx);
            if (left < 0 || left >= limit || right < 0 || right >= limit) {
                throw std::runtime_error("corrupted BPE merge table");
            }
            byte_strings[static_cast<size_t>(limit)] =
                byte_strings[static_cast<size_t>(left)] + byte_strings[static_cast<size_t>(right)];
            merge_rank[pack_pair(left, right)] = static_cast<int32_t>(idx);
        }
    }

    void train(const std::string& text, int target_vocab, int max_train_bytes) {
        if (target_vocab <= 256) throw std::runtime_error("target_vocab must be > 256");
        size_t n_train = std::min(static_cast<size_t>(max_train_bytes), text.size());
        printf("[bpe] training on %zu bytes, target vocab = %d\n", n_train, target_vocab);

        merges.clear();
        has_specials = true;
        const int n_merges = std::max(0, target_vocab - 256 - kSpecialTokenCount);
        merges.reserve(static_cast<size_t>(n_merges));

        if (n_train < 2) {
            rebuild_tables();
            printf("[bpe] done: vocab=%d\n", vocab_size());
            return;
        }

        std::vector<int32_t> val(n_train);
        std::vector<int32_t> prev_idx(n_train);
        std::vector<int32_t> next_idx(n_train);
        std::vector<uint8_t> alive(n_train, 1);

        for (size_t idx = 0; idx < n_train; ++idx) {
            val[idx]      = static_cast<uint8_t>(text[idx]);
            prev_idx[idx] = static_cast<int32_t>(idx) - 1;
            next_idx[idx] = (idx + 1 < n_train) ? static_cast<int32_t>(idx + 1) : -1;
        }

        std::unordered_map<uint64_t, int32_t> counts;
        std::unordered_map<uint64_t, std::vector<int32_t>> positions;
        counts.reserve(65536);
        positions.reserve(65536);

        for (size_t idx = 0; idx + 1 < n_train; ++idx) {
            uint64_t key = pack_pair(val[idx], val[idx + 1]);
            counts[key]++;
            positions[key].push_back(static_cast<int32_t>(idx));
        }

        struct HeapEntry {
            int32_t count;
            uint64_t key;
            bool operator<(const HeapEntry& other) const {
                if (count != other.count) return count < other.count;
                return key > other.key;
            }
        };

        std::priority_queue<HeapEntry> heap;
        for (const auto& entry : counts) {
            if (entry.second >= 2) heap.push({entry.second, entry.first});
        }

        std::vector<uint64_t> dirty_keys;
        dirty_keys.reserve(1024);

        for (int merge_idx = 0; merge_idx < n_merges; ++merge_idx) {
            uint64_t best_key = 0;
            int32_t best_cnt = 0;
            while (!heap.empty()) {
                HeapEntry top = heap.top();
                heap.pop();
                auto found = counts.find(top.key);
                if (found == counts.end() || found->second != top.count) continue;
                best_key = top.key;
                best_cnt = top.count;
                break;
            }
            if (best_cnt < 2) break;

            int32_t tok_a  = static_cast<int32_t>(best_key >> 32);
            int32_t tok_b  = static_cast<int32_t>(best_key & 0xFFFFFFFFu);
            int32_t new_id = 256 + merge_idx;
            merges.push_back({tok_a, tok_b});

            auto pos_it = positions.find(best_key);
            if (pos_it == positions.end()) break;
            std::vector<int32_t> occ = std::move(pos_it->second);
            positions.erase(pos_it);

            std::sort(occ.begin(), occ.end());
            occ.erase(std::unique(occ.begin(), occ.end()), occ.end());

            dirty_keys.clear();
            auto adjust_count = [&](uint64_t key, int32_t delta) {
                counts[key] += delta;
                dirty_keys.push_back(key);
            };

            for (int32_t left : occ) {
                if (!alive[static_cast<size_t>(left)]) continue;
                int32_t right = next_idx[static_cast<size_t>(left)];
                if (right < 0 || !alive[static_cast<size_t>(right)]) continue;
                if (val[static_cast<size_t>(left)] != tok_a ||
                    val[static_cast<size_t>(right)] != tok_b) {
                    continue;
                }

                int32_t before = prev_idx[static_cast<size_t>(left)];
                int32_t after  = next_idx[static_cast<size_t>(right)];

                if (before >= 0) {
                    adjust_count(pack_pair(val[static_cast<size_t>(before)], tok_a), -1);
                }
                adjust_count(best_key, -1);
                if (after >= 0) {
                    adjust_count(pack_pair(tok_b, val[static_cast<size_t>(after)]), -1);
                }

                val[static_cast<size_t>(left)] = new_id;
                alive[static_cast<size_t>(right)] = 0;
                next_idx[static_cast<size_t>(left)] = after;
                if (after >= 0) prev_idx[static_cast<size_t>(after)] = left;

                if (before >= 0) {
                    uint64_t new_left = pack_pair(val[static_cast<size_t>(before)], new_id);
                    adjust_count(new_left, 1);
                    positions[new_left].push_back(before);
                }
                if (after >= 0) {
                    uint64_t new_right = pack_pair(new_id, val[static_cast<size_t>(after)]);
                    adjust_count(new_right, 1);
                    positions[new_right].push_back(left);
                }
            }

            std::sort(dirty_keys.begin(), dirty_keys.end());
            dirty_keys.erase(std::unique(dirty_keys.begin(), dirty_keys.end()), dirty_keys.end());
            for (uint64_t key : dirty_keys) {
                auto it = counts.find(key);
                if (it == counts.end()) continue;
                if (it->second >= 2) {
                    heap.push({it->second, key});
                } else if (it->second <= 0) {
                    counts.erase(it);
                    positions.erase(key);
                }
            }

            if ((merge_idx + 1) % 500 == 0 || merge_idx + 1 == n_merges) {
                printf("[bpe] merge %d/%d (best pair count = %d)\n",
                       merge_idx + 1, n_merges, best_cnt);
            }
        }

        rebuild_tables();
        printf("[bpe] done: vocab=%d\n", vocab_size());
    }

    // Exact O(N log N) BPE encoding identical to sequential merge application.
    std::vector<int32_t> encode_ordinary(const std::string& text) const {
        size_t len = text.size();
        if (len == 0) return {};
        if (len == 1 || merges.empty()) {
            std::vector<int32_t> out;
            out.reserve(len);
            for (unsigned char ch : text) out.push_back(static_cast<int32_t>(ch));
            return out;
        }

        std::vector<int32_t> val(len);
        std::vector<int32_t> prev_idx(len);
        std::vector<int32_t> next_idx(len);
        std::vector<uint8_t> alive(len, 1);

        for (size_t idx = 0; idx < len; ++idx) {
            val[idx]      = static_cast<unsigned char>(text[idx]);
            prev_idx[idx] = static_cast<int32_t>(idx) - 1;
            next_idx[idx] = (idx + 1 < len) ? static_cast<int32_t>(idx + 1) : -1;
        }

        struct Candidate {
            int32_t rank;
            int32_t pos;
            bool operator>(const Candidate& other) const {
                if (rank != other.rank) return rank > other.rank;
                return pos > other.pos;
            }
        };

        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> heap;
        for (size_t idx = 0; idx + 1 < len; ++idx) {
            auto it = merge_rank.find(pack_pair(val[idx], val[idx + 1]));
            if (it != merge_rank.end()) {
                heap.push({it->second, static_cast<int32_t>(idx)});
            }
        }

        while (!heap.empty()) {
            Candidate cand = heap.top();
            heap.pop();

            int32_t left = cand.pos;
            if (!alive[static_cast<size_t>(left)]) continue;
            int32_t right = next_idx[static_cast<size_t>(left)];
            if (right < 0 || !alive[static_cast<size_t>(right)]) continue;

            auto it = merge_rank.find(pack_pair(val[static_cast<size_t>(left)],
                                                val[static_cast<size_t>(right)]));
            if (it == merge_rank.end() || it->second != cand.rank) continue;

            int32_t before = prev_idx[static_cast<size_t>(left)];
            int32_t after  = next_idx[static_cast<size_t>(right)];

            val[static_cast<size_t>(left)]  = 256 + cand.rank;
            alive[static_cast<size_t>(right)] = 0;
            next_idx[static_cast<size_t>(left)] = after;
            if (after >= 0) prev_idx[static_cast<size_t>(after)] = left;

            if (before >= 0) {
                auto prev_it = merge_rank.find(pack_pair(val[static_cast<size_t>(before)],
                                                         val[static_cast<size_t>(left)]));
                if (prev_it != merge_rank.end()) {
                    heap.push({prev_it->second, before});
                }
            }
            if (after >= 0) {
                auto next_it = merge_rank.find(pack_pair(val[static_cast<size_t>(left)],
                                                         val[static_cast<size_t>(after)]));
                if (next_it != merge_rank.end()) {
                    heap.push({next_it->second, left});
                }
            }
        }

        std::vector<int32_t> out;
        out.reserve(len / 2 + 1);
        for (int32_t idx = 0; idx >= 0; idx = next_idx[static_cast<size_t>(idx)]) {
            out.push_back(val[static_cast<size_t>(idx)]);
        }
        return out;
    }

    std::string decode(int id) const {
        if (id < 0 || id >= static_cast<int>(byte_strings.size())) return {};
        return byte_strings[static_cast<size_t>(id)];
    }

    std::string decode_seq(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode(id);
        return out;
    }

    // Layouts: legacy = count, pairs; with control tokens = -2, count, pairs, special count.
    void save(FILE* f) const {
        if (has_specials) write_i32(f, kSpecialFormatMarker);
        write_i32(f, static_cast<int32_t>(merges.size()));
        for (const auto& pair : merges) {
            int32_t ab[2] = {pair.first, pair.second};
            write_exact(f, ab, sizeof(ab));
        }
        if (has_specials) write_i32(f, kSpecialTokenCount);
    }

    void load(FILE* f) {
        int32_t count = read_i32(f);
        has_specials = (count == kSpecialFormatMarker);
        if (has_specials) count = read_i32(f);
        if (count < 0 || count > 1000000) {
            throw std::runtime_error("bad merge count");
        }
        merges.resize(static_cast<size_t>(count));
        for (int32_t idx = 0; idx < count; ++idx) {
            int32_t ab[2] = {0, 0};
            read_exact(f, ab, sizeof(ab));
            merges[static_cast<size_t>(idx)] = {ab[0], ab[1]};
        }
        if (has_specials && read_i32(f) != kSpecialTokenCount) {
            throw std::runtime_error("unsupported set of control tokens");
        }
        rebuild_tables();
    }

private:
    static constexpr int32_t kSpecialFormatMarker = -2;
};

} // namespace ngrc
