#pragma once
#include "common.hpp"
#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace ngrc {

struct BpeSampleOptions {
    size_t sample_bytes   = size_t(1) << 20;
    double cyrillic_share = 0.5; // desired share of Cyrillic lines in the sample
    int    windows        = 512; // evenly spaced read positions across the file
};

struct BpeSample {
    std::string text;
    double      file_cyrillic_share = 0.0; // measured over all scanned lines
    size_t      cyrillic_bytes      = 0;
    size_t      other_bytes         = 0;
};

// Builds a BPE training sample that covers the whole corpus and keeps both scripts
// represented. Sampling only the file prefix silently drops any language that is
// stored further down, which leaves it encoded byte by byte.
class BpeSampleBuilder {
public:
    explicit BpeSampleBuilder(const BpeSampleOptions& options) : options_(options) {
        if (options_.sample_bytes == 0) throw std::runtime_error("BPE sample size must be positive");
        if (options_.cyrillic_share < 0.0 || options_.cyrillic_share > 1.0)
            throw std::runtime_error("BPE Cyrillic share must be within [0, 1]");
        if (options_.windows <= 0) throw std::runtime_error("BPE window count must be positive");
    }

    BpeSample build(const std::string& path) const {
        FileGuard guard(fopen(path.c_str(), "rb"));
        if (!guard) throw std::runtime_error("cannot open " + path);
        const size_t file_bytes = static_cast<size_t>(file_size_bytes(guard.get()));

        // Over-read so that the minority script can still fill its quota.
        const size_t scan_budget = std::min(file_bytes, options_.sample_bytes * kScanFactor);
        const size_t windows = std::min(static_cast<size_t>(options_.windows),
                                        std::max<size_t>(1, scan_budget / kMinWindowBytes));
        const size_t window_bytes = scan_budget / windows;
        const size_t stride = file_bytes / windows;

        Buckets buckets;
        std::string window;
        for (size_t index = 0; index < windows; ++index) {
            read_window(guard.get(), index * stride, window_bytes, window);
            split_lines(window, index > 0, index * stride + window.size() < file_bytes, buckets);
        }
        return compose(buckets);
    }

private:
    static constexpr size_t kScanFactor = 4;
    static constexpr size_t kMinWindowBytes = 4096;

    struct Buckets {
        std::vector<std::string> cyrillic;
        std::vector<std::string> other;
        size_t cyrillic_bytes = 0;
        size_t other_bytes    = 0;
    };

    BpeSampleOptions options_;

    static void read_window(FILE* f, size_t offset, size_t bytes, std::string& out) {
        if (fseeko(f, static_cast<off_t>(offset), SEEK_SET) != 0)
            throw std::runtime_error("fseeko failed while sampling BPE data");
        out.resize(bytes);
        out.resize(bytes > 0 ? fread(&out[0], 1, bytes, f) : 0);
        if (ferror(f)) throw std::runtime_error("read failed while sampling BPE data");
    }

    // A line is Cyrillic when at least half of its letters belong to U+0400..U+04FF.
    static bool is_cyrillic(const std::string& line) {
        size_t cyrillic = 0, latin = 0;
        for (unsigned char byte : line) {
            if (byte >= 0xD0 && byte <= 0xD3) ++cyrillic;
            else if ((byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z')) ++latin;
        }
        return cyrillic > 0 && cyrillic >= latin;
    }

    static bool is_continuation(char byte) {
        return (static_cast<unsigned char>(byte) & 0xC0) == 0x80;
    }

    // Cuts partial UTF-8 sequences left by reading at arbitrary byte offsets.
    static void trim_to_utf8(std::string& text) {
        size_t begin = 0;
        while (begin < text.size() && is_continuation(text[begin])) ++begin;
        text.erase(0, begin);
        if (text.empty()) return;

        size_t lead = text.size() - 1;
        while (lead > 0 && is_continuation(text[lead])) --lead;
        const unsigned char byte = static_cast<unsigned char>(text[lead]);
        const size_t expected = byte < 0x80 ? 1 : byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : 2;
        if (text.size() - lead < expected) text.erase(lead);
    }

    static void split_lines(const std::string& window, bool cut_head, bool cut_tail, Buckets& out) {
        size_t begin = 0;
        size_t end = window.size();
        // Drop torn lines, unless the window is one long line that would be lost entirely.
        if (cut_head) {
            const size_t newline = window.find('\n');
            if (newline != std::string::npos && newline + 1 < end) begin = newline + 1;
        }
        if (cut_tail) {
            const size_t newline = window.rfind('\n');
            if (newline != std::string::npos && newline >= begin) end = newline + 1;
        }

        while (begin < end) {
            size_t stop = window.find('\n', begin);
            stop = (stop == std::string::npos || stop >= end) ? end : stop + 1;
            std::string line = window.substr(begin, stop - begin);
            begin = stop;
            trim_to_utf8(line);
            if (line.empty()) continue;
            if (is_cyrillic(line)) {
                out.cyrillic_bytes += line.size();
                out.cyrillic.push_back(std::move(line));
            } else {
                out.other_bytes += line.size();
                out.other.push_back(std::move(line));
            }
        }
    }

    // Takes lines spread uniformly over the bucket until the byte quota is reached.
    static size_t take(const std::vector<std::string>& lines, size_t available,
                       size_t quota, std::string& out) {
        if (lines.empty() || quota == 0) return 0;
        const double keep = std::min(1.0, static_cast<double>(quota) / static_cast<double>(available));
        double credit = 0.0;
        size_t taken = 0;
        for (const std::string& line : lines) {
            credit += keep * static_cast<double>(line.size());
            if (credit < static_cast<double>(line.size()) * 0.5) continue;
            credit -= static_cast<double>(line.size());
            out += line;
            taken += line.size();
            if (taken >= quota) break;
        }
        return taken;
    }

    BpeSample compose(const Buckets& buckets) const {
        const size_t total = buckets.cyrillic_bytes + buckets.other_bytes;
        const size_t target = std::min(options_.sample_bytes, total);
        size_t cyrillic_quota = std::min(
            static_cast<size_t>(static_cast<double>(target) * options_.cyrillic_share),
            buckets.cyrillic_bytes);
        const size_t other_quota = std::min(target - cyrillic_quota, buckets.other_bytes);
        // Whatever one script cannot supply goes to the other.
        cyrillic_quota = std::min(target - other_quota, buckets.cyrillic_bytes);

        BpeSample sample;
        sample.file_cyrillic_share =
            total > 0 ? static_cast<double>(buckets.cyrillic_bytes) / static_cast<double>(total) : 0.0;
        sample.text.reserve(cyrillic_quota + other_quota);
        sample.cyrillic_bytes = take(buckets.cyrillic, buckets.cyrillic_bytes, cyrillic_quota, sample.text);
        sample.other_bytes = take(buckets.other, buckets.other_bytes, other_quota, sample.text);
        return sample;
    }
};

} // namespace ngrc
