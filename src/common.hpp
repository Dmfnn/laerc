#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ngrc {

struct FileGuard {
    FILE* file = nullptr;
    explicit FileGuard(FILE* f = nullptr) : file(f) {}
    ~FileGuard() { close(); }
    FileGuard(const FileGuard&) = delete;
    FileGuard& operator=(const FileGuard&) = delete;
    FileGuard(FileGuard&& other) noexcept : file(other.file) { other.file = nullptr; }
    FileGuard& operator=(FileGuard&& other) noexcept {
        if (this != &other) {
            close();
            file = other.file;
            other.file = nullptr;
        }
        return *this;
    }
    void close() {
        if (file) {
            fclose(file);
            file = nullptr;
        }
    }
    FILE* get() const { return file; }
    explicit operator bool() const { return file != nullptr; }
};

struct RNG {
    uint64_t state;
    explicit RNG(uint64_t seed = 0x9E3779B97F4A7C15ULL) : state(seed ? seed : 1ULL) {}

    uint32_t u32() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return static_cast<uint32_t>(x >> 32);
    }

    float f32() {
        return static_cast<float>(u32() >> 8) * (1.0f / 16777216.0f);
    }

    int below(int limit) {
        if (limit <= 0) return 0;
        return static_cast<int>((static_cast<uint64_t>(u32()) * static_cast<uint64_t>(limit)) >> 32);
    }
};

inline int64_t file_size_bytes(FILE* f) {
    off_t cur = ftello(f);
    if (cur < 0) throw std::runtime_error("ftello failed");
    if (fseeko(f, 0, SEEK_END) != 0) throw std::runtime_error("fseeko SEEK_END failed");
    off_t sz = ftello(f);
    if (sz < 0) throw std::runtime_error("ftello end failed");
    if (fseeko(f, cur, SEEK_SET) != 0) throw std::runtime_error("fseeko restore failed");
    return static_cast<int64_t>(sz);
}

inline std::string read_file_prefix(const std::string& path, size_t max_bytes) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);
    int64_t sz = file_size_bytes(guard.get());
    size_t to_read = static_cast<size_t>(sz);
    if (max_bytes > 0 && to_read > max_bytes) to_read = max_bytes;
    std::string data;
    data.resize(to_read);
    if (to_read > 0) {
        size_t got = fread(&data[0], 1, to_read, guard.get());
        if (got != to_read) throw std::runtime_error("short read on " + path);
    }
    return data;
}

inline std::string read_file(const std::string& path) {
    return read_file_prefix(path, 0);
}

inline void write_exact(FILE* f, const void* ptr, size_t bytes) {
    if (bytes == 0) return;
    if (fwrite(ptr, 1, bytes, f) != bytes)
        throw std::runtime_error("file write failed");
}

inline void read_exact(FILE* f, void* ptr, size_t bytes) {
    if (bytes == 0) return;
    if (fread(ptr, 1, bytes, f) != bytes)
        throw std::runtime_error("unexpected end of file");
}

inline void write_i32(FILE* f, int32_t val) { write_exact(f, &val, sizeof(int32_t)); }
inline int32_t read_i32(FILE* f) {
    int32_t val = 0;
    read_exact(f, &val, sizeof(int32_t));
    return val;
}

inline void write_i64(FILE* f, int64_t val) { write_exact(f, &val, sizeof(int64_t)); }
inline int64_t read_i64(FILE* f) {
    int64_t val = 0;
    read_exact(f, &val, sizeof(int64_t));
    return val;
}

inline void write_f32(FILE* f, float val) { write_exact(f, &val, sizeof(float)); }
inline float read_f32(FILE* f) {
    float val = 0.0f;
    read_exact(f, &val, sizeof(float));
    return val;
}

inline void write_f32_vec(FILE* f, const std::vector<float>& vec) {
    write_exact(f, vec.data(), vec.size() * sizeof(float));
}

inline void read_f32_vec(FILE* f, std::vector<float>& vec, size_t count) {
    vec.resize(count);
    read_exact(f, vec.data(), count * sizeof(float));
}

inline float cosine_lr_schedule(
    int step, int total_steps, float max_lr, float min_lr, int warmup_steps)
{
    if (step <= 0) return max_lr;
    if (warmup_steps > 0 && step <= warmup_steps) {
        return max_lr * (static_cast<float>(step) / static_cast<float>(warmup_steps));
    }
    if (total_steps <= warmup_steps) return max_lr;
    double progress = static_cast<double>(step - warmup_steps) /
                      static_cast<double>(total_steps - warmup_steps);
    if (progress < 0.0) progress = 0.0;
    if (progress > 1.0) progress = 1.0;
    double cosine = 0.5 * (1.0 + std::cos(3.14159265358979323846 * progress));
    return static_cast<float>(static_cast<double>(min_lr) +
                              static_cast<double>(max_lr - min_lr) * cosine);
}

} // namespace ngrc
