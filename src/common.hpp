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

inline std::string read_file(const std::string& path) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);
    if (fseek(guard.get(), 0, SEEK_END) != 0)
        throw std::runtime_error("fseek failed on " + path);
    long sz = ftell(guard.get());
    if (sz < 0) throw std::runtime_error("ftell failed on " + path);
    if (fseek(guard.get(), 0, SEEK_SET) != 0)
        throw std::runtime_error("fseek rewind failed on " + path);
    std::string data;
    data.resize(static_cast<size_t>(sz));
    if (sz > 0) {
        size_t got = fread(&data[0], 1, static_cast<size_t>(sz), guard.get());
        if (got != static_cast<size_t>(sz))
            throw std::runtime_error("short read on " + path);
    }
    return data;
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

} // namespace ngrc
