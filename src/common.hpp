#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <string>

namespace ngrc {

inline float* alloc_f32(int64_t n) {
    if (n <= 0) return nullptr;
    void* p = nullptr;
    size_t bytes = (size_t)(((n * 4) + 63) & ~(int64_t)63);
    if (posix_memalign(&p, 64, bytes) != 0) throw std::bad_alloc();
    std::memset(p, 0, bytes);
    return (float*)p;
}

struct RNG {
    uint64_t s;
    explicit RNG(uint64_t seed = 0x9E3779B97F4A7C15ULL) : s(seed ? seed : 1) {}
    uint32_t u32() {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return (uint32_t)(x >> 32);
    }
    float f32() { return (u32() >> 8) * (1.0f / 16777216.0f); }
    int below(int n) { return (int)(u32() % (uint32_t)n); }
};

inline std::string read_file(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string data;
    data.resize(sz);
    if (sz > 0) fread(&data[0], 1, sz, f);
    fclose(f);
    return data;
}

} // namespace ngrc