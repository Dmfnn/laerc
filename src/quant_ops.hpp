#pragma once
#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace ngrc {

static constexpr int QK_BLOCK = 32;

enum class QuantType : int32_t {
    Q8_0 = 1,
    Q4_0 = 2,
};

struct BlockQ8_0 {
    float  scale;
    int8_t qs[QK_BLOCK];
};
static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 must be tightly packed (36 bytes)");

struct BlockQ4_0 {
    float   scale;
    uint8_t qs[QK_BLOCK / 2];
};
static_assert(sizeof(BlockQ4_0) == 20, "BlockQ4_0 must be tightly packed (20 bytes)");

inline int pad_to_qk(int cols) {
    return ((cols + QK_BLOCK - 1) / QK_BLOCK) * QK_BLOCK;
}

inline void quantize_row_q8_0(const float* src, int cols, BlockQ8_0* dst) {
    int nblocks = (cols + QK_BLOCK - 1) / QK_BLOCK;
    for (int blk = 0; blk < nblocks; ++blk) {
        int base = blk * QK_BLOCK;
        int rem  = std::min(QK_BLOCK, cols - base);
        float amax = 0.0f;
        for (int idx = 0; idx < rem; ++idx) {
            float av = std::fabs(src[base + idx]);
            if (av > amax) amax = av;
        }
        float scale = amax / 127.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[blk].scale = scale;
        for (int idx = 0; idx < rem; ++idx) {
            int q = static_cast<int>(std::lround(src[base + idx] * inv_scale));
            q = std::max(-127, std::min(127, q));
            dst[blk].qs[idx] = static_cast<int8_t>(q);
        }
        for (int idx = rem; idx < QK_BLOCK; ++idx) {
            dst[blk].qs[idx] = 0;
        }
    }
}

inline void dequantize_row_q8_0(const BlockQ8_0* src, int cols, float* dst) {
    int nblocks = (cols + QK_BLOCK - 1) / QK_BLOCK;
    for (int blk = 0; blk < nblocks; ++blk) {
        int base = blk * QK_BLOCK;
        int rem  = std::min(QK_BLOCK, cols - base);
        float sc = src[blk].scale;
        const int8_t* qs = src[blk].qs;
        for (int idx = 0; idx < rem; ++idx) {
            dst[base + idx] = sc * static_cast<float>(qs[idx]);
        }
    }
}

inline void quantize_row_q4_0(const float* src, int cols, BlockQ4_0* dst) {
    int nblocks = (cols + QK_BLOCK - 1) / QK_BLOCK;
    for (int blk = 0; blk < nblocks; ++blk) {
        int base = blk * QK_BLOCK;
        int rem  = std::min(QK_BLOCK, cols - base);
        float amax = 0.0f;
        for (int idx = 0; idx < rem; ++idx) {
            float av = std::fabs(src[base + idx]);
            if (av > amax) amax = av;
        }
        float scale = amax / 7.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[blk].scale = scale;

        auto quant_val = [&](int idx) -> uint8_t {
            if (idx >= rem) return 8u;
            int q = static_cast<int>(std::lround(src[base + idx] * inv_scale));
            q = std::max(-8, std::min(7, q));
            return static_cast<uint8_t>(q + 8);
        };

        for (int j = 0; j < 16; ++j) {
            uint8_t lo = quant_val(j);
            uint8_t hi = quant_val(j + 16);
            dst[blk].qs[j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
        }
    }
}

inline void dequantize_row_q4_0(const BlockQ4_0* src, int cols, float* dst) {
    int nblocks = (cols + QK_BLOCK - 1) / QK_BLOCK;
    for (int blk = 0; blk < nblocks; ++blk) {
        int base = blk * QK_BLOCK;
        int rem  = std::min(QK_BLOCK, cols - base);
        float sc = src[blk].scale;
        const uint8_t* qs = src[blk].qs;
        for (int j = 0; j < 16; ++j) {
            if (j < rem) {
                dst[base + j] = sc * static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8);
            }
            if (j + 16 < rem) {
                dst[base + j + 16] = sc * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8);
            }
        }
    }
}

inline float dot_q8_0_q8_0(const BlockQ8_0* w_row, const BlockQ8_0* x_row, int nblocks) {
    float acc_sum = 0.0f;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t zero = vdupq_n_s32(0);
    for (int blk = 0; blk < nblocks; ++blk) {
        int8x16_t w0 = vld1q_s8(w_row[blk].qs);
        int8x16_t w1 = vld1q_s8(w_row[blk].qs + 16);
        int8x16_t x0 = vld1q_s8(x_row[blk].qs);
        int8x16_t x1 = vld1q_s8(x_row[blk].qs + 16);
        int32x4_t prod = vdotq_s32(zero, w0, x0);
        prod = vdotq_s32(prod, w1, x1);
        int32_t dot_i = vaddvq_s32(prod);
        acc_sum += (w_row[blk].scale * x_row[blk].scale) * static_cast<float>(dot_i);
    }
#else
    for (int blk = 0; blk < nblocks; ++blk) {
        int32_t dot_i = 0;
        const int8_t* wq = w_row[blk].qs;
        const int8_t* xq = x_row[blk].qs;
        for (int j = 0; j < QK_BLOCK; ++j) {
            dot_i += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(xq[j]);
        }
        acc_sum += (w_row[blk].scale * x_row[blk].scale) * static_cast<float>(dot_i);
    }
#endif
    return acc_sum;
}

inline float dot_q4_0_q8_0(const BlockQ4_0* w_row, const BlockQ8_0* x_row, int nblocks) {
    float acc_sum = 0.0f;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const int32x4_t  zero = vdupq_n_s32(0);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t  bias = vdupq_n_s8(8);
    for (int blk = 0; blk < nblocks; ++blk) {
        uint8x16_t raw = vld1q_u8(w_row[blk].qs);
        int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
        int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
        int8x16_t x0 = vld1q_s8(x_row[blk].qs);
        int8x16_t x1 = vld1q_s8(x_row[blk].qs + 16);
        int32x4_t prod = vdotq_s32(zero, w0, x0);
        prod = vdotq_s32(prod, w1, x1);
        int32_t dot_i = vaddvq_s32(prod);
        acc_sum += (w_row[blk].scale * x_row[blk].scale) * static_cast<float>(dot_i);
    }
#else
    for (int blk = 0; blk < nblocks; ++blk) {
        int32_t dot_i = 0;
        const uint8_t* wq = w_row[blk].qs;
        const int8_t*  xq = x_row[blk].qs;
        for (int j = 0; j < 16; ++j) {
            int32_t q_lo = static_cast<int32_t>(wq[j] & 0x0Fu) - 8;
            int32_t q_hi = static_cast<int32_t>(wq[j] >> 4) - 8;
            dot_i += q_lo * static_cast<int32_t>(xq[j]);
            dot_i += q_hi * static_cast<int32_t>(xq[j + 16]);
        }
        acc_sum += (w_row[blk].scale * x_row[blk].scale) * static_cast<float>(dot_i);
    }
#endif
    return acc_sum;
}

inline const char* quant_simd_backend_name() {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return "ARMv8.2 NEON dotprod";
#else
    return "scalar C++17";
#endif
}

struct QuantMatrix {
    QuantType qtype = QuantType::Q4_0;
    int rows = 0;
    int cols = 0;
    int nblocks_per_row = 0;

    std::vector<BlockQ8_0> q8;
    std::vector<BlockQ4_0> q4;

    void quantize_from(const std::vector<float>& src, int r, int c, QuantType qt) {
        qtype = qt;
        rows = r;
        cols = c;
        nblocks_per_row = (cols + QK_BLOCK - 1) / QK_BLOCK;
        size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nblocks_per_row);
        if (qtype == QuantType::Q8_0) {
            q4.clear();
            q8.resize(total_blocks);
            for (int row = 0; row < rows; ++row) {
                quantize_row_q8_0(
                    &src[static_cast<size_t>(row) * cols],
                    cols,
                    &q8[static_cast<size_t>(row) * nblocks_per_row]);
            }
        } else {
            q8.clear();
            q4.resize(total_blocks);
            for (int row = 0; row < rows; ++row) {
                quantize_row_q4_0(
                    &src[static_cast<size_t>(row) * cols],
                    cols,
                    &q4[static_cast<size_t>(row) * nblocks_per_row]);
            }
        }
    }

    float dot_row(int row, const BlockQ8_0* x_q8) const {
        size_t off = static_cast<size_t>(row) * static_cast<size_t>(nblocks_per_row);
        if (qtype == QuantType::Q8_0) {
            return dot_q8_0_q8_0(&q8[off], x_q8, nblocks_per_row);
        }
        return dot_q4_0_q8_0(&q4[off], x_q8, nblocks_per_row);
    }

    void dequant_row(int row, float* dst) const {
        size_t off = static_cast<size_t>(row) * static_cast<size_t>(nblocks_per_row);
        if (qtype == QuantType::Q8_0) {
            dequantize_row_q8_0(&q8[off], cols, dst);
        } else {
            dequantize_row_q4_0(&q4[off], cols, dst);
        }
    }

    void save(FILE* f) const {
        write_i32(f, rows);
        write_i32(f, cols);
        write_i32(f, nblocks_per_row);
        if (qtype == QuantType::Q8_0) {
            if (!q8.empty()) write_exact(f, q8.data(), q8.size() * sizeof(BlockQ8_0));
        } else {
            if (!q4.empty()) write_exact(f, q4.data(), q4.size() * sizeof(BlockQ4_0));
        }
    }

    void load(FILE* f, QuantType qt, int expected_rows, int expected_cols) {
        qtype = qt;
        rows = read_i32(f);
        cols = read_i32(f);
        nblocks_per_row = read_i32(f);
        int expected_nb = (expected_cols + QK_BLOCK - 1) / QK_BLOCK;
        if (rows != expected_rows || cols != expected_cols || nblocks_per_row != expected_nb) {
            throw std::runtime_error("corrupted quantized matrix dimensions");
        }
        size_t total_blocks = static_cast<size_t>(rows) * static_cast<size_t>(nblocks_per_row);
        if (qtype == QuantType::Q8_0) {
            q4.clear();
            q8.resize(total_blocks);
            if (!q8.empty()) read_exact(f, q8.data(), q8.size() * sizeof(BlockQ8_0));
        } else {
            q8.clear();
            q4.resize(total_blocks);
            if (!q4.empty()) read_exact(f, q4.data(), q4.size() * sizeof(BlockQ4_0));
        }
    }
};

} // namespace ngrc
