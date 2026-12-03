#pragma once
#include "laerc_v2.hpp"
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
            if (idx >= rem) return 8u; // represents signed 0
            int q = static_cast<int>(std::lround(src[base + idx] * inv_scale));
            q = std::max(-8, std::min(7, q));
            return static_cast<uint8_t>(q + 8);
        };

        // Split-half layout: low nibble = elements 0..15, high nibble = elements 16..31
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = quant_val(j);
            uint8_t hi = quant_val(j + 16);
            dst[blk].qs[j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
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
            throw std::runtime_error("corrupted LAQ1 quantized matrix dimensions");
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

struct QuantSwiGLUBlock {
    std::vector<float> g_norm;
    QuantMatrix W_gate;
    QuantMatrix W_up;
    QuantMatrix W_down;
};

struct LAERCv2QuantModel {
    struct InferScratch {
        std::vector<float> r_feat;
        std::vector<float> r_norm;
        std::vector<float> x_cur;
        std::vector<float> x_next;
        std::vector<float> u_norm;
        std::vector<float> mid;
        std::vector<float> y_norm;
        std::vector<float> logits;

        std::vector<BlockQ8_0> x_q8_res;
        std::vector<BlockQ8_0> x_q8_hid;
        std::vector<BlockQ8_0> x_q8_ff;

        void init(const LAERCv2Config& cfg) {
            int D = cfg.res_dim();
            int H = cfg.d_hidden;
            int F = cfg.d_ff;
            int V = cfg.vocab_size;

            r_feat.resize(static_cast<size_t>(D));
            r_norm.resize(static_cast<size_t>(D));
            x_cur.resize(static_cast<size_t>(H));
            x_next.resize(static_cast<size_t>(H));
            u_norm.resize(static_cast<size_t>(H));
            mid.resize(static_cast<size_t>(F));
            y_norm.resize(static_cast<size_t>(H));
            logits.resize(static_cast<size_t>(V));

            x_q8_res.resize(static_cast<size_t>((D + QK_BLOCK - 1) / QK_BLOCK));
            x_q8_hid.resize(static_cast<size_t>((H + QK_BLOCK - 1) / QK_BLOCK));
            x_q8_ff.resize(static_cast<size_t>((F + QK_BLOCK - 1) / QK_BLOCK));
        }
    };

    QuantType qtype = QuantType::Q4_0;
    LAERCv2Config cfg;

    std::vector<float> alphas;
    std::vector<float> P_k;
    std::vector<float> P_v;
    std::vector<float> embed;

    std::vector<float> g_in;
    QuantMatrix        W_in;
    std::vector<float> b_in;

    std::vector<QuantSwiGLUBlock> layers;

    std::vector<float> g_final;
    QuantMatrix        W_head;
    std::vector<float> b_head;

    int res_dim() const { return cfg.res_dim(); }

    const char* quant_name() const {
        return (qtype == QuantType::Q8_0) ? "Q8_0" : "Q4_0";
    }

    size_t param_count() const {
        size_t total = embed.size() + g_in.size() + static_cast<size_t>(W_in.rows) * W_in.cols +
                       b_in.size() + g_final.size() +
                       static_cast<size_t>(W_head.rows) * W_head.cols + b_head.size();
        for (const auto& blk : layers) {
            total += blk.g_norm.size() +
                     static_cast<size_t>(blk.W_gate.rows) * blk.W_gate.cols +
                     static_cast<size_t>(blk.W_up.rows) * blk.W_up.cols +
                     static_cast<size_t>(blk.W_down.rows) * blk.W_down.cols;
        }
        return total;
    }

    static LAERCv2QuantModel quantize_from(const LAERCv2Model& src, QuantType qt) {
        LAERCv2QuantModel dst;
        dst.qtype = qt;
        dst.cfg = src.cfg;
        dst.alphas = src.alphas;
        dst.P_k = src.P_k;
        dst.P_v = src.P_v;
        dst.embed = src.embed;
        dst.g_in = src.g_in;
        dst.b_in = src.b_in;
        dst.g_final = src.g_final;
        dst.b_head = src.b_head;

        int D = src.res_dim();
        int H = src.cfg.d_hidden;
        int F = src.cfg.d_ff;
        int L = src.cfg.num_layers;
        int V = src.cfg.vocab_size;

        dst.W_in.quantize_from(src.W_in, H, D, qt);
        dst.layers.resize(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            const auto& s_blk = src.layers[static_cast<size_t>(l)];
            auto& d_blk = dst.layers[static_cast<size_t>(l)];
            d_blk.g_norm = s_blk.g_norm;
            d_blk.W_gate.quantize_from(s_blk.W_gate, F, H, qt);
            d_blk.W_up.quantize_from(s_blk.W_up, F, H, qt);
            d_blk.W_down.quantize_from(s_blk.W_down, H, F, qt);
        }
        dst.W_head.quantize_from(src.W_head, V, H, qt);
        return dst;
    }

    void forward_from_features(InferScratch& sc, ThreadPool* pool = nullptr) const {
        int D = cfg.res_dim();
        int H = cfg.d_hidden;
        int F = cfg.d_ff;
        int L = cfg.num_layers;
        int V = cfg.vocab_size;

        bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(H) * F >= 65536);

        LAERCv2Model::rmsnorm_forward(sc.r_feat.data(), g_in.data(), sc.r_norm.data(), D, cfg.norm_eps);
        quantize_row_q8_0(sc.r_norm.data(), D, sc.x_q8_res.data());

        if (use_pool) {
            pool->parallel_for(0, H, [&](int64_t h) {
                sc.x_cur[static_cast<size_t>(h)] =
                    b_in[static_cast<size_t>(h)] + W_in.dot_row(static_cast<int>(h), sc.x_q8_res.data());
            }, 16);
        } else {
            for (int h = 0; h < H; ++h) {
                sc.x_cur[static_cast<size_t>(h)] =
                    b_in[static_cast<size_t>(h)] + W_in.dot_row(h, sc.x_q8_res.data());
            }
        }

        for (int l = 0; l < L; ++l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            LAERCv2Model::rmsnorm_forward(sc.x_cur.data(), blk.g_norm.data(), sc.u_norm.data(), H, cfg.norm_eps);
            quantize_row_q8_0(sc.u_norm.data(), H, sc.x_q8_hid.data());

            if (use_pool) {
                pool->parallel_for(0, F, [&](int64_t f) {
                    int fi = static_cast<int>(f);
                    float sg = blk.W_gate.dot_row(fi, sc.x_q8_hid.data());
                    float su = blk.W_up.dot_row(fi, sc.x_q8_hid.data());
                    sc.mid[static_cast<size_t>(f)] = (sg / (1.0f + std::exp(-sg))) * su;
                }, 32);
            } else {
                for (int f = 0; f < F; ++f) {
                    float sg = blk.W_gate.dot_row(f, sc.x_q8_hid.data());
                    float su = blk.W_up.dot_row(f, sc.x_q8_hid.data());
                    sc.mid[static_cast<size_t>(f)] = (sg / (1.0f + std::exp(-sg))) * su;
                }
            }

            quantize_row_q8_0(sc.mid.data(), F, sc.x_q8_ff.data());
            if (use_pool) {
                pool->parallel_for(0, H, [&](int64_t h) {
                    sc.x_next[static_cast<size_t>(h)] =
                        sc.x_cur[static_cast<size_t>(h)] +
                        blk.W_down.dot_row(static_cast<int>(h), sc.x_q8_ff.data());
                }, 16);
            } else {
                for (int h = 0; h < H; ++h) {
                    sc.x_next[static_cast<size_t>(h)] =
                        sc.x_cur[static_cast<size_t>(h)] +
                        blk.W_down.dot_row(h, sc.x_q8_ff.data());
                }
            }
            sc.x_cur.swap(sc.x_next);
        }

        LAERCv2Model::rmsnorm_forward(sc.x_cur.data(), g_final.data(), sc.y_norm.data(), H, cfg.norm_eps);
        quantize_row_q8_0(sc.y_norm.data(), H, sc.x_q8_hid.data());

        if (use_pool) {
            pool->parallel_for(0, V, [&](int64_t v) {
                sc.logits[static_cast<size_t>(v)] =
                    b_head[static_cast<size_t>(v)] + W_head.dot_row(static_cast<int>(v), sc.x_q8_hid.data());
            }, 64);
        } else {
            for (int v = 0; v < V; ++v) {
                sc.logits[static_cast<size_t>(v)] =
                    b_head[static_cast<size_t>(v)] + W_head.dot_row(v, sc.x_q8_hid.data());
            }
        }
    }

    int step_and_predict(
        int32_t tok_id,
        ReservoirState& state,
        InferScratch& sc,
        const SamplingConfig& sampling,
        const std::vector<int32_t>* recent_tokens,
        RNG* rng,
        ThreadPool* pool = nullptr) const
    {
        state.step(tok_id, embed.data(), P_k.data(), P_v.data(),
                   alphas.data(), cfg.delta_gamma, cfg.delta_eta, sc.r_feat.data());
        forward_from_features(sc, pool);
        return sample_from_logits(sc.logits.data(), cfg.vocab_size, sampling, recent_tokens, rng);
    }

    void feed_token_only(int32_t tok_id, ReservoirState& state) const {
        state.step(tok_id, embed.data(), P_k.data(), P_v.data(),
                   alphas.data(), cfg.delta_gamma, cfg.delta_eta, nullptr);
    }

    void save(FILE* f, const BPETokenizer& tok) const {
        const char magic[4] = {'L', 'A', 'Q', '1'};
        write_exact(f, magic, 4);
        write_i32(f, static_cast<int32_t>(qtype));

        write_i32(f, cfg.vocab_size);
        write_i32(f, cfg.d_embed);
        write_i32(f, cfg.local_k);
        write_i32(f, cfg.num_scales);
        write_i32(f, cfg.delta_dim);
        write_f32(f, cfg.delta_gamma);
        write_f32(f, cfg.delta_eta);
        write_i32(f, cfg.d_hidden);
        write_i32(f, cfg.d_ff);
        write_i32(f, cfg.num_layers);
        write_i32(f, cfg.train_embed);
        write_f32(f, cfg.norm_eps);

        write_f32_vec(f, alphas);
        write_f32_vec(f, P_k);
        write_f32_vec(f, P_v);
        write_f32_vec(f, embed);

        write_f32_vec(f, g_in);
        W_in.save(f);
        write_f32_vec(f, b_in);
        for (const auto& blk : layers) {
            write_f32_vec(f, blk.g_norm);
            blk.W_gate.save(f);
            blk.W_up.save(f);
            blk.W_down.save(f);
        }
        write_f32_vec(f, g_final);
        W_head.save(f);
        write_f32_vec(f, b_head);
        tok.save(f);
    }

    static void load(FILE* f, LAERCv2QuantModel& m, BPETokenizer& tok) {
        char magic[4] = {};
        read_exact(f, magic, 4);
        if (memcmp(magic, "LAQ1", 4) != 0) {
            throw std::runtime_error("invalid quantized LAERC v2 format (expected LAQ1)");
        }
        int32_t qt_raw = read_i32(f);
        if (qt_raw != static_cast<int32_t>(QuantType::Q8_0) &&
            qt_raw != static_cast<int32_t>(QuantType::Q4_0)) {
            throw std::runtime_error("unsupported LAQ1 quantization type");
        }
        m.qtype = static_cast<QuantType>(qt_raw);

        m.cfg.vocab_size  = read_i32(f);
        m.cfg.d_embed     = read_i32(f);
        m.cfg.local_k     = read_i32(f);
        m.cfg.num_scales  = read_i32(f);
        m.cfg.delta_dim   = read_i32(f);
        m.cfg.delta_gamma = read_f32(f);
        m.cfg.delta_eta   = read_f32(f);
        m.cfg.d_hidden    = read_i32(f);
        m.cfg.d_ff        = read_i32(f);
        m.cfg.num_layers  = read_i32(f);
        m.cfg.train_embed = read_i32(f);
        m.cfg.norm_eps    = read_f32(f);

        if (m.cfg.vocab_size <= 0 || m.cfg.d_embed <= 0 || m.cfg.local_k < 0 ||
            m.cfg.num_scales < 0 || m.cfg.delta_dim < 0 || m.cfg.d_hidden <= 0 ||
            m.cfg.d_ff <= 0 || m.cfg.num_layers < 0 || m.cfg.res_dim() <= 0) {
            throw std::runtime_error("invalid LAQ1 model dimensions");
        }

        size_t V  = static_cast<size_t>(m.cfg.vocab_size);
        size_t d  = static_cast<size_t>(m.cfg.d_embed);
        size_t M  = static_cast<size_t>(m.cfg.num_scales);
        size_t ds = static_cast<size_t>(m.cfg.delta_dim);
        size_t D  = static_cast<size_t>(m.cfg.res_dim());
        size_t H  = static_cast<size_t>(m.cfg.d_hidden);
        size_t F  = static_cast<size_t>(m.cfg.d_ff);
        size_t L  = static_cast<size_t>(m.cfg.num_layers);

        read_f32_vec(f, m.alphas, M);
        read_f32_vec(f, m.P_k, ds * d);
        read_f32_vec(f, m.P_v, ds * d);
        read_f32_vec(f, m.embed, V * d);

        read_f32_vec(f, m.g_in, D);
        m.W_in.load(f, m.qtype, static_cast<int>(H), static_cast<int>(D));
        read_f32_vec(f, m.b_in, H);

        m.layers.resize(L);
        for (size_t l = 0; l < L; ++l) {
            auto& blk = m.layers[l];
            read_f32_vec(f, blk.g_norm, H);
            blk.W_gate.load(f, m.qtype, static_cast<int>(F), static_cast<int>(H));
            blk.W_up.load(f, m.qtype, static_cast<int>(F), static_cast<int>(H));
            blk.W_down.load(f, m.qtype, static_cast<int>(H), static_cast<int>(F));
        }
        read_f32_vec(f, m.g_final, H);
        m.W_head.load(f, m.qtype, static_cast<int>(V), static_cast<int>(H));
        read_f32_vec(f, m.b_head, V);
        tok.load(f);
    }
};

} // namespace ngrc
