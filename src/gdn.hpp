#pragma once
#include "common.hpp"
#include "features.hpp"
#include "batch_assembler.hpp"
#include "stream_positions.hpp"
#include "thread_pool.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ngrc {

struct GDNConfig {
    int   vocab_size  = 8192;
    int   d_model     = 512;
    int   num_heads   = 8;
    int   num_layers  = 10;
    int   d_ff        = 1408;
    int   conv_kernel = 4;
    int   tie_weights = 1;
    float lr          = 6e-4f;
    float wd          = 1e-2f;
    float clip_norm   = 1.0f;
    float beta1       = 0.9f;
    float beta2       = 0.95f;
    float eps         = 1e-8f;
    float norm_eps    = 1e-5f;

    int head_dim() const {
        return (num_heads > 0) ? (d_model / num_heads) : 0;
    }

    void validate() const {
        if (vocab_size <= 0 || d_model <= 0 || num_heads <= 0 || num_layers <= 0 ||
            d_ff <= 0 || conv_kernel <= 0 || (d_model % num_heads) != 0) {
            throw std::runtime_error("invalid GDNConfig dimensions");
        }
    }
};

struct GDNLayer {
    std::vector<float> g_norm1; // [D]
    std::vector<float> W_qkv;   // [3*D x D]
    std::vector<float> conv_w;  // [3*D x K]
    std::vector<float> conv_b;  // [3*D]
    std::vector<float> W_ab;    // [2*H x D]
    std::vector<float> b_ab;    // [2*H]
    std::vector<float> g_onorm; // [D] (per-head RMSNorm of width head_dim)
    std::vector<float> W_g;     // [D x D]
    std::vector<float> W_o;     // [D x D]

    std::vector<float> g_norm2; // [D]
    std::vector<float> W_gate;  // [F x D]
    std::vector<float> W_up;    // [F x D]
    std::vector<float> W_down;  // [D x F]

    // CPU AdamW moments (allocated lazily on CPU training)
    std::vector<float> mg_norm1, vg_norm1;
    std::vector<float> mW_qkv,   vW_qkv;
    std::vector<float> mconv_w,  vconv_w;
    std::vector<float> mconv_b,  vconv_b;
    std::vector<float> mW_ab,    vW_ab;
    std::vector<float> mb_ab,    vb_ab;
    std::vector<float> mg_onorm, vg_onorm;
    std::vector<float> mW_g,     vW_g;
    std::vector<float> mW_o,     vW_o;
    std::vector<float> mg_norm2, vg_norm2;
    std::vector<float> mW_gate,  vW_gate;
    std::vector<float> mW_up,    vW_up;
    std::vector<float> mW_down,  vW_down;

    void reset_optimizer() {
        mg_norm1.assign(g_norm1.size(), 0.0f); vg_norm1.assign(g_norm1.size(), 0.0f);
        mW_qkv.assign(W_qkv.size(), 0.0f);     vW_qkv.assign(W_qkv.size(), 0.0f);
        mconv_w.assign(conv_w.size(), 0.0f);   vconv_w.assign(conv_w.size(), 0.0f);
        mconv_b.assign(conv_b.size(), 0.0f);   vconv_b.assign(conv_b.size(), 0.0f);
        mW_ab.assign(W_ab.size(), 0.0f);       vW_ab.assign(W_ab.size(), 0.0f);
        mb_ab.assign(b_ab.size(), 0.0f);       vb_ab.assign(b_ab.size(), 0.0f);
        mg_onorm.assign(g_onorm.size(), 0.0f); vg_onorm.assign(g_onorm.size(), 0.0f);
        mW_g.assign(W_g.size(), 0.0f);         vW_g.assign(W_g.size(), 0.0f);
        mW_o.assign(W_o.size(), 0.0f);         vW_o.assign(W_o.size(), 0.0f);
        mg_norm2.assign(g_norm2.size(), 0.0f); vg_norm2.assign(g_norm2.size(), 0.0f);
        mW_gate.assign(W_gate.size(), 0.0f);   vW_gate.assign(W_gate.size(), 0.0f);
        mW_up.assign(W_up.size(), 0.0f);       vW_up.assign(W_up.size(), 0.0f);
        mW_down.assign(W_down.size(), 0.0f);   vW_down.assign(W_down.size(), 0.0f);
    }
};

struct GDNLayerGrads {
    std::vector<float> g_norm1;
    std::vector<float> W_qkv;
    std::vector<float> conv_w;
    std::vector<float> conv_b;
    std::vector<float> W_ab;
    std::vector<float> b_ab;
    std::vector<float> g_onorm;
    std::vector<float> W_g;
    std::vector<float> W_o;
    std::vector<float> g_norm2;
    std::vector<float> W_gate;
    std::vector<float> W_up;
    std::vector<float> W_down;

    void init(const GDNConfig& cfg) {
        int D = cfg.d_model;
        int H = cfg.num_heads;
        int F = cfg.d_ff;
        int K = cfg.conv_kernel;
        g_norm1.assign(static_cast<size_t>(D), 0.0f);
        W_qkv.assign(static_cast<size_t>(3 * D) * D, 0.0f);
        conv_w.assign(static_cast<size_t>(3 * D) * K, 0.0f);
        conv_b.assign(static_cast<size_t>(3 * D), 0.0f);
        W_ab.assign(static_cast<size_t>(2 * H) * D, 0.0f);
        b_ab.assign(static_cast<size_t>(2 * H), 0.0f);
        g_onorm.assign(static_cast<size_t>(D), 0.0f);
        W_g.assign(static_cast<size_t>(D) * D, 0.0f);
        W_o.assign(static_cast<size_t>(D) * D, 0.0f);
        g_norm2.assign(static_cast<size_t>(D), 0.0f);
        W_gate.assign(static_cast<size_t>(F) * D, 0.0f);
        W_up.assign(static_cast<size_t>(F) * D, 0.0f);
        W_down.assign(static_cast<size_t>(D) * F, 0.0f);
    }

    void zero() {
        std::fill(g_norm1.begin(), g_norm1.end(), 0.0f);
        std::fill(W_qkv.begin(), W_qkv.end(), 0.0f);
        std::fill(conv_w.begin(), conv_w.end(), 0.0f);
        std::fill(conv_b.begin(), conv_b.end(), 0.0f);
        std::fill(W_ab.begin(), W_ab.end(), 0.0f);
        std::fill(b_ab.begin(), b_ab.end(), 0.0f);
        std::fill(g_onorm.begin(), g_onorm.end(), 0.0f);
        std::fill(W_g.begin(), W_g.end(), 0.0f);
        std::fill(W_o.begin(), W_o.end(), 0.0f);
        std::fill(g_norm2.begin(), g_norm2.end(), 0.0f);
        std::fill(W_gate.begin(), W_gate.end(), 0.0f);
        std::fill(W_up.begin(), W_up.end(), 0.0f);
        std::fill(W_down.begin(), W_down.end(), 0.0f);
    }
};

// Strictly O(1) memory state for arbitrary context length:
// per-layer short causal conv buffer + multi-head associative DeltaNet matrices S.
struct GDNState {
    int num_layers  = 0;
    int d_model     = 0;
    int num_heads   = 0;
    int head_dim    = 0;
    int conv_kernel = 0;

    // [L][3*D * (K-1)]
    std::vector<std::vector<float>> conv_buf;
    // [L][H * d_h * d_h]
    std::vector<std::vector<float>> S;

    void init(const GDNConfig& cfg) {
        num_layers  = cfg.num_layers;
        d_model     = cfg.d_model;
        num_heads   = cfg.num_heads;
        head_dim    = cfg.head_dim();
        conv_kernel = cfg.conv_kernel;

        size_t conv_sz = static_cast<size_t>(3 * d_model) * static_cast<size_t>(std::max(0, conv_kernel - 1));
        size_t s_sz    = static_cast<size_t>(num_heads) * static_cast<size_t>(head_dim) * static_cast<size_t>(head_dim);
        conv_buf.assign(static_cast<size_t>(num_layers), std::vector<float>(conv_sz, 0.0f));
        S.assign(static_cast<size_t>(num_layers), std::vector<float>(s_sz, 0.0f));
    }

    void reset() {
        for (auto& buf : conv_buf) std::fill(buf.begin(), buf.end(), 0.0f);
        for (auto& mat : S) std::fill(mat.begin(), mat.end(), 0.0f);
    }

    size_t memory_bytes() const {
        size_t total = 0;
        for (const auto& buf : conv_buf) total += buf.size() * sizeof(float);
        for (const auto& mat : S) total += mat.size() * sizeof(float);
        return total;
    }
};

struct GDNModel {
    static constexpr float L2_NORM_EPS = 1e-6f;

    struct InferScratch {
        std::vector<float> x;
        std::vector<float> u1;
        std::vector<float> qkv_raw;
        std::vector<float> qkv_act;
        std::vector<float> ab_pre;
        std::vector<float> o_raw;
        std::vector<float> o_norm;
        std::vector<float> z_pre;
        std::vector<float> o_gated;
        std::vector<float> u2;
        std::vector<float> mid;
        std::vector<float> y_norm;
        std::vector<float> logits;
        std::vector<float> pred_tmp;

        void init(const GDNConfig& cfg) {
            int D = cfg.d_model;
            int H = cfg.num_heads;
            int F = cfg.d_ff;
            int V = cfg.vocab_size;
            x.resize(static_cast<size_t>(D));
            u1.resize(static_cast<size_t>(D));
            qkv_raw.resize(static_cast<size_t>(3 * D));
            qkv_act.resize(static_cast<size_t>(3 * D));
            ab_pre.resize(static_cast<size_t>(2 * H));
            o_raw.resize(static_cast<size_t>(D));
            o_norm.resize(static_cast<size_t>(D));
            z_pre.resize(static_cast<size_t>(D));
            o_gated.resize(static_cast<size_t>(D));
            u2.resize(static_cast<size_t>(D));
            mid.resize(static_cast<size_t>(F));
            y_norm.resize(static_cast<size_t>(D));
            logits.resize(static_cast<size_t>(V));
            pred_tmp.resize(static_cast<size_t>(cfg.head_dim()));
        }
    };

    struct LayerSeqCache {
        std::vector<float> x_in;          // [T x D]
        std::vector<float> u1;            // [T x D]
        std::vector<float> inv_rms1;      // [T]
        std::vector<float> conv_buf_init; // [3*D x (K-1)]
        std::vector<float> qkv_raw;       // [T x 3*D]
        std::vector<float> conv_out;      // [T x 3*D]
        std::vector<float> qkv_act;       // [T x 3*D]
        std::vector<float> q_norm;        // [T x H]
        std::vector<float> k_norm;        // [T x H]
        std::vector<float> q_unit;        // [T x D]
        std::vector<float> k_unit;        // [T x D]
        std::vector<float> alpha;         // [T x H]
        std::vector<float> beta;          // [T x H]
        std::vector<float> S_hist;        // [T x H x d_h x d_h] (stores S_prev before each step t)
        std::vector<float> err_hist;      // [T x D]
        std::vector<float> o_raw;         // [T x D]
        std::vector<float> inv_rms_o;     // [T x H]
        std::vector<float> o_norm;        // [T x D]
        std::vector<float> z_pre;         // [T x D]
        std::vector<float> o_gated;       // [T x D]
        std::vector<float> x_mid;         // [T x D]
        std::vector<float> u2;            // [T x D]
        std::vector<float> inv_rms2;      // [T]
        std::vector<float> gate;          // [T x F]
        std::vector<float> up;            // [T x F]
        std::vector<float> mid;           // [T x F]

        void init(const GDNConfig& cfg, int T) {
            int D  = cfg.d_model;
            int H  = cfg.num_heads;
            int dh = cfg.head_dim();
            int F  = cfg.d_ff;
            int K  = cfg.conv_kernel;
            size_t t_sz = static_cast<size_t>(T);
            x_in.resize(t_sz * D);
            u1.resize(t_sz * D);
            inv_rms1.resize(t_sz);
            conv_buf_init.resize(static_cast<size_t>(3 * D) * static_cast<size_t>(std::max(0, K - 1)));
            qkv_raw.resize(t_sz * 3 * D);
            conv_out.resize(t_sz * 3 * D);
            qkv_act.resize(t_sz * 3 * D);
            q_norm.resize(t_sz * H);
            k_norm.resize(t_sz * H);
            q_unit.resize(t_sz * D);
            k_unit.resize(t_sz * D);
            alpha.resize(t_sz * H);
            beta.resize(t_sz * H);
            S_hist.resize(t_sz * H * dh * dh);
            err_hist.resize(t_sz * D);
            o_raw.resize(t_sz * D);
            inv_rms_o.resize(t_sz * H);
            o_norm.resize(t_sz * D);
            z_pre.resize(t_sz * D);
            o_gated.resize(t_sz * D);
            x_mid.resize(t_sz * D);
            u2.resize(t_sz * D);
            inv_rms2.resize(t_sz);
            gate.resize(t_sz * F);
            up.resize(t_sz * F);
            mid.resize(t_sz * F);
        }
    };

    struct CpuGrads {
        std::vector<float> embed;
        std::vector<GDNLayerGrads> layers;
        std::vector<float> g_final;
        std::vector<float> W_head;

        void init(const GDNConfig& cfg) {
            embed.assign(static_cast<size_t>(cfg.vocab_size) * cfg.d_model, 0.0f);
            layers.resize(static_cast<size_t>(cfg.num_layers));
            for (auto& blk : layers) blk.init(cfg);
            g_final.assign(static_cast<size_t>(cfg.d_model), 0.0f);
            if (!cfg.tie_weights) {
                W_head.assign(static_cast<size_t>(cfg.vocab_size) * cfg.d_model, 0.0f);
            } else {
                W_head.clear();
            }
        }

        void zero() {
            std::fill(embed.begin(), embed.end(), 0.0f);
            for (auto& blk : layers) blk.zero();
            std::fill(g_final.begin(), g_final.end(), 0.0f);
            std::fill(W_head.begin(), W_head.end(), 0.0f);
        }
    };

    struct CpuBpttWorkspace {
        int batch_size  = 0;
        int seq_len     = 0;
        int start_limit = 0;
        int end_limit   = 0;

        std::vector<int> cursors;
        std::vector<GDNState> states;
        std::vector<std::vector<LayerSeqCache>> caches; // [B][L]
        std::vector<std::vector<float>> x_final;        // [B][T x D]
        std::vector<std::vector<float>> inv_rms_final;  // [B][T]
        std::vector<std::vector<float>> y_norm;         // [B][T x D]
        std::vector<std::vector<float>> logits;         // [B][T x V]
        std::vector<std::vector<int32_t>> seq_in;       // [B][T]
        std::vector<std::vector<int32_t>> seq_tgt;      // [B][T]
        std::vector<std::vector<uint8_t>> seq_rst;      // [B][T]
        std::vector<std::vector<uint8_t>> seq_msk;      // [B][T]

        CpuGrads grads;
        std::vector<CpuGrads> thread_grads;

        void init(const GDNConfig& cfg, int num_threads, int batch, int T,
                  int train_start, int train_end, uint64_t seed, int64_t consumed = 0)
        {
            batch_size  = std::max(1, batch);
            seq_len     = std::max(1, T);
            start_limit = train_start;
            end_limit   = train_end;

            cursors.resize(static_cast<size_t>(batch_size));
            states.resize(static_cast<size_t>(batch_size));
            caches.resize(static_cast<size_t>(batch_size));
            x_final.resize(static_cast<size_t>(batch_size));
            inv_rms_final.resize(static_cast<size_t>(batch_size));
            y_norm.resize(static_cast<size_t>(batch_size));
            logits.resize(static_cast<size_t>(batch_size));
            seq_in.resize(static_cast<size_t>(batch_size));
            seq_tgt.resize(static_cast<size_t>(batch_size));
            seq_rst.resize(static_cast<size_t>(batch_size));
            seq_msk.resize(static_cast<size_t>(batch_size));

            cursors = stream_positions(start_limit, end_limit, batch_size, seed, consumed);
            for (int b = 0; b < batch_size; ++b) {
                states[static_cast<size_t>(b)].init(cfg);
                caches[static_cast<size_t>(b)].resize(static_cast<size_t>(cfg.num_layers));
                for (int l = 0; l < cfg.num_layers; ++l) {
                    caches[static_cast<size_t>(b)][static_cast<size_t>(l)].init(cfg, seq_len);
                }
                x_final[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len) * cfg.d_model);
                inv_rms_final[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len));
                y_norm[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len) * cfg.d_model);
                logits[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len) * cfg.vocab_size);
                seq_in[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len));
                seq_tgt[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len));
                seq_rst[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len));
                seq_msk[static_cast<size_t>(b)].resize(static_cast<size_t>(seq_len));
            }

            grads.init(cfg);
            int nt = std::max(1, num_threads);
            thread_grads.resize(static_cast<size_t>(nt));
            for (auto& tg : thread_grads) tg.init(cfg);
        }
    };

    GDNConfig cfg;
    std::vector<float> embed;   // [V x D]
    std::vector<GDNLayer> layers;
    std::vector<float> g_final; // [D]
    std::vector<float> W_head;  // [V x D] if !tie_weights else empty

    // CPU AdamW moments
    std::vector<float> m_embed, v_embed;
    std::vector<float> mg_final, vg_final;
    std::vector<float> mW_head, vW_head;
    int64_t t_adam = 0;
    bool optimizer_state_loaded = false;

    size_t param_count() const {
        size_t total = embed.size() + g_final.size() + W_head.size();
        for (const auto& blk : layers) {
            total += blk.g_norm1.size() + blk.W_qkv.size() + blk.conv_w.size() + blk.conv_b.size()
                   + blk.W_ab.size() + blk.b_ab.size() + blk.g_onorm.size()
                   + blk.W_g.size() + blk.W_o.size() + blk.g_norm2.size()
                   + blk.W_gate.size() + blk.W_up.size() + blk.W_down.size();
        }
        return total;
    }

    size_t state_bytes() const {
        size_t conv_sz = static_cast<size_t>(3 * cfg.d_model) * static_cast<size_t>(std::max(0, cfg.conv_kernel - 1));
        size_t s_sz    = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim()) * static_cast<size_t>(cfg.head_dim());
        return static_cast<size_t>(cfg.num_layers) * (conv_sz + s_sz) * sizeof(float);
    }

    void reset_optimizer() {
        m_embed.assign(embed.size(), 0.0f);   v_embed.assign(embed.size(), 0.0f);
        mg_final.assign(g_final.size(), 0.0f); vg_final.assign(g_final.size(), 0.0f);
        mW_head.assign(W_head.size(), 0.0f);  vW_head.assign(W_head.size(), 0.0f);
        for (auto& blk : layers) blk.reset_optimizer();
        t_adam = 0;
    }

    static inline float sigmoid_f(float x) {
        return 1.0f / (1.0f + std::exp(-x));
    }

    static inline float silu_f(float x) {
        return x / (1.0f + std::exp(-x));
    }

    static inline float silu_deriv_f(float x) {
        float s = 1.0f / (1.0f + std::exp(-x));
        return s * (1.0f + x * (1.0f - s));
    }

    static inline float rmsnorm_forward(
        const float* x, const float* g, float* y, int n, float eps)
    {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv_rms * g[i];
        return inv_rms;
    }

    static inline void rmsnorm_backward(
        const float* x, float inv_rms, const float* g,
        const float* dy, float* dx, float* gg, int n)
    {
        double dot = 0.0;
        for (int i = 0; i < n; ++i) {
            float x_hat = x[i] * inv_rms;
            gg[i] += dy[i] * x_hat;
            dot += static_cast<double>(dy[i] * g[i]) * static_cast<double>(x_hat);
        }
        float mean_dot = static_cast<float>(dot / static_cast<double>(n));
        for (int i = 0; i < n; ++i) {
            float x_hat = x[i] * inv_rms;
            dx[i] = inv_rms * (dy[i] * g[i] - x_hat * mean_dot);
        }
    }

    void init_weights(RNG& rng) {
        cfg.validate();
        int V  = cfg.vocab_size;
        int D  = cfg.d_model;
        int H  = cfg.num_heads;
        int L  = cfg.num_layers;
        int F  = cfg.d_ff;
        int K  = cfg.conv_kernel;

        auto rand_normal = [&]() -> float {
            float u1 = std::max(1e-7f, rng.f32());
            float u2 = rng.f32();
            return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
        };

        auto fill_normal = [&](std::vector<float>& vec, size_t n, float stddev) {
            vec.resize(n);
            for (float& val : vec) val = rand_normal() * stddev;
        };

        float base_std  = 0.02f;
        float resid_std = base_std / std::sqrt(2.0f * static_cast<float>(std::max(1, L)));

        fill_normal(embed, static_cast<size_t>(V) * D, base_std);
        g_final.assign(static_cast<size_t>(D), 1.0f);
        if (!cfg.tie_weights) {
            fill_normal(W_head, static_cast<size_t>(V) * D, base_std);
        } else {
            W_head.clear();
        }

        layers.resize(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            auto& blk = layers[static_cast<size_t>(l)];
            blk.g_norm1.assign(static_cast<size_t>(D), 1.0f);
            fill_normal(blk.W_qkv, static_cast<size_t>(3 * D) * D, base_std);

            // Causal depthwise conv initialized near identity at current tap (K-1)
            blk.conv_w.assign(static_cast<size_t>(3 * D) * K, 0.0f);
            for (int c = 0; c < 3 * D; ++c) {
                blk.conv_w[static_cast<size_t>(c) * K + (K - 1)] = 1.0f;
            }
            blk.conv_b.assign(static_cast<size_t>(3 * D), 0.0f);

            fill_normal(blk.W_ab, static_cast<size_t>(2 * H) * D, 0.01f);
            blk.b_ab.resize(static_cast<size_t>(2 * H));
            // Multi-scale initial decay horizons across heads: tau from 4 to 2048 tokens
            for (int h = 0; h < H; ++h) {
                double frac = (H > 1) ? (static_cast<double>(h) / static_cast<double>(H - 1)) : 0.5;
                double tau = 4.0 * std::pow(512.0, frac);
                double alpha0 = std::exp(-1.0 / tau);
                double logit_a = std::log(alpha0 / (1.0 - alpha0));
                blk.b_ab[static_cast<size_t>(h)] = static_cast<float>(logit_a);
                blk.b_ab[static_cast<size_t>(H + h)] = -1.0f; // initial beta ~ 0.27
            }

            blk.g_onorm.assign(static_cast<size_t>(D), 1.0f);
            fill_normal(blk.W_g, static_cast<size_t>(D) * D, base_std);
            fill_normal(blk.W_o, static_cast<size_t>(D) * D, resid_std);

            blk.g_norm2.assign(static_cast<size_t>(D), 1.0f);
            fill_normal(blk.W_gate, static_cast<size_t>(F) * D, base_std);
            fill_normal(blk.W_up,   static_cast<size_t>(F) * D, base_std);
            fill_normal(blk.W_down, static_cast<size_t>(D) * F, resid_std);
        }
        t_adam = 0;
    }

    // Advances O(1) state through all L layers for one token and computes logits if compute_logits=true.
    void forward_token(
        int32_t tok_id,
        GDNState& state,
        InferScratch& sc,
        bool compute_logits,
        ThreadPool* pool = nullptr) const
    {
        int V  = cfg.vocab_size;
        int D  = cfg.d_model;
        int H  = cfg.num_heads;
        int dh = cfg.head_dim();
        int L  = cfg.num_layers;
        int F  = cfg.d_ff;
        int K  = cfg.conv_kernel;

        if (tok_id < 0 || tok_id >= V) tok_id = 0;
        std::memcpy(sc.x.data(), &embed[static_cast<size_t>(tok_id) * D], static_cast<size_t>(D) * sizeof(float));

        bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(D) * F >= 65536);

        for (int l = 0; l < L; ++l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            rmsnorm_forward(sc.x.data(), blk.g_norm1.data(), sc.u1.data(), D, cfg.norm_eps);

            // W_qkv @ u1 and W_g @ u1
            if (use_pool) {
                pool->parallel_for(0, 4 * D, [&](int64_t idx) {
                    if (idx < 3 * D) {
                        const float* w = &blk.W_qkv[static_cast<size_t>(idx) * D];
                        float sum = 0.0f;
                        for (int c = 0; c < D; ++c) sum += w[c] * sc.u1[static_cast<size_t>(c)];
                        sc.qkv_raw[static_cast<size_t>(idx)] = sum;
                    } else {
                        int r = static_cast<int>(idx - 3 * D);
                        const float* w = &blk.W_g[static_cast<size_t>(r) * D];
                        float sum = 0.0f;
                        for (int c = 0; c < D; ++c) sum += w[c] * sc.u1[static_cast<size_t>(c)];
                        sc.z_pre[static_cast<size_t>(r)] = sum;
                    }
                }, 32);
            } else {
                for (int r = 0; r < 3 * D; ++r) {
                    const float* w = &blk.W_qkv[static_cast<size_t>(r) * D];
                    float sum = 0.0f;
                    for (int c = 0; c < D; ++c) sum += w[c] * sc.u1[static_cast<size_t>(c)];
                    sc.qkv_raw[static_cast<size_t>(r)] = sum;
                }
                for (int r = 0; r < D; ++r) {
                    const float* w = &blk.W_g[static_cast<size_t>(r) * D];
                    float sum = 0.0f;
                    for (int c = 0; c < D; ++c) sum += w[c] * sc.u1[static_cast<size_t>(c)];
                    sc.z_pre[static_cast<size_t>(r)] = sum;
                }
            }

            // W_ab @ u1 + b_ab
            for (int r = 0; r < 2 * H; ++r) {
                const float* w = &blk.W_ab[static_cast<size_t>(r) * D];
                float sum = blk.b_ab[static_cast<size_t>(r)];
                for (int c = 0; c < D; ++c) sum += w[c] * sc.u1[static_cast<size_t>(c)];
                sc.ab_pre[static_cast<size_t>(r)] = sum;
            }

            // Depthwise causal Conv1d + SiLU
            float* cbuf = state.conv_buf[static_cast<size_t>(l)].data();
            int km1 = K - 1;
            for (int c = 0; c < 3 * D; ++c) {
                const float* cw = &blk.conv_w[static_cast<size_t>(c) * K];
                float val = blk.conv_b[static_cast<size_t>(c)];
                float cur = sc.qkv_raw[static_cast<size_t>(c)];
                if (km1 > 0) {
                    float* hist = cbuf + static_cast<size_t>(c) * km1;
                    for (int tap = 0; tap < km1; ++tap) val += cw[tap] * hist[tap];
                    val += cw[km1] * cur;
                    for (int tap = 0; tap < km1 - 1; ++tap) hist[tap] = hist[tap + 1];
                    hist[km1 - 1] = cur;
                } else {
                    val += cw[0] * cur;
                }
                sc.qkv_act[static_cast<size_t>(c)] = silu_f(val);
            }

            // Multi-head Gated DeltaNet step + per-head RMSNorm + SiLU gate
            auto run_head = [&](int h) {
                const float* q_in = &sc.qkv_act[static_cast<size_t>(h) * dh];
                const float* k_in = &sc.qkv_act[static_cast<size_t>(D + h * dh)];
                const float* v_in = &sc.qkv_act[static_cast<size_t>(2 * D + h * dh)];

                float q_sq = L2_NORM_EPS, k_sq = L2_NORM_EPS;
                for (int i = 0; i < dh; ++i) {
                    q_sq += q_in[i] * q_in[i];
                    k_sq += k_in[i] * k_in[i];
                }
                float inv_q = 1.0f / std::sqrt(q_sq);
                float inv_k = 1.0f / std::sqrt(k_sq);

                float alpha = sigmoid_f(sc.ab_pre[static_cast<size_t>(h)]);
                float beta  = sigmoid_f(sc.ab_pre[static_cast<size_t>(H + h)]);

                float* S_h = &state.S[static_cast<size_t>(l)][static_cast<size_t>(h) * dh * dh];
                float* o_h = &sc.o_raw[static_cast<size_t>(h) * dh];

                for (int row = 0; row < dh; ++row) {
                    float* s_row = S_h + static_cast<size_t>(row) * dh;
                    float pred = 0.0f;
                    for (int col = 0; col < dh; ++col) {
                        float s_dec = alpha * s_row[col];
                        s_row[col] = s_dec;
                        pred += s_dec * (k_in[col] * inv_k);
                    }
                    float coeff = beta * (v_in[row] - pred);
                    float out_val = 0.0f;
                    for (int col = 0; col < dh; ++col) {
                        float s_new = s_row[col] + coeff * (k_in[col] * inv_k);
                        s_row[col] = s_new;
                        out_val += s_new * (q_in[col] * inv_q);
                    }
                    o_h[row] = out_val;
                }

                float* on_h = &sc.o_norm[static_cast<size_t>(h) * dh];
                rmsnorm_forward(o_h, &blk.g_onorm[static_cast<size_t>(h) * dh], on_h, dh, cfg.norm_eps);
                for (int i = 0; i < dh; ++i) {
                    size_t idx = static_cast<size_t>(h) * dh + i;
                    sc.o_gated[idx] = on_h[i] * silu_f(sc.z_pre[idx]);
                }
            };

            if (use_pool && H >= 4) {
                pool->parallel_for(0, H, [&](int64_t h) { run_head(static_cast<int>(h)); }, 1);
            } else {
                for (int h = 0; h < H; ++h) run_head(h);
            }

            // Output projection + residual: x += W_o @ o_gated
            if (use_pool) {
                pool->parallel_for(0, D, [&](int64_t r) {
                    const float* w = &blk.W_o[static_cast<size_t>(r) * D];
                    float sum = 0.0f;
                    for (int c = 0; c < D; ++c) sum += w[c] * sc.o_gated[static_cast<size_t>(c)];
                    sc.x[static_cast<size_t>(r)] += sum;
                }, 32);
            } else {
                for (int r = 0; r < D; ++r) {
                    const float* w = &blk.W_o[static_cast<size_t>(r) * D];
                    float sum = 0.0f;
                    for (int c = 0; c < D; ++c) sum += w[c] * sc.o_gated[static_cast<size_t>(c)];
                    sc.x[static_cast<size_t>(r)] += sum;
                }
            }

            // SwiGLU FFN: x += W_down @ (SiLU(W_gate @ u2) * (W_up @ u2))
            rmsnorm_forward(sc.x.data(), blk.g_norm2.data(), sc.u2.data(), D, cfg.norm_eps);
            if (use_pool) {
                pool->parallel_for(0, F, [&](int64_t f) {
                    const float* wg = &blk.W_gate[static_cast<size_t>(f) * D];
                    const float* wu = &blk.W_up[static_cast<size_t>(f) * D];
                    float sg = 0.0f, su = 0.0f;
                    for (int c = 0; c < D; ++c) {
                        float uv = sc.u2[static_cast<size_t>(c)];
                        sg += wg[c] * uv;
                        su += wu[c] * uv;
                    }
                    sc.mid[static_cast<size_t>(f)] = silu_f(sg) * su;
                }, 32);
                pool->parallel_for(0, D, [&](int64_t r) {
                    const float* wd = &blk.W_down[static_cast<size_t>(r) * F];
                    float sum = 0.0f;
                    for (int f = 0; f < F; ++f) sum += wd[f] * sc.mid[static_cast<size_t>(f)];
                    sc.x[static_cast<size_t>(r)] += sum;
                }, 32);
            } else {
                for (int f = 0; f < F; ++f) {
                    const float* wg = &blk.W_gate[static_cast<size_t>(f) * D];
                    const float* wu = &blk.W_up[static_cast<size_t>(f) * D];
                    float sg = 0.0f, su = 0.0f;
                    for (int c = 0; c < D; ++c) {
                        float uv = sc.u2[static_cast<size_t>(c)];
                        sg += wg[c] * uv;
                        su += wu[c] * uv;
                    }
                    sc.mid[static_cast<size_t>(f)] = silu_f(sg) * su;
                }
                for (int r = 0; r < D; ++r) {
                    const float* wd = &blk.W_down[static_cast<size_t>(r) * F];
                    float sum = 0.0f;
                    for (int f = 0; f < F; ++f) sum += wd[f] * sc.mid[static_cast<size_t>(f)];
                    sc.x[static_cast<size_t>(r)] += sum;
                }
            }
        }

        if (!compute_logits) return;

        rmsnorm_forward(sc.x.data(), g_final.data(), sc.y_norm.data(), D, cfg.norm_eps);
        const float* head_w = cfg.tie_weights ? embed.data() : W_head.data();
        if (use_pool) {
            pool->parallel_for(0, V, [&](int64_t v) {
                const float* wh = head_w + static_cast<size_t>(v) * D;
                float sum = 0.0f;
                for (int c = 0; c < D; ++c) sum += wh[c] * sc.y_norm[static_cast<size_t>(c)];
                sc.logits[static_cast<size_t>(v)] = sum;
            }, 64);
        } else {
            for (int v = 0; v < V; ++v) {
                const float* wh = head_w + static_cast<size_t>(v) * D;
                float sum = 0.0f;
                for (int c = 0; c < D; ++c) sum += wh[c] * sc.y_norm[static_cast<size_t>(c)];
                sc.logits[static_cast<size_t>(v)] = sum;
            }
        }
    }

    int step_and_predict(
        int32_t tok_id,
        GDNState& state,
        InferScratch& sc,
        const SamplingConfig& sampling,
        const std::vector<int32_t>* recent_tokens,
        RNG* rng,
        ThreadPool* pool = nullptr) const
    {
        forward_token(tok_id, state, sc, true, pool);
        return sample_from_logits(sc.logits.data(), cfg.vocab_size, sampling, recent_tokens, rng);
    }

    void feed_token_only(
        int32_t tok_id,
        GDNState& state,
        InferScratch& sc,
        ThreadPool* pool = nullptr) const
    {
        forward_token(tok_id, state, sc, false, pool);
    }

    // Exact chunked BPTT forward + backward for a single stream of length T.
    // Returns (sum_loss, active_tokens) and accumulates gradients into `g` (scaled by `grad_scale`).
    std::pair<double, int64_t> forward_backward_stream(
        const int32_t* in_toks,
        const int32_t* tgt_toks,
        const uint8_t* rst_flags,
        const uint8_t* msk_flags,
        int T,
        GDNState& state,
        std::vector<LayerSeqCache>& cache,
        std::vector<float>& x_final,
        std::vector<float>& inv_rms_final,
        std::vector<float>& y_norm,
        std::vector<float>& logits,
        CpuGrads& g,
        float grad_scale,
        bool do_backward) const
    {
        int V  = cfg.vocab_size;
        int D  = cfg.d_model;
        int H  = cfg.num_heads;
        int dh = cfg.head_dim();
        int L  = cfg.num_layers;
        int F  = cfg.d_ff;
        int K  = cfg.conv_kernel;
        int km1 = K - 1;

        // 1. Token embeddings -> layer 0 x_in
        for (int t = 0; t < T; ++t) {
            int32_t tok = in_toks[t];
            if (tok < 0 || tok >= V) tok = 0;
            std::memcpy(&cache[0].x_in[static_cast<size_t>(t) * D],
                        &embed[static_cast<size_t>(tok) * D],
                        static_cast<size_t>(D) * sizeof(float));
        }

        // 2. Forward through all L layers
        for (int l = 0; l < L; ++l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            auto& lc = cache[static_cast<size_t>(l)];
            float* next_x = (l + 1 < L) ? cache[static_cast<size_t>(l + 1)].x_in.data() : x_final.data();

            if (km1 > 0) {
                std::memcpy(lc.conv_buf_init.data(),
                            state.conv_buf[static_cast<size_t>(l)].data(),
                            lc.conv_buf_init.size() * sizeof(float));
            }

            float* cbuf = state.conv_buf[static_cast<size_t>(l)].data();
            float* S_cur = state.S[static_cast<size_t>(l)].data();

            for (int t = 0; t < T; ++t) {
                if (rst_flags && rst_flags[t]) {
                    if (km1 > 0) std::fill(cbuf, cbuf + static_cast<size_t>(3 * D) * km1, 0.0f);
                    std::fill(S_cur, S_cur + static_cast<size_t>(H) * dh * dh, 0.0f);
                }

                const float* xin_t = &lc.x_in[static_cast<size_t>(t) * D];
                float* u1_t = &lc.u1[static_cast<size_t>(t) * D];
                lc.inv_rms1[static_cast<size_t>(t)] =
                    rmsnorm_forward(xin_t, blk.g_norm1.data(), u1_t, D, cfg.norm_eps);

                // qkv_raw[t] = W_qkv @ u1_t
                float* qkv_r = &lc.qkv_raw[static_cast<size_t>(t) * 3 * D];
                for (int r = 0; r < 3 * D; ++r) {
                    const float* w = &blk.W_qkv[static_cast<size_t>(r) * D];
                    float sum = 0.0f;
                    for (int c = 0; c < D; ++c) sum += w[c] * u1_t[c];
                    qkv_r[r] = sum;
                }

                // Causal Conv1d + SiLU
                float* cout_t = &lc.conv_out[static_cast<size_t>(t) * 3 * D];
                float* qact_t = &lc.qkv_act[static_cast<size_t>(t) * 3 * D];
                for (int c = 0; c < 3 * D; ++c) {
                    const float* cw = &blk.conv_w[static_cast<size_t>(c) * K];
                    float val = blk.conv_b[static_cast<size_t>(c)];
                    if (km1 > 0) {
                        float* hist = cbuf + static_cast<size_t>(c) * km1;
                        for (int tap = 0; tap < km1; ++tap) val += cw[tap] * hist[tap];
                        val += cw[km1] * qkv_r[c];
                        for (int tap = 0; tap < km1 - 1; ++tap) hist[tap] = hist[tap + 1];
                        hist[km1 - 1] = qkv_r[c];
                    } else {
                        val += cw[0] * qkv_r[c];
                    }
                    cout_t[c] = val;
                    qact_t[c] = silu_f(val);
                }

                // alpha, beta
                float* a_t = &lc.alpha[static_cast<size_t>(t) * H];
                float* b_t = &lc.beta[static_cast<size_t>(t) * H];
                for (int h = 0; h < H; ++h) {
                    const float* wa = &blk.W_ab[static_cast<size_t>(h) * D];
                    const float* wb = &blk.W_ab[static_cast<size_t>(H + h) * D];
                    float sa = blk.b_ab[static_cast<size_t>(h)];
                    float sb = blk.b_ab[static_cast<size_t>(H + h)];
                    for (int c = 0; c < D; ++c) {
                        sa += wa[c] * u1_t[c];
                        sb += wb[c] * u1_t[c];
                    }
                    a_t[h] = sigmoid_f(sa);
                    b_t[h] = sigmoid_f(sb);
                }

                // Save S_prev before update for backward
                if (do_backward) {
                    std::memcpy(&lc.S_hist[static_cast<size_t>(t) * H * dh * dh],
                                S_cur,
                                static_cast<size_t>(H) * dh * dh * sizeof(float));
                }

                // Per-head L2 norm + Gated DeltaNet recurrence + per-head RMSNorm
                float* qu_t  = &lc.q_unit[static_cast<size_t>(t) * D];
                float* ku_t  = &lc.k_unit[static_cast<size_t>(t) * D];
                float* qn_t  = &lc.q_norm[static_cast<size_t>(t) * H];
                float* kn_t  = &lc.k_norm[static_cast<size_t>(t) * H];
                float* err_t = &lc.err_hist[static_cast<size_t>(t) * D];
                float* or_t  = &lc.o_raw[static_cast<size_t>(t) * D];
                float* on_t  = &lc.o_norm[static_cast<size_t>(t) * D];
                float* io_t  = &lc.inv_rms_o[static_cast<size_t>(t) * H];

                for (int h = 0; h < H; ++h) {
                    const float* q_in = qact_t + static_cast<size_t>(h) * dh;
                    const float* k_in = qact_t + static_cast<size_t>(D + h * dh);
                    const float* v_in = qact_t + static_cast<size_t>(2 * D + h * dh);
                    float* qh = qu_t + static_cast<size_t>(h) * dh;
                    float* kh = ku_t + static_cast<size_t>(h) * dh;

                    float q_sq = L2_NORM_EPS, k_sq = L2_NORM_EPS;
                    for (int i = 0; i < dh; ++i) {
                        q_sq += q_in[i] * q_in[i];
                        k_sq += k_in[i] * k_in[i];
                    }
                    float rq = std::sqrt(q_sq);
                    float rk = std::sqrt(k_sq);
                    qn_t[h] = rq;
                    kn_t[h] = rk;
                    float inv_q = 1.0f / rq;
                    float inv_k = 1.0f / rk;
                    for (int i = 0; i < dh; ++i) {
                        qh[i] = q_in[i] * inv_q;
                        kh[i] = k_in[i] * inv_k;
                    }

                    float alpha = a_t[h];
                    float beta  = b_t[h];
                    float* S_h  = S_cur + static_cast<size_t>(h) * dh * dh;
                    float* eh   = err_t + static_cast<size_t>(h) * dh;
                    float* oh   = or_t  + static_cast<size_t>(h) * dh;

                    for (int row = 0; row < dh; ++row) {
                        float* s_row = S_h + static_cast<size_t>(row) * dh;
                        float pred = 0.0f;
                        for (int col = 0; col < dh; ++col) {
                            float sd = alpha * s_row[col];
                            s_row[col] = sd;
                            pred += sd * kh[col];
                        }
                        float err = v_in[row] - pred;
                        eh[row] = err;
                        float coeff = beta * err;
                        float out_v = 0.0f;
                        for (int col = 0; col < dh; ++col) {
                            float sn = s_row[col] + coeff * kh[col];
                            s_row[col] = sn;
                            out_v += sn * qh[col];
                        }
                        oh[row] = out_v;
                    }

                    io_t[h] = rmsnorm_forward(
                        oh, &blk.g_onorm[static_cast<size_t>(h) * dh],
                        on_t + static_cast<size_t>(h) * dh, dh, cfg.norm_eps);
                }

                // Output gate: z_pre = W_g @ u1_t, o_gated = o_norm * SiLU(z_pre)
                float* zp_t = &lc.z_pre[static_cast<size_t>(t) * D];
                float* og_t = &lc.o_gated[static_cast<size_t>(t) * D];
                for (int r = 0; r < D; ++r) {
                    const float* w = &blk.W_g[static_cast<size_t>(r) * D];
                    float sum = 0.0f;
                    for (int c = 0; c < D; ++c) sum += w[c] * u1_t[c];
                    zp_t[r] = sum;
                    og_t[r] = on_t[r] * silu_f(sum);
                }

                // x_mid = x_in + W_o @ o_gated
                float* xm_t = &lc.x_mid[static_cast<size_t>(t) * D];
                for (int r = 0; r < D; ++r) {
                    const float* w = &blk.W_o[static_cast<size_t>(r) * D];
                    float sum = xin_t[r];
                    for (int c = 0; c < D; ++c) sum += w[c] * og_t[c];
                    xm_t[r] = sum;
                }

                // SwiGLU FFN
                float* u2_t = &lc.u2[static_cast<size_t>(t) * D];
                lc.inv_rms2[static_cast<size_t>(t)] =
                    rmsnorm_forward(xm_t, blk.g_norm2.data(), u2_t, D, cfg.norm_eps);

                float* gt_t = &lc.gate[static_cast<size_t>(t) * F];
                float* up_t = &lc.up[static_cast<size_t>(t) * F];
                float* md_t = &lc.mid[static_cast<size_t>(t) * F];
                for (int f = 0; f < F; ++f) {
                    const float* wg = &blk.W_gate[static_cast<size_t>(f) * D];
                    const float* wu = &blk.W_up[static_cast<size_t>(f) * D];
                    float sg = 0.0f, su = 0.0f;
                    for (int c = 0; c < D; ++c) {
                        sg += wg[c] * u2_t[c];
                        su += wu[c] * u2_t[c];
                    }
                    gt_t[f] = sg;
                    up_t[f] = su;
                    md_t[f] = silu_f(sg) * su;
                }

                float* nx_t = next_x + static_cast<size_t>(t) * D;
                for (int r = 0; r < D; ++r) {
                    const float* wd = &blk.W_down[static_cast<size_t>(r) * F];
                    float sum = xm_t[r];
                    for (int f = 0; f < F; ++f) sum += wd[f] * md_t[f];
                    nx_t[r] = sum;
                }
            }
        }

        // 3. Final RMSNorm + Logits + Cross-Entropy Loss
        const float* head_w = cfg.tie_weights ? embed.data() : W_head.data();
        double loss_sum = 0.0;
        int64_t active_cnt = 0;
        std::vector<float> dlogits;
        if (do_backward) dlogits.assign(static_cast<size_t>(T) * V, 0.0f);

        for (int t = 0; t < T; ++t) {
            float* yn_t = &y_norm[static_cast<size_t>(t) * D];
            inv_rms_final[static_cast<size_t>(t)] =
                rmsnorm_forward(&x_final[static_cast<size_t>(t) * D], g_final.data(), yn_t, D, cfg.norm_eps);

            float* lg_t = &logits[static_cast<size_t>(t) * V];
            float max_l = -1e38f;
            for (int v = 0; v < V; ++v) {
                const float* wh = head_w + static_cast<size_t>(v) * D;
                float sum = 0.0f;
                for (int c = 0; c < D; ++c) sum += wh[c] * yn_t[c];
                lg_t[v] = sum;
                if (sum > max_l) max_l = sum;
            }

            bool active = (!msk_flags || msk_flags[t] != 0);
            if (!active) continue;

            double sum_exp = 0.0;
            for (int v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(lg_t[v] - max_l));
            int32_t tgt = tgt_toks[t];
            if (tgt < 0 || tgt >= V) tgt = 0;
            double loss_t = (static_cast<double>(max_l) + std::log(sum_exp)) - static_cast<double>(lg_t[tgt]);
            loss_sum += loss_t;
            active_cnt++;

            if (do_backward) {
                float* dlg_t = &dlogits[static_cast<size_t>(t) * V];
                double inv_se = 1.0 / sum_exp;
                for (int v = 0; v < V; ++v) {
                    double p = std::exp(static_cast<double>(lg_t[v] - max_l)) * inv_se;
                    dlg_t[v] = static_cast<float>(p) * grad_scale;
                }
                dlg_t[tgt] -= grad_scale;
            }
        }

        if (!do_backward) return {loss_sum, active_cnt};

        // 4. Backward: Head + Final RMSNorm
        std::vector<float> dx_seq(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> dy_tmp(static_cast<size_t>(D));
        float* g_head_w = cfg.tie_weights ? g.embed.data() : g.W_head.data();

        for (int t = 0; t < T; ++t) {
            if (msk_flags && msk_flags[t] == 0) continue;
            const float* dlg_t = &dlogits[static_cast<size_t>(t) * V];
            const float* yn_t  = &y_norm[static_cast<size_t>(t) * D];
            std::fill(dy_tmp.begin(), dy_tmp.end(), 0.0f);
            for (int v = 0; v < V; ++v) {
                float dl = dlg_t[v];
                const float* wh = head_w + static_cast<size_t>(v) * D;
                float* gwh = g_head_w + static_cast<size_t>(v) * D;
                for (int c = 0; c < D; ++c) {
                    gwh[c] += dl * yn_t[c];
                    dy_tmp[c] += dl * wh[c];
                }
            }
            rmsnorm_backward(
                &x_final[static_cast<size_t>(t) * D], inv_rms_final[static_cast<size_t>(t)],
                g_final.data(), dy_tmp.data(), &dx_seq[static_cast<size_t>(t) * D],
                g.g_final.data(), D);
        }

        // 5. Backward through all L layers (reverse order)
        std::vector<float> du2(static_cast<size_t>(D));
        std::vector<float> dmid(static_cast<size_t>(F));
        std::vector<float> dgate(static_cast<size_t>(F));
        std::vector<float> dup(static_cast<size_t>(F));
        std::vector<float> dx_branch(static_cast<size_t>(D));
        std::vector<float> dog(static_cast<size_t>(D));
        std::vector<float> don_seq(static_cast<size_t>(T) * D);
        std::vector<float> dzp_seq(static_cast<size_t>(T) * D);
        std::vector<float> dor_seq(static_cast<size_t>(T) * D);
        std::vector<float> dq_unit_seq(static_cast<size_t>(T) * D);
        std::vector<float> dk_unit_seq(static_cast<size_t>(T) * D);
        std::vector<float> dv_seq(static_cast<size_t>(T) * D);
        std::vector<float> dalpha_seq(static_cast<size_t>(T) * H);
        std::vector<float> dbeta_seq(static_cast<size_t>(T) * H);
        std::vector<float> dconv_out_seq(static_cast<size_t>(T) * 3 * D);
        std::vector<float> dqkv_raw(static_cast<size_t>(3 * D));
        std::vector<float> du1(static_cast<size_t>(D));
        std::vector<float> dS(static_cast<size_t>(H) * dh * dh);
        std::vector<float> u_k(static_cast<size_t>(dh));

        for (int l = L - 1; l >= 0; --l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            auto& gb = g.layers[static_cast<size_t>(l)];
            const auto& lc = cache[static_cast<size_t>(l)];

            // 5a. SwiGLU FFN backward + Output projection + Output gate + Head RMSNorm backward
            for (int t = 0; t < T; ++t) {
                float* dx_t = &dx_seq[static_cast<size_t>(t) * D];
                const float* md_t = &lc.mid[static_cast<size_t>(t) * F];
                const float* gt_t = &lc.gate[static_cast<size_t>(t) * F];
                const float* up_t = &lc.up[static_cast<size_t>(t) * F];
                const float* u2_t = &lc.u2[static_cast<size_t>(t) * D];

                std::fill(dmid.begin(), dmid.end(), 0.0f);
                for (int r = 0; r < D; ++r) {
                    float dxr = dx_t[r];
                    const float* wd = &blk.W_down[static_cast<size_t>(r) * F];
                    float* gwd = &gb.W_down[static_cast<size_t>(r) * F];
                    for (int f = 0; f < F; ++f) {
                        gwd[f] += dxr * md_t[f];
                        dmid[f] += dxr * wd[f];
                    }
                }

                for (int f = 0; f < F; ++f) {
                    float dm = dmid[f];
                    float sg = gt_t[f];
                    dgate[f] = dm * up_t[f] * silu_deriv_f(sg);
                    dup[f]   = dm * silu_f(sg);
                }

                std::fill(du2.begin(), du2.end(), 0.0f);
                for (int f = 0; f < F; ++f) {
                    float dg = dgate[f];
                    float du = dup[f];
                    const float* wg = &blk.W_gate[static_cast<size_t>(f) * D];
                    const float* wu = &blk.W_up[static_cast<size_t>(f) * D];
                    float* gwg = &gb.W_gate[static_cast<size_t>(f) * D];
                    float* gwu = &gb.W_up[static_cast<size_t>(f) * D];
                    for (int c = 0; c < D; ++c) {
                        gwg[c] += dg * u2_t[c];
                        gwu[c] += du * u2_t[c];
                        du2[c] += dg * wg[c] + du * wu[c];
                    }
                }

                rmsnorm_backward(
                    &lc.x_mid[static_cast<size_t>(t) * D], lc.inv_rms2[static_cast<size_t>(t)],
                    blk.g_norm2.data(), du2.data(), dx_branch.data(), gb.g_norm2.data(), D);
                for (int c = 0; c < D; ++c) dx_t[c] += dx_branch[c];

                // Now dx_t is gradient w.r.t. x_mid[t] = x_in[t] + W_o @ o_gated[t]
                const float* og_t = &lc.o_gated[static_cast<size_t>(t) * D];
                std::fill(dog.begin(), dog.end(), 0.0f);
                for (int r = 0; r < D; ++r) {
                    float dxr = dx_t[r];
                    const float* wo = &blk.W_o[static_cast<size_t>(r) * D];
                    float* gwo = &gb.W_o[static_cast<size_t>(r) * D];
                    for (int c = 0; c < D; ++c) {
                        gwo[c] += dxr * og_t[c];
                        dog[c] += dxr * wo[c];
                    }
                }

                const float* on_t = &lc.o_norm[static_cast<size_t>(t) * D];
                const float* zp_t = &lc.z_pre[static_cast<size_t>(t) * D];
                float* don_t = &don_seq[static_cast<size_t>(t) * D];
                float* dzp_t = &dzp_seq[static_cast<size_t>(t) * D];
                for (int c = 0; c < D; ++c) {
                    don_t[c] = dog[c] * silu_f(zp_t[c]);
                    dzp_t[c] = dog[c] * on_t[c] * silu_deriv_f(zp_t[c]);
                }

                // Per-head RMSNorm backward on o_raw
                const float* or_t = &lc.o_raw[static_cast<size_t>(t) * D];
                const float* io_t = &lc.inv_rms_o[static_cast<size_t>(t) * H];
                float* dor_t = &dor_seq[static_cast<size_t>(t) * D];
                for (int h = 0; h < H; ++h) {
                    rmsnorm_backward(
                        or_t + static_cast<size_t>(h) * dh, io_t[h],
                        &blk.g_onorm[static_cast<size_t>(h) * dh],
                        don_t + static_cast<size_t>(h) * dh,
                        dor_t + static_cast<size_t>(h) * dh,
                        &gb.g_onorm[static_cast<size_t>(h) * dh], dh);
                }
            }

            // 5b. Gated DeltaNet BPTT backward through time t = T-1 .. 0
            std::fill(dS.begin(), dS.end(), 0.0f);
            for (int t = T - 1; t >= 0; --t) {
                const float* S_prev_all = &lc.S_hist[static_cast<size_t>(t) * H * dh * dh];
                const float* qu_t  = &lc.q_unit[static_cast<size_t>(t) * D];
                const float* ku_t  = &lc.k_unit[static_cast<size_t>(t) * D];
                const float* err_t = &lc.err_hist[static_cast<size_t>(t) * D];
                const float* a_t   = &lc.alpha[static_cast<size_t>(t) * H];
                const float* b_t   = &lc.beta[static_cast<size_t>(t) * H];
                const float* dor_t = &dor_seq[static_cast<size_t>(t) * D];

                float* dqu_t = &dq_unit_seq[static_cast<size_t>(t) * D];
                float* dku_t = &dk_unit_seq[static_cast<size_t>(t) * D];
                float* dv_t  = &dv_seq[static_cast<size_t>(t) * D];
                float* da_t  = &dalpha_seq[static_cast<size_t>(t) * H];
                float* db_t  = &dbeta_seq[static_cast<size_t>(t) * H];

                for (int h = 0; h < H; ++h) {
                    const float* S_prev = S_prev_all + static_cast<size_t>(h) * dh * dh;
                    float* dS_h = &dS[static_cast<size_t>(h) * dh * dh];
                    const float* qh  = qu_t + static_cast<size_t>(h) * dh;
                    const float* kh  = ku_t + static_cast<size_t>(h) * dh;
                    const float* eh  = err_t + static_cast<size_t>(h) * dh;
                    const float* doh = dor_t + static_cast<size_t>(h) * dh;
                    float* dqh = dqu_t + static_cast<size_t>(h) * dh;
                    float* dkh = dku_t + static_cast<size_t>(h) * dh;
                    float* dvh = dv_t  + static_cast<size_t>(h) * dh;

                    float alpha = a_t[h];
                    float beta  = b_t[h];

                    std::fill(dqh, dqh + dh, 0.0f);
                    std::fill(dkh, dkh + dh, 0.0f);

                    // o_t = S_t @ q_t -> dS += outer(do_t, q_t), dq = S_t^T @ do_t
                    for (int row = 0; row < dh; ++row) {
                        const float* sp_row = S_prev + static_cast<size_t>(row) * dh;
                        float* ds_row = dS_h + static_cast<size_t>(row) * dh;
                        float do_i = doh[row];
                        float coeff = beta * eh[row];
                        float uk = 0.0f;
                        for (int col = 0; col < dh; ++col) {
                            float s_t_val = alpha * sp_row[col] + coeff * kh[col];
                            dqh[col] += s_t_val * do_i;
                            float ds_val = ds_row[col] + do_i * qh[col];
                            ds_row[col] = ds_val;
                            uk += ds_val * kh[col];
                        }
                        u_k[static_cast<size_t>(row)] = uk;
                    }

                    float dbeta_acc = 0.0f;
                    for (int row = 0; row < dh; ++row) {
                        dbeta_acc += u_k[static_cast<size_t>(row)] * eh[row];
                        dvh[row] = beta * u_k[static_cast<size_t>(row)];
                    }
                    db_t[h] = dbeta_acc;

                    float dalpha_acc = 0.0f;
                    for (int row = 0; row < dh; ++row) {
                        const float* sp_row = S_prev + static_cast<size_t>(row) * dh;
                        float* ds_row = dS_h + static_cast<size_t>(row) * dh;
                        float derr_i = dvh[row];
                        float be_i = beta * eh[row];
                        for (int col = 0; col < dh; ++col) {
                            float ds_val = ds_row[col];
                            float s_dec = alpha * sp_row[col];
                            dkh[col] += ds_val * be_i - s_dec * derr_i;
                            float ds_dec = ds_val - derr_i * kh[col];
                            dalpha_acc += ds_dec * sp_row[col];
                            ds_row[col] = alpha * ds_dec;
                        }
                    }
                    da_t[h] = dalpha_acc;
                }

                // If state was reset right before step t, zero dS so no gradient flows across boundary
                if (rst_flags && rst_flags[t]) {
                    std::fill(dS.begin(), dS.end(), 0.0f);
                }
            }

            // 5c. L2-norm backward + SiLU backward -> dconv_out_seq
            for (int t = 0; t < T; ++t) {
                const float* qu_t   = &lc.q_unit[static_cast<size_t>(t) * D];
                const float* ku_t   = &lc.k_unit[static_cast<size_t>(t) * D];
                const float* qn_t   = &lc.q_norm[static_cast<size_t>(t) * H];
                const float* kn_t   = &lc.k_norm[static_cast<size_t>(t) * H];
                const float* dqu_t  = &dq_unit_seq[static_cast<size_t>(t) * D];
                const float* dku_t  = &dk_unit_seq[static_cast<size_t>(t) * D];
                const float* dv_t   = &dv_seq[static_cast<size_t>(t) * D];
                const float* cout_t = &lc.conv_out[static_cast<size_t>(t) * 3 * D];
                float* dcout_t = &dconv_out_seq[static_cast<size_t>(t) * 3 * D];

                for (int h = 0; h < H; ++h) {
                    float dot_q = 0.0f, dot_k = 0.0f;
                    size_t base = static_cast<size_t>(h) * dh;
                    for (int i = 0; i < dh; ++i) {
                        dot_q += dqu_t[base + i] * qu_t[base + i];
                        dot_k += dku_t[base + i] * ku_t[base + i];
                    }
                    float inv_q = 1.0f / qn_t[h];
                    float inv_k = 1.0f / kn_t[h];
                    for (int i = 0; i < dh; ++i) {
                        size_t iq = base + i;
                        size_t ik = static_cast<size_t>(D) + base + i;
                        size_t iv = static_cast<size_t>(2 * D) + base + i;
                        float dq_act = (dqu_t[iq] - qu_t[iq] * dot_q) * inv_q;
                        float dk_act = (dku_t[iq] - ku_t[iq] * dot_k) * inv_k;
                        dcout_t[iq] = dq_act * silu_deriv_f(cout_t[iq]);
                        dcout_t[ik] = dk_act * silu_deriv_f(cout_t[ik]);
                        dcout_t[iv] = dv_t[iq] * silu_deriv_f(cout_t[iv]);
                    }
                }
            }

            // 5d. Causal Conv1d backward + W_qkv / W_ab / W_g / RMSNorm1 backward
            // Track last reset position <= t for exact conv_in reconstruction
            int last_reset = -1;
            for (int t = 0; t < T; ++t) {
                if (rst_flags && rst_flags[t]) last_reset = t;
                const float* dcout_t = &dconv_out_seq[static_cast<size_t>(t) * 3 * D];
                for (int c = 0; c < 3 * D; ++c) {
                    float dc = dcout_t[c];
                    gb.conv_b[static_cast<size_t>(c)] += dc;
                    float* gcw = &gb.conv_w[static_cast<size_t>(c) * K];
                    for (int tap = 0; tap < K; ++tap) {
                        int src_t = t - (km1 - tap);
                        float in_val = 0.0f;
                        if (src_t >= 0) {
                            if (last_reset <= src_t) {
                                in_val = lc.qkv_raw[static_cast<size_t>(src_t) * 3 * D + c];
                            }
                        } else if (last_reset < 0 && km1 > 0) {
                            int buf_idx = km1 + src_t;
                            if (buf_idx >= 0 && buf_idx < km1) {
                                in_val = lc.conv_buf_init[static_cast<size_t>(c) * km1 + buf_idx];
                            }
                        }
                        gcw[tap] += dc * in_val;
                    }
                }
            }

            for (int t = 0; t < T; ++t) {
                // d_qkv_raw[t, c] from future taps within same segment (no intervening reset)
                for (int c = 0; c < 3 * D; ++c) {
                    const float* cw = &blk.conv_w[static_cast<size_t>(c) * K];
                    float acc = dconv_out_seq[static_cast<size_t>(t) * 3 * D + c] * cw[km1];
                    for (int delta = 1; delta < K && (t + delta) < T; ++delta) {
                        if (rst_flags && rst_flags[t + delta]) break;
                        acc += dconv_out_seq[static_cast<size_t>(t + delta) * 3 * D + c] * cw[km1 - delta];
                    }
                    dqkv_raw[static_cast<size_t>(c)] = acc;
                }

                const float* u1_t  = &lc.u1[static_cast<size_t>(t) * D];
                const float* dzp_t = &dzp_seq[static_cast<size_t>(t) * D];
                const float* a_t   = &lc.alpha[static_cast<size_t>(t) * H];
                const float* b_t   = &lc.beta[static_cast<size_t>(t) * H];
                const float* da_t  = &dalpha_seq[static_cast<size_t>(t) * H];
                const float* db_t  = &dbeta_seq[static_cast<size_t>(t) * H];

                std::fill(du1.begin(), du1.end(), 0.0f);

                // W_qkv backward
                for (int r = 0; r < 3 * D; ++r) {
                    float dq = dqkv_raw[static_cast<size_t>(r)];
                    const float* w = &blk.W_qkv[static_cast<size_t>(r) * D];
                    float* gw = &gb.W_qkv[static_cast<size_t>(r) * D];
                    for (int c = 0; c < D; ++c) {
                        gw[c] += dq * u1_t[c];
                        du1[c] += dq * w[c];
                    }
                }

                // W_g backward
                for (int r = 0; r < D; ++r) {
                    float dz = dzp_t[r];
                    const float* w = &blk.W_g[static_cast<size_t>(r) * D];
                    float* gw = &gb.W_g[static_cast<size_t>(r) * D];
                    for (int c = 0; c < D; ++c) {
                        gw[c] += dz * u1_t[c];
                        du1[c] += dz * w[c];
                    }
                }

                // W_ab, b_ab backward
                for (int h = 0; h < H; ++h) {
                    float da_pre = da_t[h] * a_t[h] * (1.0f - a_t[h]);
                    float db_pre = db_t[h] * b_t[h] * (1.0f - b_t[h]);
                    gb.b_ab[static_cast<size_t>(h)]     += da_pre;
                    gb.b_ab[static_cast<size_t>(H + h)] += db_pre;
                    const float* wa = &blk.W_ab[static_cast<size_t>(h) * D];
                    const float* wb = &blk.W_ab[static_cast<size_t>(H + h) * D];
                    float* gwa = &gb.W_ab[static_cast<size_t>(h) * D];
                    float* gwb = &gb.W_ab[static_cast<size_t>(H + h) * D];
                    for (int c = 0; c < D; ++c) {
                        gwa[c] += da_pre * u1_t[c];
                        gwb[c] += db_pre * u1_t[c];
                        du1[c] += da_pre * wa[c] + db_pre * wb[c];
                    }
                }

                // RMSNorm1 backward + add to residual dx_seq
                rmsnorm_backward(
                    &lc.x_in[static_cast<size_t>(t) * D], lc.inv_rms1[static_cast<size_t>(t)],
                    blk.g_norm1.data(), du1.data(), dx_branch.data(), gb.g_norm1.data(), D);
                float* dx_t = &dx_seq[static_cast<size_t>(t) * D];
                for (int c = 0; c < D; ++c) dx_t[c] += dx_branch[c];
            }
        }

        // 6. Scatter dx_seq into embed gradients
        for (int t = 0; t < T; ++t) {
            int32_t tok = in_toks[t];
            if (tok < 0 || tok >= V) tok = 0;
            const float* dx_t = &dx_seq[static_cast<size_t>(t) * D];
            float* ge = &g.embed[static_cast<size_t>(tok) * D];
            for (int c = 0; c < D; ++c) ge[c] += dx_t[c];
        }

        return {loss_sum, active_cnt};
    }

    float train_step_bptt(
        const std::vector<int32_t>& ids,
        const std::vector<uint8_t>* reset_flags,
        const std::vector<uint8_t>* loss_mask,
        CpuBpttWorkspace& ws,
        ThreadPool& pool,
        float cur_lr,
        int grad_accum = 1)
    {
        if (m_embed.size() != embed.size()) reset_optimizer();
        grad_accum = std::max(1, grad_accum);

        int B = ws.batch_size;
        int T = ws.seq_len;
        ws.grads.zero();
        for (auto& tg : ws.thread_grads) tg.zero();

        double total_loss = 0.0;
        int64_t total_active = 0;

        for (int acc = 0; acc < grad_accum; ++acc) {
            int64_t micro_active = 0;
            const BatchAssembler assembler(ids, reset_flags, loss_mask);
            for (int b = 0; b < B; ++b) {
                const size_t bi = static_cast<size_t>(b);
                micro_active += assembler.fill(ws.start_limit, ws.end_limit, ws.cursors[bi], T,
                                               ws.seq_in[bi].data(), ws.seq_tgt[bi].data(),
                                               ws.seq_rst[bi].data(), ws.seq_msk[bi].data());
            }

            float grad_scale = (micro_active > 0)
                                   ? (1.0f / static_cast<float>(micro_active * grad_accum))
                                   : 0.0f;

            std::vector<double> part_loss(static_cast<size_t>(B), 0.0);
            std::vector<int64_t> part_cnt(static_cast<size_t>(B), 0);

            pool.parallel_chunks(0, B, [&](int tid, int64_t b_lo, int64_t b_hi) {
                auto& tg = ws.thread_grads[static_cast<size_t>(tid)];
                for (int64_t b = b_lo; b < b_hi; ++b) {
                    size_t bi = static_cast<size_t>(b);
                    auto res = forward_backward_stream(
                        ws.seq_in[bi].data(), ws.seq_tgt[bi].data(),
                        ws.seq_rst[bi].data(), ws.seq_msk[bi].data(),
                        T, ws.states[bi], ws.caches[bi],
                        ws.x_final[bi], ws.inv_rms_final[bi], ws.y_norm[bi], ws.logits[bi],
                        tg, grad_scale, true);
                    part_loss[bi] = res.first;
                    part_cnt[bi]  = res.second;
                }
            }, 1);

            for (int b = 0; b < B; ++b) {
                total_loss   += part_loss[static_cast<size_t>(b)];
                total_active += part_cnt[static_cast<size_t>(b)];
            }
        }

        auto add_vec = [](std::vector<float>& dst, const std::vector<float>& src) {
            for (size_t i = 0; i < dst.size(); ++i) dst[i] += src[i];
        };
        for (const auto& tg : ws.thread_grads) {
            add_vec(ws.grads.embed, tg.embed);
            add_vec(ws.grads.g_final, tg.g_final);
            add_vec(ws.grads.W_head, tg.W_head);
            for (int l = 0; l < cfg.num_layers; ++l) {
                auto& dl = ws.grads.layers[static_cast<size_t>(l)];
                const auto& sl = tg.layers[static_cast<size_t>(l)];
                add_vec(dl.g_norm1, sl.g_norm1);
                add_vec(dl.W_qkv, sl.W_qkv);
                add_vec(dl.conv_w, sl.conv_w);
                add_vec(dl.conv_b, sl.conv_b);
                add_vec(dl.W_ab, sl.W_ab);
                add_vec(dl.b_ab, sl.b_ab);
                add_vec(dl.g_onorm, sl.g_onorm);
                add_vec(dl.W_g, sl.W_g);
                add_vec(dl.W_o, sl.W_o);
                add_vec(dl.g_norm2, sl.g_norm2);
                add_vec(dl.W_gate, sl.W_gate);
                add_vec(dl.W_up, sl.W_up);
                add_vec(dl.W_down, sl.W_down);
            }
        }

        double g_sq = 0.0;
        auto accum_sq = [&](const std::vector<float>& vec) {
            for (float v : vec) g_sq += static_cast<double>(v) * static_cast<double>(v);
        };
        accum_sq(ws.grads.embed);
        accum_sq(ws.grads.g_final);
        accum_sq(ws.grads.W_head);
        for (const auto& gl : ws.grads.layers) {
            accum_sq(gl.g_norm1); accum_sq(gl.W_qkv); accum_sq(gl.conv_w); accum_sq(gl.conv_b);
            accum_sq(gl.W_ab); accum_sq(gl.b_ab); accum_sq(gl.g_onorm);
            accum_sq(gl.W_g); accum_sq(gl.W_o); accum_sq(gl.g_norm2);
            accum_sq(gl.W_gate); accum_sq(gl.W_up); accum_sq(gl.W_down);
        }
        float grad_norm = static_cast<float>(std::sqrt(g_sq));
        float clip_scale = (cfg.clip_norm > 0.0f && grad_norm > cfg.clip_norm)
                               ? (cfg.clip_norm / (grad_norm + 1e-8f))
                               : 1.0f;

        t_adam++;
        float inv_bc1 = 1.0f / (1.0f - std::pow(cfg.beta1, static_cast<float>(t_adam)));
        float inv_bc2 = 1.0f / (1.0f - std::pow(cfg.beta2, static_cast<float>(t_adam)));

        auto adamw = [&](std::vector<float>& p, const std::vector<float>& gr,
                         std::vector<float>& m, std::vector<float>& v, float wd) {
            size_t n = p.size();
            for (size_t i = 0; i < n; ++i) {
                float gval = gr[i] * clip_scale;
                float mv = cfg.beta1 * m[i] + (1.0f - cfg.beta1) * gval;
                float vv = cfg.beta2 * v[i] + (1.0f - cfg.beta2) * gval * gval;
                m[i] = mv;
                v[i] = vv;
                float mhat = mv * inv_bc1;
                float vhat = vv * inv_bc2;
                p[i] -= cur_lr * (mhat / (std::sqrt(vhat) + cfg.eps) + wd * p[i]);
            }
        };

        adamw(embed, ws.grads.embed, m_embed, v_embed, cfg.wd);
        adamw(g_final, ws.grads.g_final, mg_final, vg_final, 0.0f);
        if (!cfg.tie_weights) adamw(W_head, ws.grads.W_head, mW_head, vW_head, cfg.wd);
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto& blk = layers[static_cast<size_t>(l)];
            const auto& gl = ws.grads.layers[static_cast<size_t>(l)];
            adamw(blk.g_norm1, gl.g_norm1, blk.mg_norm1, blk.vg_norm1, 0.0f);
            adamw(blk.W_qkv,   gl.W_qkv,   blk.mW_qkv,   blk.vW_qkv,   cfg.wd);
            adamw(blk.conv_w,  gl.conv_w,  blk.mconv_w,  blk.vconv_w,  0.0f);
            adamw(blk.conv_b,  gl.conv_b,  blk.mconv_b,  blk.vconv_b,  0.0f);
            adamw(blk.W_ab,    gl.W_ab,    blk.mW_ab,    blk.vW_ab,    cfg.wd);
            adamw(blk.b_ab,    gl.b_ab,    blk.mb_ab,    blk.vb_ab,    0.0f);
            adamw(blk.g_onorm, gl.g_onorm, blk.mg_onorm, blk.vg_onorm, 0.0f);
            adamw(blk.W_g,     gl.W_g,     blk.mW_g,     blk.vW_g,     cfg.wd);
            adamw(blk.W_o,     gl.W_o,     blk.mW_o,     blk.vW_o,     cfg.wd);
            adamw(blk.g_norm2, gl.g_norm2, blk.mg_norm2, blk.vg_norm2, 0.0f);
            adamw(blk.W_gate,  gl.W_gate,  blk.mW_gate,  blk.vW_gate,  cfg.wd);
            adamw(blk.W_up,    gl.W_up,    blk.mW_up,    blk.vW_up,    cfg.wd);
            adamw(blk.W_down,  gl.W_down,  blk.mW_down,  blk.vW_down,  cfg.wd);
        }

        return (total_active > 0) ? static_cast<float>(total_loss / static_cast<double>(total_active)) : 0.0f;
    }

    float eval_bptt_loss(
        const std::vector<int32_t>& ids,
        const std::vector<uint8_t>* reset_flags,
        const std::vector<uint8_t>* loss_mask,
        int val_start, int val_end,
        int num_streams, int seq_len,
        ThreadPool& pool) const
    {
        int span = (val_end - 1) - val_start;
        if (span <= seq_len) return 0.0f;
        int actual_streams = std::max(1, std::min(num_streams, span / seq_len));

        std::vector<double> losses(static_cast<size_t>(actual_streams), 0.0);
        std::vector<int64_t> counts(static_cast<size_t>(actual_streams), 0);

        pool.parallel_for(0, actual_streams, [&](int64_t s) {
            int pos = val_start + static_cast<int>((static_cast<int64_t>(s) * (span - seq_len)) /
                                                   std::max(1, actual_streams));
            GDNState st;
            st.init(cfg);
            InferScratch sc;
            sc.init(cfg);
            double lsum = 0.0;
            int64_t cnt = 0;
            int V = cfg.vocab_size;
            for (int t = 0; t < seq_len; ++t) {
                int cur = pos + t;
                if (reset_flags && (*reset_flags)[static_cast<size_t>(cur)]) st.reset();
                bool active = (!loss_mask || (*loss_mask)[static_cast<size_t>(cur)] != 0);
                forward_token(ids[static_cast<size_t>(cur)], st, sc, active, nullptr);
                if (!active) continue;
                int32_t tgt = ids[static_cast<size_t>(cur + 1)];
                if (tgt < 0 || tgt >= V) tgt = 0;
                float max_l = sc.logits[0];
                for (int v = 1; v < V; ++v) if (sc.logits[static_cast<size_t>(v)] > max_l) max_l = sc.logits[static_cast<size_t>(v)];
                double se = 0.0;
                for (int v = 0; v < V; ++v) se += std::exp(static_cast<double>(sc.logits[static_cast<size_t>(v)] - max_l));
                lsum += (static_cast<double>(max_l) + std::log(se)) - static_cast<double>(sc.logits[static_cast<size_t>(tgt)]);
                cnt++;
            }
            losses[static_cast<size_t>(s)] = lsum;
            counts[static_cast<size_t>(s)] = cnt;
        }, 1);

        double tot_l = 0.0;
        int64_t tot_c = 0;
        for (int s = 0; s < actual_streams; ++s) {
            tot_l += losses[static_cast<size_t>(s)];
            tot_c += counts[static_cast<size_t>(s)];
        }
        return (tot_c > 0) ? static_cast<float>(tot_l / static_cast<double>(tot_c)) : 0.0f;
    }

    void save(FILE* f, const BPETokenizer& tok) const {
        const char magic[4] = {'G', 'D', 'N', '1'};
        write_exact(f, magic, 4);
        write_i32(f, cfg.vocab_size);
        write_i32(f, cfg.d_model);
        write_i32(f, cfg.num_heads);
        write_i32(f, cfg.num_layers);
        write_i32(f, cfg.d_ff);
        write_i32(f, cfg.conv_kernel);
        write_i32(f, cfg.tie_weights);
        write_f32(f, cfg.norm_eps);

        write_f32_vec(f, embed);
        for (const auto& blk : layers) {
            write_f32_vec(f, blk.g_norm1);
            write_f32_vec(f, blk.W_qkv);
            write_f32_vec(f, blk.conv_w);
            write_f32_vec(f, blk.conv_b);
            write_f32_vec(f, blk.W_ab);
            write_f32_vec(f, blk.b_ab);
            write_f32_vec(f, blk.g_onorm);
            write_f32_vec(f, blk.W_g);
            write_f32_vec(f, blk.W_o);
            write_f32_vec(f, blk.g_norm2);
            write_f32_vec(f, blk.W_gate);
            write_f32_vec(f, blk.W_up);
            write_f32_vec(f, blk.W_down);
        }
        write_f32_vec(f, g_final);
        if (!cfg.tie_weights) write_f32_vec(f, W_head);
        tok.save(f);
    }

    // GDN1 is the compact inference format. GDN2 additionally stores AdamW
    // moments and the optimizer step for reproducible CPU resume.
    void save_checkpoint(FILE* f, const BPETokenizer& tok) const {
        if (m_embed.size() != embed.size() || v_embed.size() != embed.size() ||
            mg_final.size() != g_final.size() || vg_final.size() != g_final.size() ||
            (!cfg.tie_weights && (mW_head.size() != W_head.size() || vW_head.size() != W_head.size()))) {
            throw std::runtime_error("optimizer state is not initialized for GDN2 checkpoint");
        }
        for (const auto& blk : layers) {
            if (blk.mg_norm1.size() != blk.g_norm1.size() || blk.vg_norm1.size() != blk.g_norm1.size() ||
                blk.mW_qkv.size() != blk.W_qkv.size() || blk.vW_qkv.size() != blk.W_qkv.size() ||
                blk.mconv_w.size() != blk.conv_w.size() || blk.vconv_w.size() != blk.conv_w.size() ||
                blk.mconv_b.size() != blk.conv_b.size() || blk.vconv_b.size() != blk.conv_b.size() ||
                blk.mW_ab.size() != blk.W_ab.size() || blk.vW_ab.size() != blk.W_ab.size() ||
                blk.mb_ab.size() != blk.b_ab.size() || blk.vb_ab.size() != blk.b_ab.size() ||
                blk.mg_onorm.size() != blk.g_onorm.size() || blk.vg_onorm.size() != blk.g_onorm.size() ||
                blk.mW_g.size() != blk.W_g.size() || blk.vW_g.size() != blk.W_g.size() ||
                blk.mW_o.size() != blk.W_o.size() || blk.vW_o.size() != blk.W_o.size() ||
                blk.mg_norm2.size() != blk.g_norm2.size() || blk.vg_norm2.size() != blk.g_norm2.size() ||
                blk.mW_gate.size() != blk.W_gate.size() || blk.vW_gate.size() != blk.W_gate.size() ||
                blk.mW_up.size() != blk.W_up.size() || blk.vW_up.size() != blk.W_up.size() ||
                blk.mW_down.size() != blk.W_down.size() || blk.vW_down.size() != blk.W_down.size()) {
                throw std::runtime_error("layer optimizer state is not initialized for GDN2 checkpoint");
            }
        }
        const char magic[4] = {'G', 'D', 'N', '2'};
        write_exact(f, magic, 4);
        write_i32(f, cfg.vocab_size); write_i32(f, cfg.d_model);
        write_i32(f, cfg.num_heads); write_i32(f, cfg.num_layers);
        write_i32(f, cfg.d_ff); write_i32(f, cfg.conv_kernel);
        write_i32(f, cfg.tie_weights); write_f32(f, cfg.norm_eps);
        write_f32_vec(f, embed);
        for (const auto& blk : layers) {
            write_f32_vec(f, blk.g_norm1); write_f32_vec(f, blk.W_qkv);
            write_f32_vec(f, blk.conv_w); write_f32_vec(f, blk.conv_b);
            write_f32_vec(f, blk.W_ab); write_f32_vec(f, blk.b_ab);
            write_f32_vec(f, blk.g_onorm); write_f32_vec(f, blk.W_g);
            write_f32_vec(f, blk.W_o); write_f32_vec(f, blk.g_norm2);
            write_f32_vec(f, blk.W_gate); write_f32_vec(f, blk.W_up);
            write_f32_vec(f, blk.W_down);
        }
        write_f32_vec(f, g_final);
        if (!cfg.tie_weights) write_f32_vec(f, W_head);
        write_i64(f, t_adam);
        write_f32_vec(f, m_embed); write_f32_vec(f, v_embed);
        write_f32_vec(f, mg_final); write_f32_vec(f, vg_final);
        write_f32_vec(f, mW_head); write_f32_vec(f, vW_head);
        for (const auto& blk : layers) {
            write_f32_vec(f, blk.mg_norm1); write_f32_vec(f, blk.vg_norm1);
            write_f32_vec(f, blk.mW_qkv); write_f32_vec(f, blk.vW_qkv);
            write_f32_vec(f, blk.mconv_w); write_f32_vec(f, blk.vconv_w);
            write_f32_vec(f, blk.mconv_b); write_f32_vec(f, blk.vconv_b);
            write_f32_vec(f, blk.mW_ab); write_f32_vec(f, blk.vW_ab);
            write_f32_vec(f, blk.mb_ab); write_f32_vec(f, blk.vb_ab);
            write_f32_vec(f, blk.mg_onorm); write_f32_vec(f, blk.vg_onorm);
            write_f32_vec(f, blk.mW_g); write_f32_vec(f, blk.vW_g);
            write_f32_vec(f, blk.mW_o); write_f32_vec(f, blk.vW_o);
            write_f32_vec(f, blk.mg_norm2); write_f32_vec(f, blk.vg_norm2);
            write_f32_vec(f, blk.mW_gate); write_f32_vec(f, blk.vW_gate);
            write_f32_vec(f, blk.mW_up); write_f32_vec(f, blk.vW_up);
            write_f32_vec(f, blk.mW_down); write_f32_vec(f, blk.vW_down);
        }
        tok.save(f);
    }

    static void load(FILE* f, GDNModel& m, BPETokenizer& tok) {
        char magic[4] = {};
        read_exact(f, magic, 4);
        bool has_optimizer = (memcmp(magic, "GDN2", 4) == 0);
        if (memcmp(magic, "GDN1", 4) != 0 && !has_optimizer) {
            throw std::runtime_error("invalid GDN model format (expected GDN1 or GDN2)");
        }
        m.cfg.vocab_size  = read_i32(f);
        m.cfg.d_model     = read_i32(f);
        m.cfg.num_heads   = read_i32(f);
        m.cfg.num_layers  = read_i32(f);
        m.cfg.d_ff        = read_i32(f);
        m.cfg.conv_kernel = read_i32(f);
        m.cfg.tie_weights = read_i32(f);
        m.cfg.norm_eps    = read_f32(f);
        m.cfg.validate();

        size_t V = static_cast<size_t>(m.cfg.vocab_size);
        size_t D = static_cast<size_t>(m.cfg.d_model);
        size_t H = static_cast<size_t>(m.cfg.num_heads);
        size_t L = static_cast<size_t>(m.cfg.num_layers);
        size_t F = static_cast<size_t>(m.cfg.d_ff);
        size_t K = static_cast<size_t>(m.cfg.conv_kernel);

        read_f32_vec(f, m.embed, V * D);
        m.layers.resize(L);
        for (size_t l = 0; l < L; ++l) {
            auto& blk = m.layers[l];
            read_f32_vec(f, blk.g_norm1, D);
            read_f32_vec(f, blk.W_qkv,   3 * D * D);
            read_f32_vec(f, blk.conv_w,  3 * D * K);
            read_f32_vec(f, blk.conv_b,  3 * D);
            read_f32_vec(f, blk.W_ab,    2 * H * D);
            read_f32_vec(f, blk.b_ab,    2 * H);
            read_f32_vec(f, blk.g_onorm, D);
            read_f32_vec(f, blk.W_g,     D * D);
            read_f32_vec(f, blk.W_o,     D * D);
            read_f32_vec(f, blk.g_norm2, D);
            read_f32_vec(f, blk.W_gate,  F * D);
            read_f32_vec(f, blk.W_up,    F * D);
            read_f32_vec(f, blk.W_down,  D * F);
        }
        read_f32_vec(f, m.g_final, D);
        if (!m.cfg.tie_weights) {
            read_f32_vec(f, m.W_head, V * D);
        } else {
            m.W_head.clear();
        }
        if (has_optimizer) {
            m.t_adam = read_i64(f);
            read_f32_vec(f, m.m_embed, V * D); read_f32_vec(f, m.v_embed, V * D);
            read_f32_vec(f, m.mg_final, D); read_f32_vec(f, m.vg_final, D);
            if (!m.cfg.tie_weights) {
                read_f32_vec(f, m.mW_head, V * D); read_f32_vec(f, m.vW_head, V * D);
            } else {
                m.mW_head.clear(); m.vW_head.clear();
            }
            for (size_t l = 0; l < L; ++l) {
                auto& blk = m.layers[l];
                read_f32_vec(f, blk.mg_norm1, D); read_f32_vec(f, blk.vg_norm1, D);
                read_f32_vec(f, blk.mW_qkv, 3 * D * D); read_f32_vec(f, blk.vW_qkv, 3 * D * D);
                read_f32_vec(f, blk.mconv_w, 3 * D * K); read_f32_vec(f, blk.vconv_w, 3 * D * K);
                read_f32_vec(f, blk.mconv_b, 3 * D); read_f32_vec(f, blk.vconv_b, 3 * D);
                read_f32_vec(f, blk.mW_ab, 2 * H * D); read_f32_vec(f, blk.vW_ab, 2 * H * D);
                read_f32_vec(f, blk.mb_ab, 2 * H); read_f32_vec(f, blk.vb_ab, 2 * H);
                read_f32_vec(f, blk.mg_onorm, D); read_f32_vec(f, blk.vg_onorm, D);
                read_f32_vec(f, blk.mW_g, D * D); read_f32_vec(f, blk.vW_g, D * D);
                read_f32_vec(f, blk.mW_o, D * D); read_f32_vec(f, blk.vW_o, D * D);
                read_f32_vec(f, blk.mg_norm2, D); read_f32_vec(f, blk.vg_norm2, D);
                read_f32_vec(f, blk.mW_gate, F * D); read_f32_vec(f, blk.vW_gate, F * D);
                read_f32_vec(f, blk.mW_up, F * D); read_f32_vec(f, blk.vW_up, F * D);
                read_f32_vec(f, blk.mW_down, D * F); read_f32_vec(f, blk.vW_down, D * F);
            }
            m.optimizer_state_loaded = true;
        } else {
            m.reset_optimizer();
            m.optimizer_state_loaded = false;
        }
        tok.load(f);
    }
};

} // namespace ngrc
