#pragma once
#include "common.hpp"
#include "features.hpp"
#include "thread_pool.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ngrc {

struct LAERCv2Config {
    int   vocab_size  = 2000;
    int   d_embed     = 128;
    int   local_k     = 4;
    int   num_scales  = 6;
    int   delta_dim   = 64;
    float delta_gamma = 0.995f;
    float delta_eta   = 0.5f;
    int   d_hidden    = 512;
    int   d_ff        = 1024;
    int   num_layers  = 4;
    int   train_embed = 1;
    int   svd_window  = 5;
    int   svd_tokens  = 200000;
    float lr          = 1e-3f;
    float wd          = 1e-4f;
    float clip_norm   = 1.0f;
    float beta1       = 0.9f;
    float beta2       = 0.999f;
    float eps         = 1e-8f;
    float norm_eps    = 1e-5f;

    int res_dim() const {
        return local_k * d_embed + num_scales * d_embed + delta_dim;
    }
};

struct SwiGLUBlock {
    std::vector<float> g_norm;  // [d_hidden]
    std::vector<float> W_gate;  // [d_ff x d_hidden]
    std::vector<float> W_up;    // [d_ff x d_hidden]
    std::vector<float> W_down;  // [d_hidden x d_ff]

    // AdamW moments
    std::vector<float> mg_norm, vg_norm;
    std::vector<float> mW_gate, vW_gate;
    std::vector<float> mW_up,   vW_up;
    std::vector<float> mW_down, vW_down;

    void reset_optimizer() {
        mg_norm.assign(g_norm.size(), 0.0f); vg_norm.assign(g_norm.size(), 0.0f);
        mW_gate.assign(W_gate.size(), 0.0f); vW_gate.assign(W_gate.size(), 0.0f);
        mW_up.assign(W_up.size(), 0.0f);     vW_up.assign(W_up.size(), 0.0f);
        mW_down.assign(W_down.size(), 0.0f); vW_down.assign(W_down.size(), 0.0f);
    }
};

struct SwiGLUBlockGrads {
    std::vector<float> gg_norm;
    std::vector<float> gW_gate;
    std::vector<float> gW_up;
    std::vector<float> gW_down;

    void init(int d_hidden, int d_ff) {
        gg_norm.assign(static_cast<size_t>(d_hidden), 0.0f);
        gW_gate.assign(static_cast<size_t>(d_ff) * d_hidden, 0.0f);
        gW_up.assign(static_cast<size_t>(d_ff) * d_hidden, 0.0f);
        gW_down.assign(static_cast<size_t>(d_hidden) * d_ff, 0.0f);
    }

    void zero() {
        std::fill(gg_norm.begin(), gg_norm.end(), 0.0f);
        std::fill(gW_gate.begin(), gW_gate.end(), 0.0f);
        std::fill(gW_up.begin(), gW_up.end(), 0.0f);
        std::fill(gW_down.begin(), gW_down.end(), 0.0f);
    }
};

// Strictly O(1) per-stream BPTT-free memory state:
// local NGRC window + multi-scale leaky bank + associative Delta memory matrix S.
struct ReservoirState {
    int d_embed    = 0;
    int local_k    = 0;
    int num_scales = 0;
    int delta_dim  = 0;

    std::vector<int32_t> local_toks; // [local_k], -1 if empty
    std::vector<float>   local_emb;  // [local_k x d_embed]
    std::vector<float>   scales;     // [num_scales x d_embed]
    std::vector<float>   prev_ctx;   // [d_embed]
    std::vector<float>   delta_S;    // [delta_dim x delta_dim]

    // Tiny scratch vectors to avoid per-step heap allocations
    std::vector<float>   tmp_k;      // [delta_dim] (holds q_hat after step)
    std::vector<float>   tmp_v;      // [delta_dim]
    std::vector<float>   tmp_ctx;    // [d_embed]
    float                last_q_norm = 0.0f;

    void init(const LAERCv2Config& cfg) {
        d_embed    = cfg.d_embed;
        local_k    = cfg.local_k;
        num_scales = cfg.num_scales;
        delta_dim  = cfg.delta_dim;

        local_toks.assign(static_cast<size_t>(local_k), -1);
        local_emb.assign(static_cast<size_t>(local_k) * d_embed, 0.0f);
        scales.assign(static_cast<size_t>(num_scales) * d_embed, 0.0f);
        prev_ctx.assign(static_cast<size_t>(d_embed), 0.0f);
        delta_S.assign(static_cast<size_t>(delta_dim) * delta_dim, 0.0f);

        tmp_k.resize(static_cast<size_t>(delta_dim));
        tmp_v.resize(static_cast<size_t>(delta_dim));
        tmp_ctx.resize(static_cast<size_t>(d_embed));
    }

    void reset() {
        std::fill(local_toks.begin(), local_toks.end(), -1);
        std::fill(local_emb.begin(), local_emb.end(), 0.0f);
        std::fill(scales.begin(), scales.end(), 0.0f);
        std::fill(prev_ctx.begin(), prev_ctx.end(), 0.0f);
        std::fill(delta_S.begin(), delta_S.end(), 0.0f);
        last_q_norm = 0.0f;
    }

    // Advances O(1) reservoir state by one token and writes feature vector out_r [D_res].
    void step(
        int32_t tok_id,
        const float* embed,
        const float* P_k,
        const float* P_v,
        const float* alphas,
        float delta_gamma,
        float delta_eta,
        float* out_r)
    {
        int d  = d_embed;
        int k  = local_k;
        int M  = num_scales;
        int ds = delta_dim;
        const float* emb = &embed[static_cast<size_t>(tok_id) * d];

        // 1. Online associative Delta-rule write (bind previous context -> current token)
        if (ds > 0 && k > 0 && local_toks[0] >= 0) {
            float norm_sq = 0.0f;
            for (int row = 0; row < ds; ++row) {
                const float* pk_row = &P_k[static_cast<size_t>(row) * d];
                const float* pv_row = &P_v[static_cast<size_t>(row) * d];
                float kv = 0.0f;
                float vv = 0.0f;
                for (int dim = 0; dim < d; ++dim) {
                    kv += pk_row[dim] * prev_ctx[static_cast<size_t>(dim)];
                    vv += pv_row[dim] * emb[dim];
                }
                tmp_k[static_cast<size_t>(row)] = kv;
                tmp_v[static_cast<size_t>(row)] = vv;
                norm_sq += kv * kv;
            }
            float norm_k = std::sqrt(norm_sq);
            if (norm_k > 1e-6f) {
                float inv_nk = 1.0f / norm_k;
                for (int row = 0; row < ds; ++row) tmp_k[static_cast<size_t>(row)] *= inv_nk;
            } else {
                std::fill(tmp_k.begin(), tmp_k.end(), 0.0f);
            }

            // Prediction error err = v - S * k, then S = gamma * S + eta * err * k^T
            for (int row = 0; row < ds; ++row) {
                float* s_row = &delta_S[static_cast<size_t>(row) * ds];
                float pred = 0.0f;
                for (int col = 0; col < ds; ++col) pred += s_row[col] * tmp_k[static_cast<size_t>(col)];
                float err = tmp_v[static_cast<size_t>(row)] - pred;
                float coeff = delta_eta * err;
                for (int col = 0; col < ds; ++col) {
                    s_row[col] = delta_gamma * s_row[col] + coeff * tmp_k[static_cast<size_t>(col)];
                }
            }
        }

        // 2. Shift local NGRC window
        for (int delay = k - 1; delay >= 1; --delay) {
            local_toks[static_cast<size_t>(delay)] = local_toks[static_cast<size_t>(delay - 1)];
            std::memcpy(
                &local_emb[static_cast<size_t>(delay) * d],
                &local_emb[static_cast<size_t>(delay - 1) * d],
                static_cast<size_t>(d) * sizeof(float));
        }
        if (k > 0) {
            local_toks[0] = tok_id;
            std::memcpy(&local_emb[0], emb, static_cast<size_t>(d) * sizeof(float));
        }

        // 3. Update multi-scale exponential reservoir
        for (int sc = 0; sc < M; ++sc) {
            float alpha = alphas[sc];
            float one_minus = 1.0f - alpha;
            float* s_ptr = &scales[static_cast<size_t>(sc) * d];
            for (int dim = 0; dim < d; ++dim) {
                s_ptr[dim] = alpha * s_ptr[dim] + one_minus * emb[dim];
            }
        }

        // 4. Update context summary for next write & current query
        for (int dim = 0; dim < d; ++dim) {
            float c_val = (M > 0) ? (0.5f * scales[static_cast<size_t>(dim)] + 0.5f * emb[dim]) : emb[dim];
            tmp_ctx[static_cast<size_t>(dim)] = c_val;
            prev_ctx[static_cast<size_t>(dim)] = c_val;
        }

        // 5. Assemble reservoir feature vector out_r = [local_emb, scales, delta_readout]
        if (!out_r) return;

        size_t offset = 0;
        if (k > 0) {
            size_t cnt = static_cast<size_t>(k) * d;
            std::memcpy(out_r + offset, local_emb.data(), cnt * sizeof(float));
            offset += cnt;
        }
        if (M > 0) {
            size_t cnt = static_cast<size_t>(M) * d;
            std::memcpy(out_r + offset, scales.data(), cnt * sizeof(float));
            offset += cnt;
        }
        if (ds > 0) {
            float norm_sq = 0.0f;
            for (int row = 0; row < ds; ++row) {
                const float* pk_row = &P_k[static_cast<size_t>(row) * d];
                float qv = 0.0f;
                for (int dim = 0; dim < d; ++dim) qv += pk_row[dim] * tmp_ctx[static_cast<size_t>(dim)];
                tmp_k[static_cast<size_t>(row)] = qv;
                norm_sq += qv * qv;
            }
            float norm_q = std::sqrt(norm_sq);
            last_q_norm = norm_q;
            if (norm_q > 1e-6f) {
                float inv_nq = 1.0f / norm_q;
                for (int row = 0; row < ds; ++row) tmp_k[static_cast<size_t>(row)] *= inv_nq;
            } else {
                std::fill(tmp_k.begin(), tmp_k.end(), 0.0f);
            }
            for (int row = 0; row < ds; ++row) {
                const float* s_row = &delta_S[static_cast<size_t>(row) * ds];
                float val = 0.0f;
                for (int col = 0; col < ds; ++col) val += s_row[col] * tmp_k[static_cast<size_t>(col)];
                out_r[offset + static_cast<size_t>(row)] = val;
            }
        }
    }
};

struct LAERCv2Model {
    struct SampleScratch {
        std::vector<float> r_feat;     // [D_res]
        std::vector<float> r_norm;     // [D_res]
        float inv_rms_in = 1.0f;

        std::vector<std::vector<float>> x_in;   // [L][d_hidden]
        std::vector<std::vector<float>> u_norm; // [L][d_hidden]
        std::vector<float> inv_rms_blk;         // [L]
        std::vector<std::vector<float>> gate;   // [L][d_ff]
        std::vector<std::vector<float>> up;     // [L][d_ff]
        std::vector<std::vector<float>> mid;    // [L][d_ff]

        std::vector<float> x_final;    // [d_hidden]
        std::vector<float> y_norm;     // [d_hidden]
        float inv_rms_final = 1.0f;
        std::vector<float> logits;     // [V]

        // Backward buffers
        std::vector<float> dlogits;    // [V]
        std::vector<float> dy;         // [d_hidden]
        std::vector<float> dx;         // [d_hidden]
        std::vector<float> dx_branch;  // [d_hidden]
        std::vector<float> du;         // [d_hidden]
        std::vector<float> dmid;       // [d_ff]
        std::vector<float> dgate;      // [d_ff]
        std::vector<float> dup;        // [d_ff]
        std::vector<float> dr_norm;    // [D_res]
        std::vector<float> dr;         // [D_res]
        std::vector<float> dq_hat;     // [delta_dim]
        std::vector<float> dq;         // [delta_dim]

        void init(const LAERCv2Config& cfg) {
            int D = cfg.res_dim();
            int H = cfg.d_hidden;
            int F = cfg.d_ff;
            int L = cfg.num_layers;
            int V = cfg.vocab_size;

            r_feat.resize(static_cast<size_t>(D));
            r_norm.resize(static_cast<size_t>(D));
            x_in.assign(static_cast<size_t>(L), std::vector<float>(static_cast<size_t>(H)));
            u_norm.assign(static_cast<size_t>(L), std::vector<float>(static_cast<size_t>(H)));
            inv_rms_blk.assign(static_cast<size_t>(L), 1.0f);
            gate.assign(static_cast<size_t>(L), std::vector<float>(static_cast<size_t>(F)));
            up.assign(static_cast<size_t>(L), std::vector<float>(static_cast<size_t>(F)));
            mid.assign(static_cast<size_t>(L), std::vector<float>(static_cast<size_t>(F)));

            x_final.resize(static_cast<size_t>(H));
            y_norm.resize(static_cast<size_t>(H));
            logits.resize(static_cast<size_t>(V));

            dlogits.resize(static_cast<size_t>(V));
            dy.resize(static_cast<size_t>(H));
            dx.resize(static_cast<size_t>(H));
            dx_branch.resize(static_cast<size_t>(H));
            du.resize(static_cast<size_t>(H));
            dmid.resize(static_cast<size_t>(F));
            dgate.resize(static_cast<size_t>(F));
            dup.resize(static_cast<size_t>(F));
            dr_norm.resize(static_cast<size_t>(D));
            dr.resize(static_cast<size_t>(D));
            dq_hat.resize(static_cast<size_t>(cfg.delta_dim));
            dq.resize(static_cast<size_t>(cfg.delta_dim));
        }
    };

    struct GradBundle {
        std::vector<float> g_embed;
        std::vector<float> gP_k;
        std::vector<float> gg_in, gW_in, gb_in;
        std::vector<SwiGLUBlockGrads> layers;
        std::vector<float> gg_final, gW_head, gb_head;

        void init(const LAERCv2Config& cfg) {
            int D = cfg.res_dim();
            int H = cfg.d_hidden;
            int F = cfg.d_ff;
            int L = cfg.num_layers;
            int V = cfg.vocab_size;

            g_embed.assign(cfg.train_embed ? static_cast<size_t>(V) * cfg.d_embed : 0, 0.0f);
            gP_k.assign(static_cast<size_t>(cfg.delta_dim) * cfg.d_embed, 0.0f);
            gg_in.assign(static_cast<size_t>(D), 0.0f);
            gW_in.assign(static_cast<size_t>(H) * D, 0.0f);
            gb_in.assign(static_cast<size_t>(H), 0.0f);
            layers.resize(static_cast<size_t>(L));
            for (int l = 0; l < L; ++l) layers[static_cast<size_t>(l)].init(H, F);
            gg_final.assign(static_cast<size_t>(H), 0.0f);
            gW_head.assign(static_cast<size_t>(V) * H, 0.0f);
            gb_head.assign(static_cast<size_t>(V), 0.0f);
        }

        void zero() {
            std::fill(g_embed.begin(), g_embed.end(), 0.0f);
            std::fill(gP_k.begin(), gP_k.end(), 0.0f);
            std::fill(gg_in.begin(), gg_in.end(), 0.0f);
            std::fill(gW_in.begin(), gW_in.end(), 0.0f);
            std::fill(gb_in.begin(), gb_in.end(), 0.0f);
            for (auto& blk : layers) blk.zero();
            std::fill(gg_final.begin(), gg_final.end(), 0.0f);
            std::fill(gW_head.begin(), gW_head.end(), 0.0f);
            std::fill(gb_head.begin(), gb_head.end(), 0.0f);
        }
    };

    struct CpuTrainerWorkspace {
        std::vector<SampleScratch> scratch;
        std::vector<GradBundle> grads;
        std::vector<ReservoirState> streams;
        std::vector<int> cursors;
        int start_limit = 0;
        int end_limit   = 0;

        void init(const LAERCv2Config& cfg, int num_workers, int batch_size,
                  int start_pos, int end_pos, uint64_t seed)
        {
            int w_cnt = std::max(1, num_workers);
            scratch.resize(static_cast<size_t>(w_cnt));
            grads.resize(static_cast<size_t>(w_cnt));
            for (int w = 0; w < w_cnt; ++w) {
                scratch[static_cast<size_t>(w)].init(cfg);
                grads[static_cast<size_t>(w)].init(cfg);
            }
            streams.resize(static_cast<size_t>(batch_size));
            cursors.resize(static_cast<size_t>(batch_size));
            start_limit = start_pos;
            end_limit   = end_pos;
            int span = std::max(1, end_limit - start_limit);
            RNG rng(seed + 1337);
            for (int b = 0; b < batch_size; ++b) {
                streams[static_cast<size_t>(b)].init(cfg);
                int base = start_limit + static_cast<int>((static_cast<int64_t>(b) * span) / batch_size);
                int jitter = (span > batch_size * 4) ? rng.below(span / batch_size) : 0;
                int pos = base + jitter;
                if (pos >= end_limit) pos = start_limit;
                cursors[static_cast<size_t>(b)] = pos;
            }
        }
    };

    LAERCv2Config cfg;

    // Fixed reservoir constants
    std::vector<float> alphas; // [num_scales]
    std::vector<float> P_k;    // [delta_dim x d_embed]
    std::vector<float> P_v;    // [delta_dim x d_embed]

    // Parameters
    std::vector<float> embed;  // [V x d_embed]
    std::vector<float> g_in;   // [D_res]
    std::vector<float> W_in;   // [d_hidden x D_res]
    std::vector<float> b_in;   // [d_hidden]
    std::vector<SwiGLUBlock> layers;
    std::vector<float> g_final; // [d_hidden]
    std::vector<float> W_head;  // [V x d_hidden]
    std::vector<float> b_head;  // [V]

    // Optimizer moments
    std::vector<float> m_embed, v_embed;
    std::vector<float> mP_k, vP_k;
    std::vector<float> mg_in, vg_in, mW_in, vW_in, mb_in, vb_in;
    std::vector<float> mg_final, vg_final, mW_head, vW_head, mb_head, vb_head;
    int64_t t_adam = 0;

    int res_dim() const { return cfg.res_dim(); }

    size_t param_count() const {
        size_t total = embed.size() + g_in.size() + W_in.size() + b_in.size() +
                       g_final.size() + W_head.size() + b_head.size();
        for (const auto& blk : layers) {
            total += blk.g_norm.size() + blk.W_gate.size() + blk.W_up.size() + blk.W_down.size();
        }
        return total;
    }

    void init_reservoir_constants(RNG& rng) {
        int M = cfg.num_scales;
        alphas.resize(static_cast<size_t>(M));
        // Geometrically spaced decay horizons from 4 to 4096 tokens
        for (int m = 0; m < M; ++m) {
            double frac = (M > 1) ? (static_cast<double>(m) / static_cast<double>(M - 1)) : 0.0;
            double tau = 4.0 * std::pow(1024.0, frac);
            alphas[static_cast<size_t>(m)] = static_cast<float>(std::exp(-1.0 / tau));
        }

        int ds = cfg.delta_dim;
        int d  = cfg.d_embed;
        P_k.resize(static_cast<size_t>(ds) * d);
        P_v.resize(static_cast<size_t>(ds) * d);
        float scale = 1.0f / std::sqrt(static_cast<float>(std::max(1, d)));
        for (int row = 0; row < ds; ++row) {
            float nrm_k = 0.0f, nrm_v = 0.0f;
            for (int col = 0; col < d; ++col) {
                float rk = (rng.f32() - 0.5f) * 2.0f;
                float rv = (rng.f32() - 0.5f) * 2.0f;
                P_k[static_cast<size_t>(row) * d + col] = rk;
                P_v[static_cast<size_t>(row) * d + col] = rv;
                nrm_k += rk * rk;
                nrm_v += rv * rv;
            }
            float ik = (nrm_k > 1e-12f) ? (1.0f / std::sqrt(nrm_k)) : scale;
            float iv = (nrm_v > 1e-12f) ? (1.0f / std::sqrt(nrm_v)) : scale;
            for (int col = 0; col < d; ++col) {
                P_k[static_cast<size_t>(row) * d + col] *= ik;
                P_v[static_cast<size_t>(row) * d + col] *= iv;
            }
        }
    }

    void init_embed_svd(
        const std::vector<int32_t>& ids, int max_tokens,
        ThreadPool& pool, bool use_cuda = false)
    {
        embed = compute_ppmi_svd_embeddings(
            ids, cfg.vocab_size, cfg.d_embed, cfg.svd_window, max_tokens, "laerc-v2", pool, use_cuda);
    }

    void init_weights(RNG& rng) {
        init_reservoir_constants(rng);

        int D = cfg.res_dim();
        int H = cfg.d_hidden;
        int F = cfg.d_ff;
        int L = cfg.num_layers;
        int V = cfg.vocab_size;

        g_in.assign(static_cast<size_t>(D), 1.0f);
        W_in.resize(static_cast<size_t>(H) * D);
        b_in.assign(static_cast<size_t>(H), 0.0f);
        float s_in = 1.0f / std::sqrt(static_cast<float>(D));
        for (float& val : W_in) val = (rng.f32() - 0.5f) * 2.0f * s_in;

        layers.resize(static_cast<size_t>(L));
        float s_ff_in   = 1.0f / std::sqrt(static_cast<float>(H));
        float s_ff_down = 1.0f / std::sqrt(static_cast<float>(std::max(1, 2 * L) * F));
        for (int l = 0; l < L; ++l) {
            auto& blk = layers[static_cast<size_t>(l)];
            blk.g_norm.assign(static_cast<size_t>(H), 1.0f);
            blk.W_gate.resize(static_cast<size_t>(F) * H);
            blk.W_up.resize(static_cast<size_t>(F) * H);
            blk.W_down.resize(static_cast<size_t>(H) * F);
            for (float& val : blk.W_gate) val = (rng.f32() - 0.5f) * 2.0f * s_ff_in;
            for (float& val : blk.W_up)   val = (rng.f32() - 0.5f) * 2.0f * s_ff_in;
            for (float& val : blk.W_down) val = (rng.f32() - 0.5f) * 2.0f * s_ff_down;
        }

        g_final.assign(static_cast<size_t>(H), 1.0f);
        W_head.resize(static_cast<size_t>(V) * H);
        b_head.assign(static_cast<size_t>(V), 0.0f);
        float s_head = 1.0f / std::sqrt(static_cast<float>(H));
        for (float& val : W_head) val = (rng.f32() - 0.5f) * 2.0f * s_head;

        reset_optimizer();
    }

    void reset_optimizer() {
        size_t emb_sz = cfg.train_embed ? embed.size() : 0;
        m_embed.assign(emb_sz, 0.0f); v_embed.assign(emb_sz, 0.0f);
        mP_k.assign(P_k.size(), 0.0f); vP_k.assign(P_k.size(), 0.0f);
        mg_in.assign(g_in.size(), 0.0f); vg_in.assign(g_in.size(), 0.0f);
        mW_in.assign(W_in.size(), 0.0f); vW_in.assign(W_in.size(), 0.0f);
        mb_in.assign(b_in.size(), 0.0f); vb_in.assign(b_in.size(), 0.0f);
        for (auto& blk : layers) blk.reset_optimizer();
        mg_final.assign(g_final.size(), 0.0f); vg_final.assign(g_final.size(), 0.0f);
        mW_head.assign(W_head.size(), 0.0f);   vW_head.assign(W_head.size(), 0.0f);
        mb_head.assign(b_head.size(), 0.0f);   vb_head.assign(b_head.size(), 0.0f);
        t_adam = 0;
    }

    static float rmsnorm_forward(
        const float* x, const float* g, float* y, int dim, float eps)
    {
        double sq = 0.0;
        for (int i = 0; i < dim; ++i) sq += static_cast<double>(x[i]) * x[i];
        float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(dim) + eps));
        for (int i = 0; i < dim; ++i) y[i] = x[i] * inv_rms * g[i];
        return inv_rms;
    }

    static void rmsnorm_backward(
        const float* x, float inv_rms, const float* g, const float* dy,
        float* dx, float* gg, int dim)
    {
        double dot_z_xhat = 0.0;
        for (int i = 0; i < dim; ++i) {
            float xhat = x[i] * inv_rms;
            gg[i] += dy[i] * xhat;
            dot_z_xhat += static_cast<double>(dy[i] * g[i]) * xhat;
        }
        float mean_c = static_cast<float>(dot_z_xhat / static_cast<double>(dim));
        for (int i = 0; i < dim; ++i) {
            float xhat = x[i] * inv_rms;
            dx[i] = inv_rms * (dy[i] * g[i] - xhat * mean_c);
        }
    }

    void forward_sample(SampleScratch& sc) const {
        int D = cfg.res_dim();
        int H = cfg.d_hidden;
        int F = cfg.d_ff;
        int L = cfg.num_layers;
        int V = cfg.vocab_size;

        sc.inv_rms_in = rmsnorm_forward(sc.r_feat.data(), g_in.data(), sc.r_norm.data(), D, cfg.norm_eps);

        std::vector<float>& cur = (L > 0) ? sc.x_in[0] : sc.x_final;
        for (int h = 0; h < H; ++h) {
            const float* w_row = &W_in[static_cast<size_t>(h) * D];
            float sum = b_in[static_cast<size_t>(h)];
            for (int j = 0; j < D; ++j) sum += w_row[j] * sc.r_norm[static_cast<size_t>(j)];
            cur[static_cast<size_t>(h)] = sum;
        }

        for (int l = 0; l < L; ++l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            const float* x_ptr = sc.x_in[static_cast<size_t>(l)].data();
            float* u_ptr = sc.u_norm[static_cast<size_t>(l)].data();
            sc.inv_rms_blk[static_cast<size_t>(l)] =
                rmsnorm_forward(x_ptr, blk.g_norm.data(), u_ptr, H, cfg.norm_eps);

            float* gate_ptr = sc.gate[static_cast<size_t>(l)].data();
            float* up_ptr   = sc.up[static_cast<size_t>(l)].data();
            float* mid_ptr  = sc.mid[static_cast<size_t>(l)].data();
            for (int f = 0; f < F; ++f) {
                const float* wg = &blk.W_gate[static_cast<size_t>(f) * H];
                const float* wu = &blk.W_up[static_cast<size_t>(f) * H];
                float sg = 0.0f;
                float su = 0.0f;
                for (int h = 0; h < H; ++h) {
                    sg += wg[h] * u_ptr[h];
                    su += wu[h] * u_ptr[h];
                }
                gate_ptr[f] = sg;
                up_ptr[f]   = su;
                mid_ptr[f]  = (sg / (1.0f + std::exp(-sg))) * su;
            }

            float* next_ptr = (l + 1 < L) ? sc.x_in[static_cast<size_t>(l + 1)].data() : sc.x_final.data();
            for (int h = 0; h < H; ++h) {
                const float* wd = &blk.W_down[static_cast<size_t>(h) * F];
                float sum = x_ptr[h];
                for (int f = 0; f < F; ++f) sum += wd[f] * mid_ptr[f];
                next_ptr[h] = sum;
            }
        }

        sc.inv_rms_final = rmsnorm_forward(sc.x_final.data(), g_final.data(), sc.y_norm.data(), H, cfg.norm_eps);

        for (int v = 0; v < V; ++v) {
            const float* wh = &W_head[static_cast<size_t>(v) * H];
            float sum = b_head[static_cast<size_t>(v)];
            for (int h = 0; h < H; ++h) sum += wh[h] * sc.y_norm[static_cast<size_t>(h)];
            sc.logits[static_cast<size_t>(v)] = sum;
        }
    }

    void backward_sample(
        SampleScratch& sc,
        const ReservoirState* state,
        GradBundle& gr) const
    {
        int D = cfg.res_dim();
        int H = cfg.d_hidden;
        int F = cfg.d_ff;
        int L = cfg.num_layers;
        int V = cfg.vocab_size;

        // Head backward
        std::fill(sc.dy.begin(), sc.dy.end(), 0.0f);
        for (int v = 0; v < V; ++v) {
            float dv = sc.dlogits[static_cast<size_t>(v)];
            if (dv == 0.0f) continue;
            gr.gb_head[static_cast<size_t>(v)] += dv;
            const float* wh = &W_head[static_cast<size_t>(v) * H];
            float* gwh = &gr.gW_head[static_cast<size_t>(v) * H];
            for (int h = 0; h < H; ++h) {
                gwh[h] += dv * sc.y_norm[static_cast<size_t>(h)];
                sc.dy[static_cast<size_t>(h)] += dv * wh[h];
            }
        }

        // Final RMSNorm backward -> sc.dx
        rmsnorm_backward(
            sc.x_final.data(), sc.inv_rms_final, g_final.data(), sc.dy.data(),
            sc.dx.data(), gr.gg_final.data(), H);

        // Residual SwiGLU blocks backward
        for (int l = L - 1; l >= 0; --l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            auto& gblk = gr.layers[static_cast<size_t>(l)];
            const float* u_ptr    = sc.u_norm[static_cast<size_t>(l)].data();
            const float* gate_ptr = sc.gate[static_cast<size_t>(l)].data();
            const float* up_ptr   = sc.up[static_cast<size_t>(l)].data();
            const float* mid_ptr  = sc.mid[static_cast<size_t>(l)].data();

            std::fill(sc.dmid.begin(), sc.dmid.end(), 0.0f);
            for (int h = 0; h < H; ++h) {
                float dh = sc.dx[static_cast<size_t>(h)];
                if (dh == 0.0f) continue;
                const float* wd = &blk.W_down[static_cast<size_t>(h) * F];
                float* gwd = &gblk.gW_down[static_cast<size_t>(h) * F];
                for (int f = 0; f < F; ++f) {
                    gwd[f] += dh * mid_ptr[f];
                    sc.dmid[static_cast<size_t>(f)] += dh * wd[f];
                }
            }

            std::fill(sc.du.begin(), sc.du.end(), 0.0f);
            for (int f = 0; f < F; ++f) {
                float a = gate_ptr[f];
                float b = up_ptr[f];
                float sig = 1.0f / (1.0f + std::exp(-a));
                float silu_a = a * sig;
                float dm = sc.dmid[static_cast<size_t>(f)];
                float d_up   = dm * silu_a;
                float d_gate = dm * b * sig * (1.0f + a * (1.0f - sig));

                const float* wg = &blk.W_gate[static_cast<size_t>(f) * H];
                const float* wu = &blk.W_up[static_cast<size_t>(f) * H];
                float* gwg = &gblk.gW_gate[static_cast<size_t>(f) * H];
                float* gwu = &gblk.gW_up[static_cast<size_t>(f) * H];
                for (int h = 0; h < H; ++h) {
                    gwg[h] += d_gate * u_ptr[h];
                    gwu[h] += d_up * u_ptr[h];
                    sc.du[static_cast<size_t>(h)] += d_gate * wg[h] + d_up * wu[h];
                }
            }

            rmsnorm_backward(
                sc.x_in[static_cast<size_t>(l)].data(), sc.inv_rms_blk[static_cast<size_t>(l)],
                blk.g_norm.data(), sc.du.data(),
                sc.dx_branch.data(), gblk.gg_norm.data(), H);

            for (int h = 0; h < H; ++h) sc.dx[static_cast<size_t>(h)] += sc.dx_branch[static_cast<size_t>(h)];
        }

        // Input projection backward
        std::fill(sc.dr_norm.begin(), sc.dr_norm.end(), 0.0f);
        for (int h = 0; h < H; ++h) {
            float dh = sc.dx[static_cast<size_t>(h)];
            if (dh == 0.0f) continue;
            gr.gb_in[static_cast<size_t>(h)] += dh;
            const float* wi = &W_in[static_cast<size_t>(h) * D];
            float* gwi = &gr.gW_in[static_cast<size_t>(h) * D];
            for (int j = 0; j < D; ++j) {
                gwi[j] += dh * sc.r_norm[static_cast<size_t>(j)];
                sc.dr_norm[static_cast<size_t>(j)] += dh * wi[j];
            }
        }

        rmsnorm_backward(
            sc.r_feat.data(), sc.inv_rms_in, g_in.data(), sc.dr_norm.data(),
            sc.dr.data(), gr.gg_in.data(), D);

        // Local BPTT-free embedding update from local NGRC window delays [0 .. k-1]
        if (cfg.train_embed && state && !state->local_toks.empty()) {
            int d = cfg.d_embed;
            for (int delay = 0; delay < cfg.local_k; ++delay) {
                int32_t tok = state->local_toks[static_cast<size_t>(delay)];
                if (tok < 0 || tok >= V) continue;
                float* ge = &gr.g_embed[static_cast<size_t>(tok) * d];
                const float* dr_slice = &sc.dr[static_cast<size_t>(delay) * d];
                for (int dim = 0; dim < d; ++dim) ge[dim] += dr_slice[dim];
            }
        }

        // Instantaneous BPTT-free query projection gradient for P_k (delta_readout = S * norm(P_k * tmp_ctx))
        if (cfg.delta_dim > 0 && state && state->last_q_norm > 1e-6f) {
            int ds = cfg.delta_dim;
            int d  = cfg.d_embed;
            size_t delta_off = static_cast<size_t>(cfg.local_k + cfg.num_scales) * d;
            const float* dr_delta = &sc.dr[delta_off];
            const float* q_hat    = state->tmp_k.data();
            const float* ctx      = state->tmp_ctx.data();

            std::fill(sc.dq_hat.begin(), sc.dq_hat.end(), 0.0f);
            for (int row = 0; row < ds; ++row) {
                float dr_val = dr_delta[row];
                const float* s_row = &state->delta_S[static_cast<size_t>(row) * ds];
                for (int col = 0; col < ds; ++col) {
                    sc.dq_hat[static_cast<size_t>(col)] += s_row[col] * dr_val;
                }
            }
            double dot_val = 0.0;
            for (int col = 0; col < ds; ++col) {
                dot_val += static_cast<double>(sc.dq_hat[static_cast<size_t>(col)]) * q_hat[col];
            }
            float inv_nq = 1.0f / state->last_q_norm;
            float dot_f  = static_cast<float>(dot_val);
            for (int row = 0; row < ds; ++row) {
                float dq_val = (sc.dq_hat[static_cast<size_t>(row)] - q_hat[row] * dot_f) * inv_nq;
                float* gpk_row = &gr.gP_k[static_cast<size_t>(row) * d];
                for (int dim = 0; dim < d; ++dim) {
                    gpk_row[dim] += dq_val * ctx[dim];
                }
            }
        }
    }

    void prime_reservoirs(const std::vector<int32_t>& ids, CpuTrainerWorkspace& ws,
                          int prime_steps, ThreadPool& pool) const
    {
        int batch_size = static_cast<int>(ws.streams.size());
        pool.parallel_for(0, batch_size, [&](int64_t b_idx) {
            auto& st = ws.streams[static_cast<size_t>(b_idx)];
            int& pos = ws.cursors[static_cast<size_t>(b_idx)];
            for (int s = 0; s < prime_steps; ++s) {
                if (pos >= ws.end_limit) {
                    st.reset();
                    pos = ws.start_limit;
                }
                int32_t tok = ids[static_cast<size_t>(pos)];
                pos++;
                st.step(tok, embed.data(), P_k.data(), P_v.data(),
                        alphas.data(), cfg.delta_gamma, cfg.delta_eta, nullptr);
            }
        }, 1);
    }

    float train_step_streaming(
        const std::vector<int32_t>& ids,
        CpuTrainerWorkspace& ws,
        ThreadPool& pool,
        float lr_override = -1.0f,
        int grad_accum = 1)
    {
        int batch_size = static_cast<int>(ws.streams.size());
        if (batch_size <= 0) return 0.0f;
        int accum_steps = std::max(1, grad_accum);
        float lr = (lr_override > 0.0f) ? lr_override : cfg.lr;
        int V = cfg.vocab_size;

        int active = std::min(batch_size, static_cast<int>(ws.grads.size()));
        active = std::min(active, pool.num_threads());
        std::vector<double> worker_loss(static_cast<size_t>(active), 0.0);

        pool.parallel_chunks(0, batch_size, [&](int tid, int64_t b_begin, int64_t b_end) {
            SampleScratch& sc = ws.scratch[static_cast<size_t>(tid)];
            GradBundle& gr    = ws.grads[static_cast<size_t>(tid)];
            gr.zero();
            double local_loss = 0.0;

            for (int acc = 0; acc < accum_steps; ++acc) {
                for (int64_t b_idx = b_begin; b_idx < b_end; ++b_idx) {
                    auto& st = ws.streams[static_cast<size_t>(b_idx)];
                    int& pos = ws.cursors[static_cast<size_t>(b_idx)];
                    if (pos >= ws.end_limit) {
                        st.reset();
                        pos = ws.start_limit;
                    }
                    int32_t tok    = ids[static_cast<size_t>(pos)];
                    int32_t target = ids[static_cast<size_t>(pos + 1)];
                    pos++;

                    st.step(tok, embed.data(), P_k.data(), P_v.data(),
                            alphas.data(), cfg.delta_gamma, cfg.delta_eta, sc.r_feat.data());

                    forward_sample(sc);

                    float max_lg = sc.logits[0];
                    for (int v = 1; v < V; ++v) {
                        if (sc.logits[static_cast<size_t>(v)] > max_lg) max_lg = sc.logits[static_cast<size_t>(v)];
                    }
                    double sum_exp = 0.0;
                    for (int v = 0; v < V; ++v) {
                        float ex = std::exp(sc.logits[static_cast<size_t>(v)] - max_lg);
                        sc.dlogits[static_cast<size_t>(v)] = ex;
                        sum_exp += static_cast<double>(ex);
                    }
                    double log_z = static_cast<double>(max_lg) + std::log(sum_exp);
                    local_loss += log_z - static_cast<double>(sc.logits[static_cast<size_t>(target)]);

                    float inv_sum = static_cast<float>(1.0 / sum_exp);
                    for (int v = 0; v < V; ++v) sc.dlogits[static_cast<size_t>(v)] *= inv_sum;
                    sc.dlogits[static_cast<size_t>(target)] -= 1.0f;

                    backward_sample(sc, &st, gr);
                }
            }
            worker_loss[static_cast<size_t>(tid)] = local_loss;
        }, 1);

        double loss_sum = 0.0;
        for (double val : worker_loss) loss_sum += val;

        int64_t total_samples = static_cast<int64_t>(batch_size) * accum_steps;
        float inv_b = 1.0f / static_cast<float>(total_samples);
        GradBundle& master = ws.grads[0];

        auto reduce_vec = [&](auto getter) -> double {
            std::vector<float>& dst = getter(master);
            int64_t len = static_cast<int64_t>(dst.size());
            if (len == 0) return 0.0;
            if (len >= 4096 && pool.num_threads() > 1) {
                std::vector<double> partial_sq(static_cast<size_t>(pool.num_threads()), 0.0);
                pool.parallel_chunks(0, len, [&](int tid, int64_t beg, int64_t end) {
                    double sq = 0.0;
                    for (int64_t idx = beg; idx < end; ++idx) {
                        size_t p = static_cast<size_t>(idx);
                        float acc = dst[p];
                        for (int w = 1; w < active; ++w) acc += getter(ws.grads[static_cast<size_t>(w)])[p];
                        acc *= inv_b;
                        dst[p] = acc;
                        sq += static_cast<double>(acc) * acc;
                    }
                    partial_sq[static_cast<size_t>(tid)] = sq;
                }, 1024);
                double tot = 0.0;
                for (double s : partial_sq) tot += s;
                return tot;
            }
            double sq = 0.0;
            for (int64_t idx = 0; idx < len; ++idx) {
                size_t p = static_cast<size_t>(idx);
                float acc = dst[p];
                for (int w = 1; w < active; ++w) acc += getter(ws.grads[static_cast<size_t>(w)])[p];
                acc *= inv_b;
                dst[p] = acc;
                sq += static_cast<double>(acc) * acc;
            }
            return sq;
        };

        double grad_sq = 0.0;
        if (cfg.train_embed) {
            grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.g_embed; });
        }
        if (cfg.delta_dim > 0) {
            grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.gP_k; });
        }
        grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.gg_in; });
        grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.gW_in; });
        grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.gb_in; });
        for (int l = 0; l < cfg.num_layers; ++l) {
            grad_sq += reduce_vec([l](GradBundle& g) -> std::vector<float>& { return g.layers[static_cast<size_t>(l)].gg_norm; });
            grad_sq += reduce_vec([l](GradBundle& g) -> std::vector<float>& { return g.layers[static_cast<size_t>(l)].gW_gate; });
            grad_sq += reduce_vec([l](GradBundle& g) -> std::vector<float>& { return g.layers[static_cast<size_t>(l)].gW_up; });
            grad_sq += reduce_vec([l](GradBundle& g) -> std::vector<float>& { return g.layers[static_cast<size_t>(l)].gW_down; });
        }
        grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.gg_final; });
        grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.gW_head; });
        grad_sq += reduce_vec([](GradBundle& g) -> std::vector<float>& { return g.gb_head; });

        float grad_norm = static_cast<float>(std::sqrt(grad_sq));
        float clip_scale = 1.0f;
        if (cfg.clip_norm > 0.0f && grad_norm > cfg.clip_norm) {
            clip_scale = cfg.clip_norm / (grad_norm + 1e-8f);
        }

        t_adam++;
        float inv_bc1 = 1.0f / (1.0f - std::pow(cfg.beta1, static_cast<float>(t_adam)));
        float inv_bc2 = 1.0f / (1.0f - std::pow(cfg.beta2, static_cast<float>(t_adam)));

        auto adamw = [&](std::vector<float>& param, const std::vector<float>& grad,
                         std::vector<float>& m, std::vector<float>& v, float wd) {
            int64_t len = static_cast<int64_t>(param.size());
            if (len == 0) return;
            auto run = [&](int, int64_t beg, int64_t end) {
                for (int64_t idx = beg; idx < end; ++idx) {
                    size_t p = static_cast<size_t>(idx);
                    float gv = grad[p] * clip_scale;
                    float mv = cfg.beta1 * m[p] + (1.0f - cfg.beta1) * gv;
                    float vv = cfg.beta2 * v[p] + (1.0f - cfg.beta2) * gv * gv;
                    m[p] = mv;
                    v[p] = vv;
                    param[p] -= lr * ((mv * inv_bc1) / (std::sqrt(vv * inv_bc2) + cfg.eps) + wd * param[p]);
                }
            };
            if (len >= 4096 && pool.num_threads() > 1) {
                pool.parallel_chunks(0, len, run, 1024);
            } else {
                run(0, 0, len);
            }
        };

        if (cfg.train_embed) adamw(embed, master.g_embed, m_embed, v_embed, cfg.wd);
        if (cfg.delta_dim > 0) adamw(P_k, master.gP_k, mP_k, vP_k, cfg.wd);
        adamw(g_in, master.gg_in, mg_in, vg_in, 0.0f);
        adamw(W_in, master.gW_in, mW_in, vW_in, cfg.wd);
        adamw(b_in, master.gb_in, mb_in, vb_in, 0.0f);
        for (int l = 0; l < cfg.num_layers; ++l) {
            auto& blk  = layers[static_cast<size_t>(l)];
            auto& gblk = master.layers[static_cast<size_t>(l)];
            adamw(blk.g_norm, gblk.gg_norm, blk.mg_norm, blk.vg_norm, 0.0f);
            adamw(blk.W_gate, gblk.gW_gate, blk.mW_gate, blk.vW_gate, cfg.wd);
            adamw(blk.W_up,   gblk.gW_up,   blk.mW_up,   blk.vW_up,   cfg.wd);
            adamw(blk.W_down, gblk.gW_down, blk.mW_down, blk.vW_down, cfg.wd);
        }
        adamw(g_final, master.gg_final, mg_final, vg_final, 0.0f);
        adamw(W_head,  master.gW_head,  mW_head,  vW_head,  cfg.wd);
        adamw(b_head,  master.gb_head,  mb_head,  vb_head,  0.0f);

        return static_cast<float>(loss_sum / static_cast<double>(total_samples));
    }

    float eval_streaming_loss(
        const std::vector<int32_t>& ids,
        int val_start, int val_end,
        int num_streams, int prime_steps, int eval_steps,
        ThreadPool& pool) const
    {
        int span = (val_end - 1) - val_start;
        if (span <= 2) return 0.0f;
        int streams = std::max(1, std::min(num_streams, span / 8));
        int per_stream = span / streams;
        int actual_prime = std::min(prime_steps, std::max(0, per_stream - 2));
        int actual_eval  = std::min(eval_steps, std::max(1, per_stream - actual_prime));
        int V = cfg.vocab_size;

        std::vector<double> stream_loss(static_cast<size_t>(streams), 0.0);
        pool.parallel_for(0, streams, [&](int64_t s_idx) {
            ReservoirState st;
            st.init(cfg);
            SampleScratch sc;
            sc.init(cfg);
            int pos = val_start + static_cast<int>(s_idx) * per_stream;

            for (int p = 0; p < actual_prime; ++p) {
                st.step(ids[static_cast<size_t>(pos++)], embed.data(), P_k.data(), P_v.data(),
                        alphas.data(), cfg.delta_gamma, cfg.delta_eta, nullptr);
            }
            double acc = 0.0;
            for (int e = 0; e < actual_eval; ++e) {
                int32_t tok = ids[static_cast<size_t>(pos)];
                int32_t tgt = ids[static_cast<size_t>(pos + 1)];
                pos++;
                st.step(tok, embed.data(), P_k.data(), P_v.data(),
                        alphas.data(), cfg.delta_gamma, cfg.delta_eta, sc.r_feat.data());
                forward_sample(sc);

                float max_lg = sc.logits[0];
                for (int v = 1; v < V; ++v) {
                    if (sc.logits[static_cast<size_t>(v)] > max_lg) max_lg = sc.logits[static_cast<size_t>(v)];
                }
                double sum_exp = 0.0;
                for (int v = 0; v < V; ++v) {
                    sum_exp += static_cast<double>(std::exp(sc.logits[static_cast<size_t>(v)] - max_lg));
                }
                acc += (static_cast<double>(max_lg) + std::log(sum_exp)) -
                       static_cast<double>(sc.logits[static_cast<size_t>(tgt)]);
            }
            stream_loss[static_cast<size_t>(s_idx)] = acc;
        }, 1);

        double total = 0.0;
        for (double val : stream_loss) total += val;
        return static_cast<float>(total / static_cast<double>(streams * actual_eval));
    }

    // Feeds one token into stateful reservoir and predicts the next token (O(1) memory).
    int step_and_predict(
        int32_t tok_id,
        ReservoirState& state,
        SampleScratch& sc,
        const SamplingConfig& sampling,
        const std::vector<int32_t>* recent_tokens,
        RNG* rng,
        ThreadPool* pool = nullptr) const
    {
        state.step(tok_id, embed.data(), P_k.data(), P_v.data(),
                   alphas.data(), cfg.delta_gamma, cfg.delta_eta, sc.r_feat.data());

        int D = cfg.res_dim();
        int H = cfg.d_hidden;
        int F = cfg.d_ff;
        int L = cfg.num_layers;
        int V = cfg.vocab_size;

        bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(H) * F >= 131072);
        if (!use_pool) {
            forward_sample(sc);
            return sample_from_logits(sc.logits.data(), V, sampling, recent_tokens, rng);
        }

        sc.inv_rms_in = rmsnorm_forward(sc.r_feat.data(), g_in.data(), sc.r_norm.data(), D, cfg.norm_eps);
        std::vector<float>& cur = (L > 0) ? sc.x_in[0] : sc.x_final;
        pool->parallel_for(0, H, [&](int64_t h) {
            const float* w_row = &W_in[static_cast<size_t>(h) * D];
            float sum = b_in[static_cast<size_t>(h)];
            for (int j = 0; j < D; ++j) sum += w_row[j] * sc.r_norm[static_cast<size_t>(j)];
            cur[static_cast<size_t>(h)] = sum;
        }, 16);

        for (int l = 0; l < L; ++l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            const float* x_ptr = sc.x_in[static_cast<size_t>(l)].data();
            float* u_ptr = sc.u_norm[static_cast<size_t>(l)].data();
            sc.inv_rms_blk[static_cast<size_t>(l)] =
                rmsnorm_forward(x_ptr, blk.g_norm.data(), u_ptr, H, cfg.norm_eps);

            float* mid_ptr = sc.mid[static_cast<size_t>(l)].data();
            pool->parallel_for(0, F, [&](int64_t f) {
                const float* wg = &blk.W_gate[static_cast<size_t>(f) * H];
                const float* wu = &blk.W_up[static_cast<size_t>(f) * H];
                float sg = 0.0f, su = 0.0f;
                for (int h = 0; h < H; ++h) {
                    sg += wg[h] * u_ptr[h];
                    su += wu[h] * u_ptr[h];
                }
                mid_ptr[f] = (sg / (1.0f + std::exp(-sg))) * su;
            }, 32);

            float* next_ptr = (l + 1 < L) ? sc.x_in[static_cast<size_t>(l + 1)].data() : sc.x_final.data();
            pool->parallel_for(0, H, [&](int64_t h) {
                const float* wd = &blk.W_down[static_cast<size_t>(h) * F];
                float sum = x_ptr[h];
                for (int f = 0; f < F; ++f) sum += wd[f] * mid_ptr[f];
                next_ptr[h] = sum;
            }, 16);
        }

        sc.inv_rms_final = rmsnorm_forward(sc.x_final.data(), g_final.data(), sc.y_norm.data(), H, cfg.norm_eps);
        pool->parallel_for(0, V, [&](int64_t v) {
            const float* wh = &W_head[static_cast<size_t>(v) * H];
            float sum = b_head[static_cast<size_t>(v)];
            for (int h = 0; h < H; ++h) sum += wh[h] * sc.y_norm[static_cast<size_t>(h)];
            sc.logits[static_cast<size_t>(v)] = sum;
        }, 64);

        return sample_from_logits(sc.logits.data(), V, sampling, recent_tokens, rng);
    }

    void feed_token_only(int32_t tok_id, ReservoirState& state) const {
        state.step(tok_id, embed.data(), P_k.data(), P_v.data(),
                   alphas.data(), cfg.delta_gamma, cfg.delta_eta, nullptr);
    }

    void save(FILE* f, const BPETokenizer& tok) const {
        const char magic[4] = {'L', 'A', 'E', '3'};
        write_exact(f, magic, 4);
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
        write_f32_vec(f, W_in);
        write_f32_vec(f, b_in);
        for (const auto& blk : layers) {
            write_f32_vec(f, blk.g_norm);
            write_f32_vec(f, blk.W_gate);
            write_f32_vec(f, blk.W_up);
            write_f32_vec(f, blk.W_down);
        }
        write_f32_vec(f, g_final);
        write_f32_vec(f, W_head);
        write_f32_vec(f, b_head);
        tok.save(f);
    }

    static void load(FILE* f, LAERCv2Model& m, BPETokenizer& tok) {
        char magic[4] = {};
        read_exact(f, magic, 4);
        if (memcmp(magic, "LAE3", 4) != 0) {
            throw std::runtime_error("invalid LAERC v2 format (expected LAE3)");
        }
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
            throw std::runtime_error("invalid LAERC v2 model dimensions");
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
        read_f32_vec(f, m.W_in, H * D);
        read_f32_vec(f, m.b_in, H);

        m.layers.resize(L);
        for (size_t l = 0; l < L; ++l) {
            auto& blk = m.layers[l];
            read_f32_vec(f, blk.g_norm, H);
            read_f32_vec(f, blk.W_gate, F * H);
            read_f32_vec(f, blk.W_up, F * H);
            read_f32_vec(f, blk.W_down, H * F);
        }
        read_f32_vec(f, m.g_final, H);
        read_f32_vec(f, m.W_head, V * H);
        read_f32_vec(f, m.b_head, V);
        tok.load(f);
        m.reset_optimizer();
    }
};

} // namespace ngrc
