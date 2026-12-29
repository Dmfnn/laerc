#pragma once
#include "common.hpp"
#include "cuda_backend.hpp"
#include "features.hpp"
#include "linalg.hpp"
#include "thread_pool.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ngrc {

struct NGRCConfig {
    int   vocab_size = 2000;
    int   d_model    = 128;
    int   k          = 4;
    int   p          = 2;
    float beta       = 1.0f;
    int   svd_window = 5;
    int   svd_tokens = 0;
};

struct NGRCModel {
    NGRCConfig cfg;
    std::vector<float> embed;   // [V x d_model] row-major
    std::vector<float> W_out;   // [V x D_phi]   row-major
    int D_phi = 0;

    int feature_dim() const {
        return ngrc_feature_dim(cfg.d_model, cfg.k, cfg.p);
    }

    void init_embed_svd(
        const std::vector<int32_t>& ids, int max_tokens,
        ThreadPool& pool, bool use_cuda = false)
    {
        embed = compute_ppmi_svd_embeddings(
            ids, cfg.vocab_size, cfg.d_model, cfg.svd_window, max_tokens, "ngrc", pool, use_cuda);
    }

    void build_features(const int32_t* tokens, int pos, float* out) const {
        ngrc_build_features(embed.data(), cfg.d_model, cfg.k, cfg.p, tokens, pos, out);
    }

    void train_ridge_streaming(
        const std::vector<int32_t>& ids, int max_tokens,
        ThreadPool& pool, bool use_cuda = false)
    {
        int total_tokens = static_cast<int>(ids.size());
        if (max_tokens > 0 && total_tokens > max_tokens) total_tokens = max_tokens;
        int start_pos = cfg.k - 1;
        int end_pos   = total_tokens - 1;
        int usable    = end_pos - start_pos;
        if (usable <= 0) throw std::runtime_error("corpus too short for given k");

        D_phi = feature_dim();
        int V = cfg.vocab_size;
        int D = D_phi;

        std::vector<float> G;
        std::vector<float> B;

        if (use_cuda) {
            printf("[ngrc] CUDA ridge accumulation: T=%d usable=%d D=%d V=%d\n",
                   total_tokens, usable, D, V);
            cuda::ngrc_accumulate_gram_gpu(
                embed, cfg.d_model, cfg.k, cfg.p, V, D, ids, start_pos, end_pos, G, B);
        } else {
            printf("[ngrc] blocked ridge training: T=%d usable=%d D=%d V=%d threads=%d\n",
                   total_tokens, usable, D, V, pool.num_threads());

            G.assign(static_cast<size_t>(D) * D, 0.0f);
            B.assign(static_cast<size_t>(V) * D, 0.0f);

            constexpr int BLOCK_SIZE = 256;
            std::vector<float> phi(static_cast<size_t>(BLOCK_SIZE) * D);
            std::vector<float> phi_t(static_cast<size_t>(D) * BLOCK_SIZE);
            std::vector<int32_t> targets(static_cast<size_t>(BLOCK_SIZE));

            int processed = 0;
            int next_log  = 50000;

            for (int block_pos = start_pos; block_pos < end_pos; block_pos += BLOCK_SIZE) {
                int blk = std::min(BLOCK_SIZE, end_pos - block_pos);

                pool.parallel_for(0, blk, [&](int64_t idx) {
                    int pos = block_pos + static_cast<int>(idx);
                    build_features(ids.data(), pos, &phi[static_cast<size_t>(idx) * D]);
                    targets[static_cast<size_t>(idx)] = ids[static_cast<size_t>(pos + 1)];
                }, 8);

                pool.parallel_for(0, D, [&](int64_t dim) {
                    float* dst = &phi_t[static_cast<size_t>(dim) * blk];
                    for (int sample = 0; sample < blk; ++sample) {
                        dst[sample] = phi[static_cast<size_t>(sample) * D + dim];
                    }
                }, 32);

                auto accum_row = [&](int row) {
                    const float* row_vec = &phi_t[static_cast<size_t>(row) * blk];
                    float* g_row = &G[static_cast<size_t>(row) * D];
                    for (int col = 0; col <= row; ++col) {
                        const float* col_vec = &phi_t[static_cast<size_t>(col) * blk];
                        float dot = 0.0f;
                        for (int sample = 0; sample < blk; ++sample) {
                            dot += row_vec[sample] * col_vec[sample];
                        }
                        g_row[col] += dot;
                    }
                };

                int pairs = (D + 1) / 2;
                pool.parallel_for(0, pairs, [&](int64_t pair_idx) {
                    int row_lo = static_cast<int>(pair_idx);
                    int row_hi = D - 1 - static_cast<int>(pair_idx);
                    accum_row(row_lo);
                    if (row_hi != row_lo) accum_row(row_hi);
                }, 8);

                for (int sample = 0; sample < blk; ++sample) {
                    const float* src = &phi[static_cast<size_t>(sample) * D];
                    float* dst = &B[static_cast<size_t>(targets[static_cast<size_t>(sample)]) * D];
                    for (int dim = 0; dim < D; ++dim) dst[dim] += src[dim];
                }

                processed += blk;
                if (processed >= next_log || processed == usable) {
                    printf("[ngrc]   %d/%d positions\n", processed, usable);
                    next_log = ((processed / 50000) + 1) * 50000;
                }
            }
        }

        for (int row = 0; row < D; ++row) {
            for (int col = 0; col < row; ++col) {
                G[static_cast<size_t>(col) * D + row] = G[static_cast<size_t>(row) * D + col];
            }
        }
        for (int dim = 0; dim < D; ++dim) {
            G[static_cast<size_t>(dim) * D + dim] += cfg.beta;
        }

        printf("[ngrc] factorizing Gram matrix (D=%d)...\n", D);
        std::vector<float> L = G;
        bool ok = cholesky_factorize(L, D, pool);
        if (!ok) {
            const float jitters[3] = {1e-2f, 1e-1f, 1.0f};
            for (float jitter : jitters) {
                fprintf(stderr, "[ngrc] cholesky failed, retrying with jitter=%g\n", jitter);
                L = G;
                for (int dim = 0; dim < D; ++dim) {
                    L[static_cast<size_t>(dim) * D + dim] += jitter;
                }
                if (cholesky_factorize(L, D, pool)) {
                    ok = true;
                    break;
                }
            }
            if (!ok) throw std::runtime_error("cholesky failed after jitter retries");
        }
        std::vector<float>().swap(G);

        printf("[ngrc] solving multi-RHS linear system (V=%d, D=%d)...\n", V, D);
        W_out = cholesky_solve_multi_rhs(L, D, B, V, pool);
        printf("[ngrc] training done.\n");
    }

    int predict_next(
        const int32_t* context,
        const SamplingConfig& sampling,
        const std::vector<int32_t>* recent_tokens,
        RNG* rng,
        ThreadPool* pool = nullptr) const
    {
        int D = D_phi;
        int V = cfg.vocab_size;
        std::vector<float> feat(static_cast<size_t>(D));
        build_features(context, cfg.k - 1, feat.data());

        std::vector<float> logits(static_cast<size_t>(V), 0.0f);
        auto compute_row = [&](int64_t tok) {
            const float* w_row = &W_out[static_cast<size_t>(tok) * D];
            float sum = 0.0f;
            for (int dim = 0; dim < D; ++dim) sum += w_row[dim] * feat[static_cast<size_t>(dim)];
            logits[static_cast<size_t>(tok)] = sum;
        };

        if (pool && pool->num_threads() > 1 && static_cast<int64_t>(V) * D >= 131072) {
            pool->parallel_for(0, V, compute_row, 32);
        } else {
            for (int tok = 0; tok < V; ++tok) compute_row(tok);
        }

        return sample_from_logits(logits.data(), V, sampling, recent_tokens, rng);
    }

    void save(FILE* f, const BPETokenizer& tok) const {
        const char magic[4] = {'N', 'G', 'R', '3'};
        write_exact(f, magic, 4);
        write_i32(f, cfg.vocab_size);
        write_i32(f, cfg.d_model);
        write_i32(f, cfg.k);
        write_i32(f, cfg.p);
        write_f32(f, cfg.beta);
        write_i32(f, cfg.svd_window);
        write_i32(f, cfg.svd_tokens);
        write_i32(f, D_phi);
        write_f32_vec(f, embed);
        write_f32_vec(f, W_out);
        tok.save(f);
    }

    static void load(FILE* f, NGRCModel& model, BPETokenizer& tok) {
        char magic[4] = {};
        read_exact(f, magic, 4);
        if (memcmp(magic, "NGR3", 4) != 0) {
            throw std::runtime_error("unsupported or legacy NGRC format (expected NGR3)");
        }
        model.cfg.vocab_size = read_i32(f);
        model.cfg.d_model    = read_i32(f);
        model.cfg.k          = read_i32(f);
        model.cfg.p          = read_i32(f);
        model.cfg.beta       = read_f32(f);
        model.cfg.svd_window = read_i32(f);
        model.cfg.svd_tokens = read_i32(f);
        model.D_phi          = read_i32(f);

        if (model.cfg.vocab_size <= 0 || model.cfg.d_model <= 0 || model.cfg.k <= 0 ||
            model.D_phi != model.feature_dim()) {
            throw std::runtime_error("invalid NGRC model dimensions");
        }

        size_t V = static_cast<size_t>(model.cfg.vocab_size);
        size_t d = static_cast<size_t>(model.cfg.d_model);
        size_t D = static_cast<size_t>(model.D_phi);
        read_f32_vec(f, model.embed, V * d);
        read_f32_vec(f, model.W_out, V * D);
        tok.load(f);
    }
};

} // namespace ngrc
