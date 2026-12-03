#pragma once
#include "common.hpp"
#include "cuda_backend.hpp"
#include "linalg.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace ngrc {

struct SamplingConfig {
    float temperature = 0.8f;
    int   top_k       = 40;
    float top_p       = 0.9f;
    float rep_penalty = 1.15f;
    int   rep_window  = 64;
};

inline int ngrc_feature_dim(int d_model, int k, int p) {
    int linear    = k * d_model;
    int squares   = (p >= 2) ? (k * d_model) : 0;
    int adj_outer = (k > 1) ? ((k - 1) * d_model * d_model) : 0;
    return linear + squares + adj_outer;
}

inline void ngrc_build_features(
    const float* embed, int d_model, int k, int p,
    const int32_t* tokens, int pos, float* out)
{
    int idx = 0;
    for (int delay = 0; delay < k; ++delay) {
        const float* emb = &embed[static_cast<size_t>(tokens[pos - delay]) * d_model];
        for (int dim = 0; dim < d_model; ++dim) out[idx++] = emb[dim];
        if (p >= 2) {
            for (int dim = 0; dim < d_model; ++dim) out[idx++] = emb[dim] * emb[dim];
        }
    }
    for (int delay = 0; delay + 1 < k; ++delay) {
        const float* emb_a = &embed[static_cast<size_t>(tokens[pos - delay]) * d_model];
        const float* emb_b = &embed[static_cast<size_t>(tokens[pos - delay - 1]) * d_model];
        for (int row = 0; row < d_model; ++row) {
            float val_a = emb_a[row];
            for (int col = 0; col < d_model; ++col) {
                out[idx++] = val_a * emb_b[col];
            }
        }
    }
}

inline std::vector<float> compute_ppmi_svd_embeddings(
    const std::vector<int32_t>& ids,
    int vocab_size, int d_model,
    int svd_window, int max_tokens,
    const char* log_tag,
    ThreadPool& pool,
    bool use_cuda = false)
{
    int total_tokens = static_cast<int>(ids.size());
    if (max_tokens > 0 && total_tokens > max_tokens) total_tokens = max_tokens;

    std::vector<float> embed(static_cast<size_t>(vocab_size) * d_model, 0.0f);
    if (total_tokens < svd_window * 2 || svd_window <= 0) {
        RNG rng(42);
        for (float& val : embed) val = (rng.f32() - 0.5f) * 0.1f;
        return embed;
    }

    printf("[%s] building co-occurrence matrix (window=%d, tokens=%d, threads=%d)...\n",
           log_tag, svd_window, total_tokens, pool.num_threads());

    std::vector<float> cooc(static_cast<size_t>(vocab_size) * vocab_size, 0.0f);

    pool.parallel_chunks(0, vocab_size, [&](int, int64_t v_begin, int64_t v_end) {
        int lo = static_cast<int>(v_begin);
        int hi = static_cast<int>(v_end);
        for (int pos = 0; pos < total_tokens; ++pos) {
            int center = ids[static_cast<size_t>(pos)];
            if (center < lo || center >= hi) continue;
            float* row = &cooc[static_cast<size_t>(center) * vocab_size];
            int ctx_lo = std::max(0, pos - svd_window);
            int ctx_hi = std::min(total_tokens - 1, pos + svd_window);
            for (int ctx = ctx_lo; ctx <= ctx_hi; ++ctx) {
                if (ctx == pos) continue;
                int dist = std::abs(ctx - pos);
                row[ids[static_cast<size_t>(ctx)]] += 1.0f / static_cast<float>(dist);
            }
        }
    }, 16);

    std::vector<double> row_sum(static_cast<size_t>(vocab_size), 0.0);
    pool.parallel_for(0, vocab_size, [&](int64_t row) {
        const float* cooc_row = &cooc[static_cast<size_t>(row) * vocab_size];
        double sum = 0.0;
        for (int col = 0; col < vocab_size; ++col) sum += static_cast<double>(cooc_row[col]);
        row_sum[static_cast<size_t>(row)] = sum;
    }, 32);

    double total_weight = 0.0;
    for (double val : row_sum) total_weight += val;
    if (total_weight < 1.0) total_weight = 1.0;

    pool.parallel_for(0, vocab_size, [&](int64_t row) {
        float* row_ptr = &cooc[static_cast<size_t>(row) * vocab_size];
        double r_sum = row_sum[static_cast<size_t>(row)];
        for (int col = 0; col < vocab_size; ++col) {
            float count = row_ptr[col];
            if (count == 0.0f) continue;
            double denom = r_sum * row_sum[static_cast<size_t>(col)] + 1e-12;
            double pmi = std::log((static_cast<double>(count) * total_weight) / denom);
            row_ptr[col] = (pmi > 0.0) ? static_cast<float>(pmi) : 0.0f;
        }
    }, 32);

    printf("[%s] PPMI done, running truncated SVD on %s (d=%d)...\n",
           log_tag, use_cuda ? "CUDA" : "CPU", d_model);

    std::vector<float> U, S, V;
    if (use_cuda) {
        cuda::truncated_svd_power_gpu(cooc, vocab_size, vocab_size, d_model, 50, 1e-4f, U, S, V);
    } else {
        truncated_svd_power(cooc, vocab_size, vocab_size, d_model, 50, 1e-4f, U, S, V, pool);
    }

    std::vector<float> sqrt_s(static_cast<size_t>(d_model), 0.0f);
    for (int dim = 0; dim < d_model; ++dim) {
        if (dim < static_cast<int>(S.size()) && S[static_cast<size_t>(dim)] > 0.0f) {
            sqrt_s[static_cast<size_t>(dim)] = std::sqrt(S[static_cast<size_t>(dim)]);
        }
    }

    pool.parallel_for(0, vocab_size, [&](int64_t tok) {
        const float* u_row = &U[static_cast<size_t>(tok) * d_model];
        float* e_row = &embed[static_cast<size_t>(tok) * d_model];
        for (int dim = 0; dim < d_model; ++dim) {
            e_row[dim] = u_row[dim] * sqrt_s[static_cast<size_t>(dim)];
        }
    }, 64);

    printf("[%s] SVD embedding init done (top singular values: %.2f, %.2f, %.2f)\n",
           log_tag,
           S.size() > 0 ? S[0] : 0.0f,
           S.size() > 1 ? S[1] : 0.0f,
           S.size() > 2 ? S[2] : 0.0f);

    return embed;
}

inline int sample_from_logits(
    const float* logits, int vocab_size,
    const SamplingConfig& cfg,
    const std::vector<int32_t>* recent_tokens,
    RNG* rng)
{
    if (vocab_size <= 0) return 0;

    std::vector<float> work(logits, logits + vocab_size);

    if (cfg.rep_penalty > 1.0f && recent_tokens && !recent_tokens->empty() && cfg.rep_window > 0) {
        size_t total = recent_tokens->size();
        size_t start = (total > static_cast<size_t>(cfg.rep_window))
                           ? (total - static_cast<size_t>(cfg.rep_window))
                           : 0;
        std::vector<uint8_t> seen(static_cast<size_t>(vocab_size), 0);
        for (size_t idx = start; idx < total; ++idx) {
            int32_t tok = (*recent_tokens)[idx];
            if (tok < 0 || tok >= vocab_size) continue;
            if (seen[static_cast<size_t>(tok)]) continue;
            seen[static_cast<size_t>(tok)] = 1;
            float& val = work[static_cast<size_t>(tok)];
            val = (val > 0.0f) ? (val / cfg.rep_penalty) : (val * cfg.rep_penalty);
        }
    }

    if (cfg.temperature <= 0.0f) {
        int best = 0;
        for (int tok = 1; tok < vocab_size; ++tok) {
            if (work[static_cast<size_t>(tok)] > work[static_cast<size_t>(best)]) best = tok;
        }
        return best;
    }

    float inv_temp = 1.0f / cfg.temperature;
    std::vector<std::pair<float, int>> cands(static_cast<size_t>(vocab_size));
    for (int tok = 0; tok < vocab_size; ++tok) {
        cands[static_cast<size_t>(tok)] = {work[static_cast<size_t>(tok)] * inv_temp, tok};
    }

    int keep = vocab_size;
    bool need_sort = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
    if (cfg.top_k > 0 && cfg.top_k < vocab_size) {
        keep = cfg.top_k;
        std::partial_sort(
            cands.begin(), cands.begin() + keep, cands.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        cands.resize(static_cast<size_t>(keep));
    } else if (need_sort) {
        std::sort(
            cands.begin(), cands.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    float max_val = cands[0].first;
    if (!need_sort && !(cfg.top_k > 0 && cfg.top_k < vocab_size)) {
        for (int idx = 1; idx < keep; ++idx) {
            if (cands[static_cast<size_t>(idx)].first > max_val) {
                max_val = cands[static_cast<size_t>(idx)].first;
            }
        }
    }

    std::vector<float> probs(static_cast<size_t>(keep));
    double sum = 0.0;
    for (int idx = 0; idx < keep; ++idx) {
        float ex = std::exp(cands[static_cast<size_t>(idx)].first - max_val);
        probs[static_cast<size_t>(idx)] = ex;
        sum += static_cast<double>(ex);
    }

    int cutoff = keep;
    double kept_sum = sum;
    if (need_sort) {
        double cum = 0.0;
        double threshold = static_cast<double>(cfg.top_p) * sum;
        cutoff = 0;
        for (int idx = 0; idx < keep; ++idx) {
            cum += static_cast<double>(probs[static_cast<size_t>(idx)]);
            cutoff = idx + 1;
            if (cum >= threshold) break;
        }
        kept_sum = cum;
    }

    double draw = static_cast<double>(rng ? rng->f32() : 0.5f) * kept_sum;
    double cum = 0.0;
    for (int idx = 0; idx < cutoff; ++idx) {
        cum += static_cast<double>(probs[static_cast<size_t>(idx)]);
        if (cum >= draw) return cands[static_cast<size_t>(idx)].second;
    }
    return cands[static_cast<size_t>(cutoff - 1)].second;
}

} // namespace ngrc
