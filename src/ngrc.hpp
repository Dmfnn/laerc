#pragma once
#include "common.hpp"
#include "tokenizer.hpp"
#include "linalg.hpp"
#include <vector>
#include <cstring>
#include <cstdio>
#include <cmath>

namespace ngrc {

struct NGRCConfig {
    int vocab_size = 2000;
    int d_model    = 128;
    int k          = 4;
    int p          = 2;
    float beta     = 1.0f;
    int svd_window = 5;       // окно совместной встречаемости для PPMI
    int svd_tokens = 0;       // 0 = весь корпус для SVD (может быть медленно)
};

struct NGRCModel {
    NGRCConfig cfg;
    std::vector<float> embed;   // [V x d_model]
    std::vector<float> W_out;   // [V x D_phi]
    int D_phi = 0;

    // ---------- Инициализация эмбеддингов через PPMI + SVD ----------
    void init_embed_svd(const std::vector<int32_t>& ids, int max_tokens = 0) {
        int V = cfg.vocab_size;
        int d = cfg.d_model;
        int T = (int)ids.size();
        if (max_tokens > 0 && T > max_tokens) T = max_tokens;
        if (T < cfg.svd_window * 2) {
            // Слишком мало данных — случайная инициализация
            RNG rng(42);
            embed.resize((size_t)V * d);
            for (auto& v : embed) v = (rng.f32() - 0.5f) * 0.1f;
            return;
        }

        printf("[ngrc] building co-occurrence matrix (window=%d, tokens=%d)...\n",
               cfg.svd_window, T);

        // 1. Матрица совместной встречаемости (разреженная через unordered_map)
        //    Для V=2000 полная матрица 4M элементов — допустимо хранить плотно.
        std::vector<float> cooc((size_t)V * V, 0.f);
        int W = cfg.svd_window;
        for (int t = 0; t < T; ++t) {
            int center = ids[t];
            for (int offset = -W; offset <= W; ++offset) {
                if (offset == 0) continue;
                int ctx = t + offset;
                if (ctx < 0 || ctx >= T) continue;
                int context = ids[ctx];
                cooc[(size_t)center * V + context] += 1.f / std::abs(offset);
            }
            if ((t + 1) % 50000 == 0) printf("[ngrc]   cooc %d/%d\n", t + 1, T);
        }

        // 2. PPMI: log( p(i,j) / (p(i) p(j)) ), с обрезкой снизу нулём
        double total = 0.0;
        for (auto v : cooc) total += v;
        if (total < 1.0) { total = 1.0; }
        std::vector<double> row_sum(V, 0.0), col_sum(V, 0.0);
        for (int i = 0; i < V; ++i) {
            for (int j = 0; j < V; ++j) {
                row_sum[i] += cooc[(size_t)i * V + j];
                col_sum[j] += cooc[(size_t)i * V + j];
            }
        }
        std::vector<float> ppmi((size_t)V * V, 0.f);
        for (int i = 0; i < V; ++i) {
            for (int j = 0; j < V; ++j) {
                float c = cooc[(size_t)i * V + j];
                if (c == 0.f) continue;
                double pmi = std::log((c * total) / (row_sum[i] * col_sum[j] + 1e-12));
                ppmi[(size_t)i * V + j] = std::max(0.f, (float)pmi);
            }
        }
        printf("[ngrc] PPMI built, running truncated SVD (d=%d)...\n", d);

        // 3. Усечённый SVD: U (V x d), S (d), V^T (d x V)
        std::vector<float> U, S, Vt;
        truncated_svd_power(ppmi, V, V, d, 50, 1e-4f, U, S, Vt);

        // 4. Эмбеддинги = U * sqrt(S)  (стандартная практика)
        embed.resize((size_t)V * d);
        for (int i = 0; i < V; ++i) {
            for (int j = 0; j < d; ++j) {
                float s = (j < (int)S.size()) ? std::sqrt(std::max(0.f, S[j])) : 0.f;
                embed[(size_t)i * d + j] = U[(size_t)i * d + j] * s;
            }
        }
        printf("[ngrc] SVD embedding init done.\n");
    }

    // ---------- Размерность признаков ----------
    int feature_dim() const {
        int d = cfg.d_model;
        int linear = cfg.k * d;
        int squares = (cfg.p >= 2) ? cfg.k * d : 0;
        int adj_outer = (cfg.k - 1) * d * d;   // перекрёстные члены соседних позиций
        return linear + squares + adj_outer;
    }

    // ---------- Построение признаков ----------
    // tokens: [T], t — текущая позиция (индекс предсказываемого токена).
    // out: [D_phi]
    void build_features(const int32_t* tokens, int t, float* out) const {
        int d = cfg.d_model;
        int idx = 0;
        // 1) Линейные + квадраты каждого задержанного токена
        for (int delay = 0; delay < cfg.k; ++delay) {
            const float* e = &embed[(size_t)tokens[t - delay] * d];
            for (int i = 0; i < d; ++i) out[idx++] = e[i];
            if (cfg.p >= 2)
                for (int i = 0; i < d; ++i) out[idx++] = e[i] * e[i];
        }
        // 2) Перекрёстные члены: e_{t-delay} ⊗ e_{t-delay-1}
        for (int delay = 0; delay + 1 < cfg.k; ++delay) {
            const float* a = &embed[(size_t)tokens[t - delay] * d];
            const float* b = &embed[(size_t)tokens[t - delay - 1] * d];
            for (int i = 0; i < d; ++i) {
                float ai = a[i];
                for (int j = 0; j < d; ++j)
                    out[idx++] = ai * b[j];
            }
        }
    }

    // ---------- Потоковое обучение ridge regression ----------
    void train_ridge_streaming(const std::vector<int32_t>& ids, int max_tokens = 0) {
        int T = (int)ids.size();
        if (max_tokens > 0 && T > max_tokens) T = max_tokens;
        int usable = T - cfg.k - 1;
        if (usable <= 0) throw std::runtime_error("corpus too short for given k");

        D_phi = feature_dim();
        int V = cfg.vocab_size;
        int D = D_phi;
        printf("[ngrc] streaming training: T=%d usable=%d D=%d V=%d\n", T, usable, D, V);

        std::vector<float> G((size_t)D * D, 0.f);
        std::vector<float> B((size_t)V * D, 0.f);
        std::vector<float> feat(D);

        for (int t = cfg.k; t < T - 1; ++t) {
            build_features(ids.data(), t, feat.data());
            int target = ids[t + 1];

            for (int i = 0; i < D; ++i) {
                float fi = feat[i];
                float* Gi = &G[(size_t)i * D];
                for (int j = 0; j <= i; ++j)
                    Gi[j] += fi * feat[j];
            }
            float* Bt = &B[(size_t)target * D];
            for (int i = 0; i < D; ++i) Bt[i] += feat[i];

            if ((t - cfg.k + 1) % 50000 == 0)
                printf("[ngrc]   %d/%d positions\n", t - cfg.k + 1, usable);
        }

        for (int i = 0; i < D; ++i)
            for (int j = i + 1; j < D; ++j)
                G[(size_t)j * D + i] = G[(size_t)i * D + j];

        for (int i = 0; i < D; ++i) G[(size_t)i * D + i] += cfg.beta;

        printf("[ngrc] solving linear system (D=%d)...\n", D);
        W_out = solve_multi_rhs(G, D, B, V);
        if (W_out.empty()) {
            fprintf(stderr, "[ngrc] cholesky failed, retrying with jitter\n");
            for (int i = 0; i < D; ++i) G[(size_t)i * D + i] += 1e-2f;
            W_out = solve_multi_rhs(G, D, B, V);
            if (W_out.empty()) throw std::runtime_error("cholesky failed after jitter");
        }
        printf("[ngrc] training done.\n");
    }

    // ---------- Предсказание следующего токена ----------
    int predict_next(const int32_t* context, float temperature = 0.8f, RNG* rng = nullptr) const {
        int D = D_phi;
        std::vector<float> feat(D);
        build_features(context, cfg.k - 1, feat.data());

        std::vector<float> logits(cfg.vocab_size, 0.f);
        for (int v = 0; v < cfg.vocab_size; ++v) {
            float s = 0.f;
            const float* w = &W_out[(size_t)v * D];
            for (int i = 0; i < D; ++i) s += w[i] * feat[i];
            logits[v] = s;
        }
        if (temperature <= 0.f) {
            int best = 0;
            for (int v = 1; v < cfg.vocab_size; ++v)
                if (logits[v] > logits[best]) best = v;
            return best;
        }
        float mx = -1e30f;
        for (float l : logits) if (l > mx) mx = l;
        float sum = 0.f;
        for (auto& l : logits) { l = std::exp((l - mx) / temperature); sum += l; }
        float r = (rng ? rng->f32() : 0.5f) * sum;
        float cum = 0.f;
        for (int v = 0; v < cfg.vocab_size; ++v) {
            cum += logits[v];
            if (cum >= r) return v;
        }
        return cfg.vocab_size - 1;
    }
};

} // namespace ngrc