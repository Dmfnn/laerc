#pragma once
#include "common.hpp"
#include "tokenizer.hpp"
#include "linalg.hpp"
#include <vector>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <algorithm>

namespace ngrc {

struct LAERCConfig {
    int   vocab_size   = 2000;
    int   d_model      = 32;
    int   k            = 4;
    int   p            = 1;
    int   svd_window   = 5;
    int   svd_tokens   = 200000;
    int   mlp_hidden   = 256;
    float lr           = 1e-3f;
    float lr_min       = 1e-5f;   // ← ДОБАВИТЬ: минимальный LR в конце
    int   total_steps  = 0;       // ← ДОБАВИТЬ: для cosine decay
    float wd           = 1e-4f;
    float clip_norm    = 1.0f;
    float beta1        = 0.9f;
    float beta2        = 0.999f;
    float eps          = 1e-8f;
};

struct LAERCModel {
    LAERCConfig cfg;

    // Фиксированные компоненты (не обучаются)
    std::vector<float> embed;   // [V * d_model]
    int D_phi = 0;

    // Обучаемая MLP
    std::vector<float> W1, b1;  // [D_phi * hidden], [hidden]
    std::vector<float> W2, b2;  // [hidden * V],   [V]

    // Adam-состояние
    std::vector<float> mW1, vW1, mb1, vb1;
    std::vector<float> mW2, vW2, mb2, vb2;
    int64_t t_adam = 0;

    // Буферы для forward/backward (перевыделяются при необходимости)
    std::vector<float> feat, h1_pre, h1_act, logits_buf;
    std::vector<float> dh1_pre, dh1_act, dlogits_buf;

    // ---------- Размерность признаков ----------
    int feature_dim() const {
        int d = cfg.d_model;
        return cfg.k * d + (cfg.p >= 2 ? cfg.k * d : 0) + (cfg.k - 1) * d * d;
    }

    // ---------- SVD-инициализация эмбеддингов (та же логика, что в NGRC) ----------
    void init_embed_svd(const std::vector<int32_t>& ids, int max_tokens) {
        int V = cfg.vocab_size, d = cfg.d_model;
        int T = (int)ids.size();
        if (max_tokens > 0 && T > max_tokens) T = max_tokens;
        RNG rng(42);
        if (T < cfg.svd_window * 2) {
            embed.resize((size_t)V * d);
            for (auto& v : embed) v = (rng.f32() - 0.5f) * 0.1f;
            return;
        }
        printf("[laerc] co-occurrence (window=%d, tokens=%d)...\n", cfg.svd_window, T);
        std::vector<float> cooc((size_t)V * V, 0.f);
        int W = cfg.svd_window;
        for (int t = 0; t < T; ++t) {
            int center = ids[t];
            for (int off = -W; off <= W; ++off) {
                if (off == 0) continue;
                int ctx = t + off;
                if (ctx < 0 || ctx >= T) continue;
                cooc[(size_t)center * V + ids[ctx]] += 1.f / std::abs(off);
            }
        }
        double total = 0.0;
        for (auto v : cooc) total += v;
        if (total < 1.0) total = 1.0;
        std::vector<double> row_sum(V, 0.0), col_sum(V, 0.0);
        for (int i = 0; i < V; ++i)
            for (int j = 0; j < V; ++j) {
                row_sum[i] += cooc[(size_t)i * V + j];
                col_sum[j] += cooc[(size_t)i * V + j];
            }
        std::vector<float> ppmi((size_t)V * V, 0.f);
        for (int i = 0; i < V; ++i)
            for (int j = 0; j < V; ++j) {
                float c = cooc[(size_t)i * V + j];
                if (c == 0.f) continue;
                double pmi = std::log((c * total) / (row_sum[i] * col_sum[j] + 1e-12));
                ppmi[(size_t)i * V + j] = std::max(0.f, (float)pmi);
            }
        printf("[laerc] PPMI done, running truncated SVD (d=%d)...\n", d);
        std::vector<float> U, S, Vt;
        truncated_svd_power(ppmi, V, V, d, 50, 1e-4f, U, S, Vt);
        embed.resize((size_t)V * d);
        for (int i = 0; i < V; ++i)
            for (int j = 0; j < d; ++j) {
                float s = (j < (int)S.size()) ? std::sqrt(std::max(0.f, S[j])) : 0.f;
                embed[(size_t)i * d + j] = U[(size_t)i * d + j] * s;
            }
    }

    // ---------- Построение признаков ----------
    void build_features(const int32_t* tokens, int t, float* out) const {
        int d = cfg.d_model;
        int idx = 0;
        for (int delay = 0; delay < cfg.k; ++delay) {
            const float* e = &embed[(size_t)tokens[t - delay] * d];
            for (int i = 0; i < d; ++i) out[idx++] = e[i];
            if (cfg.p >= 2)
                for (int i = 0; i < d; ++i) out[idx++] = e[i] * e[i];
        }
        for (int delay = 0; delay + 1 < cfg.k; ++delay) {
            const float* a = &embed[(size_t)tokens[t - delay] * d];
            const float* b = &embed[(size_t)tokens[t - delay - 1] * d];
            for (int i = 0; i < d; ++i) {
                float ai = a[i];
                for (int j = 0; j < d; ++j) out[idx++] = ai * b[j];
            }
        }
    }

    // ---------- Инициализация MLP ----------
    void init_mlp(RNG& rng) {
        D_phi = feature_dim();
        int V = cfg.vocab_size, H = cfg.mlp_hidden;
        W1.resize((size_t)D_phi * H); b1.assign(H, 0.f);
        W2.resize((size_t)H * V);     b2.assign(V, 0.f);
        float s1 = 1.0f / std::sqrt((float)D_phi);
        float s2 = 1.0f / std::sqrt((float)H);
        for (auto& w : W1) w = (rng.f32() - 0.5f) * 2.f * s1;
        for (auto& w : W2) w = (rng.f32() - 0.5f) * 2.f * s2;

        auto zero = [](std::vector<float>& v, size_t n) { v.assign(n, 0.f); };
        zero(mW1, W1.size()); zero(vW1, W1.size());
        zero(mb1, b1.size()); zero(vb1, b1.size());
        zero(mW2, W2.size()); zero(vW2, W2.size());
        zero(mb2, b2.size()); zero(vb2, b2.size());
        t_adam = 0;

        feat.resize(D_phi);
        h1_pre.resize(H); h1_act.resize(H);
        logits_buf.resize(V);
        dh1_pre.resize(H); dh1_act.resize(H);
        dlogits_buf.resize(V);
    }

    // ---------- Forward ----------
    void forward(const float* features, float* h1p, float* h1a, float* lg) const {
        int H = cfg.mlp_hidden, V = cfg.vocab_size, D = D_phi;
        for (int i = 0; i < H; ++i) {
            float s = b1[i];
            const float* wcol = &W1[i]; // W1[j*H + i], шаг H
            for (int j = 0; j < D; ++j) s += features[j] * W1[(size_t)j * H + i];
            h1p[i] = s;
        }
        for (int i = 0; i < H; ++i) {
            float x = h1p[i];
            h1a[i] = x / (1.f + std::exp(-x));
        }
        for (int v = 0; v < V; ++v) {
            float s = b2[v];
            for (int i = 0; i < H; ++i) s += h1a[i] * W2[(size_t)i * V + v];
            lg[v] = s;
        }
    }

    // ---------- Backward + accumulate gradients ----------
    void backward(const float* features, const float* h1p, const float* h1a,
                  const float* dlogits,
                  std::vector<float>& gW1, std::vector<float>& gb1,
                  std::vector<float>& gW2, std::vector<float>& gb2) const
    {
        int H = cfg.mlp_hidden, V = cfg.vocab_size, D = D_phi;
        for (int i = 0; i < H; ++i) {
            float hi = h1a[i];
            for (int v = 0; v < V; ++v)
                gW2[(size_t)i * V + v] += hi * dlogits[v];
        }
        for (int v = 0; v < V; ++v) gb2[v] += dlogits[v];

        std::vector<float> dh1a(H, 0.f);
        for (int v = 0; v < V; ++v) {
            float dv = dlogits[v];
            if (dv == 0.f) continue;
            for (int i = 0; i < H; ++i)
                dh1a[i] += dv * W2[(size_t)i * V + v];
        }
        std::vector<float> dh1p(H);
        for (int i = 0; i < H; ++i) {
            float x = h1p[i];
            float sig = 1.f / (1.f + std::exp(-x));
            dh1p[i] = dh1a[i] * sig * (1.f + x * (1.f - sig));
        }
        for (int j = 0; j < D; ++j) {
            float fj = features[j];
            if (fj == 0.f) continue;
            for (int i = 0; i < H; ++i)
                gW1[(size_t)j * H + i] += fj * dh1p[i];
        }
        for (int i = 0; i < H; ++i) gb1[i] += dh1p[i];
    }

    // ---------- Adam update ----------
    void adam_update(std::vector<float>& p, const std::vector<float>& g,
                 std::vector<float>& m, std::vector<float>& v, int64_t t, float current_lr)
    {
        float b1 = cfg.beta1, b2 = cfg.beta2, eps = cfg.eps, wd = cfg.wd;
        float bc1 = 1.f - std::pow(b1, (float)t);
        float bc2 = 1.f - std::pow(b2, (float)t);
        for (size_t i = 0; i < p.size(); ++i) {
            float gi = g[i];
            m[i] = b1 * m[i] + (1.f - b1) * gi;
            v[i] = b2 * v[i] + (1.f - b2) * gi * gi;
            float mh = m[i] / bc1;
            float vh = v[i] / bc2;
            p[i] -= current_lr * (mh / (std::sqrt(vh) + eps) + wd * p[i]);
        }
    }

    // ---------- Обучающий шаг на мини-батче ----------
    // Возвращает средний loss по батчу.
    float train_batch(const std::vector<int32_t>& ids,
                      const std::vector<int>& positions,
                      std::vector<float>& gW1, std::vector<float>& gb1,
                      std::vector<float>& gW2, std::vector<float>& gb2)
    {
        int D = D_phi, H = cfg.mlp_hidden, V = cfg.vocab_size;
        std::fill(gW1.begin(), gW1.end(), 0.f);
        std::fill(gb1.begin(), gb1.end(), 0.f);
        std::fill(gW2.begin(), gW2.end(), 0.f);
        std::fill(gb2.begin(), gb2.end(), 0.f);

        float loss_sum = 0.f;
        int B = (int)positions.size();
        for (int b = 0; b < B; ++b) {
            int t = positions[b];
            build_features(ids.data(), t, feat.data());
            int target = ids[t + 1];
            forward(feat.data(), h1_pre.data(), h1_act.data(), logits_buf.data());

            float mx = -1e30f;
            for (float x : logits_buf) if (x > mx) mx = x;
            float sum = 0.f;
            for (auto& x : logits_buf) { x = std::exp(x - mx); sum += x; }
            float inv_sum = 1.f / sum;
            loss_sum += -(std::log(logits_buf[target] * inv_sum));

            for (int v = 0; v < V; ++v) dlogits_buf[v] = logits_buf[v] * inv_sum;
            dlogits_buf[target] -= 1.f;

            backward(feat.data(), h1_pre.data(), h1_act.data(), dlogits_buf.data(),
                     gW1, gb1, gW2, gb2);
        }
        // Усредняем градиенты
        float inv_b = 1.f / (float)B;
        for (auto& x : gW1) x *= inv_b;
        for (auto& x : gb1) x *= inv_b;
        for (auto& x : gW2) x *= inv_b;
        for (auto& x : gb2) x *= inv_b;

        // Клиппинг по глобальной L2-норме
        float sq = 0.f;
        for (auto x : gW1) sq += x * x;
        for (auto x : gb1) sq += x * x;
        for (auto x : gW2) sq += x * x;
        for (auto x : gb2) sq += x * x;
        float norm = std::sqrt(sq);
        if (cfg.clip_norm > 0.f && norm > cfg.clip_norm) {
            float s = cfg.clip_norm / (norm + 1e-8f);
            for (auto& x : gW1) x *= s;
            for (auto& x : gb1) x *= s;
            for (auto& x : gW2) x *= s;
            for (auto& x : gb2) x *= s;
        }

        t_adam++;
        float current_lr = cfg.lr;
        if (cfg.total_steps > 0) {
            float p = (float)t_adam / (float)cfg.total_steps;
            if (p > 1.f) p = 1.f;
            current_lr = cfg.lr_min + 0.5f * (cfg.lr - cfg.lr_min) * (1.f + std::cos(3.14159265f * p));
        }
        adam_update(W1, gW1, mW1, vW1, t_adam, current_lr);
        adam_update(b1, gb1, mb1, vb1, t_adam, current_lr);
        adam_update(W2, gW2, mW2, vW2, t_adam, current_lr);
        adam_update(b2, gb2, mb2, vb2, t_adam, current_lr);

        return loss_sum / (float)B;
    }

    // ---------- Предсказание ----------
    int predict_next(const int32_t* context, float temperature, RNG* rng) const {
        int D = D_phi, H = cfg.mlp_hidden, V = cfg.vocab_size;
        // build_features ожидает массив, где context[0] — самый старый
        std::vector<float> f(D);
        build_features(context, cfg.k - 1, f.data());
        std::vector<float> h1p(H), h1a(H), lg(V);
        forward(f.data(), h1p.data(), h1a.data(), lg.data());
        if (temperature <= 0.f) {
            int best = 0;
            for (int v = 1; v < V; ++v) if (lg[v] > lg[best]) best = v;
            return best;
        }
        float mx = -1e30f;
        for (float x : lg) if (x > mx) mx = x;
        float sum = 0.f;
        for (auto& x : lg) { x = std::exp((x - mx) / temperature); sum += x; }
        float r = (rng ? rng->f32() : 0.5f) * sum;
        float cum = 0.f;
        for (int v = 0; v < V; ++v) { cum += lg[v]; if (cum >= r) return v; }
        return V - 1;
    }

    // ---------- Сохранение / загрузка ----------
    void save(FILE* f, const BPETokenizer& tok) const {
        const char magic[4] = {'L','A','E','1'};
        fwrite(magic, 1, 4, f);
        fwrite(&cfg, sizeof(LAERCConfig), 1, f);
        fwrite(&D_phi, sizeof(int), 1, f);
        fwrite(embed.data(), sizeof(float), embed.size(), f);
        fwrite(W1.data(), sizeof(float), W1.size(), f);
        fwrite(b1.data(), sizeof(float), b1.size(), f);
        fwrite(W2.data(), sizeof(float), W2.size(), f);
        fwrite(b2.data(), sizeof(float), b2.size(), f);
        tok.save(f);
    }

    static void load(FILE* f, LAERCModel& m, BPETokenizer& tok) {
        char magic[4]; fread(magic, 1, 4, f);
        if (memcmp(magic, "LAE1", 4) != 0) throw std::runtime_error("bad LAERC format");
        fread(&m.cfg, sizeof(LAERCConfig), 1, f);
        fread(&m.D_phi, sizeof(int), 1, f);
        int V = m.cfg.vocab_size, d = m.cfg.d_model, H = m.cfg.mlp_hidden;
        int D = m.D_phi;
        m.embed.resize((size_t)V * d);
        m.W1.resize((size_t)D * H);
        m.b1.resize(H);
        m.W2.resize((size_t)H * V);
        m.b2.resize(V);
        fread(m.embed.data(), sizeof(float), m.embed.size(), f);
        fread(m.W1.data(), sizeof(float), m.W1.size(), f);
        fread(m.b1.data(), sizeof(float), m.b1.size(), f);
        fread(m.W2.data(), sizeof(float), m.W2.size(), f);
        fread(m.b2.data(), sizeof(float), m.b2.size(), f);
        tok.load(f);

        m.feat.resize(D);
        m.h1_pre.resize(H); m.h1_act.resize(H);
        m.logits_buf.resize(V);
        m.dh1_pre.resize(H); m.dh1_act.resize(H);
        m.dlogits_buf.resize(V);
        m.mW1.assign(m.W1.size(), 0.f); m.vW1.assign(m.W1.size(), 0.f);
        m.mb1.assign(m.b1.size(), 0.f); m.vb1.assign(m.b1.size(), 0.f);
        m.mW2.assign(m.W2.size(), 0.f); m.vW2.assign(m.W2.size(), 0.f);
        m.mb2.assign(m.b2.size(), 0.f); m.vb2.assign(m.b2.size(), 0.f);
        m.t_adam = 0;
    }
};

} // namespace ngrc