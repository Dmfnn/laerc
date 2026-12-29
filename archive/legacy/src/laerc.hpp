#pragma once
#include "common.hpp"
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

struct LAERCConfig {
    int   vocab_size = 2000;
    int   d_model    = 32;
    int   k          = 4;
    int   p          = 1;
    int   svd_window = 5;
    int   svd_tokens = 200000;
    int   mlp_hidden = 256;
    float lr         = 1e-3f;
    float wd         = 1e-4f;
    float clip_norm  = 1.0f;
    float beta1      = 0.9f;
    float beta2      = 0.999f;
    float eps        = 1e-8f;
};

struct LAERCModel {
    struct WorkerScratch {
        std::vector<float> feat, h1_pre, h1_act, logits, dlogits, dh1_act, dh1_pre;
        std::vector<float> gW1, gb1, gW2, gb2;

        void init(int D, int H, int V) {
            feat.resize(static_cast<size_t>(D));
            h1_pre.resize(static_cast<size_t>(H));
            h1_act.resize(static_cast<size_t>(H));
            logits.resize(static_cast<size_t>(V));
            dlogits.resize(static_cast<size_t>(V));
            dh1_act.resize(static_cast<size_t>(H));
            dh1_pre.resize(static_cast<size_t>(H));
            gW1.assign(static_cast<size_t>(H) * D, 0.0f);
            gb1.assign(static_cast<size_t>(H), 0.0f);
            gW2.assign(static_cast<size_t>(V) * H, 0.0f);
            gb2.assign(static_cast<size_t>(V), 0.0f);
        }

        void zero_grads() {
            std::fill(gW1.begin(), gW1.end(), 0.0f);
            std::fill(gb1.begin(), gb1.end(), 0.0f);
            std::fill(gW2.begin(), gW2.end(), 0.0f);
            std::fill(gb2.begin(), gb2.end(), 0.0f);
        }
    };

    struct BatchWorkspace {
        std::vector<WorkerScratch> workers;

        void init(int num_workers, int D, int H, int V) {
            int count = std::max(1, num_workers);
            workers.resize(static_cast<size_t>(count));
            for (auto& ws : workers) ws.init(D, H, V);
        }
    };

    LAERCConfig cfg;

    // Fixed PPMI-SVD embeddings [V x d_model] row-major
    std::vector<float> embed;
    int D_phi = 0;

    // Trainable MLP weights stored row-major:
    // W1: [H x D_phi], b1: [H]
    // W2: [V x H],     b2: [V]
    std::vector<float> W1, b1;
    std::vector<float> W2, b2;

    // AdamW optimizer state
    std::vector<float> mW1, vW1, mb1, vb1;
    std::vector<float> mW2, vW2, mb2, vb2;
    int64_t t_adam = 0;

    int feature_dim() const {
        return ngrc_feature_dim(cfg.d_model, cfg.k, cfg.p);
    }

    void init_embed_svd(
        const std::vector<int32_t>& ids, int max_tokens,
        ThreadPool& pool, bool use_cuda = false)
    {
        embed = compute_ppmi_svd_embeddings(
            ids, cfg.vocab_size, cfg.d_model, cfg.svd_window, max_tokens, "laerc", pool, use_cuda);
    }

    void build_features(const int32_t* tokens, int pos, float* out) const {
        ngrc_build_features(embed.data(), cfg.d_model, cfg.k, cfg.p, tokens, pos, out);
    }

    void init_mlp(RNG& rng) {
        D_phi = feature_dim();
        int V = cfg.vocab_size;
        int H = cfg.mlp_hidden;

        W1.resize(static_cast<size_t>(H) * D_phi);
        b1.assign(static_cast<size_t>(H), 0.0f);
        W2.resize(static_cast<size_t>(V) * H);
        b2.assign(static_cast<size_t>(V), 0.0f);

        float scale1 = 1.0f / std::sqrt(static_cast<float>(D_phi));
        float scale2 = 1.0f / std::sqrt(static_cast<float>(H));
        for (float& val : W1) val = (rng.f32() - 0.5f) * 2.0f * scale1;
        for (float& val : W2) val = (rng.f32() - 0.5f) * 2.0f * scale2;

        reset_optimizer();
    }

    void reset_optimizer() {
        mW1.assign(W1.size(), 0.0f); vW1.assign(W1.size(), 0.0f);
        mb1.assign(b1.size(), 0.0f); vb1.assign(b1.size(), 0.0f);
        mW2.assign(W2.size(), 0.0f); vW2.assign(W2.size(), 0.0f);
        mb2.assign(b2.size(), 0.0f); vb2.assign(b2.size(), 0.0f);
        t_adam = 0;
    }

    void forward(const float* features, float* h1p, float* h1a, float* lg) const {
        int H = cfg.mlp_hidden;
        int V = cfg.vocab_size;
        int D = D_phi;

        for (int hid = 0; hid < H; ++hid) {
            const float* w1_row = &W1[static_cast<size_t>(hid) * D];
            float sum = b1[static_cast<size_t>(hid)];
            for (int dim = 0; dim < D; ++dim) {
                sum += w1_row[dim] * features[dim];
            }
            h1p[hid] = sum;
            h1a[hid] = sum / (1.0f + std::exp(-sum));
        }

        for (int tok = 0; tok < V; ++tok) {
            const float* w2_row = &W2[static_cast<size_t>(tok) * H];
            float sum = b2[static_cast<size_t>(tok)];
            for (int hid = 0; hid < H; ++hid) {
                sum += w2_row[hid] * h1a[hid];
            }
            lg[tok] = sum;
        }
    }

    void backward(
        const float* features, const float* h1p, const float* h1a,
        const float* dlogits,
        float* dh1a, float* dh1p,
        std::vector<float>& gW1, std::vector<float>& gb1,
        std::vector<float>& gW2, std::vector<float>& gb2) const
    {
        int H = cfg.mlp_hidden;
        int V = cfg.vocab_size;
        int D = D_phi;

        std::fill(dh1a, dh1a + H, 0.0f);
        for (int tok = 0; tok < V; ++tok) {
            float dv = dlogits[tok];
            if (dv == 0.0f) continue;
            gb2[static_cast<size_t>(tok)] += dv;
            const float* w2_row = &W2[static_cast<size_t>(tok) * H];
            float* gw2_row = &gW2[static_cast<size_t>(tok) * H];
            for (int hid = 0; hid < H; ++hid) {
                gw2_row[hid] += dv * h1a[hid];
                dh1a[hid]    += dv * w2_row[hid];
            }
        }

        for (int hid = 0; hid < H; ++hid) {
            float x = h1p[hid];
            float sig = 1.0f / (1.0f + std::exp(-x));
            dh1p[hid] = dh1a[hid] * sig * (1.0f + x * (1.0f - sig));
        }

        for (int hid = 0; hid < H; ++hid) {
            float dh = dh1p[hid];
            if (dh == 0.0f) continue;
            gb1[static_cast<size_t>(hid)] += dh;
            float* gw1_row = &gW1[static_cast<size_t>(hid) * D];
            for (int dim = 0; dim < D; ++dim) {
                gw1_row[dim] += dh * features[dim];
            }
        }
    }

    void adam_update_parallel(
        std::vector<float>& param, const std::vector<float>& grad,
        std::vector<float>& m, std::vector<float>& v,
        int64_t step, float lr, float grad_scale, float wd, ThreadPool& pool)
    {
        float b1 = cfg.beta1;
        float b2 = cfg.beta2;
        float eps = cfg.eps;
        float bc1 = 1.0f - std::pow(b1, static_cast<float>(step));
        float bc2 = 1.0f - std::pow(b2, static_cast<float>(step));
        float inv_bc1 = 1.0f / bc1;
        float inv_bc2 = 1.0f / bc2;

        auto update_range = [&](int, int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                size_t pos = static_cast<size_t>(idx);
                float g_val = grad[pos] * grad_scale;
                float m_val = b1 * m[pos] + (1.0f - b1) * g_val;
                float v_val = b2 * v[pos] + (1.0f - b2) * g_val * g_val;
                m[pos] = m_val;
                v[pos] = v_val;
                float m_hat = m_val * inv_bc1;
                float v_hat = v_val * inv_bc2;
                param[pos] -= lr * (m_hat / (std::sqrt(v_hat) + eps) + wd * param[pos]);
            }
        };

        int64_t count = static_cast<int64_t>(param.size());
        if (count >= 4096 && pool.num_threads() > 1) {
            pool.parallel_chunks(0, count, update_range, 1024);
        } else {
            update_range(0, 0, count);
        }
    }

    float eval_loss(
        const std::vector<int32_t>& ids,
        const std::vector<int>& positions,
        BatchWorkspace& ws,
        ThreadPool& pool) const
    {
        int count = static_cast<int>(positions.size());
        if (count <= 0) return 0.0f;

        int V = cfg.vocab_size;
        int active = std::min(count, static_cast<int>(ws.workers.size()));
        active = std::min(active, pool.num_threads());
        std::vector<double> worker_loss(static_cast<size_t>(active), 0.0);

        pool.parallel_chunks(0, count, [&](int tid, int64_t beg, int64_t end) {
            WorkerScratch& sc = ws.workers[static_cast<size_t>(tid)];
            double local_loss = 0.0;
            for (int64_t idx = beg; idx < end; ++idx) {
                int pos = positions[static_cast<size_t>(idx)];
                build_features(ids.data(), pos, sc.feat.data());
                int target = ids[static_cast<size_t>(pos + 1)];
                forward(sc.feat.data(), sc.h1_pre.data(), sc.h1_act.data(), sc.logits.data());

                float max_logit = sc.logits[0];
                for (int tok = 1; tok < V; ++tok) {
                    if (sc.logits[static_cast<size_t>(tok)] > max_logit) {
                        max_logit = sc.logits[static_cast<size_t>(tok)];
                    }
                }
                double sum_exp = 0.0;
                for (int tok = 0; tok < V; ++tok) {
                    sum_exp += static_cast<double>(std::exp(sc.logits[static_cast<size_t>(tok)] - max_logit));
                }
                double log_z = static_cast<double>(max_logit) + std::log(sum_exp);
                local_loss += log_z - static_cast<double>(sc.logits[static_cast<size_t>(target)]);
            }
            worker_loss[static_cast<size_t>(tid)] = local_loss;
        }, 1);

        double total = 0.0;
        for (double val : worker_loss) total += val;
        return static_cast<float>(total / static_cast<double>(count));
    }

    float train_batch(
        const std::vector<int32_t>& ids,
        const std::vector<int>& positions,
        BatchWorkspace& ws,
        ThreadPool& pool,
        float lr_override = -1.0f)
    {
        int batch_size = static_cast<int>(positions.size());
        if (batch_size <= 0) return 0.0f;
        float lr = (lr_override > 0.0f) ? lr_override : cfg.lr;

        int V = cfg.vocab_size;
        int active_workers = std::min(batch_size, static_cast<int>(ws.workers.size()));
        active_workers = std::min(active_workers, pool.num_threads());

        std::vector<double> worker_loss(static_cast<size_t>(active_workers), 0.0);

        pool.parallel_chunks(0, batch_size, [&](int tid, int64_t b_begin, int64_t b_end) {
            WorkerScratch& sc = ws.workers[static_cast<size_t>(tid)];
            sc.zero_grads();
            double local_loss = 0.0;

            for (int64_t b_idx = b_begin; b_idx < b_end; ++b_idx) {
                int pos = positions[static_cast<size_t>(b_idx)];
                build_features(ids.data(), pos, sc.feat.data());
                int target = ids[static_cast<size_t>(pos + 1)];

                forward(sc.feat.data(), sc.h1_pre.data(), sc.h1_act.data(), sc.logits.data());

                float max_logit = sc.logits[0];
                for (int tok = 1; tok < V; ++tok) {
                    if (sc.logits[static_cast<size_t>(tok)] > max_logit) {
                        max_logit = sc.logits[static_cast<size_t>(tok)];
                    }
                }
                double sum_exp = 0.0;
                for (int tok = 0; tok < V; ++tok) {
                    float ex = std::exp(sc.logits[static_cast<size_t>(tok)] - max_logit);
                    sc.dlogits[static_cast<size_t>(tok)] = ex;
                    sum_exp += static_cast<double>(ex);
                }
                double log_z = static_cast<double>(max_logit) + std::log(sum_exp);
                local_loss += log_z - static_cast<double>(sc.logits[static_cast<size_t>(target)]);

                float inv_sum = static_cast<float>(1.0 / sum_exp);
                for (int tok = 0; tok < V; ++tok) sc.dlogits[static_cast<size_t>(tok)] *= inv_sum;
                sc.dlogits[static_cast<size_t>(target)] -= 1.0f;

                backward(
                    sc.feat.data(), sc.h1_pre.data(), sc.h1_act.data(),
                    sc.dlogits.data(), sc.dh1_act.data(), sc.dh1_pre.data(),
                    sc.gW1, sc.gb1, sc.gW2, sc.gb2);
            }
            worker_loss[static_cast<size_t>(tid)] = local_loss;
        }, 1);

        double loss_sum = 0.0;
        for (double val : worker_loss) loss_sum += val;

        float inv_batch = 1.0f / static_cast<float>(batch_size);
        WorkerScratch& master = ws.workers[0];

        auto reduce_and_norm = [&](auto getter) -> double {
            std::vector<float>& dst = getter(master);
            int64_t len = static_cast<int64_t>(dst.size());
            if (len >= 4096 && pool.num_threads() > 1) {
                std::vector<double> partial_sq(static_cast<size_t>(pool.num_threads()), 0.0);
                pool.parallel_chunks(0, len, [&](int tid, int64_t beg, int64_t end) {
                    double sq = 0.0;
                    for (int64_t idx = beg; idx < end; ++idx) {
                        size_t pos = static_cast<size_t>(idx);
                        float acc = dst[pos];
                        for (int w = 1; w < active_workers; ++w) {
                            acc += getter(ws.workers[static_cast<size_t>(w)])[pos];
                        }
                        acc *= inv_batch;
                        dst[pos] = acc;
                        sq += static_cast<double>(acc) * acc;
                    }
                    partial_sq[static_cast<size_t>(tid)] = sq;
                }, 1024);
                double total_sq = 0.0;
                for (double s : partial_sq) total_sq += s;
                return total_sq;
            }
            double sq = 0.0;
            for (int64_t idx = 0; idx < len; ++idx) {
                size_t pos = static_cast<size_t>(idx);
                float acc = dst[pos];
                for (int w = 1; w < active_workers; ++w) {
                    acc += getter(ws.workers[static_cast<size_t>(w)])[pos];
                }
                acc *= inv_batch;
                dst[pos] = acc;
                sq += static_cast<double>(acc) * acc;
            }
            return sq;
        };

        double grad_sq = 0.0;
        grad_sq += reduce_and_norm([](WorkerScratch& s) -> std::vector<float>& { return s.gW1; });
        grad_sq += reduce_and_norm([](WorkerScratch& s) -> std::vector<float>& { return s.gb1; });
        grad_sq += reduce_and_norm([](WorkerScratch& s) -> std::vector<float>& { return s.gW2; });
        grad_sq += reduce_and_norm([](WorkerScratch& s) -> std::vector<float>& { return s.gb2; });

        float grad_norm = static_cast<float>(std::sqrt(grad_sq));
        float clip_scale = 1.0f;
        if (cfg.clip_norm > 0.0f && grad_norm > cfg.clip_norm) {
            clip_scale = cfg.clip_norm / (grad_norm + 1e-8f);
        }

        t_adam++;
        adam_update_parallel(W1, master.gW1, mW1, vW1, t_adam, lr, clip_scale, cfg.wd, pool);
        adam_update_parallel(b1, master.gb1, mb1, vb1, t_adam, lr, clip_scale, 0.0f, pool);
        adam_update_parallel(W2, master.gW2, mW2, vW2, t_adam, lr, clip_scale, cfg.wd, pool);
        adam_update_parallel(b2, master.gb2, mb2, vb2, t_adam, lr, clip_scale, 0.0f, pool);

        return static_cast<float>(loss_sum / static_cast<double>(batch_size));
    }

    int predict_next(
        const int32_t* context,
        const SamplingConfig& sampling,
        const std::vector<int32_t>* recent_tokens,
        RNG* rng,
        ThreadPool* pool = nullptr) const
    {
        int D = D_phi;
        int H = cfg.mlp_hidden;
        int V = cfg.vocab_size;
        std::vector<float> feat(static_cast<size_t>(D));
        std::vector<float> h1p(static_cast<size_t>(H));
        std::vector<float> h1a(static_cast<size_t>(H));
        std::vector<float> lg(static_cast<size_t>(V));

        build_features(context, cfg.k - 1, feat.data());

        if (pool && pool->num_threads() > 1 && static_cast<int64_t>(H) * D >= 131072) {
            pool->parallel_for(0, H, [&](int64_t hid) {
                const float* w1_row = &W1[static_cast<size_t>(hid) * D];
                float sum = b1[static_cast<size_t>(hid)];
                for (int dim = 0; dim < D; ++dim) sum += w1_row[dim] * feat[static_cast<size_t>(dim)];
                h1p[static_cast<size_t>(hid)] = sum;
                h1a[static_cast<size_t>(hid)] = sum / (1.0f + std::exp(-sum));
            }, 16);
            pool->parallel_for(0, V, [&](int64_t tok) {
                const float* w2_row = &W2[static_cast<size_t>(tok) * H];
                float sum = b2[static_cast<size_t>(tok)];
                for (int hid = 0; hid < H; ++hid) sum += w2_row[hid] * h1a[static_cast<size_t>(hid)];
                lg[static_cast<size_t>(tok)] = sum;
            }, 64);
        } else {
            forward(feat.data(), h1p.data(), h1a.data(), lg.data());
        }

        return sample_from_logits(lg.data(), V, sampling, recent_tokens, rng);
    }

    void save(FILE* f, const BPETokenizer& tok) const {
        const char magic[4] = {'L', 'A', 'E', '2'};
        write_exact(f, magic, 4);
        write_i32(f, cfg.vocab_size);
        write_i32(f, cfg.d_model);
        write_i32(f, cfg.k);
        write_i32(f, cfg.p);
        write_i32(f, cfg.svd_window);
        write_i32(f, cfg.svd_tokens);
        write_i32(f, cfg.mlp_hidden);
        write_f32(f, cfg.lr);
        write_f32(f, cfg.wd);
        write_f32(f, cfg.clip_norm);
        write_f32(f, cfg.beta1);
        write_f32(f, cfg.beta2);
        write_f32(f, cfg.eps);
        write_i32(f, D_phi);
        write_f32_vec(f, embed);
        write_f32_vec(f, W1);
        write_f32_vec(f, b1);
        write_f32_vec(f, W2);
        write_f32_vec(f, b2);
        tok.save(f);
    }

    static void load(FILE* f, LAERCModel& model, BPETokenizer& tok) {
        char magic[4] = {};
        read_exact(f, magic, 4);
        if (memcmp(magic, "LAE2", 4) != 0) {
            throw std::runtime_error("unsupported or legacy LAERC format (expected LAE2)");
        }
        model.cfg.vocab_size = read_i32(f);
        model.cfg.d_model    = read_i32(f);
        model.cfg.k          = read_i32(f);
        model.cfg.p          = read_i32(f);
        model.cfg.svd_window = read_i32(f);
        model.cfg.svd_tokens = read_i32(f);
        model.cfg.mlp_hidden = read_i32(f);
        model.cfg.lr         = read_f32(f);
        model.cfg.wd         = read_f32(f);
        model.cfg.clip_norm  = read_f32(f);
        model.cfg.beta1      = read_f32(f);
        model.cfg.beta2      = read_f32(f);
        model.cfg.eps        = read_f32(f);
        model.D_phi          = read_i32(f);

        if (model.cfg.vocab_size <= 0 || model.cfg.d_model <= 0 || model.cfg.k <= 0 ||
            model.cfg.mlp_hidden <= 0 || model.D_phi != model.feature_dim()) {
            throw std::runtime_error("invalid LAERC model dimensions");
        }

        size_t V = static_cast<size_t>(model.cfg.vocab_size);
        size_t d = static_cast<size_t>(model.cfg.d_model);
        size_t H = static_cast<size_t>(model.cfg.mlp_hidden);
        size_t D = static_cast<size_t>(model.D_phi);

        read_f32_vec(f, model.embed, V * d);
        read_f32_vec(f, model.W1, H * D);
        read_f32_vec(f, model.b1, H);
        read_f32_vec(f, model.W2, V * H);
        read_f32_vec(f, model.b2, V);
        tok.load(f);
        model.reset_optimizer();
    }
};

} // namespace ngrc
