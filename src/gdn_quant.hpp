#pragma once
#include "gdn.hpp"
#include "quant_ops.hpp"

namespace ngrc {

struct QuantGDNLayer {
    std::vector<float> g_norm1; // [D]
    QuantMatrix W_qkv;          // [3*D x D]
    std::vector<float> conv_w;  // [3*D x K]
    std::vector<float> conv_b;  // [3*D]
    std::vector<float> W_ab;    // [2*H x D] (tiny, kept fp32)
    std::vector<float> b_ab;    // [2*H]
    std::vector<float> g_onorm; // [D]
    QuantMatrix W_g;            // [D x D]
    QuantMatrix W_o;            // [D x D]

    std::vector<float> g_norm2; // [D]
    QuantMatrix W_gate;         // [F x D]
    QuantMatrix W_up;           // [F x D]
    QuantMatrix W_down;         // [D x F]
};

struct GDNQuantModel {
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

        std::vector<BlockQ8_0> x_q8_d;
        std::vector<BlockQ8_0> x_q8_ff;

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
            x_q8_d.resize(static_cast<size_t>((D + QK_BLOCK - 1) / QK_BLOCK));
            x_q8_ff.resize(static_cast<size_t>((F + QK_BLOCK - 1) / QK_BLOCK));
        }
    };

    QuantType qtype = QuantType::Q4_0;
    GDNConfig cfg;
    QuantMatrix embed_q8; // always Q8_0 for crisp embeddings & tied LM head
    std::vector<QuantGDNLayer> layers;
    std::vector<float> g_final;
    QuantMatrix W_head_q8; // used only if !tie_weights (also Q8_0)

    const char* quant_name() const {
        return (qtype == QuantType::Q8_0) ? "Q8_0" : "Q4_0";
    }

    size_t param_count() const {
        size_t V = static_cast<size_t>(cfg.vocab_size);
        size_t D = static_cast<size_t>(cfg.d_model);
        size_t H = static_cast<size_t>(cfg.num_heads);
        size_t L = static_cast<size_t>(cfg.num_layers);
        size_t F = static_cast<size_t>(cfg.d_ff);
        size_t K = static_cast<size_t>(cfg.conv_kernel);
        size_t per_layer = D + 3 * D * D + 3 * D * K + 3 * D + 2 * H * D + 2 * H
                         + D + D * D + D * D + D + 3 * F * D;
        return V * D + L * per_layer + D + (cfg.tie_weights ? 0 : V * D);
    }

    size_t state_bytes() const {
        size_t conv_sz = static_cast<size_t>(3 * cfg.d_model) * static_cast<size_t>(std::max(0, cfg.conv_kernel - 1));
        size_t s_sz    = static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim()) * static_cast<size_t>(cfg.head_dim());
        return static_cast<size_t>(cfg.num_layers) * (conv_sz + s_sz) * sizeof(float);
    }

    static GDNQuantModel quantize_from(const GDNModel& src, QuantType qt) {
        GDNQuantModel qm;
        qm.qtype   = qt;
        qm.cfg     = src.cfg;
        qm.g_final = src.g_final;

        int V = src.cfg.vocab_size;
        int D = src.cfg.d_model;
        int F = src.cfg.d_ff;
        int L = src.cfg.num_layers;

        qm.embed_q8.quantize_from(src.embed, V, D, QuantType::Q8_0);
        if (!src.cfg.tie_weights) {
            qm.W_head_q8.quantize_from(src.W_head, V, D, QuantType::Q8_0);
        }

        qm.layers.resize(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            const auto& sb = src.layers[static_cast<size_t>(l)];
            auto& qb = qm.layers[static_cast<size_t>(l)];
            qb.g_norm1 = sb.g_norm1;
            qb.W_qkv.quantize_from(sb.W_qkv, 3 * D, D, qt);
            qb.conv_w  = sb.conv_w;
            qb.conv_b  = sb.conv_b;
            qb.W_ab    = sb.W_ab;
            qb.b_ab    = sb.b_ab;
            qb.g_onorm = sb.g_onorm;
            qb.W_g.quantize_from(sb.W_g, D, D, qt);
            qb.W_o.quantize_from(sb.W_o, D, D, qt);
            qb.g_norm2 = sb.g_norm2;
            qb.W_gate.quantize_from(sb.W_gate, F, D, qt);
            qb.W_up.quantize_from(sb.W_up,     F, D, qt);
            qb.W_down.quantize_from(sb.W_down, D, F, qt);
        }
        return qm;
    }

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
        embed_q8.dequant_row(tok_id, sc.x.data());

        bool use_pool = (pool && pool->num_threads() > 1 && static_cast<int64_t>(D) * F >= 65536);

        for (int l = 0; l < L; ++l) {
            const auto& blk = layers[static_cast<size_t>(l)];
            GDNModel::rmsnorm_forward(sc.x.data(), blk.g_norm1.data(), sc.u1.data(), D, cfg.norm_eps);
            quantize_row_q8_0(sc.u1.data(), D, sc.x_q8_d.data());

            if (use_pool) {
                pool->parallel_for(0, 4 * D, [&](int64_t idx) {
                    if (idx < 3 * D) {
                        sc.qkv_raw[static_cast<size_t>(idx)] =
                            blk.W_qkv.dot_row(static_cast<int>(idx), sc.x_q8_d.data());
                    } else {
                        int r = static_cast<int>(idx - 3 * D);
                        sc.z_pre[static_cast<size_t>(r)] = blk.W_g.dot_row(r, sc.x_q8_d.data());
                    }
                }, 32);
            } else {
                for (int r = 0; r < 3 * D; ++r) sc.qkv_raw[static_cast<size_t>(r)] = blk.W_qkv.dot_row(r, sc.x_q8_d.data());
                for (int r = 0; r < D; ++r)     sc.z_pre[static_cast<size_t>(r)]   = blk.W_g.dot_row(r, sc.x_q8_d.data());
            }

            for (int r = 0; r < 2 * H; ++r) {
                const float* w = &blk.W_ab[static_cast<size_t>(r) * D];
                float sum = blk.b_ab[static_cast<size_t>(r)];
                for (int c = 0; c < D; ++c) sum += w[c] * sc.u1[static_cast<size_t>(c)];
                sc.ab_pre[static_cast<size_t>(r)] = sum;
            }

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
                sc.qkv_act[static_cast<size_t>(c)] = GDNModel::silu_f(val);
            }

            auto run_head = [&](int h) {
                const float* q_in = &sc.qkv_act[static_cast<size_t>(h) * dh];
                const float* k_in = &sc.qkv_act[static_cast<size_t>(D + h * dh)];
                const float* v_in = &sc.qkv_act[static_cast<size_t>(2 * D + h * dh)];

                float q_sq = GDNModel::L2_NORM_EPS, k_sq = GDNModel::L2_NORM_EPS;
                for (int i = 0; i < dh; ++i) {
                    q_sq += q_in[i] * q_in[i];
                    k_sq += k_in[i] * k_in[i];
                }
                float inv_q = 1.0f / std::sqrt(q_sq);
                float inv_k = 1.0f / std::sqrt(k_sq);

                float alpha = GDNModel::sigmoid_f(sc.ab_pre[static_cast<size_t>(h)]);
                float beta  = GDNModel::sigmoid_f(sc.ab_pre[static_cast<size_t>(H + h)]);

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
                GDNModel::rmsnorm_forward(o_h, &blk.g_onorm[static_cast<size_t>(h) * dh], on_h, dh, cfg.norm_eps);
                for (int i = 0; i < dh; ++i) {
                    size_t idx = static_cast<size_t>(h) * dh + i;
                    sc.o_gated[idx] = on_h[i] * GDNModel::silu_f(sc.z_pre[idx]);
                }
            };

            if (use_pool && H >= 4) {
                pool->parallel_for(0, H, [&](int64_t h) { run_head(static_cast<int>(h)); }, 1);
            } else {
                for (int h = 0; h < H; ++h) run_head(h);
            }

            quantize_row_q8_0(sc.o_gated.data(), D, sc.x_q8_d.data());
            if (use_pool) {
                pool->parallel_for(0, D, [&](int64_t r) {
                    sc.x[static_cast<size_t>(r)] += blk.W_o.dot_row(static_cast<int>(r), sc.x_q8_d.data());
                }, 32);
            } else {
                for (int r = 0; r < D; ++r) {
                    sc.x[static_cast<size_t>(r)] += blk.W_o.dot_row(r, sc.x_q8_d.data());
                }
            }

            GDNModel::rmsnorm_forward(sc.x.data(), blk.g_norm2.data(), sc.u2.data(), D, cfg.norm_eps);
            quantize_row_q8_0(sc.u2.data(), D, sc.x_q8_d.data());
            if (use_pool) {
                pool->parallel_for(0, F, [&](int64_t f) {
                    float sg = blk.W_gate.dot_row(static_cast<int>(f), sc.x_q8_d.data());
                    float su = blk.W_up.dot_row(static_cast<int>(f), sc.x_q8_d.data());
                    sc.mid[static_cast<size_t>(f)] = GDNModel::silu_f(sg) * su;
                }, 32);
                quantize_row_q8_0(sc.mid.data(), F, sc.x_q8_ff.data());
                pool->parallel_for(0, D, [&](int64_t r) {
                    sc.x[static_cast<size_t>(r)] += blk.W_down.dot_row(static_cast<int>(r), sc.x_q8_ff.data());
                }, 32);
            } else {
                for (int f = 0; f < F; ++f) {
                    float sg = blk.W_gate.dot_row(f, sc.x_q8_d.data());
                    float su = blk.W_up.dot_row(f, sc.x_q8_d.data());
                    sc.mid[static_cast<size_t>(f)] = GDNModel::silu_f(sg) * su;
                }
                quantize_row_q8_0(sc.mid.data(), F, sc.x_q8_ff.data());
                for (int r = 0; r < D; ++r) {
                    sc.x[static_cast<size_t>(r)] += blk.W_down.dot_row(r, sc.x_q8_ff.data());
                }
            }
        }

        if (!compute_logits) return;

        GDNModel::rmsnorm_forward(sc.x.data(), g_final.data(), sc.y_norm.data(), D, cfg.norm_eps);
        quantize_row_q8_0(sc.y_norm.data(), D, sc.x_q8_d.data());
        const QuantMatrix& head_m = cfg.tie_weights ? embed_q8 : W_head_q8;
        if (use_pool) {
            pool->parallel_for(0, V, [&](int64_t v) {
                sc.logits[static_cast<size_t>(v)] = head_m.dot_row(static_cast<int>(v), sc.x_q8_d.data());
            }, 64);
        } else {
            for (int v = 0; v < V; ++v) {
                sc.logits[static_cast<size_t>(v)] = head_m.dot_row(v, sc.x_q8_d.data());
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

    void save(FILE* f, const BPETokenizer& tok) const {
        const char magic[4] = {'G', 'D', 'Q', '1'};
        write_exact(f, magic, 4);
        write_i32(f, static_cast<int32_t>(qtype));
        write_i32(f, QK_BLOCK);

        write_i32(f, cfg.vocab_size);
        write_i32(f, cfg.d_model);
        write_i32(f, cfg.num_heads);
        write_i32(f, cfg.num_layers);
        write_i32(f, cfg.d_ff);
        write_i32(f, cfg.conv_kernel);
        write_i32(f, cfg.tie_weights);
        write_f32(f, cfg.norm_eps);

        embed_q8.save(f);
        for (const auto& blk : layers) {
            write_f32_vec(f, blk.g_norm1);
            blk.W_qkv.save(f);
            write_f32_vec(f, blk.conv_w);
            write_f32_vec(f, blk.conv_b);
            write_f32_vec(f, blk.W_ab);
            write_f32_vec(f, blk.b_ab);
            write_f32_vec(f, blk.g_onorm);
            blk.W_g.save(f);
            blk.W_o.save(f);
            write_f32_vec(f, blk.g_norm2);
            blk.W_gate.save(f);
            blk.W_up.save(f);
            blk.W_down.save(f);
        }
        write_f32_vec(f, g_final);
        if (!cfg.tie_weights) W_head_q8.save(f);
        tok.save(f);
    }

    static void load(FILE* f, GDNQuantModel& m, BPETokenizer& tok) {
        char magic[4] = {};
        read_exact(f, magic, 4);
        if (memcmp(magic, "GDQ1", 4) != 0) {
            throw std::runtime_error("invalid GDN quantized format (expected GDQ1)");
        }
        int32_t qt_raw = read_i32(f);
        int32_t qk     = read_i32(f);
        if ((qt_raw != static_cast<int32_t>(QuantType::Q8_0) &&
             qt_raw != static_cast<int32_t>(QuantType::Q4_0)) || qk != QK_BLOCK) {
            throw std::runtime_error("unsupported GDQ1 quantization parameters");
        }
        m.qtype = static_cast<QuantType>(qt_raw);

        m.cfg.vocab_size  = read_i32(f);
        m.cfg.d_model     = read_i32(f);
        m.cfg.num_heads   = read_i32(f);
        m.cfg.num_layers  = read_i32(f);
        m.cfg.d_ff        = read_i32(f);
        m.cfg.conv_kernel = read_i32(f);
        m.cfg.tie_weights = read_i32(f);
        m.cfg.norm_eps    = read_f32(f);
        m.cfg.validate();

        int V = m.cfg.vocab_size;
        int D = m.cfg.d_model;
        int H = m.cfg.num_heads;
        int L = m.cfg.num_layers;
        int F = m.cfg.d_ff;
        int K = m.cfg.conv_kernel;

        m.embed_q8.load(f, QuantType::Q8_0, V, D);
        m.layers.resize(static_cast<size_t>(L));
        for (int l = 0; l < L; ++l) {
            auto& blk = m.layers[static_cast<size_t>(l)];
            read_f32_vec(f, blk.g_norm1, static_cast<size_t>(D));
            blk.W_qkv.load(f, m.qtype, 3 * D, D);
            read_f32_vec(f, blk.conv_w, static_cast<size_t>(3 * D) * K);
            read_f32_vec(f, blk.conv_b, static_cast<size_t>(3 * D));
            read_f32_vec(f, blk.W_ab, static_cast<size_t>(2 * H) * D);
            read_f32_vec(f, blk.b_ab, static_cast<size_t>(2 * H));
            read_f32_vec(f, blk.g_onorm, static_cast<size_t>(D));
            blk.W_g.load(f, m.qtype, D, D);
            blk.W_o.load(f, m.qtype, D, D);
            read_f32_vec(f, blk.g_norm2, static_cast<size_t>(D));
            blk.W_gate.load(f, m.qtype, F, D);
            blk.W_up.load(f, m.qtype, F, D);
            blk.W_down.load(f, m.qtype, D, F);
        }
        read_f32_vec(f, m.g_final, static_cast<size_t>(D));
        if (!m.cfg.tie_weights) {
            m.W_head_q8.load(f, QuantType::Q8_0, V, D);
        } else {
            m.W_head_q8 = QuantMatrix{};
        }
        tok.load(f);
    }
};

} // namespace ngrc
