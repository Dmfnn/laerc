#pragma once
#include "laerc_v2.hpp"
#include "quant_ops.hpp"

namespace ngrc {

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
