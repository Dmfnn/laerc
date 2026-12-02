#include "cuda_backend.hpp"
#include "laerc.hpp"
#include "ngrc.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ngrc;

static void usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s train <data.txt> [options]\n", prog);
    printf("  %s chat  <model.bin> [--threads N]\n", prog);
    printf("  %s info  <model.bin>\n", prog);
    printf("\nCommon options:\n");
    printf("  --bpe-size N     размер BPE-словаря (default 2000)\n");
    printf("  --bpe-bytes N    сколько байт для BPE (default 1048576)\n");
    printf("  --k N            глубина памяти (default 4)\n");
    printf("  --p N            1 = без квадратов, 2 = с квадратами (default 1 for LAERC, 2 for NGRC)\n");
    printf("  --d N            размерность эмбеддинга (default 32 for LAERC, 128 for NGRC)\n");
    printf("  --svd-window N   окно для PPMI (default 5)\n");
    printf("  --svd-tokens N   токенов для SVD (0 = весь корпус)\n");
    printf("  --threads N      число CPU-потоков (default 0 = auto)\n");
    printf("  --device MODE    auto | cpu | cuda (default auto)\n");
    printf("  --out PATH       куда сохранить (default model.bin)\n");
    printf("\nMode NGRC (ridge regression, Step 1):\n");
    printf("  --beta F         ridge-регуляризация (default 1.0)\n");
    printf("  --max-tokens N   ограничить обучение ridge\n");
    printf("\nMode LAERC (MLP, Step 2, указывается флагом --mlp):\n");
    printf("  --mlp            включить LAERC вместо ridge\n");
    printf("  --mlp-hidden N   размер скрытого слоя (default 256)\n");
    printf("  --lr F           learning rate (default 1e-3)\n");
    printf("  --wd F           weight decay (default 1e-4)\n");
    printf("  --clip F         gradient clipping (default 1.0, 0 = off)\n");
    printf("  --steps N        число Adam-обновлений (default 50000)\n");
    printf("  --batch N        размер мини-батча (default 8)\n");
    printf("  --log-every N    периодичность логирования шагов (default 100)\n");
    printf("  --seed N         RNG seed (default 42)\n");
}

template <typename SaveFn>
static void save_atomic(const std::string& out_path, SaveFn&& save_fn) {
    std::string tmp_path = out_path + ".tmp";
    {
        FileGuard guard(fopen(tmp_path.c_str(), "wb"));
        if (!guard) throw std::runtime_error("cannot open " + tmp_path + " for writing");
        save_fn(guard.get());
        if (fflush(guard.get()) != 0) throw std::runtime_error("fflush failed on " + tmp_path);
    }
    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        throw std::runtime_error("cannot rename " + tmp_path + " to " + out_path);
    }
}

template <typename PredictFn>
static void run_chat_loop(const BPETokenizer& tok, int k, PredictFn&& predict_fn) {
    RNG rng(12345);
    std::string line;
    float temp = 0.8f;
    int gen_len = 80;
    std::vector<int32_t> history;

    printf("[chat] commands: /temp=X /len=N /reset /quit\n");
    while (true) {
        printf("> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty() || line == "/quit") break;
        if (line == "/reset") {
            history.clear();
            printf("[chat] context reset\n");
            continue;
        }
        if (line.rfind("/temp=", 0) == 0) {
            temp = std::stof(line.substr(6));
            printf("[chat] temp=%g\n", temp);
            continue;
        }
        if (line.rfind("/len=", 0) == 0) {
            gen_len = std::max(1, std::stoi(line.substr(5)));
            printf("[chat] len=%d\n", gen_len);
            continue;
        }

        auto prompt_ids = tok.encode(line);
        history.insert(history.end(), prompt_ids.begin(), prompt_ids.end());

        std::vector<int32_t> ctx(static_cast<size_t>(k), 0);
        size_t hist_len = history.size();
        size_t copy_len = std::min(hist_len, static_cast<size_t>(k));
        for (size_t idx = 0; idx < copy_len; ++idx) {
            ctx[static_cast<size_t>(k) - copy_len + idx] = history[hist_len - copy_len + idx];
        }

        std::vector<int32_t> out;
        out.reserve(static_cast<size_t>(gen_len));
        for (int step = 0; step < gen_len; ++step) {
            int nxt = predict_fn(ctx.data(), temp, &rng);
            out.push_back(nxt);
            history.push_back(nxt);
            for (int idx = 0; idx + 1 < k; ++idx) {
                ctx[static_cast<size_t>(idx)] = ctx[static_cast<size_t>(idx + 1)];
            }
            ctx[static_cast<size_t>(k - 1)] = nxt;
        }
        if (history.size() > static_cast<size_t>(k * 4)) {
            history.erase(history.begin(), history.end() - k);
        }
        printf("%s\n", tok.decode_seq(out).c_str());
    }
}

static bool resolve_use_cuda(const std::string& device_mode) {
    if (device_mode == "cpu") return false;
    if (device_mode == "auto") return cuda::is_available();
    if (device_mode == "cuda") {
        if (!cuda::is_available()) {
#ifdef NGRC_USE_CUDA
            throw std::runtime_error("requested --device cuda, but no CUDA GPU was detected");
#else
            throw std::runtime_error("requested --device cuda, but binary was built without CUDA (use 'make USE_CUDA=1')");
#endif
        }
        return true;
    }
    throw std::runtime_error("unknown --device mode: " + device_mode + " (expected auto|cpu|cuda)");
}

static int run_main(int argc, char** argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 1;
    }
    std::string mode = argv[1];

    if (mode == "train") {
        std::string data_path = argv[2];
        int bpe_size = 2000;
        int bpe_bytes = 1 << 20;
        int max_tokens = 0;
        int threads = 0;
        std::string device_mode = "auto";
        bool use_mlp = false;
        LAERCConfig laerc_cfg;
        NGRCConfig ngrc_cfg;
        std::string out_path = "model.bin";
        int steps = 50000;
        int batch = 8;
        int log_every = 100;
        uint64_t seed = 42;

        for (int idx = 3; idx < argc; ++idx) {
            std::string opt = argv[idx];
            auto next = [&]() -> std::string {
                if (idx + 1 >= argc) throw std::runtime_error("missing value for " + opt);
                return argv[++idx];
            };
            if      (opt == "--bpe-size")   bpe_size  = std::stoi(next());
            else if (opt == "--bpe-bytes")  bpe_bytes = std::stoi(next());
            else if (opt == "--k")          { ngrc_cfg.k = laerc_cfg.k = std::stoi(next()); }
            else if (opt == "--p")          { ngrc_cfg.p = laerc_cfg.p = std::stoi(next()); }
            else if (opt == "--d")          { ngrc_cfg.d_model = laerc_cfg.d_model = std::stoi(next()); }
            else if (opt == "--svd-window") { ngrc_cfg.svd_window = laerc_cfg.svd_window = std::stoi(next()); }
            else if (opt == "--svd-tokens") { ngrc_cfg.svd_tokens = laerc_cfg.svd_tokens = std::stoi(next()); }
            else if (opt == "--threads")    threads = std::stoi(next());
            else if (opt == "--device")     device_mode = next();
            else if (opt == "--beta")       ngrc_cfg.beta = std::stof(next());
            else if (opt == "--max-tokens") max_tokens = std::stoi(next());
            else if (opt == "--out")        out_path = next();
            else if (opt == "--mlp")        use_mlp = true;
            else if (opt == "--mlp-hidden") laerc_cfg.mlp_hidden = std::stoi(next());
            else if (opt == "--lr")         laerc_cfg.lr = std::stof(next());
            else if (opt == "--wd")         laerc_cfg.wd = std::stof(next());
            else if (opt == "--clip")       laerc_cfg.clip_norm = std::stof(next());
            else if (opt == "--steps")      steps = std::stoi(next());
            else if (opt == "--batch")      batch = std::stoi(next());
            else if (opt == "--log-every")  log_every = std::stoi(next());
            else if (opt == "--seed")       seed = static_cast<uint64_t>(std::stoull(next()));
            else throw std::runtime_error("unknown option " + opt);
        }

        if (batch <= 0) throw std::runtime_error("--batch must be > 0");
        if (steps <= 0) throw std::runtime_error("--steps must be > 0");
        if (log_every <= 0) throw std::runtime_error("--log-every must be > 0");

        bool use_cuda = resolve_use_cuda(device_mode);
        ThreadPool pool(threads);
        printf("[main] backend: %s | CPU threads: %d\n",
               use_cuda ? ("CUDA (" + cuda::device_summary() + ")").c_str() : "CPU",
               pool.num_threads());

        std::string text = read_file(data_path);
        printf("[main] data: %zu bytes\n", text.size());

        BPETokenizer tok;
        tok.train(text, std::max(257, bpe_size), bpe_bytes);

        printf("[main] encoding corpus...\n");
        auto t_enc0 = std::chrono::steady_clock::now();
        auto ids = tok.encode(text);
        double enc_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_enc0).count();
        printf("[main] encoded: %zu tokens (%.2fs)\n", ids.size(), enc_sec);

        if (use_mlp) {
            laerc_cfg.vocab_size = tok.vocab_size();
            LAERCModel model;
            model.cfg = laerc_cfg;
            model.init_embed_svd(ids, laerc_cfg.svd_tokens, pool, use_cuda);
            RNG rng(seed);
            model.init_mlp(rng);
            printf("[laerc] D_phi=%d, MLP hidden=%d, steps=%d, batch=%d, lr=%g, backend=%s\n",
                   model.D_phi, laerc_cfg.mlp_hidden, steps, batch, laerc_cfg.lr,
                   use_cuda ? "CUDA" : "CPU");

            int total_tokens = static_cast<int>(ids.size());
            int start_pos = laerc_cfg.k - 1;
            int usable = (total_tokens - 1) - start_pos;
            if (usable <= 0) throw std::runtime_error("corpus too short for given k");

            std::vector<int> positions(static_cast<size_t>(batch));
            RNG sampler(seed + 7);
            double ema_loss = 0.0;
            auto t_train0 = std::chrono::steady_clock::now();

            if (use_cuda) {
                cuda::LaercGpuTrainer trainer(model, ids, batch);
                int steps_since_log = 0;

                for (int step = 1; step <= steps; ++step) {
                    for (int b_idx = 0; b_idx < batch; ++b_idx) {
                        positions[static_cast<size_t>(b_idx)] = start_pos + sampler.below(usable);
                    }
                    trainer.train_step(positions.data(), batch);
                    steps_since_log++;

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        float avg_loss = trainer.fetch_and_reset_loss(steps_since_log);
                        steps_since_log = 0;
                        ema_loss = (step == 1) ? static_cast<double>(avg_loss)
                                               : (0.9 * ema_loss + 0.1 * static_cast<double>(avg_loss));
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double steps_per_sec = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        printf("[laerc-gpu] step %6d  loss %.4f  ema %.4f  ppl %.2f  (%.1f steps/s)\n",
                               step, avg_loss, ema_loss, std::exp(ema_loss), steps_per_sec);
                        fflush(stdout);
                    }
                    if (step % 5000 == 0 && step < steps) {
                        trainer.download_weights(model);
                        save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
                        printf("[laerc-gpu] checkpoint saved -> %s\n", out_path.c_str());
                    }
                }
                trainer.download_weights(model);
            } else {
                LAERCModel::BatchWorkspace workspace;
                workspace.init(std::min(batch, pool.num_threads()),
                               model.D_phi, laerc_cfg.mlp_hidden, laerc_cfg.vocab_size);

                for (int step = 1; step <= steps; ++step) {
                    for (int b_idx = 0; b_idx < batch; ++b_idx) {
                        positions[static_cast<size_t>(b_idx)] = start_pos + sampler.below(usable);
                    }
                    float loss = model.train_batch(ids, positions, workspace, pool);
                    ema_loss = (step == 1) ? static_cast<double>(loss)
                                           : (0.98 * ema_loss + 0.02 * static_cast<double>(loss));

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double steps_per_sec = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        printf("[laerc] step %6d  loss %.4f  ema %.4f  ppl %.2f  (%.1f steps/s)\n",
                               step, loss, ema_loss, std::exp(ema_loss), steps_per_sec);
                        fflush(stdout);
                    }
                    if (step % 5000 == 0 && step < steps) {
                        save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
                        printf("[laerc] checkpoint saved -> %s\n", out_path.c_str());
                    }
                }
            }

            save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
            printf("[main] saved %s\n", out_path.c_str());
            return 0;
        } else {
            ngrc_cfg.vocab_size = tok.vocab_size();
            NGRCModel model;
            model.cfg = ngrc_cfg;
            model.init_embed_svd(ids, ngrc_cfg.svd_tokens, pool, use_cuda);
            model.train_ridge_streaming(ids, max_tokens, pool, use_cuda);

            save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
            printf("[main] saved %s\n", out_path.c_str());
            return 0;
        }
    } else if (mode == "chat") {
        std::string model_path = argv[2];
        int threads = 0;
        for (int idx = 3; idx < argc; ++idx) {
            std::string opt = argv[idx];
            if (opt == "--threads" && idx + 1 < argc) {
                threads = std::stoi(argv[++idx]);
            } else {
                throw std::runtime_error("unknown option " + opt);
            }
        }

        ThreadPool pool(threads);
        FileGuard guard(fopen(model_path.c_str(), "rb"));
        if (!guard) throw std::runtime_error("cannot open " + model_path);

        char magic[4] = {};
        read_exact(guard.get(), magic, 4);
        if (fseek(guard.get(), 0, SEEK_SET) != 0) throw std::runtime_error("fseek failed");

        BPETokenizer tok;
        if (memcmp(magic, "LAE2", 4) == 0) {
            LAERCModel model;
            LAERCModel::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: LAERC (LAE2), vocab=%d d=%d k=%d D_phi=%d hidden=%d threads=%d\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.k,
                   model.D_phi, model.cfg.mlp_hidden, pool.num_threads());
            run_chat_loop(tok, model.cfg.k, [&](const int32_t* ctx, float temp, RNG* rng) {
                return model.predict_next(ctx, temp, rng, &pool);
            });
            return 0;
        } else if (memcmp(magic, "NGR3", 4) == 0) {
            NGRCModel model;
            NGRCModel::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: NGRC (NGR3), vocab=%d d=%d k=%d D_phi=%d threads=%d\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.k,
                   model.D_phi, pool.num_threads());
            run_chat_loop(tok, model.cfg.k, [&](const int32_t* ctx, float temp, RNG* rng) {
                return model.predict_next(ctx, temp, rng, &pool);
            });
            return 0;
        } else if (memcmp(magic, "LAE1", 4) == 0 || memcmp(magic, "NGR2", 4) == 0) {
            throw std::runtime_error("legacy model format detected; please retrain with fixed engine");
        } else {
            throw std::runtime_error("unknown model file format");
        }
    } else if (mode == "info") {
        std::string model_path = argv[2];
        FileGuard guard(fopen(model_path.c_str(), "rb"));
        if (!guard) throw std::runtime_error("cannot open " + model_path);

        char magic[4] = {};
        read_exact(guard.get(), magic, 4);
        if (fseek(guard.get(), 0, SEEK_END) != 0) throw std::runtime_error("fseek failed");
        long sz = ftell(guard.get());
        if (fseek(guard.get(), 0, SEEK_SET) != 0) throw std::runtime_error("fseek failed");

        double mb = static_cast<double>(sz) / (1024.0 * 1024.0);
        if (memcmp(magic, "LAE2", 4) == 0) {
            LAERCModel model;
            BPETokenizer tok;
            LAERCModel::load(guard.get(), model, tok);
            printf("format: LAERC (LAE2), size: %.2f MB\n", mb);
            printf("vocab=%d d_model=%d k=%d p=%d D_phi=%d mlp_hidden=%d\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.k, model.cfg.p,
                   model.D_phi, model.cfg.mlp_hidden);
        } else if (memcmp(magic, "NGR3", 4) == 0) {
            NGRCModel model;
            BPETokenizer tok;
            NGRCModel::load(guard.get(), model, tok);
            printf("format: NGRC (NGR3), size: %.2f MB\n", mb);
            printf("vocab=%d d_model=%d k=%d p=%d D_phi=%d beta=%g\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.k, model.cfg.p,
                   model.D_phi, model.cfg.beta);
        } else if (memcmp(magic, "LAE1", 4) == 0) {
            printf("format: LAERC legacy (LAE1), size: %.2f MB\n", mb);
        } else if (memcmp(magic, "NGR2", 4) == 0) {
            printf("format: NGRC legacy (NGR2), size: %.2f MB\n", mb);
        } else {
            printf("unknown format, size: %.2f MB\n", mb);
        }
        return 0;
    }

    usage(argv[0]);
    return 1;
}

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& ex) {
        fprintf(stderr, "[error] %s\n", ex.what());
        return 1;
    }
}
