#include "corpus.hpp"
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
    printf("  %s tokenize <data.txt> [options] --out <tokens.bin>\n", prog);
    printf("  %s train    <data.txt|tokens.bin> [options]\n", prog);
    printf("  %s chat     <model.bin> [--threads N]\n", prog);
    printf("  %s info     <model.bin|tokens.bin>\n", prog);
    printf("\nCommon options:\n");
    printf("  --bpe-size N     размер BPE-словаря (default 2000)\n");
    printf("  --bpe-bytes N    сколько байт для обучения BPE (default 1048576)\n");
    printf("  --k N            глубина памяти (default 4)\n");
    printf("  --p N            1 = без квадратов, 2 = с квадратами (default 1 for LAERC, 2 for NGRC)\n");
    printf("  --d N            размерность эмбеддинга (default 32 for LAERC, 128 for NGRC)\n");
    printf("  --svd-window N   окно для PPMI (default 5)\n");
    printf("  --svd-tokens N   токенов для SVD (0 = весь train-сплит)\n");
    printf("  --threads N      число CPU-потоков (default 0 = auto)\n");
    printf("  --device MODE    auto | cpu | cuda (default auto)\n");
    printf("  --out PATH       куда сохранить (default model.bin / tokens.bin)\n");
    printf("\nMode NGRC (ridge regression):\n");
    printf("  --beta F         ridge-регуляризация (default 1.0)\n");
    printf("  --max-tokens N   ограничить обучение ridge\n");
    printf("\nMode LAERC (MLP, указывается флагом --mlp):\n");
    printf("  --mlp            включить LAERC вместо ridge\n");
    printf("  --mlp-hidden N   размер скрытого слоя (default 256)\n");
    printf("  --lr F           максимальный learning rate (default 1e-3)\n");
    printf("  --min-lr F       минимальный cosine LR (default lr * 0.05)\n");
    printf("  --warmup N       шагов линейного warmup (default 500)\n");
    printf("  --wd F           weight decay (default 1e-4)\n");
    printf("  --clip F         gradient clipping (default 1.0, 0 = off)\n");
    printf("  --steps N        число Adam-обновлений (default 50000)\n");
    printf("  --batch N        размер мини-батча (default 8)\n");
    printf("  --val-split F    доля корпуса на валидацию (default 0.02, 0 = off)\n");
    printf("  --val-every N    как часто считать val_ppl (default 1000)\n");
    printf("  --val-samples N  число позиций для оценки val_ppl (default 512)\n");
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

static std::string unescape_stop(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t idx = 0; idx < raw.size(); ++idx) {
        if (raw[idx] == '\\' && idx + 1 < raw.size()) {
            char next = raw[idx + 1];
            if (next == 'n') { out.push_back('\n'); ++idx; continue; }
            if (next == 't') { out.push_back('\t'); ++idx; continue; }
            if (next == '\\') { out.push_back('\\'); ++idx; continue; }
        }
        out.push_back(raw[idx]);
    }
    return out;
}

template <typename PredictFn>
static void run_chat_loop(const BPETokenizer& tok, int k, PredictFn&& predict_fn) {
    RNG rng(12345);
    std::string line;
    SamplingConfig sampling;
    int gen_len = 80;
    std::string stop_str;
    std::vector<int32_t> history;

    printf("[chat] commands: /temp=X /topp=X /topk=N /rep=X /len=N /stop=STR|off /reset /quit\n");
    printf("[chat] sampling: temp=%g top_p=%g top_k=%d rep=%g len=%d\n",
           sampling.temperature, sampling.top_p, sampling.top_k, sampling.rep_penalty, gen_len);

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
            sampling.temperature = std::stof(line.substr(6));
            printf("[chat] temp=%g\n", sampling.temperature);
            continue;
        }
        if (line.rfind("/topp=", 0) == 0) {
            sampling.top_p = std::stof(line.substr(6));
            printf("[chat] top_p=%g\n", sampling.top_p);
            continue;
        }
        if (line.rfind("/topk=", 0) == 0) {
            sampling.top_k = std::max(0, std::stoi(line.substr(6)));
            printf("[chat] top_k=%d\n", sampling.top_k);
            continue;
        }
        if (line.rfind("/rep=", 0) == 0) {
            sampling.rep_penalty = std::max(1.0f, std::stof(line.substr(5)));
            printf("[chat] rep_penalty=%g\n", sampling.rep_penalty);
            continue;
        }
        if (line.rfind("/len=", 0) == 0) {
            gen_len = std::max(1, std::stoi(line.substr(5)));
            printf("[chat] len=%d\n", gen_len);
            continue;
        }
        if (line.rfind("/stop=", 0) == 0) {
            std::string arg = line.substr(6);
            stop_str = (arg == "off") ? std::string() : unescape_stop(arg);
            printf("[chat] stop=%s\n", stop_str.empty() ? "off" : arg.c_str());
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

        std::string generated;
        size_t printed = 0;
        bool hit_stop = false;

        for (int step = 0; step < gen_len; ++step) {
            int nxt = predict_fn(ctx.data(), sampling, &history, &rng);
            history.push_back(nxt);
            for (int idx = 0; idx + 1 < k; ++idx) {
                ctx[static_cast<size_t>(idx)] = ctx[static_cast<size_t>(idx + 1)];
            }
            ctx[static_cast<size_t>(k - 1)] = nxt;

            generated += tok.decode(nxt);
            if (!stop_str.empty()) {
                size_t found = generated.find(stop_str);
                if (found != std::string::npos) {
                    if (found > printed) {
                        fwrite(generated.data() + printed, 1, found - printed, stdout);
                        printed = found;
                    }
                    hit_stop = true;
                    break;
                }
                size_t safe = (generated.size() >= stop_str.size())
                                  ? (generated.size() - stop_str.size() + 1)
                                  : 0;
                if (safe > printed) {
                    fwrite(generated.data() + printed, 1, safe - printed, stdout);
                    fflush(stdout);
                    printed = safe;
                }
            } else {
                if (generated.size() > printed) {
                    fwrite(generated.data() + printed, 1, generated.size() - printed, stdout);
                    fflush(stdout);
                    printed = generated.size();
                }
            }
        }
        if (!hit_stop && generated.size() > printed) {
            fwrite(generated.data() + printed, 1, generated.size() - printed, stdout);
        }
        printf("\n");
        fflush(stdout);

        size_t max_hist = static_cast<size_t>(std::max(k * 4, sampling.rep_window * 2));
        if (history.size() > max_hist) {
            history.erase(history.begin(), history.end() - static_cast<ptrdiff_t>(max_hist));
        }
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

    if (mode == "tokenize") {
        std::string data_path = argv[2];
        int bpe_size = 2000;
        int bpe_bytes = 1 << 20;
        int threads = 0;
        std::string out_path = "tokens.bin";

        for (int idx = 3; idx < argc; ++idx) {
            std::string opt = argv[idx];
            auto next = [&]() -> std::string {
                if (idx + 1 >= argc) throw std::runtime_error("missing value for " + opt);
                return argv[++idx];
            };
            if      (opt == "--bpe-size")  bpe_size  = std::stoi(next());
            else if (opt == "--bpe-bytes") bpe_bytes = std::stoi(next());
            else if (opt == "--threads")   threads   = std::stoi(next());
            else if (opt == "--out")       out_path  = next();
            else throw std::runtime_error("unknown option " + opt);
        }

        ThreadPool pool(threads);
        printf("[tokenize] using %d CPU thread(s)\n", pool.num_threads());
        tokenize_file_to_bin(data_path, out_path, bpe_size, bpe_bytes, pool);
        return 0;
    }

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
        int warmup_steps = 500;
        float min_lr = -1.0f;
        float val_split = 0.02f;
        int val_every = 1000;
        int val_samples = 512;
        uint64_t seed = 42;

        for (int idx = 3; idx < argc; ++idx) {
            std::string opt = argv[idx];
            auto next = [&]() -> std::string {
                if (idx + 1 >= argc) throw std::runtime_error("missing value for " + opt);
                return argv[++idx];
            };
            if      (opt == "--bpe-size")    bpe_size     = std::stoi(next());
            else if (opt == "--bpe-bytes")   bpe_bytes    = std::stoi(next());
            else if (opt == "--k")           { ngrc_cfg.k = laerc_cfg.k = std::stoi(next()); }
            else if (opt == "--p")           { ngrc_cfg.p = laerc_cfg.p = std::stoi(next()); }
            else if (opt == "--d")           { ngrc_cfg.d_model = laerc_cfg.d_model = std::stoi(next()); }
            else if (opt == "--svd-window")  { ngrc_cfg.svd_window = laerc_cfg.svd_window = std::stoi(next()); }
            else if (opt == "--svd-tokens")  { ngrc_cfg.svd_tokens = laerc_cfg.svd_tokens = std::stoi(next()); }
            else if (opt == "--threads")     threads      = std::stoi(next());
            else if (opt == "--device")      device_mode  = next();
            else if (opt == "--beta")        ngrc_cfg.beta = std::stof(next());
            else if (opt == "--max-tokens")  max_tokens   = std::stoi(next());
            else if (opt == "--out")         out_path     = next();
            else if (opt == "--mlp")         use_mlp      = true;
            else if (opt == "--mlp-hidden")  laerc_cfg.mlp_hidden = std::stoi(next());
            else if (opt == "--lr")          laerc_cfg.lr = std::stof(next());
            else if (opt == "--min-lr")      min_lr       = std::stof(next());
            else if (opt == "--warmup")      warmup_steps = std::stoi(next());
            else if (opt == "--wd")          laerc_cfg.wd = std::stof(next());
            else if (opt == "--clip")        laerc_cfg.clip_norm = std::stof(next());
            else if (opt == "--steps")       steps        = std::stoi(next());
            else if (opt == "--batch")       batch        = std::stoi(next());
            else if (opt == "--val-split")   val_split    = std::stof(next());
            else if (opt == "--val-every")   val_every    = std::stoi(next());
            else if (opt == "--val-samples") val_samples  = std::stoi(next());
            else if (opt == "--log-every")   log_every    = std::stoi(next());
            else if (opt == "--seed")        seed         = static_cast<uint64_t>(std::stoull(next()));
            else throw std::runtime_error("unknown option " + opt);
        }

        if (batch <= 0) throw std::runtime_error("--batch must be > 0");
        if (steps <= 0) throw std::runtime_error("--steps must be > 0");
        if (log_every <= 0) throw std::runtime_error("--log-every must be > 0");
        if (val_split < 0.0f || val_split >= 0.5f) throw std::runtime_error("--val-split must be in [0, 0.5)");
        if (min_lr < 0.0f) min_lr = laerc_cfg.lr * 0.05f;
        warmup_steps = std::max(0, std::min(warmup_steps, steps / 2));

        bool use_cuda = resolve_use_cuda(device_mode);
        ThreadPool pool(threads);
        printf("[main] backend: %s | CPU threads: %d\n",
               use_cuda ? ("CUDA (" + cuda::device_summary() + ")").c_str() : "CPU",
               pool.num_threads());

        BPETokenizer tok;
        std::vector<int32_t> ids;
        load_corpus_auto(data_path, bpe_size, bpe_bytes, pool, tok, ids);

        if (use_mlp) {
            laerc_cfg.vocab_size = tok.vocab_size();
            int total_tokens = static_cast<int>(ids.size());
            int start_pos = laerc_cfg.k - 1;
            int train_end = total_tokens;
            std::vector<int> val_positions;

            if (val_split > 0.0f && total_tokens >= 200) {
                int split_idx = static_cast<int>(static_cast<double>(total_tokens) * (1.0 - val_split));
                if (split_idx > start_pos + 32 && (total_tokens - split_idx) > laerc_cfg.k + 16) {
                    train_end = split_idx;
                    int val_lo = split_idx + laerc_cfg.k - 1;
                    int val_hi = total_tokens - 1;
                    int val_usable = val_hi - val_lo;
                    int count = std::min(val_samples, val_usable);
                    val_positions.reserve(static_cast<size_t>(count));
                    RNG val_rng(seed + 999);
                    for (int idx = 0; idx < count; ++idx) {
                        val_positions.push_back(val_lo + val_rng.below(val_usable));
                    }
                }
            }

            int usable = (train_end - 1) - start_pos;
            if (usable <= 0) throw std::runtime_error("corpus too short for given k");

            // Restrict SVD strictly to train split so validation has zero leakage.
            int svd_limit = (laerc_cfg.svd_tokens > 0)
                                ? std::min(laerc_cfg.svd_tokens, train_end)
                                : train_end;

            LAERCModel model;
            model.cfg = laerc_cfg;
            model.init_embed_svd(ids, svd_limit, pool, use_cuda);
            RNG rng(seed);
            model.init_mlp(rng);

            printf("[laerc] D_phi=%d, hidden=%d, steps=%d, batch=%d, lr=%g->%g (warmup=%d), train_tok=%d, val_pos=%zu\n",
                   model.D_phi, laerc_cfg.mlp_hidden, steps, batch, laerc_cfg.lr, min_lr,
                   warmup_steps, train_end, val_positions.size());

            std::vector<int> positions(static_cast<size_t>(batch));
            RNG sampler(seed + 7);
            double ema_loss = 0.0;
            float best_val_loss = 1e30f;
            auto t_train0 = std::chrono::steady_clock::now();

            if (use_cuda) {
                cuda::LaercGpuTrainer trainer(model, ids, batch);
                int steps_since_log = 0;

                for (int step = 1; step <= steps; ++step) {
                    float cur_lr = cosine_lr_schedule(step, steps, laerc_cfg.lr, min_lr, warmup_steps);
                    for (int b_idx = 0; b_idx < batch; ++b_idx) {
                        positions[static_cast<size_t>(b_idx)] = start_pos + sampler.below(usable);
                    }
                    trainer.train_step(positions.data(), batch, cur_lr);
                    steps_since_log++;

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        float avg_loss = trainer.fetch_and_reset_loss(steps_since_log);
                        steps_since_log = 0;
                        ema_loss = (step == 1) ? static_cast<double>(avg_loss)
                                               : (0.9 * ema_loss + 0.1 * static_cast<double>(avg_loss));
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double steps_per_sec = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        printf("[laerc-gpu] step %6d  lr %.2e  loss %.4f  ema %.4f  ppl %.2f  (%.1f steps/s)\n",
                               step, cur_lr, avg_loss, ema_loss, std::exp(ema_loss), steps_per_sec);
                        fflush(stdout);
                    }
                    if (!val_positions.empty() && val_every > 0 &&
                        (step % val_every == 0 || step == steps)) {
                        float val_loss = trainer.eval_loss(val_positions);
                        bool is_best = val_loss < best_val_loss;
                        if (is_best) best_val_loss = val_loss;
                        printf("[laerc-gpu] step %6d  VAL loss %.4f  VAL ppl %.2f%s\n",
                               step, val_loss, std::exp(val_loss), is_best ? "  *best*" : "");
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
                    float cur_lr = cosine_lr_schedule(step, steps, laerc_cfg.lr, min_lr, warmup_steps);
                    for (int b_idx = 0; b_idx < batch; ++b_idx) {
                        positions[static_cast<size_t>(b_idx)] = start_pos + sampler.below(usable);
                    }
                    float loss = model.train_batch(ids, positions, workspace, pool, cur_lr);
                    ema_loss = (step == 1) ? static_cast<double>(loss)
                                           : (0.98 * ema_loss + 0.02 * static_cast<double>(loss));

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double steps_per_sec = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        printf("[laerc] step %6d  lr %.2e  loss %.4f  ema %.4f  ppl %.2f  (%.1f steps/s)\n",
                               step, cur_lr, loss, ema_loss, std::exp(ema_loss), steps_per_sec);
                        fflush(stdout);
                    }
                    if (!val_positions.empty() && val_every > 0 &&
                        (step % val_every == 0 || step == steps)) {
                        float val_loss = model.eval_loss(ids, val_positions, workspace, pool);
                        bool is_best = val_loss < best_val_loss;
                        if (is_best) best_val_loss = val_loss;
                        printf("[laerc] step %6d  VAL loss %.4f  VAL ppl %.2f%s\n",
                               step, val_loss, std::exp(val_loss), is_best ? "  *best*" : "");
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
    }

    if (mode == "chat") {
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
        if (fseeko(guard.get(), 0, SEEK_SET) != 0) throw std::runtime_error("fseeko failed");

        BPETokenizer tok;
        if (memcmp(magic, "LAE2", 4) == 0) {
            LAERCModel model;
            LAERCModel::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: LAERC (LAE2), vocab=%d d=%d k=%d D_phi=%d hidden=%d threads=%d\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.k,
                   model.D_phi, model.cfg.mlp_hidden, pool.num_threads());
            run_chat_loop(tok, model.cfg.k,
                          [&](const int32_t* ctx, const SamplingConfig& sampling,
                              const std::vector<int32_t>* recent, RNG* rng) {
                              return model.predict_next(ctx, sampling, recent, rng, &pool);
                          });
            return 0;
        } else if (memcmp(magic, "NGR3", 4) == 0) {
            NGRCModel model;
            NGRCModel::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: NGRC (NGR3), vocab=%d d=%d k=%d D_phi=%d threads=%d\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.k,
                   model.D_phi, pool.num_threads());
            run_chat_loop(tok, model.cfg.k,
                          [&](const int32_t* ctx, const SamplingConfig& sampling,
                              const std::vector<int32_t>* recent, RNG* rng) {
                              return model.predict_next(ctx, sampling, recent, rng, &pool);
                          });
            return 0;
        } else if (memcmp(magic, "LAE1", 4) == 0 || memcmp(magic, "NGR2", 4) == 0) {
            throw std::runtime_error("legacy model format detected; please retrain with fixed engine");
        } else {
            throw std::runtime_error("unknown model file format");
        }
    }

    if (mode == "info") {
        std::string path = argv[2];
        FileGuard guard(fopen(path.c_str(), "rb"));
        if (!guard) throw std::runtime_error("cannot open " + path);

        char magic[4] = {};
        read_exact(guard.get(), magic, 4);
        int64_t sz = file_size_bytes(guard.get());
        if (fseeko(guard.get(), 0, SEEK_SET) != 0) throw std::runtime_error("fseeko failed");

        double mb = static_cast<double>(sz) / (1024.0 * 1024.0);
        if (memcmp(magic, "TOK1", 4) == 0) {
            guard.close();
            TokenCorpusHeader hdr = inspect_token_corpus(path);
            printf("format: Tokenized Corpus (TOK1), size: %.2f MB\n", mb);
            printf("vocab=%d tokens=%lld\n", hdr.vocab_size, static_cast<long long>(hdr.num_tokens));
        } else if (memcmp(magic, "LAE2", 4) == 0) {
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
