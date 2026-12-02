#include "ngrc.hpp"
#include "laerc.hpp"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>

using namespace ngrc;

static void usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s train <data.txt> [options]\n", prog);
    printf("  %s chat  <model.bin>\n", prog);
    printf("  %s info  <model.bin>\n", prog);
    printf("\nCommon options:\n");
    printf("  --bpe-size N     размер BPE-словаря (default 2000)\n");
    printf("  --bpe-bytes N    сколько байт для BPE (default 1048576)\n");
    printf("  --k N            глубина памяти (default 4)\n");
    printf("  --p N            1 = без квадратов, 2 = с квадратами (default 1)\n");
    printf("  --d N            размерность эмбеддинга (default 32)\n");
    printf("  --svd-window N   окно для PPMI (default 5)\n");
    printf("  --svd-tokens N   токенов для SVD (0 = весь корпус)\n");
    printf("  --out PATH       куда сохранить (default model.bin)\n");
    printf("\nMode NGRC (ridge regression, Step 1):\n");
    printf("  --beta F         ridge-регуляризация (default 1.0)\n");
    printf("  --max-tokens N   ограничить обучение ridge\n");
    printf("\nMode LAERC (MLP, Step 2, указывается флагом --mlp):\n");
    printf("  --mlp            включить LAERC вместо ridge\n");
    printf("  --mlp-hidden N   размер скрытого слоя (default 256)\n");
    printf("  --lr F           начальный learning rate (default 1e-3)\n");
    printf("  --lr-min F       минимальный learning rate для cosine decay (default 1e-5)\n");
    printf("  --wd F           weight decay (default 1e-4)\n");
    printf("  --clip F         gradient clipping (default 1.0, 0 = off)\n");
    printf("  --steps N        число Adam-обновлений (default 50000)\n");
    printf("  --batch N        размер мини-батча (default 8)\n");
    printf("  --seed N         RNG seed (default 42)\n");
}

int main(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }
    std::string mode = argv[1];

    if (mode == "train") {
        std::string data_path = argv[2];
        int bpe_size = 2000, bpe_bytes = 1 << 20;
        int max_tokens = 0;
        bool use_mlp = false;
        LAERCConfig laerc_cfg;
        NGRCConfig ngrc_cfg;
        std::string out_path = "model.bin";
        int steps = 50000, batch = 8;
        uint64_t seed = 42;

        for (int i = 3; i < argc; ++i) {
            std::string k = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); }
                return argv[++i];
            };
            if      (k == "--bpe-size")   bpe_size  = std::stoi(next());
            else if (k == "--bpe-bytes")  bpe_bytes = std::stoi(next());
            else if (k == "--k")          { ngrc_cfg.k = laerc_cfg.k = std::stoi(next()); }
            else if (k == "--p")          { ngrc_cfg.p = laerc_cfg.p = std::stoi(next()); }
            else if (k == "--d")          { ngrc_cfg.d_model = laerc_cfg.d_model = std::stoi(next()); }
            else if (k == "--svd-window") { ngrc_cfg.svd_window = laerc_cfg.svd_window = std::stoi(next()); }
            else if (k == "--svd-tokens") { ngrc_cfg.svd_tokens = laerc_cfg.svd_tokens = std::stoi(next()); }
            else if (k == "--beta")       ngrc_cfg.beta = std::stof(next());
            else if (k == "--max-tokens") max_tokens = std::stoi(next());
            else if (k == "--out")        out_path = next();
            else if (k == "--mlp")        use_mlp = true;
            else if (k == "--mlp-hidden") laerc_cfg.mlp_hidden = std::stoi(next());
            else if (k == "--lr")         laerc_cfg.lr = std::stof(next());
            else if (k == "--lr-min")     laerc_cfg.lr_min = std::stof(next());
            else if (k == "--wd")         laerc_cfg.wd = std::stof(next());
            else if (k == "--clip")       laerc_cfg.clip_norm = std::stof(next());
            else if (k == "--steps")      steps = std::stoi(next());
            else if (k == "--batch")      batch = std::stoi(next());
            else if (k == "--seed")       seed = (uint64_t)std::stoull(next());
            else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
        }

        std::string text = read_file(data_path);
        printf("[main] data: %zu bytes\n", text.size());

        BPETokenizer tok;
        tok.train(text, std::max(257, bpe_size), bpe_bytes);

        printf("[main] encoding corpus...\n");
        auto ids = tok.encode(text);
        printf("[main] encoded: %zu tokens\n", ids.size());

        FILE* f = fopen(out_path.c_str(), "wb");
        if (!f) { fprintf(stderr, "cannot save\n"); return 1; }

        if (use_mlp) {
            laerc_cfg.vocab_size = tok.vocab_size();
            laerc_cfg.total_steps = steps;   // важно для cosine decay
            LAERCModel model;
            model.cfg = laerc_cfg;
            model.init_embed_svd(ids, laerc_cfg.svd_tokens);
            RNG rng(seed);
            model.init_mlp(rng);
            printf("[laerc] D_phi=%d, MLP hidden=%d, steps=%d, batch=%d, lr=%g->%g\n",
                   model.D_phi, laerc_cfg.mlp_hidden, steps, batch, laerc_cfg.lr, laerc_cfg.lr_min);

            int T = (int)ids.size();
            int usable = T - laerc_cfg.k - 1;
            if (usable <= 0) { fprintf(stderr, "corpus too short\n"); return 1; }

            std::vector<float> gW1(model.W1.size()), gb1(model.b1.size());
            std::vector<float> gW2(model.W2.size()), gb2(model.b2.size());
            std::vector<int> positions(batch);
            RNG sampler(seed + 7);

            float loss_ema = 0.f;
            for (int step = 1; step <= steps; ++step) {
                for (int b = 0; b < batch; ++b)
                    positions[b] = laerc_cfg.k + sampler.below(usable);
                float loss = model.train_batch(ids, positions, gW1, gb1, gW2, gb2);

                // EMA smoothing: alpha = 0.05 (медленное, но стабильное сглаживание)
                if (step == 1) loss_ema = loss;
                else loss_ema = 0.95f * loss_ema + 0.05f * loss;

                if (step % 100 == 0 || step == 1) {
                    float cur_lr = laerc_cfg.lr;
                    if (laerc_cfg.total_steps > 0) {
                        float p = (float)step / (float)laerc_cfg.total_steps;
                        if (p > 1.f) p = 1.f;
                        cur_lr = laerc_cfg.lr_min + 0.5f * (laerc_cfg.lr - laerc_cfg.lr_min) * (1.f + std::cos(3.14159265f * p));
                    }
                    printf("[laerc] step %6d  loss %.4f (ema %.4f)  ppl %.2f  lr %.1e\n",
                           step, loss, loss_ema, std::exp(loss_ema), cur_lr);
                }
                if (step % 5000 == 0) {
                    fseek(f, 0, SEEK_SET);
                    model.save(f, tok);
                    printf("[laerc] checkpoint saved\n");
                }
            }
            fseek(f, 0, SEEK_SET);
            model.save(f, tok);
            fclose(f);
            printf("[main] saved %s\n", out_path.c_str());
            return 0;
        }
        else {
            ngrc_cfg.vocab_size = tok.vocab_size();
            NGRCModel model;
            model.cfg = ngrc_cfg;
            model.init_embed_svd(ids, ngrc_cfg.svd_tokens);
            model.train_ridge_streaming(ids, max_tokens);

            const char magic[4] = {'N','G','R','2'};
            fwrite(magic, 1, 4, f);
            fwrite(&ngrc_cfg, sizeof(NGRCConfig), 1, f);
            int D_phi = model.D_phi;
            fwrite(&D_phi, sizeof(int), 1, f);
            fwrite(model.embed.data(), sizeof(float), model.embed.size(), f);
            fwrite(model.W_out.data(), sizeof(float), model.W_out.size(), f);
            tok.save(f);
            fclose(f);
            printf("[main] saved %s\n", out_path.c_str());
            return 0;
        }
    }
    else if (mode == "chat") {
        FILE* f = fopen(argv[2], "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 1; }
        char magic[4]; fread(magic, 1, 4, f);
        fseek(f, 0, SEEK_SET);

        bool is_laerc = (memcmp(magic, "LAE1", 4) == 0);
        printf("[chat] format: %s\n", is_laerc ? "LAERC (MLP)" : "NGRC (ridge)");

        BPETokenizer tok;
        RNG rng(12345);
        std::string line;
        float temp = 0.8f;
        int gen_len = 80;

        if (is_laerc) {
            LAERCModel model;
            LAERCModel::load(f, model, tok);
            fclose(f);
            printf("[chat] vocab=%d k=%d D_phi=%d hidden=%d\n",
                   model.cfg.vocab_size, model.cfg.k, model.D_phi, model.cfg.mlp_hidden);

            printf("[chat] commands: /temp=X /len=N /quit\n");
            while (true) {
                printf("> "); fflush(stdout);
                if (!std::getline(std::cin, line)) break;
                if (line.empty() || line == "/quit") break;
                if (line.rfind("/temp=", 0) == 0) { temp = std::stof(line.substr(6)); printf("[chat] temp=%g\n", temp); continue; }
                if (line.rfind("/len=", 0) == 0)  { gen_len = std::stoi(line.substr(5)); printf("[chat] len=%d\n", gen_len); continue; }

                auto prompt_ids = tok.encode(line);
                if ((int)prompt_ids.size() < model.cfg.k)
                    while ((int)prompt_ids.size() < model.cfg.k) prompt_ids.insert(prompt_ids.begin(), 0);
                std::vector<int32_t> ctx(model.cfg.k);
                for (int i = 0; i < model.cfg.k; ++i)
                    ctx[i] = prompt_ids[prompt_ids.size() - model.cfg.k + i];

                std::vector<int32_t> out;
                for (int g = 0; g < gen_len; ++g) {
                    int nxt = model.predict_next(ctx.data(), temp, &rng);
                    out.push_back(nxt);
                    for (int i = 0; i < model.cfg.k - 1; ++i) ctx[i] = ctx[i + 1];
                    ctx[model.cfg.k - 1] = nxt;
                }
                printf("%s\n", tok.decode_seq(out).c_str());
            }
            return 0;
        } else {
            if (memcmp(magic, "NGR2", 4) != 0) { fprintf(stderr, "bad format\n"); return 1; }
            NGRCConfig cfg; fread(&cfg, sizeof(NGRCConfig), 1, f);
            int D_phi; fread(&D_phi, sizeof(int), 1, f);
            NGRCModel model;
            model.cfg = cfg;
            model.D_phi = D_phi;
            model.embed.resize((size_t)cfg.vocab_size * cfg.d_model);
            model.W_out.resize((size_t)cfg.vocab_size * D_phi);
            fread(model.embed.data(), sizeof(float), model.embed.size(), f);
            fread(model.W_out.data(), sizeof(float), model.W_out.size(), f);
            tok.load(f);
            fclose(f);
            printf("[chat] vocab=%d k=%d D_phi=%d\n", cfg.vocab_size, cfg.k, D_phi);

            printf("[chat] commands: /temp=X /len=N /quit\n");
            while (true) {
                printf("> "); fflush(stdout);
                if (!std::getline(std::cin, line)) break;
                if (line.empty() || line == "/quit") break;
                if (line.rfind("/temp=", 0) == 0) { temp = std::stof(line.substr(6)); printf("[chat] temp=%g\n", temp); continue; }
                if (line.rfind("/len=", 0) == 0)  { gen_len = std::stoi(line.substr(5)); printf("[chat] len=%d\n", gen_len); continue; }
                auto prompt_ids = tok.encode(line);
                if ((int)prompt_ids.size() < cfg.k)
                    while ((int)prompt_ids.size() < cfg.k) prompt_ids.insert(prompt_ids.begin(), 0);
                std::vector<int32_t> ctx(cfg.k);
                for (int i = 0; i < cfg.k; ++i) ctx[i] = prompt_ids[prompt_ids.size() - cfg.k + i];
                std::vector<int32_t> out;
                for (int g = 0; g < gen_len; ++g) {
                    int nxt = model.predict_next(ctx.data(), temp, &rng);
                    out.push_back(nxt);
                    for (int i = 0; i < cfg.k - 1; ++i) ctx[i] = ctx[i + 1];
                    ctx[cfg.k - 1] = nxt;
                }
                printf("%s\n", tok.decode_seq(out).c_str());
            }
            return 0;
        }
    }
    else if (mode == "info") {
        FILE* f = fopen(argv[2], "rb");
        if (!f) { fprintf(stderr, "cannot open\n"); return 1; }
        char magic[4]; fread(magic, 1, 4, f);
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fclose(f);
        if (memcmp(magic, "LAE1", 4) == 0)
            printf("format: LAERC (MLP), size: %.2f MB\n", sz / 1024.0 / 1024.0);
        else if (memcmp(magic, "NGR2", 4) == 0)
            printf("format: NGRC (ridge), size: %.2f MB\n", sz / 1024.0 / 1024.0);
        else
            printf("unknown format\n");
        return 0;
    }

    usage(argv[0]);
    return 1;
}