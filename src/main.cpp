#include "corpus.hpp"
#include "cuda_backend.hpp"
#include "gdn.hpp"
#include "gdn_quant.hpp"
#include "laerc.hpp"
#include "laerc_v2.hpp"
#include "laerc_v2_quant.hpp"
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
    printf("  %s tokenize <data.txt> [--tokenizer <tokens|model.bin>] [options] --out <tokens.bin>\n", prog);
    printf("  %s train    <data.txt|tokens.bin> [options]\n", prog);
    printf("  %s quantize <model.bin> [--q4|--q8] --out <model_q.bin>\n", prog);
    printf("  %s chat     <model.bin> [--threads N] [--raw] [--temp F] [--len N] [--stop STR]\n", prog);
    printf("  %s info     <model.bin|tokens.bin>\n", prog);
    printf("\nCommon options:\n");
    printf("  --bpe-size N     размер BPE-словаря (default 2000)\n");
    printf("  --bpe-bytes N    сколько байт для обучения BPE (default 1048576)\n");
    printf("  --tokenizer PATH взять готовый BPE-словарь из TOK1/модели (для tokenize)\n");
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
    printf("\nMode LAERC v2 (BPTT-free Streaming Reservoir + Deep SwiGLU, флаг --v2):\n");
    printf("  --v2             включить LAERC v2 (формат LAE3)\n");
    printf("  --layers N       число SwiGLU-блоков (default 4)\n");
    printf("  --d-hidden N     размерность скрытого состояния декодера (default 512)\n");
    printf("  --d-ff N         промежуточная размерность SwiGLU (default 1024)\n");
    printf("  --scales N       число масштабов leaky-резервуара (default 6)\n");
    printf("  --delta-dim N    размерность ассоциативной Delta-памяти S (default 64, 0 = off)\n");
    printf("  --delta-gamma F  затухание Delta-памяти (default 0.995)\n");
    printf("  --delta-eta F    шаг записи Delta-памяти (default 0.5)\n");
    printf("  --prime N        шагов прогрева резервуара (default 64)\n");
    printf("  --freeze-embed   заморозить эмбеддинги после SVD (без локального обновления)\n");
    printf("  --resume PATH    продолжить обучение / SFT из чекпоинта LAE3 или GDN1\n");
    printf("  --gpus N         число CUDA GPU (default 0 = все доступные, например 2x T4)\n");
    printf("  --grad-accum N   микро-шагов накопления градиента на шаг AdamW (default 1)\n");
    printf("\nMode LAERC v3 (Multi-Head Gated DeltaNet, O(1) память контекста, флаг --v3):\n");
    printf("  --v3             включить LAERC v3 (формат GDN1, квантизация GDQ1)\n");
    printf("  --d N            размерность модели d_model (default 512)\n");
    printf("  --layers N       число блоков Gated DeltaNet (default 10)\n");
    printf("  --heads N        число голов DeltaNet (default 8, d_model %% heads == 0)\n");
    printf("  --d-ff N         промежуточная размерность SwiGLU (default 1408)\n");
    printf("  --conv-k N       размер ядра causal Conv1d (default 4)\n");
    printf("  --no-tie         не разделять веса эмбеддингов и LM head\n");
    printf("  --seq-len N      длина чанка BPTT на поток (default 256)\n");
    printf("  --reset-str STR  сбрасывать рекуррентное состояние после строки (например '<|end|>')\n");
    printf("  --sft-mask       считать loss только на ответах Assistant (для SFT)\n");
    printf("  --user-prefix S  префикс реплики пользователя для SFT-маски/чата (default 'User:')\n");
    printf("  --asst-prefix S  префикс ответа ассистента для SFT-маски/чата (default 'Assistant:')\n");
    printf("  --save-every N   периодичность сохранения чекпоинта (default 5000, 0 = off)\n");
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

static bool match_chat_arg(const std::string& line, const char* cmd, std::string& out_val) {
    size_t clen = std::strlen(cmd);
    if (line.size() <= clen + 1 || line.compare(0, clen, cmd) != 0) return false;
    char sep = line[clen];
    if (sep != '=' && sep != ' ') return false;
    size_t pos = clen + 1;
    while (pos < line.size() && line[pos] == ' ') ++pos;
    if (pos >= line.size()) return false;
    out_val = line.substr(pos);
    return true;
}

static BPETokenizer load_tokenizer_from_file(const std::string& path) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open tokenizer source: " + path);
    char magic[4] = {};
    read_exact(guard.get(), magic, 4);
    if (fseeko(guard.get(), 0, SEEK_SET) != 0) throw std::runtime_error("fseeko failed");

    BPETokenizer tok;
    if (memcmp(magic, "TOK1", 4) == 0) {
        if (fseeko(guard.get(), 16, SEEK_SET) != 0) throw std::runtime_error("fseeko failed");
        tok.load(guard.get());
    } else if (memcmp(magic, "GDN1", 4) == 0) {
        GDNModel m;
        GDNModel::load(guard.get(), m, tok);
    } else if (memcmp(magic, "GDQ1", 4) == 0) {
        GDNQuantModel m;
        GDNQuantModel::load(guard.get(), m, tok);
    } else if (memcmp(magic, "LAE3", 4) == 0) {
        LAERCv2Model m;
        LAERCv2Model::load(guard.get(), m, tok);
    } else if (memcmp(magic, "LAQ1", 4) == 0) {
        LAERCv2QuantModel m;
        LAERCv2QuantModel::load(guard.get(), m, tok);
    } else if (memcmp(magic, "LAE2", 4) == 0) {
        LAERCModel m;
        LAERCModel::load(guard.get(), m, tok);
    } else if (memcmp(magic, "NGR3", 4) == 0) {
        NGRCModel m;
        NGRCModel::load(guard.get(), m, tok);
    } else {
        throw std::runtime_error("cannot extract tokenizer from unknown file format: " + path);
    }
    return tok;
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

template <typename ModelT, typename ScratchT>
static void run_v2_chat_loop(const ModelT& model, const BPETokenizer& tok, ThreadPool& pool) {
    RNG rng(12345);
    std::string line;
    SamplingConfig sampling;
    int gen_len = 80;
    std::string stop_str;
    std::vector<int32_t> history;

    ReservoirState state;
    state.init(model.cfg);
    ScratchT scratch;
    scratch.init(model.cfg);

    printf("[chat] commands: /temp=X /topp=X /topk=N /rep=X /len=N /stop=STR|off /reset /quit\n");
    printf("[chat] sampling: temp=%g top_p=%g top_k=%d rep=%g len=%d\n",
           sampling.temperature, sampling.top_p, sampling.top_k, sampling.rep_penalty, gen_len);

    while (true) {
        printf("> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty() || line == "/quit") break;
        if (line == "/reset") {
            state.reset();
            history.clear();
            printf("[chat] reservoir state & context reset\n");
            continue;
        }
        std::string cmd_val;
        if (match_chat_arg(line, "/temp", cmd_val)) {
            sampling.temperature = std::stof(cmd_val);
            printf("[chat] temp=%g\n", sampling.temperature);
            continue;
        }
        if (match_chat_arg(line, "/topp", cmd_val)) {
            sampling.top_p = std::stof(cmd_val);
            printf("[chat] top_p=%g\n", sampling.top_p);
            continue;
        }
        if (match_chat_arg(line, "/topk", cmd_val)) {
            sampling.top_k = std::max(0, std::stoi(cmd_val));
            printf("[chat] top_k=%d\n", sampling.top_k);
            continue;
        }
        if (match_chat_arg(line, "/rep", cmd_val)) {
            sampling.rep_penalty = std::max(1.0f, std::stof(cmd_val));
            printf("[chat] rep_penalty=%g\n", sampling.rep_penalty);
            continue;
        }
        if (match_chat_arg(line, "/len", cmd_val)) {
            gen_len = std::max(1, std::stoi(cmd_val));
            printf("[chat] len=%d\n", gen_len);
            continue;
        }
        if (match_chat_arg(line, "/stop", cmd_val)) {
            stop_str = (cmd_val == "off") ? std::string() : unescape_stop(cmd_val);
            printf("[chat] stop=%s\n", stop_str.empty() ? "off" : cmd_val.c_str());
            continue;
        }

        auto prompt_ids = tok.encode(line);
        if (prompt_ids.empty()) continue;

        history.insert(history.end(), prompt_ids.begin(), prompt_ids.end());
        for (size_t idx = 0; idx + 1 < prompt_ids.size(); ++idx) {
            model.feed_token_only(prompt_ids[idx], state);
        }

        int32_t cur_tok = prompt_ids.back();
        std::string generated;
        size_t printed = 0;
        bool hit_stop = false;

        for (int step = 0; step < gen_len; ++step) {
            int nxt = model.step_and_predict(cur_tok, state, scratch, sampling, &history, &rng, &pool);
            history.push_back(nxt);
            cur_tok = nxt;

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
        // Keep reservoir state synchronized with the last emitted token
        model.feed_token_only(cur_tok, state);

        if (!hit_stop && generated.size() > printed) {
            fwrite(generated.data() + printed, 1, generated.size() - printed, stdout);
        }
        printf("\n");
        fflush(stdout);

        size_t max_hist = static_cast<size_t>(std::max(model.cfg.local_k * 4, sampling.rep_window * 2));
        if (history.size() > max_hist) {
            history.erase(history.begin(), history.end() - static_cast<ptrdiff_t>(max_hist));
        }
    }
}

struct GdnChatOptions {
    bool raw_mode = false;
    float temp = 0.7f;
    float top_p = 0.9f;
    int top_k = 40;
    float rep_penalty = 1.12f;
    int gen_len = 256;
    std::string stop_str;
    std::string user_prefix = "User:";
    std::string asst_prefix = "Assistant:";
};

template <typename ModelT, typename ScratchT>
static void run_gdn_chat_loop(
    const ModelT& model,
    const BPETokenizer& tok,
    ThreadPool& pool,
    const GdnChatOptions& opts)
{
    RNG rng(12345);
    std::string line;
    SamplingConfig sampling;
    sampling.temperature = opts.temp;
    sampling.top_p       = opts.top_p;
    sampling.top_k       = opts.top_k;
    sampling.rep_penalty = opts.rep_penalty;
    int gen_len          = opts.gen_len;
    bool raw_mode        = opts.raw_mode;
    std::string custom_stop = opts.stop_str;
    std::string user_prefix = opts.user_prefix;
    std::string asst_prefix = opts.asst_prefix;
    std::vector<int32_t> history;

    GDNState state;
    state.init(model.cfg);
    ScratchT scratch;
    scratch.init(model.cfg);

    bool first_turn = true;
    bool user_prefix_fed = false;
    double state_mb = static_cast<double>(state.memory_bytes()) / (1024.0 * 1024.0);

    printf("[chat] O(1) recurrent state: %.2f MB | mode: %s\n",
           state_mb, raw_mode ? "raw" : "chat (User:/Assistant:)");
    printf("[chat] commands: /mode=chat|raw /temp=X /topp=X /topk=N /rep=X /len=N /stop=STR|off /reset /quit\n");
    printf("[chat] sampling: temp=%g top_p=%g top_k=%d rep=%g len=%d\n",
           sampling.temperature, sampling.top_p, sampling.top_k, sampling.rep_penalty, gen_len);

    while (true) {
        printf(raw_mode ? "> " : "User> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty() || line == "/quit") break;
        if (line == "/reset") {
            state.reset();
            history.clear();
            first_turn = true;
            user_prefix_fed = false;
            printf("[chat] GDN recurrent state & context reset\n");
            continue;
        }
        std::string cmd_val;
        if (match_chat_arg(line, "/mode", cmd_val)) {
            if (cmd_val == "raw") {
                raw_mode = true;
                state.reset();
                history.clear();
                first_turn = true;
                user_prefix_fed = false;
                printf("[chat] mode=raw (state reset)\n");
            } else if (cmd_val == "chat") {
                raw_mode = false;
                state.reset();
                history.clear();
                first_turn = true;
                user_prefix_fed = false;
                printf("[chat] mode=chat (state reset)\n");
            } else {
                printf("[chat] expected /mode=chat or /mode=raw\n");
            }
            continue;
        }
        if (match_chat_arg(line, "/temp", cmd_val)) {
            sampling.temperature = std::stof(cmd_val);
            printf("[chat] temp=%g\n", sampling.temperature);
            continue;
        }
        if (match_chat_arg(line, "/topp", cmd_val)) {
            sampling.top_p = std::stof(cmd_val);
            printf("[chat] top_p=%g\n", sampling.top_p);
            continue;
        }
        if (match_chat_arg(line, "/topk", cmd_val)) {
            sampling.top_k = std::max(0, std::stoi(cmd_val));
            printf("[chat] top_k=%d\n", sampling.top_k);
            continue;
        }
        if (match_chat_arg(line, "/rep", cmd_val)) {
            sampling.rep_penalty = std::max(1.0f, std::stof(cmd_val));
            printf("[chat] rep_penalty=%g\n", sampling.rep_penalty);
            continue;
        }
        if (match_chat_arg(line, "/len", cmd_val)) {
            gen_len = std::max(1, std::stoi(cmd_val));
            printf("[chat] len=%d\n", gen_len);
            continue;
        }
        if (match_chat_arg(line, "/stop", cmd_val)) {
            custom_stop = (cmd_val == "off") ? std::string() : unescape_stop(cmd_val);
            printf("[chat] stop=%s\n", custom_stop.empty() ? "off" : cmd_val.c_str());
            continue;
        }

        std::string prompt_text;
        if (raw_mode) {
            prompt_text = line;
        } else {
            if (user_prefix_fed) {
                prompt_text = " " + line + "\n" + asst_prefix;
            } else {
                prompt_text = (first_turn ? std::string() : std::string("\n"))
                            + user_prefix + " " + line + "\n" + asst_prefix;
            }
        }

        auto prompt_ids = tok.encode(prompt_text);
        if (prompt_ids.empty()) continue;

        auto t_prefill0 = std::chrono::steady_clock::now();
        history.insert(history.end(), prompt_ids.begin(), prompt_ids.end());
        for (size_t idx = 0; idx + 1 < prompt_ids.size(); ++idx) {
            model.feed_token_only(prompt_ids[idx], state, scratch, &pool);
        }

        std::vector<std::string> stops;
        const std::string end_stop = "<|end|>";
        const std::string turn_stop = "\n" + user_prefix;
        if (!raw_mode) {
            stops.push_back(end_stop);
            stops.push_back(turn_stop);
        }
        if (!custom_stop.empty()) stops.push_back(custom_stop);

        size_t max_stop_len = 0;
        for (const auto& s : stops) max_stop_len = std::max(max_stop_len, s.size());

        int32_t cur_tok = prompt_ids.back();
        std::string generated;
        size_t printed = 0;
        bool hit_stop = false;
        std::string matched_stop;
        bool stripped_lead_space = raw_mode;
        int gen_tokens = 0;

        auto emit_slice = [&](size_t end_pos) {
            while (printed < end_pos) {
                if (!stripped_lead_space) {
                    stripped_lead_space = true;
                    if (generated[printed] == ' ') {
                        ++printed;
                        continue;
                    }
                }
                fwrite(generated.data() + printed, 1, end_pos - printed, stdout);
                fflush(stdout);
                printed = end_pos;
            }
        };

        auto t_gen0 = std::chrono::steady_clock::now();
        for (int step = 0; step < gen_len; ++step) {
            int nxt = model.step_and_predict(cur_tok, state, scratch, sampling, &history, &rng, &pool);
            history.push_back(nxt);
            cur_tok = nxt;
            gen_tokens++;

            generated += tok.decode(nxt);
            if (!stops.empty()) {
                size_t best_found = std::string::npos;
                for (const auto& stp : stops) {
                    size_t pos = generated.find(stp);
                    if (pos != std::string::npos && pos < best_found) {
                        best_found = pos;
                        matched_stop = stp;
                    }
                }
                if (best_found != std::string::npos) {
                    if (best_found > printed) emit_slice(best_found);
                    hit_stop = true;
                    break;
                }
                size_t safe = (generated.size() >= max_stop_len)
                                  ? (generated.size() - max_stop_len + 1)
                                  : 0;
                if (safe > printed) emit_slice(safe);
            } else {
                if (generated.size() > printed) emit_slice(generated.size());
            }
        }

        model.feed_token_only(cur_tok, state, scratch, &pool);
        if (!hit_stop && generated.size() > printed) emit_slice(generated.size());

        auto t_gen1 = std::chrono::steady_clock::now();
        double gen_sec = std::chrono::duration<double>(t_gen1 - t_gen0).count();
        double prefill_ms = std::chrono::duration<double, std::milli>(t_gen0 - t_prefill0).count();
        double tok_s = (gen_sec > 1e-6) ? (static_cast<double>(gen_tokens) / gen_sec) : 0.0;
        printf("\n[%.1f tok/s | %d tok | prefill %.0f ms]\n", tok_s, gen_tokens, prefill_ms);
        fflush(stdout);

        first_turn = false;
        user_prefix_fed = (!raw_mode && hit_stop && matched_stop == turn_stop &&
                           generated.size() >= turn_stop.size() &&
                           generated.compare(generated.size() - turn_stop.size(), turn_stop.size(), turn_stop) == 0);

        size_t max_hist = static_cast<size_t>(std::max(256, sampling.rep_window * 2));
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
        std::string tokenizer_path;

        for (int idx = 3; idx < argc; ++idx) {
            std::string opt = argv[idx];
            auto next = [&]() -> std::string {
                if (idx + 1 >= argc) throw std::runtime_error("missing value for " + opt);
                return argv[++idx];
            };
            if      (opt == "--bpe-size")  bpe_size  = std::stoi(next());
            else if (opt == "--bpe-bytes") bpe_bytes = std::stoi(next());
            else if (opt == "--tokenizer") tokenizer_path = next();
            else if (opt == "--threads")   threads   = std::stoi(next());
            else if (opt == "--out")       out_path  = next();
            else throw std::runtime_error("unknown option " + opt);
        }

        ThreadPool pool(threads);
        printf("[tokenize] using %d CPU thread(s)\n", pool.num_threads());
        if (!tokenizer_path.empty()) {
            BPETokenizer tok = load_tokenizer_from_file(tokenizer_path);
            tokenize_file_with_existing_tokenizer(data_path, out_path, tok, pool);
        } else {
            tokenize_file_to_bin(data_path, out_path, bpe_size, bpe_bytes, pool);
        }
        return 0;
    }

    if (mode == "quantize") {
        std::string in_path = argv[2];
        QuantType qtype = QuantType::Q4_0;
        std::string out_path;

        for (int idx = 3; idx < argc; ++idx) {
            std::string opt = argv[idx];
            auto next = [&]() -> std::string {
                if (idx + 1 >= argc) throw std::runtime_error("missing value for " + opt);
                return argv[++idx];
            };
            if      (opt == "--q4" || opt == "--q4_0") qtype = QuantType::Q4_0;
            else if (opt == "--q8" || opt == "--q8_0") qtype = QuantType::Q8_0;
            else if (opt == "--out") out_path = next();
            else throw std::runtime_error("unknown option " + opt);
        }

        if (out_path.empty()) {
            out_path = in_path + (qtype == QuantType::Q8_0 ? ".q8.bin" : ".q4.bin");
        }

        auto t0 = std::chrono::steady_clock::now();
        FileGuard guard(fopen(in_path.c_str(), "rb"));
        if (!guard) throw std::runtime_error("cannot open " + in_path);
        int64_t in_bytes = file_size_bytes(guard.get());
        char magic[4] = {};
        read_exact(guard.get(), magic, 4);
        if (fseeko(guard.get(), 0, SEEK_SET) != 0) throw std::runtime_error("fseeko failed");

        const char* qname = (qtype == QuantType::Q8_0) ? "Q8_0" : "Q4_0";
        if (memcmp(magic, "GDN1", 4) == 0) {
            GDNModel fp_model;
            BPETokenizer tok;
            GDNModel::load(guard.get(), fp_model, tok);
            guard.close();
            GDNQuantModel q_model = GDNQuantModel::quantize_from(fp_model, qtype);
            save_atomic(out_path, [&](FILE* f) { q_model.save(f, tok); });
            qname = q_model.quant_name();
        } else if (memcmp(magic, "LAE3", 4) == 0) {
            LAERCv2Model fp_model;
            BPETokenizer tok;
            LAERCv2Model::load(guard.get(), fp_model, tok);
            guard.close();
            LAERCv2QuantModel q_model = LAERCv2QuantModel::quantize_from(fp_model, qtype);
            save_atomic(out_path, [&](FILE* f) { q_model.save(f, tok); });
            qname = q_model.quant_name();
        } else {
            throw std::runtime_error("quantize supports GDN1 (LAERC v3) and LAE3 (LAERC v2) models");
        }

        FileGuard out_g(fopen(out_path.c_str(), "rb"));
        int64_t out_bytes = out_g ? file_size_bytes(out_g.get()) : 0;
        double in_mb  = static_cast<double>(in_bytes) / (1024.0 * 1024.0);
        double out_mb = static_cast<double>(out_bytes) / (1024.0 * 1024.0);
        double ratio  = (out_bytes > 0) ? (static_cast<double>(in_bytes) / out_bytes) : 0.0;
        double sec    = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[quantize] %s (%.2f MB) -> %s (%s, %.2f MB, %.2fx smaller) in %.2fs [simd: %s]\n",
               in_path.c_str(), in_mb, out_path.c_str(), qname,
               out_mb, ratio, sec, quant_simd_backend_name());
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
        bool use_v2 = false;
        bool use_v3 = false;
        bool batch_set = false;
        bool lr_set = false;
        bool wd_set = false;
        bool clip_set = false;
        bool freeze_embed_set = false;
        LAERCConfig laerc_cfg;
        LAERCv2Config v2_cfg;
        GDNConfig v3_cfg;
        NGRCConfig ngrc_cfg;
        std::string out_path = "model.bin";
        std::string resume_path;
        std::string reset_str;
        bool sft_mask = false;
        std::string user_prefix = "User:";
        std::string asst_prefix = "Assistant:";
        int steps = 50000;
        int batch = 8;
        int seq_len = 256;
        int grad_accum = 1;
        int requested_gpus = 0;
        int prime_steps = 64;
        int log_every = 100;
        int save_every = 5000;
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
            else if (opt == "--k")           { int val = std::stoi(next()); ngrc_cfg.k = laerc_cfg.k = v2_cfg.local_k = val; }
            else if (opt == "--p")           { ngrc_cfg.p = laerc_cfg.p = std::stoi(next()); }
            else if (opt == "--d")           { int val = std::stoi(next()); ngrc_cfg.d_model = laerc_cfg.d_model = v2_cfg.d_embed = v3_cfg.d_model = val; }
            else if (opt == "--svd-window")  { int val = std::stoi(next()); ngrc_cfg.svd_window = laerc_cfg.svd_window = v2_cfg.svd_window = val; }
            else if (opt == "--svd-tokens")  { int val = std::stoi(next()); ngrc_cfg.svd_tokens = laerc_cfg.svd_tokens = v2_cfg.svd_tokens = val; }
            else if (opt == "--threads")     threads      = std::stoi(next());
            else if (opt == "--device")      device_mode  = next();
            else if (opt == "--beta")        ngrc_cfg.beta = std::stof(next());
            else if (opt == "--max-tokens")  max_tokens   = std::stoi(next());
            else if (opt == "--out")         out_path     = next();
            else if (opt == "--mlp")         use_mlp      = true;
            else if (opt == "--v2")          use_v2       = true;
            else if (opt == "--v3")          use_v3       = true;
            else if (opt == "--mlp-hidden")  laerc_cfg.mlp_hidden = std::stoi(next());
            else if (opt == "--layers")      { int val = std::stoi(next()); v2_cfg.num_layers = v3_cfg.num_layers = val; }
            else if (opt == "--d-hidden")    v2_cfg.d_hidden = std::stoi(next());
            else if (opt == "--d-ff")        { int val = std::stoi(next()); v2_cfg.d_ff = v3_cfg.d_ff = val; }
            else if (opt == "--heads")       v3_cfg.num_heads = std::stoi(next());
            else if (opt == "--conv-k")      v3_cfg.conv_kernel = std::stoi(next());
            else if (opt == "--no-tie")      v3_cfg.tie_weights = 0;
            else if (opt == "--seq-len")     seq_len      = std::stoi(next());
            else if (opt == "--reset-str")   reset_str    = unescape_stop(next());
            else if (opt == "--sft-mask")    sft_mask     = true;
            else if (opt == "--user-prefix") user_prefix  = unescape_stop(next());
            else if (opt == "--asst-prefix") asst_prefix  = unescape_stop(next());
            else if (opt == "--save-every")  save_every   = std::stoi(next());
            else if (opt == "--scales")      v2_cfg.num_scales = std::stoi(next());
            else if (opt == "--delta-dim")   v2_cfg.delta_dim = std::stoi(next());
            else if (opt == "--delta-gamma") v2_cfg.delta_gamma = std::stof(next());
            else if (opt == "--delta-eta")   v2_cfg.delta_eta = std::stof(next());
            else if (opt == "--prime")       prime_steps = std::stoi(next());
            else if (opt == "--freeze-embed") { v2_cfg.train_embed = 0; freeze_embed_set = true; }
            else if (opt == "--resume")      { resume_path = next(); }
            else if (opt == "--gpus")        requested_gpus = std::stoi(next());
            else if (opt == "--grad-accum")  grad_accum = std::stoi(next());
            else if (opt == "--lr")          { float val = std::stof(next()); laerc_cfg.lr = v2_cfg.lr = v3_cfg.lr = val; lr_set = true; }
            else if (opt == "--min-lr")      min_lr       = std::stof(next());
            else if (opt == "--warmup")      warmup_steps = std::stoi(next());
            else if (opt == "--wd")          { float val = std::stof(next()); laerc_cfg.wd = v2_cfg.wd = v3_cfg.wd = val; wd_set = true; }
            else if (opt == "--clip")        { float val = std::stof(next()); laerc_cfg.clip_norm = v2_cfg.clip_norm = v3_cfg.clip_norm = val; clip_set = true; }
            else if (opt == "--steps")       steps        = std::stoi(next());
            else if (opt == "--batch")       { batch = std::stoi(next()); batch_set = true; }
            else if (opt == "--val-split")   val_split    = std::stof(next());
            else if (opt == "--val-every")   val_every    = std::stoi(next());
            else if (opt == "--val-samples") val_samples  = std::stoi(next());
            else if (opt == "--log-every")   log_every    = std::stoi(next());
            else if (opt == "--seed")        seed         = static_cast<uint64_t>(std::stoull(next()));
            else throw std::runtime_error("unknown option " + opt);
        }

        if (!resume_path.empty()) {
            FileGuard rpeek(fopen(resume_path.c_str(), "rb"));
            if (!rpeek) throw std::runtime_error("cannot open resume checkpoint: " + resume_path);
            char rmagic[4] = {};
            read_exact(rpeek.get(), rmagic, 4);
            if (memcmp(rmagic, "GDN1", 4) == 0) {
                if (use_v2 || use_mlp) throw std::runtime_error("checkpoint is GDN1 (--v3), conflicts with --v2/--mlp");
                use_v3 = true;
            } else if (memcmp(rmagic, "LAE3", 4) == 0) {
                if (use_v3 || use_mlp) throw std::runtime_error("checkpoint is LAE3 (--v2), conflicts with --v3/--mlp");
                use_v2 = true;
            } else {
                throw std::runtime_error("unsupported --resume checkpoint format (expected GDN1 or LAE3)");
            }
        }

        int mode_count = (use_mlp ? 1 : 0) + (use_v2 ? 1 : 0) + (use_v3 ? 1 : 0);
        if (mode_count > 1) throw std::runtime_error("cannot combine --mlp, --v2, and --v3");
        if (use_v3 && !batch_set) batch = 16;
        if (use_v2 && !batch_set) batch = 32;
        if (batch <= 0) throw std::runtime_error("--batch must be > 0");
        if (seq_len <= 0) throw std::runtime_error("--seq-len must be > 0");
        if (grad_accum <= 0) throw std::runtime_error("--grad-accum must be > 0");
        if (requested_gpus < 0) throw std::runtime_error("--gpus must be >= 0");
        if (steps <= 0) throw std::runtime_error("--steps must be > 0");
        if (prime_steps < 0) throw std::runtime_error("--prime must be >= 0");
        if (log_every <= 0) throw std::runtime_error("--log-every must be > 0");
        if (save_every < 0) throw std::runtime_error("--save-every must be >= 0");
        if (val_split < 0.0f || val_split >= 0.5f) throw std::runtime_error("--val-split must be in [0, 0.5)");
        if (min_lr < 0.0f) {
            min_lr = use_v3 ? (v3_cfg.lr * 0.1f)
                            : ((use_v2 ? v2_cfg.lr : laerc_cfg.lr) * 0.05f);
        }
        warmup_steps = std::max(0, std::min(warmup_steps, steps / 2));

        bool use_cuda = resolve_use_cuda(device_mode);
        ThreadPool pool(threads);
        printf("[main] backend: %s | CPU threads: %d\n",
               use_cuda ? ("CUDA (" + cuda::device_summary() + ")").c_str() : "CPU",
               pool.num_threads());

        BPETokenizer tok;
        std::vector<int32_t> ids;

        if (use_v3) {
            GDNModel model;
            if (!resume_path.empty()) {
                FileGuard rguard(fopen(resume_path.c_str(), "rb"));
                if (!rguard) throw std::runtime_error("cannot open resume checkpoint: " + resume_path);
                GDNModel::load(rguard.get(), model, tok);
                rguard.close();

                if (lr_set)   model.cfg.lr        = v3_cfg.lr;
                if (wd_set)   model.cfg.wd        = v3_cfg.wd;
                if (clip_set) model.cfg.clip_norm = v3_cfg.clip_norm;
                v3_cfg = model.cfg;
                model.reset_optimizer();

                printf("[gdn-v3] resumed checkpoint: %s (vocab=%d, params=%.2fM)\n",
                       resume_path.c_str(), tok.vocab_size(),
                       static_cast<double>(model.param_count()) / 1e6);
                load_corpus_with_tokenizer(data_path, tok, pool, ids);
            } else {
                load_corpus_auto(data_path, bpe_size, bpe_bytes, pool, tok, ids);
                v3_cfg.vocab_size = tok.vocab_size();
                v3_cfg.validate();
                model.cfg = v3_cfg;
                RNG rng(seed);
                model.init_weights(rng);
            }

            std::vector<uint8_t> reset_flags;
            std::vector<uint8_t> loss_mask;
            if (!reset_str.empty() || sft_mask) {
                build_corpus_masks(ids, tok, reset_str, sft_mask,
                                   user_prefix, asst_prefix, reset_flags, loss_mask);
            }
            const std::vector<uint8_t>* reset_ptr = reset_flags.empty() ? nullptr : &reset_flags;
            const std::vector<uint8_t>* mask_ptr  = loss_mask.empty()   ? nullptr : &loss_mask;

            int total_tokens = static_cast<int>(ids.size());
            int train_tokens = total_tokens;
            int val_start = 0;
            int val_end = 0;
            if (val_split > 0.0f && total_tokens >= seq_len * 4) {
                int split_idx = static_cast<int>(static_cast<double>(total_tokens) * (1.0 - val_split));
                if (split_idx > seq_len * 2 && (total_tokens - split_idx) > seq_len + 4) {
                    train_tokens = split_idx;
                    val_start = split_idx;
                    val_end = total_tokens;
                }
            }
            int train_start = 0;
            int train_end = train_tokens - 1;
            if (train_end - train_start < std::max(4, seq_len)) {
                throw std::runtime_error("corpus too short for LAERC v3 (--seq-len exceeds train split)");
            }

            size_t params = model.param_count();
            double fp32_mb  = static_cast<double>(params * sizeof(float)) / (1024.0 * 1024.0);
            double state_mb = static_cast<double>(model.state_bytes()) / (1024.0 * 1024.0);
            int64_t tok_per_step = static_cast<int64_t>(batch) * seq_len * grad_accum;
            printf("[gdn-v3] d=%d, heads=%d (dh=%d), layers=%d, d_ff=%d, conv_k=%d, tie=%d, O(1) state=%.2f MB\n",
                   v3_cfg.d_model, v3_cfg.num_heads, v3_cfg.head_dim(),
                   v3_cfg.num_layers, v3_cfg.d_ff, v3_cfg.conv_kernel,
                   v3_cfg.tie_weights, state_mb);
            printf("[gdn-v3] params=%.2fM (~%.1f MB fp32), steps=%d, batch=%d x seq=%d x accum=%d (%lld tok/step), lr=%g->%g (warmup=%d), train_tok=%d, val_tok=%d\n",
                   static_cast<double>(params) / 1e6, fp32_mb,
                   steps, batch, seq_len, grad_accum, static_cast<long long>(tok_per_step),
                   v3_cfg.lr, min_lr, warmup_steps,
                   train_tokens, (val_end > val_start) ? (val_end - val_start) : 0);
            fflush(stdout);

            int val_streams = std::max(1, std::min(batch, 16));
            double ema_loss = 0.0;
            float best_val_loss = 1e30f;
            auto t_train0 = std::chrono::steady_clock::now();

            if (use_cuda) {
                cuda::GdnGpuTrainer trainer(
                    model, ids, reset_ptr, mask_ptr,
                    train_start, train_end, batch, seq_len, seed, requested_gpus, grad_accum);
                printf("[gdn-v3-gpu] active GPUs: %d | streams/step: %d x seq %d x accum %d\n",
                       trainer.num_gpus(), batch, seq_len, grad_accum);
                fflush(stdout);
                int steps_since_log = 0;

                for (int step = 1; step <= steps; ++step) {
                    float cur_lr = cosine_lr_schedule(step, steps, v3_cfg.lr, min_lr, warmup_steps);
                    trainer.train_step(cur_lr);
                    steps_since_log++;

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        float avg_loss = trainer.fetch_and_reset_loss(steps_since_log);
                        steps_since_log = 0;
                        ema_loss = (step == 1) ? static_cast<double>(avg_loss)
                                               : (0.9 * ema_loss + 0.1 * static_cast<double>(avg_loss));
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double sps = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        double tps = sps * static_cast<double>(tok_per_step);
                        printf("[gdn-v3-gpu] step %6d  lr %.2e  loss %.4f  ema %.4f  ppl %.2f  (%.2f steps/s, %.1fk tok/s)\n",
                               step, cur_lr, avg_loss, ema_loss, std::exp(ema_loss), sps, tps / 1000.0);
                        fflush(stdout);
                    }
                    if (val_end > val_start && val_every > 0 &&
                        (step % val_every == 0 || step == steps)) {
                        float val_loss = trainer.eval_bptt_loss(val_start, val_end, val_streams, seq_len);
                        bool is_best = val_loss < best_val_loss;
                        if (is_best) best_val_loss = val_loss;
                        printf("[gdn-v3-gpu] step %6d  VAL loss %.4f  VAL ppl %.2f%s\n",
                               step, val_loss, std::exp(val_loss), is_best ? "  *best*" : "");
                        fflush(stdout);
                    }
                    if (save_every > 0 && step % save_every == 0 && step < steps) {
                        trainer.download_weights(model);
                        save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
                        printf("[gdn-v3-gpu] checkpoint saved -> %s\n", out_path.c_str());
                        fflush(stdout);
                    }
                }
                trainer.download_weights(model);
            } else {
                GDNModel::CpuBpttWorkspace ws;
                ws.init(v3_cfg, pool.num_threads(), batch, seq_len, train_start, train_end, seed);

                for (int step = 1; step <= steps; ++step) {
                    float cur_lr = cosine_lr_schedule(step, steps, v3_cfg.lr, min_lr, warmup_steps);
                    float loss = model.train_step_bptt(ids, reset_ptr, mask_ptr, ws, pool, cur_lr, grad_accum);
                    ema_loss = (step == 1) ? static_cast<double>(loss)
                                           : (0.9 * ema_loss + 0.1 * static_cast<double>(loss));

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double sps = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        double tps = sps * static_cast<double>(tok_per_step);
                        printf("[gdn-v3] step %6d  lr %.2e  loss %.4f  ema %.4f  ppl %.2f  (%.2f steps/s, %.1fk tok/s)\n",
                               step, cur_lr, loss, ema_loss, std::exp(ema_loss), sps, tps / 1000.0);
                        fflush(stdout);
                    }
                    if (val_end > val_start && val_every > 0 &&
                        (step % val_every == 0 || step == steps)) {
                        float val_loss = model.eval_bptt_loss(
                            ids, reset_ptr, mask_ptr, val_start, val_end, val_streams, seq_len, pool);
                        bool is_best = val_loss < best_val_loss;
                        if (is_best) best_val_loss = val_loss;
                        printf("[gdn-v3] step %6d  VAL loss %.4f  VAL ppl %.2f%s\n",
                               step, val_loss, std::exp(val_loss), is_best ? "  *best*" : "");
                        fflush(stdout);
                    }
                    if (save_every > 0 && step % save_every == 0 && step < steps) {
                        save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
                        printf("[gdn-v3] checkpoint saved -> %s\n", out_path.c_str());
                        fflush(stdout);
                    }
                }
            }

            save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
            printf("[main] saved %s\n", out_path.c_str());
            return 0;
        } else if (use_v2) {
            LAERCv2Model model;
            if (!resume_path.empty()) {
                FileGuard rguard(fopen(resume_path.c_str(), "rb"));
                if (!rguard) throw std::runtime_error("cannot open resume checkpoint: " + resume_path);
                LAERCv2Model::load(rguard.get(), model, tok);
                rguard.close();

                if (lr_set) model.cfg.lr = v2_cfg.lr;
                if (wd_set) model.cfg.wd = v2_cfg.wd;
                if (clip_set) model.cfg.clip_norm = v2_cfg.clip_norm;
                if (freeze_embed_set) model.cfg.train_embed = 0;
                v2_cfg = model.cfg;
                model.reset_optimizer();

                printf("[laerc-v2] resumed checkpoint: %s (vocab=%d, params=%.2fM)\n",
                       resume_path.c_str(), tok.vocab_size(),
                       static_cast<double>(model.param_count()) / 1e6);
                load_corpus_with_tokenizer(data_path, tok, pool, ids);
            } else {
                load_corpus_auto(data_path, bpe_size, bpe_bytes, pool, tok, ids);
                if (v2_cfg.d_embed <= 0 || v2_cfg.local_k < 0 || v2_cfg.num_scales < 0 ||
                    v2_cfg.delta_dim < 0 || v2_cfg.d_hidden <= 0 || v2_cfg.d_ff <= 0 ||
                    v2_cfg.num_layers < 0 || v2_cfg.res_dim() <= 0) {
                    throw std::runtime_error("invalid LAERC v2 architecture parameters");
                }
                v2_cfg.vocab_size = tok.vocab_size();
            }

            int total_tokens = static_cast<int>(ids.size());
            int train_tokens = total_tokens;
            int val_start = 0;
            int val_end = 0;

            if (val_split > 0.0f && total_tokens >= 200) {
                int split_idx = static_cast<int>(static_cast<double>(total_tokens) * (1.0 - val_split));
                if (split_idx > 64 && (total_tokens - split_idx) > 32) {
                    train_tokens = split_idx;
                    val_start = split_idx;
                    val_end = total_tokens;
                }
            }

            int train_start = 0;
            int train_end = train_tokens - 1;
            if (train_end - train_start < 4) {
                throw std::runtime_error("corpus too short for LAERC v2 streaming training");
            }

            if (resume_path.empty()) {
                int svd_limit = (v2_cfg.svd_tokens > 0)
                                    ? std::min(v2_cfg.svd_tokens, train_tokens)
                                    : train_tokens;
                model.cfg = v2_cfg;
                model.init_embed_svd(ids, svd_limit, pool, use_cuda);
                RNG rng(seed);
                model.init_weights(rng);
            }

            size_t params = model.param_count();
            double fp32_mb = static_cast<double>(params * sizeof(float)) / (1024.0 * 1024.0);
            printf("[laerc-v2] D_res=%d (k=%d, scales=%d, delta=%d), layers=%d, hidden=%d, ff=%d, embed_upd=%s\n",
                   model.res_dim(), v2_cfg.local_k, v2_cfg.num_scales, v2_cfg.delta_dim,
                   v2_cfg.num_layers, v2_cfg.d_hidden, v2_cfg.d_ff,
                   v2_cfg.train_embed ? "on" : "frozen");
            printf("[laerc-v2] params=%.2fM (~%.1f MB fp32), steps=%d, batch=%d x accum=%d (eff=%d), prime=%d, lr=%g->%g (warmup=%d), train_tok=%d, val_tok=%d\n",
                   static_cast<double>(params) / 1e6, fp32_mb,
                   steps, batch, grad_accum, batch * grad_accum, prime_steps,
                   v2_cfg.lr, min_lr, warmup_steps,
                   train_tokens, (val_end > val_start) ? (val_end - val_start) : 0);
            fflush(stdout);

            int val_streams = std::max(1, std::min(batch, 16));
            int val_eval_steps = std::max(1, val_samples / val_streams);

            double ema_loss = 0.0;
            float best_val_loss = 1e30f;
            auto t_train0 = std::chrono::steady_clock::now();

            if (use_cuda) {
                cuda::LaercV2GpuTrainer trainer(
                    model, ids, train_start, train_end, batch, seed, requested_gpus, grad_accum);
                printf("[laerc-v2-gpu] active GPUs: %d | streams/step: %d x accum %d\n",
                       trainer.num_gpus(), batch, grad_accum);
                fflush(stdout);
                if (prime_steps > 0) trainer.prime_reservoirs(prime_steps);
                int steps_since_log = 0;

                for (int step = 1; step <= steps; ++step) {
                    float cur_lr = cosine_lr_schedule(step, steps, v2_cfg.lr, min_lr, warmup_steps);
                    trainer.train_step(cur_lr);
                    steps_since_log++;

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        float avg_loss = trainer.fetch_and_reset_loss(steps_since_log);
                        steps_since_log = 0;
                        ema_loss = (step == 1) ? static_cast<double>(avg_loss)
                                               : (0.9 * ema_loss + 0.1 * static_cast<double>(avg_loss));
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double steps_per_sec = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        printf("[laerc-v2-gpu] step %6d  lr %.2e  loss %.4f  ema %.4f  ppl %.2f  (%.1f steps/s)\n",
                               step, cur_lr, avg_loss, ema_loss, std::exp(ema_loss), steps_per_sec);
                        fflush(stdout);
                    }
                    if (val_end > val_start && val_every > 0 &&
                        (step % val_every == 0 || step == steps)) {
                        float val_loss = trainer.eval_streaming_loss(
                            val_start, val_end, val_streams, prime_steps, val_eval_steps);
                        bool is_best = val_loss < best_val_loss;
                        if (is_best) best_val_loss = val_loss;
                        printf("[laerc-v2-gpu] step %6d  VAL loss %.4f  VAL ppl %.2f%s\n",
                               step, val_loss, std::exp(val_loss), is_best ? "  *best*" : "");
                        fflush(stdout);
                    }
                    if (step % 5000 == 0 && step < steps) {
                        trainer.download_weights(model);
                        save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
                        printf("[laerc-v2-gpu] checkpoint saved -> %s\n", out_path.c_str());
                    }
                }
                trainer.download_weights(model);
            } else {
                LAERCv2Model::CpuTrainerWorkspace ws;
                ws.init(v2_cfg, pool.num_threads(), batch, train_start, train_end, seed);
                if (prime_steps > 0) model.prime_reservoirs(ids, ws, prime_steps, pool);

                for (int step = 1; step <= steps; ++step) {
                    float cur_lr = cosine_lr_schedule(step, steps, v2_cfg.lr, min_lr, warmup_steps);
                    float loss = model.train_step_streaming(ids, ws, pool, cur_lr, grad_accum);
                    ema_loss = (step == 1) ? static_cast<double>(loss)
                                           : (0.98 * ema_loss + 0.02 * static_cast<double>(loss));

                    if (step % log_every == 0 || step == 1 || step == steps) {
                        double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_train0).count();
                        double steps_per_sec = (elapsed > 0.0) ? (step / elapsed) : 0.0;
                        printf("[laerc-v2] step %6d  lr %.2e  loss %.4f  ema %.4f  ppl %.2f  (%.1f steps/s)\n",
                               step, cur_lr, loss, ema_loss, std::exp(ema_loss), steps_per_sec);
                        fflush(stdout);
                    }
                    if (val_end > val_start && val_every > 0 &&
                        (step % val_every == 0 || step == steps)) {
                        float val_loss = model.eval_streaming_loss(
                            ids, val_start, val_end, val_streams, prime_steps, val_eval_steps, pool);
                        bool is_best = val_loss < best_val_loss;
                        if (is_best) best_val_loss = val_loss;
                        printf("[laerc-v2] step %6d  VAL loss %.4f  VAL ppl %.2f%s\n",
                               step, val_loss, std::exp(val_loss), is_best ? "  *best*" : "");
                        fflush(stdout);
                    }
                    if (step % 5000 == 0 && step < steps) {
                        save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
                        printf("[laerc-v2] checkpoint saved -> %s\n", out_path.c_str());
                    }
                }
            }

            save_atomic(out_path, [&](FILE* f) { model.save(f, tok); });
            printf("[main] saved LAERC v2 model -> %s\n", out_path.c_str());
            return 0;
        }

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
        GdnChatOptions chat_opts;
        for (int idx = 3; idx < argc; ++idx) {
            std::string opt = argv[idx];
            auto next = [&]() -> std::string {
                if (idx + 1 >= argc) throw std::runtime_error("missing value for " + opt);
                return argv[++idx];
            };
            if      (opt == "--threads")     threads = std::stoi(next());
            else if (opt == "--raw")         chat_opts.raw_mode = true;
            else if (opt == "--temp")        chat_opts.temp = std::stof(next());
            else if (opt == "--topp")        chat_opts.top_p = std::stof(next());
            else if (opt == "--topk")        chat_opts.top_k = std::max(0, std::stoi(next()));
            else if (opt == "--rep")         chat_opts.rep_penalty = std::max(1.0f, std::stof(next()));
            else if (opt == "--len")         chat_opts.gen_len = std::max(1, std::stoi(next()));
            else if (opt == "--stop")        chat_opts.stop_str = unescape_stop(next());
            else if (opt == "--user-prefix") chat_opts.user_prefix = unescape_stop(next());
            else if (opt == "--asst-prefix") chat_opts.asst_prefix = unescape_stop(next());
            else {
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
        if (memcmp(magic, "GDQ1", 4) == 0) {
            GDNQuantModel model;
            GDNQuantModel::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: LAERC v3 Gated DeltaNet Quantized (GDQ1 %s, %s), vocab=%d d=%d heads=%d (dh=%d) layers=%d ff=%d conv_k=%d tie=%d params=%.2fM threads=%d\n",
                   model.quant_name(), quant_simd_backend_name(),
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.num_heads, model.cfg.head_dim(),
                   model.cfg.num_layers, model.cfg.d_ff, model.cfg.conv_kernel, model.cfg.tie_weights,
                   static_cast<double>(model.param_count()) / 1e6, pool.num_threads());
            run_gdn_chat_loop<GDNQuantModel, GDNQuantModel::InferScratch>(model, tok, pool, chat_opts);
            return 0;
        } else if (memcmp(magic, "GDN1", 4) == 0) {
            GDNModel model;
            GDNModel::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: LAERC v3 Gated DeltaNet (GDN1), vocab=%d d=%d heads=%d (dh=%d) layers=%d ff=%d conv_k=%d tie=%d params=%.2fM threads=%d\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.num_heads, model.cfg.head_dim(),
                   model.cfg.num_layers, model.cfg.d_ff, model.cfg.conv_kernel, model.cfg.tie_weights,
                   static_cast<double>(model.param_count()) / 1e6, pool.num_threads());
            run_gdn_chat_loop<GDNModel, GDNModel::InferScratch>(model, tok, pool, chat_opts);
            return 0;
        } else if (memcmp(magic, "LAQ1", 4) == 0) {
            LAERCv2QuantModel model;
            LAERCv2QuantModel::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: LAERC v2 Quantized (LAQ1 %s, %s), vocab=%d d=%d k=%d scales=%d delta=%d D_res=%d layers=%d hidden=%d ff=%d params=%.2fM threads=%d\n",
                   model.quant_name(), quant_simd_backend_name(),
                   model.cfg.vocab_size, model.cfg.d_embed, model.cfg.local_k, model.cfg.num_scales,
                   model.cfg.delta_dim, model.res_dim(), model.cfg.num_layers, model.cfg.d_hidden,
                   model.cfg.d_ff, static_cast<double>(model.param_count()) / 1e6, pool.num_threads());
            run_v2_chat_loop<LAERCv2QuantModel, LAERCv2QuantModel::InferScratch>(model, tok, pool);
            return 0;
        } else if (memcmp(magic, "LAE3", 4) == 0) {
            LAERCv2Model model;
            LAERCv2Model::load(guard.get(), model, tok);
            guard.close();
            printf("[chat] format: LAERC v2 (LAE3), vocab=%d d=%d k=%d scales=%d delta=%d D_res=%d layers=%d hidden=%d ff=%d params=%.2fM threads=%d\n",
                   model.cfg.vocab_size, model.cfg.d_embed, model.cfg.local_k, model.cfg.num_scales,
                   model.cfg.delta_dim, model.res_dim(), model.cfg.num_layers, model.cfg.d_hidden,
                   model.cfg.d_ff, static_cast<double>(model.param_count()) / 1e6, pool.num_threads());
            run_v2_chat_loop<LAERCv2Model, LAERCv2Model::SampleScratch>(model, tok, pool);
            return 0;
        } else if (memcmp(magic, "LAE2", 4) == 0) {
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
        } else if (memcmp(magic, "GDQ1", 4) == 0) {
            GDNQuantModel model;
            BPETokenizer tok;
            GDNQuantModel::load(guard.get(), model, tok);
            double state_mb = static_cast<double>(model.state_bytes()) / (1024.0 * 1024.0);
            printf("format: LAERC v3 Gated DeltaNet Quantized (GDQ1 %s), size: %.2f MB, params: %.2fM\n",
                   model.quant_name(), mb, static_cast<double>(model.param_count()) / 1e6);
            printf("vocab=%d d_model=%d heads=%d (dh=%d) layers=%d d_ff=%d conv_k=%d tie=%d state=%.2fMB simd=%s\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.num_heads, model.cfg.head_dim(),
                   model.cfg.num_layers, model.cfg.d_ff, model.cfg.conv_kernel, model.cfg.tie_weights,
                   state_mb, quant_simd_backend_name());
        } else if (memcmp(magic, "GDN1", 4) == 0) {
            GDNModel model;
            BPETokenizer tok;
            GDNModel::load(guard.get(), model, tok);
            double state_mb = static_cast<double>(model.state_bytes()) / (1024.0 * 1024.0);
            printf("format: LAERC v3 Gated DeltaNet (GDN1), size: %.2f MB, params: %.2fM\n",
                   mb, static_cast<double>(model.param_count()) / 1e6);
            printf("vocab=%d d_model=%d heads=%d (dh=%d) layers=%d d_ff=%d conv_k=%d tie=%d state=%.2fMB\n",
                   model.cfg.vocab_size, model.cfg.d_model, model.cfg.num_heads, model.cfg.head_dim(),
                   model.cfg.num_layers, model.cfg.d_ff, model.cfg.conv_kernel, model.cfg.tie_weights,
                   state_mb);
        } else if (memcmp(magic, "LAQ1", 4) == 0) {
            LAERCv2QuantModel model;
            BPETokenizer tok;
            LAERCv2QuantModel::load(guard.get(), model, tok);
            printf("format: LAERC v2 Quantized (LAQ1 %s), size: %.2f MB, params: %.2fM\n",
                   model.quant_name(), mb, static_cast<double>(model.param_count()) / 1e6);
            printf("vocab=%d d_embed=%d local_k=%d scales=%d delta_dim=%d D_res=%d layers=%d d_hidden=%d d_ff=%d simd=%s\n",
                   model.cfg.vocab_size, model.cfg.d_embed, model.cfg.local_k, model.cfg.num_scales,
                   model.cfg.delta_dim, model.res_dim(), model.cfg.num_layers, model.cfg.d_hidden,
                   model.cfg.d_ff, quant_simd_backend_name());
        } else if (memcmp(magic, "LAE3", 4) == 0) {
            LAERCv2Model model;
            BPETokenizer tok;
            LAERCv2Model::load(guard.get(), model, tok);
            printf("format: LAERC v2 (LAE3), size: %.2f MB, params: %.2fM\n",
                   mb, static_cast<double>(model.param_count()) / 1e6);
            printf("vocab=%d d_embed=%d local_k=%d scales=%d delta_dim=%d D_res=%d layers=%d d_hidden=%d d_ff=%d train_embed=%d\n",
                   model.cfg.vocab_size, model.cfg.d_embed, model.cfg.local_k, model.cfg.num_scales,
                   model.cfg.delta_dim, model.res_dim(), model.cfg.num_layers, model.cfg.d_hidden,
                   model.cfg.d_ff, model.cfg.train_embed);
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
