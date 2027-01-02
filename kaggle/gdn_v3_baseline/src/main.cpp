#include "chat_session.hpp"
#include "cli.hpp"
#include "corpus.hpp"
#include "corpus_builder.hpp"
#include "cuda_backend.hpp"
#include "model_io.hpp"
#include "thread_pool.hpp"
#include "tools.hpp"
#include "training_session.hpp"
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

using namespace ngrc;

namespace {

void usage(const char* prog) {
    printf("Usage:\n");
    printf("  %s build-corpus --source PATH:WEIGHT:docs|dialog|tagged [--source ...] --tokens N --out FILE\n", prog);
    printf("        [--tokenizer FILE | --bpe-size N --bpe-bytes N --bpe-cyrillic-share F] [--threads N] [--compact]\n");
    printf("  %s tokenize <data.txt> [--tokenizer FILE] [--bpe-size N] --out <tokens.bin>\n", prog);
    printf("  %s train    <data.txt|tokens.bin> [--resume FILE.ckpt | --init MODEL] [options]\n", prog);
    printf("  %s quantize <model.bin> [--q4|--q8] --out <model_q.bin>\n", prog);
    printf("  %s chat     <model.bin> [--system TEXT] [--raw] [--temp F] [--len N] [--threads N]\n", prog);
    printf("        [--read-root DIR] [--tool NAME=PROGRAM] [--tool-timeout SEC]\n");
    printf("  %s info     <model.bin|tokens.bin>\n", prog);
    printf("\nTraining options:\n");
    printf("  --d N --layers N --heads N --d-ff N --conv-k N --no-tie\n");
    printf("  --seq-len N --steps N (whole schedule) --batch N --grad-accum N --gpus N --device auto|cpu|cuda\n");
    printf("  --lr F --min-lr F --warmup N --wd F --clip F --seed N --sft-mask\n");
    printf("  --val-split F --val-every N --val-streams N --log-every N --save-every N --max-hours F\n");
}

bool resolve_use_cuda(const std::string& device) {
    if (device == "cpu") return false;
    if (device == "auto") return cuda::is_available();
    if (device != "cuda") throw std::runtime_error("unknown --device: " + device + " (expected auto|cpu|cuda)");
    if (!cuda::is_available())
        throw std::runtime_error("--device cuda: no CUDA GPU, or the binary was built without 'make USE_CUDA=1'");
    return true;
}

bool parse_bpe_option(ArgReader& args, BpeSampleOptions& bpe, int& vocab_size) {
    if (args.option() == "--bpe-size") vocab_size = args.integer();
    else if (args.option() == "--bpe-bytes") bpe.sample_bytes = static_cast<size_t>(args.integer64());
    else if (args.option() == "--bpe-cyrillic-share") bpe.cyrillic_share = args.real();
    else return false;
    return true;
}

void run_build_corpus(int argc, char** argv) {
    CorpusBuildOptions options;
    options.bpe.sample_bytes = size_t(32) << 20;
    std::string tokenizer_path;
    int threads = 0;
    ArgReader args(argc, argv, 2);
    while (args.advance()) {
        const std::string& option = args.option();
        if (parse_bpe_option(args, options.bpe, options.vocab_size)) continue;
        if (option == "--source") options.sources.push_back(CorpusSourceSpec::parse(args.value()));
        else if (option == "--tokens") options.target_tokens = args.integer64();
        else if (option == "--tokenizer") tokenizer_path = args.value();
        else if (option == "--threads") threads = args.integer();
        else if (option == "--out") options.out_path = args.value();
        else if (option == "--compact") options.width = TokenWidth::Compact;
        else args.reject();
    }
    if (options.out_path.empty()) throw std::runtime_error("build-corpus needs --out");

    ThreadPool pool(threads);
    CorpusBuilder builder(std::move(options), pool);
    builder.build(tokenizer_path.empty() ? builder.train_tokenizer() : load_tokenizer_from_file(tokenizer_path));
}

void run_tokenize(int argc, char** argv) {
    const std::string data_path = argv[2];
    std::string out_path = "tokens.bin", tokenizer_path;
    BpeSampleOptions bpe;
    int vocab_size = 16384, threads = 0;
    ArgReader args(argc, argv, 3);
    while (args.advance()) {
        if (parse_bpe_option(args, bpe, vocab_size)) continue;
        if (args.option() == "--tokenizer") tokenizer_path = args.value();
        else if (args.option() == "--threads") threads = args.integer();
        else if (args.option() == "--out") out_path = args.value();
        else args.reject();
    }
    ThreadPool pool(threads);
    if (tokenizer_path.empty()) tokenize_file_to_bin(data_path, out_path, vocab_size, bpe, pool);
    else tokenize_file_with_existing_tokenizer(data_path, out_path, load_tokenizer_from_file(tokenizer_path), pool);
}

void run_train(int argc, char** argv) {
    TrainingOptions options;
    options.data_path = argv[2];
    std::string device = "auto";
    int threads = 0;
    ArgReader args(argc, argv, 3);
    while (args.advance()) {
        const std::string& option = args.option();
        if (parse_bpe_option(args, options.bpe, options.bpe_size)) continue;
        if (option == "--threads") threads = args.integer();
        else if (option == "--device") device = args.value();
        else if (option == "--out") options.out_path = args.value();
        else if (option == "--resume") options.resume_path = args.value();
        else if (option == "--init") options.init_path = args.value();
        else if (option == "--d") options.model.d_model = args.integer();
        else if (option == "--layers") options.model.num_layers = args.integer();
        else if (option == "--heads") options.model.num_heads = args.integer();
        else if (option == "--d-ff") options.model.d_ff = args.integer();
        else if (option == "--conv-k") options.model.conv_kernel = args.integer();
        else if (option == "--no-tie") options.model.tie_weights = 0;
        else if (option == "--seq-len") options.seq_len = args.integer();
        else if (option == "--steps") options.steps = args.integer();
        else if (option == "--batch") options.batch = args.integer();
        else if (option == "--grad-accum") options.grad_accum = args.integer();
        else if (option == "--gpus") options.gpus = args.integer();
        else if (option == "--lr") { options.model.lr = static_cast<float>(args.real()); options.lr_set = true; }
        else if (option == "--min-lr") options.min_lr = static_cast<float>(args.real());
        else if (option == "--warmup") options.warmup = args.integer();
        else if (option == "--wd") { options.model.wd = static_cast<float>(args.real()); options.wd_set = true; }
        else if (option == "--clip") { options.model.clip_norm = static_cast<float>(args.real()); options.clip_set = true; }
        else if (option == "--seed") options.seed = static_cast<uint64_t>(args.integer64());
        else if (option == "--val-split") options.val_split = static_cast<float>(args.real());
        else if (option == "--val-every") options.val_every = args.integer();
        else if (option == "--val-streams") options.val_streams = args.integer();
        else if (option == "--log-every") options.log_every = args.integer();
        else if (option == "--save-every") options.save_every = args.integer();
        else if (option == "--max-hours") options.max_hours = args.real();
        else if (option == "--sft-mask") options.sft_mask = true;
        else args.reject();
    }
    options.use_cuda = resolve_use_cuda(device);
    ThreadPool pool(threads);
    TrainingSession(std::move(options), pool).run();
}

void run_quantize(int argc, char** argv) {
    const std::string in_path = argv[2];
    std::string out_path;
    QuantType type = QuantType::Q4_0;
    ArgReader args(argc, argv, 3);
    while (args.advance()) {
        if (args.option() == "--q4" || args.option() == "--q4_0") type = QuantType::Q4_0;
        else if (args.option() == "--q8" || args.option() == "--q8_0") type = QuantType::Q8_0;
        else if (args.option() == "--out") out_path = args.value();
        else args.reject();
    }
    if (out_path.empty()) out_path = in_path + (type == QuantType::Q8_0 ? ".q8.bin" : ".q4.bin");
    GDNModel model;
    BPETokenizer tok;
    load_float_model(in_path, model, tok);
    const GDNQuantModel quantized = GDNQuantModel::quantize_from(model, type);
    save_atomic(out_path, [&](FILE* f) { quantized.save(f, tok); });
    printf("[quantize] saved %s (%s)\n", out_path.c_str(), quantized.quant_name());
}

void run_chat(int argc, char** argv) {
    constexpr size_t kMaxToolOutputBytes = 6000;
    const std::string model_path = argv[2];
    ChatOptions options;
    ToolRegistry tools;
    std::vector<std::pair<std::string, std::string>> commands;
    int threads = 0, timeout_seconds = 30;
    ArgReader args(argc, argv, 3);
    while (args.advance()) {
        const std::string& option = args.option();
        if (option == "--threads") threads = args.integer();
        else if (option == "--raw") options.raw_mode = true;
        else if (option == "--system") options.system_prompt = unescape(args.value());
        else if (option == "--temp") options.sampling.temperature = static_cast<float>(args.real());
        else if (option == "--topp") options.sampling.top_p = static_cast<float>(args.real());
        else if (option == "--topk") options.sampling.top_k = args.integer();
        else if (option == "--rep") options.sampling.rep_penalty = static_cast<float>(args.real());
        else if (option == "--len") options.gen_len = args.integer();
        else if (option == "--read-root") tools.add(std::make_unique<ReadFileTool>(args.value(), kMaxToolOutputBytes));
        else if (option == "--tool-timeout") timeout_seconds = args.integer();
        else if (option == "--tool") {
            const std::string spec = args.value();
            const size_t equals = spec.find('=');
            if (equals == std::string::npos || equals == 0 || equals + 1 == spec.size())
                throw std::runtime_error("--tool expects NAME=PROGRAM, got " + spec);
            commands.emplace_back(spec.substr(0, equals), spec.substr(equals + 1));
        } else args.reject();
    }
    for (const auto& command : commands) {
        tools.add(std::make_unique<CommandTool>(command.first, command.second, kMaxToolOutputBytes,
                                                timeout_seconds * 1000));
    }

    ThreadPool pool(threads);
    BPETokenizer tok;
    if (detect_file_kind(model_path) == FileKind::QuantizedModel) {
        GDNQuantModel model;
        load_quant_model(model_path, model, tok);
        ChatSession<GDNQuantModel, GDNQuantModel::InferScratch>(model, tok, pool, tools, options).run();
    } else {
        GDNModel model;
        load_float_model(model_path, model, tok);
        ChatSession<GDNModel, GDNModel::InferScratch>(model, tok, pool, tools, options).run();
    }
}

template <typename ModelT>
void print_model(const char* format, const ModelT& model) {
    printf("format: %s params=%.2fM vocab=%d d=%d heads=%d layers=%d state=%.2fMB",
           format, static_cast<double>(model.param_count()) / 1e6, model.cfg.vocab_size, model.cfg.d_model,
           model.cfg.num_heads, model.cfg.num_layers,
           static_cast<double>(model.state_bytes()) / (1024.0 * 1024.0));
}

void run_info(int argc, char** argv) {
    (void)argc;
    const std::string path = argv[2];
    const FileKind kind = detect_file_kind(path);
    {
        FileGuard guard(fopen(path.c_str(), "rb"));
        if (!guard) throw std::runtime_error("cannot open " + path);
        printf("size: %.2f MB\n", static_cast<double>(file_size_bytes(guard.get())) / (1024.0 * 1024.0));
    }
    BPETokenizer tok;
    if (kind == FileKind::TokenCorpus) {
        const TokenCorpusHeader header = inspect_token_corpus(path);
        printf("format: TOK%d vocab=%d tokens=%lld\n", header.width == TokenWidth::Wide ? 1 : 2, header.vocab_size, static_cast<long long>(header.num_tokens));
    } else if (kind == FileKind::Model || kind == FileKind::Checkpoint) {
        GDNModel model;
        load_float_model(path, model, tok);
        print_model(kind == FileKind::Checkpoint ? "GDN2" : "GDN1", model);
        printf(" optimizer=%s step=%lld\n", model.optimizer_state_loaded ? "loaded" : "none",
               static_cast<long long>(model.t_adam));
    } else if (kind == FileKind::QuantizedModel) {
        GDNQuantModel model;
        load_quant_model(path, model, tok);
        print_model((std::string("GDQ1 ") + model.quant_name()).c_str(), model);
        printf("\n");
    } else {
        throw std::runtime_error("unknown format");
    }
}

int run_main(int argc, char** argv) {
    if (argc < 3) { usage(argv[0]); return 1; }
    const std::string mode = argv[1];
    if (mode == "build-corpus") run_build_corpus(argc, argv);
    else if (mode == "tokenize") run_tokenize(argc, argv);
    else if (mode == "train") run_train(argc, argv);
    else if (mode == "quantize") run_quantize(argc, argv);
    else if (mode == "chat") run_chat(argc, argv);
    else if (mode == "info") run_info(argc, argv);
    else { usage(argv[0]); return 1; }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& ex) {
        fprintf(stderr, "[error] %s\n", ex.what());
        return 1;
    }
}
