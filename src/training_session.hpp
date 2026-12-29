#pragma once
#include "common.hpp"
#include "corpus.hpp"
#include "cuda_backend.hpp"
#include "dialog_masks.hpp"
#include "gdn.hpp"
#include "model_io.hpp"
#include "thread_pool.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ngrc {

struct TrainingOptions {
    std::string data_path;
    std::string out_path = "model.bin";
    std::string resume_path; // continue the same run: weights, optimizer, schedule and data position
    std::string init_path;   // start a new phase from these weights
    bool        use_cuda = false;
    int         gpus = 0;
    GDNConfig   model;
    bool        lr_set = false, wd_set = false, clip_set = false;
    BpeSampleOptions bpe;
    int         bpe_size = 16384;
    int         steps = 50000; // total length of the schedule, across all sessions
    int         batch = 16;
    int         seq_len = 256;
    int         grad_accum = 1;
    int         warmup = 500;
    float       min_lr = -1.0f;
    uint64_t    seed = 42;
    float       val_split = 0.02f;
    int         val_every = 1000;
    int         val_streams = 64;
    int         log_every = 100;
    int         save_every = 5000;
    double      max_hours = 0.0; // 0: no time limit
    bool        sft_mask = false;
};

struct TrainingData {
    std::vector<int32_t> ids;
    DialogMasks masks;
    int train_start = 0, train_end = 0;
    int val_start = 0, val_end = 0;

    const std::vector<uint8_t>* reset() const { return masks.reset.empty() ? nullptr : &masks.reset; }
    const std::vector<uint8_t>* loss() const { return masks.loss.empty() ? nullptr : &masks.loss; }
    bool has_validation() const { return val_end > val_start; }
};

// Device specific part of the training loop.
class TrainingBackend {
public:
    virtual ~TrainingBackend() = default;
    virtual void step(float lr) = 0;
    // Mean loss of the steps made since the previous call.
    virtual float take_loss() = 0;
    virtual float validate(int streams) = 0;
    // Makes `model` hold the current weights and optimizer state.
    virtual void synchronize() = 0;
    virtual const char* name() const = 0;
};

class CpuTrainingBackend final : public TrainingBackend {
public:
    CpuTrainingBackend(GDNModel& model, const TrainingData& data, ThreadPool& pool, const TrainingOptions& options)
        : model_(model), data_(data), pool_(pool), options_(options)
    {
        const int64_t consumed = static_cast<int64_t>(model.t_adam) * options.grad_accum * options.seq_len;
        workspace_.init(model.cfg, pool.num_threads(), options.batch, options.seq_len,
                        data.train_start, data.train_end, options.seed, consumed);
    }

    void step(float lr) override {
        loss_sum_ += model_.train_step_bptt(data_.ids, data_.reset(), data_.loss(), workspace_, pool_,
                                            lr, options_.grad_accum);
        ++loss_count_;
    }

    float take_loss() override {
        const float mean = loss_count_ > 0 ? static_cast<float>(loss_sum_ / loss_count_) : 0.0f;
        loss_sum_ = 0.0;
        loss_count_ = 0;
        return mean;
    }

    float validate(int streams) override {
        return model_.eval_bptt_loss(data_.ids, data_.reset(), data_.loss(), data_.val_start, data_.val_end,
                                     streams, options_.seq_len, pool_);
    }

    void synchronize() override {} // the CPU trainer updates the model in place
    const char* name() const override { return "gdn-v3"; }

private:
    GDNModel&              model_;
    const TrainingData&    data_;
    ThreadPool&            pool_;
    const TrainingOptions& options_;
    GDNModel::CpuBpttWorkspace workspace_;
    double loss_sum_ = 0.0;
    int    loss_count_ = 0;
};

class CudaTrainingBackend final : public TrainingBackend {
public:
    CudaTrainingBackend(GDNModel& model, const TrainingData& data, const TrainingOptions& options)
        : model_(model), data_(data), options_(options),
          trainer_(model, data.ids, data.reset(), data.loss(), data.train_start, data.train_end,
                   options.batch, options.seq_len, options.seed, options.gpus, options.grad_accum) {}

    void step(float lr) override {
        trainer_.train_step(lr);
        ++pending_;
    }

    float take_loss() override {
        const float mean = trainer_.fetch_and_reset_loss(std::max(1, pending_));
        pending_ = 0;
        return mean;
    }

    float validate(int streams) override {
        return trainer_.eval_bptt_loss(data_.val_start, data_.val_end, streams, options_.seq_len);
    }

    void synchronize() override {
        trainer_.download_weights(model_);
        trainer_.download_optimizer_state(model_);
    }

    const char* name() const override { return "gdn-v3-gpu"; }

private:
    GDNModel&              model_;
    const TrainingData&    data_;
    const TrainingOptions& options_;
    cuda::GdnGpuTrainer    trainer_;
    int pending_ = 0;
};

// Owns one training run: model, corpus, schedule, logging and checkpoints.
class TrainingSession {
public:
    TrainingSession(TrainingOptions options, ThreadPool& pool) : options_(std::move(options)), pool_(pool) {
        validate_options();
    }

    void run() {
        const auto session_start = Clock::now();
        prepare_model_and_corpus();
        prepare_masks_and_split();

        const int first_step = static_cast<int>(model_.t_adam) + 1;
        const int steps = options_.steps;
        printf("[train] params=%.2fM, state=%.2f MB, batch=%d seq=%d steps=%d..%d backend=%s\n",
               static_cast<double>(model_.param_count()) / 1e6,
               static_cast<double>(model_.state_bytes()) / (1024.0 * 1024.0),
               options_.batch, options_.seq_len, first_step, steps, options_.use_cuda ? "CUDA" : "CPU");
        if (first_step > steps) {
            printf("[train] the checkpoint already completed all %d steps\n", steps);
            save_model();
            return;
        }

        std::unique_ptr<TrainingBackend> backend;
        if (options_.use_cuda) backend = std::make_unique<CudaTrainingBackend>(model_, data_, options_);
        else backend = std::make_unique<CpuTrainingBackend>(model_, data_, pool_, options_);

        const float max_lr = model_.cfg.lr;
        const float min_lr = options_.min_lr >= 0.0f ? options_.min_lr : max_lr * 0.1f;
        const int warmup = std::max(0, std::min(options_.warmup, steps / 2));
        const auto train_start = Clock::now();
        double ema = 0.0;
        bool ema_ready = false;

        for (int step = first_step; step <= steps; ++step) {
            backend->step(cosine_lr_schedule(step, steps, max_lr, min_lr, warmup));
            const bool out_of_time = options_.max_hours > 0.0 && step < steps &&
                                     seconds_since(session_start) >= options_.max_hours * 3600.0;
            const bool last = step == steps || out_of_time;

            if (step % options_.log_every == 0 || step == first_step || last) {
                const float loss = backend->take_loss();
                ema = ema_ready ? 0.9 * ema + 0.1 * loss : loss;
                ema_ready = true;
                const double speed = (step - first_step + 1) / std::max(seconds_since(train_start), 1e-9);
                printf("[%s] step %d loss %.4f ema %.4f ppl %.2f (%.2f step/s)\n",
                       backend->name(), step, loss, ema, std::exp(ema), speed);
                fflush(stdout);
            }
            if (data_.has_validation() && options_.val_every > 0 && (step % options_.val_every == 0 || last)) {
                const float loss = backend->validate(options_.val_streams);
                printf("[%s] VAL step %d loss %.4f ppl %.2f\n", backend->name(), step, loss, std::exp(loss));
                fflush(stdout);
            }
            if (!last && options_.save_every > 0 && step % options_.save_every == 0) {
                backend->synchronize();
                save_checkpoint();
            }
            if (out_of_time) {
                printf("[train] time limit reached at step %d of %d; continue with --resume %s.ckpt\n",
                       step, steps, options_.out_path.c_str());
                break;
            }
        }

        backend->synchronize();
        save_checkpoint();
        save_model();
    }

private:
    using Clock = std::chrono::steady_clock;

    TrainingOptions options_;
    ThreadPool&     pool_;
    GDNModel        model_;
    BPETokenizer    tokenizer_;
    TrainingData    data_;

    static double seconds_since(Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    }

    void validate_options() const {
        const TrainingOptions& o = options_;
        if (o.batch <= 0 || o.seq_len <= 0 || o.grad_accum <= 0 || o.steps <= 0 || o.gpus < 0 ||
            o.save_every < 0 || o.log_every <= 0 || o.val_every < 0 || o.val_streams <= 0 ||
            o.max_hours < 0.0 || o.val_split < 0.0f || o.val_split >= 0.5f)
            throw std::runtime_error("invalid training options");
        if (!o.resume_path.empty() && !o.init_path.empty())
            throw std::runtime_error("--resume and --init are mutually exclusive");
    }

    void prepare_model_and_corpus() {
        const bool resume = !options_.resume_path.empty();
        const std::string& source = resume ? options_.resume_path : options_.init_path;
        if (source.empty()) {
            load_corpus_auto(options_.data_path, options_.bpe_size, options_.bpe, pool_, tokenizer_, data_.ids);
            GDNConfig config = options_.model;
            config.vocab_size = tokenizer_.vocab_size();
            config.validate();
            model_.cfg = config;
            RNG rng(options_.seed);
            model_.init_weights(rng);
            model_.reset_optimizer();
            return;
        }

        load_float_model(source, model_, tokenizer_);
        if (options_.lr_set) model_.cfg.lr = options_.model.lr;
        if (options_.wd_set) model_.cfg.wd = options_.model.wd;
        if (options_.clip_set) model_.cfg.clip_norm = options_.model.clip_norm;
        if (resume) {
            if (!model_.optimizer_state_loaded)
                throw std::runtime_error("--resume needs a .ckpt with optimizer state; use --init for plain weights");
            printf("[train] resuming %s after step %lld\n", source.c_str(), static_cast<long long>(model_.t_adam));
        } else {
            model_.reset_optimizer();
            model_.t_adam = 0;
            printf("[train] initialised weights from %s\n", source.c_str());
        }
        load_corpus_with_tokenizer(options_.data_path, tokenizer_, pool_, data_.ids);
    }

    void prepare_masks_and_split() {
        if (data_.ids.size() >= static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("corpus exceeds 2^31 tokens; build a smaller one");
        data_.masks = DialogMaskBuilder(tokenizer_).build(data_.ids, options_.sft_mask);
        if (!data_.masks.reset.empty()) {
            printf("[train] documents: %lld%s\n", static_cast<long long>(data_.masks.reset_count),
                   options_.sft_mask ? "" : " (loss on every token)");
        }
        if (options_.sft_mask) {
            if (data_.masks.loss_count == 0) throw std::runtime_error("--sft-mask: corpus has no assistant turns");
            printf("[train] loss on %.1f%% of tokens (assistant turns)\n",
                   100.0 * static_cast<double>(data_.masks.loss_count) / static_cast<double>(data_.ids.size()));
        }

        const int total = static_cast<int>(data_.ids.size());
        const int seq = options_.seq_len;
        int train_tokens = total;
        if (options_.val_split > 0.0f && total / 4 >= seq) {
            const int split = static_cast<int>(static_cast<double>(total) * (1.0 - options_.val_split));
            if (split / 2 > seq && total - split > seq + 4) {
                train_tokens = split;
                data_.val_start = split;
                data_.val_end = total;
            }
        }
        data_.train_start = 0;
        data_.train_end = train_tokens - 1;
        if (data_.train_end - data_.train_start < std::max(4, seq))
            throw std::runtime_error("corpus is too short for this --seq-len");
    }

    void save_checkpoint() {
        const std::string path = options_.out_path + ".ckpt";
        save_atomic(path, [&](FILE* f) { model_.save_checkpoint(f, tokenizer_); });
        printf("[train] checkpoint saved -> %s (step %lld)\n", path.c_str(), static_cast<long long>(model_.t_adam));
        fflush(stdout);
    }

    void save_model() {
        save_atomic(options_.out_path, [&](FILE* f) { model_.save(f, tokenizer_); });
        printf("[train] model saved -> %s\n", options_.out_path.c_str());
    }
};

} // namespace ngrc
