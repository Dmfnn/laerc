#pragma once
#include "common.hpp"
#include "features.hpp"
#include "gdn.hpp"
#include "special_tokens.hpp"
#include "thread_pool.hpp"
#include "tokenizer.hpp"
#include "tools.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace ngrc {

struct ChatOptions {
    bool        raw_mode = false;
    int         gen_len = 256;
    int         max_tool_calls = 4; // per reply
    std::string system_prompt;
    SamplingConfig sampling = default_sampling();

    static SamplingConfig default_sampling() {
        SamplingConfig config;
        config.temperature = 0.7f;
        config.top_p = 0.9f;
        config.top_k = 40;
        config.rep_penalty = 1.12f;
        return config;
    }
};

// Interactive dialogue over the fixed size recurrent state of a model. Turns are built
// with the same control tokens the corpus uses, so chat matches training exactly.
template <typename ModelT, typename ScratchT>
class ChatSession {
public:
    ChatSession(const ModelT& model, const BPETokenizer& tokenizer, ThreadPool& pool,
                ToolRegistry& tools, ChatOptions options)
        : model_(model), tokenizer_(tokenizer), pool_(pool), tools_(tools), options_(std::move(options))
    {
        if (!options_.raw_mode && !tokenizer_.has_specials) {
            printf("[chat] this model has no dialogue control tokens: switching to raw completion\n");
            options_.raw_mode = true;
        }
        state_.init(model_.cfg);
        scratch_.init(model_.cfg);
    }

    void run() {
        printf("[chat] state: %.2f MB | mode: %s | tools: %s\n",
               static_cast<double>(state_.memory_bytes()) / (1024.0 * 1024.0),
               options_.raw_mode ? "raw" : "chat", tools_.empty() ? "none" : tools_.names().c_str());
        printf("[chat] commands: /temp X /topp X /topk N /rep X /len N /reset /quit\n");

        std::string line;
        while (true) {
            printf(options_.raw_mode ? "> " : "User> ");
            fflush(stdout);
            if (!std::getline(std::cin, line) || line == "/quit") break;
            if (line.empty()) continue;
            if (line[0] == '/' && handle_command(line)) continue;
            reply(line);
        }
    }

private:
    const ModelT&       model_;
    const BPETokenizer& tokenizer_;
    ThreadPool&         pool_;
    ToolRegistry&       tools_;
    ChatOptions         options_;
    GDNState            state_;
    ScratchT            scratch_;
    RNG                 rng_{12345};
    std::vector<int32_t> history_; // ordinary tokens only, for the repetition penalty
    bool                dialog_open_ = false;

    void reset() {
        state_.reset();
        history_.clear();
        dialog_open_ = false;
    }

    bool handle_command(const std::string& line) {
        const size_t space = line.find(' ');
        const std::string command = line.substr(0, space);
        if (command == "/reset") {
            reset();
            printf("[chat] context cleared\n");
            return true;
        }
        float* real = nullptr;
        int* integer = nullptr;
        if (command == "/temp") real = &options_.sampling.temperature;
        else if (command == "/topp") real = &options_.sampling.top_p;
        else if (command == "/rep") real = &options_.sampling.rep_penalty;
        else if (command == "/topk") integer = &options_.sampling.top_k;
        else if (command == "/len") integer = &options_.gen_len;
        else return false;

        try {
            const std::string value = space == std::string::npos ? std::string() : line.substr(space + 1);
            if (real) *real = std::max(0.0f, std::stof(value));
            else *integer = std::max(0, std::stoi(value));
            printf("[chat] %s = %s\n", command.c_str() + 1, value.c_str());
        } catch (const std::logic_error&) {
            printf("[chat] %s expects a number\n", command.c_str());
        }
        return true;
    }

    void append_text(const std::string& text, std::vector<int32_t>& ids) {
        const std::vector<int32_t> encoded = tokenizer_.encode_ordinary(text);
        ids.insert(ids.end(), encoded.begin(), encoded.end());
        history_.insert(history_.end(), encoded.begin(), encoded.end());
    }

    std::vector<int32_t> build_prompt(const std::string& line) {
        std::vector<int32_t> ids;
        if (options_.raw_mode) {
            append_text(line, ids);
            return ids;
        }
        auto turn = [&](SpecialToken role, const std::string& content) {
            ids.push_back(tokenizer_.special_id(role));
            append_text(strip_special_texts(content), ids);
            ids.push_back(tokenizer_.special_id(SpecialToken::End));
        };
        if (!dialog_open_ && !options_.system_prompt.empty()) turn(SpecialToken::System, options_.system_prompt);
        turn(SpecialToken::User, line);
        ids.push_back(tokenizer_.special_id(SpecialToken::Assistant));
        dialog_open_ = true;
        return ids;
    }

    void feed(int32_t token) { model_.feed_token_only(token, state_, scratch_, &pool_); }

    // Samples the continuation of `last`, never producing markers only the runtime may write.
    int32_t predict(int32_t last, bool in_call) {
        model_.forward_token(last, state_, scratch_, true, &pool_);
        if (tokenizer_.has_specials) {
            auto forbid = [&](SpecialToken token) {
                scratch_.logits[static_cast<size_t>(tokenizer_.special_id(token))] =
                    std::numeric_limits<float>::lowest() / 4.0f;
            };
            forbid(SpecialToken::System);
            forbid(SpecialToken::User);
            forbid(SpecialToken::Assistant);
            forbid(SpecialToken::Result);
            forbid(SpecialToken::ResultEnd);
            forbid(in_call ? SpecialToken::Call : SpecialToken::CallEnd);
            if (tools_.empty()) forbid(SpecialToken::Call);
        }
        return sample_from_logits(scratch_.logits.data(), model_.cfg.vocab_size, options_.sampling,
                                  &history_, &rng_);
    }

    bool is_control(int32_t token, SpecialToken expected) const {
        return tokenizer_.has_specials && token == tokenizer_.special_id(expected);
    }

    // Feeds the tool output back and returns its closing marker, not yet fed to the state.
    int32_t feed_tool_result(const std::string& call) {
        printf("\n[tool] %s\n", call.substr(0, call.find('\n')).c_str());
        const std::string result = strip_special_texts(tools_.execute(call));
        std::vector<int32_t> ids{tokenizer_.special_id(SpecialToken::Result)};
        append_text(result, ids);
        for (const int32_t id : ids) feed(id);
        return tokenizer_.special_id(SpecialToken::ResultEnd);
    }

    void reply(const std::string& line) {
        const std::vector<int32_t> prompt = build_prompt(line);
        if (prompt.empty()) return;
        const auto started = std::chrono::steady_clock::now();
        for (size_t idx = 0; idx + 1 < prompt.size(); ++idx) feed(prompt[idx]);

        int32_t last = prompt.back();
        bool pending = true; // `last` is not part of the state yet
        std::string call;
        bool in_call = false;
        int calls = 0;
        int generated = 0;

        while (generated < options_.gen_len) {
            const int32_t next = predict(last, in_call);
            pending = false;
            ++generated;
            if (is_control(next, SpecialToken::End) || is_control(next, SpecialToken::EndOfDialog)) {
                break;
            }
            if (is_control(next, SpecialToken::Call)) {
                if (calls >= options_.max_tool_calls) break;
                in_call = true;
                call.clear();
                last = next;
                pending = true;
            } else if (is_control(next, SpecialToken::CallEnd)) {
                feed(next);
                in_call = false;
                ++calls;
                last = feed_tool_result(call);
                pending = true;
            } else {
                const std::string piece = tokenizer_.decode(next);
                if (in_call) call += piece;
                else fwrite(piece.data(), 1, piece.size(), stdout);
                fflush(stdout);
                history_.push_back(next);
                last = next;
                pending = true;
            }
        }

        if (pending) feed(last);
        // Keep the state consistent with training: every turn is closed by <|end|>.
        if (!options_.raw_mode) {
            if (in_call) feed(tokenizer_.special_id(SpecialToken::CallEnd));
            feed(tokenizer_.special_id(SpecialToken::End));
        }

        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        printf("\n[%d tok | %.1f tok/s]\n", generated, generated / std::max(seconds, 1e-6));
        fflush(stdout);
        trim_history();
    }

    void trim_history() {
        const size_t keep = static_cast<size_t>(std::max(256, options_.sampling.rep_window * 2));
        if (history_.size() > keep) {
            history_.erase(history_.begin(), history_.end() - static_cast<std::ptrdiff_t>(keep));
        }
    }
};

} // namespace ngrc
