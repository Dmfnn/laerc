#pragma once
#include "bpe_sampler.hpp"
#include "corpus.hpp"
#include "document_reader.hpp"
#include "thread_pool.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace ngrc {

struct CorpusSourceSpec {
    std::string  path;
    double       weight = 1.0; // share of the produced tokens
    SourceFormat format = SourceFormat::Docs;

    // PATH:WEIGHT:FORMAT, parsed from the right so that the path may contain ':'.
    static CorpusSourceSpec parse(const std::string& spec) {
        const size_t format_sep = spec.rfind(':');
        const size_t weight_sep = format_sep == std::string::npos || format_sep == 0
            ? std::string::npos : spec.rfind(':', format_sep - 1);
        if (weight_sep == std::string::npos || weight_sep == 0)
            throw std::runtime_error("source must be PATH:WEIGHT:docs|dialog|tagged, got " + spec);
        CorpusSourceSpec source;
        source.path = spec.substr(0, weight_sep);
        const std::string weight = spec.substr(weight_sep + 1, format_sep - weight_sep - 1);
        size_t used = 0;
        try {
            source.weight = std::stod(weight, &used);
        } catch (const std::logic_error&) {
            used = 0;
        }
        if (used == 0 || used != weight.size() || !(source.weight > 0.0))
            throw std::runtime_error("source weight must be a positive number: " + spec);
        source.format = parse_source_format(spec.substr(format_sep + 1));
        return source;
    }
};

struct CorpusBuildOptions {
    std::vector<CorpusSourceSpec> sources;
    std::string      out_path;
    int64_t          target_tokens = 0;
    int              vocab_size = 16384;
    BpeSampleOptions bpe;
    TokenWidth       width = TokenWidth::Wide;
};

// Mixes several datasets into one TOK1 corpus. Documents of all sources are interleaved
// so that every training stream and the validation tail see the requested proportions.
class CorpusBuilder {
public:
    CorpusBuilder(CorpusBuildOptions options, ThreadPool& pool)
        : options_(std::move(options)), pool_(pool)
    {
        if (options_.sources.empty()) throw std::runtime_error("no --source given");
        if (options_.target_tokens <= 0) throw std::runtime_error("--tokens must be positive");
        for (const CorpusSourceSpec& source : options_.sources) total_weight_ += source.weight;
    }

    // Trains one tokenizer for all sources on samples proportional to their weights.
    BPETokenizer train_tokenizer() const {
        std::string text;
        for (const CorpusSourceSpec& source : options_.sources) {
            BpeSampleOptions bpe = options_.bpe;
            bpe.sample_bytes = std::max<size_t>(1, static_cast<size_t>(
                static_cast<double>(options_.bpe.sample_bytes) * source.weight / total_weight_));
            const BpeSample sample = BpeSampleBuilder(bpe).build(source.path);
            printf("[bpe] %s: %.2f MB Cyrillic + %.2f MB other\n", source.path.c_str(),
                   static_cast<double>(sample.cyrillic_bytes) / kMegabyte,
                   static_cast<double>(sample.other_bytes) / kMegabyte);
            text += sample.text;
            text += '\n';
        }
        text = strip_special_texts(std::move(text));
        BPETokenizer tokenizer;
        tokenizer.train(text, std::max(257 + kSpecialTokenCount, options_.vocab_size),
                        static_cast<int>(text.size()));
        return tokenizer;
    }

    void build(const BPETokenizer& tokenizer) {
        if (!tokenizer.has_specials)
            throw std::runtime_error("build-corpus needs a tokenizer with dialogue control tokens");

        std::vector<std::unique_ptr<Source>> sources;
        for (const CorpusSourceSpec& spec : options_.sources) {
            sources.push_back(std::make_unique<Source>(spec, spec.weight / total_weight_, tokenizer));
        }

        Tok1Writer writer(options_.out_path, tokenizer, options_.width);
        int64_t next_report = 0;
        while (writer.token_count() < options_.target_tokens) {
            std::vector<Batch> batches = plan_batches(sources);
            pool_.parallel_for(0, static_cast<int64_t>(batches.size()), [&](int64_t idx) {
                Batch& batch = batches[static_cast<size_t>(idx)];
                for (const RawDocument& document : batch.documents) {
                    batch.source->encoder->encode(document, batch.ids);
                }
            }, 1);

            for (Batch& batch : batches) {
                batch.source->account(batch);
                writer.append(batch.ids);
            }
            for (const auto& source : sources) source->check_productive();

            if (writer.token_count() >= next_report) {
                printf("[corpus] %lld / %lld tokens\n", static_cast<long long>(writer.token_count()),
                       static_cast<long long>(options_.target_tokens));
                fflush(stdout);
                next_report = writer.token_count() + std::max<int64_t>(1, options_.target_tokens / 20);
            }
        }
        writer.finish();
        report(sources, writer.token_count());
    }

private:
    static constexpr double kMegabyte = 1024.0 * 1024.0;
    static constexpr size_t kBatchBytes = 64 * 1024;
    static constexpr int    kBatchesPerThread = 4;
    static constexpr double kInitialBytesPerToken = 3.0;

    struct Source;

    struct Batch {
        Source*                  source = nullptr;
        std::vector<RawDocument> documents;
        std::vector<int32_t>     ids;
        size_t                   bytes = 0;
    };

    struct Source {
        CorpusSourceSpec                 spec;
        double                           share;
        DocumentReader                   reader;
        std::unique_ptr<DocumentEncoder> encoder;
        int64_t                          tokens = 0;
        int64_t                          planned = 0; // estimate for batches not yet encoded
        double                           bytes_per_token = kInitialBytesPerToken;
        int                              passes = 0;
        bool                             produced_since_rewind = false;
        bool                             empty_pass = false;

        Source(const CorpusSourceSpec& source_spec, double source_share, const BPETokenizer& tokenizer)
            : spec(source_spec), share(source_share), reader(source_spec.path, document_separators(source_spec.format)),
              encoder(make_document_encoder(source_spec.format, tokenizer)) {}

        Batch read_batch() {
            Batch batch;
            batch.source = this;
            RawDocument document;
            while (batch.bytes < kBatchBytes) {
                if (!reader.next(document)) {
                    if (!batch.documents.empty()) break;
                    ++passes;
                    reader.rewind();
                    if (!reader.next(document))
                        throw std::runtime_error("source has no documents: " + spec.path);
                }
                for (const std::string& line : document) batch.bytes += line.size();
                batch.documents.push_back(document);
            }
            return batch;
        }

        void account(const Batch& batch) {
            tokens += static_cast<int64_t>(batch.ids.size());
            planned = 0;
            if (!batch.ids.empty()) {
                bytes_per_token = static_cast<double>(batch.bytes) / static_cast<double>(batch.ids.size());
                produced_since_rewind = true;
            }
        }

        // A source whose format never yields tokens would otherwise be read forever.
        void check_productive() {
            if (passes > 0 && !produced_since_rewind)
                throw std::runtime_error("source yields no tokens, check its format: " + spec.path);
        }
    };

    CorpusBuildOptions options_;
    ThreadPool&        pool_;
    double             total_weight_ = 0.0;

    // Every batch goes to the source that lags furthest behind its share.
    std::vector<Batch> plan_batches(const std::vector<std::unique_ptr<Source>>& sources) const {
        const int count = std::max(1, pool_.num_threads()) * kBatchesPerThread;
        std::vector<Batch> batches;
        for (int index = 0; index < count; ++index) {
            int64_t total = 0;
            for (const auto& source : sources) total += source->tokens + source->planned;
            if (total >= options_.target_tokens) break;
            Source* most_behind = sources.front().get();
            double best_deficit = -1e300;
            for (const auto& source : sources) {
                const double deficit = source->share * static_cast<double>(total + 1) -
                                       static_cast<double>(source->tokens + source->planned);
                if (deficit > best_deficit) { best_deficit = deficit; most_behind = source.get(); }
            }
            batches.push_back(most_behind->read_batch());
            most_behind->planned += std::max<int64_t>(1, static_cast<int64_t>(
                static_cast<double>(batches.back().bytes) / most_behind->bytes_per_token));
        }
        return batches;
    }

    void report(const std::vector<std::unique_ptr<Source>>& sources, int64_t total) const {
        printf("[corpus] saved %s: %lld tokens\n", options_.out_path.c_str(), static_cast<long long>(total));
        for (const auto& source : sources) {
            printf("[corpus]   %5.1f%% %s (repeated %d time(s))\n",
                   100.0 * static_cast<double>(source->tokens) / static_cast<double>(std::max<int64_t>(1, total)),
                   source->spec.path.c_str(), source->passes);
        }
    }
};

} // namespace ngrc
