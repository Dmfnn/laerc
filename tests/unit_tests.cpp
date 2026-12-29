#include "chat_session.hpp"
#include "corpus_builder.hpp"
#include "dialog_masks.hpp"
#include "document_reader.hpp"
#include "stream_positions.hpp"
#include "tools.hpp"
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace ngrc;

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

BPETokenizer make_tokenizer() {
    BPETokenizer tok;
    std::string text;
    for (int i = 0; i < 200; ++i) text += "hello world привет мир\n";
    tok.train(text, 300, static_cast<int>(text.size()));
    return tok;
}

void test_control_tokens() {
    const BPETokenizer tok = make_tokenizer();
    const std::string text = "<|user|>hello<|end|> <| not a marker";
    const std::vector<int32_t> ids = tok.encode(text);
    CHECK(ids.front() == tok.special_id(SpecialToken::User));
    CHECK(tok.decode_seq(ids) == text);
    for (const int32_t id : tok.encode_ordinary(text)) CHECK(!tok.is_special(id));
    CHECK(strip_special_texts("a<|en<|end|>d|>b") == "ab");

    FILE* file = tmpfile();
    CHECK(file != nullptr);
    tok.save(file);
    rewind(file);
    BPETokenizer loaded;
    loaded.load(file);
    fclose(file);
    CHECK(loaded.has_specials && loaded.merges == tok.merges);
    CHECK(loaded.encode(text) == ids);
}

void test_dialog_encoding_and_masks() {
    const BPETokenizer tok = make_tokenizer();
    const RawDocument document = {"User: hi <|call|>\n", "Assistant: a\n", "Call: read_file\n", "x.txt\n",
                                  "Result: data\n", "Assistant: done\n"};
    std::vector<int32_t> ids;
    DialogDocumentEncoder(tok).encode(document, ids);
    CHECK(tok.decode_seq(ids) ==
          "<|user|>hi<|end|><|assistant|>a<|call|>read_file\nx.txt<|/call|>"
          "<|result|>data<|/result|>done<|end|><|eod|>");

    std::vector<int32_t> twice = ids;
    twice.insert(twice.end(), ids.begin(), ids.end());
    const DialogMasks masks = DialogMaskBuilder(tok).build(twice, true);
    CHECK(masks.reset_count == 1 && masks.reset[ids.size()] == 1);

    std::string trained;
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        if (masks.loss[i]) trained += tok.decode(ids[i + 1]);
    }
    CHECK(trained == "a<|call|>read_file\nx.txt<|/call|>done<|end|>");
}

void test_document_splitting() {
    char path[] = "/tmp/ngrc-docs-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    const std::string content = "User: a\nAssistant: b<|end|>\n\nfirst<|end|>second\n";
    CHECK(write(fd, content.data(), content.size()) == static_cast<ssize_t>(content.size()));
    close(fd);

    DocumentReader reader(path, document_separators(SourceFormat::Dialog));
    RawDocument document;
    CHECK(reader.next(document) && document == (RawDocument{"User: a\n", "Assistant: b"}));
    CHECK(reader.next(document) && document == (RawDocument{"first"}));
    CHECK(reader.next(document) && document == (RawDocument{"second\n"}));
    CHECK(!reader.next(document));
    remove(path);
}

void test_stream_positions_continue() {
    const std::vector<int> start = stream_positions(10, 1010, 8, 42, 0);
    const std::vector<int> later = stream_positions(10, 1010, 8, 42, 2500);
    for (size_t i = 0; i < start.size(); ++i) {
        CHECK(later[i] == 10 + (start[i] - 10 + 2500) % 1000);
    }
}

void test_source_spec() {
    const CorpusSourceSpec spec = CorpusSourceSpec::parse("/a:b/c.txt:2.5:dialog");
    CHECK(spec.path == "/a:b/c.txt" && spec.weight == 2.5 && spec.format == SourceFormat::Dialog);
    bool rejected = false;
    try { CorpusSourceSpec::parse("c.txt:x:docs"); } catch (const std::runtime_error&) { rejected = true; }
    CHECK(rejected);
}

void test_tools() {
    char root[] = "/tmp/ngrc-tools-XXXXXX";
    CHECK(mkdtemp(root) != nullptr);
    const std::string note = std::string(root) + "/note.txt";
    FILE* file = fopen(note.c_str(), "wb");
    CHECK(file != nullptr);
    fputs("secret=42", file);
    fclose(file);

    ToolRegistry tools;
    tools.add(std::make_unique<ReadFileTool>(root, 100));
    tools.add(std::make_unique<CommandTool>("echo", "/bin/echo", 100, 5000));
    tools.add(std::make_unique<CommandTool>("slow", "/bin/sleep", 100, 100));
    CHECK(tools.execute("read_file\nnote.txt") == "secret=42");
    CHECK(tools.execute("read_file\n../../etc/passwd").compare(0, 6, "error:") == 0);
    CHECK(tools.execute("read_file\n/etc/passwd").compare(0, 6, "error:") == 0);
    CHECK(tools.execute("echo\n$(id); ls") == "$(id); ls\n");
    CHECK(tools.execute("slow\n5") == "error: tool timed out");
    CHECK(tools.execute("nope\nx").compare(0, 6, "error:") == 0);
    CHECK(truncate_utf8("ab\xD0\xBF", 3) == "ab");

    remove(note.c_str());
    rmdir(root);
}

// Model that emits a fixed token sequence and records everything written into its state.
struct ScriptedScratch {
    std::vector<float> logits;
    void init(const GDNConfig& cfg) { logits.assign(static_cast<size_t>(cfg.vocab_size), 0.0f); }
};

struct ScriptedModel {
    GDNConfig cfg;
    mutable std::deque<int32_t> script;
    mutable std::vector<int32_t> seen;

    void feed_token_only(int32_t token, GDNState&, ScriptedScratch&, ThreadPool*) const { seen.push_back(token); }

    void forward_token(int32_t token, GDNState&, ScriptedScratch& scratch, bool, ThreadPool*) const {
        seen.push_back(token);
        std::fill(scratch.logits.begin(), scratch.logits.end(), 0.0f);
        CHECK(!script.empty());
        scratch.logits[static_cast<size_t>(script.front())] = 100.0f;
        script.pop_front();
    }
};

void test_chat_tool_round_trip() {
    const BPETokenizer tok = make_tokenizer();
    ScriptedModel model;
    model.cfg.vocab_size = tok.vocab_size();
    model.cfg.d_model = 8;
    model.cfg.num_heads = 2;
    model.cfg.num_layers = 1;

    auto push = [&](const std::string& text) {
        for (const int32_t id : tok.encode(text)) model.script.push_back(id);
    };
    push("<|call|>echo\nhello<|/call|>world<|end|>");

    ToolRegistry tools;
    tools.add(std::make_unique<CommandTool>("echo", "/bin/echo", 100, 5000));
    ThreadPool pool(1);
    ChatOptions options;
    options.sampling.temperature = 0.0f;
    options.sampling.rep_penalty = 1.0f;

    std::istringstream input("hello\n/quit\n");
    std::streambuf* original = std::cin.rdbuf(input.rdbuf());
    ChatSession<ScriptedModel, ScriptedScratch>(model, tok, pool, tools, options).run();
    std::cin.rdbuf(original);

    CHECK(model.script.empty());
    CHECK(tok.decode_seq(model.seen) ==
          "<|user|>hello<|end|><|assistant|><|call|>echo\nhello<|/call|>"
          "<|result|>hello\n<|/result|>world<|end|>");
}

} // namespace

int main() {
    test_control_tokens();
    test_dialog_encoding_and_masks();
    test_document_splitting();
    test_stream_positions_continue();
    test_source_spec();
    test_tools();
    test_chat_tool_round_trip();
    printf("\nunit tests passed\n");
    return 0;
}
