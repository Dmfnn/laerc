#pragma once
#include "corpus.hpp"
#include "common.hpp"
#include "gdn.hpp"
#include "gdn_quant.hpp"
#include "tokenizer.hpp"
#include <cstdio>
#include <cstring>
#include <string>

namespace ngrc {

enum class FileKind { TokenCorpus, Model, Checkpoint, QuantizedModel, Unknown };

inline FileKind detect_file_kind(const std::string& path) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);
    char magic[4] = {};
    if (fread(magic, 1, sizeof(magic), guard.get()) != sizeof(magic)) return FileKind::Unknown;
    TokenWidth width;
    if (token_width_of(magic, width)) return FileKind::TokenCorpus;
    if (std::memcmp(magic, "GDN1", 4) == 0) return FileKind::Model;
    if (std::memcmp(magic, "GDN2", 4) == 0) return FileKind::Checkpoint;
    if (std::memcmp(magic, "GDQ1", 4) == 0) return FileKind::QuantizedModel;
    return FileKind::Unknown;
}

// Loads a FP32 model or training checkpoint together with its tokenizer.
inline void load_float_model(const std::string& path, GDNModel& model, BPETokenizer& tok) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);
    GDNModel::load(guard.get(), model, tok);
}

inline void load_quant_model(const std::string& path, GDNQuantModel& model, BPETokenizer& tok) {
    FileGuard guard(fopen(path.c_str(), "rb"));
    if (!guard) throw std::runtime_error("cannot open " + path);
    GDNQuantModel::load(guard.get(), model, tok);
}

// Extracts the tokenizer stored inside a token corpus or any model file.
inline BPETokenizer load_tokenizer_from_file(const std::string& path) {
    BPETokenizer tok;
    switch (detect_file_kind(path)) {
        case FileKind::TokenCorpus: {
            FileGuard guard(fopen(path.c_str(), "rb"));
            if (!guard) throw std::runtime_error("cannot open " + path);
            constexpr off_t kTokenizerOffset = 16; // magic, vocab size, token count
            if (fseeko(guard.get(), kTokenizerOffset, SEEK_SET) != 0) throw std::runtime_error("fseeko failed");
            tok.load(guard.get());
            break;
        }
        case FileKind::Model:
        case FileKind::Checkpoint: {
            GDNModel model;
            load_float_model(path, model, tok);
            break;
        }
        case FileKind::QuantizedModel: {
            GDNQuantModel model;
            load_quant_model(path, model, tok);
            break;
        }
        case FileKind::Unknown:
            throw std::runtime_error("tokenizer source must be a TOK1 corpus or a model file: " + path);
    }
    return tok;
}

// Writes through a temporary file so that an interrupted save never destroys the old one.
template <typename SaveFn>
inline void save_atomic(const std::string& out_path, SaveFn&& save_fn) {
    const std::string tmp_path = out_path + ".tmp";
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

} // namespace ngrc
