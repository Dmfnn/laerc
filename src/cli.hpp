#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ngrc {

// Sequential reader of command line options with checked numeric conversion.
class ArgReader {
public:
    ArgReader(int argc, char** argv, int first) : argc_(argc), argv_(argv), next_(first) {}

    bool advance() {
        if (next_ >= argc_) return false;
        option_ = argv_[next_++];
        return true;
    }

    const std::string& option() const { return option_; }

    std::string value() {
        if (next_ >= argc_) throw std::runtime_error("missing value for " + option_);
        return argv_[next_++];
    }

    int integer() {
        return parse([](const std::string& text, size_t* used) { return std::stoi(text, used); });
    }

    int64_t integer64() {
        return parse([](const std::string& text, size_t* used) {
            return static_cast<int64_t>(std::stoll(text, used));
        });
    }

    double real() {
        return parse([](const std::string& text, size_t* used) { return std::stod(text, used); });
    }

    [[noreturn]] void reject() const { throw std::runtime_error("unknown option " + option_); }

private:
    int         argc_;
    char**      argv_;
    int         next_;
    std::string option_;

    template <typename Parse>
    auto parse(Parse&& convert) -> decltype(convert(std::string(), nullptr)) {
        const std::string text = value();
        size_t used = 0;
        try {
            const auto result = convert(text, &used);
            if (used == text.size()) return result;
        } catch (const std::logic_error&) {
            // reported below with the option name
        }
        throw std::runtime_error("invalid number for " + option_ + ": " + text);
    }
};

inline std::string unescape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t idx = 0; idx < raw.size(); ++idx) {
        if (raw[idx] == '\\' && idx + 1 < raw.size()) {
            const char next = raw[idx + 1];
            if (next == 'n') { out.push_back('\n'); ++idx; continue; }
            if (next == 't') { out.push_back('\t'); ++idx; continue; }
            if (next == '\\') { out.push_back('\\'); ++idx; continue; }
        }
        out.push_back(raw[idx]);
    }
    return out;
}

} // namespace ngrc
