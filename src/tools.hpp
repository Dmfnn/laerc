#pragma once
#include "common.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace ngrc {

// Cuts to at most `limit` bytes without splitting a UTF-8 sequence.
inline std::string truncate_utf8(std::string text, size_t limit) {
    if (text.size() <= limit) return text;
    size_t cut = limit;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) --cut;
    text.resize(cut);
    return text;
}

// A capability the model can invoke. Failures are reported by throwing.
class Tool {
public:
    virtual ~Tool() = default;
    virtual const std::string& name() const = 0;
    virtual std::string run(const std::string& argument) = 0;
};

// Reads text files, confined to one directory tree.
class ReadFileTool final : public Tool {
public:
    ReadFileTool(const std::string& root, size_t max_bytes) : root_(resolve(root)), max_bytes_(max_bytes) {}

    const std::string& name() const override {
        static const std::string tool_name = "read_file";
        return tool_name;
    }

    std::string run(const std::string& argument) override {
        // Resolving first defeats "..", absolute paths and symlinks leaving the root.
        const std::string path = resolve(argument.empty() || argument[0] == '/' ? argument : root_ + "/" + argument);
        const std::string prefix = root_ == "/" ? root_ : root_ + "/";
        if (path.compare(0, prefix.size(), prefix) != 0)
            throw std::runtime_error("path is outside the allowed directory");

        struct stat info {};
        if (stat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode))
            throw std::runtime_error("not a regular file");

        std::string content = read_file_prefix(path, max_bytes_ + 1);
        return truncate_utf8(std::move(content), max_bytes_);
    }

private:
    std::string root_;
    size_t      max_bytes_;

    static std::string resolve(const std::string& path) {
        char resolved[PATH_MAX];
        if (!realpath(path.c_str(), resolved)) throw std::runtime_error("no such path: " + path);
        return resolved;
    }
};

// Runs a user supplied program with the argument as its single parameter and returns its
// standard output. No shell is involved, so model output cannot inject commands.
class CommandTool final : public Tool {
public:
    CommandTool(std::string tool_name, std::string executable, size_t max_bytes, int timeout_ms)
        : name_(std::move(tool_name)), executable_(std::move(executable)),
          max_bytes_(max_bytes), timeout_ms_(timeout_ms)
    {
        if (access(executable_.c_str(), X_OK) != 0)
            throw std::runtime_error("tool program is not executable: " + executable_);
    }

    const std::string& name() const override { return name_; }

    std::string run(const std::string& argument) override {
        int fds[2];
        if (pipe(fds) != 0) throw std::runtime_error("pipe failed");
        const pid_t child = fork();
        if (child < 0) {
            close(fds[0]);
            close(fds[1]);
            throw std::runtime_error("fork failed");
        }
        if (child == 0) {
            setpgid(0, 0); // lets a timeout stop the whole process tree
            const int null_fd = open("/dev/null", O_RDONLY);
            if (null_fd >= 0) dup2(null_fd, STDIN_FILENO);
            dup2(fds[1], STDOUT_FILENO);
            close(fds[0]);
            close(fds[1]);
            execl(executable_.c_str(), executable_.c_str(), argument.c_str(), static_cast<char*>(nullptr));
            _exit(127);
        }
        setpgid(child, child);
        close(fds[1]);

        bool finished = false;
        const std::string output = drain(fds[0], finished);
        close(fds[0]);
        if (!finished) kill(-child, SIGKILL);

        int status = 0;
        while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
        const bool cut = output.size() > max_bytes_;
        if (!finished && !cut) throw std::runtime_error("tool timed out");
        if (finished && (!WIFEXITED(status) || WEXITSTATUS(status) != 0))
            throw std::runtime_error("tool failed");
        return truncate_utf8(output, max_bytes_);
    }

private:
    std::string name_;
    std::string executable_;
    size_t      max_bytes_;
    int         timeout_ms_;

    // Reads until end of output, the size limit or the deadline; `finished` marks the first case.
    std::string drain(int fd, bool& finished) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms_);
        std::string output;
        char buffer[4096];
        while (output.size() <= max_bytes_) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now()).count();
            if (left <= 0) break;
            pollfd waiter{fd, POLLIN, 0};
            const int ready = poll(&waiter, 1, static_cast<int>(left));
            if (ready < 0 && errno == EINTR) continue;
            if (ready <= 0) break;
            const ssize_t got = read(fd, buffer, sizeof(buffer));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) { finished = (got == 0); break; }
            output.append(buffer, static_cast<size_t>(got));
        }
        return output;
    }
};

// Dispatches calls of the form "name\nargument".
class ToolRegistry {
public:
    void add(std::unique_ptr<Tool> tool) {
        const std::string tool_name = tool->name();
        if (!tools_.emplace(tool_name, std::move(tool)).second)
            throw std::runtime_error("duplicate tool: " + tool_name);
    }

    bool empty() const { return tools_.empty(); }

    std::string names() const {
        std::string joined;
        for (const auto& entry : tools_) joined += (joined.empty() ? "" : ", ") + entry.first;
        return joined;
    }

    // Errors become the result text so that the model can react to them.
    std::string execute(const std::string& call) {
        const size_t newline = call.find('\n');
        const std::string tool_name = trim(call.substr(0, newline));
        const std::string argument = newline == std::string::npos ? std::string() : trim(call.substr(newline + 1));
        const auto found = tools_.find(tool_name);
        if (found == tools_.end()) return "error: unknown tool " + tool_name;
        try {
            return found->second->run(argument);
        } catch (const std::exception& error) {
            return std::string("error: ") + error.what();
        }
    }

private:
    std::map<std::string, std::unique_ptr<Tool>> tools_;

    static std::string trim(const std::string& value) {
        const size_t begin = value.find_first_not_of(" \t\r\n");
        if (begin == std::string::npos) return {};
        return value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1);
    }
};

} // namespace ngrc
