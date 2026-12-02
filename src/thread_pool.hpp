#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ngrc {

class ThreadPool {
public:
    explicit ThreadPool(int requested_threads = 0) {
        if (requested_threads <= 0) {
            unsigned hw = std::thread::hardware_concurrency();
            requested_threads = hw > 0 ? static_cast<int>(hw) : 1;
        }
        num_threads_ = std::max(1, requested_threads);
        int worker_count = num_threads_ - 1;
        workers_.reserve(static_cast<size_t>(worker_count));
        for (int idx = 0; idx < worker_count; ++idx) {
            workers_.emplace_back([this, tid = idx + 1]() { worker_loop(tid); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int num_threads() const { return num_threads_; }

    template <typename Fn>
    void parallel_chunks(int64_t begin, int64_t end, Fn&& fn, int64_t min_grain = 1) {
        int64_t total = end - begin;
        if (total <= 0) return;

        int active = num_threads_;
        if (min_grain > 1) {
            int64_t max_parts = (total + min_grain - 1) / min_grain;
            if (max_parts < active) active = static_cast<int>(max_parts);
        }
        if (total < active) active = static_cast<int>(total);

        if (active <= 1 || in_pool_execution()) {
            fn(0, begin, end);
            return;
        }

        std::exception_ptr first_exc = nullptr;
        std::mutex exc_mtx;

        auto run_part = [&](int tid) {
            int64_t base = total / active;
            int64_t rem  = total % active;
            int64_t chunk_begin = begin + tid * base + std::min<int64_t>(tid, rem);
            int64_t chunk_end   = chunk_begin + base + (tid < rem ? 1 : 0);
            if (chunk_begin >= chunk_end) return;
            try {
                fn(tid, chunk_begin, chunk_end);
            } catch (...) {
                std::lock_guard<std::mutex> lk(exc_mtx);
                if (!first_exc) first_exc = std::current_exception();
            }
        };

        std::unique_lock<std::mutex> call_lk(call_mtx_);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            active_workers_ = active - 1;
            remaining_      = active - 1;
            task_ctx_       = &run_part;
            task_invoke_    = [](void* ctx, int tid) {
                (*static_cast<decltype(run_part)*>(ctx))(tid);
            };
            ++generation_;
        }
        cv_start_.notify_all();

        in_pool_execution() = true;
        run_part(0);
        in_pool_execution() = false;

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return remaining_ == 0; });
            task_ctx_    = nullptr;
            task_invoke_ = nullptr;
        }
        call_lk.unlock();

        if (first_exc) std::rethrow_exception(first_exc);
    }

    template <typename Fn>
    void parallel_for(int64_t begin, int64_t end, Fn&& fn, int64_t min_grain = 1) {
        parallel_chunks(begin, end, [&](int, int64_t chunk_begin, int64_t chunk_end) {
            for (int64_t idx = chunk_begin; idx < chunk_end; ++idx) fn(idx);
        }, min_grain);
    }

private:
    static bool& in_pool_execution() {
        thread_local bool flag = false;
        return flag;
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            void* ctx = nullptr;
            void (*invoke)(void*, int) = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
                if (tid <= active_workers_) {
                    ctx    = task_ctx_;
                    invoke = task_invoke_;
                }
            }
            if (invoke) {
                in_pool_execution() = true;
                invoke(ctx, tid);
                in_pool_execution() = false;

                std::lock_guard<std::mutex> lk(mtx_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;

    uint64_t generation_ = 0;
    int active_workers_  = 0;
    int remaining_       = 0;
    bool stop_           = false;

    void* task_ctx_ = nullptr;
    void (*task_invoke_)(void*, int) = nullptr;
};

} // namespace ngrc
