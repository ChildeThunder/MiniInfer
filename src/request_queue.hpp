#pragma once
#include "mini_infer/async_backend.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>

namespace mini_infer::detail {
struct Request {
    Tensor input;
    std::promise<Tensor> result;
    explicit Request(const Tensor& x) : input(x) {}
};

// Producers may block for admission only. The single consumer never waits on this lock for GPU work.
class RequestQueue {
public:
    explicit RequestQueue(const AsyncOptions& opts)
        : capacity_(opts.queue_capacity), timeout_(opts.admission_timeout) {
        if (capacity_ == 0 || timeout_.count() < 0)
            throw std::invalid_argument("Invalid queue capacity or admission timeout");
    }

    std::future<Tensor> push(const Tensor& input) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!space_.wait_for(lock, timeout_, [&] {
                return closed_ || pending_.size() + reserved_ < capacity_;
            })) throw QueueTimeout{};
        if (closed_) throw QueueClosed{};

        // 占位后在锁外复制，排队等待的提交者不产生新的大 Tensor。
        ++reserved_;
        lock.unlock();
        try {
            auto request = std::make_unique<Request>(input);
            auto future = request->result.get_future();
            lock.lock();
            if (closed_) throw QueueClosed{};
            pending_.push_back(std::move(request));
            --reserved_;
            return future;
        } catch (...) {
            if (!lock.owns_lock()) lock.lock();
            --reserved_;
            lock.unlock();
            space_.notify_one();
            throw;
        }
    }

    std::unique_ptr<Request> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (pending_.empty()) return {};
        auto request = std::move(pending_.front());
        pending_.pop_front();
        lock.unlock();
        space_.notify_one();
        return request;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        space_.notify_all();
    }
    bool drained() {
        std::lock_guard<std::mutex> lock(mutex_);
        return closed_ && pending_.empty();
    }

private:
    const std::size_t capacity_;
    const std::chrono::milliseconds timeout_;
    std::mutex mutex_;
    std::condition_variable space_;
    std::deque<std::unique_ptr<Request>> pending_;
    std::size_t reserved_ = 0;
    bool closed_ = false;
};
} // namespace mini_infer::detail
