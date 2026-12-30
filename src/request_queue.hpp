#pragma once
#include "mini_infer/async_backend.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <utility>

namespace mini_infer::detail {
// 请求拥有一份 CPU 输入副本。调用者持有 future，处理该请求的线程用这里的 promise 交付结果。
struct Request {
    Tensor input;
    std::promise<Tensor> result;
    explicit Request(const Tensor& x) : input(x) {}
};

// 多个调用线程执行 push，调度线程或工作线程取请求。两者在同一把锁下核对队列状态。
// 例：容量为 2，A 已入队，B 正复制。此时两个名额都用完了，调度线程却只能取到 A。
class RequestQueue {
public:
    explicit RequestQueue(const AsyncOptions& opts)
        : capacity_(opts.queue_capacity), timeout_(opts.admission_timeout) {
        if (capacity_ == 0 || timeout_.count() < 0)
            throw std::invalid_argument("Invalid queue capacity or admission timeout");
    }

    std::future<Tensor> push(const Tensor& input) {
        std::unique_lock<std::mutex> lock(mutex_);
        // 等到有空位或者入口关闭。被唤醒时仍要检查 closed_，关闭也会唤醒所有等待者。
        if (!space_.wait_for(lock, timeout_, [&] {
                return closed_ || pending_.size() + reserved_ < capacity_;
            })) throw QueueTimeout{};
        if (closed_) throw QueueClosed{};

        // 先占名额再解锁。这样大输入的复制不挡住调度线程取 A，也不会让其他调用者抢走 B 的名额。
        ++reserved_;
        lock.unlock();
        try {
            // Request 构造函数中的 input(x) 在 CPU 上复制 Tensor。这里还没有选择 CUDA 流，也没有 H2D。
            auto request = std::make_unique<Request>(input);
            auto future = request->result.get_future();
            lock.lock();
            if (closed_) throw QueueClosed{};
            // 拿回锁并确认入口仍开放，才把所有权转入队列。下一次 pop 现在有机会取到这份请求。
            pending_.push_back(std::move(request));
            --reserved_;
            lock.unlock();
            available_.notify_one();
            return future;
        } catch (...) {
            // 复制或入队可能失败。无论异常发生时是否持锁，都要在锁内归还预留名额。
            if (!lock.owns_lock()) lock.lock();
            --reserved_;
            lock.unlock();
            space_.notify_one();
            throw;
        }
    }

    // 原版调度线程只尝试一次。多线程模式在队列为空时休眠，避免忙轮询。
    std::unique_ptr<Request> pop() { return take(false); }
    std::unique_ptr<Request> wait_pop() { return take(true); }

private:
    std::unique_ptr<Request> take(bool wait) {
        std::unique_lock<std::mutex> lock(mutex_);
        // 唤醒后重新检查条件。关闭时继续取已入队的工作，直到队列排空。
        if (wait) available_.wait(lock, [&] { return closed_ || !pending_.empty(); });
        // pop 不等仍在复制的 B。wait_pop 返回空指针则表示可以退出。
        if (pending_.empty()) return {};
        auto request = std::move(pending_.front());
        // 取走后就腾出一个排队名额。请求本身由取出它的线程继续持有，推理此时甚至还没提交。
        pending_.pop_front();
        lock.unlock();
        space_.notify_one();
        return request;
    }

public:
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        space_.notify_all();
        available_.notify_all();
    }

    // 执行失败时停止接收并拒绝尚未取走的工作。已取走的请求由各自的工作线程收尾。
    void abort(std::exception_ptr error) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
            for (auto& request : pending_) request->result.set_exception(error);
            pending_.clear();
        }
        space_.notify_all();
        available_.notify_all();
    }
    bool drained() {
        std::lock_guard<std::mutex> lock(mutex_);
        // 入口关闭后，在锁外复制的请求即使完成也会在 push 中被拒绝，不会再进入 pending_。
        return closed_ && pending_.empty();
    }

private:
    const std::size_t capacity_;
    const std::chrono::milliseconds timeout_;
    std::mutex mutex_;
    std::condition_variable available_;
    std::condition_variable space_;
    std::deque<std::unique_ptr<Request>> pending_;
    std::size_t reserved_ = 0;  // 已占名额但尚未入队的数量。这里没有可供 pop 取走的请求对象。
    bool closed_ = false;
};
} // namespace mini_infer::detail
