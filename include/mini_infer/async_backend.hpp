#pragma once
#include "mini_infer/tensor.hpp"
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>

namespace mini_infer {
struct AsyncOptions {
    std::size_t units = 2;
    std::size_t queue_capacity = 2;  // waiting + reserved for input copies, excluding running jobs
    std::chrono::milliseconds admission_timeout{5};
};

struct QueueTimeout : std::runtime_error {
    QueueTimeout() : std::runtime_error("MiniInfer admission timeout") {}
};
struct QueueClosed : std::runtime_error {
    QueueClosed() : std::runtime_error("MiniInfer queue closed") {}
};

// Linux / WSL. A single dispatcher owns all TRT contexts. Producers may submit concurrently.
class AsyncBackend {
public:
    explicit AsyncBackend(const std::string& path, AsyncOptions options = {});
    ~AsyncBackend();
    AsyncBackend(const AsyncBackend&) = delete;
    AsyncBackend& operator=(const AsyncBackend&) = delete;

    // Only copy input after securing queue space. Rejected calls throw synchronously.
    // Successful calls return a future containing an independent CPU result or an exception.
    std::future<Tensor> submit(const Tensor& input);
    // Reject new arrivals, wake blocked producers and drain accepted work. Idempotent.
    // As usual, callers must stop accessing the object before its lifetime ends.
    void shutdown();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace mini_infer
