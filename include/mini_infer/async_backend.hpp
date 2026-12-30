#pragma once
#include "mini_infer/tensor.hpp"
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>

namespace mini_infer {
// 只改变从队列取出请求、向 GPU 提交和收尾的方式，外部 submit / future 接口不变。
enum class SubmissionMode {
    EventLoop,   // 原版：一个调度线程管理全部流，双请求就绪时可成对提交。
    Direct,      // 方案 A：每个工作线程直接从公共队列取请求。
    Dispatched,  // 方案 B：调度线程派发，各工作线程自行同步和交付。
    DirectPlus,  // A+：工作线程直接取队，独立回收线程监听 GPU 完成。
    DispatchedPlus  // B+：调度线程统一监听新请求和完成事件。
};

struct AsyncOptions {
    // 每个执行单元一次处理一份请求，独占一个执行上下文、一条流和自己的缓冲池。
    std::size_t units = 2;
    // 容量包含已排队的请求和正在复制输入的名额。调度线程已取走的请求另计。
    std::size_t queue_capacity = 2;
    // 这 5 ms 只限制等名额的时间，调度线程不会拿它来等待第二份请求。
    std::chrono::milliseconds admission_timeout{5};
    SubmissionMode mode = SubmissionMode::Dispatched;  // 第 34 课选定 B，A+ / B+ 暂作对照
};

struct QueueTimeout : std::runtime_error {
    QueueTimeout() : std::runtime_error("MiniInfer admission timeout") {}
};
struct QueueClosed : std::runtime_error {
    QueueClosed() : std::runtime_error("MiniInfer queue closed") {}
};

// Linux / WSL 下允许多个调用线程同时提交，每个执行上下文始终只由一个线程使用。
class AsyncBackend {
public:
    explicit AsyncBackend(const std::string& path, AsyncOptions options = {});
    ~AsyncBackend();
    AsyncBackend(const AsyncBackend&) = delete;
    AsyncBackend& operator=(const AsyncBackend&) = delete;

    // 调用线程先拿名额，再把输入复制到请求里。非法输入、队列关闭或等名额超时会当场抛出异常。
    // 成功返回代表已入队。调用者用 future.get() 等待独立的 CPU 结果，或收到异步执行异常。
    std::future<Tensor> submit(const Tensor& input);
    // 拒绝新请求，唤醒等待名额的线程，等待已接收的工作结束。可重复调用。
    // 析构前，调用方应确保其他线程已经结束对这个对象的访问。
    void shutdown();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace mini_infer
