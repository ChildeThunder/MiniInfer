#pragma once
#include "request_queue.hpp"
#include "trt_unit.hpp"
#include "epoll_signal.hpp"
#include <thread>

namespace mini_infer::detail {

// 工作线程独占提交权。A/B 由同一线程同步收尾，A+/B+ 把已提交的单元交给事件线程收尾。
// 每个单元同时至多执行一份请求。在结果交付前，任何线程都不能用它提交下一份。
class WorkerGroup {
public:
    WorkerGroup(RequestQueue& queue, const std::string& path, int device,
                const AsyncOptions& options, TensorDesc& input);
    ~WorkerGroup();
    void join();
    void notify_input() noexcept;

private:
    using Job = std::unique_ptr<Request>;
    // 方案 B 的交接位置。调度线程只能给空闲线程派活，不能在它身后再排一队。
    struct Mailbox {
        std::condition_variable ready;
        Job job;      // B/B+ 已派发、尚未被工作线程取走
        Job pending;  // A+/B+ 已提交、尚未被事件线程回收
        bool early = false;  // GPU 回调比工作线程发布 pending 更快
        bool busy = false;  // 从派发开始到结果交付结束一直为 true，包括工作线程取走 job 之后
    };

    struct Events {
        File epoll{epoll_create1(EPOLL_CLOEXEC)};
        Signal control{epoll.get(), 0};
        std::vector<std::unique_ptr<Signal>> done;
        bool retiring = false;
        explicit Events(std::size_t count);
    };
    void handoff(std::size_t i, Job& job);
    void react();
    void schedule();
    void complete(std::size_t i, bool fallback);
    void cancel(std::exception_ptr error);
    void run(std::size_t index, TrtUnit& unit);
    void dispatch();
    Job receive(std::size_t index);
    void fail(std::exception_ptr error);
    void stop_dispatch();

    RequestQueue& queue_;
    const bool direct_;
    const int device_;
    // 声明在 units_ 前，确保释放最后一个流之前，回调引用的 eventfd 仍然存在。
    std::unique_ptr<Events> events_;
    // 线程组统一持有资源，运行中每个线程只借用自己的单元。所有线程退出后，再依次析构。
    std::vector<std::unique_ptr<TrtUnit>> units_;
    std::vector<std::thread> workers_;
    std::thread dispatcher_;

    // 保护请求交接与状态变化。CUDA 调用、等待事件、输入输出复制均在锁外执行。
    std::mutex mutex_;
    std::condition_variable idle_;
    std::vector<Mailbox> boxes_;
    bool done_ = false;
    std::exception_ptr error_;
};
} // namespace mini_infer::detail
