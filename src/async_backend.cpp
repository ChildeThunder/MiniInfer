#include "mini_infer/async_backend.hpp"
#include "request_queue.hpp"
#include "trt_unit.hpp"
#include "worker_group.hpp"
#include <optional>
#include <nvtx3/nvToolsExt.h>
#include "epoll_signal.hpp"
#include <cerrno>
#include <cstdio>
#include <limits>
#include <system_error>
#include <thread>

namespace mini_infer {
namespace {
using detail::File;
using detail::Signal;
using detail::signal_done;

// 一个执行单元把 CUDA 资源、当前请求和完成通知放在一起。request 为空时才能接下一份请求。
struct Lane {
    // 析构顺序保证 unit 先同步并销毁，再关闭回调使用的 fd。
    Signal done;
    detail::TrtUnit unit;
    std::unique_ptr<detail::Request> request;
    nvtxRangeId_t range{};

    Lane(int fd, uint32_t tag, const std::string& path)
        : done(fd, tag), unit(path, HostMemory::Pinned) {}
    Lane(int fd, uint32_t tag, const std::shared_ptr<detail::TrtModel>& shared)
        : done(fd, tag), unit(shared) {}

    void attach(std::unique_ptr<detail::Request> next, std::size_t index, uint64_t id) {
        // 从队列接手请求。下面的 NVTX 区间用于在 Nsight Systems 中按单元、请求编号和批量找到它。
        request = std::move(next);
        char label[96];
        std::snprintf(label, sizeof label, "unit=%zu request=%llu N=%lld", index,
                      static_cast<unsigned long long>(id), static_cast<long long>(
                      request->input.shape.empty() ? 1 : request->input.shape.front()));
        range = nvtxRangeStartA(label);
    }

    void notify_on_completion() {
        // 锁页槽已保存本次输入，可以释放请求里的普通 CPU 副本。GPU 仍可能正在读槽内数据。
        // 回调排在同一条流的 D2H 之后。注册成功就能继续提交其他请求，回调稍后才会触发。
        request->input = {};
        check_cuda(cudaLaunchHostFunc(unit.stream.get(), signal_done, &done), "cudaLaunchHostFunc");
    }

    void complete() {
        // 收到通知或查询到流已完成后，由调度线程检查异步错误并复制独立的 CPU 结果。
        auto output = unit.finish();
        nvtxRangeEnd(range);
        // 结果移到共享状态后，调用者就能从 future.get() 取回它。清空 request 后这个单元可以再用。
        request->result.set_value(std::move(output));
        request.reset();
    }
};
} // namespace

struct AsyncBackend::Impl {
    std::optional<File> epoll_fd;
    std::optional<Signal> control;
    detail::RequestQueue queue;
    TensorDesc input;
    std::once_flag stopped;
    std::thread dispatcher;
    std::unique_ptr<detail::WorkerGroup> workers;

    Impl(const std::string& path, AsyncOptions opts) : queue(opts) {
        if (opts.units == 0 || opts.units >= std::size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Invalid execution unit count");
        int device;
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        if (opts.mode != SubmissionMode::EventLoop) {
            if (opts.mode != SubmissionMode::Direct && opts.mode != SubmissionMode::Dispatched &&
                opts.mode != SubmissionMode::DirectPlus && opts.mode != SubmissionMode::DispatchedPlus)
                throw std::invalid_argument("Invalid submission mode");
            workers = std::make_unique<detail::WorkerGroup>(queue, path, device, opts, input);
            return;
        }
        epoll_fd.emplace(epoll_create1(EPOLL_CLOEXEC));
        control.emplace(epoll_fd->get(), 0);
        // 这对 promise / future 只报告初始化结果。构造函数要等调度线程建好所有执行单元才能返回。
        std::promise<void> started;
        auto ready = started.get_future();
        dispatcher = std::thread([this, path, opts, device, init = std::move(started)]() mutable {
            std::vector<std::unique_ptr<Lane>> lanes;
            bool running = false;
            try {
                check_cuda(cudaSetDevice(device), "cudaSetDevice");
                // 第一个单元从文件加载引擎。后续单元共享模型，各自创建执行上下文和流。
                lanes.emplace_back(std::make_unique<Lane>(epoll_fd->get(), 1, path));
                for (std::size_t i = 1; i < opts.units; ++i)
                    lanes.emplace_back(std::make_unique<Lane>(epoll_fd->get(), i+1, lanes[0]->unit.model));
                input = lanes[0]->unit.in;
                init.set_value();
                running = true;
                drive(lanes);
            } catch (...) {
                // GPU 错误可能影响其他流。停止接收，所有未完成的 future 都收到异常。
                auto error = std::current_exception();
                queue.close();
                if (!running) init.set_exception(error);
                for (auto& lane : lanes) {
                    if (lane->request) {
                        nvtxRangeEnd(lane->range);
                        lane->request->result.set_exception(error);
                    }
                }
                while (auto pending = queue.pop()) pending->result.set_exception(error);
            }
        });
        try { ready.get(); }
        catch (...) { dispatcher.join(); throw; }
    }

    // 从 submit 读到这里时，先看两个 queue.pop()。第一个取 A，第二个决定能否把 B 一起提交。
    // 这里的顺序描述 CPU 向各条流发命令的先后。GPU 具体什么时候执行，还取决于依赖和资源。
    void drive(std::vector<std::unique_ptr<Lane>>& lanes) {
        using Clock = std::chrono::steady_clock;
        using namespace std::chrono_literals;
        std::vector<epoll_event> events(lanes.size()+1);
        // 已提交且尚未收尾的请求数。即使 GPU 已完成，也要等调度线程交付结果才减一。
        std::size_t active = 0;
        uint64_t seq = 0;
        auto next_check = Clock::now() + 50ms;
        for (;;) {
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                if (lanes[i]->request) continue;
                auto request = queue.pop();
                if (!request) break;
                auto& first = *lanes[i];
                first.attach(std::move(request), i, ++seq);
                // A 刚占用单元 0。如果只有两个单元且单元 1 也空闲，尝试再取一次。
                // 只要 B 在这次 pop 前已入队，就能走成对路径。仅有 reserved_ 名额还不够。
                if (lanes.size() == 2 && i == 0 && !lanes[1]->request) {
                    if (auto next = queue.pop()) {
                        auto& second = *lanes[1];
                        second.attach(std::move(next), 1, ++seq);
                        // 两份输入都已就绪。按顺序 3 先传两份输入、再提交两次推理、最后传回两份输出。
                        detail::TrtUnit::enqueue_pair(first.unit, first.request->input,
                                                      second.unit, second.request->input);
                        first.notify_on_completion();
                        second.notify_on_completion();
                        active += 2;
                        break;
                    }
                }
                // 取不到第二份请求或不满足配对条件时，先把 A 的 H2D、推理、D2H 都提交到它的流。
                // 即使 B 这时入队，也不会插入 A 已选定的提交路径。提交完 A 后就能去看下一个空闲单元。
                first.unit.enqueue(first.request->input);
                first.notify_on_completion();
                ++active;
            }
            if (active == 0 && queue.drained()) return;
            // 这一轮可提交的工作已安排完。B 稍后入队会触发 control.wake()，无需等 A 完成。
            // 有在途请求时最多等 50 ms 再检查流状态。没有在途请求时用 -1 等待新请求或关闭信号。
            int n = epoll_wait(epoll_fd->get(), events.data(), static_cast<int>(events.size()),
                               active ? 50 : -1);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::system_error(errno, std::generic_category(), "epoll_wait");
            }
            for (int i = 0; i < n; ++i) {
                auto tag = events[i].data.u32;
                if (!tag) { control->consume(); continue; }
                auto& lane = *lanes.at(tag-1);
                if (lane.done.consume() && lane.request) {
                    lane.complete();
                    --active;
                }
            }
            // CUDA 上下文报错时可能跳过回调。仅在有未完成任务时做低频检查。
            if (active && Clock::now() >= next_check) {
                next_check = Clock::now() + 50ms;
                for (auto& lane : lanes) {
                    if (!lane->request) continue;
                    auto status = cudaStreamQuery(lane->unit.stream.get());
                    if (status == cudaErrorNotReady) continue;
                    check_cuda(status, "cudaStreamQuery");
                    lane->done.consume();
                    lane->complete();
                    --active;
                }
            }
        }
    }

    void shutdown() {
        // 多次调用也只关闭一次。唤醒可能正在 epoll_wait 里休眠的调度线程，等它排空请求再退出。
        std::call_once(stopped, [this] {
            if (workers) {
                workers->join();
                return;
            }
            queue.close();
            control->wake();
            dispatcher.join();
        });
    }
};

AsyncBackend::AsyncBackend(const std::string& path, AsyncOptions opts)
    : impl_(std::make_unique<Impl>(path, opts)) {}
AsyncBackend::~AsyncBackend() { shutdown(); }
void AsyncBackend::shutdown() { impl_->shutdown(); }
// 异步推理入口。调用线程负责校验、申请名额、复制输入和入队。原版由 drive 提交 GPU 工作，另外两种模式由 WorkerGroup::run 提交。
std::future<Tensor> AsyncBackend::submit(const Tensor& input) {
    if (!impl_->input.accepts(input.shape) || tensor_numel(input.shape) != input.data.size())
        throw std::invalid_argument("Input outside profile or inconsistent data length");
    auto future = impl_->queue.push(input);
    // B+ 和原版都在 epoll 等新请求。只有成功入队才唤醒，避免把预留名额当作请求。
    if (impl_->control) impl_->control->wake();
    else impl_->workers->notify_input();
    return future;
}
} // namespace mini_infer
