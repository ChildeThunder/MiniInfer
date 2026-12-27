#include "mini_infer/async_backend.hpp"
#include "request_queue.hpp"
#include "trt_unit.hpp"
#include <nvtx3/nvToolsExt.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <limits>
#include <system_error>
#include <thread>

namespace mini_infer {
namespace {
class File {
public:
    explicit File(int fd) : fd_(fd) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create descriptor");
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { ::close(fd_); }
    int get() const { return fd_; }
private:
    int fd_;
};

class Signal {
public:
    Signal(int epoll_fd, uint32_t tag) : fd_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
        epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.u32 = tag;
        if (epoll_ctl(epoll_fd, EPOLL_CTL_ADD, fd_.get(), &ev) < 0)
            throw std::system_error(errno, std::generic_category(), "epoll_ctl");
    }
    void wake() const noexcept {
        // EAGAIN 表示计数器已满，此时 fd 已经可读。
        while (eventfd_write(fd_.get(), 1) < 0 && errno == EINTR) {}
    }
    bool consume() const {
        eventfd_t count;
        while (eventfd_read(fd_.get(), &count) < 0) {
            if (errno == EAGAIN) return false;
            if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "eventfd_read");
        }
        return true;
    }
private:
    File fd_;
};

// CUDA 内部线程只发通知。禁止在这里调用 CUDA、等待工作完成或获取队列锁。
void CUDART_CB signal_done(void* data) noexcept {
    static_cast<Signal*>(data)->wake();
}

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
        request = std::move(next);
        char label[96];
        std::snprintf(label, sizeof label, "unit=%zu request=%llu N=%lld", index,
                      static_cast<unsigned long long>(id), static_cast<long long>(
                      request->input.shape.empty() ? 1 : request->input.shape.front()));
        range = nvtxRangeStartA(label);
    }

    void notify_on_completion() {
        // 输入已复制到 active_slot，直到 GPU 完成前该槽由执行单元独占。
        request->input = {};
        check_cuda(cudaLaunchHostFunc(unit.stream.get(), signal_done, &done), "cudaLaunchHostFunc");
    }

    void complete() {
        // 收到本流的通知后才同步收尾，检查异步错误并复制独立结果。
        auto output = unit.finish();
        nvtxRangeEnd(range);
        request->result.set_value(std::move(output));
        request.reset();
    }
};
} // namespace

struct AsyncBackend::Impl {
    File epoll_fd{epoll_create1(EPOLL_CLOEXEC)};
    Signal control{epoll_fd.get(), 0};
    detail::RequestQueue queue;
    TensorDesc input;
    std::once_flag stopped;
    std::thread dispatcher;

    Impl(const std::string& path, AsyncOptions opts) : queue(opts) {
        if (opts.units == 0 || opts.units >= std::size_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Invalid execution unit count");
        int device;
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        std::promise<void> started;
        auto ready = started.get_future();
        dispatcher = std::thread([this, path, opts, device, init = std::move(started)]() mutable {
            std::vector<std::unique_ptr<Lane>> lanes;
            bool running = false;
            try {
                check_cuda(cudaSetDevice(device), "cudaSetDevice");
                lanes.emplace_back(std::make_unique<Lane>(epoll_fd.get(), 1, path));
                for (std::size_t i = 1; i < opts.units; ++i)
                    lanes.emplace_back(std::make_unique<Lane>(epoll_fd.get(), i+1, lanes[0]->unit.model));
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

    void drive(std::vector<std::unique_ptr<Lane>>& lanes) {
        using Clock = std::chrono::steady_clock;
        using namespace std::chrono_literals;
        std::vector<epoll_event> events(lanes.size()+1);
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
                // 双单元均空闲时只尝试取一次已入队的第二份请求，不等待正在复制的输入。
                if (lanes.size() == 2 && i == 0 && !lanes[1]->request) {
                    if (auto next = queue.pop()) {
                        auto& second = *lanes[1];
                        second.attach(std::move(next), 1, ++seq);
                        detail::TrtUnit::enqueue_pair(first.unit, first.request->input,
                                                      second.unit, second.request->input);
                        first.notify_on_completion();
                        second.notify_on_completion();
                        active += 2;
                        break;
                    }
                }
                first.unit.enqueue(first.request->input);
                first.notify_on_completion();
                ++active;
            }
            if (active == 0 && queue.drained()) return;
            // 无任务时休眠。正常唤醒来自控制 fd 或某个执行单元的回调。
            int n = epoll_wait(epoll_fd.get(), events.data(), static_cast<int>(events.size()),
                               active ? 50 : -1);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::system_error(errno, std::generic_category(), "epoll_wait");
            }
            for (int i = 0; i < n; ++i) {
                auto tag = events[i].data.u32;
                if (!tag) { control.consume(); continue; }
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
        std::call_once(stopped, [this] {
            queue.close();
            control.wake();
            dispatcher.join();
        });
    }
};

AsyncBackend::AsyncBackend(const std::string& path, AsyncOptions opts)
    : impl_(std::make_unique<Impl>(path, opts)) {}
AsyncBackend::~AsyncBackend() { shutdown(); }
void AsyncBackend::shutdown() { impl_->shutdown(); }
std::future<Tensor> AsyncBackend::submit(const Tensor& input) {
    if (!impl_->input.accepts(input.shape) || tensor_numel(input.shape) != input.data.size())
        throw std::invalid_argument("Input outside profile or inconsistent data length");
    auto future = impl_->queue.push(input);
    impl_->control.wake();
    return future;
}
} // namespace mini_infer
