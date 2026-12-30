#include "worker_group.hpp"
#include <algorithm>
#include <chrono>

namespace mini_infer::detail {

WorkerGroup::Events::Events(std::size_t count) {
    for (std::size_t i = 0; i < count; ++i)
        done.push_back(std::make_unique<Signal>(epoll.get(), static_cast<uint32_t>(i+1)));
}

void WorkerGroup::notify_input() noexcept {
    // A+ 的空闲工作线程已由队列的条件变量唤醒。B+ 需要通知中央线程检查新请求。
    if (events_ && !direct_) events_->control.wake();
}

void WorkerGroup::handoff(std::size_t i, Job& job) {
    // 在 D2H 后排入一个很短的主机函数。它只写 eventfd，不做 CUDA 调用，也不获取队列锁。
    auto& signal = *events_->done[i];
    check_cuda(cudaLaunchHostFunc(units_[i]->stream.get(), signal_done, &signal),
               "cudaLaunchHostFunc");

    std::unique_lock<std::mutex> lock(mutex_);
    if (error_) std::rethrow_exception(error_);
    auto& box = boxes_[i];
    // A+ 从完全空闲转为有在途请求时，提醒回收线程启用超时兜底。
    // B+ 在派发时已经标记 busy，无需额外发送这个通知。
    const bool first = direct_ && std::none_of(boxes_.begin(), boxes_.end(),
                                              [](const auto& b) { return b.busy; });
    box.busy = true;
    box.pending = std::move(job);
    if (box.early) {
        // 回调可能在 cudaLaunchHostFunc 返回前就已通知。重新唤醒，避免丢掉这次交付。
        box.early = false;
        signal.wake();
    }
    if (first) events_->control.wake();

    // A+ 必须等上一个输出交付才能取下一份，不能额外占一个排队名额。
    // B+ 直接回到 receive 等派发，中央线程只会向空闲单元派发。
    if (direct_) box.ready.wait(lock, [&] { return !box.busy || done_; });
}

// 仅 B+ 执行。没有空闲单元或没有请求时，立即回到同一个事件循环。
// 若在这里 wait_pop 或等待 idle_，完成通知即使到达也没有线程来处理。
void WorkerGroup::schedule() {
    for (auto& box : boxes_) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_) std::rethrow_exception(error_);
        if (box.busy) continue;
        auto job = queue_.pop();
        if (!job) break;
        box.busy = true;
        box.job = std::move(job);
        box.ready.notify_one();
    }
}

// 只有事件线程调用。pending 的存在表示工作线程已经放弃对该单元的访问权。
void WorkerGroup::complete(std::size_t i, bool fallback) {
    auto& box = boxes_[i];
    auto& signal = *events_->done[i];
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!fallback && !signal.consume()) return;
        if (!box.pending) {
            if (!fallback) box.early = true;
            return;
        }
    }
    auto& unit = *units_[i];
    if (fallback) {
        // 上下文出错或通知丢失时，回调可能未执行。不在仍忙的流上阻塞其他请求。
        auto status = cudaStreamQuery(unit.stream.get());
        if (status == cudaErrorNotReady) return;
        check_cuda(status, "cudaStreamQuery");
    }
    // finish 检查异步错误，取出独立 CPU 结果。此时正常路径的 D2H 已结束。
    auto result = unit.finish();
    if (fallback) signal.consume();  // 查询与回调同时发生时，清掉旧通知再允许下一次提交。
    box.pending->result.set_value(std::move(result));
    {
        std::lock_guard<std::mutex> lock(mutex_);
        box.pending.reset();
        box.busy = false;
    }
    if (direct_) box.ready.notify_one();
}

void WorkerGroup::react() {
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    std::vector<epoll_event> ready(boxes_.size()+1);
    auto check_at = Clock::now()+50ms;
    for (;;) {
        if (!direct_) schedule();
        bool active;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (error_) std::rethrow_exception(error_);
            if (events_->retiring) break;
            active = std::any_of(boxes_.begin(), boxes_.end(), [](const auto& b) { return b.busy; });
        }
        if (!direct_ && !active && queue_.drained()) break;

        // 空闲时无限期休眠。有在途请求时才定期检查流，正常回调不需要等到超时。
        if (!active) check_at = Clock::now()+50ms;
        if (active && Clock::now() >= check_at) {
            for (std::size_t i = 0; i < boxes_.size(); ++i) complete(i, true);
            check_at = Clock::now()+50ms;
            continue; // 回收可能腾出了单元，先尝试处理已在队列里的工作。
        }
        int ms = active ? std::max(1, static_cast<int>(
            std::chrono::ceil<std::chrono::milliseconds>(check_at-Clock::now()).count())) : -1;
        int n = epoll_wait(events_->epoll.get(), ready.data(), static_cast<int>(ready.size()), ms);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), "epoll_wait");
        }
        for (int k = 0; k < n; ++k) {
            auto tag = ready[k].data.u32;
            if (!tag) events_->control.consume();
            else complete(tag-1, false);
        }
    }
    stop_dispatch();
}

void WorkerGroup::cancel(std::exception_ptr error) {
    // 一个流的错误可能影响整个上下文。队列、邮箱和等待回收的请求都要结束其 future。
    // 正在 enqueue 的请求仍由工作线程持有，handoff 会在移交前检查 error_。
    fail(error);
    std::lock_guard<std::mutex> lock(mutex_);
    done_ = true;
    for (auto& box : boxes_) {
        for (auto* job : {&box.job, &box.pending}) {
            if (*job) {
                (*job)->result.set_exception(error);
                job->reset();
            }
        }
        box.ready.notify_one();
    }
}
} // namespace mini_infer::detail
