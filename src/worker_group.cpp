#include "worker_group.hpp"
#include <nvtx3/nvToolsExt.h>
#include <cstdio>

namespace mini_infer::detail {

WorkerGroup::WorkerGroup(RequestQueue& queue, const std::string& path, int device,
                         const AsyncOptions& options, TensorDesc& input)
    : queue_(queue), direct_(options.mode == SubmissionMode::Direct ||
                            options.mode == SubmissionMode::DirectPlus),
      device_(device),
      events_(options.mode == SubmissionMode::DirectPlus || options.mode == SubmissionMode::DispatchedPlus
                  ? std::make_unique<Events>(options.units) : nullptr),
      boxes_(direct_ && !events_ ? 0 : options.units) {
    // 生命周期统一管理：在调用线程按顺序创建上下文，再交给各自的工作线程独占执行。
    units_.reserve(options.units);
    units_.push_back(std::make_unique<TrtUnit>(path, HostMemory::Pinned));
    input = units_.front()->in;
    for (std::size_t i = 1; i < options.units; ++i)
        units_.push_back(std::make_unique<TrtUnit>(units_.front()->model));

    try {
        workers_.reserve(options.units);
        for (std::size_t i = 0; i < options.units; ++i) {
            std::promise<void> started;
            auto ready = started.get_future();
            workers_.emplace_back([this, i, init = std::move(started)]() mutable {
                try {
                    // CUDA 当前设备属于主机线程，不能假定新线程沿用调用者的选择。
                    check_cuda(cudaSetDevice(device_), "cudaSetDevice");
                } catch (...) {
                    init.set_exception(std::current_exception());
                    return;
                }
                init.set_value();
                try { run(i, *units_[i]); }
                catch (...) { fail(std::current_exception()); }
            });
            ready.get();
        }
        if (events_) {
            std::promise<void> started;
            auto ready = started.get_future();
            dispatcher_ = std::thread([this, init = std::move(started)]() mutable {
                try { check_cuda(cudaSetDevice(device_), "cudaSetDevice for completion"); }
                catch (...) { stop_dispatch(); init.set_exception(std::current_exception()); return; }
                init.set_value();
                try { react(); }
                catch (...) { cancel(std::current_exception()); }
            });
            ready.get();
        } else if (!direct_) dispatcher_ = std::thread(&WorkerGroup::dispatch, this);
    } catch (...) {
        // 若线程创建或模型加载失败，唤醒并回收先前已经启动的线程。
        join();
        throw;
    }
}

WorkerGroup::~WorkerGroup() { join(); }

void WorkerGroup::join() {
    if (units_.empty()) return;
    queue_.close();
    // A+ 先等工作线程排空队列并交付结果，再通知回收线程退出。
    // B+ 由中央线程继续分发并回收，全部完成后它会唤醒等待派发的工作线程。
    if (events_ && direct_) {
        for (auto& worker : workers_)
            if (worker.joinable()) worker.join();
        std::lock_guard<std::mutex> lock(mutex_);
        events_->retiring = true;
    }
    if (events_) events_->control.wake();
    if (dispatcher_.joinable()) dispatcher_.join();
    else if (!direct_) stop_dispatch();  // 初始化失败，分发线程尚未启动。
    for (auto& worker : workers_)
        if (worker.joinable()) worker.join();

    // 不让两个线程同时释放同一台设备上共享引擎的上下文。先释放从属单元，最后释放引擎。
    // shutdown 可能由另一调用线程发起，临时选择原设备，结束后恢复调用线程的选择。
    int previous = device_;
    cleanup_cuda(cudaGetDevice(&previous), "query device for shutdown");
    if (previous != device_) cleanup_cuda(cudaSetDevice(device_), "select device for shutdown");
    while (!units_.empty()) units_.pop_back();
    if (previous != device_) cleanup_cuda(cudaSetDevice(previous), "restore device after shutdown");
}

void WorkerGroup::stop_dispatch() {
    std::lock_guard<std::mutex> lock(mutex_);
    done_ = true;
    for (auto& box : boxes_) box.ready.notify_one();
}

void WorkerGroup::fail(std::exception_ptr error) {
    // 不接收新工作。已在另一条流上执行的请求由所属线程收尾，未分发的请求收到异常。
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_) error_ = error;
    }
    queue_.abort(error);
    idle_.notify_one();
    if (events_) events_->control.wake();
}

// 方案 B 的调度线程只管分配，不执行任何 CUDA 调用。
void WorkerGroup::dispatch() {
    try {
        for (;;) {
            std::size_t i = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                idle_.wait(lock, [&] {
                    if (error_) return true;
                    for (i = 0; i < boxes_.size(); ++i)
                        if (!boxes_[i].busy) return true;
                    return false;
                });
                if (error_) break;
            }

            // 只有本线程能把空闲单元标成忙碌，因此可以先释放分发锁再等请求。
            // 先确认有空位再取队列，避免调度器额外攥住一个无法执行的请求。
            auto job = queue_.wait_pop();
            if (!job) break;
            auto& box = boxes_[i];
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (error_) {
                    job->result.set_exception(error_);
                    break;
                }
                box.busy = true;
                box.job = std::move(job);
            }
            box.ready.notify_one();
        }
    } catch (...) {
        fail(std::current_exception());
    }
    stop_dispatch();
}

WorkerGroup::Job WorkerGroup::receive(std::size_t index) {
    // 方案 A 直接竞争公共队列。取到请求后，队列锁已经释放。
    if (direct_) return queue_.wait_pop();

    // 方案 B 只接收派给自己的请求。正常关闭时最后一份已派出的工作仍需完成。
    auto& box = boxes_[index];
    std::unique_lock<std::mutex> lock(mutex_);
    box.ready.wait(lock, [&] { return box.job || done_; });
    return std::move(box.job);
}

void WorkerGroup::run(std::size_t index, TrtUnit& unit) {
    while (auto job = receive(index)) {
        char label[64];
        std::snprintf(label, sizeof label, "worker=%zu N=%lld", index,
                      static_cast<long long>(job->input.shape.empty() ? 1 : job->input.shape.front()));
        nvtxRangePushA(label);
        try {
            // 两条线程各自连续提交 H2D、推理、D2H，没有跨线程的阶段屏障。
            unit.enqueue(job->input);
            job->input = {};  // 数据已复制到本单元的锁页槽，可释放请求中的 CPU 副本。
            if (events_) {
                handoff(index, job);
                nvtxRangePop();
                continue;
            }
            auto output = unit.finish();  // 仅等待自己的流。另一线程此时仍能提交工作。
            job->result.set_value(std::move(output));
        } catch (...) {
            auto error = std::current_exception();
            fail(error);
            if (job) job->result.set_exception(error);
            nvtxRangePop();
            return;
        }
        nvtxRangePop();
        if (!direct_) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                boxes_[index].busy = false;
            }
            idle_.notify_one();
        }
    }
}
} // namespace mini_infer::detail
