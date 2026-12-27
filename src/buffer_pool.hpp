#pragma once
#include "mini_infer/cuda_utils.hpp"
#include "mini_infer/trt_backend.hpp"
#include <memory>
#include <vector>

namespace mini_infer::detail {

// 两种模式使用同一条推理路径，普通内存用于对照实验。
class HostBuffer {
public:
    HostBuffer(std::size_t bytes, HostMemory type) {
        if (type == HostMemory::Pinned)
            check_cuda(cudaMallocHost(&pinned_, bytes), "cudaMallocHost");
        else
            pageable_.resize(bytes / sizeof(float)); // 仅接收 tensor_bytes 算出的 FP32 字节数
    }
    ~HostBuffer() noexcept {
        if (pinned_) cleanup_cuda(cudaFreeHost(pinned_), "cudaFreeHost");
    }
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    float* data() noexcept { return pinned_ ? static_cast<float*>(pinned_) : pageable_.data(); }
private:
    void* pinned_ = nullptr;
    std::vector<float> pageable_;
};

struct BufferSlot {
    HostBuffer host_input, host_output;
    DeviceBuffer device_input, device_output;

    BufferSlot(std::size_t in, std::size_t out, HostMemory type)
        : host_input(in, type), host_output(out, type), device_input(in), device_output(out) {}
    bool fits(std::size_t in, std::size_t out) const noexcept {
        return device_input.bytes() >= in && device_output.bytes() >= out;
    }
};

class BufferPool {
public:
    explicit BufferPool(HostMemory memory) : memory_(memory) {}
    struct Checkout {
        std::shared_ptr<BufferSlot> slot;
        bool needs_binding;
    };

    // 仅限同步单线程。池持有一份引用，其余引用来自正在执行的调用或结果视图。
    // GPU 完成由后端的流同步保证。引用计数不能判断 GPU 完成或协调多个线程。
    Checkout acquire(std::size_t in, std::size_t out) {
        const bool current_fits = current_.use_count() == 1 && current_->fits(in, out);
        const bool other_fits = other_.use_count() == 1 && other_->fits(in, out);

        // Best Fit。单个后端只有 N 可变，输入容量与可容纳的 N 成正比。
        // 两槽均合适时选较小的。同容量保留原绑定，避免多余的地址切换。
        if (other_fits && (!current_fits ||
                           other_->device_input.bytes() < current_->device_input.bytes())) {
            current_.swap(other_);
            return {current_, true};
        }
        if (current_fits) return {current_, false};

        if (current_.use_count() > 1 && other_.use_count() > 1)
            throw BufferPoolExhausted{};

        // 四次分配均成功才替换闲置槽。普通 infer 只用一组，超过容量才增长。
        auto next = std::make_shared<BufferSlot>(in, out, memory_);
        if (current_.use_count() > 1) current_.swap(other_);
        current_ = std::move(next);
        ++allocations_;
        return {current_, true};
    }

    std::size_t allocations() const noexcept { return allocations_; }

private:
    HostMemory memory_;
    std::shared_ptr<BufferSlot> current_, other_;
    std::size_t allocations_ = 0;
};
} // namespace mini_infer::detail
