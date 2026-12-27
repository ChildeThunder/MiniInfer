#pragma once
#include "mini_infer/backend.hpp"
#include <memory>
#include <stdexcept>
#include <utility>

namespace mini_infer {
struct InferenceEvents;
enum class HostMemory { Pinned, Pageable };

class BufferPoolExhausted : public std::runtime_error {
public:
    BufferPoolExhausted() : std::runtime_error("Both buffer slots are leased. Release a result view first.") {}
};

// 只读 CPU 输出。复制视图共享租约，最后一份视图销毁后才允许覆盖这组缓冲区。
class TensorView {
public:
    const Shape& shape() const & noexcept { return shape_; }
    const Shape& shape() const && = delete;
    const float* data() const & noexcept { return data_.get(); }
    const float* data() const && = delete;
private:
    friend class TensorRTBackend;
    TensorView(Shape shape, std::shared_ptr<const float> data)
        : shape_(std::move(shape)), data_(std::move(data)) {}
    Shape shape_;
    std::shared_ptr<const float> data_;
};

// Last successful checkout. Counts include the initial slot and both I/O addresses as one binding.
struct IoBufferInfo {
    std::size_t input_capacity_bytes, output_capacity_bytes;
    std::size_t input_bytes, output_bytes;
    std::size_t slot_allocations, binding_count;
};

// Synchronous, single-threaded. Keep calls and all view use on the same thread.
class TensorRTBackend final : public IBackend {
public:
    explicit TensorRTBackend(const std::string& engine_path, HostMemory memory = HostMemory::Pinned);
    ~TensorRTBackend() override;
    TensorRTBackend(const TensorRTBackend&) = delete;
    TensorRTBackend& operator=(const TensorRTBackend&) = delete;
    TensorRTBackend(TensorRTBackend&&) = delete;
    TensorRTBackend& operator=(TensorRTBackend&&) = delete;
    Tensor infer(const Tensor& input) override;
    // 省略最后一次 CPU 复制，仍然执行 D2H。data() 的指针只能在持有对应视图时使用。
    TensorView infer_view(const Tensor& input);
    // 同步返回后可读本次事件。下一次复用同组事件前须先取出耗时。
    Tensor infer_with_events(const Tensor& input, InferenceEvents& events);
    IoBufferInfo buffer_info() const noexcept;
    const TensorDesc& input_desc() const override;
    const TensorDesc& output_desc() const override;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
