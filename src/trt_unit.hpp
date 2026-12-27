#pragma once
#include "buffer_pool.hpp"
#include <NvInfer.h>

namespace mini_infer::detail {

struct TrtModel;

// One owner thread per unit. Only the engine/runtime are shared between units.
struct TrtUnit {
    CudaStream stream;
    std::shared_ptr<TrtModel> model;
    BufferPool pool;
    std::shared_ptr<BufferSlot> active_slot;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    TensorDesc in{}, out{};
    Shape active_input, active_output;
    std::size_t input_bytes = 0, output_bytes = 0;
    IoBufferInfo info{};
    bool usable = true;

    TrtUnit(const std::string& path, HostMemory memory);
    explicit TrtUnit(std::shared_ptr<TrtModel> shared);
    ~TrtUnit() noexcept;

    void enqueue(const Tensor& input, InferenceEvents* events = nullptr);
    // Both units must be idle. Each retains its own slot until finish().
    static void enqueue_pair(TrtUnit& a, const Tensor& x, TrtUnit& b, const Tensor& y);
    Tensor finish();
    std::shared_ptr<BufferSlot> finish_slot();

private:
    void stage_input(const Tensor& input);
    void upload();
    void compute();
    void download();
    void fail_submission() noexcept;
    void initialize();
    std::shared_ptr<BufferSlot> acquire();
    void prepare(const Shape& shape);
};
} // namespace mini_infer::detail
