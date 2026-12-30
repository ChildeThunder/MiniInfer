#pragma once
#include "buffer_pool.hpp"
#include <NvInfer.h>

namespace mini_infer::detail {

struct TrtModel;

// 每个单元由一个线程独占操作。单元之间共享引擎和运行时，流、上下文和缓冲池各自独立。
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

    // 提交一个请求的三个阶段。调用返回时，GPU 可能还没算完。
    void enqueue(const Tensor& input, InferenceEvents* events = nullptr);
    // 两单元都空闲且两份输入都已就绪时，交错提交两个请求。各自一直占用自己的槽，直到收尾。
    static void enqueue_pair(TrtUnit& a, const Tensor& x, TrtUnit& b, const Tensor& y);
    // 等待当前流完成，把主机输出复制成独立 Tensor，随后可以复用这个槽。
    Tensor finish(InferenceEvents* events = nullptr);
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
