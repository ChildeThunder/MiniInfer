#pragma once
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <cstddef>
namespace mini_infer {
inline void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}
inline void cleanup_cuda(cudaError_t status, const char* op) noexcept {
    if (status != cudaSuccess) std::fprintf(stderr, "%s: %s\n", op, cudaGetErrorString(status));
}
inline void check_trt(bool ok, const char* op) {
    if (!ok) throw std::runtime_error(std::string("TensorRT failed: ") + op);
}
class CudaStream {
public:
    CudaStream() { check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
    ~CudaStream() noexcept { if (stream_) cleanup_cuda(cudaStreamDestroy(stream_), "cudaStreamDestroy"); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t get() const noexcept { return stream_; }
private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~CudaEvent() noexcept { cleanup_cuda(cudaEventDestroy(event_), "cudaEventDestroy"); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record(cudaStream_t stream) {
        check_cuda(cudaEventRecord(event_, stream), "cudaEventRecord");
    }

    // 调用方须先确认两个事件都已完成。
    float elapsed_ms_since(const CudaEvent& start) const {
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, start.event_, event_), "cudaEventElapsedTime");
        return ms;
    }

private:
    cudaEvent_t event_ = nullptr;
};

struct InferenceEvents {
    CudaEvent start;
    CudaEvent after_h2d;
    CudaEvent after_compute;
    CudaEvent after_d2h;

    // 按需采样主机时间。提交返回不代表 GPU 已完成，不能与 CUDA Event 时间相加。
    struct HostTimeline {
        using Clock = std::chrono::steady_clock;
        Clock::time_point prepared, h2d_submitted, compute_submitted, d2h_submitted, synchronized;
    };
    std::optional<HostTimeline> host;
};

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
        check_cuda(cudaMalloc(&ptr_, bytes), "cudaMalloc");
    }
    ~DeviceBuffer() noexcept { if (ptr_) cleanup_cuda(cudaFree(ptr_), "cudaFree"); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* data() const noexcept { return ptr_; }
    std::size_t bytes() const noexcept { return bytes_; }
private:
    void* ptr_ = nullptr;
    std::size_t bytes_;
};
}
