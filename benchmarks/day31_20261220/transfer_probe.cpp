// Day 31 classroom experiment, independent of the TensorRT inference path.
#include "mini_infer/cuda_utils.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

using namespace mini_infer;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int warmup = 40, iterations = 200;
constexpr std::size_t input_stride = 602112, output_stride = 4000;
constexpr std::size_t max_bytes = 16 * input_stride;

struct HostDeleter {
    void operator()(void* p) const noexcept {
        cleanup_cuda(cudaFreeHost(p), "cudaFreeHost");
    }
};

void measure(int round, int n, bool h2d, bool locked, void* host, void* gpu,
             cudaStream_t stream, std::vector<unsigned char>& check) {
    const auto bytes = n * (h2d ? input_stride : output_stride);
    const auto direction = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    const auto value = static_cast<unsigned char>(round * 25 + n + (locked ? 64 : 0));
    std::memset(host, h2d ? value : 0, bytes);
    if (!h2d) check_cuda(cudaMemsetAsync(gpu, value, bytes, stream), "seed GPU");
    check_cuda(cudaStreamSynchronize(stream), "setup");

    std::vector<double> submit(iterations), finish(iterations);
    for (int i = -warmup; i < iterations; ++i) {
        const auto t0 = Clock::now();
        const auto status = cudaMemcpyAsync(h2d ? gpu : host, h2d ? host : gpu,
                                            bytes, direction, stream);
        const auto t1 = Clock::now();
        check_cuda(status, "copy");
        check_cuda(cudaStreamSynchronize(stream), "wait for copy");
        const auto t2 = Clock::now();
        if (i >= 0) {
            submit[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            finish[i] = std::chrono::duration<double, std::micro>(t2 - t0).count();
        }
    }

    // Check the final payload outside the timing region.
    if (h2d) check_cuda(cudaMemcpy(check.data(), gpu, bytes, cudaMemcpyDeviceToHost), "readback");
    auto* data = h2d ? check.data() : static_cast<unsigned char*>(host);
    if (!std::all_of(data, data + bytes, [value](auto b) { return b == value; }))
        throw std::runtime_error("payload mismatch");
    for (int i = 0; i < iterations; ++i)
        std::cout << round << ',' << n << ',' << (h2d ? "H2D" : "D2H") << ','
                  << (locked ? "pinned" : "pageable") << ',' << bytes << ','
                  << i+1 << ',' << submit[i] << ',' << finish[i] << '\n';
}
}

int main() try {
    std::vector<unsigned char> regular(max_bytes), check(max_bytes);
    CudaStream stream;
    DeviceBuffer gpu(max_bytes);
    void* p = nullptr;
    check_cuda(cudaMallocHost(&p, max_bytes), "cudaMallocHost");
    std::unique_ptr<void, HostDeleter> locked(p);
    cudaPointerAttributes a{}, b{};
    check_cuda(cudaPointerGetAttributes(&a, regular.data()), "regular attributes");
    check_cuda(cudaPointerGetAttributes(&b, locked.get()), "pinned attributes");
    std::cerr << "vector type=" << a.type << " cudaMallocHost type=" << b.type << '\n';
    if (a.type != cudaMemoryTypeUnregistered || b.type != cudaMemoryTypeHost)
        throw std::runtime_error("Unexpected host pointer types");
    std::cout << "round,N,dir,host,bytes,iteration,api_us,complete_us\n";
    for (int r = 1; r <= 4; ++r) {
        for (int n : {1, 16}) {
            for (bool h2d : {true, false}) {
                for (bool first : {true, false}) {
                    const bool use_locked = (r == 2 || r == 3) == first;
                    measure(r, n, h2d, use_locked, use_locked ? locked.get() : regular.data(),
                            gpu.data(), stream.get(), check);
                }
            }
        }
    }
    if (!std::cout.flush()) throw std::runtime_error("CSV write failed");
    std::cerr << "4 rounds, 40 warmups + 200 samples per case. Payload check PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
