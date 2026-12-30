// 仅测试程序在链接时替换指定调用，以模拟通知缺失或注册失败。模型仍在真实 GPU 上运行。
#include "mini_infer/async_backend.hpp"
#include <cuda_runtime_api.h>
#include <atomic>
#include <chrono>
#include <iostream>
using namespace mini_infer;
using namespace std::chrono_literals;

enum class Mode { send, skip, reject };
static Mode mode;
static std::atomic<int> submitted{0};
static std::atomic<int> checks{0};

extern "C" cudaError_t __real_cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t, void*);
extern "C" cudaError_t __wrap_cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* arg) {
    ++submitted;
    if (mode == Mode::skip) return cudaSuccess;
    if (mode == Mode::reject) return cudaErrorNotSupported;
    return __real_cudaLaunchHostFunc(s, fn, arg);
}
extern "C" cudaError_t __real_cudaStreamQuery(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamQuery(cudaStream_t s) {
    ++checks;
    return __real_cudaStreamQuery(s);
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::invalid_argument("Usage: test_async_notifications ENGINE INPUT");
    auto input = read_tensor(argv[2], {1,3,224,224});
    Tensor reference;
    for (auto strategy : {SubmissionMode::EventLoop, SubmissionMode::DirectPlus, SubmissionMode::DispatchedPlus})
    for (auto m : {Mode::send, Mode::skip, Mode::reject}) {
        mode = m;
        submitted = checks = 0;
        AsyncBackend backend(argv[1], {1,2,5ms,strategy});
        auto f = backend.submit(input);
        if (f.wait_for(5s) != std::future_status::ready || submitted != 1)
            throw std::runtime_error("Missing completion");
        if (mode == Mode::send) {
            reference = f.get();
            std::cout << "Normal callback, watchdog queries=" << checks << '\n';
        } else if (mode == Mode::skip) {
            if (f.get().data != reference.data || checks == 0)
                throw std::runtime_error("Fallback did not recover");
            std::cout << "Suppressed notification, watchdog recovered output PASS\n";
        } else {
            try {
                (void)f.get();
                throw std::logic_error("Missing callback registration error");
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()).find("cudaLaunchHostFunc") == std::string::npos) throw;
            }
            try {
                (void)backend.submit(input);
                throw std::logic_error("Failure did not close admission");
            } catch (const QueueClosed&) {}
            std::cout << "Callback registration failure propagated and stopped admission PASS\n";
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
