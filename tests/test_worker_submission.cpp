// 只在测试程序链接时拦截 H2D。把第一条工作线程停在上传返回处，
// 验证另一个请求可以在它恢复之前独立完成，随后再模拟提交失败。
#include "mini_infer/async_backend.hpp"
#include "mini_infer/trt_backend.hpp"
#include <cuda_runtime_api.h>
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>

using namespace mini_infer;
using namespace std::chrono_literals;

namespace {
struct Probe {
    std::atomic<int> uploads{0};
    std::promise<void> parked;
    std::promise<void> release;
    std::thread::id owner[2];
    cudaStream_t stream[2]{};
    bool inject_error = false;
};
Probe* probe = nullptr;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void expect_failure(std::future<Tensor>& f) {
    require(f.wait_for(5s) == std::future_status::ready, "Lost future");
    try { (void)f.get(); }
    catch (const std::runtime_error& e) {
        require(std::string(e.what()).find("H2D") != std::string::npos, "Wrong exception");
        return;
    }
    throw std::runtime_error("Injection was ignored");
}
}

extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    if (probe && kind == cudaMemcpyHostToDevice) {
        const int index = probe->uploads++;
        if (index < 2) {
            probe->owner[index] = std::this_thread::get_id();
            probe->stream[index] = stream;
        }
        if (!index) {
            auto status = __real_cudaMemcpyAsync(dst,src,n,kind,stream);
            probe->parked.set_value();
            if (probe->release.get_future().wait_for(5s) != std::future_status::ready)
                return cudaErrorUnknown;
            return probe->inject_error ? cudaErrorInvalidValue : status;
        }
    }
    return __real_cudaMemcpyAsync(dst,src,n,kind,stream);
}

namespace {
void test(const char* path, SubmissionMode mode, const Tensor& a, const Tensor& b,
          const Tensor& ref_a, const Tensor& ref_b, bool fault) {
    Probe state;
    state.inject_error = fault;
    probe = &state;
    // 单工作线程故障用例：第一份正在上传，第二份在队列中，第三份应因队满超时。
    AsyncBackend backend(path, {fault ? 1u : 2u, 1, 50ms, mode});
    auto first = backend.submit(a);
    require(state.parked.get_future().wait_for(5s) == std::future_status::ready, "Worker did not start");
    auto second = backend.submit(b);
    if (fault) {
        bool timeout = false;
        try { (void)backend.submit(b); } catch (const QueueTimeout&) { timeout = true; }
        state.release.set_value();
        require(timeout, "Extra waiting slot was created");
        expect_failure(first);
        expect_failure(second);
        bool closed = false;
        try { (void)backend.submit(a); } catch (const QueueClosed&) { closed = true; }
        require(closed, "Failure did not close admission");
        require(state.uploads == 1, "Queued job reached GPU after failure");
    } else {
        auto status = second.wait_for(3s);
        state.release.set_value();
        require(status == std::future_status::ready, "B waited for A");
        require(second.get().data == ref_b.data && first.get().data == ref_a.data, "Output mismatch");
        require(state.owner[0] != state.owner[1] && state.stream[0] != state.stream[1],
                "Expected two independent workers and streams");
    }
    backend.shutdown();
    probe = nullptr;
}
}

int main(int argc, char** argv) try {
    require(argc == 4, "Usage: test_worker_submission ENGINE A.bin B.bin");
    const auto a = read_tensor(argv[2], {1,3,224,224});
    const auto b = read_tensor(argv[3], {1,3,224,224});
    Tensor y,z;
    {
        TensorRTBackend sync(argv[1]);
        y = sync.infer(a);
        z = sync.infer(b);
    }
    require(y.data != z.data, "Need distinct samples");
    for (auto mode : {SubmissionMode::Direct, SubmissionMode::Dispatched,
                      SubmissionMode::DirectPlus, SubmissionMode::DispatchedPlus}) {
        test(argv[1],mode,a,b,y,z,false);
        test(argv[1],mode,a,b,y,z,true);
        bool rejected = false;
        try { AsyncBackend bad("", {2,2,5ms,mode}); }
        catch (const std::exception&) { rejected = true; }
        require(rejected, "Startup error not propagated");
        std::cout << (mode == SubmissionMode::Direct ? "direct" : mode == SubmissionMode::Dispatched ? "dispatched" :
                      mode == SubmissionMode::DirectPlus ? "direct_plus" : "dispatched_plus")
                  << " independent threads/streams, bounded queue, fault propagation, startup PASS\n";
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
