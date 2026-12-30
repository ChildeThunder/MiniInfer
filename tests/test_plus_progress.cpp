// 两个执行单元都忙，另有三份已入队请求。此后不再 submit，也不调用 shutdown 来帮忙唤醒。
// 只在测试程序里延迟 cudaLaunchHostFunc 返回，确保回调先于 pending 的发布到达。
#include "mini_infer/async_backend.hpp"
#include "mini_infer/trt_backend.hpp"
#include <cuda_runtime_api.h>
#include <sys/epoll.h>
#include <atomic>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

using namespace mini_infer;
using namespace std::chrono_literals;

namespace {
struct Probe {
    std::atomic<int> launched{0};
    std::atomic<int> finished{0};
    std::atomic<bool> wrong_thread{false};
    unsigned tags = 0;
    std::promise<void> observed;
    std::promise<void> release;
    std::shared_future<void> resume = release.get_future().share();
};
Probe* state = nullptr;
thread_local bool event_thread = false;
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
}

extern "C" int __real_epoll_wait(int, epoll_event*, int, int);
extern "C" int __wrap_epoll_wait(int fd, epoll_event* events, int count, int timeout) {
    // 再次进入 epoll_wait 表明上轮的事件都已处理。仅事件线程访问 tags。
    if (state && state->tags == 3) {
        state->tags |= 4;
        event_thread = true;
        state->observed.set_value();
    }
    auto n = __real_epoll_wait(fd,events,count,timeout);
    if (state) for (int i=0; i<n; ++i) {
        const auto tag = events[i].data.u32;
        if (tag == 1 || tag == 2) state->tags |= 1u << (tag-1);
    }
    return n;
}

extern "C" cudaError_t __real_cudaLaunchHostFunc(cudaStream_t, cudaHostFn_t, void*);
extern "C" cudaError_t __wrap_cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* arg) {
    auto status = __real_cudaLaunchHostFunc(s,fn,arg);
    if (state && state->launched++ < 2 && state->resume.wait_for(8s) != std::future_status::ready)
        return cudaErrorUnknown;
    return status;
}

extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t s) {
    if (state && state->finished++ < 5 && !event_thread)
        state->wrong_thread = true;
    return __real_cudaStreamSynchronize(s);
}

int main(int argc, char** argv) try {
    require(argc==4, "Expected engine and two inputs");
    Tensor x[2] = {read_tensor(argv[2],{1,3,224,224}), read_tensor(argv[3],{1,3,224,224})};
    Tensor y[2];
    {
        TensorRTBackend sync(argv[1]);
        for (int j=0; j<2; ++j) y[j] = sync.infer(x[j]);
    }
    require(y[0].data != y[1].data, "Need distinct samples");
    for (auto mode : {SubmissionMode::DirectPlus, SubmissionMode::DispatchedPlus}) {
        Probe probe;
        state = &probe;
        AsyncBackend backend(argv[1], {2,3,100ms,mode});
        std::vector<std::future<Tensor>> results;
        results.push_back(backend.submit(x[0]));
        results.push_back(backend.submit(x[1]));
        bool observed = probe.observed.get_future().wait_for(5s)==std::future_status::ready;
        if (observed) for (int j=2; j<5; ++j) results.push_back(backend.submit(x[j%2]));
        probe.release.set_value();
        require(observed, "Two early completion signals were not consumed");
        for (int j=4; j>=0; --j) {
            require(results[j].wait_for(5s)==std::future_status::ready, "No progress without new input");
            auto result = results[j].get();
            require(result.shape==y[j%2].shape && result.data==y[j%2].data, "Wrong result");
        }
        require(probe.launched==5 && probe.finished==5 && !probe.wrong_thread,
                "Completion must run once per job on the event thread");
        backend.shutdown();
        state = nullptr;
        std::cout << (mode == SubmissionMode::DirectPlus ? "A+" : "B+")
                  << " two early signals, three queued jobs, all five collected PASS\n";
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
