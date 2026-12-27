// Linux test only. Park the idle dispatcher once, so both submit() calls complete
// before it inspects the queue. No timing or test hooks in the actual scheduler.
#include "mini_infer/async_backend.hpp"
#include "mini_infer/trt_backend.hpp"
#include <cuda_runtime_api.h>
#include <sys/epoll.h>
#include <array>
#include <chrono>
#include <cerrno>
#include <iostream>
#include <string>
#include <utility>
using namespace mini_infer;
using namespace std::chrono_literals;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Probe {
    std::promise<void> idle, resume;
    bool parked = false;
    int fail_copy = 0;
    int copies = 0;
    std::string order;
    std::array<cudaStream_t,4> streams{};
};
// One backend per test. The dispatcher alone writes the trace, read after join.
Probe* probe = nullptr;
}

extern "C" int __real_epoll_wait(int, epoll_event*, int, int);
extern "C" int __wrap_epoll_wait(int fd, epoll_event* ev, int count, int timeout) {
    if (probe && !probe->parked && timeout == -1) {
        probe->parked = true;
        probe->idle.set_value();
        if (probe->resume.get_future().wait_for(5s) != std::future_status::ready) {
            errno = ETIMEDOUT;
            return -1;
        }
    }
    return __real_epoll_wait(fd,ev,count,timeout);
}

extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    if (probe && probe->parked) {
        if (probe->copies < 4) probe->streams[probe->copies] = stream;
        probe->order += kind == cudaMemcpyHostToDevice ? 'H' : 'D';
        if (++probe->copies == probe->fail_copy) return cudaErrorInvalidValue;
    }
    return __real_cudaMemcpyAsync(dst,src,n,kind,stream);
}

namespace {
Tensor batch(const Tensor& image, int n) {
    Tensor x{{n,3,224,224},{}};
    x.data.reserve(n*image.data.size());
    for (int i=0;i<n;++i) x.data.insert(x.data.end(),image.data.begin(),image.data.end());
    return x;
}

void verify(std::future<Tensor>& f, const Tensor& ref, int fail) {
    require(f.wait_for(5s)==std::future_status::ready, "Future hung");
    if (fail) {
        try { (void)f.get(); }
        catch (const std::runtime_error& e) {
            require(std::string(e.what()).find(fail==2 ? "H2D:" : "D2H:")==0, "Wrong exception");
            return;
        }
        throw std::runtime_error("Missing copy failure");
    }
    auto result=f.get();
    require(result.shape==ref.shape && result.data==ref.data, "Unexpected output");
}

struct Sample {
    Tensor input, expected;
};

void run(const std::string& path, const Sample& a, const Sample& b, int fail=0, int units=2) {
    Probe state;
    state.fail_copy=fail;
    probe=&state;
    AsyncBackend backend(path, {static_cast<std::size_t>(units),2,5ms});
    require(state.idle.get_future().wait_for(5s)==std::future_status::ready, "Dispatcher not idle");
    auto x=a.input, y=b.input;
    auto fa=backend.submit(x);
    auto fb=backend.submit(y);
    x={}; y={};
    state.resume.set_value();
    verify(fb,b.expected,fail);
    verify(fa,a.expected,fail);
    backend.shutdown();
    probe=nullptr;
    const auto& s=state.streams;
    if (units==2) {
        require(state.order==(fail==2 ? "HH" : "HHDD"), "Expected two uploads before downloads");
        require(s[0]!=s[1], "Missing independent streams");
        if (fail!=2) require(s[0]==s[2] && s[1]==s[3], "Download stream mismatch");
    } else {
        require(state.order=="HDHD" && s[0]==s[1] && s[0]==s[2] && s[0]==s[3],
                "Single-unit fallback failed");
    }
    std::cout<<"N="<<a.input.shape.front()<<","<<b.input.shape.front()<<" units="<<units<<" "
             <<state.order<<" fail_copy="<<fail<<" reverse get PASS\n";
}
}

int main(int argc,char** argv) try {
    if (argc!=4) throw std::invalid_argument("test_order3 ENGINE A.bin B.bin");
    Sample a, b, a16, b16;
    {
        TensorRTBackend ref(argv[1]);
        auto sample = [&](Tensor x) {
            auto expected = ref.infer(x);
            return Sample{std::move(x), std::move(expected)};
        };
        a=sample(read_tensor(argv[2],{1,3,224,224}));
        b=sample(read_tensor(argv[3],{1,3,224,224}));
        if (ref.input_desc().batch) {
            a16=sample(batch(a.input,16));
            b16=sample(batch(b.input,16));
        }
    }
    run(argv[1],a,b);
    if (!a16.input.data.empty()) {
        run(argv[1],a16,b16);
        run(argv[1],a,b16);
        run(argv[1],a16,b);
    }
    run(argv[1],a,b,0,1);
    run(argv[1],a,b,2);
    run(argv[1],a,b,4);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
