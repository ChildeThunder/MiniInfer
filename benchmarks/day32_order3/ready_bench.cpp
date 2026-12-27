// Only this diagnostic links --wrap=epoll_wait. Give both versions two requests
// already waiting when the idle dispatcher is released. Never delay real traffic.
#include "mini_infer/async_backend.hpp"
#include "mini_infer/trt_backend.hpp"
#include <nvtx3/nvToolsExt.h>
#include <sys/epoll.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <vector>

using namespace mini_infer;
using namespace std::chrono_literals;
using Clock=std::chrono::steady_clock;

namespace {
std::mutex lock_gate;
std::condition_variable wake;
bool idle=false, done=false;
void await_idle() {
    std::unique_lock<std::mutex> lk(lock_gate);
    if (!wake.wait_for(lk, 5s, [] {return idle;}))
        throw std::runtime_error("No idle dispatcher");
}
void release(bool final=false) {
    std::lock_guard<std::mutex> lk(lock_gate);
    done=final;
    idle=false;
    wake.notify_one();
}
struct GateGuard { ~GateGuard(){release(true);} };
}

extern "C" int __real_epoll_wait(int,epoll_event*,int,int);
extern "C" int __wrap_epoll_wait(int fd,epoll_event* events,int count,int timeout) {
    if (timeout==-1) {
        std::unique_lock<std::mutex> lk(lock_gate);
        if (!done) {
            idle=true;
            wake.notify_one();
            wake.wait(lk, [] {return !idle;});
        }
    }
    return __real_epoll_wait(fd,events,count,timeout);
}

int main(int argc,char** argv) try {
    if (argc!=5) throw std::invalid_argument("ready ENGINE INPUT WARMUP PAIRS");
    const int warm=std::stoi(argv[3]), total=std::stoi(argv[4]);
    if(warm<0 || total<1) throw std::invalid_argument("Invalid pair count");
    Tensor a,b,ra,rb;
    {
        TensorRTBackend ref(argv[1]);
        a=read_input_tensor(argv[2],ref.input_desc());
        b=a;
        std::reverse(b.data.begin(),b.data.end());
        ra=ref.infer(a);
        rb=ref.infer(b);
        if (ra.data==rb.data) throw std::runtime_error("Need different outputs");
    }
    AsyncBackend backend(argv[1]);
    GateGuard guard;
    std::vector<double> samples;
    samples.reserve(total);
    for (int i=-warm;i<total;++i) {
        await_idle();
        auto fa=backend.submit(a);
        auto fb=backend.submit(b);
        if(i>=0) nvtxRangePushA("ready_pair");
        const auto begin=Clock::now();
        release();
        auto yb=fb.get();
        auto ya=fa.get();
        const auto end=Clock::now();
        if(i>=0) {
            nvtxRangePop();
            samples.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
        }
        if (ya.shape!=ra.shape || yb.shape!=rb.shape || ya.data!=ra.data || yb.data!=rb.data)
            throw std::runtime_error("Output mismatch");
    }
    release(true);
    backend.shutdown();
    std::sort(samples.begin(),samples.end());
    std::cout<<"n="<<a.shape.front()<<" pairs="<<total<<" ms_per_pair="
             <<(samples[(total-1)/2]+samples[total/2])/2<<" verified=1\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
