// Standalone Day 32 test. One engine, two warmed-up contexts, fixed non-aliasing buffers.
// Each pair has the same data dependencies. Only the CPU's cross-stream launch order changes.
#include "trt_unit.hpp"
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace mini_infer;

struct Job {
    detail::TrtUnit& u;
    std::shared_ptr<detail::BufferSlot> slot;
    std::vector<float> reference;

    Job(detail::TrtUnit& unit, const Tensor& input) : u(unit) {
        u.enqueue(input);
        slot = u.finish_slot();
        auto p = slot->host_output.data();
        reference.assign(p,p+u.output_bytes/sizeof(float));
    }
    void h() {
        check_cuda(cudaMemcpyAsync(slot->device_input.data(),slot->host_input.data(),u.input_bytes,
                                   cudaMemcpyHostToDevice,u.stream.get()),"H2D");
    }
    void k() { check_trt(u.context->enqueueV3(u.stream.get()),"enqueueV3"); }
    void d() {
        check_cuda(cudaMemcpyAsync(slot->host_output.data(),slot->device_output.data(),u.output_bytes,
                                   cudaMemcpyDeviceToHost,u.stream.get()),"D2H");
    }
    void sync() { check_cuda(cudaStreamSynchronize(u.stream.get()),"sync"); }
    void verify() {
        if (!std::equal(reference.begin(),reference.end(),slot->host_output.data()))
            throw std::runtime_error("Output mismatch");
    }
};

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("order ENGINE INPUT TRIALS");
    cudaDeviceProp p{};
    int concurrent=0;
    check_cuda(cudaGetDeviceProperties(&p,0),"prop");
    check_cuda(cudaDeviceGetAttribute(&concurrent,cudaDevAttrConcurrentKernels,0),"attr");
    std::cout << p.name << " SM=" << p.multiProcessorCount << " concurrentKernels=" << p.concurrentKernels
              << " cudaDevAttrConcurrentKernels=" << concurrent << " asyncEngineCount=" << p.asyncEngineCount << '\n';
    detail::TrtUnit u0(argv[1],HostMemory::Pinned), u1(u0.model);
    auto x = read_input_tensor(argv[2],u0.in);
    auto y = x;
    std::reverse(y.data.begin(),y.data.end());
    Job a(u0,x), b(u1,y);
    if (a.reference==b.reference) throw std::runtime_error("Distinct outputs required");
    const int count = std::stoi(argv[3]);
    const std::array<std::string,4> name = {"whole","lateD","earlyH","resident"};
    // Same 4-way rotation, no profiling for throughput. Record all timings before printing.
    using Clock=std::chrono::steady_clock;
    std::vector<std::array<double,4>> samples(count);
    for (int rep=-16;rep<count;++rep) {
        for (int j=0;j<4;j++) {
            int mode=(j+rep+16)%4;
            Job& first=(rep%2)?b:a;
            Job& second=(rep%2)?a:b;
            std::fill_n(a.slot->host_output.data(),a.reference.size(),0.f);
            std::fill_n(b.slot->host_output.data(),b.reference.size(),0.f);
            if (rep>=0) nvtxRangePushA(name[mode].c_str());
            auto start=Clock::now();
            if (mode==0) {
                first.h(); first.k(); first.d();
                second.h(); second.k(); second.d();
            } else if (mode==1) {
                first.h(); first.k();
                second.h(); second.k();
                first.d(); second.d();
            } else if (mode==2) {
                first.h(); second.h();
                first.k(); second.k();
                first.d(); second.d();
            } else {
                // Same device inputs, already populated by warmup. Copy both outputs after measurement.
                first.k(); second.k();
            }
            first.sync(); second.sync();
            auto end=Clock::now();
            if (rep>=0) {
                nvtxRangePop();
                samples[rep][mode]=std::chrono::duration<double,std::micro>(end-start).count();
            }
            if (mode==3) { first.d(); second.d(); first.sync(); second.sync(); }
            first.verify(); second.verify();
        }
    }
    std::cout << "pair whole_us lateD_us earlyH_us resident_us\n";
    for (int i=0;i<count;++i) {
        std::cout << i;
        for (double t:samples[i]) std::cout << " " << t;
        std::cout << "\n";
    }
    std::cout << "N=" << x.shape.front() << " modes=4 pairs_per_mode=" << count
              << " all outputs matched separate runs PASS\n";
} catch(const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
}
