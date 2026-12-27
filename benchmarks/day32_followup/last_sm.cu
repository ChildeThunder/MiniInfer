// On this device a block requesting 64 KiB of dynamic shared memory cannot share its SM.
// A has (SM count - 1) blocks. B samples A's active count once. Neither kernel waits on the other.
#include "mini_infer/cuda_utils.hpp"
#include <iostream>
using namespace mini_infer;
constexpr int shared_bytes=64*1024;
__global__ void hold(int* active) {
    if (threadIdx.x != 0) return;
    atomicAdd(active,1);
    unsigned long long t=clock64();
    while (clock64()-t < 3000000ULL) {}
    atomicSub(active,1);
}
__global__ void sample(int* active,int* record) {
    if (threadIdx.x == 0) *record=atomicAdd(active,0);
}
int main() try {
    cudaDeviceProp p{};
    check_cuda(cudaGetDeviceProperties(&p,0),"prop");
    if (p.multiProcessorCount < 2 || p.sharedMemPerBlockOptin<shared_bytes ||
        p.sharedMemPerMultiprocessor>=2*shared_bytes) throw std::runtime_error("Other device limits");
    int limit;
    check_cuda(cudaFuncSetAttribute(hold,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes),"hold attr");
    check_cuda(cudaFuncSetAttribute(sample,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes),"sample attr");
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&limit,hold,32,shared_bytes),"occupancy");
    if(limit!=1) throw std::runtime_error("Need one A block per SM");
    CudaStream a,b;
    DeviceBuffer mem(2*sizeof(int));
    auto active=static_cast<int*>(mem.data());
    std::cout<<"SM="<<p.multiProcessorCount<<" shared/SM="<<p.sharedMemPerMultiprocessor
             <<" shared/block="<<shared_bytes<<" A_blocks/SM="<<limit<<"\n";
    for(int two=0;two<2;two++){
        int full=0;
        for(int i=-3;i<24;i++){
            check_cuda(cudaMemsetAsync(active,0,2*sizeof(int),a.get()),"reset");
            check_cuda(cudaStreamSynchronize(a.get()),"before");
            hold<<<p.multiProcessorCount-1,32,shared_bytes,a.get()>>>(active);
            check_cuda(cudaGetLastError(),"hold");
            sample<<<1,32,shared_bytes,two ? b.get() : a.get()>>>(active,active+1);
            check_cuda(cudaGetLastError(),"sample");
            check_cuda(cudaStreamSynchronize(a.get()),"after A");
            check_cuda(cudaStreamSynchronize(b.get()),"after B");
            int values[2];
            check_cuda(cudaMemcpy(values,active,sizeof(values),cudaMemcpyDeviceToHost),"read");
            if(values[0]!=0 || (!two && values[1]!=0)) throw std::runtime_error("bad counter");
            if(i>=0 && values[1]==p.multiProcessorCount-1) ++full;
        }
        std::cout<<"streams="<<two+1<<" trials_B_saw_all_"<<p.multiProcessorCount-1<<"_A_blocks="<<full<<"/24\n";
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
