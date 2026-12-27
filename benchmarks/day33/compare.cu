// Standalone classroom experiment only. Compile this translation unit alone
// so both kernels see the same nvcc options and the exact production kernel.
#include "../../src/cuda_head.cu"
#include <algorithm>
#include <iostream>
#include <random>
#include <vector>

using namespace mini_infer;

// Original tiled_gemm.cu thread mapping with just the W index adapted to [N,K].
// Keep tile size, shared padding, bias, zero fill, dot order and output identical.
__global__ void linear_strided(const float* x, const float* w, const float* bias,
                               float* z, int m, int k, int n) {
    __shared__ float xs[Tile][Tile];
    __shared__ float ws[Tile][Tile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * Tile + ty;
    const int col = blockIdx.x * Tile + tx;
    float sum = 0.0f;
    for (int t = 0; t < 1 + (k - 1) / Tile; ++t) {
        const int feature = t * Tile + tx;
        const int w_feature = t * Tile + ty;
        xs[ty][tx] = row < m && feature < k
            ? x[std::size_t(row) * k + feature] : 0.0f;
        ws[ty][tx] = col < n && w_feature < k
            ? w[std::size_t(col) * k + w_feature] : 0.0f;
        __syncthreads();
        for (int j = 0; j < Tile; ++j)
            sum += xs[ty][j] * ws[j][tx];
        __syncthreads();
    }
    if (row < m && col < n)
        z[std::size_t(row) * n + col] = sum + bias[col];
}

int main() try {
    constexpr int M=16, K=512, N=1000, Rounds=40, Repeats=200;
    CudaStream stream;
    auto s = stream.get();
    auto wait = [&] { check_cuda(cudaStreamSynchronize(s), "comparison"); };
    DeviceBuffer x(M*K*4), w(N*K*4), b(N*4), z(M*N*4), p(M*N*4);
    std::mt19937 rng(33);
    std::vector<float> src(N*K);
    auto upload = [&](const DeviceBuffer& d, const float* v, std::size_t count) {
        check_cuda(cudaMemcpyAsync(d.data(), v, count*sizeof(float), cudaMemcpyHostToDevice, s),
                   "fixture");
        wait();
    };
    for (auto d : {&x, &w, &b}) {
        for (auto& v : src) v = std::uniform_real_distribution<float>(-1,1)(rng);
        upload(*d, src.data(), d->bytes()/sizeof(float));
    }
    auto read = [&](int count) {
        std::vector<float> out(count);
        check_cuda(cudaMemcpyAsync(out.data(), z.data(), out.size()*sizeof(float),
                                   cudaMemcpyDeviceToHost, s), "read logits");
        wait();
        return out;
    };
    std::cout << "seed=33 K=512 N=1000 alternating order, 200 warmups per path, "
              << Rounds << " pairs of " << Repeats << " launches per M, CUDA event us\n";
    CudaEvent start, stop;
    for (int m : {1,3,16}) {
        const dim3 grid((N+15)/16,1), block(16,16);
        const auto dx = static_cast<float*>(x.data()), dw = static_cast<float*>(w.data());
        const auto db = static_cast<float*>(b.data()), dz = static_cast<float*>(z.data());
        auto launch = [&](bool tiled) {
            if (tiled) linear_bias<<<grid,block,0,s>>>(dx,dw,db,dz,m,K,N);
            else linear_strided<<<grid,block,0,s>>>(dx,dw,db,dz,m,K,N);
            check_cuda(cudaGetLastError(), "submit comparison");
        };
        launch(false);
        const auto reference = read(m*N);
        check_cuda(cudaMemsetAsync(dz, 0xff, z.bytes(), s), "poison");
        launch(true);
        if (read(m*N) != reference) throw std::runtime_error("mismatched logits");
        for (int i=0; i<200; ++i) { launch(true); launch(false); }
        wait();
        auto measure = [&](bool tiled) {
            start.record(s);
            for (int i=0; i<Repeats; ++i) launch(tiled);
            stop.record(s);
            wait();
            const double us = stop.elapsed_ms_since(start)*1000.0/Repeats;
            if (!(us > 0)) throw std::runtime_error("invalid CUDA event interval");
            return us;
        };
        std::vector<double> direct, tiled;
        int wins=0;
        for (int i=0; i<Rounds; ++i) {
            double first=measure(i%2 == 1), second=measure(i%2 == 0);
            double a=i%2 ? second : first, btime=i%2 ? first : second;
            direct.push_back(a);
            tiled.push_back(btime);
            wins += btime < a;
            std::cout << m << ',' << i << ',' << a << ',' << btime << '\n';
        }
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return (v[Rounds/2-1] + v[Rounds/2])/2;
        };
        std::cout << "M=" << m << " logits=match direct_us=" << median(direct)
                  << " staged_us=" << median(tiled) << " staged_faster=" << wins << "/40\n";
    }
    // Small counterexample. FP64 would give [1,0.5]. A FP32 dot already lost the 1.
    float tx[]={16777216.f,1.f}, tw[]={1,1,0,0}, tb[]={-16777216.f,0.5f};
    upload(x,tx,2);
    upload(w,tw,4);
    upload(b,tb,2);
    launch_classifier(x,w,b,z,p,1,2,2,s);
    auto logits=read(2);
    std::cout << "Cancellation probe: Z FP64=[1,0.5], CUDA FP32=[" << logits[0] << ','
              << logits[1] << "]\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
