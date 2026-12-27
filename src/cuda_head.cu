#include "mini_infer/cuda_head.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>
#include <stdexcept>

namespace mini_infer {
namespace {
constexpr int Tile = 16;
constexpr int Threads = 256;

// 由历史 tiled_gemm.cu 改写。显存中的 W 始终是 [N,K]，只在块内交换读法。
__global__ void linear_bias(const float* x, const float* w, const float* bias,
                            float* z, int m, int k, int n) {
    __shared__ float xs[Tile][Tile];
    __shared__ float ws[Tile][Tile + 1]; // 填充一列，降低按列读共享内存时的 bank 冲突
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * Tile + ty;
    const int col = blockIdx.x * Tile + tx;        // 本线程计算的类别
    const int load_class = blockIdx.x * Tile + ty; // 本线程加载的类别
    float sum = 0.0f;
    for (int t = 0; t < 1 + (k - 1) / Tile; ++t) {
        const int feature = t * Tile + tx;
        xs[ty][tx] = row < m && feature < k
            ? x[std::size_t(row) * k + feature] : 0.0f;
        // 即使 row >= m，本线程仍可能需要为有效行加载权重。
        ws[ty][tx] = load_class < n && feature < k
            ? w[std::size_t(load_class) * k + feature] : 0.0f;
        __syncthreads();
        for (int j = 0; j < Tile; ++j)
            sum += xs[ty][j] * ws[tx][j];
        __syncthreads();
    }
    if (row < m && col < n)
        z[std::size_t(row) * n + col] = sum + bias[col];
}

// 复用 softmax.cu 的两次树形归约。每个 block 独占一个样本的全部类别。
__global__ void row_softmax(const float* z, float* p, int n) {
    __shared__ float cache[Threads];
    const int tid = threadIdx.x;
    const std::size_t base = std::size_t(blockIdx.x) * n;
    const std::size_t width = n;
    float peak = -CUDART_INF_F;
    for (std::size_t c = tid; c < width; c += Threads)
        peak = fmaxf(peak, z[base + c]);
    cache[tid] = peak;
    __syncthreads();
    for (int step = Threads / 2; step > 0; step /= 2) {
        if (tid < step) cache[tid] = fmaxf(cache[tid], cache[tid + step]);
        __syncthreads();
    }
    const float row_max = cache[0];
    __syncthreads(); // 所有线程读完最大值才允许复用 cache
    float sum = 0.0f;
    for (std::size_t c = tid; c < width; c += Threads)
        sum += expf(z[base + c] - row_max);
    cache[tid] = sum;
    __syncthreads();
    for (int step = Threads / 2; step > 0; step /= 2) {
        if (tid < step) cache[tid] += cache[tid + step];
        __syncthreads();
    }
    const float row_sum = cache[0];
    for (std::size_t c = tid; c < width; c += Threads)
        p[base + c] = expf(z[base + c] - row_max) / row_sum;
}

void require_space(const DeviceBuffer& buf, int rows, int cols) {
    if (buf.bytes() / sizeof(float) / cols < static_cast<std::size_t>(rows))
        throw std::invalid_argument("Classifier buffer too small");
}
} // namespace

void launch_classifier(const DeviceBuffer& x, const DeviceBuffer& weight,
                       const DeviceBuffer& bias, DeviceBuffer& z, DeviceBuffer& p,
                       int m, int k, int n, cudaStream_t stream) {
    if (m <= 0 || k <= 0 || n <= 0 || m > 65535 * Tile)
        throw std::invalid_argument("Invalid classifier dimensions or grid.y");
    if (&z == &p || &z == &x || &z == &weight || &z == &bias ||
        &p == &x || &p == &weight || &p == &bias)
        throw std::invalid_argument("Classifier output aliases another buffer");
    require_space(x, m, k);
    require_space(weight, n, k);
    require_space(bias, 1, n);
    require_space(z, m, n);
    require_space(p, m, n);

    const dim3 grid(1 + (n - 1) / Tile, 1 + (m - 1) / Tile);
    linear_bias<<<grid, dim3(Tile, Tile), 0, stream>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(weight.data()),
        static_cast<const float*>(bias.data()), static_cast<float*>(z.data()), m, k, n);
    check_cuda(cudaGetLastError(), "launch linear_bias");
    row_softmax<<<m, Threads, 0, stream>>>(
        static_cast<const float*>(z.data()), static_cast<float*>(p.data()), n);
    check_cuda(cudaGetLastError(), "launch row_softmax");
}
} // namespace mini_infer
