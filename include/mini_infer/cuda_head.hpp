#pragma once
#include "mini_infer/cuda_utils.hpp"

namespace mini_infer {
// 所有缓冲区都使用当前设备上的连续 FP32 显存。
// X[M,K], W[N,K], bias[N] -> Z[M,N] = X W^T + bias, P[M,N] = softmax_rows(Z).
// W 保持原始 Linear 的权重布局。Z、P 彼此独立，也不能与任何输入共用存储。
// 调用者须保证流和显存在执行结束前一直有效，且中间值在 FP32 有限范围内。
// 函数只提交两个内核，不分配内存、不搬运数据，也不在主机上等待。
// 维度、容量或存储重叠不符合要求时，在启动前抛出异常。流完成时还需检查执行错误。
void launch_classifier(const DeviceBuffer& x, const DeviceBuffer& weight,
                       const DeviceBuffer& bias, DeviceBuffer& z, DeviceBuffer& p,
                       int m, int k, int n, cudaStream_t stream);
} // namespace mini_infer
