#pragma once
#include "mini_infer/cuda_utils.hpp"

namespace mini_infer {
// All buffers are contiguous FP32 device storage on the current device.
// X[M,K], W[N,K], bias[N] -> Z[M,N] = X W^T + bias, P[M,N] = softmax_rows(Z).
// W stays in the original Linear layout. Z and P must be distinct from each
// other and from all inputs. Caller owns the stream and storage through completion.
// Enqueues two kernels, with no allocation, data transfer or host synchronization.
// Invalid dimensions, capacity or aliasing throw before launch. Check stream
// completion for execution errors. Finite FP32 intermediate values are required.
void launch_classifier(const DeviceBuffer& x, const DeviceBuffer& weight,
                       const DeviceBuffer& bias, DeviceBuffer& z, DeviceBuffer& p,
                       int m, int k, int n, cudaStream_t stream);
} // namespace mini_infer
