#pragma once
#include "mini_infer/tensor.hpp"
namespace mini_infer {
class IBackend {
public:
    virtual ~IBackend() = default;
    virtual Tensor infer(const Tensor& input) = 0;
    virtual const TensorDesc& input_desc() const = 0;
    virtual const TensorDesc& output_desc() const = 0;
};
}
