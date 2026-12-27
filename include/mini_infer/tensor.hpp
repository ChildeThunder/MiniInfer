#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mini_infer {
using Shape = std::vector<std::int64_t>;
enum class DType { Float32 };
enum class IOMode { Input, Output };
std::size_t tensor_numel(const Shape& shape);
std::size_t tensor_bytes(const Shape& shape);
struct BatchProfile {
    std::int64_t min, opt, max;
};
struct TensorDesc {
    std::string name;
    Shape shape;
    DType dtype;
    IOMode mode;
    // Only dynamic declarations have a profile and a leading -1. Tensor shapes are concrete.
    std::optional<BatchProfile> batch{};
    bool accepts(const Shape& actual) const;
};
// v0.1: a Tensor owns contiguous FP32 host data.
struct Tensor {
    Shape shape;
    std::vector<float> data;
};
Tensor read_tensor(const std::string& path, const Shape& shape);
// For a dynamic input, infer N from the length of a contiguous FP32 file.
Tensor read_input_tensor(const std::string& path, const TensorDesc& desc);
void write_tensor(const std::string& path, const Tensor& tensor);
}
