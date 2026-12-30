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
    // 只有动态批量声明的首维为 -1 并带有范围。请求中的 Tensor 必须给出实际批量。
    std::optional<BatchProfile> batch{};
    bool accepts(const Shape& actual) const;
};
// Tensor 自己持有连续的 CPU 数据。复制 Tensor 时，data 中的浮点数也会复制。
struct Tensor {
    Shape shape;
    std::vector<float> data;
};
Tensor read_tensor(const std::string& path, const Shape& shape);
// 动态批量输入按连续 FP32 文件的字节数反推样本数 N。
Tensor read_input_tensor(const std::string& path, const TensorDesc& desc);
void write_tensor(const std::string& path, const Tensor& tensor);
}
