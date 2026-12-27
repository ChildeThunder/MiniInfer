#include "mini_infer/tensor.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace mini_infer {
static_assert(sizeof(float) == 4, "FP32 required");
std::size_t tensor_numel(const Shape& shape) {
    std::size_t count = 1;
    for (auto d : shape) {
        if (d <= 0) throw std::invalid_argument("Non-positive or dynamic dimension");
        if (static_cast<std::uint64_t>(d) > std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("Dimension overflow");
        auto n = static_cast<std::size_t>(d);
        if (count > std::numeric_limits<std::size_t>::max() / n)
            throw std::overflow_error("Tensor element count overflow");
        count *= n;
    }
    return count;
}
std::size_t tensor_bytes(const Shape& shape) {
    auto n = tensor_numel(shape);
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::overflow_error("Tensor byte count overflow");
    return n * sizeof(float);
}
bool TensorDesc::accepts(const Shape& actual) const {
    if (!batch) return actual == shape;
    return !shape.empty() && shape[0] == -1 && actual.size() == shape.size()
        && actual[0] >= batch->min && actual[0] <= batch->max
        && std::equal(shape.begin() + 1, shape.end(), actual.begin() + 1);
}

Tensor read_input_tensor(const std::string& path, const TensorDesc& desc) {
    if (!desc.batch) return read_tensor(path, desc.shape);
    if (desc.shape.empty() || desc.shape[0] != -1 || desc.batch->min < 1)
        throw std::invalid_argument("Invalid dynamic input descriptor");
    // .bin 不包含形状信息。只有第 0 维可变，先按单个样本的字节数检查文件。
    Shape shape = desc.shape;
    shape[0] = 1;
    const auto stride = tensor_bytes(shape);
    const auto bytes = std::filesystem::file_size(path);
    const auto n = bytes / stride;
    if (bytes % stride != 0 || n > static_cast<std::uintmax_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::invalid_argument("Input file must contain a whole number of samples");
    shape[0] = static_cast<std::int64_t>(n);
    if (!desc.accepts(shape)) throw std::invalid_argument("Input batch outside profile");
    return read_tensor(path, shape);
}

Tensor read_tensor(const std::string& path, const Shape& shape) {
    auto bytes = tensor_bytes(shape);
    if (bytes > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::overflow_error("Input too large for file stream");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open input: " + path);
    if (file.tellg() != static_cast<std::streamoff>(bytes))
        throw std::runtime_error("Unexpected input file size: " + path);
    Tensor t{shape, std::vector<float>(tensor_numel(shape))};
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(t.data.data()), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("Cannot read input: " + path);
    return t;
}
void write_tensor(const std::string& path, const Tensor& t) {
    auto bytes = tensor_bytes(t.shape);
    if (t.data.size() != tensor_numel(t.shape)) throw std::invalid_argument("Invalid tensor length");
    if (bytes > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::overflow_error("Output too large for file stream");
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("Cannot write output: " + path);
    file.close();
    if (!file) throw std::runtime_error("Cannot close output: " + path);
}
}
