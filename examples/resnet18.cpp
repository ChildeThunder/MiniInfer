#include "mini_infer/trt_backend.hpp"
#include <iostream>
#include <algorithm>
#include <exception>
#include <string>
using namespace mini_infer;
void print_desc(const TensorDesc& d) {
    std::cout << d.name << " [";
    for (std::size_t i = 0; i < d.shape.size(); ++i) std::cout << (i ? "," : "") << d.shape[i];
    if (d.batch) {
        std::cout << "] FP32, min/opt/max=" << d.batch->min << '/' << d.batch->opt
                  << '/' << d.batch->max << '\n';
    } else {
        std::cout << "] FP32, " << tensor_bytes(d.shape) << " bytes\n";
    }
}
void print_top1(const Tensor& y) {
    const std::size_t rows = y.shape.size() == 2 ? static_cast<std::size_t>(y.shape[0]) : 1;
    const auto columns = y.data.size() / rows;
    std::cout << "A Top1:";
    for (std::size_t i = 0; i < rows; ++i) {
        auto first = y.data.begin() + i * columns;
        std::cout << ' ' << std::distance(first, std::max_element(first, first + columns));
    }
    std::cout << '\n';
}
int main(int argc, char** argv) {
    try {
        if (argc != 4 && argc != 5) {
            std::cerr << "Usage: mini_infer_demo ENGINE INPUT_A OUTPUT_A [INPUT_B]\n";
            return 2;
        }
        TensorRTBackend backend(argv[1]);
        print_desc(backend.input_desc());
        print_desc(backend.output_desc());
        const auto a = read_input_tensor(argv[2], backend.input_desc());
        auto y1 = backend.infer(a);
        write_tensor(argv[3], y1);
        print_top1(y1);
        if (argc == 5) {
            const auto b = read_input_tensor(argv[4], backend.input_desc());
            auto y2 = backend.infer(b);
            auto y3 = backend.infer(a);
            write_tensor(std::string(argv[3]) + ".B.bin", y2);
            write_tensor(std::string(argv[3]) + ".A2.bin", y3);
            // Also confirm previously returned A result wasn't mutated by later inference.
            write_tensor(std::string(argv[3]) + ".A1_after.bin", y1);
            std::cout << "A/B/A executed on one backend\n";
        }
        std::cout << "Execution PASS (numerical validation is separate)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
