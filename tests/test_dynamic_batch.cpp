#include "mini_infer/trt_backend.hpp"
#include "mini_infer/cuda_utils.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

using namespace mini_infer;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void expect_rejection(TensorRTBackend& backend, const Tensor& x) {
    try {
        (void)backend.infer(x);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid input accepted");
}

void run(const std::string& engine, const std::string& dir) {
    TensorRTBackend backend(engine);
    const auto& in = backend.input_desc();
    const auto& out = backend.output_desc();
    require(in.shape == Shape{-1,3,224,224} && out.shape == Shape{-1,1000}, "Unexpected declarations");
    require(in.batch && in.batch->min == 1 && in.batch->opt == 4 && in.batch->max == 16,
            "Expected a 1/4/16 profile");
    const auto pool = read_input_tensor(dir + "/inputs.bin", in);
    require(pool.shape[0] == 16, "Expected 16 input samples");
    InferenceEvents events;
    Tensor first;
    std::size_t peak = 1;
    std::cout << "N capacity_N H2D_B D2H_B input_capacity_B output_capacity_B" << std::endl;
    for (int n : {1,8,2,16,4,1,3,5,6,7,9,10,11,12,13,14,15}) {
        Shape shape{n,3,224,224};
        Tensor x{shape, {pool.data.begin(), pool.data.begin() + tensor_numel(shape)}};
        auto y = n == 2 ? backend.infer_with_events(x, events) : backend.infer(x);
        if (n == 2) require(std::isfinite(events.after_d2h.elapsed_ms_since(events.start)), "Invalid CUDA time");
        require(y.shape == Shape{n,1000} && y.data.size() == std::size_t(n) * 1000, "Wrong output size");
        require(in.shape[0] == -1 && out.shape[0] == -1, "Engine declaration mutated");
        const auto io = backend.buffer_info();
        peak = std::max(peak, std::size_t(n));
        require(io.input_capacity_bytes == peak * 602112 && io.output_capacity_bytes == peak * 4000,
                "Unexpected allocation or shrink");
        require(io.input_bytes == std::size_t(n) * 602112 && io.output_bytes == std::size_t(n) * 4000,
                "Capacity used instead of valid bytes");
        std::cout << n << " " << peak << " " << io.input_bytes << " " << io.output_bytes << " "
                  << io.input_capacity_bytes << " " << io.output_capacity_bytes << std::endl;
        if (n == 1 && !first.data.empty()) {
            require(first.data == y.data, "Changed retained output or failed to recover after invalid inputs");
            std::cout << "Recovered N=1 and retained first result PASS\n";
        } else {
            write_tensor(dir + "/out_" + std::to_string(n) + ".bin", y);
            if (n == 1) first = std::move(y);
        }
        if (n == 4) {
            expect_rejection(backend, {{0,3,224,224}, {}});
            expect_rejection(backend, {{17,3,224,224}, std::vector<float>(17 * 150528)});
            expect_rejection(backend, {{2,6,224,224}, x.data});
            expect_rejection(backend, {{4,3,224,224}, {1.0F}});
            expect_rejection(backend, {{}, {1.0F}});
            std::cout << "Rejected N=0, N=17, wrong C, wrong data length and rank PASS\n";
        }
    }
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: test_dynamic_batch ENGINE CASE_DIR");
        run(argv[1], argv[2]);
        std::cout << "Dynamic runtime checks PASS\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
