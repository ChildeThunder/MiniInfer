// Run via scripts/verify_cuda_head.py, which prepares a temporary CPU fixture.
#include "mini_infer/cuda_head.hpp"
#include "mini_infer/tensor.hpp"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace mini_infer;

int main(int argc, char** argv) try {
    if (argc != 3 || (std::string(argv[2]) != "verify" && std::string(argv[2]) != "time"))
        throw std::invalid_argument("usage: mini_infer_head_bench FIXTURE_DIR verify|time");
    const fs::path root(argv[1]);
    const bool timing = std::string(argv[2]) == "time";
    constexpr int M = 16, K = 512, N = 1000;
    const Tensor x = read_tensor((root / "x.bin").string(), {M,K});
    const Tensor w = read_tensor((root / "w.bin").string(), {N,K});
    const Tensor bias = read_tensor((root / "bias.bin").string(), {N});
    CudaStream stream;
    const auto s = stream.get();
    auto wait = [&] { check_cuda(cudaStreamSynchronize(s), "classifier completion"); };
    DeviceBuffer dx(tensor_bytes(x.shape)), dw(tensor_bytes(w.shape)), db(tensor_bytes(bias.shape));
    DeviceBuffer dz(tensor_bytes({M,N})), dp(tensor_bytes({M,N}));
    auto upload = [&](DeviceBuffer& d, const Tensor& t) {
        check_cuda(cudaMemcpyAsync(d.data(), t.data.data(), d.bytes(), cudaMemcpyHostToDevice, s),
                   "upload fixture");
    };
    upload(dx, x);
    upload(dw, w);
    upload(db, bias);
    wait();

    auto submit = [&](int m) { launch_classifier(dx, dw, db, dz, dp, m, K, N, s); };
    if (!timing) {
        const auto output = root / "gpu";
        if (!fs::create_directory(output)) throw std::runtime_error("Output directory already exists");
        for (int m = 1; m <= M; ++m) {
            // Stale data from a previous batch must never hide missing stores.
            check_cuda(cudaMemsetAsync(dz.data(), 0xff, dz.bytes(), s), "poison Z");
            check_cuda(cudaMemsetAsync(dp.data(), 0xff, dp.bytes(), s), "poison P");
            submit(m);
            Tensor z{{m,N}, std::vector<float>(m*N)}, p{{m,N}, std::vector<float>(m*N)};
            auto download = [&](Tensor& t, const DeviceBuffer& d) {
                check_cuda(cudaMemcpyAsync(t.data.data(), d.data(), tensor_bytes(t.shape),
                                           cudaMemcpyDeviceToHost, s), "download result");
            };
            download(z, dz);
            download(p, dp);
            wait();
            write_tensor((output / ("z" + std::to_string(m) + ".bin")).string(), z);
            write_tensor((output / ("p" + std::to_string(m) + ".bin")).string(), p);
        }
        return 0;
    }

    constexpr int warmup = 100, rounds = 31, repeats = 200;
    CudaEvent start, stop;
    std::cout << "CUDA events: resident data, linear_bias + row_softmax, "
              << "warmup=" << warmup << " rounds=" << rounds << " repeats=" << repeats << '\n';
    for (int m : {1,3,16}) {
        for (int i = 0; i < warmup; ++i) submit(m);
        wait();
        std::vector<double> us;
        for (int r = 0; r < rounds; ++r) {
            start.record(s);
            for (int i = 0; i < repeats; ++i) submit(m);
            stop.record(s);
            wait();
            us.push_back(1000.0 * stop.elapsed_ms_since(start) / repeats);
        }
        std::cout << "M=" << m << " round_means_us";
        for (double t : us) std::cout << ' ' << t;
        std::sort(us.begin(), us.end());
        std::cout << "\nM=" << m << " median_us=" << us[rounds/2]
                  << " min_us=" << us.front() << " max_us=" << us.back() << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "CUDA head: " << e.what() << '\n';
    return 1;
}
