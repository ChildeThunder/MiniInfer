#include "mini_infer/async_backend.hpp"
#include "mini_infer/trt_backend.hpp"
#include <nvtx3/nvToolsExt.h>
#include <chrono>
#include <cmath>
#include <ctime>
#include <deque>
#include <iomanip>
#include <iostream>

using namespace mini_infer;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
    if (argc != 6) throw std::invalid_argument("Usage: mini_infer_async_bench ENGINE INPUT UNITS WARMUP REQUESTS (0 units = sync)");
    const int units = std::stoi(argv[3]), warmup = std::stoi(argv[4]), count = std::stoi(argv[5]);
    if (units < 0 || units > 2 || warmup < 0 || count < 1) throw std::invalid_argument("Bad benchmark options");

    std::unique_ptr<TensorRTBackend> sync;
    std::unique_ptr<AsyncBackend> async;
    if (!units) sync = std::make_unique<TensorRTBackend>(argv[1]);
    else async = std::make_unique<AsyncBackend>(argv[1], AsyncOptions{
        std::size_t(units), 2, std::chrono::milliseconds(5000), SubmissionMode::EventLoop});  // 保持第 32 课原始基线
    const TensorDesc desc{"input", {-1,3,224,224}, DType::Float32, IOMode::Input, BatchProfile{1,4,16}};
    const auto x = read_input_tensor(argv[2], desc);
    double checksum = 0;
    auto consume = [&](const Tensor& out) {
        if (out.data.size() != std::size_t(x.shape[0])*1000)
            throw std::runtime_error("Unexpected output size");
        checksum += out.data.front();
    };
    auto run = [&](int total) {
        if (sync) {
            for (int i = 0; i < total; ++i) consume(sync->infer(x));
            return;
        }
        // Both async modes use the same window of at most three outstanding requests.
        std::deque<std::future<Tensor>> pending;
        auto get = [&] {
            consume(pending.front().get());
            pending.pop_front();
        };
        for (int i = 0; i < total; ++i) {
            pending.emplace_back(async->submit(x));
            if (pending.size() == 3) get();
        }
        while (!pending.empty()) get();
    };

    run(warmup);
    checksum = 0;
    nvtxRangePushA("measurement");
    const auto cpu0 = std::clock();
    const auto t0 = Clock::now();
    run(count);
    const auto elapsed = std::chrono::duration<double>(Clock::now() - t0).count();
    const double cpu = double(std::clock()-cpu0) / CLOCKS_PER_SEC;
    nvtxRangePop();
    if (!std::isfinite(checksum) || elapsed <= 0) throw std::runtime_error("Invalid measurement");
    std::cout << std::setprecision(12) << "units=" << units << " n=" << x.shape.front()
              << " count=" << count << " wall_s=" << elapsed << " process_cpu_s=" << cpu
              << " images_s=" << count*x.shape.front()/elapsed << " checksum=" << checksum << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
