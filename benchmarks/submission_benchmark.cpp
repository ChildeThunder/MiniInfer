// 对比三种提交方式。每个客户端最多保留一个在途请求，谁先完成就由谁继续发。
// 不按全局提交顺序逐个 get()，否则后完成的 A 会掩盖先完成的 B。
#include "mini_infer/async_backend.hpp"
#include "mini_infer/trt_backend.hpp"
#include <nvtx3/nvToolsExt.h>
#include <array>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

namespace {
using namespace mini_infer;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

struct Sample {
    int key{};
    double submit_ms{}, latency_ms{};
    Tensor output;
};

SubmissionMode mode(const std::string& s) {
    if (s == "base") return SubmissionMode::EventLoop;
    if (s == "direct") return SubmissionMode::Direct;
    if (s == "dispatched") return SubmissionMode::Dispatched;
    if (s == "direct_plus") return SubmissionMode::DirectPlus;
    if (s == "dispatched_plus") return SubmissionMode::DispatchedPlus;
    throw std::invalid_argument("Use base, direct, dispatched, direct_plus or dispatched_plus");
}

Tensor batch16(const Tensor& a, const Tensor& b) {
    Tensor t{{16,3,224,224}, {}};
    t.data.reserve(16*a.data.size());
    for (int row = 0; row < 16; ++row) {
        const auto& x = row % 2 ? b : a;
        t.data.insert(t.data.end(), x.data.begin(), x.data.end());
    }
    return t;
}
}

int main(int argc, char** argv) try {
    using namespace mini_infer;
    if (argc != 8) throw std::invalid_argument(
        "Usage: mini_infer_submission_bench ENGINE A.bin B.bin MODE 1|16|mix WARMUP_PER_CLIENT N_PER_CLIENT");
    AsyncOptions options;
    options.mode = mode(argv[4]);
    const std::string workload = argv[5];
    const int warm = std::stoi(argv[6]), count = std::stoi(argv[7]);
    if ((workload != "1" && workload != "16" && workload != "mix") ||
        warm < 0 || count < 2 || count%2 != 0)
        throw std::invalid_argument("Use 1, 16 or mix, non-negative warmup and positive even count");
    auto a = read_tensor(argv[2], {1,3,224,224});
    auto b = read_tensor(argv[3], {1,3,224,224});
    std::array<Tensor,4> x = {a, b, batch16(a,b), batch16(b,a)};
    std::array<Tensor,4> reference;
    {
        TensorRTBackend sync(argv[1]);
        for (int j = 0; j < 4; ++j) reference[j] = sync.infer(x[j]);
        if (reference[0].data == reference[1].data || reference[2].data == reference[3].data)
            throw std::runtime_error("Need different samples");
    }
    AsyncBackend backend(argv[1], options);
    auto key = [&](int client, int i) {
        // 混合负载的两个客户端从不同批量开始，随后各自交替。请求之间没有同步屏障。
        bool big = workload == "16" || (workload == "mix" && (client+i)%2);
        return (big ? 2 : 0) + client;
    };
    std::array<std::vector<Sample>,2> results;
    for (auto& r : results) r.resize(count);
    std::array<std::promise<void>,2> warmed;
    std::array<std::future<void>,2> threads;
    // 只在预热结束时同时放行两个客户端。异常时先销毁信号，避免工作线程等不到开始通知。
    std::promise<void> start;
    auto go = start.get_future().share();
    for (int c = 0; c < 2; ++c) {
        threads[c] = std::async(std::launch::async, [&,c,go] {
            try {
                for (int i = 0; i < warm; ++i)
                    (void)backend.submit(x[key(c,i)]).get();
                warmed[c].set_value();
            } catch (...) {
                warmed[c].set_exception(std::current_exception());
                return;
            }
            go.get();
            for (int i = 0; i < count; ++i) {
                auto& s = results[c][i];
                s.key = key(c,i);
                const auto t0 = Clock::now();
                auto future = backend.submit(x[s.key]);
                const auto t1 = Clock::now();
                s.output = future.get();
                const auto t2 = Clock::now();
                s.submit_ms = Ms(t1-t0).count();
                s.latency_ms = Ms(t2-t0).count();
            }
        });
    }
    for (auto& w : warmed) w.get_future().get();
    nvtxRangePushA("measurement");
    const auto cpu = std::clock();
    const auto begin = Clock::now();
    start.set_value();
    for (auto& t : threads) t.get();
    const auto wall = std::chrono::duration<double>(Clock::now()-begin).count();
    const double cpu_s = double(std::clock()-cpu)/CLOCKS_PER_SEC;
    nvtxRangePop();
    backend.shutdown();

    // 比较全部输出放到计时之后，计时区间内也不打印日志或写 CSV。
    int images = 0;
    std::cout << "client,iteration,batch,submit_ms,latency_ms\n" << std::setprecision(12);
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < count; ++i) {
            const auto& s = results[c][i];
            const auto& ref = reference[s.key];
            if (ref.shape != s.output.shape || ref.data != s.output.data)
                throw std::runtime_error("Output mismatch");
            const auto n = x[s.key].shape[0];
            images += static_cast<int>(n);
            std::cout << c << ',' << i << ',' << n << ',' << s.submit_ms << ',' << s.latency_ms << '\n';
        }
    }
    std::cerr << std::setprecision(12) << "mode=" << argv[4] << " load=" << workload
              << " count=" << 2*count << " images=" << images << " wall_s=" << wall
              << " cpu_s=" << cpu_s << " verified=1\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
