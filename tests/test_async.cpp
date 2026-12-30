#include "mini_infer/async_backend.hpp"
#include "mini_infer/trt_backend.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <thread>

using namespace mini_infer;
using namespace std::chrono_literals;
namespace {
void check(std::future<Tensor>& f, const Tensor& ref) {
    if (f.wait_for(10s) != std::future_status::ready)
        throw std::runtime_error("No result after 10s");
    auto y = f.get();
    if (y.shape != ref.shape || y.data != ref.data)
        throw std::runtime_error("Result mismatch");
}
void reject(AsyncBackend& backend, const Tensor& x) {
    try { (void)backend.submit(x); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid input accepted");
}
}

int main(int argc, char** argv) try {
    if (argc != 4 && argc != 5) throw std::invalid_argument("Usage: test_async ENGINE A.bin B.bin [direct|dispatched|direct_plus|dispatched_plus]");
    AsyncOptions defaults;
    if (defaults.mode != SubmissionMode::Dispatched) throw std::logic_error("Expected B as default");
    // 无模式参数的历史 async_inference 测试覆盖原版。async_dispatched 验证默认值。
    if (argc == 4) defaults.mode = SubmissionMode::EventLoop;
    if (argc == 5) {
        const std::string mode = argv[4];
        if (mode == "direct") defaults.mode = SubmissionMode::Direct;
        else if (mode == "dispatched") { /* 沿用默认的 B */ }
        else if (mode == "direct_plus") defaults.mode = SubmissionMode::DirectPlus;
        else if (mode == "dispatched_plus") defaults.mode = SubmissionMode::DispatchedPlus;
        else throw std::invalid_argument("Invalid submission mode");
    }
    auto a = read_tensor(argv[2], {1,3,224,224});
    auto b = read_tensor(argv[3], {1,3,224,224});
    const bool dynamic = [&] {
        TensorRTBackend sync(argv[1]);
        return sync.input_desc().batch.has_value();
    }();
    std::vector<Tensor> inputs{a,b}, refs;
    if (dynamic) {
        for (int n : {16,2,4,8,3,5,6,7,9,10,11,12,13,14,15}) {
            Tensor x{{n,3,224,224}, {}};
            x.data.reserve(a.data.size()*n);
            for (int i = 0; i < n; ++i) {
                auto& sample = i%2 ? b.data : a.data;
                x.data.insert(x.data.end(), sample.begin(), sample.end());
            }
            inputs.push_back(std::move(x));
        }
    }
    {
        TensorRTBackend sync(argv[1]);
        for (const auto& x : inputs) refs.push_back(sync.infer(x));
    }
    if (refs[0].data == refs[1].data) throw std::runtime_error("Need distinct test samples");
    {
        AsyncBackend backend(argv[1], defaults);
        reject(backend, {{17,3,224,224},{}});
        reject(backend, {{1,3,224,224},{1}});
        auto first = backend.submit(a);
        a = {};
        auto second = backend.submit(b);
        check(second, refs[1]);
        check(first, refs[0]);
        std::cout << "selected mode, invalid input recovery, input lifetime PASS\n";
    }
    std::vector<std::future<Tensor>> pending;
    {
        AsyncBackend backend(argv[1], {2,2,3s,defaults.mode});
        for (const auto& x : inputs) pending.push_back(backend.submit(x));
        backend.shutdown();
        backend.shutdown();
        try {
            (void)backend.submit(b);
            throw std::runtime_error("Accepted after shutdown");
        } catch (const QueueClosed&) {}
    }
    for (std::size_t i = pending.size(); i > 0; --i) check(pending[i-1], refs[i-1]);
    std::cout << inputs.size() << " cases, reverse get, drain and shutdown PASS\n";

    AsyncBackend backend(argv[1], {2,2,3s,defaults.mode});
    std::vector<std::future<void>> jobs;
    for (int producer = 0; producer < 4; ++producer) {
        jobs.push_back(std::async(std::launch::async, [&,producer] {
            for (int j = 0; j < 16; ++j) {
                std::size_t i = (j + producer) % inputs.size();
                auto f = backend.submit(inputs[i]);
                check(f, refs[i]);
            }
        }));
    }
    for (auto& job : jobs) job.get();
    std::cout << "4 producers, 64 outputs identical to synchronous results PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
