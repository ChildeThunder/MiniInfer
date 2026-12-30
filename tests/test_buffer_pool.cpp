#include "mini_infer/cuda_utils.hpp"
#include "mini_infer/trt_backend.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>

using namespace mini_infer;

namespace {
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

Tensor repeat(const Tensor& x, int n) {
    Tensor batch{{n,3,224,224}, {}};
    batch.data.reserve(n * x.data.size());
    for (int i = 0; i < n; ++i)
        batch.data.insert(batch.data.end(), x.data.begin(), x.data.end());
    return batch;
}

void compare(const TensorView& view, const Tensor& ref) {
    require(view.shape() == ref.shape, "Wrong view shape");
    require(std::equal(ref.data.begin(), ref.data.end(), view.data()), "Changed result view");
}

void expect_busy(TensorRTBackend& backend, const Tensor& x) {
    try {
        (void)backend.infer(x);
    } catch (const BufferPoolExhausted&) {
        return;
    }
    throw std::runtime_error("Expected pool exhaustion");
}

// 有效的同一个 CPU 数组，顺序写入两次。只模拟复用，绝不读取已释放的指针。
void demonstrate_overwrite(const Tensor& a, const Tensor& b) {
    require(a.data.size() == 1000 && b.data.size() == 1000, "Expected single predictions");
    auto host_output = a.data;
    const float* result_a = host_output.data();
    std::size_t k = 0;
    for (std::size_t i = 1; i < host_output.size(); ++i)
        if (std::abs(a.data[i]-b.data[i]) > std::abs(a.data[k]-b.data[k])) k = i;
    const auto before = result_a[k];
    std::copy(b.data.begin(), b.data.end(), host_output.begin());
    require(before != result_a[k] && result_a[k] == b.data[k], "Need distinct test data");
    std::cout << "CPU alias simulation, index=" << k << " A_before=" << before
              << " A_after=" << result_a[k] << " B=" << b.data[k] << '\n';
}

void run(const char* engine, const Tensor& a, const Tensor& b, HostMemory mode) {
    const bool pinned = mode == HostMemory::Pinned;
    std::cout << (pinned ? "pinned" : "pageable") << '\n';
    std::optional<TensorView> survivor;
    Tensor ref_a, ref_b;
    {
        TensorRTBackend backend(engine, mode);
        ref_a = backend.infer(a);
        ref_b = backend.infer(b);
        // 两种主机内存都要验证计时不改变结果，复用事件后也不能读到上一轮时间。
        InferenceEvents events;
        require(backend.infer_with_events(a, events).data == ref_a.data && !events.host,
                "Unexpected output or host timing in event-only mode");
        events.host.emplace();
        for (const auto* x : {&b, &a}) {
            using Clock = InferenceEvents::HostTimeline::Clock;
            const auto start = Clock::now();
            const auto result = backend.infer_with_events(*x, events);
            const auto end = Clock::now();
            const auto& h = *events.host;
            require(start <= h.prepared && h.prepared <= h.h2d_submitted &&
                    h.h2d_submitted <= h.compute_submitted && h.compute_submitted <= h.d2h_submitted &&
                    h.d2h_submitted <= h.synchronized && h.synchronized <= end, "Invalid host timeline");
            require(result.data == (x == &a ? ref_a.data : ref_b.data), "Stage timing changed result");
        }
        if (pinned) demonstrate_overwrite(ref_a, ref_b);
        {
            auto first = backend.infer_view(a);
            cudaPointerAttributes attr{};
            check_cuda(cudaPointerGetAttributes(&attr, first.data()), "host output attributes");
            require(attr.type == (pinned ? cudaMemoryTypeHost : cudaMemoryTypeUnregistered),
                    "Unexpected host output memory");
            survivor = first;
        }
        {
            auto second = backend.infer_view(b);
            require(survivor->data() != second.data(), "Two active views sharing memory");
            expect_busy(backend, repeat(a, 2));
            compare(*survivor, ref_a);
            compare(second, ref_b);
            std::cout << "live CPU views, A[0]=" << survivor->data()[0]
                      << " B[0]=" << second.data()[0] << " exhausted PASS\n";
        }
        auto recovered = backend.infer(repeat(a, 2));
        require(recovered.shape == Shape{2,1000}, "Failed to recover after busy");
        compare(*survivor, ref_a);
        require(backend.infer(b).data == ref_b.data, "Bad subsequent result");
    }
    compare(*survivor, ref_a);
    survivor.reset();
    std::cout << "copied view, growth, recovery, view outliving backend PASS\n";

    TensorRTBackend backend(engine, mode);
    const auto x4 = repeat(a, 4), x16 = repeat(b, 16), x2 = repeat(a, 2), y2 = repeat(b, 2);
    const auto ref2 = backend.infer(y2), ref2a = backend.infer(x2);
    {
        auto small = backend.infer_view(x4);
        auto large = backend.infer_view(x16);
        require(small.shape()[0] == 4 && large.shape()[0] == 16, "Invalid initial slots");
    }
    const auto initial = backend.buffer_info();
    require(initial.input_capacity_bytes == tensor_bytes(x16.shape), "Initial binding must be 16");
    auto check_slot = [&](const Tensor& capacity, const Tensor& request, std::size_t rebinds) {
        const auto info = backend.buffer_info();
        require(info.slot_allocations == initial.slot_allocations &&
                info.binding_count == initial.binding_count + rebinds,
                "Unexpected allocation or binding count");
        require(info.input_capacity_bytes == tensor_bytes(capacity.shape) &&
                info.output_capacity_bytes == 4000 * std::size_t(capacity.shape[0]) &&
                info.input_bytes == tensor_bytes(request.shape) &&
                info.output_bytes == 4000 * std::size_t(request.shape[0]),
                "Wrong selected capacity or active bytes");
        std::cout << "N=" << request.shape[0] << " capacity=" << capacity.shape[0]
                  << " new_slots=0 cumulative_rebinds=" << rebinds << " PASS\n";
    };
    {
        // 两槽均可用，先借足够小的 4，保留大槽。
        auto small = backend.infer_view(x2);
        check_slot(x4, x2, 1);
        {
            // 同样 N=2，4 被占用时改用 16。两份结果必须独立。
            auto large = backend.infer_view(y2);
            check_slot(x16, y2, 2);
            compare(large, ref2);
            compare(small, ref2a);
            expect_busy(backend, x2);
        }
        compare(small, ref2a);
    }
    // 两槽重新空闲。精确匹配 4 后再来一个小请求，继续用 4。
    (void)backend.infer(x4);
    check_slot(x4, x4, 3);
    require(backend.infer(x2).data == ref2a.data, "Incorrect reused output");
    check_slot(x4, x2, 3);
    // 当前小槽空闲但放不下，已有大槽必须优先于扩容。
    const auto x8 = repeat(b, 8);
    (void)backend.infer(x8);
    check_slot(x16, x8, 4);
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("Usage: test_buffer_pool DYNAMIC_ENGINE A.bin B.bin");
    const auto a = read_tensor(argv[2], {1,3,224,224});
    const auto b = read_tensor(argv[3], {1,3,224,224});
    run(argv[1], a, b, HostMemory::Pinned);
    run(argv[1], a, b, HostMemory::Pageable);
    std::cout << "BufferPool PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
