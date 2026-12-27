#include "mini_infer/cuda_utils.hpp"
#include "mini_infer/trt_backend.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct Options {
    std::size_t warmup = 100;
    std::size_t iterations = 1000;
    bool events = false;
    bool csv = false;
    mini_infer::HostMemory memory = mini_infer::HostMemory::Pinned;
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 3; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--events") {
            options.events = true;
        } else if (flag == "--pageable") {
            options.memory = mini_infer::HostMemory::Pageable;
        } else if (flag == "--csv") {
            options.csv = true;
        } else if (flag == "--warmup" || flag == "--iterations") {
            if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(flag));
            const std::string_view text = argv[i];
            auto& count = flag == "--warmup" ? options.warmup : options.iterations;
            const char* end = text.data() + text.size();
            auto result = std::from_chars(text.data(), end, count);
            if (result.ec != std::errc{} || result.ptr != end) {
                throw std::invalid_argument("Invalid count for " + std::string(flag));
            }
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(flag));
        }
    }
    if (options.iterations == 0) throw std::invalid_argument("--iterations must be positive");
    return options;
}

struct Sample {
    double host_ms = 0;
    double h2d_ms = 0;
    double compute_ms = 0;
    double d2h_ms = 0;
    double stream_ms = 0;
};

void print_stats(std::ostream& out, const std::vector<Sample>& samples,
                 const char* name, double Sample::*field) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) values.push_back(sample.*field);
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    std::sort(values.begin(), values.end());

    // nearest rank 从 1 开始，vector 下标从 0 开始。
    auto percentile = [&](double p) {
        const auto rank = static_cast<std::size_t>(std::ceil(p * values.size()));
        return values[rank - 1];
    };
    out << name << " mean=" << mean << " p50=" << percentile(0.50)
        << " p95=" << percentile(0.95) << " p99=" << percentile(0.99) << '\n';
}

void write_csv(const std::vector<Sample>& samples, bool events) {
    std::cout << "iteration,host_ms";
    if (events) std::cout << ",h2d_ms,compute_ms,d2h_ms,stream_ms";
    std::cout << '\n' << std::fixed << std::setprecision(9);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto& sample = samples[i];
        std::cout << i + 1 << ',' << sample.host_ms;
        if (events) {
            std::cout << ',' << sample.h2d_ms << ',' << sample.compute_ms
                      << ',' << sample.d2h_ms << ',' << sample.stream_ms;
        }
        std::cout << '\n';
    }
    std::cout.flush();
    if (!std::cout) throw std::runtime_error("Could not write benchmark CSV");
}

void run(const char* engine_path, const char* input_path, const Options& options) {
    mini_infer::TensorRTBackend backend(engine_path, options.memory);
    const auto input = mini_infer::read_input_tensor(input_path, backend.input_desc());
    std::optional<mini_infer::InferenceEvents> events;
    if (options.events) events.emplace();
    std::vector<Sample> samples(options.iterations);

    auto infer = [&] {
        if (events) return backend.infer_with_events(input, *events);
        return backend.infer(input);
    };
    for (std::size_t i = 0; i < options.warmup; ++i) infer();

    // 外层计时覆盖整个正式循环，内层计时到返回结果构造完成为止。
    const auto wall_start = Clock::now();
    for (auto& sample : samples) {
        const auto start = Clock::now();
        const auto output = infer();
        const auto end = Clock::now();
        sample.host_ms = Milliseconds(end - start).count();

        // infer 内部的流同步已经完成。下一轮 record 前读取本轮四个区间。
        if (events) {
            sample.h2d_ms = events->after_h2d.elapsed_ms_since(events->start);
            sample.compute_ms = events->after_compute.elapsed_ms_since(events->after_h2d);
            sample.d2h_ms = events->after_d2h.elapsed_ms_since(events->after_compute);
            sample.stream_ms = events->after_d2h.elapsed_ms_since(events->start);
        }
    }
    const auto wall_end = Clock::now();
    const double seconds = std::chrono::duration<double>(wall_end - wall_start).count();
    if (seconds <= 0) throw std::runtime_error("Invalid benchmark duration");

    // 统计、格式化和磁盘写入都在计时结束后进行。
    auto& out = options.csv ? std::cerr : std::cout;
    out << std::fixed << std::setprecision(9)
        << "mode=" << (events ? "events" : "baseline") << " warmup=" << options.warmup
        << " iterations=" << samples.size() << " wall_s=" << seconds
        << " requests_per_s=" << samples.size() / seconds
        << " host_memory=" << (options.memory == mini_infer::HostMemory::Pinned ? "pinned" : "pageable") << '\n';
    if (backend.input_desc().batch) {
        out << "batch=" << input.shape[0] << " samples_per_s="
            << samples.size() / seconds * input.shape[0] << '\n';
    }
    print_stats(out, samples, "host_ms", &Sample::host_ms);
    if (events) {
        print_stats(out, samples, "h2d_ms", &Sample::h2d_ms);
        print_stats(out, samples, "compute_ms", &Sample::compute_ms);
        print_stats(out, samples, "d2h_ms", &Sample::d2h_ms);
        print_stats(out, samples, "stream_ms", &Sample::stream_ms);
    }
    if (options.csv) write_csv(samples, options.events);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: mini_infer_bench ENGINE INPUT [--warmup N] [--iterations N]"
                     " [--events] [--csv] [--pageable]\n";
        return 2;
    }
    try {
        run(argv[1], argv[2], parse_options(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
