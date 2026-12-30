#include "mini_infer/trt_backend.hpp"
#include "mini_infer/cuda_utils.hpp"
#include "trt_unit.hpp"
#include <NvInfer.h>
#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mini_infer {
namespace {
// TensorRT 通过 ILogger::log 回调输出日志。严重程度越高，枚举值越小，因此用 <= 筛选警告和错误。
class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "[TensorRT] %s\n", msg);
    }
};
template<class T>
std::unique_ptr<T> checked_ptr(T* p, const char* op) {
    if (!p) throw std::runtime_error(std::string("TensorRT failed: ") + op);
    return std::unique_ptr<T>(p);
}
std::vector<char> read_engine(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open engine: " + path);
    auto end = f.tellg();
    if (end <= 0 || end > std::numeric_limits<std::streamsize>::max())
        throw std::runtime_error("Invalid engine file size: " + path);
    std::vector<char> bytes(static_cast<std::size_t>(end));
    f.seekg(0);
    if (!f.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("Cannot read engine: " + path);
    return bytes;
}
Shape to_shape(const nvinfer1::Dims& dims, bool declaration = false) {
    // Dims 的 nbDims 表示维数，d 的前 nbDims 项是各维大小。
    if (dims.nbDims < 0 || dims.nbDims > nvinfer1::Dims::MAX_DIMS)
        throw std::runtime_error("Invalid TensorRT rank");
    Shape shape(dims.d, dims.d + dims.nbDims);
    // 只允许 Engine 声明中第 0 维为 -1。实际形状仍须完整通过正数及溢出检查。
    if (declaration && !shape.empty() && shape.front() == -1)
        (void)tensor_bytes(Shape(shape.begin() + 1, shape.end()));
    else
        (void)tensor_bytes(shape);
    return shape;
}
BatchProfile read_profile(const nvinfer1::ICudaEngine& engine, const TensorDesc& input) {
    using Selector = nvinfer1::OptProfileSelector;
    auto batch = [&](Selector which) {
        const auto shape = to_shape(engine.getProfileShape(input.name.c_str(), 0, which));
        if (shape.size() != input.shape.size()
            || !std::equal(shape.begin() + 1, shape.end(), input.shape.begin() + 1))
            throw std::runtime_error("Only the leading batch dimension may vary");
        return shape.front();
    };
    BatchProfile profile{batch(Selector::kMIN), batch(Selector::kOPT), batch(Selector::kMAX)};
    if (profile.min > profile.opt || profile.opt > profile.max)
        throw std::runtime_error("Invalid TensorRT batch profile");
    return profile;
}

void check_linear_strides(const nvinfer1::Dims& strides, const Shape& shape) {
    if (strides.nbDims != static_cast<int>(shape.size()))
        throw std::runtime_error("Invalid tensor strides");
    std::size_t expected = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
        auto j = i - 1;
        if (strides.d[j] <= 0 || (shape[j] > 1 && static_cast<std::uint64_t>(strides.d[j]) != expected))
            throw std::runtime_error("Only contiguous linear I/O is supported");
        expected *= static_cast<std::size_t>(shape[j]); // 前面已检查过总元素数是否溢出。
    }
}
}
namespace detail {
struct TrtModel {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;

    explicit TrtModel(const std::string& path) {
        // 创建 TensorRT 运行时，并注册日志回调。
        runtime = checked_ptr(nvinfer1::createInferRuntime(logger), "createInferRuntime");
        {
            const auto bytes = read_engine(path);
            // 从内存中的序列化数据恢复已构建的推理引擎。
            engine = checked_ptr(runtime->deserializeCudaEngine(bytes.data(), bytes.size()), "deserializeCudaEngine");
        }
    }
};

// 按声明顺序先创建流，再加载引擎。其他执行单元复用同一份模型。
TrtUnit::TrtUnit(const std::string& path, HostMemory memory)
    : model(std::make_shared<TrtModel>(path)), pool(memory) {
    initialize();
}

TrtUnit::TrtUnit(std::shared_ptr<TrtModel> shared)
    : model(std::move(shared)), pool(HostMemory::Pinned) {
    initialize();
}

void TrtUnit::initialize() {
    const auto& engine = model->engine;
    // 从引擎创建可复用的执行上下文，保存推理所需的运行状态和张量地址。
    context = checked_ptr(engine->createExecutionContext(), "createExecutionContext");
    if (engine->getNbOptimizationProfiles() > 1)
        throw std::runtime_error("MiniInfer supports one optimization profile");
    int inputs = 0, outputs = 0;
    // 遍历引擎的所有输入和输出，按索引取名，后续查询和绑定都使用张量名。
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        auto name = engine->getIOTensorName(i);
        if (!name) throw std::runtime_error("Invalid I/O tensor name");
        if (engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||        // 只支持 FP32 元素
            engine->getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE || // 缓冲区须位于显存
            engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR ||     // 只支持线性布局
            engine->isShapeInferenceIO(name))                                       // 排除形状推断所用的输入和输出
            throw std::runtime_error(std::string("Unsupported I/O tensor: ") + name);
        auto shape = to_shape(engine->getTensorShape(name), true);
        // 按引擎声明的方向区分输入和输出，不依赖枚举顺序。
        auto mode = engine->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            in = {name, shape, DType::Float32, IOMode::Input}; ++inputs;
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            out = {name, shape, DType::Float32, IOMode::Output}; ++outputs;
        } else throw std::runtime_error("Unknown tensor I/O mode");
    }
    if (inputs != 1 || outputs != 1) throw std::runtime_error("Expected one input and one output");
    const bool dynamic = !in.shape.empty() && in.shape.front() == -1;
    if (dynamic != (!out.shape.empty() && out.shape.front() == -1))
        throw std::runtime_error("Input and output must share the batch dimension");

    Shape initial = in.shape;
    if (dynamic) {
        // 单个执行上下文使用默认 Profile 0，从最小批次开始，按需扩容。
        in.batch = out.batch = read_profile(*engine, in);
        initial[0] = in.batch->min;
    }
    prepare(initial);
    (void)acquire(); // 初始分配和地址绑定仍在构造时完成。
}

std::shared_ptr<detail::BufferSlot> TrtUnit::acquire() {
    // 输入形状决定实际用量，缓冲池决定放在哪个槽。只有设备地址变化时才需要重新告诉 TensorRT。
    auto [slot, changed] = pool.acquire(input_bytes, output_bytes);
    if (changed) {
        if (!context->setTensorAddress(in.name.c_str(), slot->device_input.data()) ||
            !context->setTensorAddress(out.name.c_str(), slot->device_output.data())) {
            usable = false; // 部分绑定成功也不能继续提交推理。
            throw std::runtime_error("TensorRT failed to bind I/O buffers");
        }
        ++info.binding_count;
    }
    info = {slot->device_input.bytes(), slot->device_output.bytes(), input_bytes,
            output_bytes, pool.allocations(), info.binding_count};
    return slot;
}

void TrtUnit::prepare(const Shape& shape) {
    // 设置或校验形状失败后，下一次不能命中旧形状缓存。
    active_input.clear();
    if (in.batch) {
        auto dims = model->engine->getTensorShape(in.name.c_str());
        dims.d[0] = shape[0];
        check_trt(context->setInputShape(in.name.c_str(), dims), "setInputShape");
    }
    if (to_shape(context->getTensorShape(in.name.c_str())) != shape)
        throw std::runtime_error("Unexpected execution input shape");
    auto result = to_shape(context->getTensorShape(out.name.c_str()));
    if (!out.accepts(result) || (in.batch && result[0] != shape[0]))
        throw std::runtime_error("Unexpected execution output shape");
    check_linear_strides(context->getTensorStrides(in.name.c_str()), shape);
    check_linear_strides(context->getTensorStrides(out.name.c_str()), result);

    // 例如容量能放 16 张，本次只推理 2 张，传输长度仍然按 2 张的实际形状计算。
    input_bytes = tensor_bytes(shape);
    output_bytes = tensor_bytes(result);
    active_output = std::move(result);
    active_input = shape;
}

TrtUnit::~TrtUnit() noexcept {
    cleanup_cuda(cudaStreamSynchronize(stream.get()), "final stream synchronization");
}

void TrtUnit::stage_input(const Tensor& input) {
    if (active_slot) throw std::logic_error("Unit still running");
    if (!usable) throw std::runtime_error("Backend unusable after GPU execution failure");
    // 在更改 Context 或申请显存之前拒绝越界批次、错维度及数据长度不符的输入。
    if (!in.accepts(input.shape) || input.data.size() != tensor_numel(input.shape))
        throw std::invalid_argument("Input shape outside profile or data size mismatch");
    if (input.shape != active_input) prepare(input.shape);
    // 形状相同也要重新借槽。上一次的视图可能仍然有效。
    active_slot = acquire();
    // 异步路径中的第二次 CPU 复制：从请求副本写入本单元的锁页主机内存。下一步 upload 才开始 H2D。
    std::copy(input.data.begin(), input.data.end(), active_slot->host_input.data());
}

// 向当前流提交主机到显存的传输。异步路径使用锁页内存，另一个流的计算有机会与本次传输重叠。
void TrtUnit::upload() {
    check_cuda(cudaMemcpyAsync(active_slot->device_input.data(), active_slot->host_input.data(),
                               input_bytes, cudaMemcpyHostToDevice, stream.get()), "H2D");
}

void TrtUnit::compute() {
    // CPU 在这里请 TensorRT 把推理工作排到指定流。返回 true 表示提交成功，读取输出还要等流完成。
    // 同一流里的推理依赖本请求的 H2D。另一条流的 H2D 不需要占用执行计算内核的 SM。
    check_trt(context->enqueueV3(stream.get()), "enqueueV3");
}

// 把 D2H 排在本流推理之后。CPU 可以提前提交这条命令，实际回传必须等本流输出就绪。
void TrtUnit::download() {
    check_cuda(cudaMemcpyAsync(active_slot->host_output.data(), active_slot->device_output.data(),
                               output_bytes, cudaMemcpyDeviceToHost, stream.get()), "D2H");
}

void TrtUnit::fail_submission() noexcept {
    usable = false;
    cleanup_cuda(cudaStreamSynchronize(stream.get()), "synchronize after inference failure");
}

// 单请求路径。一次把本请求的三步都提交完，中间不会回到队列找 B。
// 同一调度线程连续调用时，先提交完 A 的三步再提交 B。两个工作线程分别调用时，双方的提交可以交错。
void TrtUnit::enqueue(const Tensor& input, InferenceEvents* events) {
    stage_input(input);
    using Clock = InferenceEvents::HostTimeline::Clock;
    auto* host = events && events->host ? &*events->host : nullptr;
    if (host) host->prepared = Clock::now();
    auto s = stream.get();
    try {
        if (events) events->start.record(s);
        upload();
        if (events) events->after_h2d.record(s);
        if (host) host->h2d_submitted = Clock::now();
        compute();
        if (events) events->after_compute.record(s);
        if (host) host->compute_submitted = Clock::now();
        download();
        if (events) events->after_d2h.record(s);
        if (host) host->d2h_submitted = Clock::now();
    } catch (...) {
        fail_submission();
        throw;
    }
}

// 成对路径（顺序 3）。先排两次 H2D，让 B 的输入传输不必排在 A 的回传命令后面。
// 下面六行表示调度线程的调用顺序。两次上传可依次执行，B 上传时 A 已有机会开始计算。
void TrtUnit::enqueue_pair(TrtUnit& a, const Tensor& x, TrtUnit& b, const Tensor& y) {
    // 先准备两份独立的锁页输入，避免在两个 H2D 之间扩容或复制大块 CPU 数据。
    a.stage_input(x);
    b.stage_input(y);
    try {
        a.upload();
        b.upload();
        a.compute();
        b.compute();
        a.download();
        b.download();
    } catch (...) {
        // 任一步失败时，两条流都可能已有操作在使用各自的槽。
        a.fail_submission();
        b.fail_submission();
        throw;
    }
}

std::shared_ptr<BufferSlot> TrtUnit::finish_slot() {
    if (!active_slot || !usable) throw std::logic_error("No valid pending inference");
    // 收尾时只同步当前单元的流。成功后 D2H 已完成，调用者才能读取主机输出。
    auto status = cudaStreamSynchronize(stream.get());
    if (status != cudaSuccess) {
        usable = false;
        check_cuda(status, "cudaStreamSynchronize");
    }
    return std::move(active_slot);
}

Tensor TrtUnit::finish(InferenceEvents* events) {
    auto slot = finish_slot();
    // finish_slot 已等待该流完成。后续构造独立的 CPU Tensor 计入结果阶段。
    if (events && events->host)
        events->host->synchronized = InferenceEvents::HostTimeline::Clock::now();
    const float* first = slot->host_output.data();
    return Tensor{active_output, {first, first + output_bytes / sizeof(float)}};
}
} // namespace detail

struct TensorRTBackend::Impl : detail::TrtUnit {
    using TrtUnit::TrtUnit;
    Tensor infer(const Tensor& input, InferenceEvents* events) {
        enqueue(input, events);
        return finish(events);
    }
};

TensorRTBackend::TensorRTBackend(const std::string& path, HostMemory memory)
    : impl_(std::make_unique<Impl>(path, memory)) {}
TensorRTBackend::~TensorRTBackend() = default;
Tensor TensorRTBackend::infer(const Tensor& input) { return impl_->infer(input, nullptr); }
Tensor TensorRTBackend::infer_with_events(const Tensor& input, InferenceEvents& events) {
    return impl_->infer(input, &events);
}
TensorView TensorRTBackend::infer_view(const Tensor& input) {
    impl_->enqueue(input);
    auto slot = impl_->finish_slot();
    // shared_ptr 的别名构造。读取地址是主机输出，管理的对象是整个槽。
    std::shared_ptr<const float> data(slot, slot->host_output.data());
    return TensorView{impl_->active_output, std::move(data)};
}
IoBufferInfo TensorRTBackend::buffer_info() const noexcept { return impl_->info; }
const TensorDesc& TensorRTBackend::input_desc() const { return impl_->in; }
const TensorDesc& TensorRTBackend::output_desc() const { return impl_->out; }
}
