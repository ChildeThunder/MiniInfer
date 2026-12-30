# MiniInfer

基于 **C++17、TensorRT 和 CUDA** 的单卡推理运行时。以 ResNet-18 为例，覆盖从 PyTorch 导出 ONNX、构建 TensorRT 引擎，到动态批量推理、异步调度和数值验证的完整流程。

[架构与代码导读](docs/RUNTIME.md) · [复现与验收清单](docs/REPRODUCE.md) · [Python 依赖版本](requirements-linux-cpu.txt)

## 核心实现

| 模块 | 设计与取舍 |
| --- | --- |
| [TensorRT 后端](src/trt_backend.cpp) | 复用执行上下文和 CUDA 流。批量变化时重新推导输出形状，检查张量步长，按需扩容并更新显存绑定。 |
| [缓冲区池](src/buffer_pool.hpp) | 复用锁页主机内存和显存，从空闲槽中优先选择满足需求的最小容量。`infer()` 返回独立结果，`infer_view()` 省去最后一次 CPU 复制，视图释放前会占用对应槽位。 |
| [异步请求](src/async_backend.cpp) | 两个执行单元共享引擎，各自持有执行上下文、CUDA 流和缓冲区池。默认采用 B，由一个调度线程分发请求，两个工作线程各自提交并收尾，调用方通过 `std::future<Tensor>` 取得结果。 |
| [多线程提交](src/worker_group.cpp) | 可选两个工作线程直接取请求，或由一个调度线程分发。提交时各线程独占上下文和流，不强制等待配对。[A 与 B 的实测](docs/SUBMISSION_MODES.md) |
| [事件驱动回收](src/worker_events.cpp) | A+ 使用独立回收线程，B+ 由调度线程同时监听新请求和完成通知。两者均使用 CUDA 主机回调与 eventfd、epoll。[源码导读和压测方法](docs/COMPLETION_LOOP.md) |
| [CUDA 分类头](src/cuda_head.cu) | 独立实现分块矩阵乘法，在写回时加偏置，再按行计算 Softmax。该模块可单独构建和测试，默认关闭。 |

目前支持单输入、单输出、连续 FP32 I/O，以及静态形状或仅首维动态的单个优化配置。示例输入为 `[N, 3, 224, 224]`，输出为 `[N, 1000]`，动态批量范围为 **1–16**。

## 实测结果

测试环境为 RTX 5070 Ti、WSL2 Ubuntu 24.04、CUDA 13.3、TensorRT 10.16.1.11，C++ 使用 Release 构建。

### FP32 与 FP16 混合精度

同一份静态 ResNet-18 ONNX，Batch 为 1，关闭 TF32，输入输出均为 FP32。每种配置测 6 轮，每轮预热 100 次、正式运行 1,000 次。下表统计同步调用的主机侧延迟，计时期间关闭 CUDA Event 采样。

| 引擎配置 | 平均延迟 | P95 延迟 | 吞吐量 |
| --- | ---: | ---: | ---: |
| FP32 | 1.031 ms | 1.642 ms | 969.50 请求/秒 |
| FP16 混合精度 | 0.558 ms | 1.065 ms | 1,791.94 请求/秒 |

混合精度的平均延迟降低 **45.9%**。测试使用固定种子的随机输入，数值对照仅检查输出差异，未评估 ImageNet 分类准确率。

[性能记录](benchmarks/day29_20261216/performance.log) · [数值对照](benchmarks/day29_20261216/numeric.log) · [统计脚本](benchmarks/day29_20261216/performance.py)

### 双流提交顺序

当两条流都空闲且队列中已有两个请求时，先提交两次 H2D，再提交两次推理，最后提交两次 D2H。只有一个请求时立即执行，无需等待配对。

在两个请求预先就绪、Batch 为 1 的实验里，4 轮测量的每对请求耗时中位数从 **3.050 ms 降至 1.995 ms**，不含排队时间。连续提交时，Batch 为 1 的吞吐量提升 2.81%，Batch 为 16 时下降 0.11%。收益取决于请求到达方式和批量大小。

[对照实验](benchmarks/day32_order3/compare.log) · [执行顺序记录](benchmarks/day32_order3/trace.log) · [回归测试](tests/test_order3.cpp)

### 独立 CUDA 分类头

对于 ResNet-18 末层的 `[N,512] × [1000,512]ᵀ + bias`，保留原始权重布局，通过线程协作将连续的权重装入共享内存。N=16 时，Nsight Systems 对两种实现各记录 8,000 次，线性层 Kernel 耗时中位数从 11.179 μs 降至 9.733 μs，降幅约 12.9%。此处计时只含线性层和偏置。Softmax 单独执行，TensorRT 整网路径保持不变。

[对照实现](benchmarks/day33/compare.cu) · [耗时记录](benchmarks/day33/summary.log) · [PyTorch 对照](scripts/verify_cuda_head.py)

## 构建与验证

以下命令从 Linux 或 WSL2 的全新源码目录开始，在同一个 Bash 会话中执行。项目声明 CMake 最低版本为 3.18，以下命令实测使用 3.28.3、GCC 13.3 和 C++17。模型、引擎、测试输入及构建产物均在本地生成。

### 1. 无 GPU 时运行基础测试

~~~bash
cmake -S . -B build/cpu -DMINI_INFER_WITH_TRT=OFF
cmake --build build/cpu -j4
ctest --test-dir build/cpu --output-on-failure
~~~

### 2. 导出模型并生成测试数据

依赖文件对应 Linux x86-64、Python 3.12 和 CPU 版 PyTorch。GPU 推理由 C++ 调用 TensorRT。首次运行会下载 torchvision 的 ResNet-18 预训练权重。动态导出脚本复用缓存权重，已有同名输出文件时会停止。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-linux-cpu.txt
python -m pip check
python scripts/export_onnx.py
python scripts/verify_onnx.py
python scripts/repeat_inference.py prepare
python scripts/export_dynamic.py
~~~

### 3. 构建动态引擎与 GPU 目标

按本机安装位置调整 TensorRT 和 CUDA 路径。以下配置使用 `nvcc` 构建可选 CUDA 分类头。`120` 对应本机 RTX 5070 Ti，其他 GPU 请改用其算力对应的架构号。

~~~bash
export TENSORRT_ROOT="$HOME/opt/TensorRT-10.16.1.11"
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"

"$TENSORRT_ROOT/bin/trtexec" --onnx=models/resnet18_dynamic.onnx \
  --saveEngine=models/resnet18_dynamic.engine --skipInference --noTF32 \
  --inputIOFormats=fp32:chw --outputIOFormats=fp32:chw \
  --minShapes=input:1x3x224x224 --optShapes=input:4x3x224x224 \
  --maxShapes=input:16x3x224x224

cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
  -DCUDAToolkit_ROOT=/usr/local/cuda -DTENSORRT_ROOT="$TENSORRT_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DMINI_INFER_WITH_CUDA_HEAD=ON \
  -DMINI_INFER_TEST_ENGINE="$PWD/models/resnet18_dynamic.engine"
cmake --build build/gpu -j4
ctest --test-dir build/gpu -N
ctest --test-dir build/gpu --output-on-failure
python scripts/verify_dynamic.py --build-dir build/gpu
python scripts/verify_cuda_head.py build/gpu/mini_infer_head_bench
~~~

完整 Linux/GCC 配置应列出 **13 项** CTest。若只看到 3 项，先检查 `MINI_INFER_TEST_ENGINE`。上面两个 Python 数值对照需要单独执行。

[动态批量验证](scripts/verify_dynamic.py) 逐行对照 PyTorch 和 ONNX Runtime，覆盖 N 从 1 到 16，以及 2 → 16 → 2 的批量切换，检查行顺序和已返回结果的独立性。

### 4. 运行示例与基准测试

~~~bash
engine=models/resnet18_dynamic.engine
./build/gpu/mini_infer_demo "$engine" data/input.bin data/trt_output.bin data/input_b.bin
python scripts/repeat_inference.py check
./build/gpu/mini_infer_bench "$engine" data/input.bin --warmup 100 --iterations 1000
./build/gpu/mini_infer_bench "$engine" data/input.bin --warmup 100 --iterations 1000 --events
./build/gpu/mini_infer_async_bench "$engine" data/input.bin 2 64 256
~~~

`--events` 分别记录 H2D、GPU 推理和 D2H 耗时。异步基准的最后三个参数依次指定执行单元数、预热请求数和正式请求数。以上命令使用动态引擎，可通过下列命令从仓库中的历史原始数据重新计算上方静态引擎的性能表。

~~~bash
python benchmarks/day29_20261216/performance.py
~~~

### 5. 可选，重建静态精度对照

完成前四步后，可在本机重新构建静态 FP32 和允许 FP16 的引擎，分别检查 A→B→A，交替测量 6 轮，每轮预热 100 次并采集 1,000 个同步调用。每次运行在 `build/precision.*` 的新目录保存引擎、日志和原始 CSV。混合精度仅报告数值差异。历史表格保留原实验结果，重测数据可能随引擎选择和主机负载变化。

~~~bash
python benchmarks/replay_precision.py
~~~
