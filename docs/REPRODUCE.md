# 复现与验收清单

[README 的命令](../README.md) 按执行先后排列。[运行时架构](RUNTIME.md) 说明各测试对应的代码路径。

## 参考环境

| 项目 | 已验证配置 |
| --- | --- |
| 平台 | WSL2，Ubuntu 24.04，x86-64，RTX 5070 Ti，驱动 610.88 |
| 构建 | GCC 13.3，CMake 3.28.3，C++17，GPU 目标为 Release |
| GPU | CUDA Toolkit 13.3.73，TensorRT 10.16.1.11，CUDA 分类头目标 SM 120 |
| Python | 3.12.3，torch 2.15.0+cpu，torchvision 0.29.2+cpu，ONNX 1.23.2，ONNX Runtime 1.32.0，完整版本见 [依赖文件](../requirements-linux-cpu.txt) |
| 模型 | torchvision ResNet-18，`resnet18-f37072fd.pth`，opset 17，随机输入种子 3407 |
| 动态构建 | `--noTF32`，FP32 线性 I/O，N 为 1 至 16，优化点为 4 |

Python 用于模型导出和 CPU 参考验证。C++ 目标依赖本机的 CUDA、TensorRT 头文件与动态库。安装 Python 依赖无法替代上述 C++ 开发环境。验证时使用本地缓存的 Python 安装包与权重。全新机器首次下载需要能访问对应软件源。

从新的源码目录执行。静态导出会写入固定名称的文件，动态导出遇到同名模型会停止。使用目标环境的 trtexec 生成自己的 Engine。仓库不含模型权重、Engine、构建目录和输入数据。可对照这次生成的文件摘要定位模型差异。

~~~text
SHA-256
f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  resnet18-f37072fd.pth
37ce80aa86e2c7251afd8833b2c863e25d41071a271bee0673cb68f59955d9bf  models/resnet18.onnx
174eacce8e60af172f4c04950f005b606327b3b372bbd8c9ce9fa9b109abb583  models/resnet18_dynamic.onnx
~~~

## 检查覆盖范围

先看 `ctest --test-dir build/gpu -N` 列出的测试名，再执行测试。Linux/GCC 配置下，CPU 目标有前两项。启用 TensorRT、设置有效的 `MINI_INFER_TEST_ENGINE` 并启用独立 CUDA 分类头后应有下列十三项。

| CTest | 检查内容 |
| --- | --- |
| [tensor](../tests/test_tensor.cpp) | 张量尺寸和非法输入 |
| [request_queue](../tests/test_request_queue.cpp) | 队列容量、入队超时与关闭 |
| [async_inference](../tests/test_async.cpp) | 输入寿命、逆序取回、并发生产者与关闭排空 |
| [async_direct](../tests/test_async.cpp) | 两个独立线程从公共队列取请求，覆盖与默认模式相同的回归 |
| [async_dispatched](../tests/test_async.cpp) | 默认 B 模式的分发、动态批量与关闭排空 |
| [async_direct_plus](../tests/test_async.cpp) | A+ 直接取队，独立线程回收 |
| [async_dispatched_plus](../tests/test_async.cpp) | B+ 由同一事件线程分发与回收 |
| [plus_progress](../tests/test_plus_progress.cpp) | 两个完成通知早于请求交接，之后三份排队请求仍能推进 |
| [worker_submission](../tests/test_worker_submission.cpp) | 拦住一个工作线程，检查另一个仍能完成。注入传输错误，检查容量、异常传播与关闭 |
| [async_notifications](../tests/test_async_notifications.cpp) | 抑制完成通知后的恢复与回调注册失败 |
| [async_order3](../tests/test_order3.cpp) | 成对提交顺序、混合批量与传输失败 |
| [buffer_pool](../tests/test_buffer_pool.cpp) | 视图复制、槽位耗尽和恢复、扩容及最小适配 |
| [cuda_head](../tests/test_cuda_head.cpp) | 线性层与 Softmax、输出保护区及非法参数 |

未设置测试引擎路径时，[CMake 配置](../CMakeLists.txt) 会跳过十项引擎相关测试的注册。此时三个测试全通过也不覆盖上述路径。若复用构建目录，务必检查 CMake 缓存中的实际路径。

还需要逐项确认下面的数值对照。只看 `mini_infer_demo` 的执行成功提示无法判断输出是否正确。

| 脚本 | 预期证据 |
| --- | --- |
| [verify_onnx.py](../scripts/verify_onnx.py) | 静态 ORT CPU 与 PyTorch 对照显示 `Verification: PASS` |
| [repeat_inference.py check](../scripts/repeat_inference.py) | 同一后端的 A→B→A 与各自参考对齐，首份结果仍保持不变 |
| [verify_dynamic.py](../scripts/verify_dynamic.py) | N=1…16 逐行比较 TRT、ORT 和逐张 PyTorch 参考，2→16→2 切换和行顺序通过 |
| [verify_cuda_head.py](../scripts/verify_cuda_head.py) | 16 个不同样本的各批量前缀，检查 Z、P、概率行和与 Top-1 |

动态对照采用 `abs(actual-reference) ≤ 1e-5 + 1e-4 × abs(reference)`，并检查形状与有限性。这里覆盖 16 个不同输入的前缀，反复计算相同样本不能扩大有标签测试集。混合精度不沿用此 FP32 验收阈值。

## 复算历史结果与本机重测

- [performance.py](../benchmarks/day29_20261216/performance.py) 校验已有 CSV 的迭代编号、数值与日志均值，合并样本并计算分位数。此步骤不执行推理。
- [replay_precision.py](../benchmarks/replay_precision.py) 在本机分别重建一份静态 FP32 和一份允许 FP16 的引擎。相同模型、相同 FP32 I/O、关闭 TF32，仅后者增加 `--fp16`。每个引擎用 A、B、A 检查输出稳定性，再用 A 同步计时。两种模式交替先后顺序，六轮各采集 1,000 个样本，每轮另预热 100 次。P95 取合并样本的最近秩，吞吐量用总请求数除以正式循环总墙钟时间。
- 历史实验还包含旧引擎，轮次顺序为三组排列。当前重测仅保留同条件的两个引擎。每种模式六轮共用同一个引擎，衡量的是本次构建下的运行波动。要研究构建波动需多次独立构建。
- 导出使用 `dynamo=False`，精度对照使用 TensorRT 10 的弱类型选项。参考版本下两者有弃用提示，执行仍成功。更新工具链时应重新验证。
- 双流和独立 CUDA 对照保留了[双流计时](../benchmarks/day32_order3/compare.log)、[独立跟踪](../benchmarks/day32_order3/trace.log)和[算子统计](../benchmarks/day33/summary.log)。旧版二进制和 Nsight 原始跟踪文件未随源码分发。历史实验目录中的辅助脚本可能依赖当时的目录结构，完整构建按 README 执行。
