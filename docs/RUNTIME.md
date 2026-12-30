# MiniInfer 运行时架构

[构建入口](../README.md) · [验收方法](REPRODUCE.md)

ResNet-18 使用单输入、单输出、连续 FP32 张量，输入为 N×3×224×224，输出为 N×1000 的 logits。静态引擎固定形状，动态引擎仅首维可变，使用一个 1/4/16 优化配置。运行时处理本地进程内的前向调用。

## 请求如何流转

下图中的异步部分展示最初的 EventLoop。当前默认模式为 B，工作线程各自收尾。

~~~text
PyTorch ──导出──► ONNX ──trtexec──► TensorRT Engine
                   │                       │
                   ▼                       │
             ORT CPU 数值参照               │
                                           ▼
同步调用 infer / infer_view ───────► 专属 TrtUnit

异步调用 submit ─► 有界队列 ─► 单调度线程 ─┬─► TrtUnit 0 ─► 完成信号 0 ─┐
                           epoll        └─► TrtUnit 1 ─► 完成信号 1 ─┤
                           ▲                                       │
                           └──────────────── eventfd ──────────────┘
                           └──► finish ─► promise ─► future.get()
~~~

同步后端持有自己的执行单元。异步后端默认创建两个单元，共享同一份只读 Engine，各自持有 Context、CUDA Stream 和缓冲区池。每个单元独立处理形状、地址绑定和在途输入输出。

### 同步路径

1. [TrtUnit::stage_input 与 prepare](../src/trt_backend.cpp) 校验形状和元素数，形状变化时设置实际输入维度，由 Context 推导输出并检查步长。复制长度按这次张量的字节数计算。
2. [BufferPool::acquire](../src/buffer_pool.hpp) 在最多两个空闲候选槽中选能容纳输入和输出的最小槽，同容量保留原绑定。容量不足时替换可用槽。换槽或扩容后重新绑定地址。
3. [TrtUnit::enqueue 与 finish_slot](../src/trt_backend.cpp) 在同一条流中执行 H2D、`enqueueV3`、D2H。流同步成功后才能读取主机输出。同步接口由调用者串行使用。

| 返回方式 | 数据在哪里 | 何时可复用槽 |
| --- | --- | --- |
| `infer()` | 独立 CPU Tensor | 流已结束且结果已复制完 |
| `infer_view()` | 槽内主机输出的只读视图 | 流已结束且最后一份视图已释放 |
| `submit().get()` | 独立 CPU Tensor | 调度线程收尾并复制完结果，无需等调用者读取 |

`TensorView` 用别名 `shared_ptr` 指向主机输出，管理整个槽的生命期。占住两个槽再借会抛出 `BufferPoolExhausted`。引用计数只反映持有关系，GPU 完成由流同步保证。

### 默认异步路径 B 与两种回收方案

默认 B 的 [dispatch](../src/worker_group.cpp) 只向空闲线程派发请求。每个工作线程在自己的流上依次提交传输、推理与回传，接着等待本流并交付独立输出。A 由工作线程直接取队。A+ 和 B+ 将收尾权交给[事件线程](COMPLETION_LOOP.md)。B+ 同时负责分发与回收，不在等空闲单元的条件变量上休眠。

### 原版事件循环

下面的流程和上图描述 `SubmissionMode::EventLoop`。另有[两种多线程提交方式](SUBMISSION_MODES.md)，都不等待另一份输入，也不强制跨流提交顺序。

1. [AsyncBackend::submit](../include/mini_infer/async_backend.hpp) 校验输入并申请队列名额。[RequestQueue::push](../src/request_queue.hpp) 统计待取请求和正在拷贝输入的预留名额，默认总计两个。获得名额后在锁外复制。执行中的请求另计。默认 5 ms 仅限制等待名额的时长，超时同步抛出 `QueueTimeout`。
2. [Impl::drive](../src/async_backend.cpp) 取出请求。仅当配置恰好两个单元、两者均空闲且第二份输入也已入队时，走 [enqueue_pair](../src/trt_backend.cpp)。先传两份输入，再独立提交两次推理，最后传回两份输出。单请求立即提交。两次推理保留各自的 N 和结果，未合并成一个 Batch。
3. [Lane::notify_on_completion 与 complete](../src/async_backend.cpp) 将主机回调排到 D2H 之后，回调只发信号。调度线程从 epoll 醒来检查流、复制结果并兑现 promise。在途任务存在时还会定期用 `cudaStreamQuery` 检查通知缺失。失败可通过 future 传播。
4. `shutdown()` 关闭入口、唤醒等待者并排空已接收请求。关闭后提交会抛出 `QueueClosed`。销毁后端前需要结束对它的并发访问。

## 独立 CUDA 验证路径

[verify_cuda_head.py](../scripts/verify_cuda_head.py) 抓取 PyTorch 分类头输入 X、权重 W 和偏置 b，交给独立可执行程序。该程序运行 [linear_bias → row_softmax](../src/cuda_head.cu)，先输出 Z = XWᵀ + b，再输出 P = softmax(Z)。保留两个输出，便于区分线性层和归一化的误差。TensorRT 后端仍执行原始整网，未替换其中的层。

## 性能数据的边界

- [同步基准](../benchmarks/benchmark.cpp) 在预热后统计一次 infer 到结果构造完成的主机延迟。吞吐量取正式完成数除以外层循环总秒数。事件采样单独运行。
- [双流对照](../benchmarks/day32_order3/compare.log) 的预就绪组计量两份请求放行到结果均取回的时间。[每轮](../benchmarks/day32_order3/ready_bench.cpp)预热 24 对，正式测量 96 对，先取这 96 个成对耗时的中位数，再由[汇总脚本](../benchmarks/day32_order3/compare.py)取四轮中位数。这一统计量与合并全部样本计算的分位数可能不同。连续提交组测整段完成的图片数每秒。两种负载的指标分开解读。
- [分类头对照](../benchmarks/day33/summary.log) 的 Nsight Systems 记录是单个线性层 Kernel 的 GPU 耗时。主机提交、其他网络层和 Softmax 都在该指标之外。
