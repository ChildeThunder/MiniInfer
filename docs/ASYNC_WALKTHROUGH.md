# 两个请求怎样进入 GPU

这份导读追踪原版 EventLoop 的一次调度决定。两个工作线程如何独立提交，另见[多线程对照实验](SUBMISSION_MODES.md)。先读 [RequestQueue::pop](../src/request_queue.hpp#L60)，再读 [Impl::drive](../src/async_backend.cpp#L120)，最后看 [TrtUnit::enqueue](../src/trt_backend.cpp#L225) 和 [enqueue_pair](../src/trt_backend.cpp#L250)。第一次阅读可跳过文件描述符、初始化、性能打点和异常恢复。

## 1　B 在复制，究竟是哪一次复制

[submit](../src/async_backend.cpp#L209) 先调用 [push](../src/request_queue.hpp#L26)，待入队后才通知调度线程。异步后端为了让调用者可以尽早复用输入，保留自己的数据副本。

| 数据从哪里到哪里 | 谁执行 | 源码位置 |
| --- | --- | --- |
| 调用者的 CPU Tensor → 请求私有的 CPU Tensor | 调用线程。构造函数里的 `input(x)` 会复制向量 | [Request](../src/request_queue.hpp#L10) 与 [make_unique](../src/request_queue.hpp#L39) |
| 请求私有的 CPU Tensor → 执行单元的锁页主机内存 | 调度线程。取出请求并确定执行单元后，才有目标槽位 | [stage_input](../src/trt_backend.cpp#L187) |
| 锁页主机内存 → GPU 显存 | 调度线程调用 cudaMemcpyAsync，GPU 执行 H2D | [upload](../src/trt_backend.cpp#L201) |

B 正在第一行时只占了一个名额，尚未执行 `pending_.push_back(...)`。即使复制引擎有空，也不能上传这份仍在复制的输入。

## 2　最关键的两次取队列

设两个执行单元均空闲，只有 A 和 B。A 已入队，B 正在锁外复制。省略对流程没有影响的细节，调度分支等价于下列伪代码。

~~~cpp
A = queue.pop();            // 第一次，拿到 A
B = queue.pop();            // 第二次，只查看已经排好队的请求
if (B) {
    enqueue_pair(A, B);     // 一起安排，两个请求仍各自推理
} else {
    enqueue(A);             // B 没来得及入队，先安排 A
}
~~~

- [队列第 69 行](../src/request_queue.hpp#L69) 中的 `return {};` 返回空的智能指针。调度线程拿到队列锁后发现队列空，就结束这次尝试。
- [调度器第 138 行](../src/async_backend.cpp#L138) 的 `if (auto next = queue.pop())` 先执行一次 pop，再检查 next 是否持有请求。空指针让判断失败。
- [第 152 行](../src/async_backend.cpp#L152) 随即进入单请求提交函数。这个函数中没有再取队列的步骤。即使 B 恰巧在 A 上传时入队，也插不进这次函数调用。
- 等到调度线程再次检查空闲单元，若 B 已入队，就可以处理它。若调度线程已在休眠，B 的入队通知会唤醒它。没有要求 A 在 GPU 上先算完。

## 3　CPU 提交工作和 GPU 做完工作之间有时间差

| CPU 依次调用 | 提交了什么 | GPU 真正执行时的前提 |
| --- | --- | --- |
| `upload()` | H2D | 本流前序工作完成且传输资源可用 |
| `compute()` 内的 `enqueueV3(stream)` | 让 TensorRT 将推理工作排入指定流 | 本请求输入已到显存，计算资源等条件满足 |
| `download()` | D2H | 本流推理产出就绪且传输资源可用 |

`enqueueV3` 返回布尔值，表示本次提交是否成功。CPU 可以在 GPU 正算 A 时把 A 的 D2H 提前排好。真正读取输出前，[finish_slot](../src/trt_backend.cpp) 会检查流是否成功完成。

## 4　为什么只有一个复制引擎也能边传边算

本机的 CUDA 报告一个异步复制引擎。可以按同一时刻一路主机传输来理解。A 的计算内核在 SM 上运行，B 的 H2D 使用复制引擎。两条独立流的这两件事可以同时发生。反过来，A 的计算依赖 A 自己的 H2D，因此不能越过同一条流中排在前面的上传。

以下只列主要操作的 CPU 提交顺序，省去完成回调。H 表示提交 H2D，K 表示调用 enqueueV3，D 表示提交 D2H。

~~~text
顺序 1    H_A  K_A  D_A  H_B  K_B  D_B    分别完整提交两次
顺序 2    H_A  K_A  H_B  K_B  D_A  D_B    对照实验
顺序 3    H_A  H_B  K_A  K_B  D_A  D_B    两份就绪时成对提交
~~~

当前调度器没有全局切换模式。满足配对条件时会走顺序 3，否则单独提交。不等另一份请求的决定，让连续两次单独提交看起来像顺序 1。顺序 2 只在这里作为硬件能力的对照。

第 32 课第二次 Nsight Systems 采样使用 N=16，每种顺序 24 对，实验程序预先准备两份输入。逐个比较 B 的 H2D 区间与 A 主流各个内核的实际执行区间，顺序 1、2、3 分别有 0、23、20 对存在交集。三个组都没有观察到 A 的 D2H 与 B 的 H2D 重叠。该实验能说明这台机器上发生过什么，不能保证下次的具体调度次序。

以每组第一对请求为例，把 A 的 H2D 实际开始时刻记为 0。下表只比较两个请求的启动时序，单位为毫秒。CPU 返回时间取自提交 B 输入的 cudaMemcpyAsync 调用，重叠量按真实内核区间逐段求交，排除内核间空隙。

| 提交顺序 | B 的 H2D 调用在 CPU 端返回 | B 的 H2D 在 GPU 上开始 | B 的 H2D 与 A 主流计算重叠 |
| --- | ---: | ---: | ---: |
| 1 | 1.062 | 4.017 | 0 |
| 2 | 0.589 | 0.618 | 0.299 |
| 3 | −0.046 | 0.339 | 0.174 |

顺序 3 的负数表示 CPU 已提交 B 的上传，此时 GPU 甚至还未开始传 A。顺序 1 这次的 B 在 A 回传结束后才开始上传。这是本机本次观测，跨流没有强制规定一律如此。

[实验提交代码](../benchmarks/day32_followup/order.cpp#L68) · [时间线解析](../benchmarks/day32_followup/read_trace.py) · [成对路径测试](../tests/test_order3.cpp) · [NVIDIA 数据传输与计算重叠说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)
