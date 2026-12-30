# MiniInfer 同步推理分阶段计时

目标是找出 Batch 为 1 时，锁页内存与普通内存的差异出现在哪一段。先比较关闭打点的基准，再用同一引擎的分阶段记录解释差异。

## 在 Jetson 上复用第一阶段引擎

将 MiniInfer-Stages.tar.gz 放到用户主目录。最后一个参数是第一阶段成功运行的目录，按实际目录名替换。请保留原来的 MiniInfer-OrinNX 文件夹。

~~~bash
cd ~
tar -xmf MiniInfer-Stages.tar.gz
bash MiniInfer-Stages/benchmarks/run_jetson_stages.sh ~/MiniInfer-OrinNX/results/run-8q869m
~~~

解压选项 -m 让源码使用解压时的本机时间，避免两台机器时钟不同引发 Make 警告。脚本读取第一阶段的 resnet18_dynamic.engine、data/input.bin 和 data/pytorch16.bin。单独编译 mini_infer_bench，无需联网、重建引擎、安装 Python 第三方包或更改功耗模式。仅加载自己在这台设备上构建的可信引擎。

功耗查询输出单独写入 power.log。请记录运行前的模式及散热条件，尽量避免其他 GPU 任务。自动创建的 build/profile-*/ 目录中有编译日志 run.log 和本次测量的 stages-* 子目录。最后一行给出 stage-results.zip 的完整路径。

## 在已有项目中复现

使用当前源码重新编译基准程序，沿用本机的动态 FP32 引擎。需要先准备一张 FP32 输入和对应的 1000 个 PyTorch FP32 参考值。

~~~bash
cmake --build build/gpu --target mini_infer_bench -j 2
python3 benchmarks/profile_stages.py
~~~

可通过 --binary、--engine、--input 和 --reference 传入路径。快速检查可加 --rounds 1 --warmup 5 --iterations 20。默认运行 4 轮，每轮交替安排锁页内存 pinned、普通内存 pageable 与关闭打点 baseline、开启打点 stages 的四种组合。每组每轮先预热 100 次再采样 1000 次，共采样 16000 次。计时结束后，每组每轮额外执行一次推理，按 abs(actual-ref) ≤ 1e-5 + 1e-4 × abs(ref) 校验所有输出元素。

单次运行示例，添加 --pageable 即可切换为普通内存。原有 --events 参数只采集 CUDA 区间。--stages 同时开启下列两组计时，无需重复传 --events。

~~~bash
./build/gpu/mini_infer_bench models/resnet18_dynamic.engine data/input.bin \
  --stages --warmup 100 --iterations 1000 --reference data/reference.bin --csv > stages.csv
~~~

## 如何判断时间花在哪里

主机端使用 steady_clock 测量从调用推理到独立 CPU 输出返回的经过时间 host_ms，包含可能发生的等待。输入文件读取、引擎加载、预热和数值校验都在正式计时之外。下面六段连续区间之和等于单次 host_ms。

| 主机指标 | 范围 |
| --- | --- |
| prepare_ms | 参数检查、必要的形状调整、缓冲池取槽和 CPU 输入复制 |
| submit_h2d_ms | 提交开始事件、输入传输及其结束事件 |
| submit_compute_ms | 提交 TensorRT enqueueV3 和计算结束事件 |
| submit_d2h_ms | 提交输出回传及其结束事件 |
| sync_ms | 等待 CUDA 流完成并取回缓冲槽 |
| result_ms | 构造并返回独立结果，包含 CPU 输出复制 |

CUDA 流上复用四个事件，按顺序记录开始、H2D 后、推理后和 D2H 后的时间。h2d_ms、compute_ms、d2h_ms 三个区间之和约等于 stream_ms。事件间隔可能包括流等待后续工作提交的空隙，不能直接解释为 DMA 或单个内核的纯执行时间。全程沿用同步推理原有的流同步点。

**主机时间线和 CUDA 时间线有重叠，不能相加。** 若普通内存的 submit_d2h_ms 增长而 sync_ms 下降，说明等待可能提前到了提交阶段。需同时查看基准 host_ms、两段主机耗时和 CUDA 流区间。比较内存方案请看关闭打点的基准。打点组与基准组的差值还会受到轮间负载波动影响。

## 结果文件

- summary.txt 包含基准延迟和吞吐量、两组时间线的对照、传输区间占比。
- metrics.csv 包含各指标的合并均值、P50、P95 和 P99。分位数取排序后最近秩，不能跨阶段相加。
- rounds.csv 保留每轮主机延迟及吞吐量。基准吞吐量用正式请求数除以正式循环累计墙钟秒数。打点组的循环还包含事件读数，吞吐量仅供诊断。
- 每轮 CSV 和日志记录逐次样本、运行参数和校验状态。config.json 记录文件摘要及实验顺序。压缩包只收录本次测量数据与汇总。

解压 stage-results.zip 后，可在具备 Python 3.8 或更新版本的机器上使用下列命令重新检查样本和统计结果。末尾路径指向含 config.json 的目录。

~~~bash
python3 benchmarks/profile_stages.py --summarize /path/to/extracted-results
~~~
