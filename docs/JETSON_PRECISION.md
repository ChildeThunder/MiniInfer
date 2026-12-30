# Jetson Orin NX 上的 ResNet-18 精度与性能对照

本轮问题有三个。允许 TensorRT 使用 FP16 后，单批延迟和每秒处理图片数变化多少？批量从 1 增至 16 时收益如何变化？计算加速后，传输耗时和占比如何变化？

## 运行

把 MiniInfer-Precision.tar.gz 放到 Jetson 用户主目录。保留第一阶段的 MiniInfer-OrinNX 文件夹，脚本将读取其中的 models/resnet18_dynamic.onnx、data/inputs.bin 和 data/pytorch16.bin。若它们已被清理，可从第一阶段原始压缩包单独恢复这三个文件。

~~~bash
cd ~
tar -xmf MiniInfer-Precision.tar.gz
bash MiniInfer-Precision/run.sh
~~~

如果第一阶段在其他目录，把目录作为第一个参数传入。以下命令用于小样本检查，性能结论应使用完整实验。

~~~bash
bash MiniInfer-Precision/run.sh ~/MiniInfer-OrinNX --quick
~~~

本地源码仓库的入口是 `bash benchmarks/run_jetson_precision.sh ~/MiniInfer-OrinNX`。需要 TensorRT 10 的 trtexec、开发包和 CUDA Toolkit，沿用之前的 CMake、C++17 编译器和 Python 3 标准库。无需在板上安装 PyTorch。脚本只查询功耗模式，不切换模式，不需要管理员权限。保持同一功耗设置和散热条件，避免并行运行其他 GPU 任务。

每次都会在 build/experiment-*/ 新建目录，重新编译两个 C++ 程序并在本机依次构建两份引擎。不会覆盖前两阶段的文件。构建时请等待，具体进度可看 precision-*/ 下的 fp32.build.log 和 mix.build.log。主日志为 run.log，功耗查询原始输出为 power.log。运行结束时终端最后一行给出 precision-results.zip 路径。

## 实验设计

- 两份引擎使用同一动态 ONNX，固定 FP32 线性输入输出，关闭 TF32。优化配置为 1/4/16，workspace 上限为 512 MiB。此上限只约束工作空间，不能当作设备总内存限制。
- mix 仅额外添加 --fp16，允许 TensorRT 为适用的层选择 FP16。不能据此断言全部计算均为半精度。层信息文件和 config.json 中的 fp16_layer_hint 可辅助检查内部张量类型。
- 两组都使用同步推理和锁页内存。每组包含不打点的 baseline 和使用四个 CUDA Event 及主机时间戳的 stages。每轮交替改变四组运行顺序，偶数轮反向遍历批量。两种精度和两种测量模式在同一批量使用相同的预热次数、采样次数和输入。
- 默认共 4 轮，下面的次数均为每组每轮的请求数。同一 N 的输入取自同一组 16 张固定随机图像的前 N 张，计时期间重复使用。总计 31,600 个正式请求。可通过 --rounds、--batches、--warmup 和 --iterations 改变配置，例如 --batches 1 4 16 --rounds 4 --warmup 50 --iterations 500。
- 预热与采样的单位是整批请求。引擎构建、文件读取、参考校验不计入正式时间。每种精度只构建一份引擎，因此四轮测试反映本次构建后的运行波动，不覆盖重复构建的差异。

| Batch | 预热 | 正式采样 |
| ---: | ---: | ---: |
| 1 | 100 | 1000 |
| 2 | 50 | 500 |
| 4 | 25 | 250 |
| 8 | 20 | 125 |
| 16 | 20 | 100 |

## 正确性

对每个 N 先独立运行两份引擎，再逐行对照此前由 PyTorch CPU 单图推理生成的参考值。FP32 要求每个元素满足 abs(actual-ref) ≤ 1e-5 + 1e-4 × abs(ref)。混合精度记录最大绝对误差、平均绝对误差和 Top-1 一致数，另有一组与 TensorRT FP32 的直接对照。两种输出均须尺寸正确、数值有限。

混合精度没有预设业务误差阈值。每次计时后会额外运行一次数值检查，FP32 对照 PyTorch，mix 对照同一混合精度引擎在本批量的初始输出。因此 mix 日志里的 FP32 reference PASS 仅表示以 FP32 格式保存的同引擎输出可复现。随机输入没有真实标签，Top-1 一致数无法表示分类准确率。

## 分析结果

1. 在 comparison.csv 中按同一批量查看平均延迟降低比例、P95 降低比例、平均延迟加速比、吞吐量提升比例和 mix 更快的轮数。正百分比表示改善。查看 rounds.csv 排查个别异常轮次。
2. performance.csv 的延迟为每批同步调用耗时，单位 ms。吞吐量以正式请求数除以总墙钟秒数，再乘以 N 得到图片/秒。合并所有轮次的原始数据后用最近秩计算 P50、P95 和 P99。
3. 传输占比为 (H2D + D2H) / stream_ms，均使用打点组的平均时间。分母缩小时，即使拷贝绝对耗时没有变，占比也可能上升。compute_ms 是 CUDA 事件之间的推理区间，可能包含提交空隙。主机时间与流时间存在重叠，不能相加。metrics.csv 保留每个阶段的统计。
4. summary.txt 为简表，numeric.csv 记录数值误差。config.json 记录输入和引擎摘要、构建参数、批量和测量顺序。压缩包内含原始采样和日志，不含模型、引擎或原始输入。

若要离线复算，解压 precision-results.zip 后从代码包内运行下面的命令。目录参数指向包含 config.json 的文件夹。

~~~bash
python3 benchmarks/jetson_precision.py --summarize /path/to/extracted-results
~~~
