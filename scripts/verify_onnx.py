
from pathlib import Path

import numpy as np
import onnxruntime as ort


# 获取 MiniInfer 项目根目录
# 项目根目录
ROOT = Path(__file__).resolve().parents[1]

# ONNX 模型的完整路径
ONNX_PATH = ROOT / "models/resnet18.onnx"

# 测试数据存放目录
DATA_DIR = ROOT / "data"


def main():

    # ==================================================
    # 0. 加载之前 export_onnx.py 生成的测试数据
    # ==================================================

    # np.load(): 读取 .npy 文件，返回 numpy.ndarray 对象

    # x: 模型的输入数据
    # 类型: numpy.ndarray
    # Shape: (1, 3, 224, 224)
    # Dtype: float32
    x = np.load(DATA_DIR / "input.npy")

    # reference: PyTorch 模型的参考输出
    # 类型: numpy.ndarray
    # Shape: (1, 1000)
    # Dtype: float32
    reference = np.load(DATA_DIR / "reference.npy")


    # ==================================================
    # TODO 1: 创建 ONNX Runtime 推理会话
    # ==================================================

    # session: ONNX Runtime 推理会话对象
    # 类型: ort.InferenceSession
    # 负责加载模型、管理模型计算图以及执行推理

    # 需要使用的 API:
    # ort.InferenceSession(path, providers=...)

    # path:
    #     ONNX 模型的文件路径
    #     使用 str(ONNX_PATH) 将 Path 对象转换为字符串
    #
    # providers:
    #     指定模型使用哪些计算执行后端
    #     参数类型为 list[str]
    #     本项目使用 CPUExecutionProvider

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )


    # ==================================================
    # TODO 2: 获取模型输入输出的元数据信息
    # ==================================================

    # 需要使用的 API:
    # session.get_inputs()
    # session.get_outputs()

    # 两个函数均返回列表 list[NodeArg]
    # 每一个 NodeArg 对象描述一个输入或输出节点
    #
    # NodeArg 包含以下属性:
    #     .name  : 节点名称，类型为 str
    #     .shape : Tensor 的形状，类型为 list
    #     .type  : Tensor 的数据类型，类型为 str

    # ResNet18 只有一个输入和一个输出
    # 因此可以使用 [0] 获取第一个节点

    # input_info: 模型输入节点的元数据对象
    input_info = session.get_inputs()[0]

    # output_info: 模型输出节点的元数据对象
    output_info = session.get_outputs()[0]

    # input_name: 模型输入节点的名称
    # 类型: str
    # 预期值: "input"
    input_name=input_info.name

    # output_name: 模型输出节点的名称
    # 类型: str
    # 预期值: "output"
    output_name=output_info.name

    # TODO: 分别打印输入节点的 name、shape、type
    # TODO: 分别打印输出节点的 name、shape、type
    print("Input name:",input_info.name)
    print("Input shape:",input_info.shape)
    print("Input type:",input_info.type)
    print("Output name:",output_info.name)
    print("Output shape:",output_info.shape)
    print("Output type:",output_info.type)
    # 预期打印结果:
    # Input name: input
    # Input shape: [1, 3, 224, 224]
    # Input type: tensor(float)
    # Output name: output
    # Output shape: [1, 1000]
    # Output type: tensor(float)


    # ==================================================
    # TODO 3: 执行 ONNX Runtime 推理
    # ==================================================

    # 需要使用的 API:
    # session.run(output_names, input_feed)

    # 第一个参数 output_names:
    #     指定需要获取哪些输出节点的计算结果
    #     类型: list[str] 或 None
    #     传入 None 表示获取全部输出节点
    #
    # 第二个参数 input_feed:
    #     为模型的输入节点提供实际数据
    #     类型: dict[str, numpy.ndarray]
    #     key:   输入节点名称
    #     value: 对应的输入数据
    #
    #     注意: key 应使用 TODO 2 获取的 input_name
    #           value 应使用之前加载的 x
    results =session.run(
        [output_name],
        {input_name:x}
    )
    # results: session.run() 的返回值
    # 类型: list
    # 列表中每个元素对应一个模型输出

    # output: 从 results 中取出的模型输出数据
    # 类型: numpy.ndarray
    # Shape: (1, 1000)
    # Dtype: float32
    output = results[0]


    # ==================================================
    # 4. 检查输出数据的基本属性（已实现）
    # ==================================================

    # assert: 断言
    # 如果条件不成立，则抛出 AssertionError

    # 确保 ORT 与 PyTorch 的输出形状完全一致
    assert output.shape == reference.shape

    # 确保 ORT 与 PyTorch 的输出数据类型完全一致
    assert output.dtype == reference.dtype


    # ==================================================
    # TODO 4: 计算数值误差
    # ==================================================

    # 第一步: 计算每个元素的绝对误差
    #
    # 使用 NumPy 数组之间的减法运算
    # 两个相同 Shape 的数组相减，会逐元素执行减法
    #
    # API: np.abs(array)
    # 对数组中的每一个元素取绝对值

    # abs_error: 每个元素的绝对误差
    # 类型: numpy.ndarray
    # Shape: (1, 1000)
    abs_error = np.abs(reference-output)

    # 第二步: 计算最大绝对误差
    #
    # API: np.max(array)
    # 返回数组中的最大元素
    #
    # max_abs_error: 所有元素绝对误差中的最大值
    max_abs_error = np.max(abs_error)

    # 第三步: 计算平均绝对误差
    #
    # API: np.mean(array)
    # 返回数组中所有元素的平均值
    #
    # mean_abs_error: 所有元素绝对误差的平均值
    mean_abs_error = np.mean(abs_error)


    # ==================================================
    # 5. 检查数值合法性（已实现）
    # ==================================================

    # np.isfinite(array):
    # 逐元素判断是否为有限数值
    # 如果元素为 NaN、正无穷或负无穷，则返回 False
    #
    # .all():
    # 判断数组中的所有元素是否均为 True
    #
    # finite:
    # 判断 ORT 输出与 PyTorch 参考输出中
    # 是否所有元素都是有限数值

    finite = (
        np.isfinite(output).all()
        and np.isfinite(reference).all()
    )


    # ==================================================
    # 6. 数值一致性验证（已实现）
    # ==================================================

    # np.allclose(a, b, rtol, atol):
    # 判断两个数组的所有对应元素是否足够接近
    #
    # 判断条件:
    # abs(a - b) <= atol + rtol * abs(b)
    #
    # rtol: 相对容差，1e-4 = 0.0001
    # atol: 绝对容差，1e-5 = 0.00001
    #
    # passed:
    # 只有所有数值合法，并且所有元素的误差均在
    # 允许范围内，才认为本次正确性验证通过

    passed = finite and np.allclose(
        output,
        reference,
        rtol=1e-4,
        atol=1e-5
    )


    # ==================================================
    # 7. 打印验证结果（已实现）
    # ==================================================

    # get_providers():
    # 返回当前推理会话配置的 Execution Provider 列表
    print("Providers:", session.get_providers())

    # .shape: NumPy 数组的形状
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    # 打印最大绝对误差和平均绝对误差
    print("Max absolute error:", max_abs_error)
    print("Mean absolute error:", mean_abs_error)

    # argmax(axis=1):
    # 沿着类别维度查找最大元素对应的下标
    # 即模型预测概率排名第一的类别（这里使用 logits）
    #
    # 输入 Shape: (1, 1000)
    # 输出 Shape: (1,)
    print("PyTorch Top1:", reference.argmax(axis=1))
    print("ORT Top1:", output.argmax(axis=1))

    # Python 三元表达式
    # 如果 passed 为 True，则打印 PASS
    # 否则打印 FAIL
    print("Verification:", "PASS" if passed else "FAIL")

    # 如果正确性验证失败，主动抛出异常
    # 使程序以非零退出码结束
    if not passed:
        raise RuntimeError("ONNX verification failed")


# 当直接运行本脚本时，执行 main()
# 当本脚本被其他 Python 文件 import 时，不执行 main()
if __name__ == "__main__":
    main()
