
from pathlib import Path

import numpy as np
import torch
import onnx

from torchvision.models import resnet18, ResNet18_Weights

# __file__ 指向当前脚本 scripts/export_onnx.py。
# Path()将路径转换成路径对象
# .resolve() 获取绝对路径并解析符号链接
#.parents[0]当前文件的父目录，即 scripts
#.parents[1]获取当前路径的上两级目录,即MiniInfer
ROOT = Path(__file__).resolve().parents[1]  # 项目根目录
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
# 创建上述目录，如果目录已存在则不报错
MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
ONNX_PATH = MODEL_DIR / "resnet18.onnx"  # 导出的 ONNX 模型路径


def main():
    torch.manual_seed(3407)

    # TODO 1:
    # 加载 ImageNet 预训练 ResNet18
    # 切换至 eval 模式，使用 CPU
    model=resnet18(weights=ResNet18_Weights.DEFAULT)
    model.eval()
    model.cpu()
    # TODO 2:
    # 生成 shape 为 (1, 3, 224, 224) 的 FP32 输入
    # 完成 PyTorch 前向推理
    x = torch.randn(
        1,3,224,224,
        dtype=torch.float32,
        device="cpu"
    )
    with torch.inference_mode():
        output = model(x)

    # TODO 3:
    # 将模型导出到 ONNX_PATH
    # input_names:  ["input"]
    # output_names: ["output"]
    # opset_version: 17
    # 固定输入 shape，暂不设置动态 batch
    torch.onnx.export(
        model,
        x,#用于模型导出的示例输入
        ONNX_PATH,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )
    # 检查 ONNX 模型合法性
    onnx_model = onnx.load(str(ONNX_PATH))# 从磁盘读取 ONNX 模型
    onnx.checker.check_model(onnx_model)# 检查模型结构是否符合 ONNX 规范

    # 保存测试数据,将 PyTorch Tensor 转换成 NumPy 数组
    #detach()将 Tensor 与自动求导计算图分离
    #cpu()将 Tensor 移动至 CPU
    #numpy()转换为 NumPy 数组
    x_np = x.detach().cpu().numpy()
    y_np = output.detach().cpu().numpy()
    # 保存 NumPy 格式，供 Python 使用
    np.save(DATA_DIR / "input.npy", x_np)
    np.save(DATA_DIR / "reference.npy", y_np)

    # 保存连续排列的 FP32 裸二进制数据，供 C++ 使用
    x_np.astype("<f4").tofile(DATA_DIR / "input.bin")
    y_np.astype("<f4").tofile(DATA_DIR / "reference.bin")

    print("ONNX export successful")
    print("Input shape:", x_np.shape)
    print("Output shape:", y_np.shape)
    print("Input bytes:", x_np.nbytes)
    print("Output bytes:", y_np.nbytes)
    print("Model path:", ONNX_PATH)


if __name__ == "__main__":
    main()
