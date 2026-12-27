"""Export a separate ResNet-18 ONNX with dynamic batch, using the cached Day 25 weights."""
import argparse
from io import BytesIO
from pathlib import Path

import onnx
import torch
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    weights = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models/resnet18_dynamic.onnx")
    path = parser.parse_args().output
    if path.exists():
        parser.error(f"Choose a new --output path, file already exists: {path}")

    # 示例的 N=1 只用于导出。输入和输出共享同一个符号维度 N。
    example = torch.zeros(1, 3, 224, 224)
    buf = BytesIO()
    torch.onnx.export(
        load_model(), example, buf, input_names=["input"], output_names=["output"],
        opset_version=17, dynamo=False,
        dynamic_axes={"input": {0: "N"}, "output": {0: "N"}},
    )
    model = onnx.load_model_from_string(buf.getvalue())
    onnx.checker.check_model(model)
    for value in [*model.graph.input, *model.graph.output]:
        print(value.name, onnx.helper.printable_type(value.type))
    with path.open("xb") as f:
        f.write(buf.getvalue())
    print("ONNX checked and saved:", path)


if __name__ == "__main__":
    main()
