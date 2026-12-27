"""Day 33 classroom probe. Run .venv/bin/python -B benchmarks/day33_intro/inspect_fc.py
No CUDA implementation or model changes. All calculations here use the CPU.
"""
from pathlib import Path
import sys
import numpy as np
import onnx
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from export_dynamic import load_model

def inspect_mapping(features, weight, bias, reference):
    # features [B,K], weight [C,K]. The same bytes reshaped to [K,C] are a negative control.
    classes, width = weight.shape
    for name, tensor in (("W", weight), ("W.T", weight.T),
                         ("W.T.contiguous()", weight.T.contiguous()),
                         ("W.reshape(K,C)", weight.reshape(width, classes))):
        print(name, "shape", tuple(tensor.shape), "stride", tensor.stride(),
              "shares start with W", tensor.data_ptr() == weight.data_ptr())
    logits = features @ weight.T + bias
    wrong = features @ weight.reshape(width, classes) + bias
    torch.testing.assert_close(logits, reference, atol=1e-5, rtol=1e-4)
    assert not torch.allclose(wrong, reference)
    print("features", tuple(features.shape), "weight", tuple(weight.shape), "bias", tuple(bias.shape))
    print("max |X @ W.T + b - reference|", (logits-reference).abs().max().item())
    print("max |X @ W.reshape(K,C) + b - reference|", (wrong-reference).abs().max().item())
    for tag, result in [("reference",reference), ("reshape",wrong)]:
        prob = torch.softmax(result, dim=1)
        print(tag, "logits[0,:4]", result[0,:4].tolist(), "argmax", result.argmax(dim=1).tolist(),
              "probability row sums", prob.sum(dim=1).tolist())

@torch.inference_mode()
def main():
    print("PyTorch",torch.__version__,"ONNX",onnx.__version__,"device=cpu")
    x = torch.tensor([[1.,2.,3.]])
    w = torch.tensor([[1.,0.,-1.],[2.,1.,0.]])
    bias = torch.tensor([0.5,-1.])
    print("Toy example")
    inspect_mapping(x,w,bias,torch.tensor([[-1.5,3.]]))

    graph = onnx.load(ROOT / "models/resnet18_dynamic.onnx").graph
    last = graph.node[-1]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in last.attribute}
    print("ONNX tail", [op.op_type for op in graph.node[-3:]])
    print(last.op_type,list(last.input),list(last.output),attrs)
    assert last.op_type == "Gemm" and attrs.get("transB")==1
    assert attrs.get("transA", 0) == 0 and attrs.get("alpha", 1.) == attrs.get("beta", 1.) == 1.
    assert list(last.input[1:]) == ["fc.weight", "fc.bias"]
    model = load_model()
    stored = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer if t.name in last.input}
    for name, param in zip(last.input[1:], [model.fc.weight, model.fc.bias]):
        np.testing.assert_array_equal(stored[name], param.numpy())
        print(name,tuple(param.shape),"same values in ONNX and PyTorch")
    images = np.stack([np.fromfile(ROOT / "data" / name, dtype="<f4").reshape(3,224,224)
                       for name in ("input.bin", "input_b.bin")])
    # Observe the real input to the classifier in one ordinary forward pass.
    seen = []
    def save_input(module, args):
        seen.append(args[0].clone())
    hook = model.fc.register_forward_pre_hook(save_input)
    try:
        logits = model(torch.from_numpy(images))
    finally:
        hook.remove()
    assert len(seen)==1 and seen[0].shape==(2,512) and logits.shape==(2,1000)
    inspect_mapping(seen[0],model.fc.weight,model.fc.bias,logits)
    print("CPU reference and negative control PASS")

if __name__=="__main__":
    main()
