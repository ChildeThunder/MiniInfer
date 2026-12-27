"""Check one GPU backend across batch sizes, then compare each output row to CPU references."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort
import torch

from export_dynamic import ROOT, load_model


def check(actual, reference, name):
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError(f"{name}: invalid shape or non-finite scores")
    np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-5, err_msg=name)
    return float(np.max(np.abs(actual - reference)))


def read_output(path, n):
    if path.stat().st_size != n * 4000:
        raise ValueError(f"{path}: expected exactly {n} rows of 1000 float32 values")
    return np.fromfile(path, dtype="<f4").reshape(n, 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/day30")
    parser.add_argument("--engine", type=Path, default=ROOT / "models/resnet18_dynamic.engine")
    parser.add_argument("--model", type=Path, default=ROOT / "models/resnet18_dynamic.onnx")
    args = parser.parse_args()
    case = Path(tempfile.mkdtemp(prefix="verify.", dir=args.build_dir))
    print("Verification data:", case, flush=True)
    torch.set_num_threads(2)
    # 前两张沿用 A、B，其余样本彼此不同，防止重复某一行也通过验证。
    x = np.random.default_rng(3407).standard_normal((16, 3, 224, 224), dtype=np.float32)
    x[0] = np.load(ROOT / "data/input.npy")[0]
    x[1] = np.fromfile(ROOT / "data/input_b.bin", dtype="<f4").reshape(x.shape[1:])
    x.tofile(case / "inputs.bin")
    subprocess.run([args.build_dir / "test_dynamic_batch", args.engine, case], check=True)

    # 每张独立运行 PyTorch，验证 TRT 和 ORT 整批推理的每一行。
    model = load_model()
    with torch.inference_mode():
        ref = torch.cat([model(image.unsqueeze(0)) for image in torch.from_numpy(x)]).numpy()
    check(ref[:1], np.load(ROOT / "data/reference.npy"), "A reference")
    check(ref[1:2], np.load(ROOT / "data/reference_b.npy"), "B reference")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    print("N max_abs(TRT,PyTorch) max_abs(ORT,PyTorch) max_abs(TRT,ORT)")
    for n in range(1, 17):
        gpu = read_output(case / f"out_{n}.bin", n)
        cpu = session.run(["output"], {"input": x[:n]})[0]
        errors = (check(gpu, ref[:n], f"TRT vs PyTorch N={n}"),
                  check(cpu, ref[:n], f"ORT vs PyTorch N={n}"),
                  check(gpu, cpu, f"TRT vs ORT N={n}"))
        print(n, *(f"{err:.8g}" for err in errors))

    # CLI 文件换序和不同 N 的 A/B/A，检查逐行结果及首份返回值的独立性。
    x[1::-1].tofile(case / "ba.bin")
    path = case / "demo.bin"
    subprocess.run([args.build_dir / "mini_infer_demo", args.engine, case / "ba.bin",
                    path, case / "inputs.bin"], check=True)
    check(read_output(path, 2), ref[1::-1], "B,A")
    check(read_output(case / "demo.bin.B.bin", 16), ref, "full batch")
    for suffix in ("A2", "A1_after"):
        if (case / f"demo.bin.{suffix}.bin").read_bytes() != path.read_bytes():
            raise ValueError(f"Changed {suffix} output")
    print("Batch 1..16, row order, 2/16/2 and output ownership PASS")


if __name__ == "__main__":
    main()
