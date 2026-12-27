"""Compare the standalone CUDA classifier with a local PyTorch ResNet-18."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from export_dynamic import ROOT, load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("--time", action="store_true", help="time the verified head in a second process")
    args = parser.parse_args()
    runner = args.runner.resolve()
    model = load_model()
    # A and B are existing random test inputs. Add distinct seeded examples for rows 3..16.
    images = [np.fromfile(ROOT / "data" / path, dtype="<f4").reshape(3, 224, 224)
              for path in ("input.bin", "input_b.bin")]
    rng = np.random.default_rng(33)
    batch = np.concatenate([np.stack(images), rng.standard_normal((14, 3, 224, 224), dtype=np.float32)])
    seen = []

    def capture_input(module, inputs):
        seen.append(inputs[0].clone())

    handle = model.fc.register_forward_pre_hook(capture_input)
    try:
        logits = model(torch.from_numpy(batch))
    finally:
        handle.remove()
    x, = seen
    w, bias = model.fc.weight, model.fc.bias
    if x.shape != (16, 512) or w.shape != (1000, 512) or bias.shape != (1000,):
        raise ValueError("Unexpected ResNet-18 classifier dimensions")
    torch.testing.assert_close(logits, x @ w.T + bias, atol=1e-5, rtol=1e-4)
    probabilities = torch.softmax(logits, dim=1)
    precise = x.double() @ w.double().T + bias.double()
    bound = x.double().abs() @ w.double().abs().T + bias.double().abs()
    print("PyTorch", torch.__version__, "input A/B + 14 seeded, original W[N,K]")
    print(f"max(sum(abs(x*w))+abs(b))={bound.max().item():.7f}")
    print("Z atol=1e-5 P atol=1e-6 rtol=1e-4, sum atol=1e-5")
    maxima = np.zeros(4)
    with TemporaryDirectory(prefix="miniinfer_head_") as tmp:
        folder = Path(tmp)
        for name, tensor in (("x", x), ("w", w), ("bias", bias)):
            tensor.contiguous().numpy().tofile(folder / f"{name}.bin")
        subprocess.run([runner, folder, "verify"], check=True)
        for m in range(1, 17):
            def read(name):
                values = np.fromfile(folder / "gpu" / f"{name}{m}.bin", dtype="<f4")
                if not np.isfinite(values).all():
                    raise ValueError(f"non-finite {name} for M={m}")
                return torch.from_numpy(values.reshape(m, 1000))

            z, p = read("z"), read("p")
            torch.testing.assert_close(z, logits[:m], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(p, probabilities[:m], atol=1e-6, rtol=1e-4)
            if (p < 0).any() or (p > 1).any():
                raise ValueError("Probability outside [0,1]")
            torch.testing.assert_close(p.double().sum(1), torch.ones(m, dtype=torch.double),
                                       atol=1e-5, rtol=0)
            for tensor in (z, p):
                torch.testing.assert_close(tensor.argmax(1), logits[:m].argmax(1), atol=0, rtol=0)
            errors = [(z - logits[:m]).abs().max(), (p - probabilities[:m]).abs().max(),
                      (p.double().sum(1) - 1).abs().max(), (z.double() - precise[:m]).abs().max()]
            maxima = np.maximum(maxima, [v.item() for v in errors])
            print(f"M={m:2d} max_abs_z={errors[0]:.8g} max_abs_p={errors[1]:.8g} top1={m}/{m}")
        print("maxima Z=%.9g P=%.9g row_sum=%.9g Z_vs_FP64=%.9g" % tuple(maxima))
        print("CUDA vs PyTorch PASS, batch prefixes 1..16 (16 distinct rows)", flush=True)
        if args.time:
            subprocess.run([runner, folder, "time"], check=True)


if __name__ == "__main__":
    main()
