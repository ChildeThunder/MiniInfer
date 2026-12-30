"""Rebuild two static engines and replay the synchronous batch-1 comparison."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/gpu"
DATA = ROOT / "data"
MODES = ("fp32", "mix")


def build_and_check(folder, mode):
    engine = folder / f"{mode}.engine"
    cmd = [Path(os.environ["TENSORRT_ROOT"]) / "bin/trtexec",
           "--onnx=models/resnet18.onnx", f"--saveEngine={engine}", "--noTF32",
           "--inputIOFormats=fp32:chw", "--outputIOFormats=fp32:chw",
           "--profilingVerbosity=detailed", "--skipInference"]
    if mode == "mix":
        cmd.append("--fp16")
    with (folder / f"{mode}.build.log").open("x") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)

    out = folder / f"{mode}.bin"
    subprocess.run([BIN / "mini_infer_demo", engine, DATA / "input.bin", out,
                    DATA / "input_b.bin"], check=True)
    if any(Path(f"{out}.{tag}.bin").read_bytes() != out.read_bytes()
           for tag in ("A2", "A1_after")):
        raise ValueError(f"{mode}: repeated or retained A changed")
    if out.read_bytes() == Path(f"{out}.B.bin").read_bytes():
        raise ValueError(f"{mode}: A and B returned identical results")
    for name, path, ref_name in (("A", out, "reference.npy"),
                                 ("B", Path(f"{out}.B.bin"), "reference_b.npy")):
        ref = np.load(DATA / ref_name)
        y = np.frombuffer(path.read_bytes(), dtype="<f4").reshape(1, 1000)
        if ref.shape != y.shape or not (np.isfinite(y).all() and np.isfinite(ref).all()):
            raise ValueError(f"{mode} {name}: invalid values or shape")
        # A numerical comparison only. No task accuracy threshold is assumed for mixed precision.
        print(f"{mode} {name}: max_abs={np.abs(y-ref).max():.9g} "
              f"top1={y.argmax()} reference={ref.argmax()}", flush=True)
        if mode == "fp32":
            np.testing.assert_allclose(y, ref, rtol=1e-4, atol=1e-5)
    return engine


def measure(folder, engine, iteration):
    stem = folder / f"{engine.stem}_{iteration}"
    csv = stem.with_suffix(".csv")
    log = stem.with_suffix(".log")
    with csv.open("x") as samples, log.open("x") as stats:
        subprocess.run([BIN / "mini_infer_bench", engine, DATA / "input.bin",
                        "--warmup", "100", "--iterations", "1000", "--csv"],
                       stdout=samples, stderr=stats, check=True)
    data = np.genfromtxt(csv, delimiter=",", names=True)
    values = data["host_ms"]
    wall = re.search(r"mode=baseline warmup=100 iterations=1000 wall_s=([0-9.]+)", log.read_text())
    if (not wall or float(wall[1]) <= 0 or not np.isfinite(values).all() or (values < 0).any()
            or not np.array_equal(data["iteration"], np.arange(1, 1001))):
        raise ValueError(f"Invalid benchmark output in {stem}")
    return values, float(wall[1])


def main():
    folder = Path(tempfile.mkdtemp(prefix="precision.", dir=BIN.parent))
    print("Artifacts:", folder, flush=True)
    engines = {mode: build_and_check(folder, mode) for mode in MODES}
    times = {mode: [] for mode in MODES}
    total = {mode: 0.0 for mode in MODES}
    for i in range(1, 7):
        for mode in (MODES if i % 2 else reversed(MODES)):
            samples, seconds = measure(folder, engines[mode], i)
            times[mode].append(samples)
            total[mode] += seconds
            print(f"round={i} {mode} mean_ms={samples.mean():.6f}", flush=True)
    means = {}
    for mode in MODES:
        x = np.concatenate(times[mode])
        means[mode] = x.mean()
        p95 = np.quantile(x, 0.95, method="inverted_cdf")
        print(f"{mode} n={len(x)} mean_ms={means[mode]:.6f} p95_ms={p95:.6f} "
              f"requests_per_s={len(x)/total[mode]:.3f}")
    print(f"Mean latency reduction: {1-means['mix']/means['fp32']:.3%}")


if __name__ == "__main__":
    main()
