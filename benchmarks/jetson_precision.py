"""MiniInfer / TensorRT 10：同一动态模型上对照 FP32 和允许 FP16 的混合精度。"""
import argparse
import csv
import json
import math
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from profile_stages import ORDERS, digest, read_case, run_case, stats

PRECISIONS = ("fp32", "mix")
CASES = [(mode, p) for mode in ("baseline", "stages") for p in PRECISIONS]
BUILD = ["--noTF32", "--inputIOFormats=fp32:chw", "--outputIOFormats=fp32:chw",
         "--minShapes=input:1x3x224x224", "--optShapes=input:4x3x224x224",
         "--maxShapes=input:16x3x224x224", "--memPoolSize=workspace:512",
         "--profilingVerbosity=detailed", "--skipInference"]
IMAGE_BYTES = 3 * 224 * 224 * 4
OUTPUT_BYTES = 1000 * 4


def logged(cmd, log):
    with log.open("x") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{log.name} 执行失败，详见 {log}\n" + log.read_text(errors="replace")[-1400:])


def build_engine(folder, exe, model, precision):
    engine = folder / f"{precision}.engine"
    layers = folder / f"{precision}.layers.json"
    flags = BUILD + (["--fp16"] if precision == "mix" else [])
    print(f"构建 {precision} 引擎，详细日志见 {precision}.build.log", flush=True)
    logged([exe, f"--onnx={model}", f"--saveEngine={engine}",
            f"--exportLayerInfo={layers}", *flags], folder / f"{precision}.build.log")
    if not engine.stat().st_size:
        raise ValueError(f"{precision} 引擎为空")
    # 仅标记层张量中是否有 FP16 证据，不能据此判断所有内核的计算精度。
    evidence = "unknown"
    if layers.is_file():
        info = layers.read_text(errors="replace")
        if re.search(r'"Format/Datatype"\s*:\s*"[^"]*(?:FP16|Half|Float16)', info, re.I):
            evidence = "observed"
    return dict(flags=flags, engine_sha256=digest(engine), bytes=engine.stat().st_size,
                fp16_layer_hint=evidence)


def logits(path, n):
    raw = path.read_bytes()
    if len(raw) != OUTPUT_BYTES * n:
        raise ValueError(f"{path.name}: 输出维度错误")
    values = struct.unpack(f"<{n*1000}f", raw)
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{path.name}: 输出含 NaN/Inf")
    return values


def compare(y, ref, strict=False):
    if len(y) != len(ref) or not y or len(y) % 1000:
        raise ValueError("ResNet-18 输出大小不符")
    errors = [abs(a-b) for a, b in zip(y, ref)]
    if strict and any(e > 1e-5 + 1e-4*abs(b) for e, b in zip(errors, ref)):
        raise ValueError(f"FP32 未通过 PyTorch 对照，最大绝对误差 {max(errors):.8g}")
    def top1(row):
        return max(range(1000), key=row.__getitem__)
    agreed = sum(top1(y[i:i+1000]) == top1(ref[i:i+1000]) for i in range(0, len(y), 1000))
    return dict(max_abs=max(errors), mean_abs=fmean(errors), top1_agree=agreed)


def validate(folder, binaries, data_dir, batches):
    # 复用第一阶段的不同输入前缀。NaN、尺寸不符或 FP32 超过原验收阈值会中止实验。
    x = (data_dir / "inputs.bin").read_bytes()
    reference = (data_dir / "pytorch16.bin").read_bytes()
    if len(x) != 16 * IMAGE_BYTES or len(reference) != 16 * OUTPUT_BYTES:
        raise ValueError("第一阶段的输入或 PyTorch 参考值不完整")
    comparisons = []
    for n in batches:
        inp = folder / f"input_{n}.bin"
        ref = folder / f"torch_{n}.bin"
        inp.write_bytes(x[:n*IMAGE_BYTES])
        ref.write_bytes(reference[:n*OUTPUT_BYTES])
        outputs = {"torch": logits(ref, n)}
        for p in PRECISIONS:
            dest = folder / f"{p}_{n}.bin"
            logged([binaries / "mini_infer_demo", folder / f"{p}.engine", inp, dest],
                   folder / f"{p}_{n}.check.log")
            outputs[p] = logits(dest, n)
        for p, target in (("fp32", "torch"), ("mix", "torch"), ("mix", "fp32")):
            result = compare(outputs[p], outputs[target], strict=p == "fp32")
            comparisons.append(dict(batch=n, output=p, reference=target, **result))
        print(f"N={n} FP32 对照通过，混合精度相对 PyTorch 的最大绝对误差 "
              f"{comparisons[-2]['max_abs']:.6g}", flush=True)
    return comparisons


def stem(folder, n, p, mode, i):
    return folder / f"n{n}_{p}_{mode}_r{i+1}"


def measure(folder, binaries, cfg):
    schedule = cfg["schedule"]
    for i in range(cfg["rounds"]):
        # 反向交替扫批量。每种批量内轮换四组，避免某一精度总在最后测。
        for spec in (schedule if i % 2 == 0 else reversed(schedule)):
            n = spec["batch"]
            print(f"[{i+1}/{cfg['rounds']}] N={n} 每组 {spec['iterations']} 次", flush=True)
            for idx in ORDERS[i % 4]:
                mode, p = CASES[idx]
                # 混合精度已在 validate 里单独和 PyTorch 对照。计时后的额外调用只校验
                # 同一引擎的结果可复现，不能把 FP32 的数值容差直接套在 FP16 上。
                ref = "torch" if p == "fp32" else "mix"
                args = SimpleNamespace(binary=binaries / "mini_infer_bench",
                                       engine=folder / f"{p}.engine", input=folder / f"input_{n}.bin",
                                       reference=folder / f"{ref}_{n}.bin",
                                       warmup=spec["warmup"], iterations=spec["iterations"])
                run_case(args, stem(folder, n, p, mode, i), mode, "pinned")


def write_csv(folder, name, rows):
    with (folder / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(folder, spec, p, mode, rounds, records, metrics):
    n = spec["batch"]
    per_round = []
    total = 0.
    pooled = {}
    for i in range(rounds):
        prefix = stem(folder, n, p, mode, i)
        data, wall = read_case(prefix, mode, "pinned", spec)
        if f"\nbatch={n} " not in prefix.with_suffix(".log").read_text():
            raise ValueError(f"{prefix.name}: 批量标记不一致")
        total += wall
        for key, vals in data.items():
            pooled.setdefault(key, []).extend(vals)
        mean, p50, p95, p99 = stats(data["host_ms"])
        per_round.append(mean)
        records.append(dict(batch=n, precision=p, mode=mode, round=i+1, mean_ms=mean,
                            p50_ms=p50, p95_ms=p95, p99_ms=p99,
                            images_s=n*spec["iterations"]/wall))
    result = {}
    for key, vals in pooled.items():
        mean, p50, p95, p99 = stats(vals)
        result[key] = mean
        if key == "host_ms":
            result.update(p50=p50, p95=p95, p99=p99)
        metrics.append(dict(batch=n, precision=p, mode=mode, metric=key, mean=mean,
                            p50=p50, p95=p95, p99=p99))
    result.update(per_round=per_round, requests_s=len(pooled["host_ms"])/total)
    return result


def summarize(folder):
    cfg = json.loads((folder / "config.json").read_text())
    rounds = cfg["rounds"]
    rows, records, metrics, pairs = [], [], [], []
    for spec in cfg["schedule"]:
        n = spec["batch"]
        for p in PRECISIONS:
            base, stage = (aggregate(folder, spec, p, mode, rounds, records, metrics)
                           for mode in ("baseline", "stages"))
            if stage["stream_ms"] <= 0:
                raise ValueError("CUDA 流区间无效")
            rows.append(dict(batch=n, precision=p, mean_ms=base["host_ms"], p50_ms=base["p50"],
                             p95_ms=base["p95"], p99_ms=base["p99"], requests_s=base["requests_s"],
                             images_s=n*base["requests_s"], h2d_ms=stage["h2d_ms"],
                             compute_ms=stage["compute_ms"], d2h_ms=stage["d2h_ms"],
                             stream_ms=stage["stream_ms"],
                             transfer_pct=100*(stage["h2d_ms"]+stage["d2h_ms"])/stage["stream_ms"]))
            if p == "fp32":
                baseline = base
        old, new = rows[-2:]
        pairs.append(dict(batch=n, latency_drop_pct=100*(1-new["mean_ms"]/old["mean_ms"]),
                          p95_drop_pct=100*(1-new["p95_ms"]/old["p95_ms"]),
                          speedup=old["mean_ms"]/new["mean_ms"],
                          throughput_gain_pct=100*(new["images_s"]/old["images_s"]-1),
                          mix_faster_rounds=sum(y < x for x, y in zip(baseline["per_round"],base["per_round"]))))
    write_csv(folder, "performance.csv", rows)
    write_csv(folder, "comparison.csv", pairs)
    write_csv(folder, "numeric.csv", cfg["numeric"])
    write_csv(folder, "rounds.csv", records)
    write_csv(folder, "metrics.csv", metrics)
    lines = [f"ResNet-18 | {cfg['machine']} | 锁页内存 | FP32 I/O | 关闭 TF32 | {rounds} 轮",
             "FP32 为基准。mix 允许 TensorRT 选择 FP16。延迟为每批毫秒，吞吐量为图片/秒。",
             "基准组关闭打点，最后四列来自独立的 CUDA Event 打点组。",
             " N  mode     mean     P50     P95     P99     img/s     H2D    infer     D2H   I/O%"]
    for r in rows:
        lines.append("{batch:2d}  {precision:4s} {mean_ms:8.3f} {p50_ms:7.3f} {p95_ms:7.3f} "
                     "{p99_ms:7.3f} {images_s:9.2f} {h2d_ms:7.4f} {compute_ms:8.4f} "
                     "{d2h_ms:7.4f} {transfer_pct:6.2f}".format(**r))
    lines.extend(["", "与 FP32 相比，正数代表改善，最后一列为 mix 平均延迟更低的轮数。"])
    for pair in pairs:
        lines.append(("N={batch:2d}  平均延迟降低 {latency_drop_pct:+.2f}%  P95 降低 {p95_drop_pct:+.2f}%  "
                      "吞吐提升 {throughput_gain_pct:+.2f}%  {mix_faster_rounds}/").format(**pair)+str(rounds))
    lines += ["", "与 PyTorch 逐图参考对比，Top-1 一致数仅反映随机输入下的输出一致性。"]
    for v in cfg["numeric"]:
        if v["reference"] == "torch":
            lines.append("N={batch:2d} {output:4s}  max_abs={max_abs:.6g}  MAE={mean_abs:.6g}  "
                         "Top-1={top1_agree}/{batch}".format(**v))
    if cfg["engines"]["mix"]["fp16_layer_hint"] != "observed":
        lines.append("注意，未从层信息确认 FP16 张量，请检查 mix.layers.json 后再解释收益。")
    lines.append("I/O% = (H2D + D2H) / 流区间。占比上升时需同时查看绝对耗时。")
    text = "\n".join(lines) + "\n"
    (folder / "summary.txt").write_text(text, encoding="utf-8")
    print(text, end="")



def archive(folder, cfg):
    names = ["config.json", "summary.txt", "performance.csv", "comparison.csv",
             "numeric.csv", "rounds.csv", "metrics.csv"]
    for p in PRECISIONS:
        if (folder / f"{p}.layers.json").is_file():
            names.append(f"{p}.layers.json")
    for spec in cfg["schedule"]:
        for mode, p in CASES:
            for i in range(cfg["rounds"]):
                file = stem(folder, spec["batch"], p, mode, i)
                names.extend([file.name+".csv", file.name+".log"])
    bundle = folder / "precision-results.zip"
    with zipfile.ZipFile(bundle, "x", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(folder / name, name)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path.home()/"MiniInfer-OrinNX")
    parser.add_argument("--bin-dir", type=Path, default=Path("build/gpu"))
    parser.add_argument("--trtexec", default=shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec")
    parser.add_argument("--output-root", type=Path, default=Path("build"))
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iterations", type=int, help="每个批量固定的正式请求数")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--quick", action="store_true", help="每组仅跑 1 轮，预热 5 次，正式 20 次")
    parser.add_argument("--summarize", type=Path, help="在解压的结果目录中重新核对、统计原始记录")
    args = parser.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.quick:
        args.rounds, args.warmup, args.iterations = 1, 5, 20
    if (args.rounds < 1 or (args.iterations is not None and args.iterations < 1)
            or (args.warmup is not None and args.warmup < 0)):
        parser.error("轮数、采样数必须为正数，预热次数不能为负")
    if len(set(args.batches)) != len(args.batches) or any(not 1 <= n <= 16 for n in args.batches):
        parser.error("批量须为 1 到 16 之间的不重复整数")
    data = args.assets / "data"
    model = args.assets / "models/resnet18_dynamic.onnx"
    files = (model, data/"inputs.bin", data/"pytorch16.bin")
    for path in (*files, args.bin_dir/"mini_infer_bench", args.bin_dir/"mini_infer_demo", Path(args.trtexec)):
        if not path.is_file():
            parser.error(f"缺少文件 {path}")
    args.output_root.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix="precision-", dir=args.output_root.resolve()))
    print("实验目录", folder, flush=True)
    schedule = [dict(batch=n, iterations=args.iterations or max(100, math.ceil(1000/n)),
                     warmup=args.warmup if args.warmup is not None else max(20, math.ceil(100/n)))
                for n in args.batches]
    cfg = dict(machine=platform.machine(), schedule=schedule, rounds=args.rounds, order=ORDERS,
               cases=CASES, inputs={f.name:digest(f) for f in files},
               benchmark_sha256=digest(args.bin_dir/"mini_infer_bench"))
    device = Path("/proc/device-tree/model")
    if device.is_file():
        cfg["device"] = device.read_text(errors="replace").rstrip("\x00\n")
    power = folder.parent / "power.log"
    if power.is_file():
        power_log = power.read_text(errors="replace")
        match = re.search(r"NV Power Mode:\s*([\w-]+)", power_log)
        cfg["power_mode"] = match[1] if match else "unknown"
        cfg["power_query_warning"] = "ERROR" in power_log
    cfg["engines"] = {p:build_engine(folder, args.trtexec, model, p) for p in PRECISIONS}
    build_log = (folder / "mix.build.log").read_text(errors="replace")
    for key in ("TensorRT version", "Selected Device"):
        match = re.search(re.escape(key)+r": *([^\r\n]+)", build_log)
        if match:
            cfg[key] = match[1]
    cfg["numeric"] = validate(folder, args.bin_dir, data, args.batches)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    measure(folder, args.bin_dir, cfg)
    summarize(folder)
    print("结果压缩包", archive(folder, cfg), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"ERROR: {exc}")

