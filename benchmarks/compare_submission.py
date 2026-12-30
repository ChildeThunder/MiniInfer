"""两个闭环客户端，三种提交方式，六种交替次序。只依赖 Python 标准库。"""
import argparse
import csv
import hashlib
import itertools
import math
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODES = ("base", "direct", "dispatched")
PLUS_MODES = ("dispatched", "direct_plus", "dispatched_plus")
LOADS = ("1", "16", "mix")


def measure(exe, engine, folder, warmup, count, loads, modes=MODES):
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "manifest.txt").open("x") as manifest:
        print(f"clients=2 units=2 queue_capacity=2 warmup={warmup} count={count} per_client modes={','.join(modes)} loads={','.join(loads)}", file=manifest)
        for f in (exe, engine, ROOT/"data/input.bin", ROOT/"data/input_b.bin"):
            print(hashlib.sha256(f.read_bytes()).hexdigest(), f.name, file=manifest)
    # 每种方式在同一批量下排第一、第二、第三各两次；每轮还轮换负载的顺序。
    for r, order in enumerate(itertools.permutations(modes), 1):
        for load in loads[r % len(loads):] + loads[:r % len(loads)]:
            for mode in order:
                stem = folder / f"{load}_{r}_{mode}"
                cmd = [exe, engine, ROOT/"data/input.bin", ROOT/"data/input_b.bin",
                       mode, load, str(warmup), str(count)]
                with stem.with_suffix(".csv").open("x") as samples, stem.with_suffix(".log").open("x") as log:
                    result = subprocess.run(cmd, stdout=samples, stderr=log, timeout=90)
                if result.returncode:
                    raise RuntimeError(f"{stem}: {stem.with_suffix('.log').read_text()}")
                print(stem.name, stem.with_suffix(".log").read_text().strip(), flush=True)


def percentile(values, percent):
    return sorted(values)[math.ceil(len(values) * percent / 100) - 1]


def summarize(folder):
    count = int((folder/"manifest.txt").read_text().splitlines()[0].split("count=")[1].split()[0])
    line = (folder/"manifest.txt").read_text().splitlines()[0]
    # 旧测量目录没有 modes 字段，仍使用原来的三种模式复算。
    modes = tuple(line.split("modes=")[1].split()[0].split(",")) if "modes=" in line else MODES
    if modes not in (MODES, PLUS_MODES):
        raise ValueError("未知的对照组")
    loads = line.split("loads=")[1].split(",") if "loads=" in line else LOADS
    if any(load not in LOADS for load in loads):
        raise ValueError("未知负载")
    records = []
    pooled = {}
    for load, mode in itertools.product(loads, modes):
        for r in range(1, 7):
            stem = folder / f"{load}_{r}_{mode}"
            summary = dict(token.split("=") for token in stem.with_suffix(".log").read_text().splitlines()[-1].split())
            with stem.with_suffix(".csv").open() as f:
                rows = list(csv.DictReader(f))
            if (summary["mode"] != mode or summary["load"] != load or summary["verified"] != "1"
                    or len(rows) != 2*count or int(summary["count"]) != len(rows)):
                raise ValueError(f"未通过验收 {stem}")
            images = 0
            latencies = []
            for row, (c,i) in zip(rows, itertools.product(range(2), range(count))):
                n = int(row["batch"])
                if (int(row["client"]), int(row["iteration"]), n) != (c, i, (1,16)[(c+i)%2] if load=="mix" else int(load)):
                    raise ValueError(f"请求顺序或形状异常 {stem}")
                t, submit = float(row["latency_ms"]), float(row["submit_ms"])
                if not (math.isfinite(t) and 0 <= submit <= t):
                    raise ValueError(f"时间无效 {stem}")
                latencies.append(t)
                pooled.setdefault((load,mode,n), []).append(t)
                images += n
            wall, cpu = float(summary["wall_s"]), float(summary["cpu_s"])
            if not (0 < wall < math.inf and 0 <= cpu < math.inf and int(summary["images"]) == images):
                raise ValueError(f"计数或时间无效 {stem}")
            records.append(dict(load=load, mode=mode, run=r, rps=len(rows)/wall, images_s=images/wall,
                                cpu_cores=cpu/wall, cpu_ms_per_req=1000*cpu/len(rows),
                                p50=percentile(latencies,50), p95=percentile(latencies,95), p99=percentile(latencies,99)))
    reference = "B" if modes == PLUS_MODES else "base"
    print(f"load mode median_rps delta_vs_{reference} faster_rounds images/s CPU_cores CPU_ms/req | batch:p50,p95,p99_ms")
    for load in loads:
        for mode in modes:
            group = [x for x in records if x["load"]==load and x["mode"]==mode]
            def med(key):
                return statistics.median(x[key] for x in group)
            if mode == modes[0]:
                base = group
                baseline = med("rps")
            wins = sum(x["rps"] > b["rps"] for x,b in zip(group,base))
            print(load, mode, f'{med("rps"):.2f} {med("rps")/baseline-1:+.2%} {wins}/6 '
                  f'{med("images_s"):.2f} {med("cpu_cores"):.3f} {med("cpu_ms_per_req"):.3f}', end=" |")
            for n in (1,16):
                if (load,mode,n) in pooled:
                    vals=pooled[load,mode,n]
                    print(f' {n}:' + ','.join(f'{percentile(vals,p):.3f}' for p in (50,95,99)), end="")
            print()
    print(f"共核对 {len(records)} 组、{sum(map(len,pooled.values()))} 份结果。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="新输出目录，复算时传入已完成的目录")
    ap.add_argument("--build", type=Path, default=ROOT/"build/gpu")
    ap.add_argument("--engine", type=Path, default=ROOT/"models/resnet18_dynamic.engine")
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--load", choices=LOADS, help="只测一种负载，默认全部运行")
    ap.add_argument("--plus", action="store_true", help="以 B 为基线，对比 A+ 和 B+")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        measure(args.build/"mini_infer_submission_bench", args.engine, args.folder, args.warmup, args.count, (args.load,) if args.load else LOADS,
                PLUS_MODES if args.plus else MODES)
    summarize(args.folder)
