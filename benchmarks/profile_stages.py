"""交替测量 FP32 Batch=1 的主机延迟与 CUDA 流区间，只依赖 Python 标准库。"""
import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU = ("prepare_ms", "submit_h2d_ms", "submit_compute_ms", "submit_d2h_ms", "sync_ms", "result_ms")
GPU = ("h2d_ms", "compute_ms", "d2h_ms")
MODES = ("baseline", "stages")
MEMORY = ("pinned", "pageable")
CASES = [(m, mem) for m in MODES for mem in MEMORY]
# 四轮中，每种配置在每个位置各出现一次，且每对相邻配置的先后顺序平衡。
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def run_case(args, dest, mode, mem):
    cmd = [args.binary, args.engine, args.input, "--csv", "--reference", args.reference,
           "--warmup", str(args.warmup), "--iterations", str(args.iterations)]
    if mode == "stages":
        cmd.append("--stages")
    if mem == "pageable":
        cmd.append("--pageable")
    with dest.with_suffix(".csv").open("x") as samples, dest.with_suffix(".log").open("x") as log:
        result = subprocess.run(cmd, stdout=samples, stderr=log)
    if result.returncode:
        raise RuntimeError(dest.with_suffix(".log").read_text()[-1500:])


def read_case(dest, mode, mem, config):
    log = dest.with_suffix(".log").read_text()
    header = next((line for line in log.splitlines() if line.startswith("mode=")), "")
    fields = dict(word.split("=", 1) for word in header.split())
    seconds = float(fields.get("wall_s", "nan"))
    if (not math.isfinite(seconds) or seconds <= 0 or fields.get("mode") != mode
            or fields.get("host_memory") != mem or "FP32 reference PASS" not in log
            or fields.get("warmup") != str(config["warmup"])
            or fields.get("iterations") != str(config["iterations"])):
        raise ValueError(f"{dest}: 运行配置或参考值校验不符")
    columns = ["host_ms"]
    if mode == "stages":
        columns.extend((*GPU, "stream_ms", *CPU))
    data = {name: [] for name in columns}
    with dest.with_suffix(".csv").open(newline="") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ["iteration", *columns]:
            raise ValueError(f"{dest}: CSV 表头与当前版本不符")
        for index, row in enumerate(rows, 1):
            if None in row or None in row.values() or row["iteration"] != str(index):
                raise ValueError(f"{dest}: 第 {index} 行缺失或错位")
            vals = {name: float(row[name]) for name in columns}
            if not all(math.isfinite(t) and t >= 0 for t in vals.values()) or vals["host_ms"] <= 0:
                raise ValueError(f"{dest}: 第 {index} 行有无效时间")
            if mode == "stages":
                if abs(sum(vals[k] for k in CPU) - vals["host_ms"]) > 1e-7:
                    raise ValueError(f"{dest}: 第 {index} 行主机区间之和不符")
                # CUDA Event 以 float 返回，允许独立换算成毫秒时的舍入差异。
                if not math.isclose(sum(vals[k] for k in GPU), vals["stream_ms"],
                                    rel_tol=1e-5, abs_tol=1e-5):
                    raise ValueError(f"{dest}: 第 {index} 行 CUDA 区间之和不符")
            for name, value in vals.items():
                data[name].append(value)
    if len(data["host_ms"]) != config["iterations"]:
        raise ValueError(f"{dest}: 正式样本数不符")
    return data, seconds


def stats(values):
    x = sorted(values)
    return [statistics.fmean(x), *(x[math.ceil(p * len(x) / 100) - 1] for p in (50, 95, 99))]


def summarize(folder):
    cfg = json.loads((folder / "config.json").read_text())
    rounds = cfg["rounds"]
    table, records, rates = {}, [], {}
    for mode, mem in CASES:
        total = 0.
        pooled = {}
        for i in range(1, rounds + 1):
            data, wall = read_case(folder / f"{mode}_{mem}_{i}", mode, mem, cfg)
            total += wall
            for name, values in data.items():
                pooled.setdefault(name, []).extend(values)
            records.append([i, mode, mem, *stats(data["host_ms"]), len(data["host_ms"]) / wall])
        for name, values in pooled.items():
            table[mode, mem, name] = stats(values)
        rates[mode, mem] = len(pooled["host_ms"]) / total
    with (folder / "rounds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "mode", "memory", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "requests_s"])
        writer.writerows(records)
    with (folder / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "memory", "metric", "mean_ms", "p50_ms", "p95_ms", "p99_ms"])
        for key, values in table.items():
            writer.writerow([*key, *values])

    lines = [f"FP32 Batch=1 | 每组 {rounds} 轮，每轮预热 {cfg['warmup']} 次、采样 {cfg['iterations']} 次",
             "所有轮次 FP32 参考值校验通过。时间单位为 ms。", "",
             "基准（关闭打点）", "memory          mean       P50       P95       P99   requests/s"]
    for mem in MEMORY:
        values = table["baseline", mem, "host_ms"]
        lines.append(f"{mem:<10}" + "".join(f"{v:10.5f}" for v in values) + f"{rates['baseline', mem]:13.2f}")
    times = {(i, mem): mean for i, mode, mem, mean, *_ in records if mode == "baseline"}
    wins = sum(times[i, "pinned"] < times[i, "pageable"] for i in range(1, rounds + 1))
    lines.append(f"同轮基准中，锁页内存平均延迟更低的轮次为 {wins}/{rounds}。")
    for title, names in [("主机时间线", ("host_ms", *CPU)), ("CUDA 流时间线", ("stream_ms", *GPU))]:
        lines.extend(["", title + "（打点组，差值为普通内存减锁页内存）",
                      "metric               pinned均值  pageable均值    均值差    pinned P95  pageable P95"])
        for name in names:
            p, q = (table["stages", mem, name] for mem in MEMORY)
            lines.append(f"{name:<20} {p[0]:10.6f}   {q[0]:10.6f}  {q[0]-p[0]:+10.6f} {p[2]:11.6f} {q[2]:12.6f}")
    lines.append("")
    for mem in MEMORY:
        means = {k: table["stages", mem, k][0] for k in (*GPU, "stream_ms", "host_ms")}
        stream = means["stream_ms"]
        share = f"{100*(means['h2d_ms']+means['d2h_ms'])/stream:.2f}%" if stream else "N/A"
        delta = means["host_ms"] - table["baseline", mem, "host_ms"][0]
        lines.append(f"{mem}: H2D+D2H 占流区间 {share}，打点组相对基准的主机均值差 {delta:+.6f} ms")
    lines.append("两条时间线存在重叠，不能相加。各阶段 P95 也不能相加。流区间可能包含等待提交的空隙。")
    text = "\n".join(lines) + "\n"
    (folder / "summary.txt").write_text(text, encoding="utf-8")
    print(text, end="")


def archive_results(folder, rounds):
    # 仅打包实验数据，避免把模型、构建产物或其他实验的文件一并带出。
    archive = folder / "stage-results.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for name in ("config.json", "summary.txt", "metrics.csv", "rounds.csv"):
            z.write(folder / name, name)
        for mode, mem in CASES:
            for i in range(1, rounds + 1):
                for suffix in (".csv", ".log"):
                    name = f"{mode}_{mem}_{i}{suffix}"
                    z.write(folder / name, name)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/gpu/mini_infer_bench")
    parser.add_argument("--engine", type=Path, default=ROOT / "models/resnet18_dynamic.engine")
    parser.add_argument("--input", type=Path, default=ROOT / "data/input.bin")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/reference.bin")
    parser.add_argument("--output-root", type=Path, default=ROOT / "build")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--summarize", type=Path, help="只复算已有结果，不执行推理")
    args = parser.parse_args()
    if args.summarize:
        return summarize(args.summarize)
    if args.warmup < 0 or min(args.rounds, args.iterations) < 1:
        parser.error("warmup 须为非负数，rounds 和 iterations 须为正数")
    for path in (args.binary, args.engine, args.input, args.reference):
        if not path.is_file():
            parser.error(f"缺少文件 {path}")
    if args.input.stat().st_size != 3 * 224 * 224 * 4 or args.reference.stat().st_size != 1000 * 4:
        parser.error("本实验要求单张 FP32 3×224×224 输入和 1000 个 FP32 参考值")
    args.output_root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="stages-", dir=args.output_root.resolve()))
    print("Results:", folder, flush=True)
    cfg = dict(rounds=args.rounds, iterations=args.iterations, warmup=args.warmup,
               engine=args.engine.name, machine=platform.machine(), order=ORDERS, cases=CASES,
               engine_sha256=digest(args.engine), input_sha256=digest(args.input),
               reference_sha256=digest(args.reference), benchmark_sha256=digest(args.binary))
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for i in range(args.rounds):
        for index in ORDERS[i % len(ORDERS)]:
            mode, mem = CASES[index]
            dest = folder / f"{mode}_{mem}_{i+1}"
            print(f"[{i+1}/{args.rounds}] {mode} {mem}", flush=True)
            run_case(args, dest, mode, mem)
    summarize(folder)
    print("结果压缩包", archive_results(folder, args.rounds), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"ERROR: {error}")
