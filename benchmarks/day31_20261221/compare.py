"""Run from project root with Day 30/31 Release builds. Writes summaries to stdout."""
from itertools import permutations
from pathlib import Path
import statistics
import subprocess
import tempfile
import sys

WARMUP, ITERS = 50, 300
ENGINE = "models/resnet18_dynamic.engine"
old = Path(sys.argv[1] if len(sys.argv) > 1 else "build/day30") / "mini_infer_bench"
new = Path(sys.argv[2] if len(sys.argv) > 2 else "build/day31") / "mini_infer_bench"
modes = {"day30": [old], "pool_pageable": [new, "--pageable"], "pool_pinned": [new]}
times = {(n, mode): [] for n in (1, 16) for mode in modes}
print("round batch mode wall_s host_mean_ms p50_ms p95_ms")
with tempfile.TemporaryDirectory(dir=new.parent) as tmp:
    inputs = {1: Path("data/input.bin"), 16: Path(tmp) / "ab16.bin"}
    inputs[16].write_bytes((inputs[1].read_bytes() + Path("data/input_b.bin").read_bytes()) * 8)
    for r, order in enumerate(permutations(modes), 1):
        for n in ((1, 16) if r % 2 else (16, 1)):
            for key in order:
                exe, *flags = modes[key]
                cmd = [exe, ENGINE, inputs[n], "--warmup", str(WARMUP), "--iterations", str(ITERS), *flags]
                log = subprocess.check_output(cmd, text=True)
                fields = dict(x.split("=", 1) for x in log.split() if "=" in x)
                if (fields["mode"] != "baseline" or int(fields["batch"]) != n
                        or int(fields["iterations"]) != ITERS or int(fields["warmup"]) != WARMUP
                        or (exe == new and fields["host_memory"] != key.split("_")[1])):
                    raise RuntimeError(log)
                wall = float(fields["wall_s"])
                if not 0 < wall < float("inf"):
                    raise RuntimeError(log)
                times[n, key].append(wall)
                print(r, n, key, wall, fields["mean"], fields["p50"], fields["p95"], flush=True)

print("batch mode wall_ms_per_request samples_per_s round_min_ms round_max_ms")
for (n, key), runs in times.items():
    avg = statistics.mean(runs) / ITERS
    print(n, key, f"{avg*1000:.5f}", f"{n/avg:.2f}",
          f"{min(runs)*1000/ITERS:.5f}", f"{max(runs)*1000/ITERS:.5f}")
for n in (1,16):
    base, pageable, pinned = [times[n,k] for k in modes]
    print(f"N={n}: wall/request changes, day30 to pool_pageable {sum(pageable)/sum(base)-1:+.2%}, "
          f"pool_pageable to pool_pinned {sum(pinned)/sum(pageable)-1:+.2%}, "
          f"day30 to pool_pinned {sum(pinned)/sum(base)-1:+.2%}, "
          f"pinned faster than pool_pageable {sum(p < q for p,q in zip(pinned,pageable))}/6 rounds")
