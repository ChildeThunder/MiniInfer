"""Run from project root without a profiler. 0=sync, 1/2=one/two async units."""
import itertools
from pathlib import Path
from statistics import median
import subprocess
import sys

exe = Path(sys.argv[1]) / "mini_infer_async_bench"
engine = "models/resnet18_dynamic.engine"
inputs = {1:"data/input.bin",16:"build/day32_intro/ab16.bin"}
rates = {(n,k): [] for n in inputs for k in range(3)}
cpu = {key:[] for key in rates}
checksums = {}
for index, order in enumerate(itertools.permutations(range(3)), 1):
    for n in ((1,16) if index%2 else (16,1)):
        for k in order:
            log = subprocess.check_output([exe,engine,inputs[n],str(k),"64","256"],
                                          text=True, timeout=45).strip()
            print(f"round={index} {log}", flush=True)
            result = dict(x.split("=",1) for x in log.split())
            if (int(result["n"]) != n or int(result["units"]) != k
                    or result["checksum"] != checksums.setdefault(n,result["checksum"])):
                raise RuntimeError(log)
            rates[n,k].append(float(result["images_s"]))
            cpu[n,k].append(float(result["process_cpu_s"])/int(result["count"])*1000)
for n in inputs:
    for k in range(3):
        r = rates[n,k]
        print(f"N={n} units={k} median_images/s={median(r):.2f} range={min(r):.2f}..{max(r):.2f} "
              f"process_CPU_ms/batch={median(cpu[n,k]):.3f}")
    for k in [0,1]:
        a,b = rates[n,k], rates[n,2]
        print(f"N={n} {k} -> 2: {median(b)/median(a)-1:+.2%}, wins={sum(x<y for x,y in zip(a,b))}/6")
