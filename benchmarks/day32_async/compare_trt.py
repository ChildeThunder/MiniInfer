"""Warm cross-inference stream test on the same engine, outside Nsight."""
from pathlib import Path
from statistics import median
import os, re, subprocess, sys

out = Path(sys.argv[1])
out.mkdir()
exe = Path(os.environ["TENSORRT_ROOT"]) / "bin/trtexec"
for n, path in [(1,"data/input.bin"),(16,"build/day32_intro/ab16.bin")]:
    rates = {1:[],2:[]}
    for i, order in enumerate([(1,2),(2,1),(2,1),(1,2)],1):
        for streams in order:
            args = [exe,"--loadEngine=models/resnet18_dynamic.engine",f"--shapes=input:{n}x3x224x224",
                    f"--loadInputs=input:{path}","--warmUp=500","--duration=2","--iterations=100",
                    f"--infStreams={streams}"]
            log = subprocess.check_output(args, stderr=subprocess.STDOUT,text=True)
            (out/f"n{n}_r{i}_s{streams}.log").write_text(log)
            assert "&&&& PASSED" in log and "Data transfers: Enabled" in log
            qps = float(re.search(r"Throughput: ([0-9.]+) qps",log)[1])
            rates[streams].append(qps)
            print(f"N={n} round={i} streams={streams} batches/s={qps} images/s={qps*n}",flush=True)
    a,b=[median(rates[k])*n for k in [1,2]]
    print(f"N={n} median images/s {a:.2f} -> {b:.2f}, {b/a-1:+.2%}, wins={sum(x<y for x,y in zip(*rates.values()))}/4",flush=True)
