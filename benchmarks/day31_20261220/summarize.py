"""Read the standalone CUDA probe CSV and show medians, in microseconds."""
from collections import defaultdict
from csv import DictReader
from math import isfinite
from statistics import median
import sys

runs = defaultdict(lambda: defaultdict(list))
with open(sys.argv[1], newline="") as f:
    for row in DictReader(f):
        key = (int(row["N"]), row["dir"], row["host"])
        round_id = int(row["round"])
        t = (float(row["api_us"]), float(row["complete_us"]))
        if not (0 <= t[0] <= t[1] and isfinite(t[1])):
            raise ValueError(row)
        if int(row["bytes"]) != key[0] * {"H2D": 602112, "D2H": 4000}[key[1]]:
            raise ValueError(row)
        runs[key][round_id].append(t)

def medians(rows):
    return " ".join(f"{median(col):8.3f}" for col in zip(*rows))

print(" N dir host          API_us total_us   per round (API_us total_us)")
for n in (1, 16):
    for d in ("H2D", "D2H"):
        for host in ("pageable", "pinned"):
            rounds = runs[n,d,host]
            if sorted(rounds) != [1, 2, 3, 4] or any(len(r) != 200 for r in rounds.values()):
                raise ValueError("incomplete rounds")
            pooled = [x for group in rounds.values() for x in group]
            print(f"{n:2} {d} {host:9} {medians(pooled)}", *[medians(rounds[i]) for i in range(1,5)],sep=" | ")
