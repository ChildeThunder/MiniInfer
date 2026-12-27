"""Summarize the unprofiled comparison and the separate Nsight Systems run."""
from pathlib import Path
from statistics import median
import sqlite3
import sys

lab = Path(__file__).resolve().parent
rows = {m: [] for m in (1, 3, 16)}
for run in (1, 2, 3):
    for line in (lab / f"paired{run}.log").read_text().splitlines():
        if line[0].isdigit():
            m, _, a, b = line.split(",")
            rows[int(m)].append((float(a), float(b)))
print("Unprofiled CUDA event intervals, medians of 120 round means in us")
for m, pairs in rows.items():
    assert len(pairs) == 120 and min(map(min, pairs)) > 0
    print(f"M={m}: direct={median(a for a,b in pairs):.5f} staged={median(b for a,b in pairs):.5f}"
          f" staged_faster={sum(b<a for a,b in pairs)}/120")

if len(sys.argv) == 1:
    sys.exit(0)
db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
events = db.execute("""
    SELECT names.value, k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
    JOIN StringIds AS names ON names.id=k.shortName
    WHERE k.gridX=63 AND names.value IN ('linear_bias','linear_strided')
    ORDER BY k.start
""").fetchall()
warmup = 1 + 200
measured = 40 * 200
segment = 2 * (warmup + measured)
assert len(events) == len(rows) * segment
print("Separate Nsight Systems recording: individual GPU durations excluding warmup in us")
for m in rows:
    for name in ("linear_strided", "linear_bias"):
        # Verify and strip the comparison, warmup and other path in this M's segment.
        samples = [ns/1000 for op, ns in events[:segment] if op == name][warmup:]
        assert len(samples) == 8000 and min(samples) > 0
        print(f"M={m} {name} count={len(samples)} median={median(samples):.4f} "
              f"p95={sorted(samples)[7599]:.4f}")
    events = events[segment:]
