"""Uncovered time between consecutive GPU D2H and H2D transfers in the measured region."""
import sqlite3
import statistics
import sys
from pathlib import Path

for file in sys.argv[1:]:
    db = sqlite3.connect(Path(file).resolve().as_uri()+"?mode=ro", uri=True)
    (lo,hi), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='measurement'").fetchall()
    # Match the submitting API to the CPU range and keep the full GPU interval.
    transfers = list(db.execute("""
        SELECT m.start,m.end,m.copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON m.correlationId=r.correlationId
        WHERE r.start>=? AND r.end<=? AND m.copyKind IN (1,2) ORDER BY m.start""", (lo,hi)))
    if [kind for _,_,kind in transfers] != [1,2]*96:
        raise ValueError("Transfers do not alternate, cannot interpret idle gap")
    gaps = [transfers[i+1][0] - transfers[i][1] for i in range(1,len(transfers)-1,2)]
    print(Path(file).name, "D2H->next H2D", len(gaps), "median_us", statistics.median(gaps)/1000,
          "mean_us", round(statistics.mean(gaps)/1000,3), "min_us", min(gaps)/1000, "max_us", max(gaps)/1000)
    db.close()
