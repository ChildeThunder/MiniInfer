"""Check Nsight Systems SQLite export for the [B,A] / 16 / [B,A] run."""
import csv
from pathlib import Path
import sqlite3
import sys

db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
rows = db.execute("""
    SELECT m.streamId, src.label, dst.label, m.bytes
    FROM CUPTI_ACTIVITY_KIND_MEMCPY m
    JOIN ENUM_CUDA_MEM_KIND src ON src.id = m.srcKind
    JOIN ENUM_CUDA_MEM_KIND dst ON dst.id = m.dstKind
    WHERE m.copyKind IN (1,2) ORDER BY m.start
""").fetchall()
expected = []
for n in (2, 16, 2):
    expected.extend([("Pinned", "Device", 602112*n), ("Device", "Pinned", 4000*n)])
if [r[1:] for r in rows[-6:]] != expected or len({r[0] for r in rows[-6:]}) != 1:
    raise RuntimeError(rows)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["stage", "stream", "src", "dst", "bytes"])
for stage, row in zip(["init"]*(len(rows)-6) + ["N2_first"]*2 + ["N16"]*2 + ["N2_last"]*2, rows):
    writer.writerow([stage, *row])
