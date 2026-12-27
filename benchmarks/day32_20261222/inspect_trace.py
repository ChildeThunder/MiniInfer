"""List intersections of kernel intervals on individual CUDA streams, in ns."""
import itertools
import sqlite3
import sys
from pathlib import Path

for file in sys.argv[1:]:
    db = sqlite3.connect(Path(file).resolve().as_uri() + "?mode=ro", uri=True)
    # Intervals on each stream do not overlap each other. Check before adding pairwise lengths.
    rows = list(db.execute("""
        SELECT streamId, count(*), sum(end - start) FROM CUPTI_ACTIVITY_KIND_KERNEL
        GROUP BY streamId ORDER BY streamId"""))
    if not rows or db.execute("""
        SELECT count(*) FROM (
          SELECT start, end, lag(end) OVER (PARTITION BY streamId ORDER BY start) AS prior_end
          FROM CUPTI_ACTIVITY_KIND_KERNEL)
        WHERE end <= start OR start < prior_end""").fetchone()[0]:
        raise ValueError("Missing, invalid or overlapping intervals within a lane")
    print(Path(file).name)
    for sid, count, active in rows:
        print(f"stream={sid} kernels={count} active_ns={active}")
    for (a, *_), (b, *_) in itertools.combinations(rows, 2):
        pairs, ns = db.execute("""
            SELECT count(*), coalesce(sum(min(a.end,b.end) - max(a.start,b.start)),0)
            FROM CUPTI_ACTIVITY_KIND_KERNEL a JOIN CUPTI_ACTIVITY_KIND_KERNEL b
            ON a.start < b.end AND b.start < a.end
            WHERE a.streamId = ? AND b.streamId = ?""", (a,b)).fetchone()
        print(f"{a} vs {b} overlapping_pairs={pairs} intersection_ns={ns}")
    copy_overlap = db.execute("""
        SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN CUPTI_ACTIVITY_KIND_KERNEL k
        ON m.start < k.end AND k.start < m.end WHERE m.copyKind IN (1,2)
    """).fetchone()[0]
    print(f"H2D/D2H vs kernels overlapping_pairs={copy_overlap}")
    db.close()
