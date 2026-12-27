"""Read the two-unit mini_infer_async_bench capture. Times from Nsight are ns."""
from itertools import combinations
from pathlib import Path
import sqlite3
import sys

def overlap(left, right):
    # Each lane has nonoverlapping, sorted intervals. Compare half-open time spans.
    i = j = count = total = 0
    while i < len(left) and j < len(right):
        a,b = left[i]
        c,d = right[j]
        delta = min(b,d) - max(a,c)
        if delta > 0:
            total += delta
            count += 1
        if b <= d:
            i += 1
        else:
            j += 1
    return count, total

for file in sys.argv[1:]:
    db = sqlite3.connect(Path(file).resolve().as_uri() + "?mode=ro", uri=True)
    (lo,hi), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='measurement'").fetchall()
    def intervals(query,*args):
        rows = db.execute("SELECT start,end FROM "+query+" AND start>=? AND end<=? ORDER BY start",
                          (*args,lo,hi)).fetchall()
        if any(x[1]>y[0] for x,y in zip(rows,rows[1:])):
            raise ValueError(query)
        return rows
    def groups(table):
        streams = db.execute("SELECT DISTINCT streamId FROM "+table+" WHERE start>=? AND end<=? ORDER BY 1",
                             (lo,hi)).fetchall()
        return {sid:intervals(table+" WHERE streamId=?",sid) for sid, in streams}
    units = [intervals("NVTX_EVENTS WHERE text LIKE ?",f"unit={i} %") for i in range(2)]
    kernels = groups("CUPTI_ACTIVITY_KIND_KERNEL")
    copies = groups("CUPTI_ACTIVITY_KIND_MEMCPY")
    print(Path(file).name, "measurement_ns",hi-lo)
    print("NVTX per unit",list(map(len,units)),"overlapping pairs and ns",overlap(*units))
    print("kernel counts",{k:len(v) for k,v in kernels.items()})
    print("I/O stream copy counts",{k:len(v) for k,v in copies.items()})
    if len(copies)!=2 or sum(map(len,units))!=96 or sum(map(len,copies.values()))!=192:
        raise ValueError("expected 2 active I/O streams, 96 requests and 192 copies")
    a,b=copies
    print("main streams",a,b,"kernel pairs and ns",overlap(kernels[a],kernels[b]))
    for i,j in combinations(kernels,2):
        if (i,j)!=(a,b):
            print("other kernel pair",i,j,overlap(kernels[i],kernels[j]))
    for i in copies:
        for j in kernels:
            if i!=j:
                print("copy vs kernel", i,j,overlap(copies[i],kernels[j]))
    print("copy vs copy",overlap(*copies.values()))
    for table,prefix in [("CUPTI_ACTIVITY_KIND_RUNTIME","cudaLaunchHostFunc%"),
                         ("CUPTI_ACTIVITY_KIND_RUNTIME","cudaStreamQuery%"),
                         ("OSRT_API","epoll_wait")]:
        row=db.execute("SELECT count(*) FROM "+table+""" r JOIN StringIds s ON r.nameId=s.id
               WHERE s.value LIKE ? AND r.start>=? AND r.end<=?""",(prefix,lo,hi)).fetchone()
        print(prefix,row[0])
    db.close()
