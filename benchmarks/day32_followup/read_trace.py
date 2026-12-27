"""Compare our original timeline to controlled pairs. All GPU times are Nsight ns.
Use CUDA API correlation IDs to select the work issued in each CPU NVTX range.
No assumption that neighboring intervals mean overlapping kernels.
"""
import json
import sys
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
import sqlite3
from statistics import median

root = Path("build/day32")
capture = Path(sys.argv[1]) if len(sys.argv)>1 else root/"followup"
folder = capture if len(sys.argv)>1 else Path(__file__).parent
def read(file, labels):
    db = sqlite3.connect(file.resolve().as_uri()+"?mode=ro",uri=True)
    markers = [(lo,hi,text) for lo,hi,text in db.execute(
        "SELECT start,end,text FROM NVTX_EVENTS ORDER BY start") if text in labels]
    # Use kernel and memcpy times, not the launch API duration, for GPU overlap.
    events = []
    for kind, table in [('0','KERNEL'),('g.copyKind','MEMCPY')]:
        events.extend(db.execute(f"""SELECT r.start,r.end,g.start,g.end,g.streamId,{kind}
            FROM CUPTI_ACTIVITY_KIND_{table} g JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON g.correlationId=r.correlationId ORDER BY r.start"""))
    db.close()
    by_cpu=sorted(events)
    i=0
    for lo,hi,text in markers:
        while i<len(by_cpu) and by_cpu[i][0]<lo:
            i+=1
        group=[]
        while i<len(by_cpu) and by_cpu[i][0]<hi:
            assert by_cpu[i][1]<=hi
            group.append(by_cpu[i])
            i+=1
        yield text,group

def overlap(a,b):
    return sum(max(0,min(end,stop)-max(start,begin))
               for _,_,start,end,_,_ in a for _,_,begin,stop,_,_ in b)

def production(n):
    (_,group),=read(root/f"mini{n}.sqlite",{"measurement"})
    main = set(e[4] for e in group if e[5])
    assert len(main)==2
    work=[x for x in group if x[4] in main]
    # H2D, all 31 main-stream launches, D2H, in CPU submission order, per request.
    req=[work[i:i+33] for i in range(0,len(work),33)]
    assert len(req)==96
    assert all([r[5] for r in job]==[1]+[0]*31+[2] and len({r[4] for r in job})==1 for job in req)
    assert all(job[0][3] <= job[1][2] and job[-2][3] <= job[-1][2] for job in req)
    pairs=list(pairwise(req))
    assert all(a[0][4]!=b[0][4] for a,b in pairs)
    early=sum(b[0][1]<a[-2][3] for a,b in pairs)
    submitted=sum(b[-1][1]<a[-2][3] for a,b in pairs)
    blocked=sum(b[0][2]>=a[-1][3] for a,b in pairs)
    print(f"MiniInfer N={n} pairs={len(pairs)} streams={sorted(main)}")
    print(f"  B's H2D API returned before A's last main kernel ended: {early}")
    print(f"  B's D2H API returned before A's last main kernel ended: {submitted}")
    print(f"  B's GPU H2D began only after A's GPU D2H ended: {blocked}")
    print("  median GPU gap_us",median(b[0][2]-a[-1][3] for a,b in pairs)/1000)
    assert all(overlap(a[1:-1],b[1:-1])==0 for a,b in pairs)
    return main

timelines={}
def controlled(n,initial=False):
    marks=("whole","lateD","earlyH","resident")
    prefix="order" if initial else "run"
    tests=list(read(capture/f"{prefix}{n}.sqlite",marks))
    samples=defaultdict(list)
    main=set(e[4] for _,group in tests for e in group if e[5])
    assert len(main)==2
    pattern=dict(whole=[1,2,1,2],lateD=[1,1,2,2],earlyH=[1,1,2,2],resident=[])
    assert Counter(label for label,_ in tests)=={k:24 for k in marks}
    results=defaultdict(list)
    for label,group in tests:
        assert [r[5] for r in group if r[5]]==pattern[label]
        kernels=[r for r in group if r[4] in main and not r[5]]
        assert len(kernels)==62
        a,b=kernels[:31],kernels[31:]
        assert len({r[4] for r in a})==len({r[4] for r in b})==1
        assert a[0][4]!=b[0][4]
        total=overlap(a,b)
        if label!="resident":
            ca,da=[r for r in group if r[4]==a[0][4] and r[5]]
            cb,db=[r for r in group if r[4]==b[0][4] and r[5]]
            assert ca[3]<=a[0][2] and a[-1][3]<=da[2] and cb[3]<=b[0][2] and b[-1][3]<=db[2]
            after=cb[2]>=da[3]
            ready=cb[3]<a[-1][3]
            if not initial and label in ("whole","lateD","earlyH"):
                if bool(total)!=ready: print(f'  {label} kernel overlap and early input readiness differ')
                items=[[ca,*a,da],[cb,*b,db]]
                samples[label].append([[[r[2]-ca[2],r[3]-ca[2]] for r in seq] for seq in items])
                if not ready and label!="whole":
                    print(f"  {label} pair {len(samples[label])} missed input window")
        else: after=ready=0
        results[label].append((total,after,ready))
    for label in marks:
        k,late,ready=zip(*results[label])
        print(f"  {label} {sum(t>0 for t in k)}/24 pairs overlap, main kernel intersection median_us={median(k)/1000:.3f}",
              f"B H2D after A D2H={sum(late)}, B H2D complete before A last kernel ends={sum(ready)}" if label!="resident" else "")
    if initial: return
    timelines[n]=dict(samples)
    # Unprofiled trials use both input copies, both output copies, and both synchronizations
    # except resident, which is not a comparable end-to-end transfer test.
    lines=(folder/f"timing{n}.log").read_text().splitlines()
    assert lines[-1].endswith("PASS") and len(lines)==259
    trials=[[float(t) for t in line.split()[1:]] for line in lines[2:-1]]
    first,late,early,_=zip(*trials)
    print(f"  unprofiled median elapsed ms per pair whole={median(first)/1000:.4f} lateD={median(late)/1000:.4f}"
          f" earlyH={median(early)/1000:.4f} lateD change={median(late)/median(first)-1:+.2%} wins={sum(y<x for x,y in zip(first,late))}/256")

for batch in (1,16):
    production(batch)
    if (capture/f'order{batch}.sqlite').exists():
        print(' First capture')
        controlled(batch,True)
    print(' Second capture')
    controlled(batch)
(capture/'timeline.json').write_text(json.dumps(timelines,separators=(',',':')))
