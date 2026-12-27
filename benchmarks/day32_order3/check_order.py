"""Inspect CPU submission order and GPU kernel overlap separately in day32_order3 traces."""
import sqlite3
from pathlib import Path
from statistics import median

def verify(file, marker):
    db=sqlite3.connect(file.resolve().as_uri()+'?mode=ro',uri=True)
    windows=list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start",(marker,)))
    assert len(windows)==(48 if marker=='ready_pair' else 1)
    pairs=0
    overlap=[]
    requests=0
    ops=[]
    for category,kind in [('KERNEL','0'),('MEMCPY','g.copyKind')]:
        ops+=db.execute(f"""SELECT r.start, r.end, g.start,g.end,g.streamId,{kind}
            FROM CUPTI_ACTIVITY_KIND_{category} g JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON r.correlationId=g.correlationId""").fetchall()
    ops.sort()
    for lo,hi in windows:
        work=[x for x in ops if lo<=x[0] and x[1]<=hi]
        main={x[4] for x in work if x[5]}
        assert len(main)==2
        work=[x for x in work if x[4] in main]
        count=2 if marker=='ready_pair' else 96
        # The fixed ResNet18 engine here issues 31 kernels on its main stream.
        assert len(work)==33*count
        requests+=count
        i=0
        while i<len(work):
            sa=work[i][4]
            assert work[i][5]==1
            ka=[(sa,0)]*31
            pair=work[i+1][5]==1
            expected=[(sa,1)]+ka+[(sa,2)]
            if pair:
                sb=work[i+1][4]
                assert sa!=sb
                expected=[(sa,1),(sb,1)]+ka+[(sb,0)]*31+[(sa,2),(sb,2)]
                pairs+=1
            assert [r[4:] for r in work[i:i+len(expected)]]==expected
            i+=len(expected)
        if marker=='ready_pair':
            a,b=main
            left=[v for v in work if v[4:]==(a,0)]
            right=[v for v in work if v[4:]==(b,0)]
            assert len(left)==len(right)==31
            overlap.append(sum(max(0,min(e,w)-max(s,v))
                        for _,_,s,e,_,_ in left for _,_,v,w,_,_ in right)/1000)
    if marker=='ready_pair':
        assert pairs==(48 if 'new' in file.name else 0)
    print(file.name,'requests',requests,'order3_pairs',pairs,'single_submissions',requests-2*pairs,
          f'cross_main_overlap_pairs={sum(t>0 for t in overlap)}/48 median_us={median(overlap):.3f}' if overlap else '')
    db.close()

if __name__=='__main__':
    build=Path("build/day32_order3")
    for n in (1,16):
        for mode in ('old','new'):
            verify(build/f"ready_{mode}_{n}.sqlite",'ready_pair')
        verify(build/f'flow{n}.sqlite','measurement')
