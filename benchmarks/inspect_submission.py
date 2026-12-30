"""复查提交线程数与 GPU 上的真实重叠，输入为本项目提交基准的 nsys SQLite 文件。"""
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(file):
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        (lo,hi), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='measurement'")
        ops = []
        for table, kind in [("KERNEL", "0"), ("MEMCPY", "g.copyKind")]:
            ops.extend(db.execute(f"""
                SELECT r.start,r.end,g.start,g.end,g.streamId,{kind},r.globalTid
                FROM CUPTI_ACTIVITY_KIND_{table} g JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
                ON r.correlationId=g.correlationId WHERE r.start>=? AND r.end<=?
                ORDER BY r.start""", (lo,hi)))
    finally:
        db.close()
    streams = {x[4] for x in ops if x[5] in (1,2)}
    if len(streams) != 2:
        raise ValueError(f"需要两条主流，实际为 {streams}")
    running = defaultdict(list)
    jobs = []
    for op in sorted(ops):
        stream,kind = op[4:6]
        if stream not in streams:
            continue
        job = running[stream]
        if (kind==1) != (len(job)==0):
            raise ValueError("缺少 H2D 或同一条流上的请求交叉")
        job.append(op)
        if kind==2:
            if len(job)<3 or any(x[5] for x in job[1:-1]) or len({x[6] for x in job})!=1:
                raise ValueError("主流上的内核或调用线程不匹配")
            jobs.append(job)
            del running[stream]
    if running or not jobs:
        raise ValueError("记录不完整")
    return sorted(jobs, key=lambda job:job[0][0])


def inspect(file):
    jobs=read(file)
    # A、B 表示按 H2D 调用开始时间排序的相邻异流请求。连续窗口可以共用一个请求。
    pairs=[(a,b) for a,b in zip(jobs,jobs[1:]) if a[0][4] != b[0][4]]
    def overlaps(x,y):
        return x[2]<y[3] and y[2]<x[3]
    early=sum(b[0][0]<a[-1][0] for a,b in pairs)
    upload=sum(any(overlaps(b[0],k) for k in a[1:-1]) for a,b in pairs)
    compute=sum(any(overlaps(x,y) for x in a[1:-1] for y in b[1:-1]) for a,b in pairs)
    print(file.stem, "requests",len(jobs),"submitters",len({j[0][6] for j in jobs}),
          "windows",len(pairs),"B_upload_before_A_download_cpu",early,
          "B_upload_overlaps_A_compute_gpu",upload,"main_compute_overlap",compute,
          "upload_api_start_to_gpu_start_us",round(median(j[0][2]-j[0][0] for j in jobs)/1000,3))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        inspect(Path(arg))
