"""Pool the recorded samples per mode and group, using Day 28 nearest-rank percentiles."""
from pathlib import Path
import re
import numpy as np

HERE = Path(__file__).resolve().parent


def aggregate(group, mode, rounds):
    root = HERE / group
    runs = []
    wall = 0.0
    for i in range(1, rounds + 1):
        base = root / f'{mode}_{i}'
        data = np.genfromtxt(base.with_suffix('.csv'), delimiter=',', names=True)
        if len(data) != 1000 or not np.array_equal(data['iteration'], np.arange(1, 1001)):
            raise ValueError(f'{base}: missing samples')
        log = base.with_suffix('.log').read_text()
        expected_mode = 'baseline' if mode == 'normal' else mode
        match = re.search(rf'mode={expected_mode} warmup=100 iterations=1000 wall_s=([0-9.]+)', log)
        if not match or float(match[1]) <= 0:
            raise ValueError(f'{base}: invalid timing')
        wall += float(match[1])
        for field in data.dtype.names[1:]:
            if not np.isfinite(data[field]).all() or np.min(data[field]) < 0:
                raise ValueError(f'{base}: invalid {field}')
            avg = float(re.search(rf'{field} mean=([0-9.]+)', log)[1])
            if abs(data[field].mean() - avg) > 1e-7:
                raise ValueError(f'{base}: mismatched log and CSV')
        runs.append(data)
    pooled = np.concatenate(runs)
    print(f'{mode} {group} n={len(pooled)} total_s={wall:.9f} qps={len(pooled)/wall:.6f}')
    for field in pooled.dtype.names[1:]:
        x = pooled[field]
        p50, p95, p99 = np.quantile(x, [0.5, 0.95, 0.99], method='inverted_cdf')
        print(f'  {field} mean={x.mean():.6f} p50={p50:.6f} p95={p95:.6f} p99={p99:.6f}')
    key = 'host_ms' if mode == 'normal' else 'compute_ms'
    means = np.array([r[key].mean() for r in runs])
    print(f'  {key} per run', np.round(means, 6))
    return means, wall


for mode, rounds, groups in [('normal', 6, ('orig', 'fp32', 'mix')), ('events', 4, ('fp32', 'mix'))]:
    values = {g: aggregate(g, mode, rounds) for g in groups}
    mixed, mix_wall = values['mix']
    for name in groups[:-1]:
        baseline, ref_wall = values[name]
        print(f'{mode} mix vs {name}: reduction={1-mixed.mean()/baseline.mean():.3%} '
              f'speedup={baseline.mean()/mixed.mean():.4f}x '
              f'lower_in_rounds={(mixed < baseline).sum()}/{rounds} '
              f'throughput_gain={ref_wall/mix_wall-1:.3%}')
