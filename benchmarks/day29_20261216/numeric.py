"""Report numerical observations. Keep v0.1 FP32 checks unchanged; no FP16 tolerance is set."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
REFS = {'A': np.load(DATA / 'reference.npy'), 'B': np.load(DATA / 'reference_b.npy')}


def load_output(group, suffix):
    path = HERE / group / ('trt_output.bin' + suffix)
    if path.stat().st_size != 4000:
        raise ValueError(f'{path}: expected 1000 FP32 scores')
    x = np.fromfile(path, dtype='<f4').reshape(1, 1000)
    if not np.isfinite(x).all():
        raise ValueError(f'{path}: nonfinite output')
    return x


def report(group, name, x, ref):
    err = np.abs(x.astype(np.float64) - ref)
    outside = np.count_nonzero(~np.isclose(x, ref, rtol=1e-4, atol=1e-5))
    k = err.argmax()
    best, second = np.argsort(-ref[0])[:2]
    overlap = len(set(np.argsort(-x[0])[:5]) & set(np.argsort(-ref[0])[:5]))
    print(f'{group} {name} max_abs={err.max():.9g} mean_abs={err.mean():.9g} '
          f'outside_fp32={outside}/1000 top1={x.argmax()} ref_top1={best} '
          f'ref_top2={second} ref_gap={ref[0,best]-ref[0,second]:.9g} top5_overlap={overlap}/5')
    print(f'  max_error_at={k} actual={x[0,k]:.9g} reference={ref[0,k]:.9g}')
    if group != 'mix' and outside:
        raise ValueError(f'{group} {name}: original FP32 comparison failed')


def main():
    a0 = np.load(DATA / 'input.npy')
    for filename, source in [('input.bin', a0), ('input_b.bin', -a0)]:
        if source.shape != (1, 3, 224, 224) or (DATA / filename).read_bytes() != source.astype('<f4').tobytes():
            raise ValueError(f'Unexpected input {filename}')
    for ref in REFS.values():
        if ref.shape != (1, 1000) or not np.isfinite(ref).all():
            raise ValueError('Invalid PyTorch reference')
    for group in ('orig', 'fp32', 'mix'):
        a, b, a2, saved = [load_output(group, suffix) for suffix in
                           ('', '.B.bin', '.A2.bin', '.A1_after.bin')]
        if a.tobytes() != a2.tobytes() or a.tobytes() != saved.tobytes() or np.array_equal(a, b):
            raise ValueError(f'{group}: inconsistent A/B/A or invalidated first A')
        print(f'{group}: A/B/A finite, A differs from B, A2 and retained A bitwise match A1')
        report(group, 'A', a, REFS['A'])
        report(group, 'B', b, REFS['B'])


if __name__ == '__main__':
    main()
