"""Prepare and check the A/B/A test. Run from any directory."""
import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

def prepare():
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    a = np.load(DATA / 'input.npy')
    b = np.ascontiguousarray(-a, dtype=np.float32)
    model = resnet18(weights=ResNet18_Weights.DEFAULT).eval().cpu()
    with torch.inference_mode():
        ref_b = model(torch.from_numpy(b)).numpy()
    ref_a = np.load(DATA / 'reference.npy')
    if np.allclose(ref_a, ref_b, rtol=1e-4, atol=1e-5):
        raise RuntimeError('Reference A and B are too similar; choose another B')
    b.astype('<f4').tofile(DATA / 'input_b.bin')
    np.save(DATA / 'reference_b.npy', ref_b)
    print('Prepared B and independent PyTorch reference')

def check():
    a = np.load(DATA / 'reference.npy')
    b = np.load(DATA / 'reference_b.npy')
    def load(name, ref):
        raw = np.fromfile(DATA / name, dtype='<f4')
        if raw.size != ref.size:
            raise RuntimeError(f'{name}: wrong element count')
        return raw.reshape(ref.shape)
    y1 = load('trt_output.bin', a)
    y2 = load('trt_output.bin.B.bin', b)
    y3 = load('trt_output.bin.A2.bin', a)
    old = load('trt_output.bin.A1_after.bin', a)
    def close(x, y):
        return bool(np.isfinite(x).all() and np.isfinite(y).all() and np.allclose(x, y, rtol=1e-4, atol=1e-5))
    results = []
    for name, x, ref in [('Y1 vs Ref_A', y1, a), ('Y2 vs Ref_B', y2, b), ('Y3 vs Ref_A', y3, a)]:
        ok = close(x, ref)
        results.append(ok)
        print(f'{name}: {"PASS" if ok else "FAIL"}; max abs error={np.max(np.abs(x-ref)):.8g}; Top1={x.argmax(axis=1)} vs {ref.argmax(axis=1)}')
    results.extend([close(y1, y3), not close(y1, y2), np.array_equal(old, y1)])
    print(f'A repeat: {results[-3]}, A differs from B: {results[-2]}, old output preserved: {results[-1]}')
    if not all(results):
        raise SystemExit('Repeat test FAIL; inspect errors, do not loosen tolerance blindly')
    print('Repeat test PASS')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'check'])
    args = parser.parse_args()
    (prepare if args.mode == 'prepare' else check)()
