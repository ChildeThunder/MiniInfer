"""无需 GPU 的精度实验回归检查。"""
import csv
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import jetson_precision as bench
from profile_stages import CPU, GPU


class PrecisionTests(unittest.TestCase):
    def test_numeric_rows(self):
        a = [1.0, 0.] + [0.]*998
        b = [0., 1.] + [0.]*998
        self.assertEqual(bench.compare(a+b, a+a)["top1_agree"], 1)
        with self.assertRaises(ValueError):
            bench.compare(a+b, a+a, strict=True)
        self.assertEqual(bench.compare(a, a, strict=True)["max_abs"], 0.)

    def test_invalid_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "out.bin"
            for payload in (b"", struct.pack("<f", float("nan")) * 1000):
                file.write_bytes(payload)
                with self.assertRaises(ValueError):
                    bench.logits(file, 1)

    def test_round_order(self):
        for column in zip(*bench.ORDERS):
            self.assertCountEqual(column, range(4))

    def test_summary_and_wrong_batch(self):
        # 人造样本使两组吞吐量相差两倍，GPU 区间相同，不依赖真实硬件速度。
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            spec = dict(batch=2, warmup=1, iterations=2)
            cfg = dict(machine="test", rounds=1, schedule=[spec], engines={"mix": {"fp16_layer_hint":"observed"}},
                       numeric=[dict(batch=2, output="mix", reference="torch",
                                     max_abs=0., mean_abs=0., top1_agree=2)])
            (folder / "config.json").write_text(json.dumps(cfg))
            for mode, precision in bench.CASES:
                path = bench.stem(folder, 2, precision, mode, 0)
                t = 10 if precision == "fp32" else 5
                path.with_suffix(".log").write_text(
                    f"FP32 reference PASS\nmode={mode} warmup=1 iterations=2 wall_s={2*t/1000} "
                    "host_memory=pinned\nbatch=2 samples_per_s=0\n")
                fields, values = ["host_ms"], [t]
                if mode == "stages":
                    fields.extend([*GPU, "stream_ms", *CPU])
                    values.extend([0.5, 3., 0.5, 4., 0., 0., 0., 0., t, 0.])
                with path.with_suffix(".csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["iteration", *fields])
                    for i in (1, 2):
                        writer.writerow([i, *values])
            with redirect_stdout(io.StringIO()):
                bench.summarize(folder)
            with (folder / "comparison.csv").open() as f:
                result = next(csv.DictReader(f))
                self.assertEqual(float(result["latency_drop_pct"]), 50.)
                self.assertEqual(float(result["throughput_gain_pct"]), 100.)
            with (folder / "performance.csv").open() as f:
                first = next(csv.DictReader(f))
                self.assertEqual(float(first["images_s"]), 200.)
                self.assertEqual(float(first["transfer_pct"]), 25.)
            path = bench.stem(folder, 2, "mix", "stages", 0).with_suffix(".log")
            path.write_text(path.read_text().replace("batch=2 ", "batch=1 "))
            with self.assertRaises(ValueError):
                bench.summarize(folder)


if __name__ == "__main__":
    unittest.main()
