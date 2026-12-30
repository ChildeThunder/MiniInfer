#!/usr/bin/env bash
# 在 WSL 里从任意目录调用。正式实验与小规模运行分别保存，不复用旧目录。
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
gpu="$root/build/completion-gpu"
export TENSORRT_ROOT="${TENSORRT_ROOT:-$HOME/opt/TensorRT-10.16.1.11}"
export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/usr/local/cuda/bin:$PATH"
if [[ $# == 0 ]]; then
    label=full
    options=(--warmup 64 --count 1024)
elif [[ $# == 1 && $1 == --smoke ]]; then
    label=smoke
    options=(--load mix --warmup 4 --count 8)
else
    echo "用法：bash benchmarks/run_completion.sh [--smoke]" >&2
    exit 2
fi
exe="$gpu/mini_infer_submission_bench"
for f in "$exe" models/resnet18_dynamic.engine data/input.bin data/input_b.bin; do
    [[ -r "$f" ]] || { echo "缺少 $f" >&2; exit 1; }
done
mkdir -p build/completion-runs
run=$(mktemp -d "$root/build/completion-runs/$label-$(date +%Y%m%d-%H%M%S).XXXXXX")
echo "结果目录 $run"
echo "B = dispatched，A+ = direct_plus，B+ = dispatched_plus。运行中可在此查看进度。"
trap 'echo "运行中止，已保留日志 $run" >&2' ERR
python3 -u benchmarks/compare_submission.py "$run/data" --plus --build "$gpu" "${options[@]}" 2>&1 | tee "$run/run.log"
python3 benchmarks/compare_submission.py "$run/data" --summary-only > "$run/summary.txt"
tail -n "$(wc -l < "$run/summary.txt")" "$run/run.log" | cmp - "$run/summary.txt"
echo "完成，校验通过。汇总在 $run/summary.txt"
