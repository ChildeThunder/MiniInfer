#!/usr/bin/env bash
# 只读上一次板端实验的引擎和数据，在新的目录编译和测量。
set -euo pipefail
fail() { echo "ERROR: $*" >&2; exit 1; }
[[ $# -ge 1 ]] || fail "用法: bash $0 ~/MiniInfer-OrinNX/results/run-xxxxxx [--rounds 4 --iterations 1000]"
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
prior=$(cd -- "$1" && pwd) || fail "找不到第一阶段结果目录 $1"
shift
engine="$prior/resnet18_dynamic.engine"
data="$(dirname "$(dirname "$prior")")/data"
for file in "$engine" "$data/input.bin" "$data/pytorch16.bin"; do
    [[ -s "$file" ]] || fail "文件缺失或为空: $file"
done
cd "$root"
if [[ -f STAGES.sha256 ]]; then sha256sum --quiet -c STAGES.sha256; fi
export PYTHONUTF8=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
trt=${TENSORRT_ROOT:-/usr}
multi="$(uname -m)-linux-gnu"
first_file() {
    local f
    for f in "$@"; do
        if [[ -f "$f" ]]; then printf '%s\n' "$f"; return; fi
    done
    return 1
}
hdr=$(first_file "$trt/include/$multi/NvInfer.h" "$trt/include/NvInfer.h" \
      "/usr/include/$multi/NvInfer.h" /usr/include/NvInfer.h) || fail "找不到 NvInfer.h，请检查 TENSORRT_ROOT"
lib=$(first_file "$trt/lib/$multi/libnvinfer.so" "$trt/lib/libnvinfer.so" "$trt/lib64/libnvinfer.so" \
      "/usr/lib/$multi/libnvinfer.so") || fail "找不到 libnvinfer.so，请检查 TENSORRT_ROOT"
export LD_LIBRARY_PATH="$(dirname "$lib"):$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mkdir -p build
work=$(mktemp -d "$root/build/profile-XXXXXX")
echo "本次运行目录 $work"
exec > >(tee "$work/run.log") 2>&1
echo "复用引擎 $engine"
if [[ -r /proc/device-tree/model ]]; then tr -d '\0' < /proc/device-tree/model; echo; fi
if [[ -r /etc/nv_tegra_release ]]; then head -n 1 /etc/nv_tegra_release; fi
if [[ -x /usr/sbin/nvpmodel ]]; then
    /usr/sbin/nvpmodel -q >"$work/power.log" 2>&1 || true
    head -n 2 "$work/power.log"
    if grep -q 'ERROR' "$work/power.log"; then
        echo "功耗查询有告警，详见 $work/power.log。脚本不切换功耗模式。"
    fi
fi
if command -v dpkg-query >/dev/null; then dpkg-query -W libnvinfer10 2>/dev/null || true; fi
if command -v nvcc >/dev/null; then nvcc --version | tail -n 2; fi
# 第一阶段 pytorch16.bin 的首行对应 input.bin 的单张输入，1000 个 FP32。
head -c 4000 "$data/pytorch16.bin" > "$work/reference.bin"
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
    -DTENSORRT_INCLUDE_DIR="$(dirname "$hdr")" -DTENSORRT_LIBRARY="$lib" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" -DMINI_INFER_WITH_TRT=ON -DMINI_INFER_WITH_CUDA_HEAD=OFF
cmake --build "$work/build" -j 2 --target mini_infer_bench
python3 benchmarks/profile_stages.py --binary "$work/build/mini_infer_bench" \
    --engine "$engine" --input "$data/input.bin" --reference "$work/reference.bin" \
    --output-root "$work" "$@"
