#!/usr/bin/env bash
# 普通用户执行。第一个可选参数为第一阶段 MiniInfer-OrinNX 目录。
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ -f "$here/CMakeLists.txt" ]]; then root=$here; else root=$(dirname "$here"); fi
assets="$HOME/MiniInfer-OrinNX"
if [[ $# -gt 0 && $1 != -* ]]; then assets=$1; shift; fi
assets=$(realpath "$assets")
for file in models/resnet18_dynamic.onnx data/inputs.bin data/pytorch16.bin; do
    [[ -s "$assets/$file" ]] || { echo "缺少第一阶段文件 $assets/$file" >&2; exit 1; }
done
cd "$root"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
if [[ -f PRECISION.sha256 ]]; then sha256sum -c --quiet PRECISION.sha256; fi
cuda=${CUDA_HOME:-/usr/local/cuda}
trt=${TENSORRT_ROOT:-/usr}
multi=$(uname -m)-linux-gnu
locate_file() {
    local f
    for f in "$@"; do
        if [[ -f "$f" ]]; then echo "$f"; return; fi
    done
    echo "未找到 $(basename "$1")，请检查 TensorRT 目录" >&2
    return 1
}
hdr=$(locate_file "$trt/include/$multi/NvInfer.h" "$trt/include/NvInfer.h")
lib=$(locate_file "$trt/lib/$multi/libnvinfer.so" "$trt/lib/libnvinfer.so" "$trt/lib64/libnvinfer.so")
exe=$(locate_file "$trt/bin/trtexec" /usr/src/tensorrt/bin/trtexec "$(command -v trtexec || true)")
export PATH="$cuda/bin:$PATH"
export LD_LIBRARY_PATH="$(dirname "$lib"):$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p build
work=$(mktemp -d "$root/build/experiment-XXXXXX")
echo "本次目录 $work"
exec > >(tee "$work/run.log") 2>&1
if [[ -r /proc/device-tree/model ]]; then tr -d '\0' < /proc/device-tree/model; echo; fi
if [[ -r /etc/nv_tegra_release ]]; then head -n 1 /etc/nv_tegra_release; fi
if [[ -x /usr/sbin/nvpmodel ]]; then
    /usr/sbin/nvpmodel -q >"$work/power.log" 2>&1 || true
    head -n 2 "$work/power.log"
    if grep -q ERROR "$work/power.log"; then echo "功耗查询存在告警，见 power.log。未修改功耗模式。"; fi
fi
if command -v dpkg-query >/dev/null; then dpkg-query -W libnvinfer10 2>/dev/null || true; fi
if command -v nvcc >/dev/null; then nvcc --version | tail -n 2; fi
cmake -S . -B "$work/bin" -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT="$cuda" \
    -DTENSORRT_INCLUDE_DIR="$(dirname "$hdr")" -DTENSORRT_LIBRARY="$lib" \
    -DMINI_INFER_WITH_TRT=ON -DMINI_INFER_WITH_CUDA_HEAD=OFF
cmake --build "$work/bin" -j 2 --target mini_infer_bench mini_infer_demo
python3 benchmarks/jetson_precision.py --assets "$assets" --bin-dir "$work/bin" \
    --trtexec "$exe" --output-root "$work" "$@"
