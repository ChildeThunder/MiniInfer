set -euo pipefail
b=build/day31
lab=benchmarks/day31_20261221
engine=models/resnet18_dynamic.engine
case_dir=$(sed -n 's/^Verification data: //p' "${1:-$lab/verified.log}")
old_case=$(sed -n 's/^Verification data: //p' benchmarks/day30_20261220/verified.log)
run=$(mktemp -d "$b/checks.XXXXXX")
echo "Artifacts: $run"
for tag in orig fp32 mix; do
    case "$tag" in
        orig) model=models/resnet18_fp32.engine ;;
        fp32) model=models/resnet18_day29_fp32_notf32.engine ;;
        mix) model=models/resnet18_day29_fp16_io32_notf32.engine ;;
    esac
    "$b/mini_infer_demo" "$model" data/input.bin "$run/$tag.bin" data/input_b.bin
    for suffix in '' .B.bin .A2.bin .A1_after.bin; do
        cmp "$run/$tag.bin$suffix" "build/day30/static_final/$tag.bin$suffix"
    done
    echo "$tag 4 retained outputs match Day30"
done
cmp "$case_dir/inputs.bin" "$old_case/inputs.bin"
for n in {1..16}; do cmp "$case_dir/out_$n.bin" "$old_case/out_$n.bin"; done
echo "All 16 dynamic outputs match Day30"
"$b/mini_infer_bench" "$engine" data/input.bin --events --warmup 5 --iterations 20
if CUDA_VISIBLE_DEVICES='' "$b/test_buffer_pool" "$engine" data/input.bin data/input_b.bin >"$run/no_device.log" 2>&1; then
    echo "unexpected successful GPU test" >&2
    exit 1
else
    code=$?
    test "$code" = 1
    grep 'cudaStreamCreateWithFlags' "$run/no_device.log"
    echo "No device rejected (exit $code)"
fi
nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite -o "$run/aba" "$b/mini_infer_demo" "$engine" "$case_dir/ba.bin" "$run/output.bin" "$case_dir/inputs.bin" >"$run/trace.log" 2>&1
.venv/bin/python -B "$lab/check_trace.py" "$run/aba.sqlite" > "$run/copies.csv"
cat "$run/copies.csv"
for suffix in '' .B.bin .A2.bin .A1_after.bin; do
    cmp "$run/output.bin$suffix" "$case_dir/demo.bin$suffix"
done
echo 'Trace 2/16/2 outputs PASS'
g++ -std=c++17 -O1 -g -fsanitize=undefined -fno-omit-frame-pointer -D_GLIBCXX_ASSERTIONS -Iinclude -isystem "$TENSORRT_ROOT/include" -I/usr/local/cuda/include src/tensor.cpp src/trt_backend.cpp tests/test_buffer_pool.cpp -L"$TENSORRT_ROOT/lib" -L/usr/local/cuda/lib64 -lnvinfer -lcudart -o "$run/test_ubsan"
UBSAN_OPTIONS=halt_on_error=1 "$run/test_ubsan" "$engine" data/input.bin data/input_b.bin
echo "UBSan + libstdc++ assertions PASS"
