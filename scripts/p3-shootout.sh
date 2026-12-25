#!/usr/bin/env bash
# Run from the build host after building both presets. Never touch host services.
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?usage: scripts/p3-shootout.sh MODEL_ROOT NEW_RUN_DIR [QAT_DIR]}
out=${2:?missing output directory}
m="$root/Muse-Glimmer-1.5-30B"
q="$m-exl3-4.0bpw"
verify=build/diagnostic/arclight-verify
idle() {
    if pgrep -x arclight-serve || pgrep -x xe-serve || ss -lnt | grep -E ':8000[[:space:]]' || fuser /dev/dri/renderD128; then
        echo "GPU may be in use, stopping before next run" >&2
        exit 1
    fi
}
run_panel() {
    local name=$1
    shift
    idle
    echo "Running $name"
    "$verify" --shootout --output "$out/$name" "$@" 2>"$out/$name.log"
}
mkdir "$out"
run_panel gold --bf16 "$m-BF16"
run_panel exl4 --quant "$q" --reference "$out/gold"
run_panel exl6 --quant "$m-exl3-6.0bpw" --reference "$out/gold"
if [[ -n ${3:-} ]]; then
    run_panel qat --qat "$3" --reference "$out/gold"
fi
run_panel exl5 --quant "$m-exl3-5.0bpw" --reference "$out/gold" --niah
for fmt in int8 q4_g64 q4_gs32; do
    run_panel "$fmt" --quant "$m-exl3-5.0bpw" --kv "$fmt" --reference "$out/exl5" --niah
done
for preset in release diagnostic; do
    idle
    echo "Tracing $preset"
    "build/$preset/trace_production" "$q" >"$out/$preset.trace" 2>"$out/$preset.capture"
done
cmp "$out/release.trace" "$out/diagnostic.trace"
for i in 1 2 3; do
    for preset in release diagnostic; do
        idle
        echo "Warm pass $i $preset"
        "build/$preset/arclight-verify" --generate "$q" --warmup --max-tokens 32 \
            --prompt 'Write a concise C++20 function to check if a number is prime.' \
            >"$out/$preset-$i.txt" 2>"$out/$preset-$i.log"
    done
done
for preset in release diagnostic; do
    idle
    ctest --preset "$preset" >"$out/$preset.ctest"
done
python3 scripts/p3-receipt.py "$out" >"$out/receipt.json"
