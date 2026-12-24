#!/usr/bin/env bash
# Validate the actual embedded bytes, not just the generated hash strings.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for symbol in contract_smoke contract_dpas contract_planted contract_spill \
              microbench micro_lsc1 micro_lsc5 qat_stream repack_qat qat_gemv qat_gemm \
              repack_exl3 fwht_a8 exl3_gemv exl3_fixed int8_gemm; do
    for preset in release diagnostic; do
        header="build/$preset/$symbol.hpp"
        bin="$tmp/$preset.zebin"
        sed -n '/^0x/p' "$header" | sed 's/0x//g;s/,//g' | xxd -r -p > "$bin"
        sha=$(sha256sum "$bin" | cut -d' ' -f1)
        grep -Fq "$sha" "$header"
        read -r grf spill slm < <(grep -F "$sha" "$header" | tr -d ',' | awk '{print $3,$4,$5}')
        [[ $grf == 128 || $grf == 256 ]]
        (( slm <= 131072 ))
        if [[ $symbol == contract_spill ]]; then
            (( spill > 0 ))
        else
            (( spill == 0 ))
        fi
        if [[ $symbol == qat_gemm || $symbol == int8_gemm ]]; then
            (( slm <= 65536 && grf == 256 ))
        fi
    done
    cmp "$tmp/release.zebin" "$tmp/diagnostic.zebin"
    echo "$symbol $grf $spill $slm $sha"
done
