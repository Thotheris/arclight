#!/usr/bin/env bash
# Inspect the actual embedded zebins (including IGC's cache-control fields).
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for symbol in microbench micro_lsc1 micro_lsc5; do
    for preset in release diagnostic; do
        header="build/$preset/$symbol.hpp"
        bin="$tmp/$symbol.$preset.zebin"
        sed -n '/^0x/p' "$header" | sed 's/0x//g;s/,//g' | xxd -r -p > "$bin"
        sha=$(sha256sum "$bin" | cut -d' ' -f1)
        grep -Fq "128, 0, 0, \"$sha\"" "$header"
    done
    cmp "$tmp/$symbol.release.zebin" "$tmp/$symbol.diagnostic.zebin"
    echo "$symbol $sha release=diagnostic GRF=128 spill=0 SLM=0"
    dump="$tmp/$symbol"
    ocloc disasm -file "$bin" -dump "$dump"
    case "$symbol" in
        microbench) suffix='' ;;
        micro_lsc1) suffix='.uc.uc' ;;
        micro_lsc5) suffix='.st.uc' ;;
    esac
    for kernel in read4 read8 block4 block8; do
        case "$kernel" in
            read*) width="${kernel#read}" ;;
            block*) width=64t ;;
        esac
        pattern="load.ugm.d32x$width.a64$suffix"
        grep -F "load.ugm.d32x$width.a64" "$dump/.text.$kernel.asm" |
            grep -F "$pattern" | grep -Eq "a64${suffix//./\\.}(\\.flat|[[:space:]]|$)"
        echo "  $kernel $pattern"
    done
    if [[ $symbol == microbench ]]; then
        grep -E 'dp4a +\(16\|' "$dump/.text.dp4a.asm" | sed -n '1p'
        for kernel in bf16 f16 s8_s4 s8_s8 linear_s8_s4 linear_s8_s8; do
            case "$kernel" in
                bf16) type=bf ;;
                f16) type=hf ;;
                *s4) type=s4 ;;
                *s8) type=b ;;
            esac
            grep -E "dpas\.8x8 +\(16\|.*:$type " "$dump/.text.$kernel.asm" | sed -n '1p'
        done
    fi
done
