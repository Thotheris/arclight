#!/usr/bin/env bash
set -euo pipefail

REMOTE="${CE_REMOTE:-compute-b70}"
REMOTE_DIR="${CE_REMOTE_DIR:-work/custom-engine}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

remote_bash() {
    local script="$1"
    local escaped
    escaped="$(printf '%s' "$script" | sed "s/'/'\\\\''/g")"
    timeout "${CE_SSH_TIMEOUT:-300}" /usr/bin/ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "/usr/bin/bash -c '$escaped'"
}

sh_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

cmd_sync() {
    rsync -az --delete \
        --exclude build/ --exclude .git/ --exclude dumps/ \
        -e "/usr/bin/ssh -o BatchMode=yes -o ConnectTimeout=10" \
        "$ROOT"/ "$REMOTE:$REMOTE_DIR/"
}

cmd_check_gpu() {
    local script
    script="pids=\$(pgrep -x xe-serve || true)
if [ -n \"\$pids\" ]; then ps -o pid,user,pcpu,etime,args -p \$pids; else echo 'xe-serve: not running'; fi
echo '--- port :8000 ---'
if ss -ltnp 2>/dev/null | grep -q ':8000\\b'; then ss -ltnp 2>/dev/null | grep ':8000\\b'; else echo 'port 8000: closed'; fi
echo '--- sensors ---'
H=/sys/class/drm/card0/device/hwmon/hwmon2
GT=/sys/class/drm/card0/device/tile0
for f in \$GT/gt*/freq0/cur_freq; do [ -r \"\$f\" ] && echo \"\$f = \$(cat \"\$f\") MHz\"; done
e1=\$(cat \$H/energy1_input); e2=\$(cat \$H/energy2_input)
sleep 1
e1b=\$(cat \$H/energy1_input); e2b=\$(cat \$H/energy2_input)
echo \"card power = \$(awk -v d=\$((e1b-e1)) 'BEGIN{printf \"%.2f\", d/1e6}') W\"
echo \"pkg power  = \$(awk -v d=\$((e2b-e2)) 'BEGIN{printf \"%.2f\", d/1e6}') W\"
echo \"pkg temp   = \$(( \$(cat \$H/temp2_input) / 1000 )).\$(( (\$(cat \$H/temp2_input) % 1000) / 100 )) C\"
echo \"vram temp  = \$(( \$(cat \$H/temp3_input) / 1000 )).\$(( (\$(cat \$H/temp3_input) % 1000) / 100 )) C\"
echo \"fan        = \$(cat \$H/fan1_input) rpm\""
    remote_bash "$script"
}

cmd_build() {
    local preset="${1:-release}"
    cmd_sync
    local script
    script="set -e
cd $(sh_quote "$REMOTE_DIR")
cmake --preset $(sh_quote "$preset") -DCE_REQUIRE_OCLOC=ON
cmake --build --preset $(sh_quote "$preset")"
    remote_bash "$script"
}

cmd_test() {
    local preset="${1:-release}"
    local script
    script="set -e
cd $(sh_quote "$REMOTE_DIR")
ctest --preset $(sh_quote "$preset") --output-on-failure"
    remote_bash "$script"
}

cmd_run() {
    if [[ $# -lt 2 ]]; then
        echo "usage: $0 run <preset> <rel-binary> [args...]" >&2
        exit 2
    fi
    local preset="$1" bin="$2"
    shift 2
    local cmd
    cmd="./build/$(sh_quote "$preset")/$(sh_quote "$bin")"
    local a
    for a in "$@"; do
        cmd+=" $(sh_quote "$a")"
    done
    local script
    script="cd $(sh_quote "$REMOTE_DIR")
$cmd"
    remote_bash "$script"
}

usage() {
    cat >&2 <<EOF
usage: $0 <command> [args]
  sync
  check-gpu
  build [release|diagnostic]
  test [release|diagnostic]
  run <preset> <rel-binary> [args...]
EOF
    exit 2
}

[[ $# -ge 1 ]] || usage
sub="$1"
shift
case "$sub" in
    sync) cmd_sync "$@" ;;
    check-gpu) cmd_check_gpu "$@" ;;
    build) cmd_build "$@" ;;
    test) cmd_test "$@" ;;
    run) cmd_run "$@" ;;
    *) usage ;;
esac
