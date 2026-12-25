#!/usr/bin/env bash
set -euo pipefail

REMOTE="${CE_REMOTE:-compute-b70}"
REMOTE_DIR="${CE_REMOTE_DIR:-work/custom-engine}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSH_BIN="${CE_SSH_BIN:-/usr/bin/ssh}"
RSYNC_BIN="${CE_RSYNC_BIN:-rsync}"

ssh_opts() {
    local opts=(-o BatchMode=yes -o ConnectTimeout=10)
    if [[ "${CE_SSH_MULTIPLEX:-1}" != "0" ]]; then
        local ctl_dir="${XDG_RUNTIME_DIR:-/tmp}/arclight-ssh-$(id -u)"
        mkdir -p "$ctl_dir"
        chmod 700 "$ctl_dir" 2>/dev/null || true
        opts+=(-o ControlMaster=auto -o ControlPersist=120 -o "ControlPath=${ctl_dir}/%C")
    fi
    printf '%s\n' "${opts[@]}"
}

remote_bash() {
    local script="$1"
    local escaped
    escaped="$(printf '%s' "$script" | sed "s/'/'\\\\''/g")"
    local -a opts=()
    mapfile -t opts < <(ssh_opts)
    timeout "${CE_SSH_TIMEOUT:-300}" "$SSH_BIN" -n "${opts[@]}" "$REMOTE" "/usr/bin/bash -c '$escaped'"
}

sh_quote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

# Wrap remote commands in a host-side flock lease so concurrent agents cannot
# clobber the remote checkout or contend on the single B70 GPU.
wrap_remote_lock() {
    local body="$1"
    if [[ "${CE_REMOTE_NO_LOCK:-0}" == "1" ]]; then
        printf '%s' "$body"
        return
    fi
    local lock_wait="${CE_REMOTE_LOCK_WAIT:-1800}"
    local lock_file="${CE_REMOTE_LOCK_FILE:-\$HOME/.cache/arclight/b70.lock}"
    printf 'mkdir -p "$(dirname "%s")"
exec 9>"%s"
if command -v flock >/dev/null 2>&1; then
  if ! flock -n 9; then
    echo "[remote-b70] waiting up to %ss for remote GPU/build lease: %s" >&2
    flock -w %s 9 || { echo "[remote-b70] timed out waiting for remote lease" >&2; exit 1; }
  fi
fi
%s' "$lock_file" "$lock_file" "$lock_wait" "$lock_file" "$lock_wait" "$body"
}

cmd_sync() {
    local -a opts=()
    mapfile -t opts < <(ssh_opts)
    local ssh_cmd
    printf -v ssh_cmd '%q ' "$SSH_BIN" "${opts[@]}"
    "$RSYNC_BIN" -az --delete \
        --exclude build/ \
        --exclude .git/ \
        --exclude dumps/ \
        --exclude .deltabox/ \
        --exclude .ruff_cache/ \
        --exclude '__pycache__/' \
        --exclude '*.pyc' \
        --exclude docs/assets/ \
        -e "${ssh_cmd% }" \
        "$ROOT"/ "$REMOTE:$REMOTE_DIR/"
}

cmd_check_gpu() {
    local script
    script="for proc in arclight-serve xe-serve; do
  pids=\$(pgrep -x \"\$proc\" || true)
  if [ -n \"\$pids\" ]; then ps -o pid,user,pcpu,rss,etime,args -p \$pids; else echo \"\$proc: not running\"; fi
done
echo '--- renderD128 ---'
if command -v fuser >/dev/null 2>&1; then
  holders=\$(fuser /dev/dri/renderD128 2>/dev/null || true)
  if [ -n \"\$holders\" ]; then ps -o pid,user,pcpu,rss,etime,args -p \$(echo \"\$holders\" | tr ' ' ','); else echo 'renderD128: idle'; fi
else
  echo 'fuser: unavailable'
fi
echo '--- port :8000 ---'
if ss -ltnp 2>/dev/null | grep -q ':8000\\b'; then ss -ltnp 2>/dev/null | grep ':8000\\b'; else echo 'port 8000: closed'; fi
echo '--- host memory & load ---'
free -h | sed -n '1,3p'
uptime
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
    if [[ $# -gt 0 ]]; then shift; fi
    if [[ "${CE_REMOTE_SYNC:-1}" != "0" ]]; then
        cmd_sync
    fi
    local targets_arg=""
    if [[ $# -gt 0 ]]; then
        targets_arg=" --target"
        local t
        for t in "$@"; do
            targets_arg+=" $(sh_quote "$t")"
        done
    fi
    local jobs_expr
    if [[ -n "${CE_REMOTE_JOBS:-}" ]]; then
        if ! [[ "$CE_REMOTE_JOBS" =~ ^[1-9][0-9]*$ ]]; then
            echo "CE_REMOTE_JOBS must be a positive integer (got: $CE_REMOTE_JOBS)" >&2
            exit 2
        fi
        jobs_expr="jobs=$CE_REMOTE_JOBS"
    else
        jobs_expr='cpus=$(nproc 2>/dev/null || echo 4)
avail_gib=$(awk "/^MemAvailable:/ {print int(\$2/1048576); exit}" /proc/meminfo 2>/dev/null || echo 8)
by_cpu=$(( cpus > 2 ? cpus - 2 : 1 ))
by_ram=$(( avail_gib / 2 ))
[ "$by_ram" -lt 1 ] && by_ram=1
jobs=$(( by_cpu < by_ram ? by_cpu : by_ram ))
[ "$jobs" -gt 8 ] && jobs=8'
    fi
    local q_preset q_dir
    q_preset="$(sh_quote "$preset")"
    q_dir="$(sh_quote "$REMOTE_DIR")"
    local script
    script="set -e
cd $q_dir
if [ ! -f build/$q_preset/CMakeCache.txt ] || [ \"\${CE_RECONFIGURE:-${CE_RECONFIGURE:-0}}\" = \"1\" ]; then
  cmake --preset $q_preset -DCE_REQUIRE_OCLOC=ON
fi
$jobs_expr
cmake --build --preset $q_preset -j \"\$jobs\"$targets_arg"
    remote_bash "$(wrap_remote_lock "$script")"
}

cmd_test() {
    local preset="${1:-release}"
    if [[ $# -gt 0 ]]; then shift; fi
    local extra=""
    local a
    for a in "$@"; do
        extra+=" $(sh_quote "$a")"
    done
    local script
    script="set -e
cd $(sh_quote "$REMOTE_DIR")
ctest --preset $(sh_quote "$preset") --output-on-failure$extra"
    remote_bash "$(wrap_remote_lock "$script")"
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
    remote_bash "$(wrap_remote_lock "$script")"
}

usage() {
    cat >&2 <<EOF
usage: $0 <command> [args]
  sync
  check-gpu
  build [release|diagnostic] [target...]
  test  [release|diagnostic] [ctest-args...]
  run   <preset> <rel-binary> [args...]

Environment variables:
  CE_REMOTE            SSH host alias (default: compute-b70)
  CE_REMOTE_DIR        Remote checkout path (default: work/custom-engine)
  CE_REMOTE_SYNC=0     Skip rsync before build (useful for back-to-back presets)
  CE_RECONFIGURE=1     Force cmake --preset reconfigure even when cached
  CE_REMOTE_JOBS       Override auto-capped remote build job count
  CE_REMOTE_LOCK_WAIT  Remote flock lease timeout in seconds (default: 1800)
  CE_REMOTE_NO_LOCK=1  Disable remote flock serialization
  CE_SSH_MULTIPLEX=0   Disable SSH ControlMaster connection reuse
  CE_SSH_TIMEOUT       Command timeout in seconds (default: 300)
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
    -h|--help) usage ;;
    *) usage ;;
esac
