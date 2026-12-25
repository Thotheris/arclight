#!/usr/bin/env bash
# Memory-safe, flock-serialized local build and test wrapper for Arclight.
# Prevents parallel agents from launching unbounded -j$(nproc) builds that
# exhaust host RAM/swap, auto-selects Ninja vs Unix Makefiles presets, and
# supports target-scoped builds plus stale build-directory pruning.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_FILE="${CE_BUILD_LOCK_FILE:-${XDG_RUNTIME_DIR:-/tmp}/arclight-local-build.lock}"

compute_jobs() {
    if [[ -n "${CE_BUILD_JOBS:-}" ]]; then
        if ! [[ "$CE_BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
            echo "CE_BUILD_JOBS must be a positive integer (got: $CE_BUILD_JOBS)" >&2
            exit 2
        fi
        printf '%s\n' "$CE_BUILD_JOBS"
        return
    fi
    local cpus avail_kb avail_gib by_cpu by_ram jobs
    cpus="$(nproc 2>/dev/null || echo 4)"
    by_cpu=$(( cpus / 2 ))
    (( by_cpu < 1 )) && by_cpu=1
    if [[ -r /proc/meminfo ]]; then
        avail_kb="$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo)"
        avail_gib=$(( ${avail_kb:-4194304} / 1048576 ))
        # Reserve ~2 GiB headroom per concurrent C++20 compiler/linker job.
        by_ram=$(( avail_gib / 2 ))
        (( by_ram < 1 )) && by_ram=1
    else
        by_ram="$by_cpu"
    fi
    jobs=$(( by_cpu < by_ram ? by_cpu : by_ram ))
    (( jobs > 8 )) && jobs=8
    printf '%s\n' "$jobs"
}

resolve_preset() {
    local mode="${1:-release}"
    case "$mode" in
        release|diagnostic)
            if command -v ninja >/dev/null 2>&1; then
                printf '%s\n' "$mode"
            else
                printf 'host-%s\n' "$mode"
            fi
            ;;
        host-release|host-diagnostic)
            printf '%s\n' "$mode"
            ;;
        *)
            echo "unknown preset '$mode' (expected release, diagnostic, host-release, or host-diagnostic)" >&2
            exit 2
            ;;
    esac
}

ensure_configured() {
    local preset="$1"
    local dir="$ROOT/build/$preset"
    if [[ ! -f "$dir/CMakeCache.txt" || "${CE_RECONFIGURE:-0}" == "1" ]]; then
        cmake --preset "$preset"
    fi
}

with_build_lock() {
    if [[ "${CE_BUILD_NO_LOCK:-0}" == "1" ]] || ! command -v flock >/dev/null 2>&1; then
        "$@"
        return
    fi
    mkdir -p "$(dirname "$LOCK_FILE")"
    local wait_secs="${CE_BUILD_LOCK_WAIT:-600}"
    exec 9>"$LOCK_FILE"
    if ! flock -n 9; then
        echo "[local-build] waiting up to ${wait_secs}s for active build lock: $LOCK_FILE" >&2
        if ! flock -w "$wait_secs" 9; then
            echo "[local-build] timed out waiting for build lock: $LOCK_FILE" >&2
            exit 1
        fi
    fi
    "$@"
    exec 9>&-
}

do_build() {
    local preset="$1"
    shift
    local jobs
    jobs="$(compute_jobs)"
    ensure_configured "$preset"
    local args=(--preset "$preset" -j "$jobs")
    if [[ $# -gt 0 ]]; then
        args+=(--target "$@")
    fi
    echo "[local-build] preset=$preset jobs=$jobs targets=${*:-ALL}" >&2
    cmake --build "${args[@]}"
}

cmd_build() {
    local mode="${1:-release}"
    if [[ $# -gt 0 ]]; then shift; fi
    local preset
    preset="$(resolve_preset "$mode")"
    cd "$ROOT"
    with_build_lock do_build "$preset" "$@"
}

cmd_test() {
    local mode="${1:-release}"
    if [[ $# -gt 0 ]]; then shift; fi
    local preset jobs
    preset="$(resolve_preset "$mode")"
    jobs="$(compute_jobs)"
    cd "$ROOT"
    ctest --preset "$preset" -j "$jobs" --output-on-failure "$@"
}

cmd_check() {
    local mode="${1:-release}"
    if [[ $# -gt 0 ]]; then shift; fi
    cmd_build "$mode"
    cmd_test "$mode" "$@"
}

cmd_prune() {
    local dry_run=0
    if [[ "${1:-}" == "--dry-run" ]]; then
        dry_run=1
    elif [[ $# -gt 0 ]]; then
        echo "usage: $0 prune [--dry-run]" >&2
        exit 2
    fi
    local build_root="$ROOT/build"
    [[ -d "$build_root" ]] || return 0
    local entry base removed=0
    for entry in "$build_root"/*; do
        [[ -e "$entry" ]] || continue
        base="$(basename "$entry")"
        case "$base" in
            release|diagnostic|host-release|host-diagnostic)
                continue
                ;;
        esac
        if (( dry_run )); then
            echo "[prune dry-run] would remove build/$base"
        else
            echo "[prune] removing build/$base"
            rm -rf -- "$entry"
        fi
        removed=$(( removed + 1 ))
    done
    if (( removed == 0 )); then
        echo "[prune] no stale build directories found"
    fi
}

usage() {
    cat >&2 <<EOF
usage: $0 <command> [args]
  build [release|diagnostic] [target...]    Build (flock-serialized, RAM-capped -j)
  test  [release|diagnostic] [ctest-args..] Run host CTest suite
  check [release|diagnostic] [ctest-args..] Build and test a preset
  prune [--dry-run]                         Remove stale non-preset build/* dirs
  jobs                                      Print computed safe parallelism

Environment variables:
  CE_BUILD_JOBS        Override auto-computed job count
  CE_BUILD_LOCK_FILE   Override flock path (default: \${XDG_RUNTIME_DIR:-/tmp}/arclight-local-build.lock)
  CE_BUILD_LOCK_WAIT   Lock wait timeout in seconds (default: 600)
  CE_BUILD_NO_LOCK=1   Disable build lock
  CE_RECONFIGURE=1     Force cmake --preset reconfigure
EOF
    exit 2
}

[[ $# -ge 1 ]] || usage
sub="$1"
shift
case "$sub" in
    build) cmd_build "$@" ;;
    test) cmd_test "$@" ;;
    check) cmd_check "$@" ;;
    prune) cmd_prune "$@" ;;
    jobs) compute_jobs ;;
    -h|--help) usage ;;
    *) usage ;;
esac
