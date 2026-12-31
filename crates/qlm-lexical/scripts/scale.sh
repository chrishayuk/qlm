#!/usr/bin/env bash
# Run from the workspace root. One fresh process for each phase.
set -euo pipefail
out=${1:?supply unused result directory}
shift
if [ "$#" -eq 0 ]; then set -- 100 1000; fi
mkdir "$out"
{
  uname -smr
  rustc -Vv
  git rev-parse HEAD 2>/dev/null || echo standalone
  case "$(uname -s)" in
    Darwin) sysctl machdep.cpu.brand_string hw.memsize hw.ncpu ;;
    Linux) grep -m1 'model name\|Hardware' /proc/cpuinfo || true; grep MemTotal /proc/meminfo; getconf _NPROCESSORS_ONLN ;;
    *) echo 'RSS collector requires Linux or macOS' >&2; exit 1 ;;
  esac
} > "$out/machine.txt"
cargo build --release --locked -p qlm-lexical --example scale
bin="${CARGO_TARGET_DIR:-target}/release/examples/scale"
for n in "$@"; do
  case "$n" in 100|1000|10000|100000) ;; *) echo "invalid scale $n" >&2; exit 1 ;; esac
  dir="$out/$n"
  mkdir "$dir"
  for phase in fit open evaluate; do
    if [[ "$(uname -s)" == Darwin ]]; then
      flag=-l
    else
      flag=-v
    fi
    run=("$bin" "$phase" "$dir" "$n")
    if [[ -n "${PANEL_DIR:-}" ]]; then
      run+=("$PANEL_DIR/$n.json" "$(cat "$PANEL_DIR/$n.sha256")")
    fi
    LC_ALL=C /usr/bin/time "$flag" "${run[@]}" > "$dir/$phase.json" 2> "$dir/$phase.time" || { cat "$dir/$phase.time" >&2; exit 1; }
    awk '/maximum resident set size/{print $1} /Maximum resident set size/{printf "%.0f\n", $NF*1024}' "$dir/$phase.time" > "$dir/$phase.rss"
    test -s "$dir/$phase.rss" || { cat "$dir/$phase.time" >&2; exit 1; }
  done
done
"$bin" report "$out" "$@" > "$out/report.json"
echo "$out/report.json"
