#!/usr/bin/env bash
# Cold lifecycle. Each command starts a separate process.
set -euo pipefail
bin=${1:-target/release/qlm}
out=$(mktemp -d)
db="$out/model.db"
b=(--max-tokens 3000000 --max-stories 10000 --max-steps 32 --max-evidence 32)
pin() {
  local ref
  ref=$(sed -nE 's/.*"pin":"([0-9a-f]{64})".*/\1/p' "$1")
  test "${#ref}" -eq 64
  printf '%s' "$ref"
}
"$bin" fit "$db" --input examples/data/lesson.txt "${b[@]}" >"$out/train"
parent="$db@$(pin "$out/train")"
"$bin" run "$parent" --prompt 'Jo has a' --steps 0 --limit 4 "${b[@]}" >"$out/predict"
"$bin" run "$parent" --prompt 'Jo has a' --steps 6 "${b[@]}" >"$out/generate"
"$bin" evaluate "$parent" --input examples/data/held.txt "${b[@]}" >"$out/held"
"$bin" append "$parent" --input examples/data/append.txt "${b[@]}" >"$out/append"
test "$(pin "$out/train")" != "$(pin "$out/append")"
"$bin" info "$db" "${b[@]}" >"$out/child"
test "$(pin "$out/append")" = "$(pin "$out/child")"
"$bin" info "$parent" "${b[@]}" >"$out/reopen"
test "$(pin "$out/reopen")" = "$(pin "$out/train")"
if "$bin" append "$parent" --input examples/data/append.txt "${b[@]}" >"$out/stale" 2>&1; then
  echo 'Stale publication was accepted' >&2
  exit 1
fi
printf 'Verified cold lifecycle in %s\n' "$out"
