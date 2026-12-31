#!/usr/bin/env bash
# Test the actual public exchange examples from independent builds.
set -euo pipefail
old=${1:?supply the v1 lexical_exchange executable}
new=${2:?supply the v2 lexical_exchange executable}
out=${3:?supply an unused output directory}
mkdir "$out"
"$old" "$out/v1.db" > "$out/v1"
"$new" "$out/v2.db" > "$out/v2"
read -r a before < "$out/v1"
read -r b after < "$out/v2"
test -n "$before"
test "$before" = "$after"
test "$a" != "$b"
reject() {
  if "$1" "$out/$2.db" "$3" > "$out/$2.output" 2> "$out/$2.error"; then
    echo "unexpected acceptance of $2" >&2
    exit 1
  fi
  test ! -s "$out/$2.output"
  grep -F "$4" "$out/$2.error"
}
reject "$new" v1 "$a" 'unsupported lexical format, expected lexical-native-v2/log2-libm-0.2.16'
reject "$old" v2 "$b" 'invalid native properties at 2'
"$old" "$out/v1.db" "$a" > "$out/v1.again"
"$new" "$out/v2.db" "$b" > "$out/v2.again"
cmp "$out/v1" "$out/v1.again"
cmp "$out/v2" "$out/v2.again"
