#!/bin/sh
# Run inside a QLM checkout with the pinned writer revision.
set -eu
unset PYTHONOPTIMIZE
e=$(CDPATH='' cd "$(dirname "$0")" && pwd -P)
exe=$1
out=$2
mkdir "$out"
id=$(shasum -a 256 "$exe" | cut -d' ' -f1)
printf '%s\n' "$id" > "$out/executable.sha256"
sh "$e/fixtures.sh" "$out/fixtures"
cmp "$e/expected.ids" "$out/fixtures/ids.txt"
python3 -B "$e/controls.py" "$exe" "$out/fixtures/variants"
perl -e 'alarm 4800; exec @ARGV' python3 -Bu "$e/operations.py" "$exe" "$out/fixtures/variants" "$out/results" > "$out/operations.log"
tail -1 "$out/operations.log"
test "$(shasum -a 256 "$exe" | cut -d' ' -f1)" = "$id"
(cd "$out/results";shasum -a 256 -c "$e/expected.sha256")
