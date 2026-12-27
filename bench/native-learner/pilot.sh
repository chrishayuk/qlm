#!/bin/bash
set -eu
d=$CARGO_TARGET_DIR/release
mkdir "$1"
cd "$1"
printf 'ux vy\nvy ux\n' > shell.txt
"$d/qlm" acquire shell.txt shell shell.ledger 2026-12-27T14:21:30Z 4 32 4096 16000 12 32 16 1024 > shell.log
printf '[]' > blank.json
"$d/native-fit" shell - blank.json probe 32 16 1 3000 50000 > probe.log
echo '{"prompt":"w v w z","distribution":true,"max_tokens":0}' | "$d/qlm" run probe > sample.log
cat > train.json <<'DATA'
[{"prompt":"","answer":null},{"prompt":"a","answer":"a"},{"prompt":"b c","answer":"c"},{"prompt":"a b a","answer":"a"},{"prompt":"a b c b","answer":"b"},{"prompt":"c d a b f","answer":"f"}]
DATA
"$d/native-fit" shell probe train.json first 32 4 3 2000000 40000000 > first.log 2>first.evidence
cat first.log
if test -d first; then echo '{"prompt":"w v w z","distribution":true,"max_tokens":0}' | "$d/qlm" run first > learned.log; fi
