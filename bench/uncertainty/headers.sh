#!/bin/bash
set -euo pipefail
: "${QLM:?absolute path to local pinned release qlm}"
mkdir "$1"
for n in 16 64 128; do
 (
 mkdir "$1/$n"
 cd "$1/$n"
 python3 -c 'import sys; n=int(sys.argv[1]); print("\n".join(" ".join("token%03d"%j for j in range(i,i+16))for i in range(0,n,16)))' "$n" >input
 "$QLM" acquire input model ledger 2026-12-27T17:12:10Z 16 64 4096 200000 12 512 192 4096 >log
 )
done
