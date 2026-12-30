#!/bin/zsh
# Controlled edition change. Only the external crate path changes.
set -eu
cd "${0:A:h}"
for k in "$@"; do
    d="runs/transport/build-$k"
    if [[ ! -f $d/ug ]]; then
        mkdir -p "$d"
        cp -R "runs/$k/src" "runs/$k/Cargo.lock" "$d/"
        sed 's|path = "vendor"|path = "../vendor"|' "runs/$k/Cargo.toml" > "$d/Cargo.toml"
        perl -e 'alarm 1200;exec @ARGV' cargo build --manifest-path "$d/Cargo.toml" --target-dir runs/transport/target --release --offline -j 1 > "$d/build.log" 2>&1
        cp runs/transport/target/release/ug "$d/ug"
        diff -qr "runs/$k/src" "$d/src"
        shasum -a 256 "$d/ug"
    fi
    if [[ ! -e "runs/x73/$k/reproduction.json" ]]; then
        perl -e 'alarm 1500;exec @ARGV' python3 reproduce.py runs/x73 "$k" 4 "$d/ug"
    fi
done
