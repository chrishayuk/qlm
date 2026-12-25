set -eu
e=$(cd "$(dirname "$0")" && pwd -P)
dir="$1"
mkdir "$dir"
d=$(cd "$dir" && pwd -P)
export WRITER_BASE=cc64c8f0f0626f469a7e8a3ff917e1cc66581ee0
FIXTURE_SHA=$(shasum -a 256 "$e/change_operation.rs" |cut -d' ' -f1)
export FIXTURE_SHA
git archive "$WRITER_BASE" > "$d/pinned.tar"
cd "$d"
tar -xf pinned.tar
export CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$d/target" CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=1 SUPPLIED="$e/../replay/relative-61699" VARIANTS="$d/variants"
test ! -e crates/qlm-format/tests/change_operation.rs
mkdir -p crates/qlm-format/tests
cp "$e/change_operation.rs" crates/qlm-format/tests/
perl -e 'alarm 600; exec @ARGV' cargo test --locked --offline -p qlm-format --test change_operation -- --nocapture > "$d/build.log" 2>&1
sed -n 's/^.*BINDING|/BINDING|/p' "$d/build.log" > "$d/ids.txt"
test "$(wc -l < "$d/ids.txt")" -eq 30
