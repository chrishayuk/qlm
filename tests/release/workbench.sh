#!/bin/bash
# From the Workbench repo root. Arguments: candidate CLI, expected full engine revision,
# trusted comparator CLI, expected comparator revision, fresh results path.
set -euo pipefail
test "$#" = 5
candidate=$1
revision=$2
reference=$3
baseline=$4
mkdir "$5"
out=$(cd "$5" && pwd)
app="$PWD/apps/workbench"
stage=$(mktemp -d /private/tmp/qlm-wb-check.XXXXXX)
echo "$stage" > "$out/staging-path"
git rev-parse HEAD > "$out/workbench-revision"
git diff --exit-code HEAD -- apps/workbench
shasum -a 256 "$candidate" "$reference" "$0" "$app/preview.json" "$app/testmodel/manifest.json" > "$out/inputs.sha256"
swiftc --version > "$out/compiler"
mkdir -p "$stage/MacOS" "$stage/Resources"
cp "$candidate" "$stage/MacOS/qlm"
cli="$stage/MacOS/qlm"
ditto "$app/testmodel" "$stage/Resources/model"
model="$stage/Resources/model"
hash_file() { shasum -a 256 "$1" | cut -d' ' -f1; }
get() { plutil -extract "$2" raw -o - "$1"; }
limit=$(get "$app/preview.json" limit)
test "$(hash_file "$model/manifest.json")" = "$(get "$app/preview.json" manifest)"
cat > "$out/requests.jsonl" <<'REQUESTS'
{"prompt":"hi","max_tokens":8,"ends":1,"distribution":true}
{"prompt":"Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the","max_tokens":8,"ends":1,"distribution":true}
{"prompt":"Lily gave Tom the apple. Lily gave Sam the pear. Sam ate the","max_tokens":8,"ends":1,"distribution":true}
{"prompt":"Lily gave Tom the apple. Lily gave Sam the pear. Tom ate the","max_tokens":8,"ends":2,"distribution":true}
REQUESTS
for name in reference candidate; do
    bin="$reference"; expected="$baseline"
    if [[ "$name" = candidate ]]; then bin="$cli"; expected="$revision"; fi
    info="$out/$name.info.json"
    echo '{"jsonrpc":"2.0","id":1,"method":"model.info"}' | perl -e 'alarm 60; exec @ARGV' "$bin" rpc "$model" --max-tokens "$limit" > "$info"
    test "$(get "$info" result.engine_revision)" = "$expected"
    test "$(get "$info" result.api)" = "$(get "$app/preview.json" api)"
    test "$(get "$info" result.checkpoint_id)" = "$(get "$app/preview.json" checkpoint)"
    test "$(get "$info" result.capabilities.occurrence_links)" = true
    for pass in first cold; do
        log="$out/$name.$pass.jsonl"
        perl -e 'alarm 60; exec @ARGV' "$bin" run "$model" --max-tokens "$limit" < "$out/requests.jsonl" > "$log"
        test "$(wc -l < "$log")" -eq 5
        if grep -q '"error":' "$log"; then exit 1; fi
    done
    cmp "$out/$name.first.jsonl" "$out/$name.cold.jsonl"
    [[ "$expected" =~ ^[a-f0-9]{40}$ ]] || exit 1
    sed "s/\"engine_revision\":\"$expected\"/\"engine_revision\":\"REVISION\"/g" "$out/$name.first.jsonl" > "$out/$name.rows"
done
status=0
if cmp "$out/reference.rows" "$out/candidate.rows"; then echo 'PASS exact CLI header and rows except declared engine_revision'
else echo 'DIFFERENT CLI rows, review required'; status=1; fi
# Generate an ephemeral test record only. Do not write preview.json or build an app.
record="$stage/Resources/worker.json"
plutil -create xml1 "$record"
for field in api manifest checkpoint; do
    plutil -insert "$field" -string "$(get "$app/preview.json" "$field")" "$record"
done
plutil -insert limit -integer "$limit" "$record"
plutil -insert engine -string "$revision" "$record"
plutil -insert binary -string "$(hash_file "$cli")" "$record"
plutil -convert json "$record"
cp "$record" "$out/test-worker.json"
cd "$app"
source ./sources.sh
opts=(-module-cache-path "$stage/modules" -swift-version 5 -parse-as-library)
perl -e 'alarm 180; exec @ARGV' swiftc "${opts[@]}" -typecheck "${common[@]}" "${views[@]}"
for test in NativeChecks ServerChecks FaultChecks; do
    perl -e 'alarm 120; exec @ARGV' swiftc "${opts[@]}" "${common[@]}" "$test.swift" -o "$stage/$test"
    args=()
    if [[ "$test" != FaultChecks ]]; then args+=("$cli"); fi
    if perl -e 'alarm 180; exec @ARGV' "$stage/$test" ${args[@]+"${args[@]}"} >"$out/$test.log" 2>&1; then echo "PASS $test"
    else echo "FAIL $test"; status=1; fi
done
exit "$status"
