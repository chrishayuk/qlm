#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${QLM_NATIVE_MODEL:?Set QLM_NATIVE_MODEL to a qualified checkpoint directory}"
out="$(cd ../.. && pwd)/target"
cli=${QLM_NATIVE_CLI:-$out/release/qlm}
mkdir -p "$out/WorkbenchModules"
stage=$(mktemp -d "$out/workbench.XXXXXX")
# The experiments edition is a separate app with its own pins. It opens no document type.
edition=${QLM_WORKBENCH_EDITION:-stable}
flags=()
case $edition in
    stable) name="QLM Workbench Stable Preview"; pins=preview.json ;;
    experiments) name="QLM Workbench Experiments"; pins=experiments.json; flags=(-D EXPERIMENTS) ;;
    *) echo "Unknown edition: $edition" >&2; exit 1 ;;
esac
app="$stage/$name.app"
bin="$app/Contents/MacOS"
res="$app/Contents/Resources"
mkdir -p "$bin" "$res"
cp Info.plist "$app/Contents/"
if [ "$edition" = experiments ]; then
    plutil -replace CFBundleIdentifier -string uk.chrishay.qlm-workbench.experiments "$app/Contents/Info.plist"
    plutil -replace CFBundleName -string "$name" "$app/Contents/Info.plist"
    plutil -remove CFBundleDocumentTypes "$app/Contents/Info.plist"
fi
cp "$cli" "$bin/qlm"
codesign --force --sign - "$bin/qlm"
test -z "$(find "$QLM_NATIVE_MODEL" -type l -print)"
ditto "$QLM_NATIVE_MODEL" "$res/model"
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"model.info"}' | "$bin/qlm" rpc "$res/model" --max-tokens "$(plutil -extract limit raw -o - "$pins")" > "$stage/info.json"
field() { plutil -extract "result.$1" raw -o - "$stage/info.json"; }
hash_file() { shasum -a 256 "$1" | cut -d' ' -f1; }
expected() { plutil -extract "$1" raw -o - "$pins"; }
test "$(field api)" = "$(expected api)"
test "$(field capabilities.occurrence_links)" = true
test "$(field checkpoint_id)" = "$(expected checkpoint)"
test "$(field engine_revision)" = "$(expected engine)"
test "$(hash_file "$res/model/manifest.json")" = "$(expected manifest)"
plutil -insert binary -string "$(hash_file "$bin/qlm")" -o "$res/worker.json" "$pins"
plutil -convert json "$res/worker.json"
swift_options=(-module-cache-path "$out/WorkbenchModules" -swift-version 5 -parse-as-library ${flags[@]+"${flags[@]}"})
sources=(Worker.swift Session.swift NativeRead.swift Checkpoints.swift TurnReads.swift)
perl -e 'alarm 180;exec @ARGV' swiftc "${swift_options[@]}" "${sources[@]}" DEL4.swift Playground.swift LocalPlayground.swift TurnReadsView.swift History.swift Graph.swift Evidence.swift MessageSelection.swift StudioControls.swift Workbench.swift -o "$bin/Workbench"
perl -e 'alarm 60;exec @ARGV' swift -module-cache-path "$out/WorkbenchModules" Icon.swift "$stage/QLM.iconset"
iconutil -c icns -o "$res/QLM.icns" "$stage/QLM.iconset"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
perl -e 'alarm 90;exec @ARGV' swiftc "${swift_options[@]}" "${sources[@]}" NativeChecks.swift -o "$stage/NativeChecks"
perl -e 'alarm 90;exec @ARGV' "$stage/NativeChecks" "$bin/qlm"
perl -e 'alarm 90;exec @ARGV' swiftc "${swift_options[@]}" "${sources[@]}" FaultChecks.swift -o "$stage/FaultChecks"
perl -e 'alarm 60;exec @ARGV' "$stage/FaultChecks"
echo "$app"
