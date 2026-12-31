#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bounded() { perl -e 'alarm 420; exec @ARGV' "$@"; }
features=()
if [[ "${QLM_FOUNDATION2:-0}" == 1 ]]; then features=(--features foundation2); fi
if [[ -z "${QLM_NATIVE_CLI:-}" ]]; then
    bounded cargo build --locked --release -p qlm-cli -j 2 ${features[@]+"${features[@]}"}
    QLM_NATIVE_CLI="${CARGO_TARGET_DIR:-$PWD/target}/release/qlm"
fi
data="${QLM_LESSON_DIR:-$PWD/examples/data}"
base="$PWD/target"
mkdir -p "$base"
stage=$(mktemp -d "$base/Foundation.XXXXXX")
app="$stage/QLM Workbench.app"
bin="$app/Contents/MacOS"
res="$app/Contents/Resources"
mkdir -p "$bin" "$res" "$stage/Models"
cp "$QLM_NATIVE_CLI" "$bin/qlm"
cp "$data"/{lesson,append,held}.txt "$res/"
cd apps/workbench
cp Info.plist "$app/Contents/"
if [[ "${QLM_REVIEW:-0}" == 1 ]]; then
    plutil -replace CFBundleIdentifier -string uk.chrishay.qlm-workbench.wave2 "$app/Contents/Info.plist"
    plutil -insert QLMReview -string "QLM Workbench Wave 2" "$app/Contents/Info.plist"
fi
flags=(-parse-as-library -swift-version 5 -module-cache-path "$base/FoundationNativeModules")
if [[ "${QLM_FOUNDATION2:-0}" == 1 ]]; then flags+=(-D FOUNDATION2); fi
shared=(Shared/{Transport,Threads}.swift Foundation/{Types,Runtime,Tokenization,Studies,Assessment,Positions}.swift)
bounded swiftc "${flags[@]}" "${shared[@]}" Shared/{ChatView,ChatActions}.swift Foundation/{Lab,Workbench,TokenizationView,ResearchView,Suites,Diagnostics,PredictionPair}.swift -o "$bin/Workbench"
bounded swift -module-cache-path "$base/FoundationNativeModules" Icon.swift "$stage/QLM.iconset"
iconutil -c icns -o "$res/QLM.icns" "$stage/QLM.iconset"
codesign --force --sign - "$bin/qlm"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
bounded swiftc "${flags[@]}" "${shared[@]}" Shared/ChatActions.swift Foundation/{Lab,Checks}.swift -o "$stage/checks"
bounded "$stage/checks" "$bin/qlm" "$stage/test" "$res"
bounded "$bin/qlm" fit "$stage/Models/lesson.db" --input "$res/lesson.txt" --max-tokens 3000000 --max-stories 10000 --max-steps 32 --max-evidence 32 > "$stage/lesson.json"
echo "$app"
