#!/bin/bash
# Builds, checks and packages the app for a GitHub release.
#   QLM_NATIVE_CLI=/path/to/pinned/qlm apps/workbench/release.sh VERSION OUTPUT_FOLDER
# VERSION must equal CFBundleShortVersionString in Info.plist. The output folder receives the
# zipped app, install.sh (set to install this release) and a SHA-256 file for each.
set -euo pipefail
version=${1:?Give the version, as X.Y.Z}
dist=${2:?Give an output folder}
here=$(cd "$(dirname "$0")" && pwd)
want=$(plutil -extract CFBundleShortVersionString raw -o - "$here/Info.plist")
[ "$version" = "$want" ] || { echo "Info.plist says $want, the release asks for $version" >&2; exit 1; }
app=$(bash "$here/build-foundation.sh" | tee /dev/stderr | tail -1)
[ -d "$app" ] || { echo "The build did not produce an app" >&2; exit 1; }
mkdir -p "$dist"
zip="QLM-Workbench-$version-macos-arm64.zip"
ditto -c -k --sequesterRsrc --keepParent "$app" "$dist/$zip"
# The published install.sh installs this release.
[ "$(grep -c '^release=""$' "$here/install.sh")" = 1 ] || { echo "install.sh has no release line" >&2; exit 1; }
sed "s/^release=\"\"$/release=\"$version\"/" "$here/install.sh" > "$dist/install.sh"
grep -q "^release=\"$version\"$" "$dist/install.sh"
chmod +x "$dist/install.sh"
[ "$(plutil -extract CFBundleShortVersionString raw -o - "$app/Contents/Info.plist")" = "$version" ]
[ "$(plutil -extract CFBundleIdentifier raw -o - "$app/Contents/Info.plist")" = "uk.chrishay.qlm-workbench.foundation" ]
(cd "$dist" && shasum -a 256 "$zip" > "$zip.sha256" && shasum -a 256 install.sh > install.sh.sha256)
ls -l "$dist"
