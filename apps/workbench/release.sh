#!/bin/bash
# Builds, checks and packages the app for a GitHub release.
#   QLM_NATIVE_CLI=/path/to/pinned/qlm apps/workbench/release.sh VERSION OUTPUT_FOLDER
# VERSION must equal CFBundleShortVersionString in Info.plist. The output folder receives the
# zipped app, install.sh (set to install this release) and a SHA-256 file for each.
set -euo pipefail
version=${1:?Give the version, for example 0.1.0}
dist=${2:?Give an output folder}
here=$(cd "$(dirname "$0")" && pwd)
want=$(plutil -extract CFBundleShortVersionString raw -o - "$here/Info.plist")
[ "$version" = "$want" ] || { echo "Info.plist says $want, the release asks for $version" >&2; exit 1; }
app=$(QLM_NATIVE_MODEL="${QLM_NATIVE_MODEL:-$here/testmodel}" "$here/build.sh" | tee /dev/stderr | tail -1)
[ -d "$app" ] || { echo "The build did not produce an app" >&2; exit 1; }
mkdir -p "$dist"
zip="QLM-Workbench-$version-macos-arm64.zip"
ditto -c -k --sequesterRsrc --keepParent "$app" "$dist/$zip"
# The published install.sh installs this release.
[ "$(grep -c '^release=""$' "$here/install.sh")" = 1 ] || { echo "install.sh has no release line" >&2; exit 1; }
sed "s/^release=\"\"$/release=\"$version\"/" "$here/install.sh" > "$dist/install.sh"
grep -q "^release=\"$version\"$" "$dist/install.sh"
chmod +x "$dist/install.sh"
# The README's install command names this release.
grep -q "releases/download/workbench-v$version/install.sh" "$here/README.md" \
    || { echo "README.md's install command does not name workbench-v$version" >&2; exit 1; }
(cd "$dist" && shasum -a 256 "$zip" > "$zip.sha256" && shasum -a 256 install.sh > install.sh.sha256)
ls -l "$dist"
