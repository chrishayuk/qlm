#!/bin/bash
# Installs QLM Workbench from a GitHub release of chrishayuk/qlm.
#
#   curl -fsSL https://github.com/chrishayuk/qlm/releases/download/workbench-vVERSION/install.sh | bash
#
# The copy attached to a release installs that release. A copy run from the source tree installs
# the newest published release. The app is downloaded with its published SHA-256 and checked
# before anything is unpacked. Settings, all optional:
#   QLM_WORKBENCH_VERSION=0.1.0   install this release instead
#   QLM_WORKBENCH_DIR=/Applications   install here instead of ~/Applications
#   QLM_WORKBENCH_OPEN=1          open the app when installed
set -euo pipefail

repo=chrishayuk/qlm
prefix=workbench-v
app="QLM Workbench Stable Preview.app"
bundle=uk.chrishay.qlm-workbench.stable-preview
dir=${QLM_WORKBENCH_DIR:-$HOME/Applications}
# release.sh writes the release's own version here in the copy it publishes.
release=""

fail() { echo "QLM Workbench install: $*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || fail "the app runs on macOS only."
[ "$(uname -m)" = arm64 ] || fail "this release is built for Apple silicon (arm64) only."
major=$(sw_vers -productVersion | cut -d. -f1)
[ "$major" -ge 14 ] || fail "macOS 14 or later is required."

if [ -n "${QLM_WORKBENCH_VERSION:-}" ]; then
    tag="$prefix$QLM_WORKBENCH_VERSION"
elif [ -n "$release" ]; then
    tag="$prefix$release"
else
    # The newest published release whose tag starts with workbench-v. Engine releases (v*) are skipped.
    list=$(curl -fsSL -H "Accept: application/vnd.github+json" "https://api.github.com/repos/$repo/releases?per_page=100") \
        || fail "could not list the releases of $repo."
    tag=""
    i=0
    while name=$(printf '%s' "$list" | plutil -extract "$i.tag_name" raw -o - - 2>/dev/null); do
        pre=$(printf '%s' "$list" | plutil -extract "$i.prerelease" raw -o - - 2>/dev/null || echo false)
        case "$name" in "$prefix"*) [ "$pre" = true ] || { tag=$name; break; } ;; esac
        i=$((i + 1))
    done
    [ -n "$tag" ] || fail "no QLM Workbench release is published yet."
fi
version=${tag#"$prefix"}
zip="QLM-Workbench-$version-macos-arm64.zip"
base="https://github.com/$repo/releases/download/$tag"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
echo "Downloading QLM Workbench $version"
curl -fsSL -o "$work/$zip" "$base/$zip" || fail "could not download $zip from release $tag."
curl -fsSL -o "$work/$zip.sha256" "$base/$zip.sha256" || fail "release $tag has no SHA-256 file for $zip."
(cd "$work" && shasum -a 256 -c "$zip.sha256" >/dev/null) || fail "the download does not match its published SHA-256. Nothing was installed."

ditto -x -k "$work/$zip" "$work/unpacked"
new="$work/unpacked/$app"
[ -d "$new" ] || fail "the archive does not contain $app."
codesign --verify --strict "$new" 2>/dev/null || fail "the app's signature does not verify. Nothing was installed."
[ "$(plutil -extract CFBundleIdentifier raw -o - "$new/Contents/Info.plist")" = "$bundle" ] || fail "the archive holds a different app."
[ "$(plutil -extract CFBundleShortVersionString raw -o - "$new/Contents/Info.plist")" = "$version" ] || fail "the app's version is not $version."

if pgrep -f "$dir/$app/Contents/MacOS/Workbench" >/dev/null; then
    fail "QLM Workbench is running from $dir. Quit it, then run this again."
fi
mkdir -p "$dir"
if [ -e "$dir/$app" ]; then mv "$dir/$app" "$work/previous"; fi
mv "$new" "$dir/$app" || { [ -e "$work/previous" ] && mv "$work/previous" "$dir/$app"; fail "could not write to $dir."; }

echo "Installed QLM Workbench $version in $dir."
echo "It is ad-hoc signed, not notarised by Apple. It ships with a small built-in test model;"
echo "choose your own checkpoints under Models, or connect to your own engine under Settings."
if [ "${QLM_WORKBENCH_OPEN:-0}" = 1 ]; then open "$dir/$app"; else echo "Open it with: open \"$dir/$app\""; fi
