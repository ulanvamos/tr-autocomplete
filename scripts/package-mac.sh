#!/bin/bash
# Builds dist/TRFlow-v<version>-mac.dmg for Apple Silicon. Runs on a Mac with Rust and the command
# line tools of Xcode.
# Usage: scripts/package-mac.sh [--skip-build]
set -euo pipefail
cd "$(dirname "$0")/.."

export MACOSX_DEPLOYMENT_TARGET=13.0
target=aarch64-apple-darwin
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -1)
test -n "$version"

if [ "${1:-}" != --skip-build ]; then
    cargo build --release --locked --target "$target" -p daemon --bin TRFlow
fi

model=(tr_lexicon.fst tr_ascii.fst tr_ascii_targets.bin tr_ngram.bin)
builtin=artifacts/tier15/trflow-30m-q8_0.gguf
if [ ! -f artifacts/model/tr_lexicon.fst ] || [ ! -f "$builtin" ]; then
    # The same files as in the published Windows package.
    release=1.5.0
    package=target/TRFlow-v$release-win64.zip
    curl -fsSL -o "$package" "https://github.com/ulanvamos/tr-autocomplete/releases/download/v$release/TRFlow-v$release-win64.zip"
    echo "c405d150827d9f526924355be9812dc35aaa986c16b15513f41cfe5472c77f14  $package" | shasum -a 256 -c -
    mkdir -p artifacts
    tar -xf "$package" --strip-components 1 TRFlow/artifacts
fi

stage=target/package-mac
app="$stage/TRFlow.app"
rm -rf "$stage"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/artifacts/model" "$app/Contents/Resources/artifacts/tier15"
cp "target/$target/release/TRFlow" "$app/Contents/MacOS/"
for f in "${model[@]}"; do cp "artifacts/model/$f" "$app/Contents/Resources/artifacts/model/"; done
cp "$builtin" "$app/Contents/Resources/artifacts/tier15/"
cp PRIVACY.md LICENSE NOTICE "$app/Contents/Resources/"
sed "s/@VERSION@/$version/g" packaging/Info.plist > "$app/Contents/Info.plist"

icon=$(ls -t target/$target/release/build/daemon*/out/trflow_app_1024.png target/$target/release/build/daemon*/*/out/trflow_app_1024.png 2>/dev/null | head -1)
set="$stage/TRFlow.iconset"
mkdir -p "$set"
for size in 16 32 128 256 512; do
    sips -z $size $size "$icon" --out "$set/icon_${size}x$size.png" > /dev/null
    sips -z $((size * 2)) $((size * 2)) "$icon" --out "$set/icon_${size}x$size@2x.png" > /dev/null
done
iconutil -c icns -o "$app/Contents/Resources/TRFlow.icns" "$set"
rm -r "$set"

plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - --identifier dev.trflow.TRFlow "$app"
codesign --verify --strict "$app"

ln -s /Applications "$stage/Applications"
cp packaging/OKU-BENI-MAC.txt "$stage/Önce Beni Oku.txt"
mkdir -p dist
dmg="dist/TRFlow-v$version-mac.dmg"
rm -f "$dmg"
hdiutil create -quiet -volname "TR Flow" -srcfolder "$stage" -fs HFS+ -format UDZO "$dmg"
echo "$dmg"
shasum -a 256 "$dmg"
