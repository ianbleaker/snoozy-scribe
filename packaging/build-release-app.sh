#!/bin/sh
# Build the release app bundle: dist/snoozy-scribe.app.
# Usage: [FEED_URL=…] packaging/build-release-app.sh <version> [signing identity name]
#
# The bundle carries the launcher (snoozy_scribe/launcher/snoozy-scribe.c,
# built with -DRELEASE_BUILD), python-build-standalone, uv, Sparkle and the
# app code. The libraries aren't shipped: on first launch bootstrap.py syncs
# Contents/Resources/app/requirements.runtime.lock into Application Support.
# Only the two PyObjC packages the setup window needs before then ship, in
# Contents/Resources/bootstrap.
#
# The app code comes from `git archive HEAD`: commit before building.
# Signing is inside-out with the release certificate, never --deep. The
# certificate is never trusted anywhere, so it's looked up without -v.
set -eu

PACKAGING_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(dirname "$PACKAGING_DIR")
# fetch.sh sources versions.env: MIN_MACOS, PYTHON_MINOR, REPO and the inputs.
. "$PACKAGING_DIR/fetch.sh"

# The app's floor. clang otherwise targets the build machine's macOS, and
# a binary's minos is the oldest macOS that will load it.
export MACOSX_DEPLOYMENT_TARGET="$MIN_MACOS"
. "$PACKAGING_DIR/codesign-cert.sh"

VERSION="${1:?usage: packaging/build-release-app.sh <version> [signing identity]}"
VERSION="${VERSION#v}"
eval "$(cd "$REPO_DIR" && python3 -m snoozy_scribe.identity --shell --release)"
IDENTITY="${2:-$SIGNING_IDENTITY}"

DIST="$REPO_DIR/dist"
APP="$DIST/$APP_NAME.app"
CONTENTS="$APP/Contents"
RES="$CONTENTS/Resources"
PY_HOME="$RES/python"
PYTHON="$PY_HOME/bin/python3"
WORK="$DIST/work"

# Check the inputs that can't be fixed mid-build first.
PUBLIC_KEY_FILE="$PACKAGING_DIR/sparkle-public-key.txt"
if [ ! -s "$PUBLIC_KEY_FILE" ]; then
    echo "error: $PUBLIC_KEY_FILE is missing; run packaging/make-release-keys.sh once (docs/releasing.md)." >&2
    exit 1
fi
SPARKLE_PUBLIC_KEY=$(tr -d '[:space:]' < "$PUBLIC_KEY_FILE")

CERT_HASH=$(signing_identity_hash "$IDENTITY")

BUILD_NUMBER=$(git -C "$REPO_DIR" rev-list --count HEAD)
# FEED_URL overrides the feed for a local update test, e.g.
# FEED_URL=http://localhost:8000/appcast.xml (ATS exempts localhost).
FEED_URL="${FEED_URL:-https://github.com/$REPO/releases/latest/download/appcast.xml}"

rm -rf "$APP" "$WORK"
mkdir -p "$CONTENTS/MacOS" "$CONTENTS/Frameworks" "$RES/app" "$RES/bootstrap" "$WORK"

# 1. Python, minus Tcl/Tk (the release path never uses Tk) and the test,
# IDLE and turtle demos. This build ships Tcl/Tk 9 with its extensions
# (itcl, thread) and dylibs beside the script folders.
echo "Unpacking Python $PYTHON_VERSION"
tar -xzf "$(fetch_input PYTHON)" -C "$RES"
rm -rf "$PY_HOME"/lib/tcl* "$PY_HOME"/lib/tk* "$PY_HOME"/lib/itcl* "$PY_HOME"/lib/thread* \
    "$PY_HOME"/lib/libtcl* "$PY_HOME"/lib/libtk* \
    "$PY_HOME"/lib/python$PYTHON_MINOR/tkinter "$PY_HOME"/lib/python$PYTHON_MINOR/idlelib \
    "$PY_HOME"/lib/python$PYTHON_MINOR/turtledemo "$PY_HOME"/lib/python$PYTHON_MINOR/test \
    "$PY_HOME"/lib/python$PYTHON_MINOR/lib-dynload/_tkinter.*
if find "$PY_HOME" -type f \( -name '*.so' -o -name '*.dylib' \) -exec otool -L {} + | grep -q 'libtcl\|libtk'; then
    echo "error: a bundled library still links Tcl/Tk" >&2
    exit 1
fi
# pip and ensurepip (uv installs everything), and the bin scripts that point
# at the build machine or at removed modules.
rm -rf "$PY_HOME"/lib/python$PYTHON_MINOR/site-packages/pip "$PY_HOME"/lib/python$PYTHON_MINOR/site-packages/pip-* \
    "$PY_HOME"/lib/python$PYTHON_MINOR/ensurepip \
    "$PY_HOME"/bin/pip* "$PY_HOME"/bin/idle* "$PY_HOME"/bin/pydoc* "$PY_HOME"/bin/*-config

# The shipped bin/python$PYTHON_MINOR is a full static interpreter (about 18 MB) that
# duplicates libpython$PYTHON_MINOR.dylib. Replace it with CPython's own main() linked
# to that dylib; getpath still finds lib/python$PYTHON_MINOR from bin/../lib. uv and
# the transcribe.py child process run it.
cat > "$WORK/python.c" <<'EOF'
#include <Python.h>
int main(int argc, char **argv) { return Py_BytesMain(argc, argv); }
EOF
rm -f "$PY_HOME/bin/python$PYTHON_MINOR"
clang -arch arm64 -O2 -o "$PY_HOME/bin/python$PYTHON_MINOR" "$WORK/python.c" \
    -I "$PY_HOME/include/python$PYTHON_MINOR" -L "$PY_HOME/lib" -lpython$PYTHON_MINOR \
    -Wl,-rpath,@executable_path/../lib
"$PYTHON" -c 'import ssl, ctypes, sqlite3' \
    || { echo "error: the python3 stub can't import the stdlib" >&2; exit 1; }

# 2. uv and Sparkle.framework (ditto keeps the framework's symlinks).
echo "Adding uv $UV_VERSION and Sparkle $SPARKLE_VERSION"
tar -xzf "$(fetch_input UV)" -C "$WORK"
cp "$WORK"/uv-*/uv "$RES/uv"
mkdir -p "$WORK/sparkle"
tar -xJf "$(fetch_input SPARKLE)" -C "$WORK/sparkle"
ditto "$WORK/sparkle/Sparkle.framework" "$CONTENTS/Frameworks/Sparkle.framework"

# 3. The lock, split: the two PyObjC packages go in the bundle, the rest is
# requirements.runtime.lock for the first-launch sync. Each entry is its
# "name==version \" line plus its indented --hash continuation lines.
LOCK="$REPO_DIR/requirements.lock"
split_lock() {  # split_lock <keep|drop>
    awk -v mode="$1" '
        /^[^ #]/ { pyobjc = ($0 ~ /^pyobjc-core==/ || $0 ~ /^pyobjc-framework-cocoa==/) }
        /^#/ { if (mode == "drop") print; next }
        (mode == "keep") == pyobjc { print }
    ' "$LOCK"
}
split_lock keep > "$WORK/bootstrap.lock"
split_lock drop > "$RES/app/requirements.runtime.lock"
[ "$(grep -c '^pyobjc' "$WORK/bootstrap.lock")" -eq 2 ] \
    || { echo "error: pyobjc-core / pyobjc-framework-cocoa not found in $LOCK" >&2; exit 1; }
echo "Installing the bootstrap PyObjC"
"$RES/uv" pip install --require-hashes --no-deps --quiet \
    --python "$PYTHON" --target "$RES/bootstrap" -r "$WORK/bootstrap.lock"
rm -rf "$RES/bootstrap/PyObjCTest"  # pyobjc-core's test suite, with dSYMs

# 4. The app code, from the committed tree.
git -C "$REPO_DIR" archive HEAD dictate.py transcribe.py clean_transcript.py snoozy_scribe \
    | tar -x -C "$RES/app"

# 5. Bytecode, compiled now: otherwise Python writes __pycache__ into the
# signed bundle on first import and breaks its seal. unchecked-hash .pyc
# files are used as they are, never rewritten.
echo "Compiling bytecode"
"$PYTHON" -m compileall -q -j 0 --invalidation-mode unchecked-hash \
    "$PY_HOME/lib/python$PYTHON_MINOR" "$RES/app" "$RES/bootstrap" >/dev/null

# 6. The asset catalog: the app icon (the Lilac feather), the lilac accent (used when the system accent is
# Multicolor) and the pill colours, as make-app.sh compiles them. actool
# comes with full Xcode only; unlike the dev build, a release without it
# fails rather than shipping the system accent and fallback colours.
echo "Compiling the asset catalog"
xcrun actool "$REPO_DIR/snoozy_scribe/defaults/Assets.xcassets" --compile "$RES" \
    --platform macosx --minimum-deployment-target "$MIN_MACOS" --app-icon AppIcon \
    --output-partial-info-plist /dev/null >/dev/null \
    || { echo "error: actool failed; the release build needs full Xcode (sudo xcode-select -s /Applications/Xcode.app)" >&2; exit 1; }

# 7. Info.plist. SUEnableAutomaticChecks is off here; the setup window
# turns automatic updates on at runtime when the user opts in.
cat > "$CONTENTS/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>$APP_NAME</string>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleExecutable</key>
    <string>$APP_NAME</string>
    <!-- The Lilac feather (Assets.xcassets/AppIcon, compiled by actool below). -->
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIconName</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$BUILD_NUMBER</string>
    <key>LSMinimumSystemVersion</key>
    <string>$MIN_MACOS</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSAccentColorName</key>
    <string>AccentColor</string>
    <!-- Right-click › Services › Should Be… (snoozy_scribe/dictation/services.py). -->
    <key>NSServices</key>
    <array>
        <dict>
            <key>NSMenuItem</key>
            <dict>
                <key>default</key>
                <string>Should Be…</string>
            </dict>
            <key>NSMessage</key>
            <string>shouldBe</string>
            <key>NSPortName</key>
            <string>$APP_NAME</string>
            <key>NSSendTypes</key>
            <array>
                <string>public.utf8-plain-text</string>
            </array>
            <key>NSRequiredContext</key>
            <dict/>
        </dict>
    </array>
    <key>NSLocalNetworkUsageDescription</key>
    <string>$APP_NAME advertises its model server to other devices on your network when you allow local-network access in Settings.</string>
    <key>NSBonjourServices</key>
    <array>
        <string>_snoozy-scribe._tcp</string>
    </array>
    <key>NSMicrophoneUsageDescription</key>
    <string>$APP_NAME records your voice for dictation.</string>
    <key>SUFeedURL</key>
    <string>$FEED_URL</string>
    <key>SUPublicEDKey</key>
    <string>$SPARKLE_PUBLIC_KEY</string>
    <key>SUEnableAutomaticChecks</key>
    <false/>
</dict>
</plist>
EOF
plutil -lint "$CONTENTS/Info.plist" >/dev/null

# 8. The launcher, against the bundled Python (not its python3-config, which
# carries the build machine's paths).
echo "Compiling the launcher"
clang -arch arm64 -O2 -o "$CONTENTS/MacOS/$APP_NAME" "$REPO_DIR/snoozy_scribe/launcher/snoozy-scribe.c" \
    -DRELEASE_BUILD -DLOG_PATH_SUFFIX="\"$LOG_PATH_SUFFIX\"" \
    -I "$PY_HOME/include/python$PYTHON_MINOR" -L "$PY_HOME/lib" -lpython$PYTHON_MINOR \
    -Wl,-rpath,@executable_path/../Resources/python/lib

rm -rf "$WORK"

# machos <dir> <file(1) description prefix>: the matching files under <dir>.
# A universal file adds "(for architecture ...)" lines without the separator.
machos() {
    find "$1" -type f -print0 | xargs -0 file -F '|' | grep "^[^|]*| *$2" | cut -d'|' -f1
}

# 9. arm64 only: drop the x86_64 half of the universal binaries (Sparkle,
# PyObjC); the app can't run on Intel anyway (MLX).
echo "Thinning universal binaries to arm64"
machos "$CONTENTS" 'Mach-O universal' | while IFS= read -r f; do
    lipo "$f" -thin arm64 -output "$f.thin" && mv -f "$f.thin" "$f"
done

# Every Mach-O must load on the floor: the two compiled here and the
# downloaded Python, uv, Sparkle and wheels alike.
echo "Checking every binary loads on macOS $MIN_MACOS"
too_new=$(machos "$CONTENTS" 'Mach-O' | while IFS= read -r f; do
    minos=$(vtool -show-build "$f" 2>/dev/null | awk '$1 == "minos" { print $2; exit }')
    # An if, not &&: the loop's status is the substitution's, under set -e.
    if [ -n "$minos" ] && [ "$(printf '%s\n%s\n' "$minos" "$MIN_MACOS" | sort -t. -k1,1n -k2,2n | tail -1)" != "$MIN_MACOS" ]; then
        echo "  $minos ${f#"$APP/"}"
    fi
done)
if [ -n "$too_new" ]; then
    echo "error: these need a macOS newer than $MIN_MACOS:" >&2
    echo "$too_new" >&2
    exit 1
fi

# 10. Sign inside-out, by SHA-1, never --deep, no hardened runtime: every
# Mach-O file under Resources (found by content, not extension), Sparkle's
# nested helpers, the framework, the launcher, then the app.
echo "Signing with \"$IDENTITY\" ($CERT_HASH)"
xattr -cr "$APP"
sign() { codesign --force --timestamp=none -s "$CERT_HASH" "$@"; }
machos "$RES" 'Mach-O' | tr '\n' '\0' | xargs -0 codesign --force --timestamp=none -s "$CERT_HASH"
SPARKLE_B="$CONTENTS/Frameworks/Sparkle.framework/Versions/B"
for nested in "$SPARKLE_B"/XPCServices/*.xpc "$SPARKLE_B/Autoupdate" "$SPARKLE_B/Updater.app"; do
    [ -e "$nested" ] && sign "$nested"
done
sign "$CONTENTS/Frameworks/Sparkle.framework"
sign "$CONTENTS/MacOS/$APP_NAME"
sign "$APP"

# install.sh pins the release certificate; a build signed with another one
# would fail every install. An error in CI, a warning for local test builds.
LEAF_SHA1=$(codesign -d -r- "$APP" 2>&1 | sed -n 's/.*certificate leaf = H"\([0-9a-fA-F]*\)".*/\1/p')
PINNED_SHA1=$(sed -n 's/^RELEASE_CERT_SHA1=//p' "$REPO_DIR/install.sh")
if [ "$LEAF_SHA1" != "$PINNED_SHA1" ]; then
    msg="the app's certificate ($LEAF_SHA1) isn't the one install.sh pins (RELEASE_CERT_SHA1=$PINNED_SHA1)"
    if [ -n "${CI:-}" ]; then
        echo "error: $msg" >&2
        exit 1
    fi
    echo "warning: $msg; install.sh will refuse this build" >&2
fi

echo "Built $APP ($VERSION, build $BUILD_NUMBER)"
