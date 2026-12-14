#!/bin/sh
# Build the app bundle, a double-clickable macOS launcher for the dictate.py
# menu-bar app (its menu opens the Transcribe audio window). The name,
# bundle ID and log path come from snoozy_scribe/identity.py.
#
# The bundle's executable is a small compiled launcher with this repo's
# absolute path baked in (the REPO_DIR define, used only to find the .venv and
# dictate.py; the app runs in $HOME), so the .app can be moved anywhere
# (Applications, Dock, Desktop). Rerun this script if the repo moves. setup.sh runs it and installs
# the result; see docs/development.md.
set -eu

REPO_DIR=$(cd "$(dirname "$0")" && pwd)

if [ ! -x "$REPO_DIR/.venv/bin/python" ]; then
    echo "error: $REPO_DIR/.venv not found. Run ./setup.sh first." >&2
    exit 1
fi

# -m finds the package from the current directory, hence the cd.
eval "$(cd "$REPO_DIR" && .venv/bin/python -m snoozy_scribe.identity --shell)"
APP="$REPO_DIR/$APP_NAME.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"

cat > "$APP/Contents/Info.plist" <<EOF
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
    <string>1.0</string>
    <key>LSUIElement</key>
    <true/>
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
    <key>NSAccentColorName</key>
    <string>AccentColor</string>
</dict>
</plist>
EOF

# The executable embeds Python rather than exec'ing .venv/bin/python, so
# macOS credits permissions to the app and not to Python. See
# snoozy_scribe/launcher/snoozy-scribe.c. It links the venv's base Python, so
# rerun ./setup.sh after a Homebrew Python upgrade.
PY_CONFIG="$("$REPO_DIR/.venv/bin/python" -c 'import sys; print(sys._base_executable)')-config"
# shellcheck disable=SC2046
clang -o "$APP/Contents/MacOS/$APP_NAME" "$REPO_DIR/snoozy_scribe/launcher/snoozy-scribe.c" \
    $("$PY_CONFIG" --cflags) $("$PY_CONFIG" --ldflags --embed) \
    -DREPO_DIR="\"$REPO_DIR\"" -DLOG_PATH_SUFFIX="\"$LOG_PATH_SUFFIX\""

# The asset catalog holds the app icon (the Lilac feather), the lilac accent (used when the system accent is
# Multicolor) and the pill colours. actool comes with Xcode only, not the
# command-line tools; without it the app has no icon and uses the system accent and colours.
mkdir -p "$APP/Contents/Resources"
if ! xcrun -f actool >/dev/null 2>&1; then
    echo "warning: no actool (Xcode); skipping the accent colour. With Xcode installed: sudo xcode-select -s /Applications/Xcode.app" >&2
elif ! xcrun actool "$REPO_DIR/snoozy_scribe/defaults/Assets.xcassets" --compile "$APP/Contents/Resources" \
        --platform macosx --minimum-deployment-target 15.0 --app-icon AppIcon \
        --output-partial-info-plist /dev/null >/dev/null; then
    echo "warning: actool failed (see above); skipping the accent colour" >&2
fi

# macOS keys the Microphone and Accessibility grants to the
# signature's designated requirement. Signed with setup.sh's self-signed
# certificate, that names the certificate, so grants survive rebuilds. An
# ad-hoc signature names the build's code hash instead, so every rebuild
# loses them. Sign by SHA-1 so a duplicate certificate can't make the name
# ambiguous.
CERT_HASH=$(security find-identity -v -p codesigning 2>/dev/null \
    | grep -F "\"$SIGNING_IDENTITY\"" | head -n 1 | awk '{print $2}')
if [ -n "$CERT_HASH" ]; then
    codesign --force --deep -s "$CERT_HASH" "$APP"
    echo "Signed with \"$SIGNING_IDENTITY\""
else
    codesign --force --deep -s - "$APP"
    echo "Signed ad-hoc (no \"$SIGNING_IDENTITY\" certificate; ./setup.sh creates one)"
fi

echo "Built $APP"
echo "Run ./setup.sh to install it to ~/Applications, or drag it there to launch $APP_NAME with a click. It runs in the menu bar."
