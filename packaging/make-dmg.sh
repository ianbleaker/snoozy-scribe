#!/bin/sh
# Package a built release app as dist/snoozy-scribe-<version>.dmg: the app
# next to an Applications alias, so installing is a drag. The DMG is signed
# with the release certificate.
# Usage: packaging/make-dmg.sh [app path, default dist/snoozy-scribe.app] [signing identity name]
set -eu

PACKAGING_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(dirname "$PACKAGING_DIR")
. "$PACKAGING_DIR/codesign-cert.sh"
eval "$(cd "$REPO_DIR" && python3 -m snoozy_scribe.identity --shell --release)"

DIST="$REPO_DIR/dist"
APP="${1:-$DIST/$APP_NAME.app}"
IDENTITY="${2:-$SIGNING_IDENTITY}"
[ -d "$APP" ] || { echo "error: $APP not found; run packaging/build-release-app.sh first." >&2; exit 1; }
CERT_HASH=$(signing_identity_hash "$IDENTITY")

plist() { /usr/libexec/PlistBuddy -c "Print :$1" "$APP/Contents/Info.plist"; }
NAME=$(plist CFBundleName)
VERSION=$(plist CFBundleShortVersionString)

STAGE=$(mktemp -d "$DIST/dmg-stage.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
ditto "$APP" "$STAGE/$NAME.app"
ln -s /Applications "$STAGE/Applications"

DMG="$DIST/$NAME-$VERSION.dmg"
rm -f "$DMG"
hdiutil create -quiet -volname "$NAME $VERSION" -srcfolder "$STAGE" -fs HFS+ -format UDZO "$DMG"
codesign --force --timestamp=none -i "$BUNDLE_ID" -s "$CERT_HASH" "$DMG"

echo "Wrote $DMG ($VERSION)"
