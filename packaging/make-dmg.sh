#!/bin/sh
# Package a built release app as dist/snoozy-scribe-<version>.dmg: the app
# next to an Applications alias, so installing is a drag.
# Usage: packaging/make-dmg.sh [app path, default dist/snoozy-scribe.app]
#
# The DMG is deliberately unsigned. Gatekeeper rejects a quarantined DMG
# signed with the untrusted release certificate, which costs users a second
# Open Anyway; an unsigned one mounts without asking. The app inside is
# signed and still quarantined, so it gets its one Open Anyway.
set -eu

PACKAGING_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(dirname "$PACKAGING_DIR")
eval "$(cd "$REPO_DIR" && python3 -m snoozy_scribe.identity --shell --release)"

DIST="$REPO_DIR/dist"
APP="${1:-$DIST/$APP_NAME.app}"
[ -d "$APP" ] || { echo "error: $APP not found; run packaging/build-release-app.sh first." >&2; exit 1; }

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

echo "Wrote $DMG ($VERSION)"
