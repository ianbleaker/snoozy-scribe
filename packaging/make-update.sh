#!/bin/sh
# Package a built release app as a Sparkle update: dist/snoozy-scribe-<version>.zip
# and dist/appcast.xml (one item, EdDSA-signed).
# Usage: packaging/make-update.sh [app path, default dist/snoozy-scribe.app]
#
# The Sparkle private key comes from SPARKLE_KEY_FILE when set (CI), else from
# the login keychain where make-release-keys.sh put it.
# DOWNLOAD_URL_BASE overrides where the appcast says the zip lives (default:
# the GitHub Release for tag v<version>); for a local test serve dist/ with
# `python3 -m http.server 8000` and pass DOWNLOAD_URL_BASE=http://localhost:8000.
set -eu

PACKAGING_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_DIR=$(dirname "$PACKAGING_DIR")
# fetch.sh sources versions.env (REPO and the inputs).
. "$PACKAGING_DIR/fetch.sh"

DIST="$REPO_DIR/dist"
APP="${1:-$DIST/snoozy-scribe.app}"
[ -d "$APP" ] || { echo "error: $APP not found; run packaging/build-release-app.sh first." >&2; exit 1; }

plist() { /usr/libexec/PlistBuddy -c "Print :$1" "$APP/Contents/Info.plist"; }
NAME=$(plist CFBundleName)
VERSION=$(plist CFBundleShortVersionString)
BUILD=$(plist CFBundleVersion)
RELEASE_PAGE="https://github.com/$REPO/releases/tag/v$VERSION"
URL_BASE="${DOWNLOAD_URL_BASE:-https://github.com/$REPO/releases/download/v$VERSION}"

SPARKLE_DIR="$BUILD_CACHE/sparkle-$SPARKLE_VERSION"
if [ ! -x "$SPARKLE_DIR/bin/sign_update" ]; then
    archive=$(fetch_input SPARKLE)
    mkdir -p "$SPARKLE_DIR"
    tar -xJf "$archive" -C "$SPARKLE_DIR"
fi

ZIP_NAME="$NAME-$VERSION.zip"
ZIP="$DIST/$ZIP_NAME"
rm -f "$ZIP"
ditto -c -k --keepParent "$APP" "$ZIP"

if [ -n "${SPARKLE_KEY_FILE:-}" ]; then
    SIGNATURE=$("$SPARKLE_DIR/bin/sign_update" --ed-key-file "$SPARKLE_KEY_FILE" "$ZIP")
else
    SIGNATURE=$("$SPARKLE_DIR/bin/sign_update" --account snoozy-scribe "$ZIP")
fi
# SIGNATURE is the enclosure's attributes: sparkle:edSignature="…" length="…"
case "$SIGNATURE" in
    *sparkle:edSignature=*length=*) ;;
    *) echo "error: unexpected sign_update output: $SIGNATURE" >&2; exit 1 ;;
esac

cat > "$DIST/appcast.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0" xmlns:sparkle="http://www.andymatuschak.org/xml-namespaces/sparkle">
  <channel>
    <title>$NAME</title>
    <item>
      <title>$NAME $VERSION</title>
      <pubDate>$(LC_ALL=C date -u '+%a, %d %b %Y %H:%M:%S +0000')</pubDate>
      <sparkle:version>$BUILD</sparkle:version>
      <sparkle:shortVersionString>$VERSION</sparkle:shortVersionString>
      <sparkle:minimumSystemVersion>15.0</sparkle:minimumSystemVersion>
      <sparkle:releaseNotesLink>$RELEASE_PAGE</sparkle:releaseNotesLink>
      <enclosure url="$URL_BASE/$ZIP_NAME" type="application/octet-stream" $SIGNATURE />
    </item>
  </channel>
</rss>
EOF
xmllint --noout "$DIST/appcast.xml"

echo "Wrote $ZIP and $DIST/appcast.xml ($VERSION, build $BUILD)"
