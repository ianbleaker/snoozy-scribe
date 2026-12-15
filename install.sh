#!/bin/sh
# Install the latest snoozy-scribe release into /Applications and open it:
#
#   curl -fsSL https://raw.githubusercontent.com/ianbleaker/snoozy-scribe/main/install.sh | sh
#
# Downloaded with curl, the app carries no quarantine flag, so it opens
# without Gatekeeper's Open Anyway step. Rerunning it replaces an installed
# copy (quitting it first); settings, models and permission grants are kept.
#
# Environment:
#   SNOOZY_SCRIBE_INSTALL_DIR=<dir>  install there instead of /Applications
#   SNOOZY_SCRIBE_PRERELEASE=1       take the newest pre-release too
#   SNOOZY_SCRIBE_NO_OPEN=1          don't open the app afterwards
#
# Until a stable release exists, the newest pre-release is installed.
set -eu

REPO=ianbleaker/snoozy-scribe
APP_NAME=snoozy-scribe
BUNDLE_ID=io.github.ianbleaker.snoozy-scribe
# SHA-1 of the "snoozy-scribe Release" certificate (packaging/make-release-keys.sh)
# that signs every release. codesign --verify alone accepts any signature, ad-hoc
# included. packaging/build-release-app.sh checks a build against this value.
RELEASE_CERT_SHA1=7b113051d8862134657c90f182ca7119adb65013
MIN_MACOS=15
DEST="${SNOOZY_SCRIBE_INSTALL_DIR:-/Applications}"
APP="$DEST/$APP_NAME.app"

fail() { echo "error: $*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || fail "$APP_NAME is a Mac app."
[ "$(uname -m)" = arm64 ] || fail "$APP_NAME needs a Mac with Apple Silicon."
OS_MAJOR=$(sw_vers -productVersion | cut -d. -f1)
[ "$OS_MAJOR" -ge "$MIN_MACOS" ] || fail "$APP_NAME needs macOS $MIN_MACOS or later."
[ -d "$DEST" ] || fail "$DEST doesn't exist."
[ -w "$DEST" ] || fail "can't write to $DEST. Rerun as an admin user, or set SNOOZY_SCRIBE_INSTALL_DIR=\$HOME/Applications."

# The release's app zip (the one Sparkle updates from). Asset names carry the
# version, so read the URL from the API rather than guessing it.
api() { curl -fsSL -H "Accept: application/vnd.github+json" "https://api.github.com/repos/$REPO/$1"; }
zip_url() {
    grep -o "\"browser_download_url\": *\"[^\"]*/$APP_NAME-[^\"/]*\\.zip\"" | head -n 1 | sed 's/.*"\(https:[^"]*\)"$/\1/'
}
URL=""
if [ "${SNOOZY_SCRIBE_PRERELEASE:-0}" != 1 ]; then
    URL=$(api releases/latest 2>/dev/null | zip_url) || URL=""
fi
if [ -z "$URL" ]; then
    # Newest first; the update-feed release holds no zip, so it's skipped.
    URL=$(api "releases?per_page=20" | zip_url) || URL=""
fi
[ -n "$URL" ] || fail "couldn't find a release to download from github.com/$REPO/releases."

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
echo "Downloading $(basename "$URL")"
curl -fL --progress-bar -o "$WORK/app.zip" "$URL"
# ditto keeps Sparkle.framework's symlinks.
ditto -x -k "$WORK/app.zip" "$WORK"
NEW="$WORK/$APP_NAME.app"
[ -d "$NEW" ] || fail "the download has no $APP_NAME.app."
[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$NEW/Contents/Info.plist")" = "$BUNDLE_ID" ] \
    || fail "the download isn't $APP_NAME."
codesign --verify --strict -R="certificate leaf = H\"$RELEASE_CERT_SHA1\"" "$NEW" \
    || fail "the download isn't signed with the $APP_NAME release certificate."

if [ "$(osascript -e "application id \"$BUNDLE_ID\" is running" 2>/dev/null)" = true ]; then
    echo "Quitting the running $APP_NAME"
    osascript -e "quit app id \"$BUNDLE_ID\"" >/dev/null
    i=0
    while [ "$(osascript -e "application id \"$BUNDLE_ID\" is running")" = true ]; do
        i=$((i + 1))
        [ "$i" -le 20 ] || fail "$APP_NAME didn't quit; quit it from its menu-bar icon and rerun."
        sleep 0.5
    done
fi

rm -rf "$APP"
ditto "$NEW" "$APP"
xattr -dr com.apple.quarantine "$APP" 2>/dev/null || true
VERSION=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")
echo "Installed $APP_NAME $VERSION in $DEST"

if [ "${SNOOZY_SCRIBE_NO_OPEN:-0}" != 1 ]; then
    open "$APP"
    echo "A setup window installs the app's components and downloads the speech models."
fi
