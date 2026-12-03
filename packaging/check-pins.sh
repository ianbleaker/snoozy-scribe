#!/bin/sh
# Fail when a pin repeated outside packaging/versions.env drifts from it.
# install.sh runs piped from curl and can't source versions.env, so it keeps
# literal MIN_MACOS (major only) and REPO; ci.yml names the Python version.
# Run by the verify gate (.snoozy-dev.json); POSIX sh, since CI runs it on Linux.
set -eu

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
. "$REPO_DIR/packaging/versions.env"

status=0
mismatch() {
    echo "check-pins: $1" >&2
    status=1
}

install_min=$(sed -n 's/^MIN_MACOS=//p' "$REPO_DIR/install.sh")
[ "$install_min" = "${MIN_MACOS%%.*}" ] ||
    mismatch "install.sh MIN_MACOS=$install_min, versions.env MIN_MACOS=$MIN_MACOS (expected ${MIN_MACOS%%.*})"

install_repo=$(sed -n 's/^REPO=//p' "$REPO_DIR/install.sh")
[ "$install_repo" = "$REPO" ] ||
    mismatch "install.sh REPO=$install_repo, versions.env REPO=$REPO"

ci_python=$(sed -n 's/^ *python-version: *"\{0,1\}\([^"]*\)"\{0,1\} *$/\1/p' "$REPO_DIR/.github/workflows/ci.yml")
[ "$ci_python" = "$PYTHON_MINOR" ] ||
    mismatch "ci.yml python-version: $ci_python, versions.env PYTHON_MINOR=$PYTHON_MINOR"

exit "$status"
