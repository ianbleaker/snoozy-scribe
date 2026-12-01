# Sourced, not run. Shared by setup.sh (the dev certificate),
# packaging/make-release-keys.sh (the release certificate), and the release
# build scripts that sign with it.

# make_codesign_identity <common name> <dir> <p12 password>
# Writes a self-signed code-signing certificate and its key to <dir>/cert.pem
# and <dir>/identity.p12 (protected by <p12 password>). Uses Apple's
# /usr/bin/openssl (LibreSSL): Homebrew's OpenSSL 3 writes .p12 files that
# `security import` can't read.
make_codesign_identity() {
    /usr/bin/openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
        -subj "/CN=$1" -keyout "$2/key.pem" -out "$2/cert.pem" \
        -addext "basicConstraints=critical,CA:false" \
        -addext "keyUsage=critical,digitalSignature" \
        -addext "extendedKeyUsage=critical,codeSigning" >/dev/null 2>&1 || return 1
    /usr/bin/openssl pkcs12 -export -inkey "$2/key.pem" -in "$2/cert.pem" \
        -out "$2/identity.p12" -passout "pass:$3" || return 1
    rm -f "$2/key.pem"
}

# signing_identity_hash <common name>
# Prints the SHA-1 of the one code-signing identity with that name, or fails
# with a message when there's none or several. Looked up without -v, which
# would hide the release certificate: it's never trusted anywhere.
signing_identity_hash() {
    hashes=$(security find-identity -p codesigning 2>/dev/null \
        | grep -F "\"$1\"" | awk '{print $2}' | sort -u)
    case "$(printf '%s\n' "$hashes" | grep -c .)" in
        0) echo "error: no \"$1\" code-signing identity in your keychains." >&2; return 1 ;;
        1) printf '%s\n' "$hashes" ;;
        *) echo "error: several \"$1\" identities; remove the extras:" >&2
           printf '%s\n' "$hashes" >&2; return 1 ;;
    esac
}
