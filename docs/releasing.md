# Releasing

The downloadable app is built, signed and published by GitHub Actions (`.github/workflows/release.yml`) when a `v*` tag is pushed. It's a self-signed build: no Apple Developer ID and no notarization, so users click *Open Anyway* once when installing, for the app. The DMG is left unsigned on purpose: a quarantined DMG signed with the untrusted certificate needs its own *Open Anyway*, while an unsigned one mounts without asking. Updates reach installed copies through Sparkle.

## Two keys you must never lose

Both live in your login keychain and in your password manager. Neither can be recreated.

- **The `snoozy-scribe Release` certificate** signs the app. macOS keys every user's Microphone and Accessibility grants to it. A new certificate means every user has to grant permissions again, so never replace it, never regenerate it, and never sign a release with anything else.
- **The Sparkle EdDSA private key** signs each update. Installed copies only accept updates signed with it. Lose it and every installed copy is stranded: they reject all future updates, and users have to download the app again by hand. Sparkle's key rotation needs an Apple-issued signature, which this app doesn't have.

Also never change `RELEASE_BUNDLE_ID` in `snoozy_scribe/identity.py`. The grants are keyed to it too.

## One-time setup

1. Run `packaging/make-release-keys.sh` on your Mac (never in CI). It creates the certificate in your login keychain (untrusted, deliberately), exports it as a password-protected `.p12`, creates the Sparkle key pair, and writes the public key to `packaging/sparkle-public-key.txt`. It refuses to run if the certificate already exists.
2. Back up, one password manager entry each: the `.p12` file, its password, and the contents of `sparkle-private-key.txt`.
3. Add the GitHub Actions secrets:

   ```sh
   base64 -i ~/snoozy-scribe-release-keys/snoozy-scribe-release.p12 | gh secret set RELEASE_CERT_P12_BASE64
   gh secret set RELEASE_CERT_PASSWORD      # paste the .p12 password
   gh secret set SPARKLE_PRIVATE_KEY < ~/snoozy-scribe-release-keys/sparkle-private-key.txt
   ```

   If you've already deleted that folder, use the copies from your password manager.
4. Commit `packaging/sparkle-public-key.txt`, then delete `~/snoozy-scribe-release-keys`.

## Cutting a release

Tag the commit and push the tag:

```sh
git tag v0.1.0-beta.1
git push origin v0.1.0-beta.1
```

The workflow builds the app (`packaging/build-release-app.sh`), the Sparkle update zip and `appcast.xml` (`packaging/make-update.sh`), and the DMG (`packaging/make-dmg.sh`), then creates a GitHub Release with all three attached and notes generated from the commits. `install.sh` (the README's `curl | sh` route) finds the app by its `snoozy-scribe-<version>.zip` asset name, so renaming that asset breaks it.

- **Version and build number.** The tag sets the version (`v1.2.3` is `1.2.3`). The build number is the commit count (`git rev-list --count HEAD`). Sparkle compares build numbers, so a new release must be tagged on a later commit.
- **Pre-releases.** A tag with a `-` (`v0.1.0-beta.1`) becomes a GitHub pre-release. GitHub's "latest release" skips pre-releases, so pre-release builds read their feed from the standing `prerelease-feed` release instead, which the workflow refreshes with each pre-release's `appcast.xml`. Pre-release installs therefore only see pre-releases.
- **Full releases.** A tag without a `-` becomes the latest release. Installed full-release copies read `https://github.com/ianbleaker/snoozy-scribe/releases/latest/download/appcast.xml`, so publishing one updates everyone on a full release.

## Building locally

The same scripts run on your Mac, signed with the certificate in your login keychain:

```sh
packaging/build-release-app.sh 0.0.3       # dist/snoozy-scribe.app (commit first: it builds from HEAD)
packaging/make-update.sh                   # dist/snoozy-scribe-0.0.3.zip and dist/appcast.xml
packaging/make-dmg.sh                      # dist/snoozy-scribe-0.0.3.dmg
```

To test an update without GitHub, build with `FEED_URL=http://localhost:8000/appcast.xml`, run `make-update.sh` with `DOWNLOAD_URL_BASE=http://localhost:8000`, and serve `dist/` with `python3 -m http.server 8000`. Keep test copies out of iCloud-synced folders (Desktop, Documents): Sparkle can't swap the app there.
