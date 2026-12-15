# Development

## Running from a clone

To run from a clone instead of the download, you also need [Homebrew](https://brew.sh), its Python 3.14 (`brew install python@3.14`) and Xcode's command-line tools (`xcode-select --install`). Full Xcode is optional: with it, the dev app gets the lilac accent and pill colours (see [The app bundle](#the-app-bundle)); without it, it uses the system accent:

```sh
git clone https://github.com/ianbleaker/snoozy-scribe.git
cd snoozy-scribe
./setup.sh
```

`setup.sh` builds `.venv` and builds and installs the dev app to `~/Applications/snoozy-scribe Dev.app`. It has its own bundle ID, so it keeps its permission grants separate from a downloaded release, and both share the settings folder. The first run also creates a self-signed code-signing certificate in your login keychain, so macOS asks for your password once; the app is signed with it so the grants survive rebuilds (without it the app is signed ad-hoc, and every rebuild needs the grants again). Rerun `./setup.sh` any time (after `git pull`, say); it only rebuilds the app when it has to. Pass `--rebuild-app` to force a rebuild.

- **The dev app won't start after a Homebrew Python upgrade, or after moving the repo**: rerun `./setup.sh`. It recreates `.venv` and rebuilds the app.
- **Old dev copy in `/Applications`**: earlier dev installs had you drag the app there, and that copy goes stale. Delete it and use `~/Applications/snoozy-scribe Dev.app`; if you turned **Launch at login** on from the old copy, toggle it off and on from the new one. `setup.sh` warns when it finds one.

Building and publishing releases: [releasing.md](releasing.md).

## Repo layout

```
transcribe.py  dictate.py                       entry points
snoozy_scribe/cocoa_ui.py                        AppKit helpers (stdlib + PyObjC only): glass, form groups, popups, disclosures
snoozy_scribe/settings_window.py                 the Settings window shell; sections in snoozy_scribe/settings_sections/
snoozy_scribe/transcribe_window.py               the Transcribe audio window (menu and Settings › Transcription)
snoozy_scribe/defaults/Assets.xcassets           app icon, accent and pill colours, compiled into the app by make-app.sh
setup.sh       make-app.sh                       install, app bundle build
snoozy_scribe/    internal Python
snoozy_scribe/defaults/  config.example.yaml, vocabulary.example.md, prompts/   built-in defaults
```

### Transcription modules

`transcribe.py` holds the CLI (argparse, settings resolution) and the run orchestration: input sources, the VAD and Whisper loops, cancel and progress events. The pipeline stages live in `snoozy_scribe/transcription/`:

```
common.py         TranscriptionError, TranscriptionCancelled, Segment, the flagging thresholds, text normalizing
settings.py       RunSettings, DecodeParams (Whisper decode options), --shared-mic parsing
craig.py          Craig zip, info.txt manifest, track matching
partials.py       partial output cache (per-track checkpoints, _meta.json)
vad.py            Silero speech regions and the loudness envelope
whisper_track.py  per-region Whisper decoding; the only module that imports mlx, mlx_whisper or tqdm
repetition.py     repetition-hallucination collapse
bleed.py          co-located mic bleed dedup
merge.py          merge_tracks: flagging, filler/crosstalk/laughter pruning, same-speaker merge
writer.py         the transcript .md and its .errors.md / .pruned.md companions
```

`snoozy_scribe/transcript_format.py` holds the transcript markers and file suffixes shared with the cleanup pass (`transcript_cleanup.py`, `clean_transcript.py`). Every module except `whisper_track.py` stays free of mlx, so tests import them without loading Whisper. Library code raises `TranscriptionError` rather than exiting; only `transcribe.py`'s `main()` and `__main__` block exit. Nothing under `snoozy_scribe/` imports `transcribe`, which runs as `__main__`.

Settings and data aren't in the repo: they live in `~/Library/Application Support/snoozy-scribe/` (layout in [Where things live](install.md#where-things-live)), and relative config paths resolve against it. `snoozy_scribe/paths.py` defines the locations, and `paths.ensure_user_dirs()`, which every entry point calls, creates the folder and copies the default config and example vocabulary into it when they're missing.

To test a fresh install without touching your own settings, point `SNOOZY_SCRIBE_HOME` at an empty folder: `SNOOZY_SCRIBE_HOME=/tmp/scribe-home .venv/bin/python transcribe.py …`.

## Manual setup

`./setup.sh` is the supported install. If it can't run, these are the steps it takes, in order, from the repo root:

1. Check for Apple Silicon, Homebrew and the Xcode command-line tools.
2. Create `.venv` with Homebrew's `python3.14` (`brew install python@3.14`; the lock's wheels are built for 3.14, and Apple's `/usr/bin/python3` lacks the `python3-config --embed` that `make-app.sh` needs), or recreate it if it no longer starts, isn't on 3.14, or was created at another path (its scripts, `pip` included, hold the venv's absolute path): `"$(brew --prefix)/bin/python3.14" -m venv .venv`
3. `.venv/bin/pip install --require-hashes --no-deps -r requirements.lock`, then the same for `requirements-dev.txt` (pytest, for [Tests](#tests); never shipped).
4. Note if `ffmpeg` is missing (`brew install ffmpeg`; only `.ogg` transcription and `dictate.py --once` need it, since AVFoundation decodes every other format).
5. Create the `snoozy-scribe Code Signing` certificate in the login keychain if `security find-identity -v -p codesigning` doesn't list it (see [Code signing](#code-signing)). If that fails, warn and carry on; the app is then signed ad-hoc.
6. If `~/Applications/snoozy-scribe Dev.app` is missing, `make-app.sh` is newer than its `Info.plist` (a pull changed the bundle), the venv was recreated, `--rebuild-app` was passed, or the installed copy is ad-hoc signed while the certificate exists: refuse while the app is running, run `./make-app.sh`, and copy the bundle with `ditto "snoozy-scribe Dev.app" ~/Applications/"snoozy-scribe Dev.app"`. An old `~/Applications/snoozy-scribe.app` with the dev bundle ID (the name before the dev/release split) is removed after the copy; its designated requirement counts as the old one, so the grants carry over. If Launch at login was on, toggle it off and on once: the login item records the bundle's path. If the designated requirement changed (`codesign -d -r-`), or the build is ad-hoc, clear the old grants with `tccutil reset <service> local.snoozy-scribe.gui` for Microphone, ListenEvent, Accessibility and PostEvent.
7. Warn about a stale copy in `/Applications`.

There's no config step: the first run creates the config in Application Support.

The app's name, bundle ID, Application Support folder name, log path and certificate name all come from `snoozy_scribe/identity.py`; `make-app.sh` and `setup.sh` read them with `.venv/bin/python -m snoozy_scribe.identity --shell`. There are two builds: the dev build from this repo ("snoozy-scribe Dev", bundle ID `local.snoozy-scribe.gui`, the `snoozy-scribe Code Signing` certificate) and the downloadable release ("snoozy-scribe", `io.github.ianbleaker.snoozy-scribe`, the `snoozy-scribe Release` certificate; `--shell --release` prints its values). Separate bundle IDs keep separate permission grants. Both share the Application Support folder. At runtime the code knows it's the release build from the enclosing bundle's `Info.plist`.

`--no-deps` matters: mlx-whisper declares torch but doesn't need it for transcription, and a normal install would pull in ~700MB of torch.

Upgrading an existing install from before torch was dropped: delete `.venv` and rerun the steps above to reclaim about 700MB.

## The app bundle

The app bundle's executable is a small compiled launcher that runs `dictate.py` on this repo's `.venv`, with the repo path baked in. It needs Xcode's command-line tools (`xcode-select --install`) for clang. Output goes to `~/Library/Logs/snoozy-scribe Dev.log`.

`make-app.sh` also compiles `snoozy_scribe/defaults/Assets.xcassets` (the Lilac feather `AppIcon`, named by `CFBundleIconFile`/`CFBundleIconName` and rendered by `scripts/render_app_icon.py`; the lilac `AccentColor`, named by `NSAccentColorName` in Info.plist, and the `Pill<Colour>` sets the dictation pill uses) into `Contents/Resources/Assets.car` with `xcrun actool`. actool comes with Xcode, not the command-line tools: with Xcode installed, point the tools at it once (`sudo xcode-select -s /Applications/Xcode.app` and `sudo xcodebuild -license accept`). Without it the build warns and skips the catalog; the app then has no bundle icon and uses the system accent and system colours. macOS applies the app's accent only while the user's accent is Multicolor.

Both builders' Info.plist also declares an `NSServices` entry (right-click › Services › Should Be…, handled in `snoozy_scribe/dictation/services.py`; its `NSPortName` is the app name) and the `_snoozy-scribe._tcp` Bonjour service with `NSLocalNetworkUsageDescription`. macOS reads Services from the installed app: after `./setup.sh`, run `/System/Library/CoreServices/pbs -update` if Should Be… doesn't appear, and check it's enabled in System Settings › Keyboard › Keyboard Shortcuts › Services › Text.

**Rerun `./setup.sh --rebuild-app` after moving the repo or upgrading Homebrew's Python.** With the certificate, the permission grants survive the rebuild.

This is the dev build. The downloadable release build (its own bundle ID, certificate, bundled Python and Sparkle updates) is built by `packaging/` and published by CI: see [releasing.md](releasing.md).

### Code signing

`make-app.sh` signs with the `snoozy-scribe Code Signing` certificate when `security find-identity -v -p codesigning` lists it, and ad-hoc otherwise. macOS keys the permission grants to the signature's designated requirement. For a certificate signature that names the certificate, so grants survive rebuilds. For an ad-hoc one it's the build's code hash, so every rebuild loses them. Switching an install from ad-hoc to the certificate means granting once more.

`setup.sh` creates the certificate once: an RSA key and self-signed cert with the codeSigning extended key usage from Apple's `/usr/bin/openssl` (Homebrew's OpenSSL 3 writes `.p12` files `security import` can't read), imported with `security import -T /usr/bin/codesign`, then trusted with `security add-trusted-cert -r trustRoot -p codeSign`, which asks for your password. It never regenerates an existing certificate, since a new one would lose the grants again.

If scripting it fails, create it by hand: Keychain Access → Certificate Assistant → Create a Certificate…, name `snoozy-scribe Code Signing`, Identity Type *Self-Signed Root*, Certificate Type *Code Signing*. Then open the certificate, set Trust → Code Signing to *Always Trust*, and rerun `./setup.sh`. Check it with `security find-identity -v -p codesigning`.

## Dependencies and the lock

`requirements.lock` pins the exact tested set. `requirements.txt` lists the direct dependencies with version ranges. If you change it, regenerate the lock in a throwaway venv, removing torch and the packages only it pulls in. Passing the current lock's pins as a constraint (`-c`; just the `name==version` lines, since hashes in a constraints file switch pip into require-hashes mode) keeps already-pinned packages at their tested versions and only adds what's new:

```sh
python3.14 -m venv /tmp/lockvenv
grep -o '^[^ #][^ ]*==[^ ]*' requirements.lock > /tmp/lockvenv/pins.txt
/tmp/lockvenv/bin/pip install -r requirements.txt -c /tmp/lockvenv/pins.txt
/tmp/lockvenv/bin/pip uninstall -y torch sympy mpmath networkx setuptools numba llvmlite
/tmp/lockvenv/bin/pip freeze > requirements.lock
/tmp/lockvenv/bin/pip install uv
MACOSX_DEPLOYMENT_TARGET=15.0 /tmp/lockvenv/bin/uv pip compile requirements.lock --no-deps --generate-hashes \
    --python-version 3.14 --python-platform aarch64-apple-darwin -o requirements.lock
```

The last step adds sha256 hashes to every pin without changing a version, so installs are reproducible: `setup.sh` installs with `--require-hashes`, and the packaged app's first launch syncs the same lock with `uv`. `MACOSX_DEPLOYMENT_TARGET=15.0` matches the app's minimum macOS; without it uv targets macOS 13 and fails. The lock holds the hashes of every wheel for each pin, so each Mac still installs the wheel built for its own macOS version.

numba and llvmlite come out too: mlx-whisper only uses them for word timestamps, which we never request, and `snoozy_scribe/whisper_stubs.py` stands in for them at import. Requesting `word_timestamps=True` would raise. scipy, which mlx-whisper also wants only for word timestamps, stays in the lock: mlx-audio (the model server's speech models) needs it, and the stub only applies when it is missing.

When a resolve fails because a pin in the constraints file conflicts with a new requirement (adding `mlx-vlm` and `mlx-audio` moved mlx, transformers, certifi, filelock and typer, among others), drop that package's line from `pins.txt` and rerun the install, rather than pinning around it in `requirements.txt`. Before hashing, check that every new pin has a cp314, abi3 or pure-Python wheel for macOS 15 arm64: add `--only-binary :all: --no-binary rumps` to the `uv pip compile` step once and see what it rejects. rumps is the known exception (an sdist that builds without a compiler).

The model server's dependencies (`mlx-vlm`, `mlx-audio[tts]`, with fastapi, uvicorn, httpx, opencv, scipy and datasets) took `.venv` from 488MB to 1.1GB.

Jinja2 and MarkupSafe stay in the lock: transformers (pulled in by mlx-vlm) needs jinja2 to render chat templates, the cleanup model's included. mlx-lm left the lock with #196 (cleanup runs on an mlx-vlm engine), taking protobuf with it. psutil is in it for mlx-vlm's prefix cache, which otherwise spawns `vm_stat` to read free RAM on every request (#200).

Then rebuild `.venv` from the lock: `rm -rf .venv && python3.14 -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements.lock`. `pip check` will report that mlx-whisper requires torch and numba, which are not installed — that's expected.

### Version pins

`packaging/versions.env` holds the project pins the shell scripts share: `MIN_MACOS` (the app's floor), `PYTHON_MINOR` (the Python the lock's wheels are built for) and `REPO` (the GitHub slug the release feed points at), beside the packaging inputs. `setup.sh`, `packaging/build-release-app.sh` and `packaging/make-update.sh` source it. `install.sh` runs piped from curl and can't, so it repeats `MIN_MACOS` (major only) and `REPO`, and `.github/workflows/ci.yml` names the Python version. `packaging/check-pins.sh`, the first step of the verify gate, fails when any of those drift from `versions.env`. To move to a new Python, update `PYTHON_MINOR`, `ci.yml` and the lock together.

## Tests

A narrow pytest suite in `tests/` covers deterministic logic only: the model server's browser, Host and model-path rules and its OpenAPI schema, the local CA, config defaults (checked against `config.example.yaml`) and loading, the dictation model rule, server settings precedence, Settings' one-entry-per-line list parsing, the small process/disk and listener helpers, and transcription post-processing (repetition collapse, bleed dedup, merge, the transcript writer, the partial cache, Craig manifests, `--shared-mic` and vocabulary parsing). Run it with `.venv/bin/python -m pytest -q`. The verify gate (pre-commit hook) runs it too when `.venv` exists; CI runs only the pin check and the syntax check, since its Linux runner can't install the macOS lock. Tests import the app with `SNOOZY_SCRIBE_HOME` pointed at a temporary folder (`tests/conftest.py`), so they never touch your settings. UI, MLX and audio are still checked by hand: transcribe a real Craig export and dictate in the app.

`docs/model-server-openapi.json` is generated from the gateway's routes and the models in `snoozy_scribe/server/schemas.py`. After changing a documented route, its models, or the FastAPI or pydantic pins, regenerate it from the locked venv with `.venv/bin/python -m snoozy_scribe.server.openapi > docs/model-server-openapi.json` and commit it; `tests/test_openapi.py` fails until you do.

## Running the model server without the app

`.venv/bin/python -m snoozy_scribe.server` runs the model server gateway in the foreground, whatever `server.enabled` says, and writes `server.json`; Ctrl-C stops the engine and removes the file. `scripts/server_smoke.py` (dev only, not shipped) starts just the engine child, prints its URL and waits for the idle unload: run it with `SNOOZY_SERVER_IDLE_MINUTES=1` (the variable overrides `server.idle_minutes` everywhere) and check `pgrep -f mlx_vlm.server` is empty after about 70 s. The engine runs as `python -m snoozy_scribe.server.engine_child <app pid> mlx_vlm.server …`, a wrapper that exits once the app is no longer its parent, so a crashed app can't leave its models in memory. Its output goes to `~/Library/Logs/<app name> engine.log`. Client-facing behavior: [model-server.md](model-server.md).

## Testing dictation without the app

Test the pipeline without the app: `.venv/bin/python dictate.py --once clip.wav` prints the `RAW:` and `CLEAN:` text. It runs Whisper and the cleanup model in engine processes on a private pool, stopped on exit, and decodes like the app (AVFoundation; ffmpeg only for `.ogg`). `--print-context` prints the frontmost app and window after 3 s.

## README hero image

`docs/images/hero.webp` (animated) and `hero.png` (the still, shown when reduced motion is on) come from the page in `scripts/readme_hero/` (`hero.html` for the layout, `anim.js` for the timeline). `.venv/bin/python scripts/render_readme_hero.py` renders both with headless Google Chrome and `img2webp` (`brew install webp`), using the Lilac feather from `snoozy_scribe/icons/feather/app.svg`. Open `hero.html` in Chrome with `?t=<seconds>` to check one frame while editing (the `{{QUILL}}` placeholder only fills in when the script renders).
