# Install

## Requirements

- A Mac with Apple Silicon, on macOS 15 or later.
- About 5 GB of free disk space: the first launch downloads the app's libraries and speech models (about 4 GB).
- ffmpeg, only to transcribe `.ogg` recordings (`brew install ffmpeg`). Other formats are decoded by macOS.

## Install the app

1. Download the latest `snoozy-scribe-<version>.dmg` from [Releases](https://github.com/ianbleaker/snoozy-scribe/releases/latest).
2. Open the DMG, and in the window that opens, drag **snoozy-scribe** onto the **Applications** folder next to it.
3. Open snoozy-scribe from Applications. macOS says it can't verify the app, because it's signed without a paid Apple developer account. Click **Done**:

   ![The "could not verify" prompt for the app](images/open-anyway-app-1-prompt.png)

   Then open **System Settings → Privacy & Security**, scroll down to the message about snoozy-scribe, and click **Open Anyway**. Confirm with your password if asked:

   ![Open Anyway for the app in Privacy & Security](images/open-anyway-app-2-settings.png)

   You only do this once: updates open without asking.
4. A setup window installs the app's components and downloads the speech models, with progress. Leave **Keep snoozy-scribe up to date automatically** on to get updates as they're released. When it finishes, the app restarts and a feather appears in the menu bar. It writes while a model is working.
5. Grant the two permissions when Settings opens on General's Permissions group (see [Permissions](#permissions)).

### From Terminal

Or install from Terminal, which skips the Open Anyway step: it downloads the latest release into `/Applications` and opens it, then continue from step 4. Rerun it to reinstall; settings and models are kept.

```sh
curl -fsSL https://raw.githubusercontent.com/ianbleaker/snoozy-scribe/main/install.sh | sh
```

### Updates

Updates arrive by themselves (or use **Check for Updates…** in the feather menu) and keep your permissions, settings and models.

## Permissions

snoozy-scribe needs two permissions (System Settings → Privacy & Security):

- **Microphone**, to record.
- **Accessibility**, for the global hotkeys, to paste (synthesized ⌘V) and to read the focused window title. Input Monitoring isn't needed.

With the model server open to the local network, macOS may also ask once to allow **Local Network** access, for its Bonjour advert.

The first transcription also asks once for access to your **Documents** folder, because the default `output_dir` is `~/Documents/snoozy-scribe/transcripts`. Allow it, or point `output_dir` somewhere else.

Settings opens on General, scrolled to its Permissions group, at launch whenever one is missing (it's also under **Settings…** → General → Permissions in the feather menu). Each row has a button that shows the macOS prompt, or opens the right Settings pane once you've been asked, and its status turns to a green ✓ "granted" once you have. If a grant only takes effect after a restart, a Relaunch button appears.

The grants are tied to the app's signature, so they survive updates and moving the app.

## Where things live

Your settings and data live outside the repo, in `~/Library/Application Support/snoozy-scribe/`. The first run of the app or any of the scripts creates it, with `settings/vocabulary/vocabulary.example.md` (never overwritten). `settings/config.yaml` is created on your first change in Settings, and holds only what you've changed (see [Config](settings.md#config)).

```
settings/config.yaml           the settings you've changed (created on the first change)
settings/vocabulary/<name>.md  vocabularies
settings/prompts/<name>.md     optional prompt overrides (see settings.md, Config)
data/models/                   model weights from older versions (still used until deleted in Settings › Models)
data/input/                    drop folder for Craig exports
data/cache/partial/            per-track segment cache for audio file transcription
data/dictation-state.json      app records: ticked vocabularies, model library, appearance, Chat window, the model server's API key
server.json                    the model server's address, while it's on
```

Relative paths in the config resolve against that folder. Transcripts go to `~/Documents/snoozy-scribe/transcripts/` by default (config `output_dir`), so they're easy to find in Finder. Models download into the shared Hugging Face cache (`~/.cache/huggingface/hub` by default); **Settings… › Models** shows what's in it and sets the folder. Set the `SNOOZY_SCRIBE_HOME` environment variable to use a different folder, e.g. to try a fresh install.

## Troubleshooting

- **Logs**: `~/Library/Logs/snoozy-scribe.log` (the dev build: `~/Library/Logs/snoozy-scribe Dev.log`).
- **The app won't start, or something seems broken after an update**: choose **Repair Installation…** in the feather menu. It reinstalls the app's components and restarts; your settings, vocabularies and models are kept.
- **Setup can't download**: it needs a connection the first time, and again when an update changes the components. Check your network and click Retry.
