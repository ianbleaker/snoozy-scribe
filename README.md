# snoozy-scribe

A menu-bar app for local push-to-talk dictation on the Mac: hold a key, speak, release, and cleaned-up text is pasted into the frontmost app. Everything runs on-device: Whisper transcribes, a small local language model (`dictation.cleanup_model`) fixes punctuation, fillers, false starts and self-corrections ("send it to Bob, no, Alice" → "Send it to Alice."), and your vocabulary fixes spellings. It also transcribes recorded audio (Craig exports of Discord sessions, single audio files, or folders of them) into Markdown transcripts, offline too.

## Requirements

- A Mac with Apple Silicon, on macOS 15 or later.
- About 5 GB of free disk space: the first launch downloads the app's libraries and speech models (about 4 GB).
- ffmpeg, only to transcribe `.ogg` recordings (`brew install ffmpeg`). Other formats are decoded by macOS.

## Install

1. Download the latest `snoozy-scribe-<version>.dmg` from [Releases](https://github.com/ianbleaker/snoozy-scribe/releases/latest).
2. Open the DMG, and in the window that opens, drag **snoozy-scribe** onto the **Applications** folder next to it.
3. Open snoozy-scribe from Applications. macOS says it can't verify the app, because it's signed without a paid Apple developer account. Click **Done**:

   ![The "could not verify" prompt for the app](docs/images/open-anyway-app-1-prompt.png)

   Then open **System Settings → Privacy & Security**, scroll down to the message about snoozy-scribe, and click **Open Anyway**. Confirm with your password if asked:

   ![Open Anyway for the app in Privacy & Security](docs/images/open-anyway-app-2-settings.png)

   You only do this once: updates open without asking.
4. A setup window installs the app's components and downloads the speech models, with progress. Leave **Keep snoozy-scribe up to date automatically** on to get updates as they're released. When it finishes, the app restarts and a feather appears in the menu bar. It writes while a model is working.
5. Grant the two permissions when Settings opens on General's Permissions group (see [Permissions](#permissions)).

Or install from Terminal, which skips the Open Anyway step: it downloads the latest release into `/Applications` and opens it, then continue from step 4. Rerun it to reinstall; settings and models are kept.

```sh
curl -fsSL https://raw.githubusercontent.com/ianbleaker/snoozy-scribe/main/install.sh | sh
```

Updates arrive by themselves (or use **Check for Updates…** in the feather menu) and keep your permissions, settings and models.

### Where things live

Your settings and data live outside the repo, in `~/Library/Application Support/snoozy-scribe/`. The first run of the app or any of the scripts creates it, with a default `settings/config.yaml` and `settings/vocabulary/vocabulary.example.md`. It never overwrites a file that's already there.

```
settings/config.yaml           your config
settings/vocabulary/<name>.md  vocabularies
settings/prompts/<name>.md     optional prompt overrides (see Config)
data/models/                   model weights from older versions (still used until deleted)
data/input/                    drop folder for Craig exports
data/cache/partial/            per-track segment cache for audio file transcription
data/dictation-state.json      menu and Settings choices (vocabularies, hotkeys, model server, appearance)
server.json                    the model server's address, while it's on
```

Relative paths in the config resolve against that folder. Transcripts go to `~/Documents/snoozy-scribe/transcripts/` by default (config `output_dir`), so they're easy to find in Finder. Set the `SNOOZY_SCRIBE_HOME` environment variable to use a different folder, e.g. to try a fresh install.

## Permissions

snoozy-scribe needs two permissions (System Settings → Privacy & Security):

- **Microphone**, to record.
- **Accessibility**, for the global hotkeys, to paste (synthesized ⌘V) and to read the focused window title. Input Monitoring isn't needed.

With the model server open to the local network, macOS may also ask once to allow **Local Network** access, for its Bonjour advert.

The first transcription also asks once for access to your **Documents** folder, because the default `output_dir` is `~/Documents/snoozy-scribe/transcripts`. Allow it, or point `output_dir` somewhere else.

Settings opens on General, scrolled to its Permissions group, at launch whenever one is missing (it's also under **Settings…** → General → Permissions in the feather menu). Each row has a button that shows the macOS prompt, or opens the right Settings pane once you've been asked, and its status turns to a green ✓ "granted" once you have. If a grant only takes effect after a restart, a Relaunch button appears.

The grants are tied to the app's signature, so they survive updates and moving the app.

## Using it

The models (roughly 3–4 GB) load on first use and unload after 15 minutes with no dictation, so an idle app holds no model memory. Each has its own time in **Settings… › Dictation › Memory** (`dictation.idle_minutes` for Whisper, `dictation.cleanup_idle_minutes` for the cleanup model), including **Never**, which loads it at launch and keeps it. Whisper and the cleanup model each run in their own engine process, the same kind the model server uses, whether or not the model server is open to other apps. If cleanup can't run, the raw transcript is pasted and a notice says so (at most once every 10 minutes); if Whisper can't run after one retry, the dictation fails with a notice. Recording starts at once; the first dictation after a while waits a few seconds longer while they load. They also preload when the Mac wakes or the screen unlocks. The menu shows "Ready (models load on use)" while they're unloaded.

### Hotkeys

- **Hold right Option** (`dictation.hotkey`) to record; release to transcribe and paste. A hold counts only if it lasts 200 ms with no other key pressed, so ⌥←/⌥→ and Option-typed characters never trigger it.
- **ctrl+Option+D** (`dictation.toggle_hotkey`) starts a hands-free recording; press it again to stop. The hold key does nothing meanwhile.
- **Add selected text** can also get a hotkey (`dictation.add_selection_hotkey`).

Rebind any of them in **Settings… › Dictation › Hotkeys**: click **Change…**, then press the key or mouse button you want (Esc cancels, ⌫ clears Add selected text). The hold key can be any modifier, an F-key or mouse button 3 and up; the others take optional modifiers plus a key or button. Foot pedals and macro pads that send F13–F19 or extra mouse buttons work too; controllers that only show up as gamepads don't. Keys that type need a modifier, and left/right click can't be bound.

A glass pill near the bottom of the screen shows a glowing level meter while recording, then a soft pulsing glow while transcribing. It never takes focus, so the paste lands where you were typing. Confirmations ("Added X to my-vocabulary.md"), prompts and "Loading … model" notices show in a second pill, at the top right under the menu bar unless you pick another corner in Settings › General. If the focused field is a password field, the text is left on the clipboard instead.

### Menu

The feather menu holds the things you do while dictating; everything you set up lives in Settings.

- The first line shows the state ("Ready", "Recording…", …), plus "· Server on" while the model server runs.
- **Start Dictation** / **Stop Dictation**: the same as the toggle hotkey, which it shows as its shortcut.
- **Fix Last Dictation…**: enter `wrong -> right`. Adds `wrong` as a `Misheard as` variant of `right`, then copies the corrected last dictation to the clipboard.
- **Add Selection to Vocabulary**: copies the selection from the frontmost app and asks which vocabulary to add it to (`Term`, or `Term | misheard1, misheard2`).
- **Recent Dictations ▸**: the last few results (memory only; dictated text is never written to disk). Each has "Copy cleaned" and "Copy raw", and "(fallback used)" when the cleanup model's output was rejected and the raw text was pasted instead.
- **Transcribe Audio…** (⌘T while the menu is open) opens the Transcribe audio window: pick an audio input and press Start (closing the window keeps a run going; quitting the app stops it). The model, output folder and markers come from Settings › Transcription.
- **Chat…** (⌘K while the menu is open) opens a chat window for trying the model server's chat models: pick the chat role or another downloaded model, choose how much it reasons, and chat. It needs the model server on, keeps the conversation only while the app runs, and shows each reply's token counts and speed.
- **Settings…** (⌘,) opens the Settings window. Its sections:
  - **General**: Launch at login (adds the app to System Settings → General → Login Items → Open at Login; if macOS asks for approval there, turn it on), Theme, where toasts appear and the feather icon's colours for Light and Dark mode, which models show a "Loading … model" notice while they load, the model folder (**Choose…** moves future downloads; the app offers to relaunch) and every downloaded model with a Delete button, the old `data/models` folder while it exists, the settings folder, (release build) Check for Updates and Repair Installation, and last the Permissions (see Install).
  - **Dictation**: the **Hotkey dictation** switch and bindings (see Hotkeys above; **Reset to config defaults** drops the choices made here), which vocabularies apply, dictation's own speech model (from the same list as Model Server's speech-to-text models), cleanup on or off with its model, the app-and-window context and **Edit Prompt…** (your copy of the cleanup instructions, `settings/prompts/dictation-cleanup.md`, created from the built-in prompt the first time), the pill's colours with a live preview, when the speech and cleanup models unload (each on its own, or Never), and under **Advanced** the inline fillers and filler preambles, per language.
  - **Transcription**: a floating **Transcribe audio…** button that opens the Transcribe audio window; vocabularies, output and drop folders, timestamps and markers, collapsing group laughter, the Discord-name-to-speaker table, then the Whisper model and language and the transcript cleanup model. **Advanced** at the bottom holds the tuning: decoding thresholds, speech detection, mic bleed, filler/backchannel/hallucination lists, line and timestamp formats, cache pruning and the cleanup limits. These apply to the Transcribe audio window and to `transcribe.py`.
  - **Vocabulary**: create, rename and delete vocabularies and edit their terms (see Vocabulary below).
  - **Model Server**: Access (Closed to other apps, This Mac only, or This Mac and local network, which adds the HTTPS address, API key and certificate pin with **Export…**), the server's state, the loaded models (Scribe's own cleanup model too, even while closed) and **Unload models**, the model behind each role (with Download, progress and Cancel, and **Other repo id…** for any Hugging Face model), when idle models unload, and the memory check with **Allow loading anyway**. **Advanced** sets the ports and allowed browser origins (applied when the server next starts). See [docs/model-server.md](docs/model-server.md).

Outside the menu, right-click selected text in any app and choose **Services › Should Be…**: the selection is what Whisper heard, you type what it should be and pick a vocabulary, and it is saved as a `Misheard as` variant of that term. If it isn't listed, turn it on in System Settings › Keyboard › Keyboard Shortcuts › Services › Text.

## Config

Settings saves what you change in `data/dictation-state.json`, layered over `settings/config.yaml`; config.yaml is never rewritten, and every reader (the app, `transcribe.py`, `clean_transcript.py`) sees the combined result. **Reset to default** next to a choice falls back to config.yaml. Settings covers every option, rarely used ones under **Advanced** at the bottom of their section (**Reset to defaults** there clears just those), so config.yaml never needs editing; it stays as optional hand-edited defaults.

Dictation's keys sit under `dictation:` in `settings/config.yaml` (under Application Support) and are optional. The seeded config lists each with its default (the original is `snoozy_scribe/defaults/config.example.yaml`): `hotkey`, `toggle_hotkey`, `add_selection_hotkey`, `hotkey_dictation`, `whisper_model` (dictation's own speech model, from Model Server's speech-to-text list; unset uses that list's default, not the top-level one), `idle_minutes`, `cleanup_idle_minutes`, `cleanup`, `cleanup_model`, `inline_fillers`, `filler_preambles`, `app_context`, `overlay` and `history_size`. Dictation also uses the top-level `whisper_model`, `language`, `model_cache_dir` and `hallucination_phrases`. Every model downloads into the shared Hugging Face cache (`~/.cache/huggingface/hub` unless `model_cache_dir` says otherwise).

The cleanup models' prompts are built in, in `snoozy_scribe/defaults/prompts/`. To change one, put a copy at `settings/prompts/<name>.md` under Application Support (**Settings › Dictation › Edit Prompt…** does this for dictation): a copy there always wins, so later changes to the built-in prompt don't reach you until you delete it. The log names the prompt file in use. The transcript cleanup pass (`clean_transcript.py`) reads its own optional `transcript_cleanup:` section; see [docs/audio-file-transcription.md](docs/audio-file-transcription.md#llm-cleanup).

## Vocabulary

Vocabulary files in `settings/vocabulary/` (under Application Support) hold terms Whisper gets wrong, such as names and places. Edit them in **Settings… › Vocabulary**. Each file is one vocabulary; dictation applies the ones ticked in Settings › Dictation, audio file transcription the ones ticked in Settings › Transcription. Format, merging and capture: [docs/vocabulary.md](docs/vocabulary.md).

## Transcribing audio

`transcribe.py` (or the app, from **Transcribe Audio…**) turns a Craig export of a Discord session, an audio file, or a folder of audio files into a Markdown transcript, with speakers merged by time. Setup and usage: [docs/audio-file-transcription.md](docs/audio-file-transcription.md).

## Model server for other apps

Scribe can serve local models to other apps over an OpenAI-compatible API on `127.0.0.1`, turned on in **Settings… › Model Server** (optionally for other devices on the local network, with an API key). Turning it on, roles, endpoints and errors: [docs/model-server.md](docs/model-server.md).

## Troubleshooting

- **Logs**: `~/Library/Logs/snoozy-scribe.log` (the dev build: `~/Library/Logs/snoozy-scribe Dev.log`).
- **The app won't start, or something seems broken after an update**: choose **Repair Installation…** in the feather menu. It reinstalls the app's components and restarts; your settings, vocabularies and models are kept.
- **Setup can't download**: it needs a connection the first time, and again when an update changes the components. Check your network and click Retry.

## Development

To run from a clone instead of the download, you also need [Homebrew](https://brew.sh), its Python 3.14 (`brew install python@3.14`) and Xcode's command-line tools (`xcode-select --install`). Full Xcode is optional: with it, the dev app gets the lilac accent and pill colours (see [docs/development.md](docs/development.md#the-app-bundle)); without it, it uses the system accent:

```sh
git clone https://github.com/ianbleaker/snoozy-scribe.git
cd snoozy-scribe
./setup.sh
```

`setup.sh` builds `.venv` and builds and installs the dev app to `~/Applications/snoozy-scribe Dev.app`. It has its own bundle ID, so it keeps its permission grants separate from a downloaded release, and both share the settings folder. The first run also creates a self-signed code-signing certificate in your login keychain, so macOS asks for your password once; the app is signed with it so the grants survive rebuilds (without it the app is signed ad-hoc, and every rebuild needs the grants again). Rerun `./setup.sh` any time (after `git pull`, say); it only rebuilds the app when it has to. Pass `--rebuild-app` to force a rebuild.

- **The dev app won't start after a Homebrew Python upgrade, or after moving the repo**: rerun `./setup.sh`. It recreates `.venv` and rebuilds the app.
- **Old dev copy in `/Applications`**: earlier dev installs had you drag the app there, and that copy goes stale. Delete it and use `~/Applications/snoozy-scribe Dev.app`; if you turned **Launch at login** on from the old copy, toggle it off and on from the new one. `setup.sh` warns when it finds one.

Lock regeneration, manual setup, the app launcher and testing without the app: [docs/development.md](docs/development.md). Building and publishing releases: [docs/releasing.md](docs/releasing.md).
