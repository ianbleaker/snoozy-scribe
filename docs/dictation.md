# Dictation

Hold a key, speak, release: snoozy-scribe transcribes what you said, tidies it up and pastes it into the frontmost app.

## Models and memory

Dictation uses two models, both picked in **Settings… › Dictation**: a speech model (any speech model in **Settings… › Models**, Whisper or not) and a cleanup model (any text model; the default is marked, and a bigger one is slower). The default cleanup model is `mlx-community/gemma-4-e4b-it-4bit` on Macs with 16 GB of memory or more, and `mlx-community/Qwen3-4B-Instruct-2507-4bit` below that; it's the same model as transcript cleanup, so only one is downloaded. gemma-4-e4b applies self-corrections and vocabulary terms well. Qwen3-4B is about 120 ms faster per dictation, but it removes fewer fillers and applied fewer vocabulary terms in testing; either can be picked. The picker's **Recommended for this Mac** section lists both where they fit. Each picker lists only models of its kind, and **Add Speech model…** or **Add Text model…** checks a Hugging Face repo id first, refusing one of another kind. A model set in config.yaml that turns out to be the wrong kind falls back to the default, with a notice.

The models (roughly 7 GB) load on first use and unload when idle, so an idle app holds no model memory. When each unloads is set per model in **Settings… › Models** (**Unload** on its row): the default time, a few durations, **Never** (kept once loaded), or **Keep loaded**, which loads it at launch and keeps it. A model dictation shares with another use, such as Transcription's Whisper, has one setting for both. Whisper and the cleanup model each run in their own engine process, the same kind the model server uses, whether or not the model server is open to other apps. If cleanup can't run, the raw transcript is pasted and a notice says so (at most once every 10 minutes); if Whisper can't run after one retry, the dictation fails with a notice. Recording starts at once; the first dictation after a while waits a few seconds longer while they load. They also preload when the Mac wakes or the screen unlocks. The menu shows "Ready (models load on use)" while they're unloaded.

## Hotkeys

- **Hold right Option** (`dictation.hotkey`) to record; release to transcribe and paste. A hold counts only if it lasts 200 ms with no other key pressed, so ⌥←/⌥→ and Option-typed characters never trigger it.
- **ctrl+Option+D** (`dictation.toggle_hotkey`) starts a hands-free recording; press it again to stop. The hold key does nothing meanwhile.
- **Add selected text** can also get a hotkey (`dictation.add_selection_hotkey`).

Rebind any of them in **Settings… › Dictation › Hotkeys**: click **Change…**, then press the key or mouse button you want (Esc cancels, ⌫ clears Add selected text). The hold key can be any modifier, an F-key or mouse button 3 and up; the others take optional modifiers plus a key or button. Foot pedals and macro pads that send F13–F19 or extra mouse buttons work too; controllers that only show up as gamepads don't. Keys that type need a modifier, and left/right click can't be bound. Your bindings are saved as these `dictation.*` keys in `settings/config.yaml`, so you can also set them there. **Reset to defaults** removes them. A bad or clashing binding in the file falls back to its default, with a message.

## The pill and toasts

A glass pill near the bottom of the screen shows a glowing level meter while recording, then a soft pulsing glow while transcribing. It never takes focus, so the paste lands where you were typing. Confirmations ("Added X to my-vocabulary.md"), prompts and "Loading … model" notices show in a second pill, at the top right under the menu bar unless you pick another corner in Settings › Appearance. If the focused field is a password field, the text is left on the clipboard instead.

## Menu

The feather menu holds the things you do while dictating; everything you set up lives in Settings.

- The first line shows the state ("Ready", "Recording…", …), plus "· Server on" while the model server runs.
- **Start Dictation** / **Stop Dictation**: the same as the toggle hotkey, which it shows as its shortcut.
- **Fix Last Dictation…**: enter `wrong -> right`. Adds `wrong` as a `Misheard as` variant of `right`, then copies the corrected last dictation to the clipboard.
- **Add Selection to Vocabulary**: copies the selection from the frontmost app and asks which vocabulary to add it to (`Term`, or `Term | misheard1, misheard2`).
- **Recent Dictations ▸**: the last few results (memory only; dictated text is never written to disk). Each has "Copy cleaned" and "Copy raw", and "(fallback used)" when the cleanup model's output was rejected and the raw text was pasted instead.
- **Transcribe Audio…** (⌘T while the menu is open) opens the Transcribe audio window: pick an audio input and press Start (closing the window keeps a run going; quitting the app stops it). The model, output folder and markers come from Settings › Transcription.
- **Chat…** (⌘K while the menu is open) opens a chat window for trying your text models: pick its default model (set in Settings › Chat) or another downloaded one, choose how much it reasons, and chat. It works whatever Sharing is set to, keeps the conversation only while the app runs, and shows each reply's token counts and speed.
- **Settings…** (⌘,) opens the Settings window; its sections are described in [Settings](settings.md).

## Fixing a word from any app

Outside the menu, right-click selected text in any app and choose **Services › Should Be…**: the selection is what Whisper heard, you type what it should be and pick a vocabulary, and it is saved as a `Misheard as` variant of that term. If it isn't listed, turn it on in System Settings › Keyboard › Keyboard Shortcuts › Services › Text.
