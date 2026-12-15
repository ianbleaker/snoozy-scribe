# snoozy-scribe

### Work less, snooze more.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/hero.png">
  <img src="docs/images/hero.webp" width="880" alt="A spoken sentence, &quot;um, so send the the draft to Bob, no, Alice, by Friday&quot;, has its filler words and self-correction struck through, and a quill writes the cleaned result: &quot;Send the draft to Alice by Friday.&quot;">
</picture>

**Your own personal Scribe.** Dictate anywhere and transcribe audio, using your own vocabulary and terminology. Strictly local.

- **Dictation that cleans itself up.** A local STT model transcribes, then a small local language model fixes punctuation and drops the fillers, false starts and self-corrections ("send it to Bob, no, Alice" → "Send it to Alice.").
- **Your words, spelled right.** Teach it the names and jargon it gets wrong, and it fixes them from then on.
- **Recordings into transcripts.** Turn audio files, folders of them, or Craig exports of Discord sessions into Markdown transcripts with speakers and timestamps.
- **Fully configurable.** It's your Scribe - use it how you like. Deep configuration is available for tinkerers.
- **Optional: serve local models for your other apps.** Scribe serves its models to other apps through an OpenAI-compatible API.

## Get started

You need a Mac with Apple Silicon on macOS 15 or later, and about 5 GB of free disk space for the app's components and speech models.

1. Download the latest `snoozy-scribe-<version>.dmg` from [Releases](https://github.com/ianbleaker/snoozy-scribe/releases/latest), open it and drag **snoozy-scribe** into **Applications**.
2. Open it. The first time, macOS says it can't verify the app: allow it with **Open Anyway** in System Settings › Privacy & Security ([step by step, with screenshots](docs/install.md#install-the-app)).
3. A setup window downloads everything it needs. When it's done, a feather appears in the menu bar.
4. Allow **Microphone** and **Accessibility** when Settings asks.

Or install from Terminal, which skips the Open Anyway step:

```sh
curl -fsSL https://raw.githubusercontent.com/ianbleaker/snoozy-scribe/main/install.sh | sh
```

Then **hold right Option**, say something, and let go. Optional auto-update.

## Learn more

snoozy-scribe is in **early development** and is being improved and changed all the time. Feedback encouraged!

- [Install](docs/install.md): permissions, updates, where your settings and data live, and troubleshooting.
- [Dictation](docs/dictation.md): hotkeys, the menu, and fixing words it gets wrong.
- [Settings and config](docs/settings.md): every Settings section, `config.yaml` and the cleanup prompts.
- [Vocabulary](docs/vocabulary.md): teaching it names and terms.
- [Audio file transcription](docs/audio-file-transcription.md): transcripts from recordings, in the app or with `transcribe.py`.
- [Model server](docs/model-server.md): serving local models to other apps.
- [Development](docs/development.md): running from a clone with `./setup.sh`. [Releasing](docs/releasing.md) covers building releases.
