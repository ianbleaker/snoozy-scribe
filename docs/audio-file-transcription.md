# Audio file transcription

A local CLI tool that transcribes audio into a Markdown transcript with per-line timestamps, plus, on request, a timed JSON transcript and SRT/WebVTT captions. It takes a Craig-recorded Discord session (one audio file per speaker plus an `info.txt` manifest), a single audio or video file, or a folder of them. Several tracks are merged chronologically across speakers.

Runs fully offline via [mlx-audio](https://github.com/Blaizzy/mlx-audio)'s Whisper, in-process on Apple Silicon's Metal GPU — no cloud API calls.

The dictation app is covered in [Dictation](dictation.md).

## Setup

Audio is decoded by macOS (AVFoundation), so FLAC, WAV, MP3, M4A and AAC need nothing extra, and nor do the video files below. `.ogg` recordings are the exception: they need ffmpeg (`brew install ffmpeg`), or convert them to FLAC first.

Settings and data live in `~/Library/Application Support/snoozy-scribe/`, created on first run (see [Where things live](install.md#where-things-live)); the paths below are relative to it unless they start with `~`. Map Discord usernames to display names in **Settings… › Transcription › Speakers** (or `speaker_map` in `settings/config.yaml` there).

Settings › Transcription also sets the Whisper model (only the Whisper models from Settings › Models are listed, since transcription decodes with Whisper and relies on its scores; **Add Whisper model…** checks a repo id first and refuses anything else, and a non-Whisper repo set in config.yaml falls back to the default), language, vocabularies, output and drop folders, timestamps, markers and the transcript cleanup model. Its **Advanced** area, collapsed at the bottom of the section, holds the tuning keys: decoding thresholds and `best_of`, VAD and merge timings, the mic-bleed thresholds, the filler, backchannel and hallucination lists (one entry per line), the laughter gap, `timestamp_format`, `line_format`, the cache-prune age and the transcript cleanup limits. "Reset to defaults" there clears just those. Every choice is saved in `settings/config.yaml`, so `transcribe.py`, `clean_transcript.py` and the Transcribe audio window all use them. They apply only with the default config: `--config <path>` reads that file as-is.

Optionally, create a vocabulary in **Settings… › Vocabulary**, add your terms and tick it under Settings › Transcription › Vocabularies (or set `vocabularies: [<name>]` in the config) — see [vocabulary.md](vocabulary.md).

## Usage

```sh
python3 transcribe.py [input]
```

`input` is optional. Its kind is detected automatically, in this order:

- A `.zip` — always a Craig export, extracted before transcription. A zip without `info.txt` stops with an error: unzip it and pass the folder or files instead.
- A folder containing `info.txt` — a Craig export folder, used as-is.
- An audio file (`.aac`, `.flac`, `.m4a`, `.mp3`, `.ogg`, `.wav`) or a video file (`.mp4`, `.mov`, `.m4v`) — transcribed on its own. Its lines are labelled `Speaker`, or the name given with `--speaker NAME`; the name isn't passed through `speaker_map`, since a file name is usually an event, not a person. The title is the file name without its extension.
- Any other folder — scanned at the top level only (subfolders are ignored) for audio files. One file is treated like a single audio file. Several are merged into one transcript, one speaker per file: the speaker is the file name without its extension, mapped through `speaker_map` when it has an entry, and the title is the folder name. Merging assumes every file started recording at the same moment, as Craig guarantees. Files that didn't start together come out with shifted timelines, and the mic-bleed dedup may drop or mark lines wrongly; nothing detects this. Pass `--separate` to transcribe each file into its own transcript instead.

A video file is read for its audio only: the video stream is never decoded, so a long HEVC or HDR recording costs no more than its soundtrack. With several audio tracks, the first one is transcribed. A video with no audio track stops with `error: <file> has no audio track`.

For non-Craig input, the recording's start time (used by `--clock-timestamps` and the frontmatter `date`) is approximate: the file's `creation_time` tag when it has one, otherwise its modification time minus its duration, shown in local time. In a merged folder the earliest file's start is used.

If omitted, the oldest `.zip` file in `input_dir` (`data/input/` by default) is picked up automatically — drop Craig `.zip` exports there and run without arguments. After a successful run, a zip that was extracted (whether passed explicitly or auto-picked) is moved into `<input_dir>/processed/`. Each track's transcribed segments are cached under `data/cache/partial/<slug>/` as each speech region finishes, and kept after the run. A run that crashes or is cancelled resumes from the last finished region when rerun. Rerunning the same input, including a zip already in `data/input/processed/`, reuses them and only re-runs VAD and merging. A cached track is reused only if its audio file is unchanged (same size and same first MiB). Pass `--fresh` to retranscribe from scratch. If the cache was built with different settings (for example another `--model`), the run stops and lists what differs instead of discarding it. Caches unused for `partial_max_age_days` (default 30; `0` turns it off) are deleted at the start of each full run. `--prune-cache` deletes every cache and exits, and `--prune-cache DAYS` deletes only the ones unused for DAYS or more.

The transcript is written to `output_dir` (`~/Documents/snoozy-scribe/transcripts/` by default; the first run asks for Documents access) as `<title>.md`. Lines Whisper's decode couldn't be trusted for show `!! [inaudible]` in the transcript, and a stretch Whisper couldn't decode at all shows as a single such line; if the run had any, the original garbled text is written alongside it to `<title>.errors.md` for manual review against the audio. Lines deliberately dropped as filler, crosstalk backchannels or laughter are logged, with the reason, to `<title>.pruned.md`.

A run keeps the Mac from idle-sleeping until it ends or is cancelled, while the display may still sleep (it shows in `pmset -g assertions`). Closing the lid or choosing Sleep still sleeps the Mac. Set `keep_awake: false` in `settings/config.yaml`, or turn off **Keep Mac awake while working** in Settings › General, to let it idle-sleep; a change applies from the next run.

Options:

- `--config <path>` — use a config file other than the Application Support `settings/config.yaml`.
- `--model <repo-id>` — override the configured `whisper_model`. It must be a Whisper repo in the Hugging Face layout (an `-asr-` conversion such as `mlx-community/whisper-large-v3-turbo-asr-fp16`); a repo in the older MLX Whisper layout (`mlx-community/whisper-large-v3-turbo`) stops the run with an error naming the supported layout.
- `--title <title>` — override the transcript title (defaults to the input's basename, without the `.zip` or audio extension if applicable).
- `--speaker NAME` — speaker name for a single audio file, or for every file with `--separate` (default `Speaker`). Rejected for Craig and merged-folder input.
- `--separate` — with a folder of audio files, transcribe each file into its own transcript, in one process so the model loads once. A file that fails is reported and skipped; the run ends with a summary and exits 1 if any file failed. Cancelling stops the batch, and finished files keep their transcripts. Can't be combined with `--title`, `--output-name`, `--start`/`--end`/`--test` or `--shared-mic`. Files whose names differ only by extension (`a.wav`, `a.m4a`) get it appended to their titles (`a-wav`, `a-m4a`).
- `--output-dir PATH` — write the transcript files (`.md`, `.errors.md`, `.pruned.md`, and any `--output-format` files) here instead of `output_dir`. The segment cache stays under `output_dir`.
- `--vocabulary <name>` — apply `settings/vocabulary/<name>.md`. Repeat it to apply several (merged alphabetically, see [vocabulary.md](vocabulary.md)). When given, it replaces the config `vocabularies` list. An unknown name exits with the list of available vocabularies.
- `--enrich-vocabulary [FIELD,...]` — seed Whisper's `initial_prompt` with vocabulary enrichment fields in addition to term names. Bare flag includes every field found on any term; a comma-separated list (e.g. `--enrich-vocabulary Tagline,Description`) includes only those fields. Omit the flag entirely to seed only term names, with no enrichment.
- `--start HH:MM:SS` / `--end HH:MM:SS` — transcribe only part of the recording. Either bound can be omitted to mean the start or end of the recording. Timestamps stay relative to the whole recording. The transcript is written as `<title>-<start>-<end>.md` (e.g. `my-recording-01h30m-02h15m.md`) unless `--output-name` is given. A windowed run doesn't save resumable progress and doesn't move the zip into `processed/`, so you can come back for other windows or a full run later.
- `--test [SECONDS]` — a quick windowed run of SECONDS (default 120), starting at `--start` if given or at a random point otherwise, written to `<title>-<start>-<end>.md` like `--start`/`--end`.
- `--shared-mic USERNAME@START[-END]=NAME1,NAME2` — label one track's lines in a span with several players' names; see [Players sharing a mic](#players-sharing-a-mic).
- `--output-format FORMATS` — also write timed files next to the Markdown, which is always written: a comma-separated list of `json`, `srt` and `vtt`, or `all` (`md` is accepted and ignored). Overrides the config `output_formats` list. See [Timed JSON and captions](#timed-json-and-captions).
- `--keep-zip` — leave a Craig zip where it is instead of moving it into `<input_dir>/processed/` after a successful run. The model server's transcription jobs always pass it, so a client's zip is never moved.
- `--prune-cache [DAYS]` — delete cached segments under `data/cache/partial/` (all of them, or only those unused for DAYS) and exit.

When two players share a room on separate headsets, each mic picks up the other, and the transcript can show the same line under both speakers. Matching cross-track lines are deduplicated before merging, but only when the audio confirms bleed. The quieter track has to carry an attenuated, correlated copy of the louder one, so a player echoing someone else is never removed. The thresholds are set under Settings › Transcription › Advanced › Mic bleed (config keys `bleed_level_gap_db`, `bleed_min_correlation`, `bleed_text_similarity`, `bleed_max_offset_s`; see the comments in `settings/config.yaml`). Pairs that match on text but miss the audio thresholds are kept. `show_bleed_markers: true` (or `--show-bleed-markers`) prefixes the quieter copy with `[possible bleed: <speaker>]` for review. `--verbose` prints the level gap and correlation of each pair, so you can tune the thresholds and rerun the cached zip cheaply.


### Timed JSON and captions

Pass `--output-format json,srt,vtt` (or `all`), or set `output_formats: [json, srt, vtt]` in the config, to write these next to `<title>.md`, with the same name:

- `<title>.json` — the transcript with word-level timings, in openai-whisper's `--output_format json` shape, with a `speaker` on each segment and word as WhisperX adds it.
- `<title>.srt` and `<title>.vtt` — captions.

Word timings are only computed when at least one of these is requested. They add alignment work and can shift Whisper's segment boundaries, so a Markdown-only run is unchanged. A format you don't request leaves an existing file of it alone. The model server's transcription jobs return them in `files` like the Markdown.

```json
{
  "text": "Where do we go? Left, I think.",
  "language": "en",
  "segments": [
    {
      "id": 0, "start": 12.48, "end": 13.9, "text": "Where do we go?", "speaker": "Alice",
      "avg_logprob": -0.21, "compression_ratio": 1.05,
      "words": [
        {"word": " Where", "start": 12.48, "end": 12.7, "probability": 0.94, "speaker": "Alice"},
        {"word": " do", "start": 12.7, "end": 12.86, "probability": 0.98, "speaker": "Alice"}
      ]
    }
  ]
}
```

(Abridged: every word of each segment is listed.) Times are float seconds from the start of the source recording, rounded to milliseconds, including for `--start`/`--test` windows. `text` is the segments' text joined with spaces; `language` is the forced language, else the first track's detected one, else `null`. Each `word` carries its leading space, so a segment's words join back to its `text`.

One JSON segment is one Whisper segment, usually a sentence or clause, not a merged Markdown line. The JSON holds exactly the speech that reaches the Markdown: after hallucination stripping, repetition collapse and the filler, crosstalk and repeat drops, under the same speaker or shared-mic label. Flagged (`!! [inaudible]`) lines, laughter and everything in `.pruned.md` are left out, and a `[possible bleed: …]` marker is removed from the text. Since that cleanup and your vocabulary can change a segment's words after Whisper timed them, the words are re-matched to the final text: a matched word keeps its timing, a replaced word shares the time of the words it replaced, and a word with no match gets zero length at the previous word's end with `probability: null`.

Captions are built from the JSON segments. A cue never spans two segments, so it holds one speaker. It ends at the end of a sentence, or before a word that wouldn't fit in `caption_max_lines` lines of `caption_max_line_chars` characters (default 2 × 42) or would keep it on screen longer than `caption_max_duration_ms` (default 7000). Two lines break after a comma near the middle when there is one. A cue shorter than `caption_min_duration_ms` (default 1000) is extended, but never past the next cue's start. There's no reading-speed limit: these are verbatim captions timed to real speech. WebVTT tags each cue with its speaker (`<v Alice>`); SRT has no speaker field, so a cue starts with `Alice: ` when the speaker changes.

### Players sharing a mic

If players switch to one mic mid-session (say a headset dies), declare the span for that run:

```sh
.venv/bin/python transcribe.py session.zip --shared-mic bob42@01:44:00=Bob,Carol
```

The syntax is `--shared-mic USERNAME@START[-END]=NAME1,NAME2[,...]`, with times in recording time (`HH:MM:SS`, the same clock as `--start`/`--end`). Without `-END` the span runs to the end of the recording. Repeat the flag for more spans. Every line from that track in the span is labelled `Bob/Carol`, and each Whisper segment stays its own line, so you can attribute lines by hand afterwards. The label is used as-is and bypasses `speaker_map`. Because the segment cache is kept, adding an override after a run only re-runs VAD and merging. In the Transcribe audio window, use the "Shared mic" field, with several entries separated by `;`.

Whisper's stock silence phrases ("Thanks for watching!", "Subtitles by the Amara.org community", `www.` URLs) are stripped from each segment before merging; edit the list under Settings › Transcription › Advanced › Line filtering (`hallucination_phrases`).

On first run, the configured Whisper model is downloaded into the shared Hugging Face cache (`model_cache_dir`, else `~/.cache/huggingface/hub`) and reused on subsequent runs. A copy an older version downloaded into `data/models/` is used from there until that folder is deleted.

Config keys:

- `output_dir` — directory transcript Markdown files are written to. Defaults to `~/Documents/snoozy-scribe/transcripts`. `--output-dir` overrides it per run. The segment cache is always `data/cache/partial/`.
- `input_dir` — directory to drop Craig `.zip` exports into for automatic pickup. Defaults to `./data/input`.
- `model_cache_dir` — the Hugging Face hub cache models download into (Settings › Models › Model folder; models already downloaded stay in the old folder). Unset uses `server.model_cache_dir`, else `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`.
- `vad_min_silence_ms` — minimum pause (in milliseconds) that splits speech into separate regions before transcription. Defaults to `800`.
- `timestamp_format` — `strftime()` format for each line's timestamp. Defaults to `"%H:%M:%S"`.
- `timestamp_mode` — `"elapsed"` stamps each line with time since the start of the recording, so the first segment reads `00:00:00`; `"clock"` stamps it with the real wall-clock time it was recorded. Defaults to `"elapsed"`. Overridden by `--elapsed-timestamps` / `--clock-timestamps`.
- `line_format` — `str.format()` template for each transcript line, with `{timestamp}`, `{speaker}`, and `{text}` placeholders. Use Markdown here to style the output, e.g. `"[{timestamp}] **{speaker}**: {text}"` to bold speaker names. Defaults to `"[{timestamp}] {speaker}: {text}"`.
- `output_formats` — timed files to write next to the Markdown: any of `json`, `srt`, `vtt`. Defaults to `[]`. `--output-format` overrides it.
- `caption_max_line_chars`, `caption_max_lines`, `caption_max_duration_ms`, `caption_min_duration_ms` — caption cue limits (defaults `42`, `2`, `7000`, `1000`).
- `vocabularies` — list of vocabulary names (`settings/vocabulary/<name>.md`) audio file transcription applies, merged alphabetically. A single name is also accepted. Omit it to run without a vocabulary.


## LLM cleanup

```sh
.venv/bin/python clean_transcript.py ~/Documents/snoozy-scribe/transcripts/<title>.md
```

An optional second pass over a finished transcript, using a local model (no network calls once it's downloaded). The default is `mlx-community/gemma-4-e4b-it-4bit` on Macs with 16 GB of memory or more, and `mlx-community/Qwen3-4B-Instruct-2507-4bit` below that, the same model as dictation cleanup, so only one download is needed. gemma-4-e4b takes about a minute per 100 lines on an M1 Max. Qwen3-4B is a little faster but left almost every filler in. Any text model can be picked in Settings › Transcription (Transcript cleanup). With Scribe open, it uses the model the app has loaded instead of loading a second copy, and afterwards the model stays loaded for as long as its Settings › Models unload time says. With the app closed, it runs the model in its own engine process and stops it when it finishes. For each line the model either drops it (content-free lines and false starts the speaker restarts) or lightly edits it: punctuation, capitalization, um/uh, stutters. It never rephrases. Per-line guards keep the original whenever a rewrite drifts or a long line would be dropped. A rewrite that only deletes fillers (um, uh, er, hmm, mm, ah) or a repeated word or short phrase ("let me let me") is always kept, so short lines like "Uh, yeah." become "Yeah.". Larger models sometimes shift their reply by a line, answering line N with line N+1's text; a reply that fails its own line but passes exactly one unmatched line within two of it is moved there. The summary line counts these as `realigned`.

It writes two files next to the input, overwriting any from an earlier run:

- `<title>-cleaned.md` — the cleaned transcript. Its frontmatter adds `source`, an `llm_cleanup` block (model, settings and counts) and a caveat. This is the input `/analyze-narrative` expects.
- `<title>-cleaned.changes.md` — every dropped line, and every rewrite as its timestamp and speaker followed by only the changed word spans, each with one unchanged word either side so you can tell which of several identical fillers went (`` `lose, um, I` → `lose, I` ``).

A long transcript (about 2,000 lines) takes several minutes. `--config <path>` uses a config file other than the Application Support `settings/config.yaml`.

Config keys, all optional, under `transcript_cleanup:` (all set in Settings › Transcription: `model` in Transcript cleanup, the rest under Advanced):

- `model` — the instruct model (a Hugging Face repo id or a local folder). Defaults to `mlx-community/gemma-4-e4b-it-4bit` from 16 GB of memory, `mlx-community/Qwen3-4B-Instruct-2507-4bit` below. Older setups had `mlx-community/Qwen3-4B-Instruct-2507-4bit` written into `config.yaml`; that exact value there is read as unset, so they get the new default. Picking Qwen3-4B in Settings is still honoured, as is any value in a file passed with `--config`.
- `chunk_lines` — lines per model call. Defaults to `30`.
- `min_similarity` — a rewrite less similar than this to the original is discarded. Defaults to `0.8`.
- `max_drop_words` — a line with more words than this is never dropped. Defaults to `6`. A line ending in `?` is never dropped either.

The prompt is built in (`snoozy_scribe/defaults/prompts/transcript-cleanup.md`). To tune what gets dropped or edited, copy it to `settings/prompts/transcript-cleanup.md` under Application Support and edit the copy. The copy then always wins, so later changes to the built-in prompt don't reach you until you delete it. The run logs which file it used, and the cleaned transcript's `llm_cleanup.prompt` says `built-in transcript-cleanup.md` or `settings/prompts/transcript-cleanup.md`.

## In the app

"Transcribe Audio…" in the dictation app's menu, or the floating **Transcribe audio…** button at the top of Settings › Transcription, opens the **Transcribe audio** window, which runs `transcribe.py` for you. It shows a progress bar, the elapsed time, and the log output (collapsed by default; it opens by itself if a run fails). While it's open the app shows a Dock icon, so a long run can't get lost behind other windows. Closing the window during a run keeps the run going: open it again to see its progress, or its result if it has finished. Quitting the dictation app stops the run.

The window holds only the per-run inputs, a subset of the CLI's options:

- Audio input — a Craig `.zip` or export folder, an audio file, or a folder of audio files ("File…" or "Folder…"). Leave it blank to pick up the oldest `.zip` in `input_dir`, as the CLI does. The line under it shows what was detected: Craig export, single audio file, or the number of audio files in a folder.
- Transcribe each file separately (`--separate`) — only for a folder of audio files. While it's checked, Output name, Time window and Shared mic are disabled.
- Output name (`--output-name`)
- Time window — start and end as `HH:MM:SS` (`--start` / `--end`). Leave both blank to transcribe the whole recording.
- Shared mic (`--shared-mic`) — several entries separated by `;`
- Speaker name (`--speaker`) — only for a single audio file, or with "Transcribe each file separately".

The model, output folder, timestamp mode, `[inaudible]` placeholders, mic-bleed markers and saving the log come from Settings › Transcription ("Transcription Settings…" in the window opens it), read when Start is pressed, so changing one during a run applies to the next run. Everything else comes from Settings › Transcription (Advanced included) and `settings/config.yaml`, including `vocabularies`. Per-run flags such as `--language`, `--vocabulary`, `--test`, `--fresh` and the threshold overrides need the CLI. Cancel stops the run after a confirmation, and progress on completed tracks is saved (except in windowed runs), just like the CLI's Escape-then-y. When a run finishes, "Open transcript" opens it and "Show in Finder" reveals it, and the log is saved next to the transcript as `<title>.log` (turn off "Save log next to the transcript" to skip it). A separate-files run that wrote several transcripts has no single transcript to open: "Show in Finder" opens the output folder, the log is saved there as `batch-YYYYmmdd-HHMMSS.log`, failed files are listed in red, and the status reads `done — K of N failed` when any failed.
