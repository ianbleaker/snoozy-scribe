# Vocabulary

Edit vocabularies in **Settings… › Vocabulary**: create, rename, duplicate
or trash a vocabulary on the left; pick a term on the right to edit its
name, category, **Misheard as** variants and other fields. Each change saves
the file at once. Saving keeps every term, field and category in order and
only tidies blank lines. If the file changed on disk meanwhile (a hand edit,
or a capture from the menu), the editor reloads it and drops its own
unsaved edit rather than overwriting yours. A file that doesn't parse shows
its error with **Show File** until it's fixed.

Vocabulary files live in `settings/vocabulary/` under
`~/Library/Application Support/snoozy-scribe/`. The first run puts
`vocabulary.example.md` there (the original is
`snoozy_scribe/defaults/vocabulary.example.md`). They hold terms Whisper gets wrong: post-fix
corrections for known mis-transcriptions, and optional enrichment fields for
prompt seeding.

Any `*.md` there except `*.example.md` is a vocabulary, named by its file stem. Dictation applies the ones ticked under **Settings › Dictation › Vocabularies**; audio file transcription applies the ones ticked under **Settings › Transcription › Vocabularies** (the `vocabularies` config list), or the repeatable `--vocabulary NAME` flag. When several are applied they're merged alphabetically by name: a later vocabulary's term overrides an earlier one with the same name, and Whisper's prompt lists them in the same order, so the later ones survive when a long prompt is cut to its last ~224 tokens. Start from `vocabulary.example.md`, or create one in Settings. You can still edit the files by hand; the format is below.

Format: `#`/`##` headings are free-form organizational grouping (e.g.
"Factions", "Locations") and are ignored by the parser. `###` marks a term
— term names must be unique across the whole file. Bullets under a term are
`Label: value` pairs. `Misheard as` is the one reserved label — a
comma-separated list of Whisper's known wrong transcriptions of the term,
used for post-fix replacement only (never seeded into the prompt). A bare
variant is replaced with the term name; `variant -> replacement` (or `→`)
replaces it with that spoken form instead, so a nickname or a short form
doesn't get expanded to the full heading (`Mir -> Mira` under
`### Captain Mira Holt`). Any
other label (`Tagline`, `Description`, etc.) is a free-form enrichment
field; one with a blank value is ignored. A term may have zero bullets. By convention, `Player: <speaker>`
marks a term as a player character and names who plays it (using the
`speaker_map` name) — `/analyze-narrative` uses this to map players to
characters.

```markdown
# My Vocabulary

## Factions
### Aldric
- Misheard as: Aldrick, All Drick
- Tagline: Captain of the town guard.

### Captain Bertrand Vell
- Misheard as: Bertram -> Bertrand, Captain Bell -> Captain Vell

## Locations
### Millhaven
- Misheard as: Mill Haven, Mil Haven
```

At startup, the tool reports how many terms were loaded and which
enrichment field labels were found (with counts), so you know what's
available for `--enrich-vocabulary` without opening the file. A malformed
vocabulary file (duplicate term, unparseable bullet, etc.) is a hard error
— transcription won't start until it's fixed.

Every term name is seeded into Whisper's `initial_prompt` to improve
first-pass transcription accuracy for unfamiliar words. `Misheard as`
variants are additionally corrected post-transcription via case-insensitive
find/replace, regardless of whether `--enrich-vocabulary` is used. All
variants are matched in one longest-first pass, and text already in a
replacement's correct form is left alone — so a short variant like `Ward`
won't fire inside a correct `sky-ward`.

## Capturing terms from the menu

The dictation app's menu has **Fix Last Dictation…** and **Add Selection to
Vocabulary** (see the [README](../README.md#menu)); type a new term straight
into Settings › Vocabulary with **+ Term**. In any app, right-click a
misheard word or phrase and choose **Services › Should Be…** to save it as a
`Misheard as` variant of the term you type.

The capture dialogs ask which file to write, with one button per vocabulary file, ticked or not. New terms go under a `## Inbox` heading at the end of that file
for you to re-file later. Edits to vocabulary files take effect on the next
dictation; a file that fails to parse keeps its last good version and shows
the error.
