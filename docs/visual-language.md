# snoozy-scribe visual language

The snoozy-scribe additions to the shared snoozy macOS design language (snoozy-dev `plugins/snoozy-dev/project-patterns/snoozy-macos-design-language.md`). The shared doc holds everything every snoozy app follows; this file holds only what is specific to snoozy-scribe, and wins where it is more specific.

- **Feather icon** (`snoozy_scribe/feather.py`; design: the private repo's `design/icons/feather/`): the menu-bar glyph and the in-app mark.
  - Menu bar: the 18 pt glyph, centred on a 20 pt canvas so the item keeps one width, while nothing is happening; the quill writing (30 frames at 12 fps, 20 pt) while recording, loading or transcribing, or while any model is busy (another app's request, chat, a Transcribe audio run). Reduce motion shows frame 16 still. Toasts are unchanged.
  - Colourways: Native (a template image macOS tints like its own items, the default for both modes), Lilac, Ocean, Mint, Sunset, Rose, Amber; each a top-left to bottom-right gradient, the writing ink in its end colour.
  - General › Appearance: "Icon in Light mode" and "Icon in Dark mode", rows of round gradient swatches (Native in `labelColor`) with the current one ringed, then a preview: a light and a dark menu-bar strip, each with the idle feather and a still writing frame.
  - The menu bar picks Light or Dark by the status button's effective appearance (it follows the wallpaper, not the Theme setting); an in-app mark by its own view's. In-app, Native draws in `labelColor`.
  - Marks of 24 pt or less use the menu-bar glyph; larger ones the detailed mark. The Settings sidebar header shows the glyph at 18 pt.
  - The bundle (Finder, Dock) icon is Lilac, from `Assets.xcassets/AppIcon` (`scripts/render_app_icon.py`).
- **Dictation pill:** a glass capsule, 40 pt high, non-activating (never takes focus).
  - Recording: no text; a level bar (96 × 6, fill in the recording colour with a glow) with a level glow behind it following the voice level.
  - Transcribing: no text; a centre glow in the transcribing colour.
  - Sits bottom centre.
- **Toasts:** messages, capture prompts and loading notices, in the same glass capsule on their own panel, so they show alongside the pill (a loading notice stays visible while you record).
  - Centred text (14 medium, secondary 12 for a hint such as "Esc cancels"), no glow by default ("Glow on messages" applies).
  - Position (General › Appearance › Toast position): one of four screen corners, top right by default, inset 12 pt from the visible frame. No centre positions, so a toast never covers the pill.
  - A message lasts 2.5 s; a prompt until the next message.
  - A loading notice ("Loading chat model…", "Loading dictation models…") stays until its load ends, with no "ready" toast after. A message or prompt covers it, and it returns when that expires.
- **Pill colours** (Appearance section): Recording, default Accent; Transcribing, default sky (dark #8ec5ff, light #2f7fe0); Glow on messages, off by default, colour default Accent when on. Swatches (`cocoa_ui.Swatch`, shared with the icon rows): Accent, pink, red, orange, mint, sky, graphite.

- **Advanced disclosure:** a section's rarely used options sit in a disclosure titled "Advanced" at the bottom of that section (Transcription, Dictation, Model Server), collapsed each time it opens. Inside: raised groups as usual, then a trailing "Reset to defaults" button that clears only that area's options. A reset that clears several options at once (an Advanced area's) confirms first, in an alert with the reset button marked destructive; a single control's "Reset to default" (a model picker's) doesn't.
- **List options:** edited one entry per line in a small bordered text area (no smart quotes or dashes), saved when editing ends; an empty area turns that list off. An invalid entry shows the inline warning line under the field and the list reverts.
- **Floating section action:** a section's main action that opens its own window (Transcription's "Transcribe audio…") floats centred at the top of the Settings panel as an accent-tinted glass button (`NSBezelStyleGlass` with `bezelColor` = `controlAccentColor` on macOS 26+, an accent-tinted standard push button before), inset 20 pt from the top. Content starts below it at rest and scrolls under it. One per section at most.

- **Chat window** (menu › Chat…, #179): a standard resizable window (640 × 720, 20 pt margins, standard background, no glass), titled "Chat".
  - Top to bottom: a toolbar row (Model popup, Reasoning popup Off / Low / High, a trailing New chat button); a "System prompt" disclosure, collapsed, holding a small bordered text area; the server-off line (secondary 12 text plus "Open Settings"), shown only while the server is off; the transcript; then the message field and Send, which reads Stop while a reply streams.
  - Transcript: turns top-down, 16 pt apart, full width. A user turn is a bubble (radius 12, 12 pt padding, `quaternarySystemFillColor` fill, no border). An assistant turn is plain body text, selectable and wrapping, with inline Markdown (bold, italic, code in the monospaced system font, links) applied once the reply ends, and plain text while it streams.
  - **Thinking:** a "Thinking" disclosure above the answer, collapsed, its text secondary 12. Hidden entirely when the reply had no reasoning.
  - **Stats line:** under each reply, secondary 11, parts joined by " · ": prompt tokens (cached), reply tokens, time to first token, tok/s. Missing parts are left out. A stopped reply ends with "(stopped)".
  - **Errors:** the shared inline warning line under the turn (`systemOrangeColor` with `exclamationmark.triangle.fill`, the same `warning_line()` Settings uses, wrapping), worded as the server's own message. Not red: red is for recording and destructive actions. The user's text stays visible.
  - The transcript follows a streaming reply unless you've scrolled up.
