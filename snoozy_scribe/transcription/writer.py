"""Writing the transcript Markdown file and its companion files."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import yaml

from snoozy_scribe.transcript_format import ERRORS_SUFFIX, PRUNED_SUFFIX, slugify


def _format_lines(
    entries: list[tuple[datetime, str, str]], timestamp_format: str, line_format: str
) -> list[str]:
    try:
        return [
            line_format.format(timestamp=timestamp.strftime(timestamp_format), speaker=name, text=text)
            for timestamp, name, text in entries
        ]
    except KeyError as e:
        raise ValueError(
            f"config `line_format` uses unknown placeholder {e}; "
            "only {timestamp}, {speaker}, {text} are supported"
        ) from e


def write_transcript(
    merged: list[tuple[datetime, str, str]],
    flagged_lines: list[tuple[datetime, str, str]],
    pruned_lines: list[tuple[datetime, str, str]],
    session_title: str,
    output_dir: Path,
    timestamp_format: str,
    line_format: str,
    merge_stats: dict[str, int],
    session_start: datetime,
    filename_suffix: str = "",
    output_name: str | None = None,
) -> Path:
    """Write the merged transcript as a Markdown file with YAML frontmatter.

    The frontmatter `date` comes from `session_start` (the Craig manifest's
    start time), not from the line timestamps: in elapsed mode those are
    offsets from a placeholder epoch, so their date is meaningless.

    `line_format` is a str.format() template with `{timestamp}`, `{speaker}`,
    and `{text}` placeholders, letting the config control per-line Markdown
    (e.g. `**{speaker}**` to bold speaker names).

    `merge_stats` (as returned by `merge_tracks()`) is recorded in the
    frontmatter under `pruning`, so what was dropped/collapsed/flagged stays
    attached to the transcript file itself, not just the console output.

    `flagged_lines` holds the original (pre-placeholder) text of each
    flagged line in `merged`. When non-empty, it's written to a companion
    `<slug>{filename_suffix}.errors.md` file next to the main transcript,
    using the same `timestamp_format`/`line_format`, with no YAML
    frontmatter — a disposable side file, not a document. When empty, any
    stale `.errors.md` from a previous run of the same slug is removed.

    `pruned_lines` (deliberate filler/crosstalk/laughter drops, see
    `merge_tracks()`) goes to `<slug>{filename_suffix}.pruned.md` the same
    way, kept apart from `.errors.md` so review-worthy lines aren't buried.

    `output_name`, if given, overrides the filename slug (via `--output-name`)
    without affecting `session_title`, which is still recorded as-is in the
    frontmatter `title` field.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = slugify(output_name) if output_name else slugify(session_title)
    output_path = output_dir / f"{slug}{filename_suffix}.md"
    errors_path = output_dir / f"{slug}{filename_suffix}{ERRORS_SUFFIX}"
    pruned_path = output_dir / f"{slug}{filename_suffix}{PRUNED_SUFFIX}"

    speakers = list(dict.fromkeys(name for _, name, _ in merged))
    date = session_start.date().isoformat()

    frontmatter = yaml.safe_dump(
        {"date": date, "title": session_title, "speakers": speakers, "pruning": merge_stats},
        sort_keys=False,
    )

    lines = _format_lines(merged, timestamp_format, line_format)
    output_path.write_text(f"---\n{frontmatter}---\n\n" + "\n".join(lines) + "\n")

    if flagged_lines:
        error_lines = _format_lines(flagged_lines, timestamp_format, line_format)
        errors_path.write_text("\n".join(error_lines) + "\n")
    elif errors_path.exists():
        errors_path.unlink()

    if pruned_lines:
        pruned_text_lines = _format_lines(pruned_lines, timestamp_format, line_format)
        pruned_path.write_text("\n".join(pruned_text_lines) + "\n")
    elif pruned_path.exists():
        pruned_path.unlink()

    return output_path
