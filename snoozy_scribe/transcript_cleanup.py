"""Local LLM cleanup pass over a finished transcript.

Each line is either dropped or lightly edited (punctuation, fillers,
stutters) by the shared local model, guarded per line so a substantive line
can't vanish or drift. Writes `<stem>-cleaned.md` plus `<stem>-cleaned.changes.md`
listing every drop and rewrite.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from pathlib import Path

import tqdm
import yaml

from snoozy_scribe.config import DEFAULTS
from snoozy_scribe.local_llm import LocalLLM, _words, load_prompt, max_tokens_for, prompt_source, word_similarity
from snoozy_scribe.transcript_format import (
    BLEED_PREFIX_RE,
    CHANGES_SUFFIX,
    CLEANED_SUFFIX,
    INAUDIBLE_PLACEHOLDER,
    LAUGHTER_MARKER,
)

DEFAULT_MAX_DROP_WORDS = DEFAULTS["transcript_cleanup"]["max_drop_words"]

_LINE = re.compile(r"^\[(?P<ts>[^\]]+)\] (?P<speaker>[^:]+): (?P<text>.*)$")
_REPLY_LINE = re.compile(r"^(\d+):\s?(.*)$")
# um, uh, er(m), hmm, mm(m), mhm, ah, in any length and case (#199). Hyphenated
# words ("uh-huh", "mm-hmm") are words in their own right, never fillers.
_FILLER = re.compile(r"^(u+m+|u+h+|e+r+m*|h+m+|m+h*m+|a+h+)$", re.IGNORECASE)
# Punctuation stripped from each end of a whitespace token; inner hyphens and
# apostrophes stay.
_EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")

STAT_KEYS = ("lines_sent", "dropped", "rewritten", "realigned", "guard_fallbacks", "drop_refused")
# How far a reply line may have shifted from its item and still be realigned.
REALIGN_OFFSETS = (-1, 1, -2, 2)


def parse_transcript(text: str) -> tuple[dict, list[str]]:
    """Split a transcript into its YAML frontmatter and body lines."""
    if not text.startswith("---\n"):
        raise ValueError("transcript has no YAML frontmatter")
    end = text.find("\n---\n", 3)
    if end == -1:
        raise ValueError("transcript frontmatter is not closed")
    frontmatter = yaml.safe_load(text[4:end]) or {}
    if not isinstance(frontmatter, dict):
        raise ValueError("transcript frontmatter is not a mapping")
    return frontmatter, text[end + len("\n---\n") :].splitlines()


def build_chunk_message(items: list[tuple[int, str, str]]) -> str:
    lines = ["<<<TRANSCRIPT"]
    lines += [f"{local_id} | {speaker}: {text}" for local_id, speaker, text in items]
    lines.append("TRANSCRIPT")
    return "\n".join(lines)


def parse_reply(reply: str) -> dict[int, str | None]:
    """Map local IDs to rewritten text, or None for DROP. First occurrence wins."""
    result: dict[int, str | None] = {}
    for line in reply.splitlines():
        match = _REPLY_LINE.match(line.strip())
        if not match:
            continue
        local_id = int(match.group(1))
        if local_id in result:
            continue
        text = match.group(2).strip()
        result[local_id] = None if text == "DROP" else text
    return result


def only_deletes_words(original: str, new: str) -> bool:
    """True if `new`'s words are `original`'s with some removed, in order.

    Case and punctuation are ignored (as in word_similarity), so fixing them
    passes; changing, adding or reordering a word fails.
    """
    remaining = iter(_words(original))
    return all(word in remaining for word in _words(new))


def _tokens(text: str) -> list[str]:
    """Whitespace tokens, lowercased, with surrounding punctuation stripped.
    Unlike `_words`, "Uh-huh." stays one token."""
    return [t for t in (_EDGE_PUNCT.sub("", raw).lower() for raw in text.split()) if t]


def _is_filler(token: str) -> bool:
    return bool(_FILLER.match(token))


def _is_repeat(run: list[str], before: list[str], after: list[str]) -> bool:
    """Whether `run` is one or more copies of a 1–3 word phrase that equals
    the words right before or right after it."""
    for size in range(1, 4):
        if len(run) % size:
            continue
        unit = run[:size]
        if run != unit * (len(run) // size):
            continue
        if before[-size:] == unit or after[:size] == unit:
            return True
    return False


def deletes_only_fillers_or_repeats(original: str, new: str) -> bool:
    """True if `new` is `original` with only fillers and adjacent repeats
    deleted ("Uh, yeah." → "Yeah.", "let me let me back up" → "let me back
    up"). Case and surrounding punctuation are ignored; any other change,
    or deleting everything, fails."""
    a, b = _tokens(original), _tokens(new)
    if not b or a == b:
        return False
    for tag, i1, i2, _j1, _j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag != "delete":
            return False
        run = [t for t in a[i1:i2] if not _is_filler(t)]
        if not run:
            continue
        # Neighbours skip fillers, so "I, uh, I think" → "I think" is a repeat.
        before = [t for t in a[:i1] if not _is_filler(t)]
        after = [t for t in a[i2:] if not _is_filler(t)]
        if not _is_repeat(run, before, after):
            return False
    return True


def passes_guards(original: str, new: str, min_similarity: float) -> bool:
    """Whether a rewrite of `original` is safe to keep. A rewrite that only
    deletes fillers or adjacent repeats always is, so short lines aren't
    rejected on similarity alone (#199); otherwise it must be similar, not
    much longer, and only delete words."""
    if only_deletes_words(original, new) and deletes_only_fillers_or_repeats(original, new):
        return True
    return (
        word_similarity(original, new) >= min_similarity
        and len(new) <= 1.5 * len(original) + 40
        and only_deletes_words(original, new)
    )


def changed_spans(original: str, new: str) -> str:
    """The changed word spans of a rewrite, each with one unchanged word of
    context per side, e.g. "`lose, um, I` → `lose, I`; `we just, we're doing` → `we just are doing`".

    Words split on whitespace, so punctuation and case changes show up. The
    context word says which of several identical fillers went; an empty side
    (only possible with no context) is shown as ∅.
    """
    a, b = original.split(), new.split()
    spans = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        # Neighbouring opcodes are "equal", so the context word is the same on both sides.
        before = a[i1 - 1 : i1]
        after = a[i2 : i2 + 1]
        old = before + a[i1:i2] + after
        new_words = before + b[j1:j2] + after
        old_span = f"`{' '.join(old)}`" if old else "∅"
        new_span = f"`{' '.join(new_words)}`" if new_words else "∅"
        spans.append(f"{old_span} → {new_span}")
    return "; ".join(spans)


def strip_speaker(new: str, original: str, speakers: set[str]) -> str:
    """`new` without a leading "<Name>:" echo of any speaker in the chunk
    (models echo the line's speaker, or a neighbour's when a reply shifts,
    #199), unless the original itself starts that way."""
    for speaker in speakers:
        echo = f"{speaker}:"
        if new.startswith(echo) and not original.startswith(echo):
            return new[len(echo) :].lstrip()
    return new


def apply_reply(
    items: list[tuple[int, str, str]],
    reply: dict[int, str | None],
    min_similarity: float,
    max_drop_words: int,
    stats: Counter,
) -> list[str | None]:
    """The new text for each item (None = drop), after the per-line guards.

    A reply line that fails the guards against its own item may have shifted
    (a model giving line N the text of line N+1, #199): it is moved to the
    one not-yet-matched item within two lines that it passes against, if
    exactly one does. A DROP is never moved; an item left without a passing
    reply keeps its original text."""
    speakers = {speaker for _, speaker, _ in items}
    results: list[str | None] = [original for _, _, original in items]
    settled: set[int] = set()
    failing: list[tuple[int, str]] = []
    for index, (local_id, _speaker, original) in enumerate(items):
        if local_id not in reply:
            continue
        new = reply[local_id]
        if new is None:
            settled.add(index)
            # A question is never content-free, however short (as in merge_tracks).
            if len(_words(original)) > max_drop_words or original.rstrip().endswith("?"):
                stats["drop_refused"] += 1
            else:
                stats["dropped"] += 1
                results[index] = None
            continue
        new = strip_speaker(new, original, speakers)
        if passes_guards(original, new, min_similarity):
            settled.add(index)
            results[index] = new
            if new != original:
                stats["rewritten"] += 1
        else:
            failing.append((index, new))

    for index, new in failing:
        candidates = [
            target
            for target in (index + offset for offset in REALIGN_OFFSETS)
            if 0 <= target < len(items)
            and target not in settled
            and passes_guards(items[target][2], new, min_similarity)
        ]
        if len(candidates) != 1:
            continue
        target = candidates[0]
        settled.add(target)
        results[target] = new
        stats["realigned"] += 1
        if new != items[target][2]:
            stats["rewritten"] += 1

    stats["guard_fallbacks"] += sum(1 for index, _ in failing if index not in settled)
    return results


def clean_transcript(
    llm: LocalLLM,
    path: Path,
    model: str,
    chunk_lines: int = DEFAULTS["transcript_cleanup"]["chunk_lines"],
    min_similarity: float = DEFAULTS["transcript_cleanup"]["min_similarity"],
    max_drop_words: int = DEFAULT_MAX_DROP_WORDS,
) -> dict:
    """Clean `path`, write the `-cleaned.md` and `.changes.md` files next to
    it, and return the stats plus both output paths."""
    frontmatter, body = parse_transcript(path.read_text())
    system_prompt = load_prompt("transcript-cleanup")

    # (body index, line match, bleed prefix, text sent to the model)
    sendable: list[tuple[int, re.Match, str, str]] = []
    for index, line in enumerate(body):
        match = _LINE.match(line)
        if not match:
            continue
        text = match.group("text")
        if text in (INAUDIBLE_PLACEHOLDER, LAUGHTER_MARKER):
            continue
        prefix_match = BLEED_PREFIX_RE.match(text)
        prefix = prefix_match.group(0) if prefix_match else ""
        sendable.append((index, match, prefix, text[len(prefix) :]))

    stats: Counter = Counter({key: 0 for key in STAT_KEYS})
    stats["lines_sent"] = len(sendable)
    new_body: list[str | None] = list(body)
    dropped: list[str] = []
    # (timestamp, speaker, original text, new text)
    rewritten: list[tuple[str, str, str, str]] = []

    chunks = [sendable[i : i + chunk_lines] for i in range(0, len(sendable), chunk_lines)]
    for chunk in tqdm.tqdm(chunks, desc="Cleaning", unit="chunk"):
        items = [(n + 1, match.group("speaker"), text) for n, (_, match, _, text) in enumerate(chunk)]
        user_message = build_chunk_message(items)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        reply = parse_reply(llm.generate(messages, max_tokens_for(user_message)))
        results = apply_reply(items, reply, min_similarity, max_drop_words, stats)
        for (index, match, prefix, text), new in zip(chunk, results):
            original_line = body[index]
            if new is None:
                dropped.append(original_line)
                new_body[index] = None
            elif new != text:
                new_line = original_line[: match.start("text")] + prefix + new
                rewritten.append((match.group("ts"), match.group("speaker"), text, new))
                new_body[index] = new_line

    cleaned_path = path.with_name(f"{path.stem}{CLEANED_SUFFIX}")
    changes_path = cleaned_path.with_suffix(CHANGES_SUFFIX)

    out_frontmatter = dict(frontmatter)
    if "title" in out_frontmatter:
        out_frontmatter["title"] = f"{out_frontmatter['title']} (cleaned)"
    out_frontmatter["source"] = path.name
    out_frontmatter["llm_cleanup"] = {
        "model": model,
        "prompt": prompt_source("transcript-cleanup"),
        "chunk_lines": chunk_lines,
        "min_similarity": min_similarity,
        "max_drop_words": max_drop_words,
        **{key: stats[key] for key in STAT_KEYS},
    }
    caveats = list(out_frontmatter.get("caveats") or [])
    caveats.append(
        "Lightly edited by a local LLM (punctuation, fillers, stutters) and some "
        "content-free lines dropped; every change is listed in "
        f"`{changes_path.name}`."
    )
    out_frontmatter["caveats"] = caveats

    dumped = yaml.safe_dump(out_frontmatter, sort_keys=False, allow_unicode=True)
    kept = [line for line in new_body if line is not None]
    cleaned_path.write_text(f"---\n{dumped}---\n" + "\n".join(kept) + "\n")

    changes = ["## Dropped", ""]
    changes += dropped or ["(none)"]
    changes += ["", "## Rewritten", ""]
    if rewritten:
        changes += [f"[{ts}] {speaker}: {changed_spans(original, new)}" for ts, speaker, original, new in rewritten]
        changes.append("")
    else:
        changes += ["(none)", ""]
    changes_path.write_text("\n".join(changes).rstrip("\n") + "\n")

    return {**{key: stats[key] for key in STAT_KEYS}, "cleaned_path": cleaned_path, "changes_path": changes_path}
