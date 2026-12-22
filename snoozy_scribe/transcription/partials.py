"""Partial output cache: per-track checkpoints a cancelled or crashed run resumes from."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from snoozy_scribe import paths
from snoozy_scribe.transcription.common import Segment

if TYPE_CHECKING:
    import tqdm


# Bump when a change alters what a partial cache directory's saved segments mean
# (e.g. #20: per-region transcription calls instead of one batched call per
# track) so stale partials from before the change are discarded rather than
# resumed as-is.
# v4 (#218): a retry-exhausted decode window is saved as one collapsed segment.
# v5 (#247): segments carry word timings
PARTIAL_SCHEMA_VERSION = 5


def safe_track_filename(username: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", username)


def partial_dir_for(slug: str) -> Path:
    return paths.PARTIAL_CACHE_DIR / slug


def write_partial_meta(
    partial_dir: Path,
    model_repo: str,
    vad_min_silence_ms: int,
    vad_min_speech_ms: int,
    initial_prompt: str,
    language: str | None,
    compression_ratio_threshold: float,
    logprob_threshold: float,
    best_of: int | None,
    word_timestamps: bool,
) -> None:
    partial_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": PARTIAL_SCHEMA_VERSION,
        "model_repo": model_repo,
        "vad_min_silence_ms": vad_min_silence_ms,
        "vad_min_speech_ms": vad_min_speech_ms,
        "initial_prompt_hash": hashlib.sha256(initial_prompt.encode()).hexdigest(),
        "language": language,
        "compression_ratio_threshold": compression_ratio_threshold,
        "logprob_threshold": logprob_threshold,
        "best_of": best_of,
        "word_timestamps": word_timestamps,
    }
    (partial_dir / "_meta.json").write_text(json.dumps(meta))


def prune_partials(max_age_days: float, keep: Collection[str] = ()) -> list[str]:
    """Delete partial cache `<slug>/` dirs unused for at least `max_age_days`.

    Age comes from `_meta.json`'s mtime, since every full run rewrites it
    (falling back to the directory's own mtime if it's missing).
    `max_age_days=0` removes every dir. `keep` names slugs never to remove
    (the current run's). Returns the removed slugs.
    """
    root = paths.PARTIAL_CACHE_DIR
    if not root.is_dir():
        return []
    cutoff = time.time() - max_age_days * 86400
    removed = []
    for slug_dir in sorted(root.iterdir()):
        if not slug_dir.is_dir() or slug_dir.name in keep:
            continue
        meta_path = slug_dir / "_meta.json"
        last_used = (meta_path if meta_path.exists() else slug_dir).stat().st_mtime
        if max_age_days == 0 or last_used < cutoff:
            shutil.rmtree(slug_dir)
            removed.append(slug_dir.name)
    return removed


def load_partial_meta(partial_dir: Path) -> dict | None:
    try:
        return json.loads((partial_dir / "_meta.json").read_text())
    except (json.JSONDecodeError, OSError):
        return None


def meta_mismatches(
    meta: dict | None,
    model_repo: str,
    vad_min_silence_ms: int,
    vad_min_speech_ms: int,
    initial_prompt: str,
    language: str | None,
    compression_ratio_threshold: float,
    logprob_threshold: float,
    best_of: int | None,
    word_timestamps: bool,
) -> list[str]:
    """Describe each way a saved `_meta.json` differs from this run's config.

    Returns one human-readable line per differing key (empty when it matches),
    so the caller can say exactly why the cache can't be reused.
    """
    if meta is None:
        return ["_meta.json is missing or unreadable"]
    if meta.get("schema_version") != PARTIAL_SCHEMA_VERSION:
        return [
            f"cache format: saved v{meta.get('schema_version')}, this version of "
            f"transcribe.py uses v{PARTIAL_SCHEMA_VERSION}"
        ]
    current = {
        "model_repo": model_repo,
        "vad_min_silence_ms": vad_min_silence_ms,
        "vad_min_speech_ms": vad_min_speech_ms,
        "language": language,
        "compression_ratio_threshold": compression_ratio_threshold,
        "logprob_threshold": logprob_threshold,
        "best_of": best_of,
        "word_timestamps": word_timestamps,
    }
    diffs = [
        f"{key}: saved {meta.get(key)!r}, current {value!r}"
        for key, value in current.items()
        if meta.get(key) != value
    ]
    if meta.get("initial_prompt_hash") != hashlib.sha256(initial_prompt.encode()).hexdigest():
        diffs.append("initial prompt: vocabulary or enrichment fields changed since the cache was built")
    return diffs


class TrackPartial(NamedTuple):
    """A track's saved progress: its segments so far and where to pick up.

    `regions_done` counts the VAD regions (pairs in the flat region list)
    already transcribed; it equals the track's region count once the track
    is complete. `last_region_text` is the last finished region's decoded
    text, which seeds the next region's rolling prompt on resume.
    """

    segments: list[Segment]
    language: str | None
    regions_done: int
    last_region_text: str


FINGERPRINT_BYTES = 1024 * 1024


def audio_fingerprint(audio_path: Path) -> str:
    """sha256 of the file's first MiB plus its size.

    The cache root is shared by every input, including generically named
    files (`Recording 1.m4a`), and same-length WAVs share a size, so size
    alone can't tell two recordings apart.
    """
    digest = hashlib.sha256()
    with audio_path.open("rb") as audio_file:
        digest.update(audio_file.read(FINGERPRINT_BYTES))
    digest.update(str(audio_path.stat().st_size).encode())
    return digest.hexdigest()


def write_track_partial(
    partial_dir: Path,
    username: str,
    audio_path: Path,
    progress: TrackPartial,
    speech_regions: list[float],
) -> None:
    """Save a track's progress, written after every region so a crash or
    cancel mid-track loses at most the region in flight.

    `speech_regions` is the track's full flat region list; the regions
    already done are saved with it so a resume can check that this run's
    VAD still produced the same leading regions. Written via a temp file
    and rename, so a crash mid-write never leaves a truncated file behind.
    """
    stat = audio_path.stat()
    data = {
        "audio_size": stat.st_size,
        "audio_fingerprint": audio_fingerprint(audio_path),
        "language": progress.language,
        "segments": progress.segments,
        "regions": speech_regions[: progress.regions_done * 2],
        "last_region_text": progress.last_region_text,
    }
    partial_path = partial_dir / f"{safe_track_filename(username)}.json"
    tmp_path = partial_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data))
    tmp_path.replace(partial_path)


def load_track_partial(
    partial_dir: Path,
    username: str,
    audio_path: Path,
    speech_regions: list[float],
    progress: tqdm.tqdm | None = None,
) -> TrackPartial | None:
    """Load a track's saved progress, or None if there's nothing usable.

    A file without a `regions` key predates per-region checkpoints and was
    only ever written once the whole track finished, so it counts as
    complete. Otherwise the saved regions must be a prefix of this run's
    `speech_regions`, or the saved segments no longer line up and the track
    is retranscribed.
    """
    partial_path = partial_dir / f"{safe_track_filename(username)}.json"
    try:
        data = json.loads(partial_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None

    def warn(reason: str) -> None:
        message = f"!! warning: partial for {username} is {reason}, retranscribing"
        progress.write(message) if progress is not None else print(message)

    stat = audio_path.stat()
    try:
        # Partials written before the fingerprint existed are trusted on size
        # alone; discarding them would throw away hours of Craig caches.
        if data["audio_size"] != stat.st_size or (
            "audio_fingerprint" in data and data["audio_fingerprint"] != audio_fingerprint(audio_path)
        ):
            warn("stale (audio file changed)")
            return None

        segments = [
            (start, end, text, compression_ratio, avg_logprob, tuple(tuple(word) for word in words))
            for start, end, text, compression_ratio, avg_logprob, words in data["segments"]
        ]
        if "regions" not in data:
            return TrackPartial(segments, data["language"], len(speech_regions) // 2, "")
        saved_regions = [float(bound) for bound in data["regions"]]
        if len(saved_regions) % 2 or saved_regions != speech_regions[: len(saved_regions)]:
            warn("stale (speech regions changed)")
            return None
        return TrackPartial(
            segments, data["language"], len(saved_regions) // 2, str(data["last_region_text"])
        )
    except (KeyError, TypeError, ValueError):
        warn("malformed")
        return None
