"""Partial cache: track checkpoints and _meta.json comparison."""

from snoozy_scribe.transcription.partials import (
    PARTIAL_SCHEMA_VERSION,
    TrackPartial,
    load_partial_meta,
    load_track_partial,
    meta_mismatches,
    write_partial_meta,
    write_track_partial,
)

META_ARGS = dict(
    model_repo="repo/model",
    vad_min_silence_ms=800,
    vad_min_speech_ms=250,
    initial_prompt="prompt",
    language="en",
    compression_ratio_threshold=2.4,
    logprob_threshold=-1.0,
    best_of=None,
    word_timestamps=False,
)
REGIONS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def audio(tmp_path, data=b"RIFF" + b"\x00" * 100):
    path = tmp_path / "track.wav"
    path.write_bytes(data)
    return path


def test_track_partial_round_trip(tmp_path):
    audio_path = audio(tmp_path)
    progress = TrackPartial([(0.0, 1.0, "Hello.", 1.1, -0.3, ())], "en", 2, "Hello.")
    write_track_partial(tmp_path, "alice#0", audio_path, progress, REGIONS)
    assert (tmp_path / "alice_0.json").exists()
    assert load_track_partial(tmp_path, "alice#0", audio_path, REGIONS) == progress


def test_track_partial_round_trip_keeps_words(tmp_path):
    audio_path = audio(tmp_path)
    words = ((0.0, 0.4, " Hello", 0.9), (0.5, 1.0, " there.", 0.8))
    progress = TrackPartial([(0.0, 1.0, "Hello there.", 1.1, -0.3, words)], "en", 2, "Hello there.")
    write_track_partial(tmp_path, "alice", audio_path, progress, REGIONS)
    loaded = load_track_partial(tmp_path, "alice", audio_path, REGIONS)
    assert loaded == progress
    assert loaded.segments[0][5] == words


def test_meta_mismatch_when_word_timestamps_turn_on(tmp_path):
    write_partial_meta(tmp_path, **META_ARGS)
    meta = load_partial_meta(tmp_path)
    assert meta_mismatches(meta, **dict(META_ARGS, word_timestamps=True)) == [
        "word_timestamps: saved False, current True"
    ]


def test_track_partial_stale_when_regions_change(tmp_path, capsys):
    audio_path = audio(tmp_path)
    write_track_partial(tmp_path, "alice", audio_path, TrackPartial([], "en", 2, ""), REGIONS)
    assert load_track_partial(tmp_path, "alice", audio_path, [0.0, 1.5, 2.0, 3.0]) is None
    assert "stale (speech regions changed)" in capsys.readouterr().out


def test_track_partial_stale_when_audio_changes(tmp_path, capsys):
    audio_path = audio(tmp_path)
    write_track_partial(tmp_path, "alice", audio_path, TrackPartial([], "en", 1, ""), REGIONS)
    audio_path.write_bytes(b"RIFF" + b"\x01" * 100)
    assert load_track_partial(tmp_path, "alice", audio_path, REGIONS) is None
    assert "stale (audio file changed)" in capsys.readouterr().out


def test_track_partial_missing(tmp_path):
    assert load_track_partial(tmp_path, "nobody", audio(tmp_path), REGIONS) is None


def test_meta_round_trip_matches(tmp_path):
    write_partial_meta(tmp_path, **META_ARGS)
    meta = load_partial_meta(tmp_path)
    assert meta["schema_version"] == PARTIAL_SCHEMA_VERSION
    assert meta_mismatches(meta, **META_ARGS) == []


def test_meta_mismatches_describe_each_difference(tmp_path):
    write_partial_meta(tmp_path, **META_ARGS)
    meta = load_partial_meta(tmp_path)
    changed = dict(META_ARGS, language="fr", initial_prompt="other")
    assert meta_mismatches(meta, **changed) == [
        "language: saved 'en', current 'fr'",
        "initial prompt: vocabulary or enrichment fields changed since the cache was built",
    ]


def test_meta_mismatches_missing_and_old_schema():
    assert meta_mismatches(None, **META_ARGS) == ["_meta.json is missing or unreadable"]
    [line] = meta_mismatches({"schema_version": 1}, **META_ARGS)
    assert line.startswith("cache format: saved v1")
