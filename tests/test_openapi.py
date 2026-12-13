"""The published OpenAPI schema (docs/model-server-openapi.json): it is
current, self-contained, matches the form models, and the response models
match what the routes really return."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from snoozy_scribe.server import models, openapi, schemas, stats
from snoozy_scribe.server.engine import Engine
from snoozy_scribe.server.gateway import create_app
from snoozy_scribe.server.stats import StatsStore
from snoozy_scribe.server.transcription_jobs import Job, TranscriptionJobs

SCHEMA_FILE = Path(__file__).resolve().parent.parent / "docs" / "model-server-openapi.json"
REGEN = ".venv/bin/python -m snoozy_scribe.server.openapi > docs/model-server-openapi.json"


def test_checked_in_schema_is_current():
    assert openapi.render() == SCHEMA_FILE.read_text(), f"docs/model-server-openapi.json is stale; run: {REGEN}"


def _refs(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref":
                yield value
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def test_every_ref_resolves():
    spec = openapi.schema()
    refs = set(_refs(spec))
    assert refs
    for ref in refs:
        node = spec
        assert ref.startswith("#/"), ref
        for part in ref[2:].split("/"):
            assert part in node, f"unresolved {ref}"
            node = node[part]


@pytest.mark.parametrize(
    ("path", "form"),
    [("/scribe/v1/dictations", schemas.DictationForm), ("/scribe/v1/transcriptions", schemas.TranscriptionForm)],
)
def test_multipart_bodies_match_form_models(path, form):
    body = openapi.schema()["paths"][path]["post"]["requestBody"]
    properties = body["content"]["multipart/form-data"]["schema"]["properties"]
    assert set(properties) == set(form.model_fields)
    assert properties["file"] == {**properties["file"], "type": "string", "format": "binary"}


# --- real responses against the response models -------------------------------


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(models, "assigned", {"chat": "org/chat", "stt": "org/stt", "tts": "org/tts"}.get)
    monkeypatch.setattr(models, "is_downloaded", lambda repo: repo == "org/chat")
    with TestClient(create_app(Engine(), None), base_url="http://127.0.0.1") as client:
        yield client


def test_health(client):
    schemas.Health.model_validate(client.get("/health").json())


def test_models(client):
    schemas.ModelList.model_validate(client.get("/v1/models").json())
    schemas.ModelEntry.model_validate(client.get("/v1/models/chat").json())
    schemas.ModelEntry.model_validate(client.get("/v1/models/org/other").json())


def test_voices(client):
    schemas.Voices.model_validate(client.get("/v1/audio/voices").json())


def test_unknown_job_is_error_body(client):
    response = client.get("/scribe/v1/transcriptions/unknown")
    assert response.status_code == 404
    schemas.ErrorBody.model_validate(response.json())


def test_stats(client, tmp_path, monkeypatch):
    store = StatsStore(tmp_path / "requests.jsonl")
    monkeypatch.setattr(stats, "store", lambda: store)
    store.append({"ts": stats.SESSION_START + 1, "client": "Wordsmith", "role": "chat", "model": "m1", "status": 200,
                  "prompt_tokens": 100, "cached_tokens": 50, "completion_tokens": 5, "prefill_tok_s": 500.0,
                  "decode_tok_s": 40.0, "ttft_s": 0.2})  # fmt: skip
    store.append({"ts": stats.SESSION_START + 2, "client": "Wordsmith", "role": "stt", "model": "w", "status": 500,
                  "elapsed_s": 1.0, "audio_s": 4.0})  # fmt: skip
    store.append({"ts": stats.SESSION_START + 3, "role": "tts", "model": "t", "status": 200, "input_chars": 12})
    body = client.get("/scribe/v1/stats").json()
    report = schemas.StatsReport.model_validate(body)
    assert report.summary.requests == 3 and len(report.by_role) == 3


# --- transcription jobs against TranscriptionJob ------------------------------


def _job(**fields) -> Job:
    return Job(id=fields.pop("id"), dir=Path("/nonexistent"), argv=[], **fields)


def test_job_states_match_model():
    jobs = TranscriptionJobs()
    states = [
        _job(id="queued"),
        _job(id="vad", status="running", progress={"phase": "vad", "pct": 12.5, "track": "alice", "label": None}),
        _job(id="step", status="running", progress={"phase": "step", "pct": None, "track": None, "label": "Extracting zip"}),
        _job(id="done", status="done", finished="2026-12-02T10:00:00+00:00",
             result={"transcript": "text", "files": {"a.md": "text"}, "failed": [{"file": "b.flac", "message": "bad"}]}),
        _job(id="failed", status="failed", finished="2026-12-02T10:00:00+00:00",
             error={"message": "boom", "traceback": None}),
    ]  # fmt: skip
    for job in states:
        jobs._jobs[job.id] = job
    jobs._queue.append("queued")
    dicts = {job.id: jobs.to_dict(job) for job in states}
    assert dicts["queued"]["position"] == 1
    assert "position" not in dicts["vad"] and "position" not in dicts["step"]
    for out in dicts.values():
        schemas.TranscriptionJob.model_validate(out)
