"""Transcription job options: form fields reach transcribe.py's command line."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from snoozy_scribe import transcribe_runner
from snoozy_scribe.server import models
from snoozy_scribe.server.gateway import create_app
from snoozy_scribe.server.pool import Pool
from snoozy_scribe.server.transcription_jobs import Job, TranscriptionJobs


def test_build_argv_passes_output_format():
    argv = transcribe_runner.build_argv(Path("/a.mov"), output_format="json,vtt")
    index = argv.index("--output-format")
    assert argv[index + 1] == "json,vtt"
    assert "--output-format" not in transcribe_runner.build_argv(Path("/a.mov"))


@pytest.fixture
def submitted(monkeypatch):
    captured = {}

    def submit(self, input_path, job_dir, options):
        captured.update(options, job_dir=job_dir)
        return Job(id="job", dir=job_dir, argv=[])

    monkeypatch.setattr(models, "endpoint_enabled", lambda endpoint: True)
    monkeypatch.setattr(TranscriptionJobs, "submit", submit)
    with TestClient(create_app(Pool(), None), base_url="http://127.0.0.1") as client:
        yield client, captured
    if "job_dir" in captured:
        shutil.rmtree(captured["job_dir"], ignore_errors=True)


def test_submitted_job_options_carry_output_format(submitted):
    client, captured = submitted
    response = client.post(
        "/scribe/v1/transcriptions",
        files={"file": ("clip.mov", b"\x00" * 16)},
        data={"output_format": "all"},
    )
    assert response.status_code == 202, response.text
    assert captured["output_format"] == "all"
    assert captured["speaker"] is None
