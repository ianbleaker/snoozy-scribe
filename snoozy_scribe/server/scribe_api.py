"""The gateway's Scribe endpoints, under `/scribe/v1`: Scribe's own
pipelines for other apps, outside the OpenAI-shaped `/v1` tree so they never
reach or start the engine.

Every route takes its input as a multipart form with exactly one of `file`
(an upload) or `path` (an absolute local path), refuses browser requests
(any `Origin` header), and reports failures as `ScribeError`, which the
gateway renders in its usual `{"error": {"code", "message"}}` shape. A
short call answers directly; a long one is job-shaped. See
docs/model-server.md for the client-facing contract.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import FormData, UploadFile

from snoozy_scribe import keep_awake
from snoozy_scribe.server import models, schemas, stats
from snoozy_scribe.server.errors import BROWSER_MESSAGE, AudioTooLong, BadAudio, BadLanguage, DictationUnavailable, ScribeError


def reject_browser(request: Request) -> None:
    # A web page can POST a CORS-simple multipart form to 127.0.0.1; native
    # clients send no Origin. The gateway's middleware already refuses these
    # app-wide; this stays as defence in depth.
    if request.headers.get("origin"):
        raise ScribeError(403, "browser_request", BROWSER_MESSAGE)


def is_remote(request: Request) -> bool:
    """Whether the request came from another device (#112). A missing or
    unparseable peer address counts as remote. A request from this Mac to its
    own LAN address arrives as non-loopback too."""
    client = request.client
    if client is None:
        return True
    try:
        return not ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        return True


def _require(endpoint: str):
    def check() -> None:
        if not models.endpoint_enabled(endpoint):
            raise ScribeError(403, "endpoint_disabled", models.endpoint_disabled_message(endpoint))

    return Depends(check)


def _copy_upload(upload: UploadFile, dest) -> None:
    upload.file.seek(0)
    shutil.copyfileobj(upload.file, dest)


async def read_input(form: FormData, job_dir: Path | None, *, remote: bool) -> Path:
    """The request's input file. A `path` is used where it is, and only from
    this Mac: a key holder on another device must not make Scribe open its
    files. An upload is streamed to `job_dir/input/`, or with no `job_dir` to
    a temp file the caller deletes."""
    file = form.get("file")
    path = form.get("path")
    if (file is None) == (path is None):
        raise ScribeError(400, "bad_request", "Send exactly one of `file` (an upload) or `path` (a local path).")
    if path is not None and remote:
        raise ScribeError(403, "path_not_allowed", "`path` is only accepted from this Mac; upload the file as `file`.")
    if path is not None:
        if not isinstance(path, str):
            raise ScribeError(400, "bad_request", "`path` must be a text field, not an upload.")
        local = Path(path).expanduser()
        if not local.is_absolute():
            raise ScribeError(400, "input_not_found", f"{path!r} isn't an absolute path.")
        if not local.exists() or not os.access(local, os.R_OK):
            raise ScribeError(
                400,
                "input_not_found",
                f"{local} doesn't exist or can't be read. macOS privacy settings can keep the app out of "
                "Desktop, Documents and Downloads; upload the file as `file` instead.",
            )
        return local
    if not isinstance(file, UploadFile):
        raise ScribeError(400, "bad_request", "`file` must be an upload.")
    name = Path(file.filename or "").name or "upload"
    if job_dir is not None:
        dest = job_dir / "input" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as out:
            await asyncio.to_thread(_copy_upload, file, out)
        return dest
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(name).suffix) as out:
        await asyncio.to_thread(_copy_upload, file, out)
    return Path(out.name)


def _text(form: FormData, key: str) -> str | None:
    value = form.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ScribeError(400, "bad_request", f"`{key}` must be a text field, not an upload.")
    return value.strip() or None


def _choice(form: FormData, key: str, choices: tuple[str, ...]) -> str | None:
    value = _text(form, key)
    if value is not None and value not in choices:
        raise ScribeError(400, "bad_request", f"`{key}` must be one of {', '.join(choices)}, not {value!r}.")
    return value


_EXACTLY_ONE = "A multipart form with exactly one of `file` (an upload) or `path` (a local path)."


def router(dictate, jobs) -> APIRouter:
    """The `/scribe/v1` routes. `dictate(path, context, cleanup, language, client)` returns a
    concurrent Future, or is None when no dictation app hosts the server;
    `jobs` is the gateway's TranscriptionJobs."""
    api = APIRouter(prefix="/scribe/v1", dependencies=[Depends(reject_browser)])

    @api.post(
        "/dictations",
        dependencies=[_require("scribe_dictation")],
        responses={200: {"model": schemas.DictationResult}, "default": {"model": schemas.ErrorBody}},
        openapi_extra={"requestBody": schemas.form_body(schemas.DictationForm, _EXACTLY_ONE)},
    )
    async def dictation(request: Request):
        """Run a short clip (up to 300 s) through Scribe's dictation pipeline:
        Whisper with the user's vocabularies, then the cleanup model. Answers
        with the text when done; there is nothing to poll. Needs the Scribe
        app: the standalone server answers 503 `dictation_unavailable`."""
        if dictate is None:
            raise ScribeError(
                503, "dictation_unavailable", "Dictation runs only in the Scribe app, not the standalone server."
            )
        form = await request.form()
        cleanup = _choice(form, "cleanup", schemas.choices(schemas.DictationForm, "cleanup")) != "false"
        app_name, window = _text(form, "app"), _text(form, "window")
        context = {"app": app_name, "window": window} if app_name else None
        # `auto` or a Whisper language code; None keeps the user's configured
        # language. The worker checks the code against Whisper's list.
        language = (_text(form, "language") or "").lower() or None
        path = await read_input(form, None, remote=is_remote(request))
        uploaded = form.get("path") is None
        # Not MODELS: a remote clip shouldn't light the menu-bar glyph.
        keep_awake.AWAKE.begin()
        try:
            client = stats.client_name(request.headers)
            return await asyncio.wrap_future(dictate(path, context, cleanup, language, client))
        except DictationUnavailable as e:
            raise ScribeError(503, "dictation_unavailable", str(e)) from e
        except BadLanguage as e:
            raise ScribeError(400, "bad_request", str(e)) from e
        except BadAudio as e:
            # Name the upload, not the temp file it was saved to.
            message = str(e).replace(str(path), form["file"].filename or "the upload") if uploaded else str(e)
            raise ScribeError(400, "bad_audio", message) from e
        except AudioTooLong as e:
            raise ScribeError(413, "audio_too_long", str(e)) from e
        finally:
            keep_awake.AWAKE.end()
            if uploaded:
                path.unlink(missing_ok=True)

    # Counts and timings only, so remote clients may read them too.
    # Read-only: clearing is Settings' job.
    @api.get(
        "/stats",
        responses={200: {"model": schemas.StatsReport}, "default": {"model": schemas.ErrorBody}},
    )
    async def get_stats(
        period: str = "session", client: str | None = None, role: str | None = None, model: str | None = None
    ):
        """Serving stats for the proxied `/v1` requests: totals and averages
        for `period` (`session` or `all`), narrowed by the optional `client`,
        `role` and `model` filters, with breakdowns by each."""
        if period not in stats.PERIODS:
            choices = ", ".join(stats.PERIODS)
            raise ScribeError(400, "invalid_request", f"`period` must be one of {choices}, not {period!r}.")
        records = await asyncio.to_thread(stats.store().load)
        return stats.report(records, period, client or None, role or None, model or None)

    @api.post(
        "/transcriptions",
        dependencies=[_require("scribe_transcription")],
        status_code=202,
        responses={202: {"model": schemas.TranscriptionJob}, "default": {"model": schemas.ErrorBody}},
        openapi_extra={"requestBody": schemas.form_body(schemas.TranscriptionForm, _EXACTLY_ONE)},
    )
    async def submit_transcription(request: Request):
        """Queue a Craig export (zip) or audio file for the full transcription
        pipeline. Answers 202 with the job; poll it until `done` or `failed`.
        Omitted fields keep the user's settings."""
        form = await request.form()
        # start/end/shared_mic/speaker/output_format pass through: transcribe.py validates
        # them and reports a bad value as a failed job.
        options = {}
        for name in schemas.TranscriptionForm.model_fields:
            if name in ("file", "path"):
                continue
            allowed = schemas.choices(schemas.TranscriptionForm, name)
            options[name] = _choice(form, name, allowed) if allowed else _text(form, name)
        job_dir = Path(tempfile.mkdtemp(prefix="scribe-job-"))
        try:
            path = await read_input(form, job_dir, remote=is_remote(request))
            job = jobs.submit(path, job_dir, options)
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        return JSONResponse(jobs.to_dict(job), status_code=202)

    @api.get(
        "/transcriptions/{job_id}",
        dependencies=[_require("scribe_transcription")],
        responses={200: {"model": schemas.TranscriptionJob}, "default": {"model": schemas.ErrorBody}},
    )
    def get_transcription(job_id: str):
        """A transcription job's current state. Finished jobs are kept for an
        hour, then answer 404 `job_not_found`."""
        job = jobs.get(job_id)
        if job is None:
            raise ScribeError(404, "job_not_found", f"No transcription job {job_id!r}; finished jobs expire after an hour.")
        return jobs.to_dict(job)

    @api.delete(
        "/transcriptions/{job_id}",
        dependencies=[_require("scribe_transcription")],
        responses={200: {"model": schemas.TranscriptionJob}, "default": {"model": schemas.ErrorBody}},
    )
    def delete_transcription(job_id: str):
        """Cancel a queued or running job, or discard a finished one, with its
        files. Answers with the job's final state."""
        final = jobs.delete(job_id)
        if final is None:
            raise ScribeError(404, "job_not_found", f"No transcription job {job_id!r}; finished jobs expire after an hour.")
        return final

    return api
