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
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from starlette.datastructures import FormData, UploadFile

from snoozy_scribe.server.errors import ScribeError


def reject_browser(request: Request) -> None:
    # A web page can POST a CORS-simple multipart form to 127.0.0.1; native
    # clients send no Origin.
    if request.headers.get("origin"):
        raise ScribeError(403, "browser_request", "Browser requests aren't accepted; call the server from an app.")


def _copy_upload(upload: UploadFile, dest) -> None:
    upload.file.seek(0)
    shutil.copyfileobj(upload.file, dest)


async def read_input(form: FormData, job_dir: Path | None) -> Path:
    """The request's input file. A `path` is used where it is. An upload is
    streamed to `job_dir/input/`, or with no `job_dir` to a temp file the
    caller deletes."""
    file = form.get("file")
    path = form.get("path")
    if (file is None) == (path is None):
        raise ScribeError(400, "bad_request", "Send exactly one of `file` (an upload) or `path` (a local path).")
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


def router(dictate, jobs) -> APIRouter:
    """The `/scribe/v1` routes. `dictate(path, context, cleanup)` returns a
    concurrent Future, or is None when no dictation app hosts the server;
    `jobs` is the gateway's TranscriptionJobs."""
    api = APIRouter(prefix="/scribe/v1", dependencies=[Depends(reject_browser)])
    return api
