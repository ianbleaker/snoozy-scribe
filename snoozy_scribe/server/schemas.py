"""Pydantic models for the gateway's own routes, used for the published
OpenAPI schema (docs/model-server-openapi.json, built by openapi.py).

Response models are documentation only: routes attach them through
`responses=`, never `response_model=`, so nothing is validated or filtered at
runtime. tests/test_openapi.py validates real responses against them, and
`extra="forbid"` makes a new or renamed field fail there.

The form models are the single source for the multipart fields: scribe_api
reads field names and allowed values from them (`choices`) but keeps its own
parsing and error messages, and `form_body` turns them into the schema's
inline request body.
"""

import types
import typing
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# --- errors ------------------------------------------------------------------


class ErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(description="A stable, machine-readable error code, such as `bad_request`.")
    message: str = Field(description="A human-readable explanation.")


class ErrorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


# --- /health, /v1/models, /v1/audio/voices ------------------------------------


class EngineInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(description="The model this engine child serves.")
    roles: list[str] = Field(description="The roles that model is assigned to; empty for none.")
    state: Literal["starting", "loading", "running", "idle"] = Field(
        description="`running`: serving a request; `idle`: loaded, nothing in flight."
    )
    pinned: bool = Field(description="Kept loaded: started with the server, never unloaded for memory or idleness.")
    memory_bytes: int = Field(description="Memory it holds, or its model's size while that is larger.")


class Health(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    engine: Literal["stopped", "starting", "running"] = Field(
        description=(
            "All engines summed up: `running` if any runs, else `starting` if any is starting, "
            "else `stopped`. `/health` never starts one."
        )
    )
    engines: list[EngineInfo] = Field(description="One entry per engine child, oldest first.")


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="The role (`chat`, `stt`, `tts`) or model repo asked for.")
    object: Literal["model"]
    model: str | None = Field(description="The model repo serving it, or null when the role has none assigned.")
    downloaded: bool = Field(description="Whether that model is fully downloaded.")


class ModelList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object: Literal["list"]
    data: list[ModelEntry] = Field(description="One entry per enabled role.")


class Voices(BaseModel):
    model_config = ConfigDict(extra="forbid")

    voices: list[str] = Field(description="Known voices of the assigned `tts` model.")


# --- /scribe/v1/dictations ----------------------------------------------------


class DictationResult(BaseModel):
    # Documentation only, and not runtime-checked: the real result is built
    # inline in dictate.py inside the app's MLX worker, which tests can't reach.
    model_config = ConfigDict(extra="forbid")

    raw: str = Field(description="Whisper's text after the regex filters and vocabulary.")
    clean: str = Field(description="The cleaned-up text.")
    used_fallback: bool = Field(
        description="True when the cleanup guard rejected the model's edit and `clean` is `raw`."
    )


# --- /scribe/v1/transcriptions -----------------------------------------------


class JobProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: Literal["vad", "transcribe", "step"] = Field(
        description="`vad` (speech detection) and `transcribe` carry `pct` and `track`; `step` carries `label`."
    )
    pct: float | None = Field(description="Percent done in this phase.")
    track: str | None = Field(description="The track being worked on.")
    label: str | None = Field(description='The step, such as "Extracting zip".')


class JobResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transcript: str = Field(description="The transcript's text.")
    files: dict[str, str] = Field(description="Every file the run wrote, by name, with its text.")
    failed: list[dict[str, str]] = Field(
        description="Files that failed in a batch, each as `{\"file\": name, \"message\": reason}`."
    )


class JobError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str
    traceback: str | None


class TranscriptionJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    position: int | None = Field(
        default=None, description="Present only while `queued`: 1 is next. One job runs at a time."
    )
    progress: JobProgress | None = Field(description="The latest progress, or null before the first.")
    created: str = Field(description="When the job was submitted, ISO 8601 in UTC.")
    finished: str | None = Field(description="When it finished; it is kept for an hour after.")
    result: JobResult | None = Field(description="Set when `done`.")
    error: JobError | None = Field(description="Set when `failed`.")


# --- /scribe/v1/stats ---------------------------------------------------------


class StatsFigures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests: int
    errors: int = Field(description="Requests answered with status 400 or above.")
    prompt_tokens: int | float | None
    cached_tokens: int | float | None
    cache_efficiency: float | None = Field(description="Cached over prompt tokens, where both are known.")
    completion_tokens: int | float | None
    avg_prefill_tok_s: float | None
    avg_decode_tok_s: float | None
    avg_ttft_s: float | None
    audio_s: int | float | None = Field(description="Seconds of audio transcribed.")
    avg_rtf: float | None = Field(description="Mean real-time factor of `stt` requests (elapsed over audio).")
    input_chars: int | float | None = Field(description="Characters of `tts` input.")


class StatsRow(StatsFigures):
    name: str


class StatsReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: Literal["session", "all"]
    session_start: float = Field(description="When this server session started, as a Unix time.")
    summary: StatsFigures = Field(description="The period's figures under the filters.")
    by_client: list[StatsRow]
    by_role: list[StatsRow]
    by_model: list[StatsRow]
    clients: list[str] = Field(description="Every client seen in the period, ignoring the filters.")
    roles: list[str] = Field(description="Every role seen in the period, ignoring the filters.")
    models: list[str] = Field(description="Every model seen in the period, ignoring the filters.")


# --- multipart forms ----------------------------------------------------------

_FILE = "The audio (or Craig zip) as an upload."
_PATH = "An absolute path to a file on this Mac (`~` is expanded). Only accepted from this Mac."


class DictationForm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: bytes | None = Field(default=None, description=_FILE)
    path: str | None = Field(default=None, description=_PATH)
    app: str | None = Field(default=None, description="The app the text is for, so cleanup matches its conventions.")
    window: str | None = Field(default=None, description="That app's window title; used only with `app`.")
    cleanup: Literal["true", "false"] | None = Field(
        default=None, description="`false` returns Whisper's text as `clean` too. Default `true`."
    )
    language: str | None = Field(
        default=None,
        description="`auto`, or a Whisper language code such as `en`. Omitted, the configured language applies.",
    )


class TranscriptionForm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: bytes | None = Field(default=None, description=_FILE)
    path: str | None = Field(default=None, description=_PATH)
    speaker: str | None = Field(default=None, description="The speaker name for a single audio file.")
    start: str | None = Field(default=None, description="Transcribe from this point of the recording, `HH:MM:SS`.")
    end: str | None = Field(default=None, description="Transcribe up to this point of the recording, `HH:MM:SS`.")
    shared_mic: str | None = Field(
        default=None,
        description="Tracks carrying several players (`USER@START[-END]=NAME,NAME`); separate several with `;`.",
    )
    timestamps: Literal["elapsed", "clock"] | None = Field(default=None, description="The timestamp style.")
    inaudible: Literal["show", "hide"] | None = Field(default=None, description="Show or hide inaudible placeholders.")
    bleed_markers: Literal["show", "hide"] | None = Field(
        default=None, description="Show or hide the mic-bleed markers."
    )
    output_format: str | None = Field(
        default=None,
        description="Extra files to write besides the Markdown: a comma-separated list of `json`, `srt`, `vtt`, or `all`.",
    )


def choices(model: type[BaseModel], name: str) -> tuple[str, ...] | None:
    """The allowed values of a form field, or None for a free-text one."""
    annotation = model.model_fields[name].annotation
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        annotation = args[0] if len(args) == 1 else annotation
    if typing.get_origin(annotation) is Literal:
        return typing.get_args(annotation)
    return None


def form_body(model: type[BaseModel], description: str) -> dict:
    """An OpenAPI multipart `requestBody` for a form model, as a flat inline
    object: FastAPI doesn't register models referenced only here."""
    properties = {}
    for name, info in model.model_fields.items():
        prop = {"type": "string", "format": "binary"} if name == "file" else {"type": "string"}
        allowed = choices(model, name)
        if allowed is not None:
            prop["enum"] = list(allowed)
        if info.description:
            prop["description"] = info.description
        properties[name] = prop
    return {
        "description": description,
        "required": True,
        "content": {"multipart/form-data": {"schema": {"type": "object", "properties": properties}}},
    }
