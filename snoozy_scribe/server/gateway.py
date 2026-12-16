"""The gateway other apps call: an OpenAI-compatible API that maps roles to
models and proxies to the engine child. It listens on 127.0.0.1 over plain
HTTP. With LAN access on (#112) it also serves HTTPS to other devices on a
second port (#133), and every request on either needs the API key.

Clients find it through `<USER_DIR>/server.json` (falling back to the fixed
port). A request's `model` may be a role (`chat`, `stt`, `tts`), which the
gateway swaps for the assigned model, a downloaded model repo or (from this
Mac) a local path; a role endpoint's request without one uses its role's
model. Each model gets its own engine child from the pool (pool.py, #165),
started by its first request; responses stream back chunk by chunk, so SSE
chat and streamed audio pass through as they arrive.

A request that will load its model holds a load window from before its
engine starts until the upstream response headers arrive or the request
fails. mlx_vlm loads the model before it answers a streaming request, so the
headers mark the load's end; for a non-streaming one the window also covers
generation. The app shows a toast for it.

Scribe's own pipelines (dictation, audio file transcription) sit under
`/scribe/v1` (scribe_api.py), outside the proxied tree, so they never start
the engine.

FastAPI under uvicorn, on a daemon thread with its own event loop. It never
imports MLX. See docs/model-server.md for the client-facing contract.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import socket
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from snoozy_scribe import audio_decode
from snoozy_scribe.server import bonjour, discovery, models, schemas, scribe_api, stats
from snoozy_scribe.server.errors import BROWSER_MESSAGE, ScribeError
from snoozy_scribe.server.engine import EngineStartError
from snoozy_scribe.server.pool import (
    CLIENT,
    ENGINE_QUEUE,
    ENGINE_SLOTS,
    MAX_ENGINES,
    MEMORY_RETRY_AFTER,
    QUEUE_RETRY_AFTER,
    SCRIBE_OWNERS,
    MemoryBusy,
    MemoryNever,
    Pool,
    PoolError,
    QueueFull,
)
from snoozy_scribe.server.transcription_jobs import TranscriptionJobs

log = logging.getLogger(__name__)
# httpx logs every proxied request at INFO, which would flood the app log.
logging.getLogger("httpx").setLevel(logging.WARNING)

DISCOVERY_PATH = discovery.DISCOVERY_PATH
# Request headers not forwarded: httpx sets host and length itself, and
# without accept-encoding the engine answers uncompressed, so bytes pass
# through untouched.
# The API key is never forwarded to the engine, nor the stats client name.
DROP_REQUEST_HEADERS = {
    "host", "content-length", "connection", "accept-encoding", "transfer-encoding", "authorization",
    stats.CLIENT_HEADER,
}  # fmt: skip
KEY_MESSAGE = (
    "This server needs an API key: send `Authorization: Bearer <key>`. The key is in "
    "Settings › Model Server, or `api_key` in server.json on the Mac running Scribe."
)
# Hostnames the plain-HTTP loopback listener answers to; any other Host is a
# DNS-rebinding page (an attacker's name resolving to 127.0.0.1).
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
HOST_MESSAGE = "This server only answers requests addressed to 127.0.0.1 or localhost."


def error(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


MODEL_REQUIRED = (
    "This path needs a `model`: a role (chat, stt, tts), a downloaded model repo, "
    "or a local model folder on this Mac."
)


# OpenAI paths (under /v1/) that belong to one endpoint; others are unaffected.
ENDPOINT_PATHS = {
    "chat/completions": "chat",
    "completions": "chat",
    "responses": "chat",
    "audio/transcriptions": "stt",
    "audio/translations": "stt",
    "audio/speech": "tts",
}


def disabled(endpoint: str) -> JSONResponse:
    return error(403, "endpoint_disabled", models.endpoint_disabled_message(endpoint))


def resolve_model(value: object, remote: bool) -> tuple[object, JSONResponse | None]:
    """Swap a role for its assigned model and check the model is loadable,
    before any engine starts (#165).

    Returns (model to send, error response or None). A Hub repo must be
    cached: the gateway never lets a request trigger a download. A local
    path is accepted only when `remote` is false, matching
    scribe_api.read_input's `path` rule: another device must not make the
    engine load this Mac's folders. Any other name (a bare one not in the
    cache) is 404 `model_not_found`: it would cost an engine process.
    """
    if not isinstance(value, str) or not value:
        return value, error(400, "model_required", MODEL_REQUIRED)
    if value in models.ROLES:
        if not models.endpoint_enabled(value):
            return value, disabled(value)
        repo = models.assigned(value)
        if not repo:
            return value, error(503, "role_unassigned", f"No model is assigned to the {value!r} role.")
    else:
        repo = value
        if Path(repo).expanduser().exists():
            if remote:
                return value, error(403, "path_not_allowed", "`model` may name a local path only from this Mac.")
            return value, None
        if "/" not in repo and not models.is_downloaded(repo):
            return value, error(
                404,
                "model_not_found",
                f"{repo!r} is neither a role ({', '.join(models.ROLES)}), a downloaded model repo "
                "nor a local model folder.",
            )
    if models.is_downloading(repo):
        return repo, error(
            503,
            "model_not_downloaded",
            f"{repo} is still downloading. Try again when the download in Settings finishes.",
        )
    if not models.is_downloaded(repo):
        return repo, error(
            503,
            "model_not_downloaded",
            f"{repo} isn't downloaded. Download it first (`hf download {repo}`); "
            "the server never downloads models itself.",
        )
    return repo, None


# Paths whose requests get the model's sampling defaults (#172).
SAMPLING_PATHS = {"chat/completions", "completions"}
# Paths whose requests are recorded in the serving stats (#168).
STATS_PATHS = {
    "chat/completions", "completions", "responses", "audio/transcriptions", "audio/translations", "audio/speech",
}  # fmt: skip


def apply_seed(path: str, payload: dict) -> bool:
    """Give a chat request without a `seed` a random one. mlx_vlm samples with
    a fixed seed 0 otherwise, so identical requests repeat word for word at
    any temperature. A client that sends a seed keeps it. Returns whether
    `payload` changed."""
    if path.strip("/") not in SAMPLING_PATHS or "seed" in payload:
        return False
    payload["seed"] = secrets.randbelow(2**31)
    return True


def _format_type(value: object) -> object:
    return value.get("type") if isinstance(value, dict) else None


def structured_output_requested(payload: dict) -> bool:
    """Whether a request asks for structured output, which mlx_vlm refuses
    while a drafter is loaded (#193): a Chat Completions `response_format`,
    a Responses `text.format` (either with a type other than "text"), or a
    Messages `output_config.format` with a JSON schema."""
    for kind in (
        _format_type(payload.get("response_format")),
        _format_type(payload["text"].get("format")) if isinstance(payload.get("text"), dict) else None,
    ):
        if kind is not None and kind != "text":
            return True
    output_config = payload.get("output_config")
    fmt = output_config.get("format") if isinstance(output_config, dict) else None
    return _format_type(fmt) == "json_schema"


def drafting_refusal(model: str) -> JSONResponse:
    return error(
        400,
        "structured_output_with_drafting",
        f"{model} runs with speculative drafting, which can't produce structured output (response_format). "
        "Turn off Speculative drafting for it in Settings › Model Server, or send the request without "
        "response_format.",
    )


def stats_model(requested: object) -> str | None:
    """A stats record's `model` when nothing was resolved: the requested
    value as a string, or None."""
    return None if requested is None else str(requested)


def apply_sampling_defaults(path: str, payload: dict, defaults: dict) -> bool:
    """Fill `defaults` into a chat request that sends no sampling of its own.

    Only on SAMPLING_PATHS, and only when the body has none of
    models.SAMPLING_FIELDS: a client that sets any of them chose its
    sampling. Returns whether `payload` changed.
    """
    if path.strip("/") not in SAMPLING_PATHS or not defaults:
        return False
    if any(field in payload for field in models.SAMPLING_FIELDS):
        return False
    payload.update(defaults)
    return True


def load_role(endpoint: str | None, requested: object, resolved: object) -> str | None:
    """The role whose model a proxied request loads, or None when unknown.

    The endpoint's role first, else a role-name `model`, else the role the
    resolved repo is assigned to. A repo assigned to no role and sent to a
    generic path could land in any of mlx_vlm's model caches, so it gets
    none.
    """
    if endpoint is not None:
        return endpoint
    if isinstance(requested, str) and requested in models.ROLES:
        return requested
    if isinstance(resolved, str):
        for role in models.ROLES:
            if models.assigned(role) == resolved:
                return role
    return None


def create_app(
    pool: Pool,
    dictate: Callable | None = None,
    api_key: str | None = None,
    allowed_origins: list[str] = (),
) -> FastAPI:
    """`dictate` is the app's dictation hook (see scribe_api.router), or None
    for the standalone dev server. `api_key` (LAN access only) is required on
    every request while set; Gateway.set_api_key replaces it live.
    `allowed_origins` are the browser origins accepted outside `/scribe/`
    (models.allowed_origins); every other request with an `Origin` is refused."""
    origins = frozenset(origin.removesuffix("/") for origin in allowed_origins)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # No overall timeout: the first request waits on the model load.
        app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
        try:
            yield
        finally:
            await app.state.client.aclose()
            app.state.jobs.shutdown()
            waiters.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="snoozy-scribe model server", version="1", lifespan=lifespan, docs_url=None, redoc_url=None
    )
    app.state.jobs = TranscriptionJobs()
    app.state.api_key = api_key
    # Requests blocked on an engine's slots wait here, never on the default
    # executor that every other to_thread call shares.
    waiters = ThreadPoolExecutor(MAX_ENGINES * (ENGINE_SLOTS + ENGINE_QUEUE), thread_name_prefix="engine-wait")

    @app.middleware("http")
    async def require_key(request: Request, call_next):
        # Middleware errors are returned, not raised: the ScribeError
        # handler doesn't run for middleware.
        key = request.app.state.api_key
        if key is not None:
            sent = request.headers.get("authorization", "")
            if not secrets.compare_digest(sent.encode(), f"Bearer {key}".encode()):
                return error(401, "invalid_api_key", KEY_MESSAGE)
        return await call_next(request)

    # Declared after require_key, so it wraps it and runs first.
    @app.middleware("http")
    async def guard(request: Request, call_next):
        # A web page can send a CORS-simple POST here without a preflight,
        # and starting the engine is harm enough even if it can't read the
        # reply. /scribe/ reads local files and drives dictation, so no
        # browser may call it, allowlisted or not.
        origin = request.headers.get("origin")
        if origin is not None and (
            request.url.path.startswith("/scribe/") or origin.removesuffix("/") not in origins
        ):
            return error(403, "browser_request", BROWSER_MESSAGE)
        # Only the loopback listener: HTTPS (LAN) needs the key on every
        # request, and clients reach it by names the certificate may not list.
        if request.url.scheme == "http" and request.url.hostname not in LOOPBACK_HOSTS:
            return error(403, "invalid_host", HOST_MESSAGE)
        return await call_next(request)

    if origins:
        # Outermost, so preflight OPTIONS requests are answered here.
        app.add_middleware(
            CORSMiddleware, allow_origins=sorted(origins), allow_methods=["*"], allow_headers=["*"]
        )

    @app.exception_handler(ScribeError)
    async def scribe_error(_request: Request, e: ScribeError):
        return error(e.status, e.code, e.message)

    # Before the /v1 catch-all; outside its tree anyway.
    app.include_router(scribe_api.router(dictate, app.state.jobs))

    # Declared before the catch-all so they never start the engine.
    @app.get("/health", responses={200: {"model": schemas.Health}, "default": {"model": schemas.ErrorBody}})
    def health():
        """Whether the server is up, and its engines: `engine` sums them up,
        `engines` lists each. Never starts one."""
        engines = [
            {key: row[key] for key in ("model", "roles", "state", "pinned", "memory_bytes")}
            for row in pool.snapshot()
        ]
        return {"status": "ok", "engine": pool.state, "engines": engines}

    def model_entry(model_id: str, repo: str | None) -> dict:
        return {
            "id": model_id,
            "object": "model",
            "model": repo,
            "downloaded": bool(repo) and models.is_downloaded(repo),
        }

    @app.get("/v1/models", responses={200: {"model": schemas.ModelList}, "default": {"model": schemas.ErrorBody}})
    def list_models():
        """The enabled roles, each with its assigned model and whether that
        model is downloaded."""
        roles = [role for role in models.ROLES if models.endpoint_enabled(role)]
        return {"object": "list", "data": [model_entry(role, models.assigned(role)) for role in roles]}

    @app.get("/v1/models/{model_id:path}", responses={200: {"model": schemas.ModelEntry}, "default": {"model": schemas.ErrorBody}})
    def get_model(model_id: str):
        """One role (`chat`, `stt`, `tts`) with its assigned model, or a model
        repo (`org/name`) with whether it is downloaded."""
        if model_id in models.ROLES:
            if not models.endpoint_enabled(model_id):
                return disabled(model_id)
            return model_entry(model_id, models.assigned(model_id))
        if "/" in model_id:
            # A concrete repo: passthrough requests may name one.
            return model_entry(model_id, model_id)
        return error(404, "model_not_found", f"{model_id!r} is neither a role ({', '.join(models.ROLES)}) nor a model repo.")

    @app.get("/v1/audio/voices", responses={200: {"model": schemas.Voices}, "default": {"model": schemas.ErrorBody}})
    def list_voices(language: str | None = None):
        """Known voices of the assigned `tts` model, optionally for one
        `language` (such as `en` or `en-GB`)."""
        if not models.endpoint_enabled("tts"):
            return disabled("tts")
        return {"voices": models.voices(models.assigned("tts"), language)}

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
    async def proxy(path: str, request: Request):
        endpoint = ENDPOINT_PATHS.get(path.strip("/"))
        if endpoint is not None and not models.endpoint_enabled(endpoint):
            return disabled(endpoint)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQUEST_HEADERS}
        content_type = request.headers.get("content-type", "")
        send_kwargs: dict = {}
        # The request's model before and after a role is swapped for its repo.
        requested = resolved = None
        received = time.monotonic()
        stats_path = path.strip("/")
        recorded = stats_path in STATS_PATHS
        # Serving-stats figures known before sending (#168).
        audio_s = input_chars = None
        # Whether the gateway asked for the usage event the client didn't.
        strip_usage = False

        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            data: dict[str, list[str]] = {}
            files: list = []
            for key, value in form.multi_items():
                if isinstance(value, str):
                    data.setdefault(key, []).append(value)
                else:
                    files.append((key, (value.filename, await value.read(), value.content_type)))
            # No `model`: a role endpoint uses its role's (#165).
            requested = data["model"][0] if "model" in data else endpoint
            if requested is None:
                return error(400, "model_required", MODEL_REQUIRED)
            model, failure = await asyncio.to_thread(resolve_model, requested, scribe_api.is_remote(request))
            if failure:
                return failure
            data["model"] = [model]
            resolved = model
            if recorded and endpoint == "stt" and files:
                _key, (filename, audio, _type) = files[0]
                suffix = Path(filename or "").suffix
                audio_s = await asyncio.to_thread(audio_decode.probe_duration_bytes, audio, suffix)
            # httpx writes the content type with a fresh boundary.
            headers.pop("content-type", None)
            send_kwargs = {"data": data, "files": files or None}
        else:
            body = await request.body()
            if content_type.startswith("application/json") and body:
                try:
                    payload = json.loads(body)
                except ValueError:
                    payload = None
                changed = False
                if isinstance(payload, dict):
                    # No `model`: a role endpoint uses its role's (#165).
                    requested = payload["model"] if "model" in payload else endpoint
                    if requested is None:
                        return error(400, "model_required", MODEL_REQUIRED)
                    model, failure = await asyncio.to_thread(resolve_model, requested, scribe_api.is_remote(request))
                    if failure:
                        return failure
                    resolved = model
                    if (
                        isinstance(model, str)
                        and structured_output_requested(payload)
                        and await asyncio.to_thread(models.active_drafter, model)
                    ):
                        return drafting_refusal(model)
                    changed = model != payload.get("model")
                    payload["model"] = model
                    if isinstance(model, str) and stats_path in SAMPLING_PATHS:
                        defaults = await asyncio.to_thread(models.effective_sampling, model)
                        changed = apply_sampling_defaults(path, payload, defaults) or changed
                    changed = apply_seed(path, payload) or changed
                if isinstance(payload, dict) and stats_path in SAMPLING_PATHS and payload.get("stream") is True:
                    # mlx_vlm sends usage on a stream only when asked; the
                    # gateway asks and hides the event from a client that didn't.
                    options = payload.get("stream_options")
                    options = options if isinstance(options, dict) else {}
                    if options.get("include_usage") is not True:
                        payload["stream_options"] = {**options, "include_usage": True}
                        strip_usage = changed = True
                if isinstance(payload, dict) and endpoint == "tts" and isinstance(payload.get("input"), str):
                    input_chars = len(payload["input"])
                if changed:
                    body = json.dumps(payload).encode()
            send_kwargs = {"content": body}
        if not isinstance(resolved, str):
            # No JSON or form body to read a model from (#165).
            return error(400, "model_required", MODEL_REQUIRED)

        # The role this request loads its model as (the toast's role).
        role = await asyncio.to_thread(load_role, endpoint, requested, resolved)
        try:
            pending = await asyncio.to_thread(pool.route, resolved, role, CLIENT)
        except QueueFull as e:
            return error(429, "queue_full", e.message, QUEUE_RETRY_AFTER)
        except MemoryBusy as e:
            return error(503, "memory_busy", e.message, MEMORY_RETRY_AFTER)
        except MemoryNever as e:
            return error(507, "memory_guard", e.message)

        lease = None
        finished = False
        try:
            try:
                lease = await asyncio.get_running_loop().run_in_executor(waiters, pending.wait)
            except asyncio.CancelledError:
                pending.cancel()
                raise
            except EngineStartError as e:
                return error(502, "engine_start_failed", e.message)
            except PoolError as e:
                return error(502, "engine_start_failed", e.message)
            base_url = lease.base_url

            client: httpx.AsyncClient = request.app.state.client
            upstream_request = client.build_request(
                request.method,
                f"{base_url}/v1/{path}",
                params=request.query_params.multi_items(),
                headers=headers,
                **send_kwargs,
            )
            sent = time.monotonic()
            try:
                upstream = await client.send(upstream_request, stream=True)
            except httpx.HTTPError as e:
                return error(502, "engine_unavailable", f"The model engine didn't respond: {e}")
            # The headers end the load; a first load answering >= 400 stops
            # the engine when the lease is released (#165).
            lease.load_done(upstream.status_code < 400)

            upstream_type = upstream.headers.get("content-type", "")
            tap = None
            if recorded and endpoint == "chat":
                if upstream_type.startswith("text/event-stream"):
                    tap = stats.SSEUsageTap(strip_usage=strip_usage, started=sent)
                elif upstream_type.startswith("application/json"):
                    tap = stats.JSONUsageTap()

            async def relay():
                try:
                    async for chunk in upstream.aiter_raw():
                        out = tap.feed(chunk) if tap is not None else chunk
                        if out:
                            yield out
                    if tap is not None:
                        rest = tap.finish()
                        if rest:
                            yield rest
                finally:
                    await upstream.aclose()
                    lease.release()
                    if recorded:
                        record = {
                            "ts": time.time(),
                            "client": stats.client_name(request.headers),
                            "remote": scribe_api.is_remote(request),
                            "role": endpoint,
                            "model": resolved if isinstance(resolved, str) else stats_model(requested),
                            "endpoint": stats_path,
                            "status": upstream.status_code,
                            "elapsed_s": round(time.monotonic() - received, 3),
                        }
                        if endpoint == "chat":
                            usage = getattr(tap, "usage", None)
                            record.update(stats.usage_figures(usage, getattr(tap, "timings", None)))
                            record["ttft_s"] = getattr(tap, "ttft_s", None)
                        elif endpoint == "stt":
                            record["audio_s"] = audio_s
                        elif endpoint == "tts":
                            record["input_chars"] = input_chars
                        await asyncio.to_thread(stats.record_safely, record)

            response_headers = {}
            if "content-type" in upstream.headers:
                response_headers["content-type"] = upstream.headers["content-type"]
            finished = True  # relay() releases the lease when the stream ends
            return StreamingResponse(relay(), status_code=upstream.status_code, headers=response_headers)
        finally:
            # Every other exit, cancellation included.
            if lease is not None and not finished:
                lease.release()

    return app


class Gateway:
    """The gateway server, serving from an engine pool it's handed (the
    app's ServerController owns it, #196, so Scribe's own cleanup engine
    outlives a gateway stop or restart).

    It always serves plain HTTP on 127.0.0.1 for this Mac's apps. With LAN
    access on it also serves HTTPS on every IPv4 interface at `lan_port`,
    with a certificate from certificate.py, advertised over Bonjour (#133).
    Both listeners share one app, so the API key and endpoint switches apply
    to both.

    The pool's owner calls `engines_changed()` from its on_change, so
    server.json's engine pids stay current. on_change(engine_state) fires
    from any thread when pinning a role changes or fails; the caller
    marshals it to its UI thread. `dictate` is the app's dictation hook for
    /scribe/v1/dictations (None: not hosted by the app).
    """

    def __init__(
        self,
        pool: Pool,
        on_change: Callable[[str], None] | None = None,
        dictate: Callable | None = None,
    ) -> None:
        self.on_change = on_change
        self.dictate = dictate
        self.pool = pool
        # role -> why pinning its model at start failed (#165).
        self.pin_errors: dict[str, str] = {}
        self.port: int | None = None
        self.lan_port: int | None = None
        self.lan = False
        self.lan_pin: str | None = None
        self._lan_urls: list[str] = []
        self._app: FastAPI | None = None
        self._servers: list[uvicorn.Server] = []
        self._thread: threading.Thread | None = None
        self._advertiser = bonjour.Advertiser()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def url(self) -> str | None:
        return f"http://127.0.0.1:{self.port}" if self.port else None

    @property
    def lan_urls(self) -> list[str]:
        """The HTTPS URLs other devices use; empty unless running with LAN access."""
        return list(self._lan_urls) if self.running and self.lan else []

    def set_api_key(self, key: str) -> None:
        """Swap the key without a restart; the middleware reads it per request."""
        if self._app is not None and self.lan:
            self._app.state.api_key = key
            if self.running:
                self._write_discovery()

    def engines_changed(self) -> None:
        """An engine started, stopped or left: rewrite server.json's pids."""
        if self.running:
            self._write_discovery()

    @staticmethod
    def _loopback_taken(port: int) -> bool:
        """Whether something already listens on 127.0.0.1:`port`. With
        SO_REUSEADDR, macOS lets a 0.0.0.0 bind share a port another process
        holds on 127.0.0.1, and a 127.0.0.1 bind share one held on 0.0.0.0
        (the other build's gateway, with or without LAN access); clients
        would then reach the wrong server, so every bind checks first."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            return probe.connect_ex(("127.0.0.1", port)) == 0

    def _bind(self, wanted: int, host: str) -> socket.socket:
        for port in (wanted, 0):
            if port and self._loopback_taken(port):
                log.warning("model server: port %d in use on this Mac, using a free port", port)
                continue
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError as e:
                sock.close()
                if port == 0:
                    raise
                log.warning("model server: port %d unavailable (%s), using a free port", wanted, e)
                continue
            return sock
        raise AssertionError("unreachable")

    def _write_discovery(self) -> None:
        if self.lan and self._app is not None:
            discovery.write(
                self.url,
                self.pool.pids(),
                api_key=self._app.state.api_key,
                lan_urls=self._lan_urls,
                lan_pin=self.lan_pin,
            )
        else:
            discovery.write(self.url, self.pool.pids())

    def _lan_listener(self) -> tuple[socket.socket, uvicorn.Config]:
        """Bind the HTTPS socket and set up its certificate. Raises OSError."""
        sock = self._bind(models.lan_port(), "0.0.0.0")
        try:
            from snoozy_scribe.server import certificate

            names, ips = discovery.lan_hosts()
            # The CA can't vouch for a public address, so the certificate
            # leaves it out; don't offer a URL for it either.
            for ip in ips:
                if not certificate.permitted_ip(ip):
                    log.warning("model server: not offering %s to other devices: not a private address", ip)
            hosts = (names, [ip for ip in ips if certificate.permitted_ip(ip)])
            cert, key = certificate.ensure(*hosts)
            self.lan_pin = certificate.pin()
        except Exception as e:
            sock.close()
            log.exception("model server: couldn't set up the HTTPS certificate")
            raise OSError(f"couldn't set up the HTTPS certificate: {e}") from e
        self.lan_port = sock.getsockname()[1]
        self._lan_urls = discovery.lan_urls(self.lan_port, hosts)
        config = uvicorn.Config(
            self._app,
            log_level="warning",
            timeout_graceful_shutdown=3,
            proxy_headers=False,
            # The loopback server owns the app's lifespan (its httpx client).
            lifespan="off",
            ssl_certfile=str(cert),
            ssl_keyfile=str(key),
        )
        # Swap in a context truststore can't break; serve() skips load() once loaded.
        config.load()
        config.ssl = certificate.server_context(cert, key)
        return sock, config

    def start(self) -> str:
        """Start serving on a background thread; returns the local base URL."""
        if self.running:
            return self.url
        discovery.clear_stale()
        self.lan = models.lan_access()
        self._app = create_app(
            self.pool,
            self.dictate,
            models.ensure_api_key() if self.lan else None,
            models.allowed_origins(),
        )
        sock = self._bind(models.port(), "127.0.0.1")
        self.port = sock.getsockname()[1]
        listeners = [
            # proxy_headers off: nothing fronts this server, and uvicorn would
            # otherwise trust X-Forwarded-Proto/-For from 127.0.0.1, letting a
            # DNS-rebinding page fake `https` past the Host check (and spoof
            # the peer address is_remote reads).
            (
                sock,
                uvicorn.Config(self._app, log_level="warning", timeout_graceful_shutdown=3, proxy_headers=False),
            ),
        ]
        if self.lan:
            try:
                listeners.append(self._lan_listener())
            except OSError:
                sock.close()
                self.port = None
                raise
        self._servers = [uvicorn.Server(config) for _sock, config in listeners]
        socks = [sock for sock, _config in listeners]
        self._thread = threading.Thread(
            target=self._serve, args=(self._servers, socks), name="model-gateway", daemon=True
        )
        self._thread.start()
        self._write_discovery()
        if self.lan:
            self._advertiser.start(
                self.lan_port, {"version": str(discovery.DISCOVERY_VERSION), "tls": "1", "pin": self.lan_pin}
            )
            log.info("model server: gateway listening on %s and %s", self.url, ", ".join(self._lan_urls))
        else:
            log.info("model server: gateway listening on %s", self.url)
        threading.Thread(target=self.pin_roles, name="model-pin", daemon=True).start()
        return self.url

    def pin_roles(self) -> None:
        """Pin each pinned role's downloaded model (#165), and stop keeping
        loaded any pinned model no role pins any more (Scribe's own pin is
        never touched). Blocks (warm-ups); failures are logged and kept in
        `pin_errors`, and the gateway still serves."""
        wanted: dict[str, str] = {}
        for role in models.ROLES:
            repo = models.assigned(role)
            if models.role_pinned(role) and repo and models.is_downloaded(repo):
                wanted.setdefault(repo, role)
        for repo in set(self.pool.pinned()) - set(wanted):
            if set(self.pool.owners(repo)) - set(SCRIBE_OWNERS):
                self.pool.unpin(repo)
        for role in models.ROLES:
            if not models.role_pinned(role):
                self.pin_errors.pop(role, None)
        running = {row["model"] for row in self.pool.snapshot()}
        for repo, role in wanted.items():
            if role in self.pool.owners(repo) and repo in running:
                continue
            try:
                self.pool.pin(repo, role)
                self.pin_errors.pop(role, None)
            except (PoolError, EngineStartError) as e:
                log.warning("model server: couldn't keep %s loaded for %s: %s", repo, role, e.message)
                self.pin_errors[role] = e.message
            if self.on_change is not None:
                self.on_change(self.pool.state)

    @staticmethod
    def _serve(servers: list[uvicorn.Server], socks: list[socket.socket]) -> None:
        async def serve_all() -> None:
            await asyncio.gather(*(server.serve(sockets=[sock]) for server, sock in zip(servers, socks)))

        try:
            asyncio.run(serve_all())
        except BaseException:
            log.exception("model server: gateway stopped with an error")
        finally:
            for sock in socks:
                sock.close()

    def stop(self) -> None:
        """Stop serving, stop every engine but Scribe's own and remove
        server.json. Idempotent."""
        servers, thread = self._servers, self._thread
        self._servers, self._thread = [], None
        self._advertiser.stop()
        for server in servers:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5)
        self.pool.stop_all_but_scribe()
        discovery.remove()
        if servers:
            log.info("model server: gateway stopped")
        self.port = self.lan_port = None
