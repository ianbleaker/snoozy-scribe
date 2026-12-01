"""The localhost gateway other apps call: an OpenAI-compatible API on
127.0.0.1 that maps roles to models and proxies to the engine child.

Clients find it through `<USER_DIR>/server.json` (falling back to the fixed
port). A request's `model` may be a role (`chat`, `stt`, `tts`), which the
gateway swaps for the assigned model, or anything else, which passes through.
The first proxied request starts the engine; responses stream back chunk by
chunk, so SSE chat and streamed audio pass through as they arrive.

FastAPI under uvicorn, on a daemon thread with its own event loop. It never
imports MLX. See docs/model-server.md for the client-facing contract.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from snoozy_scribe import paths
from snoozy_scribe.server import models
from snoozy_scribe.server.engine import Engine, EngineStartError, MemoryGuardError, kill_stale

log = logging.getLogger(__name__)
# httpx logs every proxied request at INFO, which would flood the app log.
logging.getLogger("httpx").setLevel(logging.WARNING)

DISCOVERY_PATH = paths.USER_DIR / "server.json"
DISCOVERY_VERSION = 1
# Request headers not forwarded: httpx sets host and length itself, and
# without accept-encoding the engine answers uncompressed, so bytes pass
# through untouched.
DROP_REQUEST_HEADERS = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding"}


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def resolve_model(value: object) -> tuple[object, JSONResponse | None]:
    """Swap a role for its assigned model and check that model is downloaded.

    Returns (model to send, error response or None). A non-role value passes
    through unchanged, but if it names a Hub repo it must be cached too: the
    gateway never lets a request trigger a download.
    """
    if not isinstance(value, str):
        return value, None
    if value in models.ROLES:
        repo = models.assigned(value)
        if not repo:
            return value, error(503, "role_unassigned", f"No model is assigned to the {value!r} role.")
    else:
        repo = value
        if "/" not in repo or Path(repo).expanduser().exists():
            return value, None
    if not models.is_downloaded(repo):
        return repo, error(
            503,
            "model_not_downloaded",
            f"{repo} isn't downloaded. Download it first (`hf download {repo}`); "
            "the server never downloads models itself.",
        )
    return repo, None


def create_app(engine: Engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # No overall timeout: the first request waits on the model load.
        app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
        try:
            yield
        finally:
            await app.state.client.aclose()

    app = FastAPI(title="snoozy-scribe model server", lifespan=lifespan, docs_url=None, redoc_url=None)

    # Declared before the catch-all so they never start the engine.
    @app.get("/health")
    def health():
        return {"status": "ok", "engine": engine.state}

    @app.get("/v1/models")
    def list_models():
        entries = []
        for role in models.ROLES:
            repo = models.assigned(role)
            entries.append(
                {
                    "id": role,
                    "object": "model",
                    "model": repo,
                    "downloaded": bool(repo) and models.is_downloaded(repo),
                }
            )
        return {"object": "list", "data": entries}

    @app.get("/v1/audio/voices")
    def list_voices(language: str | None = None):
        return {"voices": models.voices(models.assigned("tts"), language)}

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy(path: str, request: Request):
        headers = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQUEST_HEADERS}
        content_type = request.headers.get("content-type", "")
        send_kwargs: dict = {}

        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            data: dict[str, list[str]] = {}
            files: list = []
            for key, value in form.multi_items():
                if isinstance(value, str):
                    data.setdefault(key, []).append(value)
                else:
                    files.append((key, (value.filename, await value.read(), value.content_type)))
            if "model" in data:
                model, failure = await asyncio.to_thread(resolve_model, data["model"][0])
                if failure:
                    return failure
                data["model"] = [model]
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
                if isinstance(payload, dict) and "model" in payload:
                    model, failure = await asyncio.to_thread(resolve_model, payload["model"])
                    if failure:
                        return failure
                    if model != payload["model"]:
                        payload["model"] = model
                        body = json.dumps(payload).encode()
            send_kwargs = {"content": body}

        engine.begin_request()
        finished = False
        try:
            try:
                base_url = await asyncio.to_thread(engine.ensure_running)
            except MemoryGuardError as e:
                return error(507, "memory_guard", e.message)
            except EngineStartError as e:
                return error(502, "engine_start_failed", e.message)

            client: httpx.AsyncClient = request.app.state.client
            upstream_request = client.build_request(
                request.method,
                f"{base_url}/v1/{path}",
                params=request.query_params.multi_items(),
                headers=headers,
                **send_kwargs,
            )
            try:
                upstream = await client.send(upstream_request, stream=True)
            except httpx.HTTPError as e:
                return error(502, "engine_unavailable", f"The model engine didn't respond: {e}")

            async def relay():
                try:
                    async for chunk in upstream.aiter_raw():
                        yield chunk
                finally:
                    await upstream.aclose()
                    engine.end_request()

            response_headers = {}
            if "content-type" in upstream.headers:
                response_headers["content-type"] = upstream.headers["content-type"]
            finished = True  # relay() ends the request when the stream does
            return StreamingResponse(relay(), status_code=upstream.status_code, headers=response_headers)
        finally:
            if not finished:
                engine.end_request()

    return app


class Gateway:
    """The gateway server plus the engine it owns.

    on_change(engine_state) fires from any thread when the engine starts or
    stops; the caller marshals it to its UI thread.
    """

    def __init__(self, on_change: Callable[[str], None] | None = None) -> None:
        self.on_change = on_change
        self.engine = Engine(on_change=self._engine_changed)
        self.port: int | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def url(self) -> str | None:
        return f"http://127.0.0.1:{self.port}" if self.port else None

    def _engine_changed(self, state: str) -> None:
        if self.running:
            self._write_discovery()
        if self.on_change is not None:
            self.on_change(state)

    def _bind(self) -> socket.socket:
        wanted = models.port()
        for port in (wanted, 0):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as e:
                sock.close()
                if port == 0:
                    raise
                log.warning("model server: port %d unavailable (%s), using a free port", wanted, e)
                continue
            return sock
        raise AssertionError("unreachable")

    def _write_discovery(self) -> None:
        info = {"version": DISCOVERY_VERSION, "url": self.url, "pid": os.getpid(), "engine_pid": self.engine.pid}
        DISCOVERY_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = DISCOVERY_PATH.with_name(f".{DISCOVERY_PATH.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(info, indent=2) + "\n")
        tmp.replace(DISCOVERY_PATH)

    def _kill_stale_engine(self) -> None:
        try:
            info = json.loads(DISCOVERY_PATH.read_text())
        except (OSError, ValueError):
            return
        pid = info.get("engine_pid") if isinstance(info, dict) else None
        if isinstance(pid, int) and pid != self.engine.pid:
            kill_stale(pid)

    def start(self) -> str:
        """Start serving on a background thread; returns the base URL."""
        if self.running:
            return self.url
        self._kill_stale_engine()
        sock = self._bind()
        self.port = sock.getsockname()[1]
        config = uvicorn.Config(
            create_app(self.engine),
            log_level="warning",
            timeout_graceful_shutdown=3,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._serve, args=(self._server, sock), name="model-gateway", daemon=True
        )
        self._thread.start()
        self._write_discovery()
        log.info("model server: gateway listening on %s", self.url)
        return self.url

    def _serve(self, server: uvicorn.Server, sock: socket.socket) -> None:
        try:
            server.run(sockets=[sock])
        except BaseException:
            log.exception("model server: gateway stopped with an error")
        finally:
            sock.close()

    def stop(self) -> None:
        """Stop serving, stop the engine and remove server.json. Idempotent."""
        server, thread = self._server, self._thread
        self._server = self._thread = None
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5)
        self.engine.shutdown()
        try:
            DISCOVERY_PATH.unlink()
        except FileNotFoundError:
            pass
        if server is not None:
            log.info("model server: gateway stopped")
        self.port = None
