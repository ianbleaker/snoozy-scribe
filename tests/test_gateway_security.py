"""The gateway's browser, Host and model-path rules (#138). In-process via
TestClient; no request here reaches engine.ensure_running."""

import pytest
from fastapi.testclient import TestClient

from snoozy_scribe.server.engine import Engine
from snoozy_scribe.server.gateway import create_app, resolve_model

ALLOWED = "http://localhost:3000"
EVIL = "https://evil.example"


def client(base_url: str = "http://127.0.0.1") -> TestClient:
    return TestClient(create_app(Engine(), None, api_key=None, allowed_origins=[ALLOWED + "/"]), base_url=base_url)


def code(response) -> str | None:
    try:
        return response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return None


@pytest.fixture
def local():
    return client()


def test_foreign_origin_refused(local):
    response = local.get("/health", headers={"Origin": EVIL})
    assert response.status_code == 403
    assert code(response) == "browser_request"


def test_foreign_origin_refused_on_simple_multipart_post(local):
    response = local.post(
        "/v1/audio/transcriptions",
        headers={"Origin": EVIL},
        data={"model": "stt"},
        files={"file": ("clip.wav", b"RIFF", "audio/wav")},
    )
    assert response.status_code == 403
    assert code(response) == "browser_request"


def test_foreign_host_refused(local):
    response = local.get("/health", headers={"Host": "evil.example"})
    assert response.status_code == 403
    assert code(response) == "invalid_host"


@pytest.mark.parametrize("host", ["localhost:52710", "127.0.0.1", "[::1]:52710"])
def test_loopback_host_accepted(local, host):
    assert local.get("/health", headers={"Host": host}).status_code == 200


def test_allowed_origin_gets_cors(local):
    response = local.get("/health", headers={"Origin": ALLOWED})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED


def test_allowed_origin_still_refused_on_scribe(local):
    response = local.post(
        "/scribe/v1/dictations",
        headers={"Origin": ALLOWED},
        files={"file": ("clip.wav", b"RIFF", "audio/wav")},
    )
    assert response.status_code == 403
    assert code(response) == "browser_request"


def test_allowed_origin_preflight(local):
    response = local.options(
        "/v1/chat/completions",
        headers={
            "Origin": ALLOWED,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED


def test_local_path_model_only_from_this_mac(tmp_path):
    _model, failure = resolve_model(str(tmp_path), remote=True)
    assert failure is not None and failure.status_code == 403
    assert b'"path_not_allowed"' in failure.body
    assert resolve_model(str(tmp_path), remote=False) == (str(tmp_path), None)


def test_https_listener_skips_host_check():
    response = client("https://192.168.1.5:52711").get("/health", headers={"Host": "192.168.1.5"})
    assert code(response) != "invalid_host"
