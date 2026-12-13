"""The `language` field of POST /scribe/v1/dictations (#145): passed through
to the app's dictation, and a code the app rejects answers 400."""

import concurrent.futures

from fastapi.testclient import TestClient

from snoozy_scribe.server.engine import Engine
from snoozy_scribe.server.errors import BadLanguage
from snoozy_scribe.server.gateway import create_app


def dictate_with(calls: list, error: Exception | None = None):
    def dictate(path, context, cleanup, language, client):
        calls.append(language)
        future = concurrent.futures.Future()
        if error is None:
            future.set_result({"raw": "hallo", "clean": "Hallo.", "used_fallback": False})
        else:
            future.set_exception(error)
        return future

    return dictate


def post(dictate, **data):
    client = TestClient(create_app(Engine(), dictate, api_key=None), base_url="http://127.0.0.1")
    return client.post("/scribe/v1/dictations", data=data, files={"file": ("clip.wav", b"RIFF", "audio/wav")})


def test_language_omitted_keeps_configured():
    calls = []
    assert post(dictate_with(calls)).status_code == 200
    assert calls == [None]


def test_language_passed_through_lowercased():
    calls = []
    assert post(dictate_with(calls), language="DE").status_code == 200
    assert post(dictate_with(calls), language="auto").status_code == 200
    assert calls == ["de", "auto"]


def test_unknown_language_is_bad_request():
    response = post(dictate_with([], BadLanguage("`language` must be `auto` or a Whisper language code")), language="xx")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_client_name_reaches_the_dictation_hook():
    clients = []

    def dictate(path, context, cleanup, language, client):
        clients.append(client)
        future = concurrent.futures.Future()
        future.set_result({"raw": "", "clean": "", "used_fallback": False})
        return future

    client = TestClient(create_app(Engine(), dictate, api_key=None), base_url="http://127.0.0.1")
    client.post(
        "/scribe/v1/dictations",
        files={"file": ("clip.wav", b"RIFF", "audio/wav")},
        headers={"X-Scribe-Client": "Wordsmith"},
    )
    assert clients == ["Wordsmith"]
