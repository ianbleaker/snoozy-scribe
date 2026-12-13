"""Per-role idle unload (#164): engine.idle_action's rule, the warm-up
request builders, and a restart that keeps the roles still in use."""

from snoozy_scribe.server.engine import idle_action

CHAT_STT = {"chat", "stt"}


def act(loaded=CHAT_STT, last=None, active=None, timeouts=None, engine_last=0.0, default=600.0, now=1000.0):
    return idle_action(now, set(loaded), last or {}, active or {}, timeouts or {}, engine_last, default)


def test_nothing_expired():
    assert act(last={"chat": 900, "stt": 900}, timeouts={"chat": 600, "stt": 600}) == ("none", set())


def test_all_expired_stops():
    assert act(last={"chat": 100, "stt": 200}, timeouts={"chat": 600, "stt": 600}) == ("stop", set())


def test_partial_expiry_restarts_keeping_the_rest():
    result = act(loaded={"chat", "stt", "tts"}, last={"chat": 100, "stt": 900, "tts": 100}, timeouts={"chat": 600, "stt": 600, "tts": 600})
    assert result == ("restart", {"stt"})


def test_partial_expiry_waits_for_requests_in_flight():
    assert act(last={"chat": 100, "stt": 990}, active={"stt": 1}, timeouts={"chat": 600, "stt": 600}) == ("none", set())
    # An unknown-role request counts too.
    assert act(last={"chat": 100, "stt": 990}, active={None: 1}, timeouts={"chat": 600, "stt": 600}) == ("none", set())


def test_role_in_flight_never_expires():
    assert act(loaded={"chat"}, last={"chat": 0}, active={"chat": 2}, timeouts={"chat": 60}) == ("none", set())


def test_never_timeout_never_expires():
    assert act(last={"chat": 0, "stt": 0}, timeouts={"chat": None, "stt": 60}) == ("restart", {"chat"})
    assert act(loaded={"chat"}, last={"chat": 0}, timeouts={"chat": None}, now=1e9) == ("none", set())


def test_role_without_last_use_uses_the_engine_clock():
    assert act(loaded={"chat"}, engine_last=900, timeouts={"chat": 600}) == ("none", set())
    assert act(loaded={"chat"}, engine_last=100, timeouts={"chat": 600}) == ("stop", set())


def test_no_roles_loaded_engine_idle_past_default_stops():
    assert act(loaded=set(), engine_last=100, default=600) == ("stop", set())
    assert act(loaded=set(), engine_last=900, default=600) == ("none", set())


def test_no_roles_loaded_and_no_default_does_nothing():
    assert act(loaded=set(), engine_last=0, default=None) == ("none", set())


# --- warm-up builders -------------------------------------------------------

import io  # noqa: E402
import wave  # noqa: E402

from snoozy_scribe.server import engine as engine_module, models  # noqa: E402
from snoozy_scribe.server.engine import Engine, silent_wav, warmup_request  # noqa: E402


def test_silent_wav_is_half_a_second_of_16k_mono():
    with wave.open(io.BytesIO(silent_wav()), "rb") as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 16000)
        assert clip.getnframes() == 8000
        assert set(clip.readframes(8000)) == {0}


def test_warmup_requests():
    chat = warmup_request("chat", "org/chat", [])
    assert chat == {
        "method": "POST",
        "path": "/v1/chat/completions",
        "json": {"model": "org/chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
    }
    stt = warmup_request("stt", "org/stt", [])
    assert stt["path"] == "/v1/audio/transcriptions" and stt["data"] == {"model": "org/stt"}
    name, data, content_type = stt["files"]["file"]
    assert data == silent_wav() and content_type == "audio/wav"
    assert warmup_request("tts", "org/tts", ["casual_male", "x"])["json"] == {
        "model": "org/tts",
        "input": "Hi",
        "voice": "casual_male",
    }
    assert "voice" not in warmup_request("tts", "org/tts", [])["json"]


# --- restart ----------------------------------------------------------------


def test_partial_expiry_restarts_and_warms_only_the_kept_role(monkeypatch):
    engine = Engine()
    stops, warmups, spawns = [], [], []
    real_stop = engine.stop
    monkeypatch.setattr(engine, "stop", lambda: (stops.append(1), real_stop()))
    monkeypatch.setattr(engine, "_check_memory", lambda: None)
    monkeypatch.setattr(engine, "_start_idle_watcher", lambda: None)

    def spawn(timeout):
        spawns.append(1)
        engine._base_url = "http://engine.test"
        return engine._base_url

    monkeypatch.setattr(engine, "_spawn", spawn)
    monkeypatch.setattr(engine, "_send_warmup", lambda base, request: warmups.append((base, request)) or True)
    monkeypatch.setattr(models, "role_idle_timeout", {"chat": 60.0, "stt": None}.get)
    monkeypatch.setattr(models, "idle_minutes", lambda: 10)

    engine._set_state("running")
    engine._loaded.update(chat="org/chat", stt="org/stt")
    now = engine_module.time.monotonic()
    engine._role_last_used.update(chat=now - 120, stt=now - 30)

    engine._idle_tick()

    assert len(stops) == 1 and len(spawns) == 1
    assert [request["json"]["model"] if "json" in request else request["data"]["model"] for _b, request in warmups] == ["org/stt"]
    assert engine._loaded == {"stt": "org/stt"}
    # The kept role's own idle clock carries over the restart.
    assert engine._role_last_used["stt"] == now - 30
    assert engine.state == "running"


def test_request_in_flight_holds_the_restart(monkeypatch):
    engine = Engine()
    monkeypatch.setattr(engine, "stop", lambda: (_ for _ in ()).throw(AssertionError("stopped")))
    monkeypatch.setattr(models, "role_idle_timeout", {"chat": 60.0, "stt": None}.get)
    monkeypatch.setattr(models, "idle_minutes", lambda: 10)
    engine._set_state("running")
    engine._loaded.update(chat="org/chat", stt="org/stt")
    engine.begin_request("stt")
    engine._role_last_used["chat"] = engine_module.time.monotonic() - 120
    engine._idle_tick()
    engine.end_request("stt")
    assert engine._role_active == {}


def test_unknown_role_request_touches_every_loaded_role():
    engine = Engine()
    engine._loaded.update(chat="org/chat", stt="org/stt")
    engine.begin_request()
    assert engine._role_active == {None: 1}
    assert set(engine._role_last_used) == {"chat", "stt"}
    engine.end_request()
    assert engine._role_active == {}
