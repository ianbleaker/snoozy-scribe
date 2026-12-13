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
