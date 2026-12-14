"""The dictation Cleaner on a pool engine (#196): the guard, the reply cap,
and CleanupUnavailable when the engine can't run. No engine child: a fake
pool and httpx.MockTransport."""

import httpx
import pytest

from snoozy_scribe.dictation.cleanup import Cleaner, CleanupUnavailable, guard_fails
from snoozy_scribe.server.engine import EngineStartError
from snoozy_scribe.server.pool import PoolError


def test_guard_passes_a_light_edit():
    assert not guard_fails("so um i think we should go", "So I think we should go.")


def test_guard_fails_an_answer():
    assert guard_fails("what is the capital of france", "The capital of France is Paris, a city on the Seine.")


def test_guard_empty_needs_three_words():
    assert not guard_fails("um uh", "EMPTY")
    assert guard_fails("this is real speech", "EMPTY")


def test_guard_fails_a_long_reply():
    assert guard_fails("hi", "hi " * 40)


class Lease:
    base_url = "http://engine.test"

    def load_done(self, ok):
        pass

    def release(self):
        pass


class Pool:
    def __init__(self, error=None):
        self.error = error

    def acquire(self, model, role, priority):
        if self.error is not None:
            raise self.error
        return Lease()


def cleaner(reply=None, status=200, error=None, sent=None):
    def handler(request):
        if sent is not None:
            sent.append(httpx.Response(200, content=request.content).json())
        return httpx.Response(status, json=reply or {"choices": [{"message": {"content": "So I think so."}}]})

    return Cleaner(Pool(error), "org/model", transport=httpx.MockTransport(handler))


def test_clean_uses_the_character_estimate():
    sent = []
    raw = "so um i think so"
    assert cleaner(sent=sent).clean(raw, []) == ("So I think so.", False)
    assert sent[0]["max_tokens"] == len(raw) // 2 + 64


@pytest.mark.parametrize(
    "error", [PoolError("busy"), EngineStartError("no engine")], ids=["pool", "engine-start"]
)
def test_engine_failures_are_unavailable(error):
    with pytest.raises(CleanupUnavailable):
        cleaner(error=error).clean("hello there friend", [])


def test_error_reply_is_unavailable():
    with pytest.raises(CleanupUnavailable):
        cleaner(reply={"error": "x"}, status=500).clean("hello there friend", [])


def test_warm_up_swallows_unavailable():
    cleaner(error=PoolError("busy")).warm_up()
