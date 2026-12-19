"""LocalLLM as a chat-completions client to a pool engine (#196), with a fake
pool and httpx.MockTransport (no engine child): the request it sends, the
stats mapping, think stripping, the lease's load and release, and the
max-tokens estimate."""

from __future__ import annotations

import shutil
import tempfile
import time

import httpx
import pytest

from snoozy_scribe import local_llm
from snoozy_scribe.local_llm import LocalLLM, max_tokens_for, stats_from_reply
from snoozy_scribe.server.lease_socket import LeaseServer
from snoozy_scribe.server.pool import SCRIBE, SCRIBE_CLEANUP

REPLY = {
    "choices": [{"message": {"role": "assistant", "content": "Hello there."}}],
    "usage": {"prompt_tokens": 120, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 100}},
    "timings": {"prompt_per_second": 900.0, "predicted_per_second": 80.0},
}


class FakeLease:
    base_url = "http://engine.test"

    def __init__(self):
        self.loads = []
        self.released = 0

    def load_done(self, ok):
        self.loads.append(ok)

    def release(self):
        self.released += 1


class FakePool:
    def __init__(self):
        self.acquired = []
        self.leases = []

    def acquire(self, model, role, priority):
        self.acquired.append((model, role, priority))
        lease = FakeLease()
        self.leases.append(lease)
        return lease


@pytest.fixture
def make_llm():
    def make(reply=REPLY, status=200):
        sent = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request)
            return httpx.Response(status, json=reply)

        pool = FakePool()
        llm = LocalLLM(pool, "org/model", transport=httpx.MockTransport(handler))
        return llm, pool, sent

    return make


def test_posts_a_greedy_non_thinking_request(make_llm):
    llm, pool, sent = make_llm()
    messages = [{"role": "user", "content": "hi"}]
    assert llm.generate(messages, max_tokens=40) == "Hello there."
    assert pool.acquired == [("org/model", SCRIBE_CLEANUP, SCRIBE)]
    request = sent[0]
    assert str(request.url) == "http://engine.test/v1/chat/completions"
    body = httpx.Response(200, content=request.content).json()
    assert body == {
        "model": "org/model",
        "messages": messages,
        "max_tokens": 40,
        "temperature": 0,
        "enable_thinking": False,
        "stream": False,
    }
    assert pool.leases[0].loads == [True] and pool.leases[0].released == 1


def test_stats_map_from_the_reply(make_llm):
    llm, _, _ = make_llm()
    llm.generate([{"role": "user", "content": "hi"}], max_tokens=4)
    assert llm.last_stats == {
        "prompt_tokens": 120,
        "cached_tokens": 100,
        "generation_tokens": 8,
        "prompt_tps": 900.0,
        "generation_tps": 80.0,
    }


def test_missing_figures_are_none():
    reply = {"choices": REPLY["choices"], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
    assert stats_from_reply(reply) == {
        "prompt_tokens": 5,
        "cached_tokens": None,
        "generation_tokens": 1,
        "prompt_tps": None,
        "generation_tps": None,
    }
    assert stats_from_reply({})["prompt_tokens"] is None


def test_think_block_is_stripped(make_llm):
    reply = {"choices": [{"message": {"content": "<think>hmm\nok</think>\n Cleaned."}}]}
    llm, _, _ = make_llm(reply=reply)
    assert llm.generate([{"role": "user", "content": "x"}], max_tokens=4) == "Cleaned."


def test_error_reply_raises_and_releases(make_llm):
    llm, pool, _ = make_llm(reply={"error": "nope"}, status=500)
    with pytest.raises(httpx.HTTPStatusError):
        llm.generate([{"role": "user", "content": "x"}], max_tokens=4)
    assert pool.leases[0].loads == [False] and pool.leases[0].released == 1
    assert llm.last_stats is None


def test_transport_error_releases(make_llm):
    def handler(request):
        raise httpx.ConnectError("refused")

    pool = FakePool()
    llm = LocalLLM(pool, "org/model", transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPError):
        llm.generate([{"role": "user", "content": "x"}], max_tokens=4)
    assert pool.leases[0].loads == [False] and pool.leases[0].released == 1


def test_max_tokens_for():
    assert max_tokens_for("") == 64
    assert max_tokens_for("a" * 100) == 114
    assert local_llm.REQUEST_TIMEOUT == 60.0


def test_shared_posts_to_the_app_lease():
    """LocalLLM.shared on a running app's lease socket (#238) posts to the
    lent engine's base_url, and the lease comes back released."""
    lease = FakeLease()

    class Pending:
        def wait(self, timeout=120):
            return lease

    class AppPool:
        def route(self, model, role, priority, borrowed=False):
            return Pending()

    folder = tempfile.mkdtemp(prefix="ss", dir="/tmp")
    server = LeaseServer(AppPool(), folder + "/e.sock")
    assert server.start()
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=REPLY)

    try:
        with LocalLLM.shared("org/model", path=folder + "/e.sock", transport=httpx.MockTransport(handler)) as llm:
            assert llm.generate([{"role": "user", "content": "hi"}], max_tokens=8) == "Hello there."
        assert str(sent[0].url) == "http://engine.test/v1/chat/completions"
        deadline = time.monotonic() + 2
        while lease.released == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert lease.loads == [True] and lease.released == 1
    finally:
        server.stop()
        shutil.rmtree(folder, ignore_errors=True)
