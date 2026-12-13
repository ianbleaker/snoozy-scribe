"""LocalLLM's prompt-prefix cache, with mlx-lm's model, tokenizer and generation faked."""

from __future__ import annotations

from types import SimpleNamespace

import mlx_lm
import pytest
from mlx_lm.models import cache as cache_module

from snoozy_scribe.local_llm import LocalLLM

REPLY_TOKENS = 3


class FakeTokenizer:
    bos_token = None

    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]


class FakeLayerCache:
    def __init__(self, trimmable: bool) -> None:
        self.offset = 0
        self.trimmable = trimmable
        self.nbytes = 1
        self.state = None

    def is_trimmable(self) -> bool:
        return self.trimmable

    def trim(self, n: int) -> int:
        n = min(n, self.offset)
        self.offset -= n
        return n


@pytest.fixture
def make_llm(monkeypatch, tmp_path):
    def make(trimmable: bool = True):
        fed: list[list[int]] = []

        def fake_stream_generate(model, tokenizer, prompt, max_tokens, prompt_cache):
            fed.append(list(prompt))
            for layer in prompt_cache:
                layer.offset += len(prompt)
            for i in range(1, REPLY_TOKENS + 1):
                for layer in prompt_cache:
                    layer.offset += 1
                yield SimpleNamespace(
                    text="x",
                    token=i,
                    prompt_tokens=len(prompt),
                    generation_tokens=i,
                    prompt_tps=100.0,
                    generation_tps=10.0,
                )

        monkeypatch.setattr(mlx_lm, "load", lambda path: (object(), FakeTokenizer()))
        monkeypatch.setattr(mlx_lm, "stream_generate", fake_stream_generate)
        monkeypatch.setattr(
            cache_module, "make_prompt_cache", lambda model: [FakeLayerCache(trimmable) for _ in range(2)]
        )
        llm = LocalLLM(tmp_path)
        return llm, fed

    return make


def stored_offsets(llm: LocalLLM, prompt: str) -> list[int]:
    """The offsets of the cache stored under exactly `prompt`'s tokens."""
    cache, rest = llm._prompt_cache.fetch_nearest_cache(str(llm.model_dir), [ord(c) for c in prompt])
    assert cache is not None and rest == []
    return [layer.offset for layer in cache]


def messages(user: str) -> list[dict]:
    return [{"role": "system", "content": "SYSTEM PROMPT "}, {"role": "user", "content": user}]


def test_first_call_feeds_every_token(make_llm):
    llm, fed = make_llm()
    llm.generate(messages("hello"), max_tokens=8)
    assert fed[0] == [ord(c) for c in "SYSTEM PROMPT hello"]
    assert llm.last_stats["prompt_tokens"] == len("SYSTEM PROMPT hello")
    assert llm.last_stats["cached_tokens"] == 0


def test_shared_prefix_feeds_only_the_tail(make_llm):
    llm, fed = make_llm()
    llm.generate(messages("hello"), max_tokens=8)
    llm.generate(messages("help me"), max_tokens=8)
    shared = len("SYSTEM PROMPT hel")
    assert fed[1] == [ord(c) for c in "p me"]
    assert llm.last_stats["cached_tokens"] == shared
    assert llm.last_stats["prompt_tokens"] == len("SYSTEM PROMPT help me")


def test_exact_repeat_feeds_one_token(make_llm):
    llm, fed = make_llm()
    llm.generate(messages("hello"), max_tokens=8)
    llm.generate(messages("hello"), max_tokens=8)
    assert fed[1] == [ord("o")]
    assert llm.last_stats["cached_tokens"] == len("SYSTEM PROMPT hello") - 1


def test_stored_cache_holds_the_prompt_only(make_llm):
    llm, _ = make_llm()
    for user in ("hello", "help me", "help me"):
        llm.generate(messages(user), max_tokens=8)
        prompt = "SYSTEM PROMPT " + user
        assert len(llm._prompt_cache) == 1
        assert stored_offsets(llm, prompt) == [len(prompt), len(prompt)]


def test_untrimmable_cache_is_never_stored(make_llm):
    llm, fed = make_llm(trimmable=False)
    llm.generate(messages("hello"), max_tokens=8)
    llm.generate(messages("hello"), max_tokens=8)
    assert len(llm._prompt_cache) == 0
    assert fed[0] == fed[1] == [ord(c) for c in "SYSTEM PROMPT hello"]
    assert llm.last_stats["cached_tokens"] == 0
