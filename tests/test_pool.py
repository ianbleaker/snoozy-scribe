"""pool.Pool with fake engines (no child process): routing, admission
eviction, pinning, the queued count and the per-role loading notice (#165)."""

import threading

import pytest

from snoozy_scribe.server import models, pool as pool_module
from snoozy_scribe.server.engine import Engine, EngineStartError
from snoozy_scribe.server.pool import CLIENT, SCRIBE, MemoryBusy, MemoryNever, Pool, QueueFull
from snoozy_scribe.server.pool import SCRIBE_CHAT as CHAT, SCRIBE_CLEANUP as CLEANUP, SCRIBE_STT as STT

GB = 1024**3


class FakeEngine(Engine):
    """An Engine whose child is imaginary."""

    fail_start = set()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stops = []
        self.warms = []

    def ensure_running(self, timeout=120):
        if self.model in self.fail_start:
            self._set_state("starting")
            self._set_state("stopped")
            raise EngineStartError("no engine")
        if self._state != "running":
            self._set_state("starting")
            self._set_state("running")
        return f"http://{self.model}.test"

    def stop(self):
        self.stops.append(self.pool_lock_held())
        self._forget_loaded()
        self._set_state("stopped")

    def _send_warmup(self, base_url, request):
        self.warms.append(request)
        return True


# Each model's unload setting (models.model_idle), per test.
IDLE: dict = {}


@pytest.fixture
def pool(monkeypatch):
    sizes = {"a": 20 * GB, "b": 20 * GB, "c": 20 * GB, "big": 40 * GB}
    events = []
    IDLE.clear()
    monkeypatch.setattr(models, "model_idle", lambda repo: IDLE.get(repo))
    monkeypatch.setattr(models, "is_downloaded", lambda repo: True)
    monkeypatch.setattr(models, "allow_over_memory", lambda: False)
    monkeypatch.setattr(FakeEngine, "fail_start", set())
    p = Pool(on_model_loading=lambda role, started: events.append((role, started)), engine_factory=FakeEngine)
    p.estimate = lambda model: sizes.get(model, GB)
    p.limit = lambda: 48 * GB
    p.idle_timeout = lambda model: 600.0
    p.events = events
    FakeEngine.pool_lock_held = lambda self: p._lock._is_owned()
    monkeypatch.setattr(p, "_start_idle_watcher", lambda: None)
    yield p
    p.shutdown()


def keep(pool, owner, model, idle_seconds=None, **kwargs):
    """keep_for_scribe with `model` set to Keep loaded (idle_seconds None)
    or to unload after idle_seconds."""
    if model is not None:
        IDLE[model] = models.PINNED if idle_seconds is None else idle_seconds / 60
    pool.keep_for_scribe(owner, model, **kwargs)


def engine(pool, model):
    return pool._engines[model].engine


def wait_stopped(pool):
    """Evictions stop on a thread; wait for them."""
    for entry in list(pool._engines.values()):
        entry.room.wait(2)


def test_same_model_shares_one_engine(pool):
    first = pool.acquire("a", "chat", CLIENT)
    second = pool.acquire("a", None, CLIENT)
    assert first.base_url == second.base_url == "http://a.test"
    assert [row["model"] for row in pool.snapshot()] == ["a"]
    first.release()
    second.release()
    assert engine(pool, "a")._requests == 0


def test_admission_evicts_the_idle_engine_outside_the_lock(pool):
    pool.acquire("a", None, CLIENT).release()
    old = engine(pool, "a")
    lease = pool.acquire("big", None, CLIENT)  # 20 + 40 > 48
    wait_stopped(pool)
    assert old.stops == [False]
    assert list(pool._engines) == ["big"]
    lease.release()


def test_busy_engine_is_not_evicted(pool):
    held = pool.acquire("a", None, CLIENT)
    pool.acquire("b", None, CLIENT).release()  # 20 + 20 fits
    with pytest.raises(MemoryBusy) as raised:
        pool.route("big", None, CLIENT)  # needs 40: b is idle, a is busy
    assert raised.value.holders == ["a"]
    assert set(pool._engines) == {"a", "b"}  # nothing evicted on a refusal
    held.release()


def test_pinned_plus_new_over_limit_is_never(pool):
    pool.pin("big", "chat")
    with pytest.raises(MemoryNever) as raised:
        pool.route("a", None, CLIENT)
    assert raised.value.holders == ["big"]


def test_pinned_engines_survive_stop_unpinned(pool):
    assert pool.pin("a", "chat") is True
    assert [w["json"]["model"] for w in engine(pool, "a").warms] == ["a"]
    pool.acquire("b", None, CLIENT).release()
    pool.stop_unpinned()
    assert list(pool._engines) == ["a"]
    assert pool.snapshot()[0]["pinned"] is True


def test_queued_requests_count_as_busy(pool):
    pending = pool.route("a", None, CLIENT)
    pool.acquire("a", None, CLIENT).release()
    eng = engine(pool, "a")
    assert eng.busy
    assert pool.idle_tick(now=eng.last_used + 1e6) == []
    pending.cancel()
    assert not eng.busy
    assert pool.idle_tick(now=eng.last_used + 1e6) == ["a"]


def test_queue_full_undoes_the_queued_count(pool):
    held = [pool.route("a", None, CLIENT) for _ in range(pool_module.ENGINE_SLOTS + pool_module.ENGINE_QUEUE)]
    eng = engine(pool, "a")
    count = eng._requests
    with pytest.raises(QueueFull):
        pool.route("a", None, SCRIBE)
    assert eng._requests == count
    for pending in held:
        pending.cancel()
    assert eng._requests == 0


def test_start_failure_undoes_and_leaves_the_map(pool):
    FakeEngine.fail_start.add("a")
    pending = pool.route("a", "chat", CLIENT)
    eng = engine(pool, "a")
    with pytest.raises(EngineStartError):
        pending.wait()
    assert eng._requests == 0 and "a" not in pool._engines
    assert pool.events == [("chat", True), ("chat", False)]


def test_cancel_while_waiting_frees_the_place(pool):
    running = [pool.acquire("a", None, CLIENT) for _ in range(pool_module.ENGINE_SLOTS)]
    pending = pool.route("a", None, CLIENT)
    entry = pool._engines["a"]
    assert entry.slots.waiting == 1
    pending.cancel()
    assert entry.slots.waiting == 0
    with pytest.raises(pool_module.PoolError):
        pending.wait()
    for lease in running:
        lease.release()
    assert entry.engine._requests == 0 and entry.slots.in_flight == 0


def test_waiter_runs_when_a_slot_frees(pool):
    running = [pool.acquire("a", None, CLIENT) for _ in range(pool_module.ENGINE_SLOTS)]
    pending = pool.route("a", None, CLIENT)
    got = []
    waiter = threading.Thread(target=lambda: got.append(pending.wait()))
    waiter.start()
    running[0].release()
    waiter.join(2)
    assert got and got[0].base_url == "http://a.test"
    got[0].release()
    running[1].release()


def test_two_engines_loading_one_role_fire_one_toast(pool):
    first = pool.acquire("a", "chat", CLIENT)
    second = pool.acquire("b", "chat", CLIENT)
    assert pool.events == [("chat", True)]
    first.load_done(True)
    assert pool.events == [("chat", True)]
    second.load_done(True)
    assert pool.events == [("chat", True), ("chat", False)]
    first.release()
    second.release()


def test_failed_first_load_stops_the_engine_on_release(pool):
    lease = pool.acquire("a", "chat", CLIENT)
    eng = engine(pool, "a")
    lease.load_done(False)
    lease.release()
    assert "a" not in pool._engines and eng.stops == [False]


def test_loaded_engine_is_not_a_load_again(pool):
    lease = pool.acquire("a", "chat", CLIENT)
    lease.load_done(True)
    lease.release()
    pool.acquire("a", "chat", CLIENT).release()
    assert pool.events == [("chat", True), ("chat", False)]


def test_stop_forgets_the_pin(pool):
    pool.pin("a", "chat")
    pool.stop("a")
    assert pool.pinned() == {} and pool.snapshot() == []


def test_unpin_makes_it_ordinary(pool):
    pool.pin("a", "chat")
    pool.unpin("a")
    eng = engine(pool, "a")
    assert pool.idle_tick(now=eng.last_used + 1e6) == ["a"]


def test_pids_and_state(pool):
    assert pool.state == "stopped" and pool.pids() == []
    pool.acquire("a", None, CLIENT).release()
    assert pool.state == "running"


# -- Scribe's own model (#196) -------------------------------------------


@pytest.fixture
def real_idle(pool, monkeypatch):
    """The pool's real idle_timeout: each model's own setting, else 10 minutes."""
    del pool.idle_timeout
    monkeypatch.setattr(models, "idle_minutes", lambda: 10)
    return pool


def test_scribe_never_pins_and_survives_stop_unpinned(pool):
    keep(pool, CLEANUP, "a", None)
    assert pool.scribe_models() == {CLEANUP: "a"}
    assert pool.owners("a") == [CLEANUP]
    assert [w["json"]["model"] for w in engine(pool, "a").warms] == ["a"]
    pool.stop_unpinned()
    assert list(pool._engines) == ["a"]


def test_scribe_minutes_idles_out(real_idle):
    pool = real_idle
    keep(pool, CLEANUP, "a", 300.0)
    assert "a" not in pool._engines  # started on first use
    pool.acquire("a", CLEANUP, SCRIBE).release()
    eng = engine(pool, "a")
    assert pool.idle_timeout("a") == 300.0
    assert pool.idle_tick(now=eng.last_used + 299) == []
    assert pool.idle_tick(now=eng.last_used + 301) == ["a"]  # not +300: float rounding can land just under


def test_scribe_never_wins_the_idle_timeout(real_idle):
    pool = real_idle
    keep(pool, CLEANUP, "a", None)
    assert pool.idle_timeout("a") is None


def test_stop_all_but_scribe_leaves_only_scribe(pool):
    keep(pool, CLEANUP, "a", 300.0)
    pool.acquire("a", None, SCRIBE).release()
    pool.pin("s", "chat")  # 1 GB each: nothing is evicted
    pool.acquire("t", None, CLIENT).release()
    pool.stop_all_but_scribe()
    assert list(pool._engines) == ["a"]
    assert pool.pinned() == {}


def test_stop_all_but_scribe_keeps_the_chat_window_model(pool):
    keep(pool, CHAT, "a", 300.0)
    pool.acquire("a", CHAT, SCRIBE).release()
    pool.acquire("t", None, CLIENT).release()
    pool.stop_all_but_scribe()
    assert list(pool._engines) == ["a"]
    assert pool.scribe_models() == {CHAT: "a"}


def test_stop_all_but_scribe_keeps_a_borrowed_engine_until_it_idles(pool):
    lease = pool.route("t", None, CLIENT, borrowed=True).wait()
    pool.acquire("u", None, CLIENT).release()
    pool.stop_all_but_scribe()
    assert list(pool._engines) == ["t"]
    assert engine(pool, "t").stops == []
    lease.release()
    assert pool._engines["t"].borrowed == 0
    pool.stop_all_but_scribe()
    assert list(pool._engines) == []


def test_a_queued_borrowed_request_keeps_its_engine(pool):
    pending = pool.route("t", None, CLIENT, borrowed=True)
    pool.stop_all_but_scribe()
    assert list(pool._engines) == ["t"]
    pending.cancel()
    pending.cancel()
    assert pool._engines["t"].borrowed == 0


def test_stop_all_but_scribe_drops_a_shared_role_pin(pool):
    pool.pin("a", "chat")
    keep(pool, CLEANUP, "a", None)
    assert pool.owners("a") == ["chat", CLEANUP]
    pool.stop_all_but_scribe()
    assert list(pool._engines) == ["a"]
    assert pool.owners("a") == [CLEANUP]


def test_forgetting_scribe_stops_its_engine(pool):
    keep(pool, CLEANUP, "a", None)
    eng = engine(pool, "a")
    keep(pool, CLEANUP, None, None)
    assert pool.scribe_models() == {} and "a" not in pool._engines
    assert eng.stops == [False]


def test_forgetting_scribe_keeps_a_role_pinned_engine(pool):
    pool.pin("a", "chat")
    keep(pool, CLEANUP, "a", None)
    keep(pool, CLEANUP, None, None)
    assert list(pool._engines) == ["a"]
    assert pool.owners("a") == ["chat"]


def test_role_unpin_keeps_the_scribe_pin(pool):
    keep(pool, CLEANUP, "a", None)
    pool.pin("a", "chat")
    pool.unpin("a")
    assert pool.owners("a") == [CLEANUP]


def test_switching_scribe_model_stops_the_old_one(pool):
    keep(pool, CLEANUP, "a", None)
    keep(pool, CLEANUP, "b", None)
    assert list(pool._engines) == ["b"] and pool.pinned() == {"b": CLEANUP}


def test_switching_with_stop_old_false_keeps_the_old_engine(pool):
    keep(pool, CHAT, "a", None, stop_old=False)
    keep(pool, CHAT, "b", None, stop_old=False)
    assert sorted(pool._engines) == ["a", "b"]
    assert CHAT not in pool.owners("a") and pool.pinned() == {"b": CHAT}
    assert engine(pool, "a").stops == []


def test_switching_with_stop_old_default_stops_the_old_engine(pool):
    keep(pool, CHAT, "a", None)
    keep(pool, CHAT, "b", None)
    assert list(pool._engines) == ["b"]


def test_scribe_never_to_minutes_unpins(pool):
    keep(pool, CLEANUP, "a", None)
    keep(pool, CLEANUP, "a", 300.0)
    assert pool.pinned() == {} and list(pool._engines) == ["a"]


# -- crash respawn (#196) ------------------------------------------------


def test_respawn_window_edges():
    assert pool_module.respawn_allowed([], 1000.0)
    assert pool_module.respawn_allowed([900.0, 950.0], 1000.0)
    assert not pool_module.respawn_allowed([800.0, 900.0, 950.0], 1000.0)
    # exactly 300 s ago is outside the window
    assert pool_module.respawn_allowed([700.0, 900.0, 950.0], 1000.0)
    assert not pool_module.respawn_allowed([700.1, 900.0, 950.0], 1000.0)


def crash(pool, model):
    """Report the pinned engine stopped on its own, then wait for its restart."""
    old = engine(pool, model)
    threads = set(threading.enumerate())
    old._set_state("stopped")
    for thread in set(threading.enumerate()) - threads:
        thread.join(2)
    return old


def test_crashed_pinned_engine_is_repinned(pool):
    pool.pin("a", "chat")
    old = crash(pool, "a")
    assert engine(pool, "a") is not old and engine(pool, "a").running
    assert pool.snapshot()[0]["pinned"] is True


def test_fourth_crash_in_the_window_is_not_repinned(pool):
    keep(pool, CLEANUP, "a", None)
    for _ in range(3):
        crash(pool, "a")
        assert "a" in pool._engines
    crash(pool, "a")
    assert "a" not in pool._engines
    assert pool.owners("a") == [CLEANUP]
    pool.acquire("a", None, SCRIBE).release()  # its next request re-pins it
    assert pool.snapshot()[0]["pinned"] is True


def test_failed_start_is_not_respawned(pool):
    pool.pin("a", "chat")
    pool.stop("a")
    FakeEngine.fail_start.add("a")
    keep(pool, CLEANUP, "a", None)  # logged, not raised
    assert "a" not in pool._engines


def test_snapshot_marks_the_scribe_engine(pool):
    keep(pool, CLEANUP, "a", None)
    pool.acquire("b", None, CLIENT).release()
    assert {row["model"]: row["scribe"] for row in pool.snapshot()} == {"a": [CLEANUP], "b": []}


def test_scribe_pin_and_restart_warm_with_the_cleanup_prefix(pool):
    """A Scribe pin and its crash restart warm with the caller's messages,
    read afresh each time; a role pin still warms with "hi" (#201)."""
    prompts = iter(["prompt 1", "prompt 2"])

    def messages():
        return [{"role": "system", "content": next(prompts)}, {"role": "user", "content": "hi"}]

    keep(pool, CLEANUP, "a", None, warm_messages=messages)
    assert engine(pool, "a").warms[0]["json"]["messages"][0]["content"] == "prompt 1"
    crash(pool, "a")
    assert engine(pool, "a").warms[0]["json"]["messages"][0]["content"] == "prompt 2"
    pool.pin("b", "chat")
    assert engine(pool, "b").warms[0]["json"]["messages"] == [{"role": "user", "content": "hi"}]


def test_restart_of_a_shared_pin_warms_for_scribe(pool):
    """A model a role pinned before Scribe restarts as Scribe's, with its prefix (#201)."""
    pool.pin("a", "chat")
    keep(pool, CLEANUP, "a", None, warm_messages=lambda: [{"role": "system", "content": "clean"}])
    crash(pool, "a")
    assert engine(pool, "a").warms[0]["json"]["messages"] == [{"role": "system", "content": "clean"}]
    assert pool.owners("a") == ["chat", CLEANUP]


# -- two Scribe owners (#204) --------------------------------------------


def test_two_scribe_owners_on_two_models_survive_stops(pool):
    keep(pool, CLEANUP, "a", None)
    keep(pool, STT, "b", None)
    pool.acquire("t", None, CLIENT).release()  # 1 GB: nothing is evicted
    assert pool.scribe_models() == {CLEANUP: "a", STT: "b"}
    pool.stop_unpinned()
    assert sorted(pool._engines) == ["a", "b"]
    pool.stop_all_but_scribe()
    assert sorted(pool._engines) == ["a", "b"]
    assert pool.owners("a") == [CLEANUP] and pool.owners("b") == [STT]


def test_two_scribe_owners_on_minutes_survive_stop_all_but_scribe(pool):
    keep(pool, CLEANUP, "a", 300.0)
    keep(pool, STT, "b", 300.0)
    pool.acquire("a", CLEANUP, SCRIBE).release()
    pool.acquire("b", STT, SCRIBE).release()
    pool.acquire("t", None, CLIENT).release()  # 1 GB: nothing is evicted
    pool.stop_all_but_scribe()
    assert sorted(pool._engines) == ["a", "b"]


def test_two_scribe_owners_share_one_engine(pool):
    keep(pool, CLEANUP, "a", None)
    keep(pool, STT, "a", None)
    assert list(pool._engines) == ["a"]
    assert pool.owners("a") == [CLEANUP, STT]
    assert {row["model"]: row["scribe"] for row in pool.snapshot()} == {"a": [CLEANUP, STT]}
    keep(pool, CLEANUP, None, None)
    assert list(pool._engines) == ["a"] and pool.owners("a") == [STT]


def test_dropping_a_scribe_owner_on_minutes_keeps_a_shared_engine(pool):
    keep(pool, CLEANUP, "a", 300.0)
    keep(pool, STT, "a", 300.0)
    pool.acquire("a", STT, SCRIBE).release()
    keep(pool, CLEANUP, "b", 300.0)
    assert list(pool._engines) == ["a"]


def test_idle_timeout_is_the_models_own(real_idle):
    """One setting per model (#219), whoever uses it."""
    pool = real_idle
    keep(pool, STT, "a", 300.0)
    keep(pool, CLEANUP, "a", 900.0)
    assert pool.idle_timeout("a") == 900.0
    IDLE["a"] = models.NEVER
    assert pool.idle_timeout("a") is None
    assert pool.idle_timeout("unset") == 600.0


def test_never_is_not_pinned(pool):
    IDLE["a"] = models.NEVER
    pool.keep_for_scribe(CLEANUP, "a")
    assert "a" not in pool._engines and pool.pinned() == {}


def test_refresh_scribe_pins_follows_the_setting(pool, monkeypatch):
    keep(pool, CLEANUP, "a", 300.0)
    assert pool.pinned() == {}
    IDLE["a"] = models.PINNED
    pool.refresh_scribe_pins()
    assert pool.owners("a") == [CLEANUP]
    IDLE["a"] = 15
    pool.refresh_scribe_pins()
    assert pool.pinned() == {} and list(pool._engines) == ["a"]
    # Keep loaded but not downloaded: waits for its next use.
    monkeypatch.setattr(models, "is_downloaded", lambda repo: False)
    IDLE["a"] = models.PINNED
    pool.refresh_scribe_pins()
    assert pool.pinned() == {}


def test_role_unpin_keeps_both_scribe_owners(pool):
    keep(pool, CLEANUP, "a", None)
    pool.pin("a", "chat")
    keep(pool, STT, "a", None)
    pool.unpin("a", None)
    assert pool.owners("a") == [CLEANUP, STT]


# -- per-model pin sync (#219) -------------------------------------------


def test_gateway_pins_kept_models_an_enabled_role_uses(pool, monkeypatch):
    """Keep loaded pins a model only while an enabled role uses it; a model
    nothing uses is never started for its setting."""
    from types import SimpleNamespace

    from snoozy_scribe.server.gateway import Gateway

    roles = {"chat": "a", "stt": "b", "tts": "c"}
    enabled = {"chat": True, "stt": False, "tts": True}
    monkeypatch.setattr(models, "assigned", roles.get)
    monkeypatch.setattr(models, "endpoint_enabled", enabled.get)
    IDLE.update({"a": models.PINNED, "b": models.PINNED, "c": 30, "d": models.PINNED})
    gw = SimpleNamespace(pool=pool, pin_errors={"c": "old"}, on_change=None)
    Gateway.pin_roles(gw)
    assert pool.pinned() == {"a": "chat"}
    assert gw.pin_errors == {}
    IDLE["a"] = models.NEVER
    Gateway.pin_roles(gw)
    assert pool.pinned() == {} and "a" in pool._engines
