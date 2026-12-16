"""pool.admit: which engines to evict before a new one starts, or why it can't (#165)."""

from snoozy_scribe.server.pool import EngineView, admit

GB = 1024**3
LIMIT = 48 * GB


def view(model, gb, *, pinned=False, busy=False, last_used=0.0):
    return EngineView(model, int(gb * GB), pinned, busy, last_used)


def test_fits_under_cap_spawns_without_eviction():
    result = admit([view("a", 10, last_used=1)], 10 * GB, LIMIT, 4, False)
    assert result == ("spawn", [], [])


def test_model_alone_over_limit_is_never_without_holders():
    result = admit([view("p", 5, pinned=True)], 50 * GB, LIMIT, 4, False)
    assert result == ("never", [], [])


def test_pinned_plus_new_over_limit_is_never_naming_pinned():
    engines = [view("p", 30, pinned=True), view("idle", 5)]
    assert admit(engines, 20 * GB, LIMIT, 4, False) == ("never", [], ["p"])


def test_pinned_fill_the_cap_is_never():
    engines = [view("p1", 1, pinned=True), view("p2", 1, pinned=True)]
    assert admit(engines, GB, LIMIT, 2, False) == ("never", [], ["p1", "p2"])


def test_evicts_exactly_enough_in_lru_order():
    engines = [view("new", 10, last_used=3), view("old", 10, last_used=1), view("mid", 10, last_used=2)]
    # 30 used + 25 new = 55 > 48: dropping the oldest (10) is enough.
    assert admit(engines, 25 * GB, LIMIT, 4, False) == ("spawn", ["old"], [])
    # 30 + 35 = 65: needs two, oldest first.
    assert admit(engines, 35 * GB, LIMIT, 4, False) == ("spawn", ["old", "mid"], [])


def test_busy_engines_never_evicted():
    engines = [view("busy", 30, busy=True, last_used=0), view("idle", 10, last_used=5)]
    # Evicting idle frees 10: 30 + 20 = 50 > 48 still. Busy holds the rest.
    assert admit(engines, 20 * GB, LIMIT, 4, False) == ("busy", [], ["busy"])


def test_pinned_engines_never_evicted():
    engines = [view("p", 20, pinned=True, last_used=0), view("idle", 20, last_used=5)]
    assert admit(engines, 20 * GB, LIMIT, 4, False) == ("spawn", ["idle"], [])


def test_busy_refusal_evicts_nothing():
    engines = [view("idle", 5, last_used=0), view("busy", 30, busy=True)]
    result = admit(engines, 20 * GB, LIMIT, 4, False)
    assert result.kind == "busy" and result.evict == []


def test_cap_reached_with_one_idle_evicts_it():
    engines = [view("a", 1, busy=True), view("b", 1, last_used=2), view("c", 1, busy=True)]
    assert admit(engines, GB, LIMIT, 3, False) == ("spawn", ["b"], [])


def test_cap_reached_all_busy_is_busy():
    engines = [view("a", 1, busy=True), view("p", 1, pinned=True)]
    assert admit(engines, GB, LIMIT, 2, False) == ("busy", [], ["a"])


def test_allow_over_ignores_bytes():
    engines = [view("p", 40, pinned=True), view("a", 40, busy=True)]
    assert admit(engines, 100 * GB, LIMIT, 4, True) == ("spawn", [], [])


def test_allow_over_still_applies_the_cap():
    engines = [view("a", 1, busy=True), view("b", 1, last_used=1), view("c", 1, last_used=0)]
    assert admit(engines, GB, LIMIT, 3, True) == ("spawn", ["c"], [])
    busy = [view("a", 1, busy=True), view("b", 1, busy=True)]
    assert admit(busy, GB, LIMIT, 2, True) == ("busy", [], ["a", "b"])
    pinned = [view("p", 1, pinned=True), view("q", 1, pinned=True)]
    assert admit(pinned, GB, LIMIT, 2, True) == ("never", [], ["p", "q"])


def test_estimate_counts_the_active_drafter(monkeypatch):
    """#193: the drafter loads into the same engine, so admission counts it."""
    from snoozy_scribe.server import models, pool

    sizes = {"org/target": 7 * 2**30, "org/drafter": 2**28}
    monkeypatch.setattr(models, "downloaded_size", lambda repo: sizes[repo])
    monkeypatch.setattr(models, "active_drafter", lambda repo: None)
    assert pool.estimate_bytes("org/target") == 7 * 2**30
    monkeypatch.setattr(models, "active_drafter", lambda repo: "org/drafter")
    assert pool.estimate_bytes("org/target") == 7 * 2**30 + 2**28
