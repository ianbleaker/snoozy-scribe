"""snoozy_scribe.activity and the pool's busy-engine counting."""

from snoozy_scribe.activity import Activity
from snoozy_scribe.server.engine import Engine
from snoozy_scribe.server.pool import Pool


def _watched():
    activity = Activity()
    seen = []
    activity.add_listener(lambda: seen.append(activity.active))
    return activity, seen


def test_listeners_hear_only_the_edges():
    activity, seen = _watched()
    activity.begin()
    activity.begin()
    activity.end()
    assert seen == [True]
    activity.end()
    assert seen == [True, False]


def test_end_without_begin_is_ignored():
    activity, seen = _watched()
    activity.end()
    activity.begin()
    assert activity.active and seen == [True]


def test_engine_reports_busy_flips_once():
    engine = Engine("m")
    flips = []
    engine.on_busy = flips.append
    engine.begin_request()
    assert engine.begin_model_load("chat")
    engine.end_model_load("chat", ok=True)
    engine.begin_request()
    engine.end_request()
    assert flips == [True]
    engine.end_request()
    assert flips == [True, False]


def test_engine_starting_is_busy():
    engine = Engine("m")
    flips = []
    engine.on_busy = flips.append
    engine._set_state("starting")
    engine._set_state("running")
    assert flips == [True, False]


def test_pool_counts_busy_engines():
    activity, seen = _watched()
    pool = Pool(activity=activity)
    a, b = pool._make_engine("a"), pool._make_engine("b")
    a.begin_request()
    b.begin_request()
    a.end_request()
    assert activity.active and seen == [True]
    b.end_request()
    assert seen == [True, False]
