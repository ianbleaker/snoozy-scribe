"""snoozy_scribe.listeners.Listeners."""

from snoozy_scribe.listeners import Listeners


def test_add_notify_remove():
    calls = []
    listeners = Listeners()
    fn = lambda: calls.append("a")  # noqa: E731
    listeners.add(fn)
    listeners.notify()
    listeners.remove(fn)
    listeners.notify()
    assert calls == ["a"]


def test_remove_absent_is_noop():
    Listeners().remove(lambda: None)


def test_listener_removing_itself_during_notify():
    calls = []
    listeners = Listeners()

    def once():
        calls.append("once")
        listeners.remove(once)

    listeners.add(once)
    listeners.add(lambda: calls.append("other"))
    listeners.notify()
    listeners.notify()
    assert calls == ["once", "other", "other"]
