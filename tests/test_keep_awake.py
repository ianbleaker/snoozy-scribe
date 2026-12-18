"""snoozy_scribe.keep_awake: one assertion while counted work runs."""

from snoozy_scribe.activity import Activity
from snoozy_scribe.keep_awake import AWAKE, KeepAwake


class _Fake:
    def __init__(self, fail=False):
        self.fail = fail
        self.created = []
        self.released = []
        self._next = 0

    def create(self, name):
        self.created.append(name)
        if self.fail:
            return None
        self._next += 1
        return self._next

    def release(self, assertion_id):
        self.released.append(assertion_id)


def _keeper(*activities, enabled=True, fail=False):
    fake = _Fake(fail)
    keeper = KeepAwake(activities, "testing", enabled=enabled, create=fake.create, release=fake.release)
    keeper.attach()
    return keeper, fake


def test_begin_creates_once():
    work = Activity()
    keeper, fake = _keeper(work)
    work.begin()
    assert len(fake.created) == 1 and keeper.holding
    assert fake.created[0].endswith(": testing")
    keeper.detach()


def test_two_begins_create_once():
    work = Activity()
    keeper, fake = _keeper(work)
    work.begin()
    work.begin()
    assert len(fake.created) == 1
    keeper.detach()


def test_last_end_releases():
    work = Activity()
    keeper, fake = _keeper(work)
    work.begin()
    work.begin()
    work.end()
    assert fake.released == []
    work.end()
    assert fake.released == [1] and not keeper.holding
    keeper.detach()


def test_toggling_setting_while_active():
    work = Activity()
    keeper, fake = _keeper(work)
    work.begin()
    keeper.set_enabled(False)
    assert fake.released == [1] and not keeper.holding
    keeper.set_enabled(True)
    assert len(fake.created) == 2 and keeper.holding
    keeper.detach()
    assert fake.released == [1, 2]


def test_disabled_begin_creates_nothing():
    work = Activity()
    keeper, fake = _keeper(work, enabled=False)
    work.begin()
    assert fake.created == [] and not keeper.holding
    keeper.detach()


def test_failed_create_holds_nothing_and_retries():
    work, other = Activity(), Activity()
    keeper, fake = _keeper(work, other, fail=True)
    work.begin()
    assert len(fake.created) == 1 and not keeper.holding
    fake.fail = False
    other.begin()
    assert len(fake.created) == 2 and keeper.holding
    keeper.detach()
    assert fake.released == [1]


def test_awake_alone_triggers_it():
    models = Activity()
    keeper, fake = _keeper(models, AWAKE)
    AWAKE.begin()
    try:
        assert len(fake.created) == 1 and keeper.holding
    finally:
        AWAKE.end()
    assert fake.released == [1]
    keeper.detach()


def test_attach_while_active_creates_and_detach_releases():
    work = Activity()
    work.begin()
    keeper, fake = _keeper(work)
    assert keeper.holding
    keeper.detach()
    assert fake.released == [1]
    work.end()
    assert len(fake.created) == 1
