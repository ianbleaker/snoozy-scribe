"""pool.Slots: in-flight limit, bounded queue and priority (#165)."""

import pytest

from snoozy_scribe.server.pool import CLIENT, SCRIBE, QueueFull, Slots


def test_slot_limit_holds():
    slots = Slots(2, 4)
    a, b, c = slots.enqueue(CLIENT), slots.enqueue(CLIENT), slots.enqueue(CLIENT)
    assert a.granted and b.granted and not c.granted
    assert slots.in_flight == 2 and slots.waiting == 1
    assert not c.wait(0.01)
    slots.release(a)
    assert c.wait(0.01)
    assert slots.in_flight == 2 and slots.waiting == 0


def test_full_queue_raises():
    slots = Slots(1, 2)
    slots.enqueue(CLIENT)
    slots.enqueue(CLIENT)
    slots.enqueue(CLIENT)
    with pytest.raises(QueueFull):
        slots.enqueue(SCRIBE)
    assert slots.waiting == 2


def test_scribe_overtakes_client_waiters_but_never_preempts():
    slots = Slots(1, 4)
    running = slots.enqueue(CLIENT)
    client = slots.enqueue(CLIENT)
    scribe = slots.enqueue(SCRIBE)
    assert running.granted and not scribe.granted
    slots.release(running)
    assert scribe.granted and not client.granted
    slots.release(scribe)
    assert client.granted


def test_fifo_within_a_priority():
    slots = Slots(1, 4)
    running = slots.enqueue(CLIENT)
    first, second, third = (slots.enqueue(CLIENT) for _ in range(3))
    order = []
    current = running
    for _ in range(3):
        slots.release(current)
        current = next(t for t in (first, second, third) if t.granted)
        order.append(current)
    assert order == [first, second, third]


def test_cancel_while_waiting():
    slots = Slots(1, 4)
    running = slots.enqueue(CLIENT)
    gone = slots.enqueue(CLIENT)
    kept = slots.enqueue(CLIENT)
    slots.cancel(gone)
    assert slots.waiting == 1
    assert not gone.wait(0.01)
    slots.release(running)
    assert kept.granted and not gone.granted


def test_cancel_after_grant_releases():
    slots = Slots(1, 4)
    running = slots.enqueue(CLIENT)
    waiter = slots.enqueue(CLIENT)
    slots.cancel(running)
    assert waiter.granted
    slots.cancel(running)  # twice is harmless
    assert slots.in_flight == 1
