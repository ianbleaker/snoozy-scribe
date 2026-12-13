"""The engine pool (#165): one `mlx_vlm.server` child per loaded model.

Lives in the app process and only spawns children (never imports MLX).
"""

from __future__ import annotations

import heapq
import itertools
import threading
from typing import NamedTuple

GIB = 1024**3

# Memory an engine child takes before it loads a model, rounded up to 0.25
# GiB (measured 0.11 GiB with mlx_vlm 0.8.4; see the design doc's "Engine
# pool (#165)" section).
ENGINE_OVERHEAD_BYTES = GIB // 4

# How many engine children may run at once.
MAX_ENGINES = 4
# In-flight requests per engine (also the child's MLX_VLM_MAX_NUM_SEQS).
ENGINE_SLOTS = 2
# Requests waiting for a slot, per engine.
ENGINE_QUEUE = 8
# Retry-After seconds for a full queue and for memory held by busy engines.
QUEUE_RETRY_AFTER = 5
MEMORY_RETRY_AFTER = 10

# Request priorities, from the caller (never from a header): Scribe's own
# in-process callers before every HTTP client.
SCRIBE = 0
CLIENT = 1


class EngineView(NamedTuple):
    """What admission needs to know about one running engine."""

    model: str
    bytes: int
    pinned: bool
    busy: bool
    last_used: float


class Admission(NamedTuple):
    """`kind`: "spawn", "busy" (503: wait for busy engines) or "never" (507).
    `evict`: models to stop before spawning, in LRU order. `holders`: the
    models that keep it from fitting."""

    kind: str
    evict: list[str]
    holders: list[str]


def admit(engines: list[EngineView], new_bytes: int, limit: float, cap: int, allow_over: bool) -> Admission:
    """Whether a new engine needing `new_bytes` may start beside `engines`
    under the memory `limit` and the process `cap`, and which idle engines
    to stop first. Nothing is evicted unless the result is a spawn.
    `allow_over` ignores bytes and applies only the cap."""
    pinned = [e for e in engines if e.pinned]
    pinned_names = [e.model for e in pinned]
    if not allow_over and new_bytes > limit:
        return Admission("never", [], [])
    if len(pinned) >= cap or (not allow_over and sum(e.bytes for e in pinned) + new_bytes > limit):
        return Admission("never", [], pinned_names)

    def fits(rest: list[EngineView]) -> bool:
        if len(rest) >= cap:
            return False
        return allow_over or sum(e.bytes for e in rest) + new_bytes <= limit

    rest = list(engines)
    evict: list[str] = []
    idle = sorted((e for e in engines if not e.pinned and not e.busy), key=lambda e: e.last_used)
    for engine in idle:
        if fits(rest):
            break
        rest.remove(engine)
        evict.append(engine.model)
    if fits(rest):
        return Admission("spawn", evict, [])
    return Admission("busy", [], [e.model for e in engines if not e.pinned and e.busy])


class PoolError(Exception):
    """A request the pool won't serve now; `message` is user-facing."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class QueueFull(PoolError):
    def __init__(self, model: str = "") -> None:
        what = f"{model} has" if model else "The model has"
        super().__init__(f"{what} too many requests waiting. Try again in {QUEUE_RETRY_AFTER} s.")


class Ticket:
    """A place in one engine's Slots: waiting, then granted, then done."""

    def __init__(self, priority: int, seq: int) -> None:
        self.priority = priority
        self.seq = seq
        self.state = "waiting"
        self._granted = threading.Event()

    def __lt__(self, other: Ticket) -> bool:
        return (self.priority, self.seq) < (other.priority, other.seq)

    @property
    def granted(self) -> bool:
        return self.state == "granted"

    def wait(self, timeout: float | None = None) -> bool:
        """Block until granted (True), or `timeout` passes or the ticket is
        cancelled while waiting (False)."""
        self._granted.wait(timeout)
        return self.state == "granted"


class Slots:
    """`slots` in-flight requests per engine, plus at most `depth` waiting.
    Waiters are granted by priority (SCRIBE first), FIFO within one; a
    granted request is never preempted. Thread-safe."""

    def __init__(self, slots: int = ENGINE_SLOTS, depth: int = ENGINE_QUEUE) -> None:
        self.slots = slots
        self.depth = depth
        self._lock = threading.Lock()
        self._free = slots
        self._waiting: list[Ticket] = []
        self._seq = itertools.count()

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self.slots - self._free

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._waiting)

    def enqueue(self, priority: int) -> Ticket:
        """A ticket, granted at once when a slot is free, else queued.
        Raises QueueFull when `depth` requests already wait. Never blocks."""
        with self._lock:
            ticket = Ticket(priority, next(self._seq))
            if self._free > 0:
                self._grant(ticket)
            elif len(self._waiting) >= self.depth:
                raise QueueFull()
            else:
                heapq.heappush(self._waiting, ticket)
            return ticket

    def release(self, ticket: Ticket) -> None:
        """Free a granted ticket's slot and grant the next waiter. A no-op
        for a ticket that isn't granted."""
        with self._lock:
            if ticket.state != "granted":
                return
            ticket.state = "done"
            self._free += 1
            if self._waiting:
                self._grant(heapq.heappop(self._waiting))

    def cancel(self, ticket: Ticket) -> None:
        """Take a waiting ticket out of the queue, or release a granted one."""
        with self._lock:
            if ticket.state == "waiting":
                self._waiting.remove(ticket)
                heapq.heapify(self._waiting)
                ticket.state = "done"
                ticket._granted.set()
                return
        self.release(ticket)

    def _grant(self, ticket: Ticket) -> None:
        """Caller holds _lock and has checked a slot is free."""
        self._free -= 1
        ticket.state = "granted"
        ticket._granted.set()
