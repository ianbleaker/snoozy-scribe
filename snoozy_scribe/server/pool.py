"""The engine pool (#165): one `mlx_vlm.server` child per loaded model.

Lives in the app process and only spawns children (never imports MLX).
Every request reaches an engine through `Pool.route`/`Pool.acquire`, which
finds the model's engine or admits a new one (evicting idle engines in LRU
order, or refusing at once when the model can't fit), then queues the
request on that engine's priority slots. Pinned models (a role's idle
choice "pinned", or Scribe's own cleanup model on "Never", #196) start at
once and are never evicted or idled out. An idle watcher stops unpinned
engines after their idle timeout.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from snoozy_scribe.activity import MODELS, Activity
from snoozy_scribe.server import models
from snoozy_scribe.server.engine import Engine, EngineStartError
from snoozy_scribe.sysutil import folder_bytes, format_gb, ram_bytes

log = logging.getLogger(__name__)

__all__ = ["EngineStartError"]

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

# How often the idle watcher checks; an unload lands within this of its timeout.
IDLE_CHECK_SECONDS = 5.0

# A pinned engine that crashes is restarted at most this often (#196).
RESPAWN_LIMIT = 3
RESPAWN_WINDOW_SECONDS = 300.0

# Request priorities, from the caller (never from a header): Scribe's own
# in-process callers before every HTTP client.
SCRIBE = 0
CLIENT = 1

# The pin owners (and load-notice roles) of Scribe's own models: dictation
# cleanup (#196), dictation speech-to-text (#204) and the Chat window
# (#235). Not client-facing roles: never in models.ROLES. Cleanup comes
# first, so a respawn of a model it shares warms with its prompt prefix.
SCRIBE_CLEANUP = "cleanup"
SCRIBE_STT = "dictation-stt"
SCRIBE_CHAT = "chat-window"
SCRIBE_OWNERS = (SCRIBE_CLEANUP, SCRIBE_STT, SCRIBE_CHAT)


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


class MemoryBusy(PoolError):
    """503: busy engines hold the memory a new model needs; it frees up."""

    def __init__(self, model: str, holders: list[str]) -> None:
        super().__init__(
            f"Not enough memory to load {model} while {', '.join(holders) or 'other models'} "
            f"{'is' if len(holders) == 1 else 'are'} in use. Try again in {MEMORY_RETRY_AFTER} s."
        )
        self.holders = holders


class MemoryNever(PoolError):
    """507: the model can't fit beside the pinned models, or at all."""

    def __init__(self, model: str, need: int, limit: float, holders: list[str], cap: bool = False) -> None:
        share = f"{int(models.MEMORY_LIMIT * 100)}% of this Mac's {format_gb(ram_bytes())} of memory"
        if cap:
            text = f"Models kept loaded ({', '.join(holders)}) take every engine, so {model} can't load."
        elif holders:
            text = (
                f"{model} needs {format_gb(need)}; with the models kept loaded ({', '.join(holders)}) "
                f"that's more than {share}."
            )
        else:
            text = f"{model} needs {format_gb(need)}, more than {share}."
        super().__init__(
            f"{text} Use a smaller model, stop keeping a model loaded in Settings › Models, "
            "or set server.allow_over_memory: true in config.yaml."
        )
        self.holders = holders


def idle_expired(now: float, busy: bool, last_used: float, timeout: float | None) -> bool:
    """Whether an engine unused since `last_used` should stop: nothing in
    flight, queued or loading (`busy`), and `timeout` seconds passed (None:
    never)."""
    return not busy and timeout is not None and now - last_used >= timeout


def respawn_allowed(history: list[float], now: float) -> bool:
    """Whether a crashed pinned engine may restart now, given when it was
    restarted before (`history`, time.monotonic): at most RESPAWN_LIMIT in
    any RESPAWN_WINDOW_SECONDS."""
    recent = [t for t in history if now - t < RESPAWN_WINDOW_SECONDS]
    return len(recent) < RESPAWN_LIMIT


def estimate_bytes(model: str) -> int:
    """`model`'s size on disk: a local folder's files, a downloaded repo's
    cache, else 0."""
    path = Path(model).expanduser()
    if path.is_dir():
        return folder_bytes(path, follow_symlinks=True)
    if "/" in model or models.is_downloaded(model):
        return models.downloaded_size(model)
    return 0


class _Entry:
    """One engine in the pool, with its slots. Guarded by the pool's lock."""

    _ids = itertools.count()

    def __init__(self, engine: Engine, estimate: int) -> None:
        self.engine = engine
        self.estimate = estimate
        self.slots = Slots()
        self.order = next(self._ids)
        # Set once it left the map (stopped, evicted, failed to start).
        self.removed = False
        # Set once its child reached running (so an exit is a crash, not a
        # failed start).
        self.ran = False
        # Set when the engines evicted to make room for it have exited.
        self.room = threading.Event()
        self.room.set()
        # Requests queued or running for Scribe's own tools over the lease
        # socket: they keep the engine when the gateway closes.
        self.borrowed = 0

    @property
    def model(self) -> str:
        return self.engine.model

    def bytes(self) -> int:
        return max(self.engine.footprint() or 0, self.estimate + ENGINE_OVERHEAD_BYTES)


class Lease:
    """A granted request on one engine: send to `base_url`, then release()."""

    def __init__(self, pending: Pending, base_url: str) -> None:
        self._pending = pending
        self.base_url = base_url

    @property
    def model(self) -> str:
        return self._pending.entry.model

    def load_done(self, ok: bool) -> None:
        """The response headers arrived (`ok`: below 400): a load this
        request started has ended. A failed first load stops the engine on
        release."""
        self._pending._end_load(ok, answered=True)

    def release(self) -> None:
        """The response ended; frees the slot. Idempotent."""
        self._pending._finish()


class Pending:
    """A request routed to an engine, not yet granted a slot. wait() blocks
    until it runs; cancel() gives the place up. Thread-safe."""

    def __init__(
        self, pool: Pool, entry: _Entry, ticket: Ticket, role: str | None, created: bool, borrowed: bool = False
    ) -> None:
        self.pool = pool
        self.entry = entry
        self.ticket = ticket
        self.role = role
        self.created = created
        self.borrowed = borrowed
        self._lock = threading.Lock()
        self._done = False
        self._loading = False
        self._load_failed = False

    def wait(self, timeout: float = 120) -> Lease:
        """Block for a slot, then start the engine if needed. Raises
        EngineStartError (the engine failed or stopped) or PoolError
        (cancelled); either way nothing is left to release."""
        entry = self.entry
        entry.room.wait()
        if not self.ticket.wait() or self._done:
            self._finish()
            raise PoolError("The request was cancelled.")
        if entry.removed:
            self._finish()
            raise EngineStartError("The model engine stopped before the request could run. Try again.")
        if self.role is not None and entry.engine.begin_model_load(self.role):
            with self._lock:
                self._loading = True
        try:
            base_url = entry.engine.ensure_running(timeout)
        except EngineStartError:
            self.pool._start_failed(entry)
            self._finish()
            raise
        if entry.removed or self._done:
            self._finish()
            raise EngineStartError("The model engine stopped before the request could run. Try again.")
        return Lease(self, base_url)

    def cancel(self) -> None:
        """Give up the request, waiting or granted. Idempotent."""
        self._finish()

    def _end_load(self, ok: bool, answered: bool = False) -> None:
        with self._lock:
            loading, self._loading = self._loading, False
            if loading and answered and not ok:
                self._load_failed = True
        if loading:
            self.entry.engine.end_model_load(self.role, ok=ok)

    def _finish(self) -> None:
        with self._lock:
            if self._done:
                return
            self._done = True
        self._end_load(False)
        if self.borrowed:
            with self.pool._lock:
                self.entry.borrowed -= 1
        self.entry.slots.cancel(self.ticket)
        self.entry.engine.end_request()
        if self._load_failed:
            self.pool._failed_load(self.entry)


class Pool:
    """The running engines, keyed by model. on_change(state) fires (any
    thread) when an engine starts, stops or leaves, with the aggregate state;
    on_model_loading(role, started) when the first load for a role begins
    across all engines and when the last one ends. Each busy engine counts
    in `activity` (default activity.MODELS) while it's busy."""

    def __init__(
        self,
        on_change: Callable[[str], None] | None = None,
        on_model_loading: Callable[[str, bool], None] | None = None,
        engine_factory: Callable[..., Engine] = Engine,
        activity: Activity | None = None,
    ) -> None:
        self.on_change = on_change
        # Busy engines count as model work (the menu bar's writing quill).
        self._activity = activity if activity is not None else MODELS
        self.on_model_loading = on_model_loading
        self._engine_factory = engine_factory
        self._lock = threading.RLock()
        self._engines: dict[str, _Entry] = {}
        # Evicted or stopped engines until they exit: still counted.
        self._stopping: list[_Entry] = []
        # model -> its pin owners in pin order (roles, or SCRIBE_OWNERS); a
        # model is pinned while it has any.
        self._pinned: dict[str, list[str]] = {}
        # Scribe owner -> its model and idle timeout (None: never).
        self._scribe: dict[str, str] = {}
        # Scribe owner -> the chat messages its pin warms with (its prompt
        # prefix); absent: the owner's plain warm-up.
        self._scribe_warm: dict[str, Callable[[], list[dict]]] = {}
        # model -> when its pinned engine was restarted after a crash.
        self._respawns: dict[str, list[float]] = {}
        # Per role, engines with a load in progress (decision 12).
        self._loads: dict[str, int] = {}
        self._idle_stop = threading.Event()
        self._idle_thread: threading.Thread | None = None

    # -- memory ----------------------------------------------------------

    @staticmethod
    def limit() -> float:
        return ram_bytes() * models.MEMORY_LIMIT

    @staticmethod
    def estimate(model: str) -> int:
        return estimate_bytes(model)

    # -- routing ---------------------------------------------------------

    def route(self, model: str, role: str | None, priority: int, borrowed: bool = False) -> Pending:
        """Find or admit `model`'s engine and queue a request on it. Never
        blocks on slots or starts. Raises QueueFull, MemoryBusy or
        MemoryNever. `borrowed`: a Scribe tool's request over the lease
        socket, which keeps the engine through stop_all_but_scribe."""
        estimate = None if model in self._engines else self.estimate(model)
        with self._lock:
            entry, created = self._find_or_admit(model, estimate)
            entry.engine.begin_request()
            try:
                ticket = entry.slots.enqueue(priority)
            except QueueFull:
                entry.engine.end_request()
                raise QueueFull(model) from None
            if borrowed:
                entry.borrowed += 1
        self._start_idle_watcher()
        return Pending(self, entry, ticket, role, created, borrowed)

    def acquire(self, model: str, role: str | None, priority: int) -> Lease:
        """route() then wait(): blocks until the request may run."""
        return self.route(model, role, priority).wait()

    def _find_or_admit(self, model: str, estimate: int | None) -> tuple[_Entry, bool]:
        """Caller holds _lock."""
        entry = self._engines.get(model)
        if entry is not None:
            return entry, False
        if estimate is None:
            estimate = self.estimate(model)
        need = estimate + ENGINE_OVERHEAD_BYTES
        limit = self.limit()
        result = admit(self._views(), need, limit, MAX_ENGINES, models.allow_over_memory())
        if result.kind == "never":
            pinned = sum(1 for e in self._engines.values() if e.model in self._pinned)
            raise MemoryNever(model, need, limit, result.holders, cap=pinned >= MAX_ENGINES)
        if result.kind == "busy":
            raise MemoryBusy(model, result.holders)
        evicted = [self._engines[name] for name in result.evict]
        entry = _Entry(self._make_engine(model), estimate)
        self._engines[model] = entry
        if evicted:
            log.info("model server: unloading %s to make room for %s", ", ".join(result.evict), model)
            entry.room.clear()
            self._remove(evicted)
            threading.Thread(
                target=self._stop_entries, args=(evicted, entry.room), name="engine-evict", daemon=True
            ).start()
        return entry, True

    def _views(self) -> list[EngineView]:
        """Caller holds _lock. Stopping engines count as busy: their memory
        frees soon, and they can't be evicted twice."""
        views = [
            EngineView(e.model, e.bytes(), e.model in self._pinned, e.engine.busy, e.engine.last_used)
            for e in self._engines.values()
        ]
        views += [EngineView(e.model, e.bytes(), False, True, e.engine.last_used) for e in self._stopping]
        return views

    def _make_engine(self, model: str) -> Engine:
        engine = self._engine_factory(model, None, None)
        engine.on_change = lambda state, engine=engine: self._engine_changed(engine, state)
        engine.on_model_loading = self._engine_loading
        engine.on_busy = lambda busy: self._activity.begin() if busy else self._activity.end()
        return engine

    def _remove(self, entries: list[_Entry]) -> None:
        """Take entries out of the map into _stopping. Caller holds _lock."""
        for entry in entries:
            if self._engines.get(entry.model) is entry:
                del self._engines[entry.model]
            entry.removed = True
            self._stopping.append(entry)

    def _stop_entries(self, entries: list[_Entry], done: threading.Event | None = None) -> None:
        """Stop removed engines, outside the lock. Blocks."""
        try:
            for entry in entries:
                try:
                    entry.engine.stop()
                except Exception:
                    log.exception("model server: stopping the engine for %s failed", entry.model)
                with self._lock:
                    if entry in self._stopping:
                        self._stopping.remove(entry)
        finally:
            if done is not None:
                done.set()
            self._notify_change()

    def _start_failed(self, entry: _Entry) -> None:
        with self._lock:
            if entry.removed or entry.engine.running:
                return
            if self._engines.get(entry.model) is entry:
                del self._engines[entry.model]
            entry.removed = True
        self._notify_change()

    def _failed_load(self, entry: _Entry) -> None:
        """A request's first load of this engine's model answered >= 400:
        stop it unless something else uses it (decision 2)."""
        with self._lock:
            if entry.removed or entry.engine.loaded or entry.engine.busy or entry.model in self._pinned:
                return
            log.info("model server: %s failed to load, stopping its engine", entry.model)
            self._remove([entry])
        self._stop_entries([entry])

    # -- engine callbacks ------------------------------------------------

    def _engine_changed(self, engine: Engine, state: str) -> None:
        respawn = None
        with self._lock:
            entry = self._engines.get(engine.model)
            ours = entry is not None and entry.engine is engine
            if ours and state == "running":
                entry.ran = True
            elif ours and state == "stopped" and not engine.busy:
                # Exited on its own (a crash): leaves the map. A pinned
                # model stays recorded and restarts (decision 6, #196).
                del self._engines[engine.model]
                entry.removed = True
                owners = self._pinned.get(engine.model)
                if entry.ran and owners:
                    # A Scribe pin first: it warms with cleanup's prefix
                    # and its load is no one's toast (#201).
                    scribe = [o for o in owners if o in SCRIBE_OWNERS]
                    respawn = (engine.model, (scribe or owners)[0])
        if respawn is not None:
            self._respawn(*respawn)
        self._notify_change()

    def _respawn(self, model: str, owner: str) -> None:
        """Restart a crashed pinned engine on a thread, within the limit."""
        now = time.monotonic()
        with self._lock:
            history = self._respawns.setdefault(model, [])
            if not respawn_allowed(history, now):
                log.warning("model server: %s keeps crashing, not restarting it", model)
                return
            history[:] = [t for t in history if now - t < RESPAWN_WINDOW_SECONDS] + [now]
        log.info("model server: the engine for %s exited, restarting it", model)

        def work() -> None:
            try:
                self._pin(model, owner)
            except (PoolError, EngineStartError) as e:
                log.warning("model server: couldn't restart %s: %s", model, e)

        threading.Thread(target=work, name="engine-respawn", daemon=True).start()

    def _engine_loading(self, role: str, started: bool) -> None:
        with self._lock:
            count = self._loads.get(role, 0)
            if started:
                self._loads[role] = count + 1
                fire = count == 0
            else:
                if count <= 1:
                    self._loads.pop(role, None)
                else:
                    self._loads[role] = count - 1
                fire = count == 1
        if fire and self.on_model_loading is not None:
            try:
                self.on_model_loading(role, started)
            except Exception:
                log.exception("model server: on_model_loading failed")

    def _notify_change(self) -> None:
        if self.on_change is None:
            return
        try:
            self.on_change(self.state)
        except Exception:
            log.exception("model server: on_change failed")

    # -- pinning ---------------------------------------------------------

    def pin(self, model: str, role: str) -> bool:
        """Keep `model` loaded for `role` (a role or a SCRIBE_OWNERS owner): start its
        engine and warm it. Never evicted or idled out. Blocks; returns
        whether the warm-up loaded it. Raises MemoryBusy, MemoryNever or
        EngineStartError. Resets the crash-restart limit."""
        with self._lock:
            self._respawns.pop(model, None)
        return self._pin(model, role)

    def _pin(self, model: str, role: str) -> bool:
        estimate = None if model in self._engines else self.estimate(model)
        with self._lock:
            entry, _created = self._find_or_admit(model, estimate)
            owners = self._pinned.setdefault(model, [])
            if role not in owners:
                owners.append(role)
        self._notify_change()
        entry.room.wait()
        warm = self._scribe_warm.get(role)
        try:
            return entry.engine.warm(role, warm() if warm is not None else None)
        except EngineStartError:
            self._start_failed(entry)
            raise

    def unpin(self, model: str, owner: str | None = None) -> None:
        """Drop `owner`'s pin on `model` (None: every role's, never a Scribe owner's).
        With no owner left the engine becomes an ordinary one, under its idle
        timeout."""
        with self._lock:
            self._drop_owner(model, owner)
            entry = self._engines.get(model)
        if entry is not None:
            entry.engine.touch()
            self._start_idle_watcher()
        self._notify_change()

    def _drop_owner(self, model: str, owner: str | None) -> None:
        """Caller holds _lock."""
        owners = self._pinned.get(model)
        if owners is None:
            return
        if owner is None:
            owners[:] = [o for o in owners if o in SCRIBE_OWNERS]
        elif owner in owners:
            owners.remove(owner)
        if not owners:
            del self._pinned[model]

    def pinned(self) -> dict[str, str]:
        """model -> the first owner it's pinned for."""
        with self._lock:
            return {model: owners[0] for model, owners in self._pinned.items()}

    def owners(self, model: str) -> list[str]:
        """Everything pinning `model`, in pin order."""
        with self._lock:
            return list(self._pinned.get(model, []))

    # -- Scribe's own models (#196, #204) ---------------------------------

    def scribe_models(self) -> dict[str, str]:
        """Scribe owner -> the model it runs on (owners with none left out)."""
        with self._lock:
            return dict(self._scribe)

    def keep_for_scribe(
        self,
        owner: str,
        model: str | None,
        warm_messages: Callable[[], list[dict]] | None = None,
        *,
        stop_old: bool = True,
    ) -> None:
        """Record Scribe owner `owner`'s model. A model set to Keep loaded
        (models.model_idle PINNED, #219) is pinned under `owner`, starting it
        now; otherwise it's an ordinary engine, started on first use, under
        its own idle timeout. `model=None` forgets it. A model no Scribe
        owner uses any more is stopped unless a pin holds it, or unless
        `stop_old` is False: then it only loses this owner and its pin, and
        unloads on its own idle timeout (the Chat window's model popup, #235,
        so flipping between two models doesn't reload each one).
        `warm_messages` returns what the pin and a crash restart warm with
        (called each time, so a prompt edit applies), so the engine caches
        cleanup's prompt prefix (#201). Blocks (a pin warms the model); a pin
        failure is logged."""
        with self._lock:
            if warm_messages is None:
                self._scribe_warm.pop(owner, None)
            else:
                self._scribe_warm[owner] = warm_messages
            old = self._scribe.get(owner)
            if model:
                self._scribe[owner] = model
            else:
                self._scribe.pop(owner, None)
            if old is not None and old != model:
                self._drop_owner(old, owner)
            still_used = old in self._scribe.values()
            stop_now = stop_old and old is not None and old != model and old not in self._pinned and not still_used
        if stop_now:
            self._stop_if_unpinned(old)
        elif old is not None and old != model:
            self.unpin(old, owner)
        if model is not None:
            self._sync_scribe_pin(owner, model)

    def refresh_scribe_pins(self) -> None:
        """Pin or unpin each Scribe owner's model per its unload setting (a
        Keep loaded model that isn't downloaded yet waits for its next use).
        Blocks (pins warm their model)."""
        with self._lock:
            owners = dict(self._scribe)
        for owner, model in owners.items():
            self._sync_scribe_pin(owner, model, downloaded_only=True)

    def _sync_scribe_pin(self, owner: str, model: str, downloaded_only: bool = False) -> None:
        keep = models.model_idle(model) == models.PINNED
        held = owner in self.owners(model)
        if not keep and held:
            self.unpin(model, owner)
        elif keep and not held:
            if downloaded_only and not models.is_downloaded(model):
                return
            try:
                self.pin(model, owner)
            except (PoolError, EngineStartError) as e:
                log.warning("model server: couldn't keep %s loaded for %s: %s", model, owner, e)

    def _stop_if_unpinned(self, model: str) -> None:
        with self._lock:
            entry = self._engines.get(model)
            if entry is None or model in self._pinned:
                return
            self._remove([entry])
        self._stop_entries([entry])

    # -- stopping --------------------------------------------------------

    def stop(self, model: str) -> None:
        """Stop `model`'s engine and forget its role pins (Scribe's stays, so
        its next use pins it again). Blocks."""
        with self._lock:
            self._drop_owner(model, None)
            entry = self._engines.get(model)
            if entry is None:
                return
            self._remove([entry])
        self._stop_entries([entry])

    def stop_unpinned(self) -> None:
        """Stop every engine not pinned ("Unload models"). Blocks."""
        with self._lock:
            entries = [e for e in self._engines.values() if e.model not in self._pinned]
            self._remove(entries)
        if entries:
            self._stop_entries(entries)

    def stop_all_but_scribe(self) -> None:
        """Stop every engine except Scribe's own models' and those a Scribe
        tool has borrowed over the lease socket (they idle out later), and
        forget every role pin (the gateway closed; it re-pins when it opens).
        Blocks."""
        with self._lock:
            for model in list(self._pinned):
                self._drop_owner(model, None)
            scribe = set(self.scribe_models().values())
            entries = [e for e in self._engines.values() if e.model not in scribe and not e.borrowed]
            self._remove(entries)
        if entries:
            self._stop_entries(entries)

    def shutdown(self) -> None:
        """Stop every engine and the idle watcher. Pins are kept, so the
        next start pins the same models. Blocks."""
        self._idle_stop.set()
        with self._lock:
            self._remove(list(self._engines.values()))
            entries = list(self._stopping)
        self._stop_entries(entries)

    # -- reading ---------------------------------------------------------

    @property
    def state(self) -> str:
        """running if any engine runs, else starting if any is starting,
        else stopped."""
        with self._lock:
            states = {e.engine.state for e in self._engines.values()}
        if "running" in states:
            return "running"
        return "starting" if "starting" in states else "stopped"

    def snapshot(self) -> list[dict]:
        """The engines in the map, oldest first: model, roles (assigned),
        scribe (the Scribe owners using it, in SCRIBE_OWNERS order, #196,
        #204; never sent to clients), state (starting, loading, running,
        idle), pinned, memory_bytes, pid."""
        with self._lock:
            entries = sorted(self._engines.values(), key=lambda e: e.order)
            pinned = dict(self._pinned)
            scribe = self.scribe_models()
        rows = []
        for entry in entries:
            engine = entry.engine
            if engine.state == "starting":
                state = "starting"
            elif engine.loading:
                state = "loading"
            elif engine.state == "running":
                state = "running" if engine.busy else "idle"
            else:
                state = "starting"  # admitted, not spawned yet
            rows.append({
                "model": entry.model,
                "roles": [role for role in models.ROLES if models.assigned(role) == entry.model],
                "scribe": [owner for owner in SCRIBE_OWNERS if scribe.get(owner) == entry.model],
                "state": state,
                "pinned": entry.model in pinned,
                "memory_bytes": entry.bytes(),
                "pid": engine.pid,
            })  # fmt: skip
        return rows

    def pids(self) -> list[int]:
        """Every running engine child's pid, oldest first (stopping ones too)."""
        with self._lock:
            entries = sorted([*self._engines.values(), *self._stopping], key=lambda e: e.order)
        return [pid for pid in (e.engine.pid for e in entries) if pid is not None]

    # -- idle unload -----------------------------------------------------

    def idle_timeout(self, model: str) -> float | None:
        """`model`'s own unload setting (#219) in seconds, else the default
        idle time; None when it's Never or Keep loaded."""
        return models.model_idle_timeout(model)

    def _start_idle_watcher(self) -> None:
        with self._lock:
            if self._idle_thread is not None and self._idle_thread.is_alive():
                return
            self._idle_stop.clear()
            self._idle_thread = threading.Thread(target=self._idle_loop, name="engine-idle", daemon=True)
            self._idle_thread.start()

    def _idle_loop(self) -> None:
        while not self._idle_stop.wait(IDLE_CHECK_SECONDS):
            try:
                self.idle_tick()
            except Exception:
                log.exception("model server: idle check failed")

    def idle_tick(self, now: float | None = None) -> list[str]:
        """Stop every unpinned running engine past its idle timeout, and drop
        unused ones whose child is gone. Returns the models stopped."""
        with self._lock:
            gone = [
                e
                for e in self._engines.values()
                if e.model not in self._pinned and e.engine.state == "stopped" and not e.engine.busy
            ]
            for entry in gone:
                del self._engines[entry.model]
                entry.removed = True
            candidates = [
                e for e in self._engines.values() if e.model not in self._pinned and e.engine.state == "running"
            ]
        timeouts = {e.model: self.idle_timeout(e.model) for e in candidates}
        now = time.monotonic() if now is None else now
        with self._lock:
            expired = [
                e
                for e in candidates
                if self._engines.get(e.model) is e
                and e.model not in self._pinned
                and idle_expired(now, e.engine.busy, e.engine.last_used, timeouts[e.model])
            ]
            self._remove(expired)
        if gone and not expired:
            self._notify_change()
        if expired:
            log.info("model server: idle, unloading %s", ", ".join(e.model for e in expired))
            self._stop_entries(expired)
        return [e.model for e in expired]
