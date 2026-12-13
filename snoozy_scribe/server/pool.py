"""The engine pool (#165): one `mlx_vlm.server` child per loaded model.

Lives in the app process and only spawns children (never imports MLX).
"""

from __future__ import annotations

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
