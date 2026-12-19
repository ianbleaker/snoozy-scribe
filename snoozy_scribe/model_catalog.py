"""The built-in catalog of curated text models, each with the least RAM a Mac
needs to run it and the uses (chat, cleanup) it's recommended for.

The catalog drives the chat and cleanup defaults, and Settings shows the picks
that fit this Mac as "Recommended for this Mac". It's a table in the package,
not a fetched list, so every entry matches the engine (mlx-vlm) version that
ships with this release, works offline and needs no hosted feed.

A pick's `min_ram` keeps its weights under about 45% of RAM, so the dictation
speech and cleanup models still fit under the engines' 75% memory limit. The
fit rule is static (`min_ram <= ram`) and never fetches a Hub size. Every
function takes an optional `ram` in bytes; None means this Mac's.
"""

from __future__ import annotations

from typing import NamedTuple

from snoozy_scribe import sysutil

CHAT = "chat"
CLEANUP = "cleanup"

GB = 1024**3


class Pick(NamedTuple):
    repo: str
    min_ram: int  # bytes
    uses: frozenset[str]
    vision: bool


# Ascending min_ram. Hub sizes (2026-12-19): 2.1, 4.8, 14.3 and 30.5 GB.
CATALOG: tuple[Pick, ...] = (
    Pick("mlx-community/Qwen3-4B-Instruct-2507-4bit", 8 * GB, frozenset({CHAT, CLEANUP}), vision=False),
    Pick("mlx-community/gemma-4-e4b-it-4bit", 16 * GB, frozenset({CHAT, CLEANUP}), vision=True),
    Pick("mlx-community/gemma-4-26b-a4b-it-4bit", 32 * GB, frozenset({CHAT}), vision=True),
    # A third-party, uncensored fine-tune, chosen knowingly as the large tier.
    Pick("nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit", 64 * GB, frozenset({CHAT}), vision=True),
)


def _ram(ram: int | None) -> int:
    return sysutil.ram_bytes() if ram is None else ram


def _for_use(use: str) -> list[Pick]:
    picks = [p for p in CATALOG if use in p.uses]
    if not picks:
        raise ValueError(f"no catalog pick for use {use!r}")
    return picks


def fits(ram: int | None = None) -> list[Pick]:
    """The picks this much RAM runs, in catalog order."""
    ram = _ram(ram)
    return [p for p in CATALOG if p.min_ram <= ram]


def recommended(use: str, ram: int | None = None) -> list[str]:
    """Repos of the fitting picks recommended for `use`, in catalog order."""
    picks = _for_use(use)
    ram = _ram(ram)
    return [p.repo for p in picks if p.min_ram <= ram]


def default_for(use: str, ram: int | None = None) -> str:
    """The default model for `use`: the fitting pick with the most min_ram.
    When none fits, the pick with the least, so there is always a default."""
    picks = _for_use(use)
    ram = _ram(ram)
    fitting = [p for p in picks if p.min_ram <= ram]
    if fitting:
        return max(fitting, key=lambda p: p.min_ram).repo
    return min(picks, key=lambda p: p.min_ram).repo


def pick(repo: str) -> Pick | None:
    """The catalog entry for `repo`, if it has one."""
    return next((p for p in CATALOG if p.repo == repo), None)
