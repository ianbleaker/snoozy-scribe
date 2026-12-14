"""The engine's optional dependencies that change its speed, not its output."""

import importlib.util


def test_psutil_is_installed():
    # mlx_vlm's prefix cache (apc._free_ram_bytes) reads free RAM before every
    # prefill and store. Without psutil it spawns vm_stat instead, silently
    # adding about 100 ms to each cleanup request (#200).
    assert importlib.util.find_spec("psutil") is not None
