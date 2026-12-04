"""Entry point of the engine child: run mlx_vlm.server, but die with the app.

    python -m snoozy_scribe.server.engine_child <app pid> mlx_vlm.server --host 127.0.0.1 --port N

A crashed or force-quit app can't stop its child, and the child holds 15-20
GB of unified memory. A watchdog thread checks every 2 s that the app is
still this process's parent (when it dies, the child is reparented to
launchd, so pid reuse can't fool the check) and otherwise exits at once (os._exit: nothing to flush,
and the server's own threads would otherwise keep the process alive). Then
it runs the named module (`mlx_vlm.server`) as `__main__` with the remaining
arguments, exactly as `python -m mlx_vlm.server` would. The module name is an
argument rather than a constant so it shows in the command line, where
`pgrep -f mlx_vlm.server` and the stale-engine check look for it.

Only the standard library is imported before mlx_vlm, so the watchdog is
running before the slow model-server import. engine_patches then fixes
mlx_vlm.server in place (see that module) before the server starts.
"""

from __future__ import annotations

import os
import runpy
import sys
import threading
import time

WATCH_INTERVAL = 2.0


def _watch(pid: int) -> None:
    while True:
        time.sleep(WATCH_INTERVAL)
        if os.getppid() != pid:
            print(f"engine: app process {pid} is gone, exiting", flush=True)
            os._exit(0)


def main() -> None:
    if len(sys.argv) < 3 or not sys.argv[1].isdigit():
        sys.exit("usage: python -m snoozy_scribe.server.engine_child <app pid> <module> [args]")
    parent, module = int(sys.argv[1]), sys.argv[2]
    from snoozy_scribe.tls import use_system_trust_store

    use_system_trust_store()
    threading.Thread(target=_watch, args=(parent,), name="engine-watchdog", daemon=True).start()
    from snoozy_scribe.server import engine_patches

    engine_patches.apply()
    sys.argv = [module, *sys.argv[3:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
