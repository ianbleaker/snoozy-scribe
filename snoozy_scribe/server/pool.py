"""The engine pool (#165): one `mlx_vlm.server` child per loaded model.

Lives in the app process and only spawns children (never imports MLX).
"""

from __future__ import annotations

GIB = 1024**3

# Memory an engine child takes before it loads a model, rounded up to 0.25
# GiB (measured 0.11 GiB with mlx_vlm 0.8.4; see the design doc's "Engine
# pool (#165)" section).
ENGINE_OVERHEAD_BYTES = GIB // 4
