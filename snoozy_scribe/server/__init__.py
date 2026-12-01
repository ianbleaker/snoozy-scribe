"""The local model server: a localhost gateway in front of an on-demand
`mlx_vlm.server` child. See docs/model-server.md.

`models` resolves roles to models and checks the cache, `engine` runs the
child process, `gateway` serves the HTTP API. None of them imports MLX: only
the engine child loads models.
"""
