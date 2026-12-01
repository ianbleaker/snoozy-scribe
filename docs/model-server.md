# Model server

snoozy-scribe can host local models for other apps on the same Mac: chat, speech-to-text and text-to-speech behind one OpenAI-compatible API on `127.0.0.1`. This page is for authors of those client apps. Scribe's own dictation and session transcription don't go through it.

## Turning it on

It is off by default. Tick **Model server** in the menu-bar menu (or turn it on in **Settings… › Models**), or set `server.enabled: true` in `settings/config.yaml` under `~/Library/Application Support/snoozy-scribe/`. The menu choice is saved and overrides the config. The menu shows the server's state (off, idle, loading…, or running with the models' approximate size) and, while models are loaded, **Unload models**.

Turning it on only starts a small gateway. Models load on the first request (about 5-10 s) and unload after `server.idle_minutes` (default 10) with no requests, or from **Unload models**. The gateway keeps listening either way, so a client never has to start anything.

## Finding it

While the server is on, Scribe writes `~/Library/Application Support/snoozy-scribe/server.json` (or `$SNOOZY_SCRIBE_HOME/server.json`):

```json
{
  "version": 1,
  "url": "http://127.0.0.1:52710",
  "pid": 12345,
  "engine_pid": null
}
```

- `url`: the base URL. Append `/v1/...`.
- `pid`: the Scribe app process.
- `engine_pid`: the model engine process while models are loaded, else `null`.

It's rewritten when models load or unload, and deleted when the server stops. If Scribe crashes, the engine exits by itself within a few seconds and the next launch removes the leftover file. Read `url` from it. If it is missing, try the fixed default `http://127.0.0.1:52710`: the server binds that port (or `server.port`) unless another program holds it, in which case it picks a free port and only `server.json` has it. A missing file plus a refused connection means the server is off or Scribe isn't running.

The server binds `127.0.0.1` only and takes no API key.

## Roles

Send a role as `model` rather than naming a model:

| Role | Used for | Default model |
| --- | --- | --- |
| `chat` | `/v1/chat/completions` | `mlx-community/gemma-4-26b-a4b-it-4bit` (`mlx-community/gemma-4-12B-it-4bit` on Macs with less than 32 GB) |
| `stt` | `/v1/audio/transcriptions` | `mlx-community/whisper-large-v3-turbo-asr-fp16` |
| `tts` | `/v1/audio/speech` | `mlx-community/Voxtral-4B-TTS-2603-mlx-4bit` |

The user picks the model behind each role (in Settings › Models, or `server.models` in config.yaml), so every client follows when it changes. A `model` that isn't a role is passed to the engine unchanged. It must already be downloaded too.

Models must be downloaded before use. The server never downloads one: a request for a model that isn't fully in the Hugging Face cache fails with `model_not_downloaded`, including one still downloading or a cancelled, partial download. The user picks, downloads and deletes models in **Settings… › Models** (the cache is `server.model_cache_dir`, else `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`, shared with other MLX tools).

## Endpoints

Served by Scribe itself, without loading any model:

- `GET /health` → `{"status": "ok", "engine": "stopped" | "starting" | "running"}`
- `GET /v1/models` → `{"object": "list", "data": [{"id": "chat", "object": "model", "model": "<repo or null>", "downloaded": true}, …]}`, one entry per role.
- `GET /v1/models/{id}` → one such entry, for a role or a model repo (`mlx-community/…`); 404 `model_not_found` for anything else.
- `GET /v1/audio/voices?language=de` → `{"voices": ["de_male", "de_female"]}`: the voices of the model assigned to `tts`, for one language (ISO 639-1; `de-AT` counts as `de`) or, without `language`, all of them.

Everything else under `/v1/` goes to the engine (`mlx_vlm.server`), after the role is swapped for its model. The first such request loads the models, so allow for it in your timeout:

- `POST /v1/chat/completions`, JSON, OpenAI shape. `"stream": true` returns server-sent events, passed through as the engine produces them.
- `POST /v1/audio/transcriptions`, multipart: `file`, `model=stt`, plus the usual OpenAI fields. Returns `{"text": …}`.
- `POST /v1/audio/speech`, JSON: `{"model": "tts", "input": …, "voice": "de_female", "response_format": "wav"}`. Returns audio bytes.

```sh
URL=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/Library/Application Support/snoozy-scribe/server.json")))["url"])')
curl -N "$URL/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"model": "chat", "stream": true, "messages": [{"role": "user", "content": "Hallo!"}]}'
curl "$URL/v1/audio/transcriptions" -F model=stt -F file=@clip.wav
```

Requests are served one at a time, so concurrent clients queue.

## Errors

Gateway errors are JSON, `{"error": {"code": "…", "message": "…"}}`, with a message fit to show the user:

| Status | `code` | Meaning |
| --- | --- | --- |
| 503 | `role_unassigned` | The user set this role to no model. |
| 503 | `model_not_downloaded` | The model isn't in the cache. The message names the repo. |
| 507 | `memory_guard` | The assigned models add up to more than 75% of the Mac's memory, so they weren't loaded. The user can pick smaller models, or tick **Allow loading anyway** in Settings › Models (`server.allow_over_memory: true` in config). |
| 502 | `engine_start_failed` | The engine didn't start. The message names its log, `~/Library/Logs/<app name> engine.log`. |
| 404 | `model_not_found` | `GET /v1/models/{id}` for something that is neither a role nor a model repo. |
| 502 | `engine_unavailable` | The engine stopped answering mid-request. The next request restarts it. |

Errors from the engine itself (a bad request body, for example) pass through with the engine's status and body.
