# Model server

snoozy-scribe can host local models for other apps on the same Mac: chat, speech-to-text and text-to-speech behind one OpenAI-compatible API on `127.0.0.1`, and optionally other devices on the local network (see [LAN access](#lan-access)). It also exposes Scribe's own dictation and audio-file-transcription pipelines (see [Scribe endpoints](#scribe-endpoints)). This page is for authors of those client apps.

## Turning it on

It is closed to other apps by default. Set **Access** to **This Mac only** in **Settings… › Sharing**, or set `server.enabled: true` in `settings/config.yaml` under `~/Library/Application Support/snoozy-scribe/`. Every server choice made in Settings (Access, the role models, ports, origins, endpoints, unload times, sampling) is saved in that file's `server:` section, so a hand edit and a Settings choice are the same thing. The API key alone is kept in `data/dictation-state.json`. **Settings… › Models › Loaded now** shows the engines' state (off, idle, loading…, or running with the models' approximate size), one row per loaded model (its roles, state and memory, with its own **Unload**, or "kept loaded" for a pinned one; Scribe's own dictation cleanup model shows as "Dictation cleanup") and, while a model that isn't pinned is loaded, **Unload models**; the menu-bar status line adds "· Server on" while it runs.

**Closed to other apps** stops only the gateway: Scribe runs its own dictation speech and cleanup models in engine processes either way, and they keep running (and keep their rows, "Dictation speech" and "Dictation cleanup") while the server is closed. Opening the server only starts a small gateway. Each model runs in its own engine process, started by the first request that names it (about 5-10 s to load). Clients on the same model share its engine and prompt cache, and switching between models never reloads another client's model. A model unloads after its own **Unload** time in **Settings… › Models** with no requests (by default **Default: unload after … minutes idle** in **Settings… › Models › Memory**, `server.idle_minutes`, default 10), from its own **Unload** in **Loaded now**, or from **Unload models**. The gateway keeps listening either way, so a client never has to start anything. The app also keeps an `engine.sock` socket in its data folder while it runs; it lends engines to Scribe's own tools such as `clean_transcript.py` and isn't a client API. Closing the server doesn't stop a model such a tool is using; it unloads after its idle time.

Each model has one unload setting, whatever uses it (a server role, dictation, or both): **Default**; one of a few durations; **Never**, which keeps it loaded once used until it's unloaded by hand or the server goes off; or **Keep loaded**, which starts it at once and never unloads it to make room for another model, as long as something uses it (an enabled role assigned to it, or Scribe's own dictation). A model nothing uses is never started for its setting. The old per-role `server.role_idle_minutes` was moved into these settings once and is now ignored. Unloading one model leaves the others, and their prompt caches, as they are. Nothing unloads while a request for it is in flight or waiting. While a request waits on a model load, the Mac shows a "Loading … model" notice (switchable per model kind in **Settings… › Appearance › Loading notices**), so clients needn't show their own.

While a request, a model load or a `/scribe/v1` job runs, the host Mac doesn't idle-sleep, so a long job isn't cut off; the display can still sleep, and closing the lid or choosing Sleep still sleeps the Mac. Turn off **Keep Mac awake while working** in **Settings… › General**, or set `keep_awake: false` in `settings/config.yaml` (the standalone `python -m snoozy_scribe.server` reads it once at start).

### Turning endpoints off

Under **Endpoints** in Settings › Sharing, each of Chat, Speech to text, Text to speech, Scribe dictation and Scribe audio file transcription can be turned off (or set `server.endpoints.<name>: false`, with names `chat`, `stt`, `tts`, `scribe_dictation`, `scribe_transcription`). All are on by default. A turned-off endpoint answers 403 `endpoint_disabled`, its role disappears from `/v1/models`, and its model is never loaded or counted toward the memory check. Chat covers `/v1/chat/completions`, `/v1/completions` and `/v1/responses`; Speech to text covers `/v1/audio/transcriptions` and `/v1/audio/translations`; Text to speech covers `/v1/audio/speech` and `/v1/audio/voices`. A request naming a turned-off role in `model` is refused on any path.

## Finding it

While the server is on, Scribe writes `~/Library/Application Support/snoozy-scribe/server.json` (or `$SNOOZY_SCRIBE_HOME/server.json`):

```json
{
  "version": 1,
  "url": "http://127.0.0.1:52710",
  "pid": 12345,
  "engine_pid": 23456,
  "engine_pids": [23456, 23457]
}
```

- `url`: the base URL. Append `/v1/...`.
- `pid`: the Scribe app process.
- `engine_pids`: every engine process (one per loaded model), oldest first; empty while none is loaded.
- `engine_pid`: the oldest of those, else `null`. Kept for clients that read only this.
- `api_key`, `lan_urls` and `lan_pin`: only while LAN access is on. The key every request needs, the HTTPS URLs another device uses (this Mac's `.local` name, then its IPv4 address), and the certificate's key pin (see [LAN access](#lan-access)).

The file is readable only by your user (mode 0600), since it can hold the key.

It's rewritten when models load or unload, and deleted when the server stops. If Scribe crashes, the engines exit by themselves within a few seconds and the next launch removes the leftover file. Read `url` from it. If it is missing, try the fixed default `http://127.0.0.1:52710`: the server binds that port (or the one set under Advanced in Settings › Sharing, `server.port`) unless another program holds it, in which case it picks a free port and only `server.json` has it. A missing file plus a refused connection means the server is off or Scribe isn't running.

### LAN access

Off by default: the server listens on `127.0.0.1` only and takes no key. Choose **This Mac and local network** under **Access** in **Settings… › Sharing** (or set `server.lan_access: true`) to let other devices in:

- Other devices connect over **HTTPS** on a second port, `server.lan_port` (default: `server.port` + 1, so 52711). Both ports are set under **Advanced** in **Settings… › Sharing** and apply the next time the server starts (turn **Access** off and on). Apps on this Mac keep using plain HTTP at `url`; the plain port is never reachable from the network. Switching LAN access restarts the server, which unloads its models and drops running transcription jobs.
- Every request then needs `Authorization: Bearer <key>`, on either port, including requests from this Mac, so one rule covers every client. The key is shown (with **Copy** and **Regenerate…**) in Settings and is `api_key` in `server.json`. Regenerating takes effect at once, with no restart.
- Settings shows the addresses to use; `lan_urls` in `server.json` lists them too. Not every client resolves `.local` names, so the IP form is listed as well.
- The certificate is issued by a CA that Scribe creates on this Mac, so clients must be told to trust it. Either way works:
  - **Pin it.** Settings › Sharing › **Certificate** shows the pin (also `lan_pin` in `server.json` and `pin` in the Bonjour record), in the form `curl --pinnedpubkey` takes. It is the SHA-256 of the certificate's public key, base64-encoded. The key is kept when the certificate is reissued for a new address, so the pin doesn't change.
  - **Install it.** **Export…** saves the CA as a `.pem`. On another Mac, open it and set it to Always Trust in Keychain Access. On iPhone or iPad, AirDrop it, install the profile in Settings › General › VPN & Device Management, then turn it on in Settings › General › About › Certificate Trust Settings. Normal HTTPS verification then works for the `.local` name and the IP address. The CA is limited to `.local` names and private addresses (10/8, 172.16/12, 192.168/16, 169.254/16, 100.64/10 as Tailscale uses, and 127/8), so a device that installs it trusts it for nothing else. A CA exported before this limit existed (before #138) still works but isn't limited: export and install it again to get the limit. If this Mac's address is outside those ranges, it's left out of the certificate and of the addresses Settings and `lan_urls` list: use the `.local` name.
- The server is advertised over Bonjour as `_snoozy-scribe._tcp` while LAN access is on, with TXT keys `version=1`, `tls=1` and `pin=sha256//…`. Browse with `dns-sd -B _snoozy-scribe._tcp` (or `NWBrowser` / `NSNetServiceBrowser`); the resolved port is the HTTPS port.
- `path` inputs to the Scribe endpoints are refused from other devices (403 `path_not_allowed`): upload the file as `file` instead. So is a `model` that names a folder on this Mac rather than a role or a Hub repo.
- With the macOS firewall on, macOS may ask once whether to accept incoming connections. macOS may also ask once to allow local-network access, for the Bonjour advert.
- If a configured port is already taken on this Mac (the other build's server, say), a free port is used: read it from Settings, `server.json` or the Bonjour record.

From another device:

```sh
KEY=...   # Settings › Sharing › API key
PIN=...   # Settings › Sharing › Certificate (sha256//...)
curl --pinnedpubkey "$PIN" -k https://my-mac.local:52711/v1/models -H "Authorization: Bearer $KEY"
# or, with the exported CA:
curl --cacert "snoozy-scribe Local CA.pem" https://my-mac.local:52711/v1/models -H "Authorization: Bearer $KEY"
```

`-k` only skips the CA check; `--pinnedpubkey` still refuses any other certificate.

### Web pages

The server is for apps, so it refuses every request that carries an `Origin` header (that is, from a web page) with 403 `browser_request`, on every path. Otherwise any site you visit could make the server load its models. Native clients send no `Origin` and are unaffected.

If a local app serves its UI as a web page (a chat front end on `http://localhost:3000`, say), add its origin to **Allowed browser origins**, one per line, under **Advanced** in **Settings… › Sharing** (or `server.allowed_origins` in `settings/config.yaml`, which is where the Settings list is saved):

```yaml
server:
  allowed_origins:
    - http://localhost:3000
```

- Entries are exact origins: scheme, host and port, as the browser sends them. There are no wildcards, since `http://localhost:*` would admit any local web server, including a hostile one. A trailing `/` is ignored.
- An allowed origin may call `/health` and everything under `/v1/`, and gets CORS headers so the page can read the reply and send JSON. `/scribe/v1` never accepts a browser, allowed or not.
- The list is read when the server starts: after a change, turn **Access** off and on in Settings › Sharing.

The plain-HTTP listener also checks `Host`: a request addressed to anything but `127.0.0.1`, `localhost` or `[::1]` (with any port) gets 403 `invalid_host`. That stops DNS rebinding, where a site points its own hostname at `127.0.0.1` to read the replies. The HTTPS (LAN) listener skips this check, since every request there needs the API key.

## Roles

Send a role as `model` rather than naming a model:

| Role | Used for | Default model |
| --- | --- | --- |
| `chat` | `/v1/chat/completions` | By the Mac's memory: `mlx-community/Qwen3-4B-Instruct-2507-4bit` below 16 GB, `mlx-community/gemma-4-e4b-it-4bit` for 16–31 GB, `mlx-community/gemma-4-26b-a4b-it-4bit` for 32–63 GB, `nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit` from 64 GB |
| `stt` | `/v1/audio/transcriptions` | `mlx-community/whisper-large-v3-turbo-asr-fp16` |
| `tts` | `/v1/audio/speech` | `mlx-community/Voxtral-4B-TTS-2603-mlx-4bit` |

The user picks the model behind each role (in Settings › Sharing, or `server.models` in config.yaml, where a `null` role means None), so every client follows when it changes. Each role's list holds the models of its kind from **Settings… › Models** (text for `chat`, speech for `stt`, voice for `tts`) and leaves out the ones the engine can't load, such as a Whisper repo in the older MLX Whisper layout (`mlx-community/whisper-large-v3-turbo`; the `stt` role needs an HF-layout repo like the default). The Chat window has its own default model, set in Settings › Chat, so changing the `chat` role for other apps doesn't change it. The window doesn't go through the server at all: it runs on Scribe's own engines, so Sharing's settings and endpoint switches don't affect it. A `model` that isn't a role must be a model repo (`org/name`) or, from this Mac only, a local model folder. A repo that isn't downloaded answers 503 `model_not_downloaded` (below). Any other name answers 404 `model_not_found` unless it is a downloaded model, before any engine starts (it used to be passed through to the engine). A request to a role's path (`/v1/chat/completions`, `/v1/audio/transcriptions`, …) without a `model` uses that role's model; any other path without one answers 400 `model_required`.

Models must be downloaded before use. The server never downloads one: a request for a model that isn't fully in the Hugging Face cache fails with `model_not_downloaded`, including one still downloading or a cancelled, partial download. The user adds, downloads and deletes models in **Settings… › Models** (and picks one per role in **Settings… › Sharing**) (the cache is `model_cache_dir`, else `server.model_cache_dir`, else `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`, shared with other MLX tools and with dictation and audio file transcription).

## Endpoints

[model-server-openapi.json](model-server-openapi.json) is an OpenAPI 3 schema of the gateway's own routes (`/health`, `/v1/models`, `/v1/audio/voices` and `/scribe/v1/...`), generated from the code. The proxied engine endpoints below aren't in it.

Served by Scribe itself, without loading any model:

- `GET /health` → `{"status": "ok", "engine": "stopped" | "starting" | "running", "engines": [{"model": "<repo>", "roles": ["chat"], "state": "starting" | "loading" | "running" | "idle", "pinned": false, "memory_bytes": 33019904000}, …]}`. `engine` sums up the engines: `running` if any runs, else `starting` if any is starting.
- `GET /v1/models` → `{"object": "list", "data": [{"id": "chat", "object": "model", "model": "<repo or null>", "downloaded": true}, …]}`, one entry per role.
- `GET /v1/models/{id}` → one such entry, for a role or a model repo (`mlx-community/…`); 404 `model_not_found` for anything else.
- `GET /v1/audio/voices?language=de` → `{"voices": ["de_male", "de_female"]}`: the voices of the model assigned to `tts`, for one language (ISO 639-1; `de-AT` counts as `de`) or, without `language`, all of them.

Everything else under `/v1/` goes to the model's engine (`mlx_vlm.server`), after the role is swapped for its model. The first request for a model loads it, so allow for it in your timeout. Each engine runs two requests at a time and queues up to eight more, Scribe's own work ahead of clients:

- `POST /v1/chat/completions`, JSON, OpenAI shape. `"stream": true` returns server-sent events, passed through as the engine produces them.
  The engine keeps recent prompts in memory, so a request that repeats an earlier one's messages and adds to the end (an agent's or chat's next turn) skips re-reading them: `usage.prompt_tokens_details.cached_tokens` says how many it reused. Editing or reordering an earlier message loses that, and the whole prompt is read again.
  **Sampling defaults.** A `chat/completions` or `completions` request that sends none of `temperature`, `top_p` or `top_k` gets the model's own recommended values from its `generation_config.json` (none when that file asks for greedy decoding), with any per-model overrides from Settings › Chat › Sampling on top, field by field. Send any one of the three to opt out: the request then keeps exactly what it sent. A request without a `seed` gets a random one, so identical requests give varied answers; send your own `seed` to make a reply repeatable.
- `POST /v1/audio/transcriptions`, multipart: `file`, `model=stt`, plus the usual OpenAI fields. Returns `{"text": …}`. Whisper's output comes back as is: no vocabulary, filters or cleanup, unlike `/scribe/v1/dictations`. So this is the endpoint for keeping what the speaker actually said, grammar mistakes included (a language tutor, say); in testing it kept more of a learner's mistakes than the dictation path. `prompt` is passed to Whisper as text that came before the clip, which it continues rather than obeys: it steers style (punctuation, casing) and the spelling of names, not grammar, and an instruction in it does nothing. Other speech models get it too, through whatever field each uses to bias toward names and terms (Qwen3-ASR's system prompt, for example); a model with no such field ignores it.
  `response_format=verbose_json` returns OpenAI's verbose form instead: the model's full result as is, which for Whisper is `text`, `language` (the detected one), `segments` (each with its `start`, `end` and `text`, among others) and `duration` in seconds. When the reply has no `duration`, the gateway adds the length it measured for the clip.
- `POST /v1/audio/speech`, JSON: `{"model": "tts", "input": …, "voice": "de_female", "response_format": "wav"}`. Returns audio bytes.

```sh
URL=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/Library/Application Support/snoozy-scribe/server.json")))["url"])')
curl -N "$URL/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"model": "chat", "stream": true, "messages": [{"role": "user", "content": "Hallo!"}]}'
curl "$URL/v1/audio/transcriptions" -F model=stt -F file=@clip.wav
curl "$URL/v1/audio/transcriptions" -F model=stt -F response_format=verbose_json -F file=@clip.wav
curl "$URL/v1/audio/transcriptions" -F model=stt -F language=de \
  -F 'prompt=Gestern hat Frau Okonkwo mit Herrn Brandtner telefoniert.' -F file=@clip.wav
# With LAN access on, add the key to every request:
KEY=$(python3 -c 'import json,os; print(json.load(open(os.path.expanduser("~/Library/Application Support/snoozy-scribe/server.json")))["api_key"])')
curl "$URL/v1/models" -H "Authorization: Bearer $KEY"
```

Requests are served one at a time, so concurrent clients queue.

## Scribe endpoints

Scribe's own pipelines live under `/scribe/v1`, outside the OpenAI-shaped `/v1` tree. They don't go through the `/v1` routing: dictation runs on Scribe's own speech and cleanup engines (shared with a role on the same model, so it loads once), and transcription jobs run `transcribe.py` in a child process.

**Input.** Each endpoint takes a multipart form with exactly one of:

- `file`: the audio (or Craig zip) as an upload. Uploads are streamed to disk, never held in memory.
- `path`: an absolute path to a file on this Mac (`~` is expanded). Nothing is copied, which suits multi-GB Craig zips. macOS privacy settings can keep Scribe out of your Desktop, Documents or Downloads folders; when a `path` there fails with `input_not_found`, upload it as `file` instead.

**Apps only.** A request carrying an `Origin` header (that is, from a web page) is refused with 403 `browser_request`, even from an origin in `server.allowed_origins` (see [Web pages](#web-pages)), so a site can't make Scribe dictate or read local files. Native clients send no `Origin`.

### Dictation

`POST /scribe/v1/dictations` runs a short clip through the same pipeline as Scribe's dictation hotkeys: Whisper with the vocabularies ticked in the menu, then the cleanup model with its prompt and guard. It answers when done (typically 1-3 s), with nothing to poll. It never pastes, adds to History or shows the recording pill.

Fields, besides `file` or `path`:

- `app`, `window` (optional): the app and window title the text is for, so cleanup matches that setting's conventions. `window` is used only with `app`.
- `cleanup` (optional): `true` (default) or `false`. `false` returns Whisper's text as `clean` too. Cleanup is also skipped when the user has `dictation.cleanup: false`.
- `language` (optional): `auto` to have Whisper detect the language of this clip, or a Whisper language code (ISO 639-1, such as `en` or `de`) to force it. Omitted, the user's configured `language` applies. The language also picks the dictation filler list and preamble (under `auto`, the fillers follow the detected language and there is no preamble). An unknown code answers 400 `bad_request`.

Response:

```json
{"raw": "um so the meeting is at three", "clean": "So the meeting is at three.", "used_fallback": false}
```

`raw` is Whisper's text after the regex filters and vocabulary; `clean` is the cleaned-up text; `used_fallback` is true when the cleanup guard rejected the model's edit and `clean` is `raw`. A clip with no speech gives `""` for both, with status 200.

Clips are limited to 300 s (413 `audio_too_long`), since a long clip would hold up the user's own dictation queued behind it. The models are the app's dictation models, which load on first use (a few seconds) and unload after `dictation.idle_minutes` (Whisper) and `dictation.cleanup_idle_minutes` (the cleanup model) idle. Dictation's speech model is one from the `stt` role's list (Settings › Dictation); a configured model outside it fails with 503 `dictation_unavailable` and the message `Speech model <repo> isn't available; pick one in Settings › Dictation.` If the cleanup model can't run, the response carries the raw text with `used_fallback: true`. Dictation needs the Scribe app: the standalone dev server (`python -m snoozy_scribe.server`) answers 503 `dictation_unavailable`. It works whether or not the user has hotkey dictation turned on.

```sh
curl "$URL/scribe/v1/dictations" -F file=@clip.wav -F app=Slack -F window=general
```

### Audio file transcription

`POST /scribe/v1/transcriptions` runs a Craig export (zip), an audio file or a video file (`.mp4`, `.mov`, `.m4v`; only its first audio track is read, and the video is never decoded) through the full audio-file-transcription pipeline (`transcribe.py`: speech detection, per-track Whisper, bleed and hallucination filters, merge). That takes minutes to hours, so it is a job: submit, poll, fetch.

Fields, besides `file` or `path` (all optional; an omitted one leaves the user's config default):

- `speaker`: the speaker name for a single audio file.
- `start`, `end`: transcribe only this window of the recording, as `HH:MM:SS`.
- `shared_mic`: tracks carrying several players, as in the CLI's `--shared-mic` (`USER@START[-END]=NAME,NAME`); separate several with `;`.
- `timestamps`: `elapsed` or `clock`.
- `inaudible`: `show` or `hide` the inaudible placeholders.
- `bleed_markers`: `show` or `hide` the mic-bleed markers.
- `output_format`: extra files to write besides the Markdown, as in the CLI's `--output-format`: a comma-separated list of `json` (timed JSON with word timings), `srt` and `vtt` (captions), or `all`. See [Timed JSON and captions](audio-file-transcription.md#timed-json-and-captions).

The model is always the user's configured `whisper_model`. A Craig zip is never moved into Scribe's `processed/` folder, and transcripts go to a temp folder, not the user's transcripts folder. Bad `start`, `end`, `shared_mic`, `speaker` or `output_format` values fail the job rather than the request, as does a video with no audio track.

POST answers 202 with the job. `GET /scribe/v1/transcriptions/{id}` returns it again, and `DELETE /scribe/v1/transcriptions/{id}` cancels a queued or running job (or discards a finished one) and returns its final state. Both give 404 `job_not_found` for an unknown or expired id.

```json
{"id": "3f2c…", "status": "running",
 "progress": {"phase": "transcribe", "pct": 42.0, "track": "alice", "label": null},
 "created": "2026-12-02T10:00:00+00:00", "finished": null,
 "result": null, "error": null}
```

- `status`: `queued`, `running`, `done`, `failed` or `cancelled`.
- `position`: present only while `queued` (1 = next). One job runs at a time, the rest in submission order.
- `progress`: the latest progress, or `null` before the first. `phase` `vad` (speech detection) and `transcribe` carry `pct` and `track`; `phase` `step` carries a `label` such as "Extracting zip".
- `result` (when `done`): `{"transcript": "<the transcript's text>", "files": {"<name>.md": "<text>", …}, "failed": []}`. `files` holds every file the run wrote, including the `.json`, `.srt` and `.vtt` files `output_format` asked for.
- `error` (when `failed`): `{"message": "…", "traceback": "…" or null}`.

A finished job is kept for an hour after `finished`, then deleted with its files. All jobs are dropped, and a running one stopped, when the server stops. Unlike dictation, transcription jobs also work on the standalone dev server.

```sh
ID=$(curl -s "$URL/scribe/v1/transcriptions" -F path="$HOME/Downloads/craig.zip" -F end=00:10:00 \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -s "$URL/scribe/v1/transcriptions/$ID"            # poll until "done"
curl -s -X DELETE "$URL/scribe/v1/transcriptions/$ID"  # cancel, or discard when finished
```

## Serving stats

Scribe keeps a record of each request its models serve, shown in **Settings… › Sharing › Status** and readable over the API. A record holds counts and timings only, never prompts, replies, audio or file names: the client, the role and model, the path, the HTTP status, how long it took and the Mac's thermal state (`thermal`: `nominal`, `fair`, `serious` or `critical`, or null where unknown); for chat, prompt, cached and completion tokens, time to first token, prefill and decode speed and peak memory; for speech to text, the clip's length; for text to speech, the input's length in characters. Dictation (hotkeys and `/scribe/v1/dictations`) records its Whisper and cleanup runs too; cleanup records include prompt, cached and completion tokens. Requests the gateway refuses (a missing key, a turned-off endpoint, a model that isn't downloaded) aren't recorded, and nor are audio file transcription jobs.

**Name your client** with an `X-Scribe-Client: <name>` header (up to 64 printable ASCII characters) so its requests show up under that name. Without it, Scribe uses the first word of the `User-Agent` (`python-httpx`, `curl`), else `unknown`. The header isn't passed on to the engine.

**Streamed chat:** to count tokens on a stream, Scribe asks the engine for its usage event (`stream_options.include_usage`) when a `chat/completions` or `completions` stream doesn't, and removes that event from what it relays, so the stream you get is the one you asked for. Ask for `include_usage` yourself to receive it.

`GET /scribe/v1/stats?period=session|all&client=&role=&model=` returns the figures. `session` (the default) counts from when Scribe started; `all` covers the whole history. The filters narrow `summary` and the breakdowns. `clients`, `roles` and `models` list what the period has seen. A figure nothing measured is `null`. Remote clients may read it, since it holds no content. There's no API to clear it; **Clear…** in Settings does that.

```json
{
  "period": "all",
  "session_start": 1797152136.96,
  "summary": {
    "requests": 1, "errors": 0,
    "prompt_tokens": 29, "cached_tokens": 0, "cache_efficiency": 0.0, "completion_tokens": 8,
    "avg_prefill_tok_s": 12.6, "avg_decode_tok_s": 42.2, "avg_ttft_s": 10.6,
    "audio_s": null, "avg_rtf": null, "input_chars": null
  },
  "by_client": [{"name": "plan-check", "requests": 1, "...": "same fields as summary"}],
  "by_role": [{"name": "chat", "requests": 1, "...": "same fields as summary"}],
  "by_model": [{"name": "nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit", "requests": 1, "...": "same fields as summary"}],
  "clients": ["plan-check"], "roles": ["chat"], "models": ["nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit"]
}
```

`avg_rtf` is the speech-to-text real-time factor (processing time over clip length; lower is faster). A bad `period` answers 400 `invalid_request`.

## Errors

Gateway errors are JSON, `{"error": {"code": "…", "message": "…"}}`, with a message fit to show the user:

| Status | `code` | Meaning |
| --- | --- | --- |
| 503 | `role_unassigned` | The user set this role to no model. |
| 503 | `model_not_downloaded` | The model isn't in the cache. The message names the repo. |
| 507 | `memory_guard` | The model can never fit: the pinned (kept-loaded) models plus this one add up to more than 75% of the Mac's memory, or this one alone does. The message names them. The user can pick smaller models, stop pinning one, or tick **Allow loading anyway** in Settings › Sharing (`server.allow_over_memory: true` in config). |
| 503 | `memory_busy` | The model doesn't fit while other models are busy serving requests; it will once they finish. The message names them. Comes with `Retry-After: 10`. Idle models are unloaded to make room without this error. |
| 429 | `queue_full` | Eight requests already wait for this model. Comes with `Retry-After: 5`. |
| 502 | `engine_start_failed` | The engine didn't start. The message names its log, `~/Library/Logs/<app name> engine.log`. |
| 400 | `model_required` | A `/v1/` path that belongs to no role got no `model`. |
| 404 | `model_not_found` | A `model` that is neither a role, a model repo (`org/name`), a downloaded model nor (from this Mac) a local model folder, or `GET /v1/models/{id}` for something that is neither a role nor a model repo. |
| 502 | `engine_unavailable` | The engine stopped answering mid-request. The next request restarts it. |
| 400 | `bad_request` | A Scribe endpoint got neither or both of `file` and `path`, or an option outside its allowed values. |
| 400 | `input_not_found` | `path` isn't absolute, doesn't exist or can't be read (see the privacy note under [Scribe endpoints](#scribe-endpoints)). |
| 400 | `bad_audio` | The dictation audio couldn't be decoded. |
| 403 | `browser_request` | The request had an `Origin` header (a web page) that isn't in `server.allowed_origins`, or any `Origin` on a Scribe endpoint. See [Web pages](#web-pages). |
| 403 | `invalid_host` | A plain-HTTP request was addressed to a host other than `127.0.0.1`, `localhost` or `[::1]`. |
| 401 | `invalid_api_key` | LAN access is on and the request had no `Authorization: Bearer <key>`, or the wrong key. |
| 403 | `endpoint_disabled` | The endpoint (or the role named in `model`) is turned off in Settings › Sharing. |
| 403 | `path_not_allowed` | Another device sent `path` to a Scribe endpoint (upload the file as `file`), or a `model` naming a local folder (name a role or a Hub repo). |
| 404 | `job_not_found` | Unknown or expired transcription job id. |
| 413 | `audio_too_long` | The dictation clip is over 300 s. |
| 503 | `dictation_unavailable` | No Scribe app hosts the server (the standalone dev server), or the dictation models failed to load (the message says which). |

Errors from the engine itself (a bad request body, for example) pass through with the engine's status and body.
