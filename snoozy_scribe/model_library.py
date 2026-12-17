"""The model library: every model on this Mac or added by the user, with
its kind known before any download (#219).

A repo's kind comes from its small JSON files (`config.json`, plus
`preprocessor_config.json` for Whisper and `model.safetensors.index.json`
for vision models), read by `classify`, which is pure. Kinds:

- **speech**: speech to text (Whisper, Parakeet, other ASR); `whisper` is
  set for Whisper checkpoints, which in-process transcription needs.
- **text**: a chat or cleanup model; `vision` is set when it reads images.
- **voice**: text to speech.

A repo whose kind can't be told, or whose layout the engine can't load, is
refused with a reason.
"""

from __future__ import annotations

from typing import NamedTuple

SPEECH = "speech"
TEXT = "text"
VOICE = "voice"
KINDS = (SPEECH, TEXT, VOICE)

UNKNOWN = "Can't tell what kind of model this is."
OLD_WHISPER = "Older MLX Whisper layout; pick the -asr-fp16 version."
MLX_LM_LAYOUT = "Weights are in mlx-lm's text-only layout, which the engine can't load."

PREPROCESSOR = "preprocessor_config.json"
WEIGHT_INDEX = "model.safetensors.index.json"


class Kind(NamedTuple):
    kind: str | None  # SPEECH, TEXT, VOICE, or None when refused
    whisper: bool = False
    vision: bool = False
    refused: str | None = None  # why the engine can't use it


def classify(config: dict | None, files: set[str], weight_keys: list[str] | None) -> Kind:
    """A repo's kind from its `config.json` (None: missing), the file names
    known to be in it, and its safetensors index's weight names (None: no
    index or not read).

    Lowercase substring match on model_type and architectures (and NeMo's
    `target`, the only type field Parakeet's config has): whisper, parakeet
    or asr is speech; tts, voxtral_tts or kokoro is voice; any other config
    with a model_type is text.

    Refused: no config or no model_type; a Whisper repo in the older MLX
    Whisper layout (no `preprocessor_config.json`, so mlx-audio answers
    "Processor not found"); a vision model whose weights are in mlx-lm's
    text-only layout (every key under `model.` or `lm_head`), whose tensors
    mlx_vlm rejects, as with mlx-community/Qwen4-35B-A3B-4bit. A vision
    model without an index counts as loadable.
    """
    if not isinstance(config, dict) or not config.get("model_type"):
        return Kind(None, refused=UNKNOWN)
    model_type = config["model_type"]
    names = [str(model_type), str(config.get("target") or "")]
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        names += [str(a) for a in architectures]
    text = " ".join(names).lower()
    if any(word in text for word in ("whisper", "parakeet", "asr")):
        whisper = model_type == "whisper"
        if whisper and PREPROCESSOR not in files:
            return Kind(SPEECH, whisper=True, refused=OLD_WHISPER)
        return Kind(SPEECH, whisper=whisper)
    if any(word in text for word in ("tts", "voxtral_tts", "kokoro")):
        return Kind(VOICE)
    vision = "vision_config" in config
    if vision and weight_keys and all(key.split(".", 1)[0] in ("model", "lm_head") for key in weight_keys):
        return Kind(TEXT, vision=True, refused=MLX_LM_LAYOUT)
    return Kind(TEXT, vision=vision)


def _weight_keys(index) -> list[str] | None:
    weights = index.get("weight_map") if isinstance(index, dict) else None
    return list(weights) if isinstance(weights, dict) and weights else None


def inspect_cached(repo: str) -> Kind:
    """`classify` on the repo's files in the local Hugging Face cache."""
    from snoozy_scribe.server.models import _cached_json, _is_cached

    config = _cached_json(repo, "config.json")
    files = {PREPROCESSOR} if _is_cached(repo, PREPROCESSOR) else set()
    return classify(config, files, _weight_keys(_cached_json(repo, WEIGHT_INDEX)))
