"""Decode audio files to mono float32 at 16 kHz.

AVFoundation reads every accepted format except .ogg, which goes through
ffmpeg when it is installed. Shared by transcribe.py and the model server's
dictation endpoint, so it stays free of MLX and Whisper imports."""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from snoozy_scribe.audio_input import VIDEO_EXTENSIONS, InputError

SAMPLE_RATE = 16000

# AVFoundation decodes every accepted format except .ogg, which keeps the
# ffmpeg path when ffmpeg is installed.
FFMPEG_ONLY_SUFFIXES = {".ogg"}
# Frames per AVAudioFile read and per converter output buffer.
_AV_READ_FRAMES = 1 << 16
_AV_OUT_FRAMES = 1 << 15


def uses_ffmpeg(audio_path: Path) -> bool:
    """True for formats AVFoundation can't read; raises InputError when
    such a file needs ffmpeg and it isn't installed."""
    if audio_path.suffix.lower() not in FFMPEG_ONLY_SUFFIXES:
        return False
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise InputError(
            f"{audio_path.name}: .ogg files need ffmpeg (brew install ffmpeg), "
            "or convert the recording to FLAC"
        )
    return True


def _require_audio_track(audio_path: Path) -> None:
    """Raise InputError for a video file with no audio track, which
    AVAudioFile would otherwise reject with an opaque CoreAudio error."""
    if audio_path.suffix.lower() not in VIDEO_EXTENSIONS:
        return
    import AVFoundation
    import Foundation

    asset = AVFoundation.AVURLAsset.URLAssetWithURL_options_(Foundation.NSURL.fileURLWithPath_(str(audio_path)), None)
    if not asset.tracksWithMediaType_(AVFoundation.AVMediaTypeAudio):
        raise InputError(f"{audio_path.name} has no audio track")


def av_open(audio_path: Path):
    import AVFoundation
    import Foundation

    _require_audio_track(audio_path)
    url = Foundation.NSURL.fileURLWithPath_(str(audio_path))
    audio_file, error = AVFoundation.AVAudioFile.alloc().initForReading_error_(url, None)
    if audio_file is None:
        reason = error.localizedDescription() if error is not None else "unknown error"
        raise RuntimeError(f"failed to decode {audio_path}: {reason}")
    return audio_file


def av_decode_mono16k(audio_path: Path, start: float = 0.0, length: float | None = None) -> np.ndarray:
    """Decode with AVAudioFile, streamed through AVAudioConverter (downmix and
    resample) to mono float32 at `SAMPLE_RATE`, so a long track is never
    held at its source rate. `start`/`length` (seconds) select a window."""
    import AVFoundation

    audio_file = av_open(audio_path)
    source = audio_file.processingFormat()
    rate = source.sampleRate()
    first = min(max(round(start * rate), 0), audio_file.length())
    audio_file.setFramePosition_(first)
    remaining = audio_file.length() - first if length is None else max(round(length * rate), 0)

    target = AVFoundation.AVAudioFormat.alloc().initWithCommonFormat_sampleRate_channels_interleaved_(
        AVFoundation.AVAudioPCMFormatFloat32, float(SAMPLE_RATE), 1, False
    )
    converter = AVFoundation.AVAudioConverter.alloc().initFromFormat_toFormat_(source, target)
    if converter is None:
        raise RuntimeError(f"failed to decode {audio_path}: no converter from {source} to 16 kHz mono")
    converter.setDownmix_(True)
    # Default resampler settings on purpose (#117): they roll off above about
    # 3 kHz where ffmpeg doesn't, but higher quality settings didn't bring
    # transcripts closer to ffmpeg's in two measured windows. Small input
    # changes just reshuffle Whisper on borderline words. Judge any change
    # here by reading transcripts, not by a diff.
    in_buffer = AVFoundation.AVAudioPCMBuffer.alloc().initWithPCMFormat_frameCapacity_(source, _AV_READ_FRAMES)
    out_buffer = AVFoundation.AVAudioPCMBuffer.alloc().initWithPCMFormat_frameCapacity_(target, _AV_OUT_FRAMES)
    read_error: list = []

    def feed(_packets, _status):
        nonlocal remaining
        if remaining <= 0:
            return None, AVFoundation.AVAudioConverterInputStatus_EndOfStream
        ok, error = audio_file.readIntoBuffer_frameCount_error_(in_buffer, min(_AV_READ_FRAMES, remaining), None)
        if not ok:
            read_error.append(error)
        if not ok or in_buffer.frameLength() == 0:
            remaining = 0
            return None, AVFoundation.AVAudioConverterInputStatus_EndOfStream
        remaining -= in_buffer.frameLength()
        return in_buffer, AVFoundation.AVAudioConverterInputStatus_HaveData

    chunks = []
    while True:
        out_buffer.setFrameLength_(0)
        status, error = converter.convertToBuffer_error_withInputFromBlock_(out_buffer, None, feed)
        frames = out_buffer.frameLength()
        if frames:
            channel = out_buffer.floatChannelData()[0]
            chunks.append(np.frombuffer(channel.as_buffer(frames), dtype=np.float32).copy())
        if status == AVFoundation.AVAudioConverterOutputStatus_Error or read_error:
            failure = (read_error or [error])[0]
            reason = failure.localizedDescription() if failure is not None else "unknown error"
            raise RuntimeError(f"failed to decode {audio_path}: {reason}")
        if status == AVFoundation.AVAudioConverterOutputStatus_EndOfStream:
            break
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def decode_mono16k(audio_path: Path) -> np.ndarray:
    """Load audio as a mono float32 array resampled to `SAMPLE_RATE`.

    Shared decode helper for both VAD and transcription (Whisper itself
    expects 16kHz mono input, same as VAD)."""
    if not uses_ffmpeg(audio_path):
        return av_decode_mono16k(audio_path)
    cmd = [
        "ffmpeg", "-nostdin", "-i", str(audio_path),
        "-threads", "0",
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE),
        "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"failed to decode {audio_path}: {e.stderr.decode()}") from e

    samples = np.frombuffer(out, np.int16).astype(np.float32) / 32768.0
    return samples


def probe_duration(audio_path: Path) -> float:
    """Return an audio file's duration in seconds."""
    if not uses_ffmpeg(audio_path):
        audio_file = av_open(audio_path)
        return audio_file.length() / audio_file.processingFormat().sampleRate()
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "csv=p=0",
        str(audio_path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"failed to probe duration of {audio_path}: {e.stderr.decode()}") from e
    return float(out.decode().strip())


def _av_creation_time(audio_path: Path) -> datetime | None:
    """The container's creation date from AVURLAsset's common metadata."""
    import AVFoundation
    import Foundation

    asset = AVFoundation.AVURLAsset.URLAssetWithURL_options_(Foundation.NSURL.fileURLWithPath_(str(audio_path)), None)
    item = asset.creationDate()
    if item is None:
        return None
    date = item.dateValue()
    if date is not None:
        return datetime.fromtimestamp(date.timeIntervalSince1970(), tz=timezone.utc)
    try:
        stamp = datetime.fromisoformat(str(item.stringValue() or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=timezone.utc)


def _probe_creation_time(audio_path: Path) -> datetime | None:
    """Return the container's `creation_time` tag, if it has one."""
    if not uses_ffmpeg(audio_path):
        return _av_creation_time(audio_path)
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format_tags=creation_time",
        "-of", "csv=p=0",
        str(audio_path),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout.decode().strip()
        stamp = datetime.fromisoformat(out.replace("Z", "+00:00")) if out else None
    except (subprocess.CalledProcessError, ValueError):
        return None
    if stamp is not None and stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp


def recording_start(audio_path: Path) -> datetime:
    """Approximate when a non-Craig recording started, in local time.

    Uses the container's `creation_time` tag when present; otherwise the
    file's mtime minus its duration, since a recorder writes the file when
    the recording ends.
    """
    stamp = _probe_creation_time(audio_path)
    if stamp is None:
        mtime = datetime.fromtimestamp(audio_path.stat().st_mtime, tz=timezone.utc)
        stamp = mtime - timedelta(seconds=probe_duration(audio_path))
    return stamp.astimezone()


def probe_duration_bytes(data: bytes, suffix: str = "") -> float | None:
    """An in-memory clip's duration in seconds, or None when it can't be read.

    Written to a temporary file (`suffix`, such as ".m4a", helps the
    decoder pick a format) and measured with probe_duration, so it reads
    every format transcription does. Used for serving stats, so any failure
    is None, never an error."""
    import tempfile

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, prefix="scribe-probe-") as f:
            f.write(data)
            f.flush()
            seconds = probe_duration(Path(f.name))
    except Exception:
        return None
    return seconds if seconds > 0 else None
