"""Shared audio helpers for materialising benchmark clips.

Corpus materialisers turn arbitrary encoded audio (wav, flac, opus, mp3) into
the 16 kHz mono WAV clips a ``--clips-dir`` **Workload Set** expects. Requires
ffmpeg/ffprobe on PATH.
"""

from __future__ import annotations

from collections.abc import Sequence
import subprocess
import wave
from pathlib import Path

_FFMPEG_WAV_ARGS = ("-ac", "1", "-ar", "16000")
_PCM16_SAMPLE_RATE = 16000
_MULAW_WAV_ARGS = ("-c:a", "pcm_mulaw", "-f", "wav", "pipe:1")
_RAW_PCM16_ARGS = ("-c:a", "pcm_s16le", "-f", "s16le", "pipe:1")


def transcode_bytes_to_wav(data: bytes, dst: Path) -> None:
    """Transcode in-memory encoded audio to a 16 kHz mono WAV at ``dst``.

    Audio is piped to ffmpeg on stdin so corpus rows never touch a temporary
    file on the way to the clip.

    Args:
        data: Encoded audio bytes exactly as stored by the corpus.
        dst: Destination WAV path; parent directories are created.

    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", *_FFMPEG_WAV_ARGS, str(dst)],
        input=data,
        check=True,
    )


def transcode_to_wav(src: Path, dst: Path) -> None:
    """Transcode an audio file to a 16 kHz mono WAV at ``dst``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), *_FFMPEG_WAV_ARGS, str(dst)],
        check=True,
    )


def wav_duration_seconds(path: Path) -> float:
    """Return the duration of a WAV file in seconds (0.0 when unreadable)."""
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    return frames / rate if rate else 0.0


def _read_pcm16(path: Path) -> bytes:
    """Return the PCM frames of a 16 kHz mono PCM16 WAV, or fail on any other format."""
    with wave.open(str(path), "rb") as handle:
        if (
            handle.getframerate() != _PCM16_SAMPLE_RATE
            or handle.getnchannels() != 1
            or handle.getsampwidth() != 2
        ):
            raise ValueError(f"{path} is not a 16 kHz mono PCM16 WAV")
        return handle.readframes(handle.getnframes())


def _write_pcm16(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(_PCM16_SAMPLE_RATE)
        out.writeframes(data)


def _layout_pcm16(
    clips: Sequence[bytes], starts_frames: Sequence[int]
) -> tuple[bytes, list[tuple[float, float]]]:
    """Lay PCM16 clips out at the given start frames, with silence before each one.

    A start earlier than the end of the previous clip is moved to that end, so
    clips never overlap. Returns the joined frames and each clip's span in seconds.
    """
    chunks: list[bytes] = []
    spans: list[tuple[float, float]] = []
    cursor_frames = 0
    for data, wanted in zip(clips, starts_frames, strict=True):
        start_frames = max(wanted, cursor_frames)
        chunks.append(b"\x00\x00" * (start_frames - cursor_frames))
        chunks.append(data)
        cursor_frames = start_frames + len(data) // 2
        spans.append((start_frames / _PCM16_SAMPLE_RATE, cursor_frames / _PCM16_SAMPLE_RATE))
    return b"".join(chunks), spans


def _gap_starts(clips: Sequence[bytes], gap_frames: int) -> list[int]:
    """Return the start frame of each clip when consecutive clips are ``gap_frames`` apart."""
    starts: list[int] = []
    cursor = 0
    for index, data in enumerate(clips):
        cursor += gap_frames if index > 0 else 0
        starts.append(cursor)
        cursor += len(data) // 2
    return starts


def concat_wav_clips(
    clip_paths: Sequence[Path],
    dst: Path,
    gap_seconds: float = 0.0,
) -> list[tuple[float, float]]:
    """Concatenate 16 kHz mono PCM16 WAV clips into one file with silence between them.

    Args:
        clip_paths: Clips in output order.
        dst: Destination WAV path; parent directories are created.
        gap_seconds: Silence inserted between consecutive clips.

    Returns:
        The ``(start_seconds, end_seconds)`` span of each clip within
        the concatenated output, in the same order as ``clip_paths``.

    """
    clips = [_read_pcm16(path) for path in clip_paths]
    frames, spans = _layout_pcm16(
        clips, _gap_starts(clips, round(gap_seconds * _PCM16_SAMPLE_RATE))
    )
    _write_pcm16(dst, frames)
    return spans


def place_wav_clips(
    clip_paths: Sequence[Path],
    offsets_seconds: Sequence[float],
    dst: Path,
) -> list[tuple[float, float]]:
    """Write 16 kHz mono PCM16 WAV clips into one file, each at its own offset.

    The time before each clip is silence. Offsets must not decrease; a clip
    that would start before the previous one ends is moved to that end, so
    clips never overlap.

    Args:
        clip_paths: Clips in time order.
        offsets_seconds: Start of each clip in the output, one per clip.
        dst: Destination WAV path; parent directories are created.

    Returns:
        The ``(start_seconds, end_seconds)`` span of each clip in the output.

    """
    if len(clip_paths) != len(offsets_seconds):
        raise ValueError(f"{len(clip_paths)} clips but {len(offsets_seconds)} offsets")
    clips = [_read_pcm16(path) for path in clip_paths]
    starts = [round(offset * _PCM16_SAMPLE_RATE) for offset in offsets_seconds]
    frames, spans = _layout_pcm16(clips, starts)
    _write_pcm16(dst, frames)
    return spans


def _ffmpeg(args: Sequence[str], data: bytes | None = None) -> bytes:
    """Run ffmpeg with ``args``, feeding ``data`` on stdin, and return its stdout."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", *args], input=data, check=True, capture_output=True
    ).stdout


def _fit_length(data: bytes, length: int) -> bytes:
    """Trim or pad ``data`` with silence to exactly ``length`` bytes."""
    return data[:length].ljust(length, b"\x00")


def telephone_round_trip(src: Path, dst: Path) -> None:
    """Pass a 16 kHz mono PCM16 WAV through an 8 kHz mu-law channel and back.

    The clip is resampled to 8 kHz, encoded as G.711 mu-law, decoded and
    resampled to 16 kHz PCM16. The output keeps the frame count of ``src``:
    resampling can add or drop a few frames, so the result is trimmed or
    padded with silence to the source length, which keeps every Reference STM
    time valid for both variants.
    """
    source = _read_pcm16(src)
    mulaw = _ffmpeg(["-i", str(src), "-ac", "1", "-ar", "8000", *_MULAW_WAV_ARGS])
    decoded = _ffmpeg(["-i", "pipe:0", *_FFMPEG_WAV_ARGS, *_RAW_PCM16_ARGS], mulaw)
    _write_pcm16(dst, _fit_length(decoded, len(source)))
