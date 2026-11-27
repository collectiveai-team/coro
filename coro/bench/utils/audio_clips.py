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


def concat_wav_clips(
    clip_paths: Sequence[Path],
    dst: Path,
    *,
    gap_seconds: float = 1.0,
) -> list[tuple[float, float]]:
    """Concatenate 16 kHz mono PCM16 WAV clips into one file, silence-gapped.

    Every input clip must already be a 16 kHz mono PCM16 WAV (e.g. produced by
    :func:`transcode_bytes_to_wav`/:func:`transcode_to_wav`) -- this function
    does no resampling of its own, so mismatched inputs fail loudly rather
    than silently producing a corrupt or mistimed concatenation.

    Args:
        clip_paths: Clips in the order they should appear in the output.
        dst: Destination WAV path; parent directories are created.
        gap_seconds: Silence inserted between consecutive clips (not before
            the first or after the last).

    Returns:
        The ``(start_seconds, end_seconds)`` span of each input clip within
        the concatenated output, in the same order as ``clip_paths``.

    """
    gap_frames = round(gap_seconds * _PCM16_SAMPLE_RATE)
    chunks: list[bytes] = []
    spans: list[tuple[float, float]] = []
    cursor_frames = 0
    for index, path in enumerate(clip_paths):
        data = _read_pcm16(path)
        if index > 0:
            chunks.append(b"\x00\x00" * gap_frames)
            cursor_frames += gap_frames
        start = cursor_frames / _PCM16_SAMPLE_RATE
        chunks.append(data)
        cursor_frames += len(data) // 2
        spans.append((start, cursor_frames / _PCM16_SAMPLE_RATE))

    _write_pcm16(dst, b"".join(chunks))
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
    chunks: list[bytes] = []
    spans: list[tuple[float, float]] = []
    cursor_frames = 0
    for path, offset in zip(clip_paths, offsets_seconds, strict=True):
        data = _read_pcm16(path)
        start_frames = max(round(offset * _PCM16_SAMPLE_RATE), cursor_frames)
        chunks.append(b"\x00\x00" * (start_frames - cursor_frames))
        chunks.append(data)
        cursor_frames = start_frames + len(data) // 2
        spans.append((start_frames / _PCM16_SAMPLE_RATE, cursor_frames / _PCM16_SAMPLE_RATE))

    _write_pcm16(dst, b"".join(chunks))
    return spans


def telephone_round_trip(src: Path, dst: Path) -> None:
    """Pass a 16 kHz mono PCM16 WAV through an 8 kHz mu-law channel and back.

    The clip is resampled to 8 kHz, encoded as G.711 mu-law, decoded and
    resampled to 16 kHz PCM16. The output keeps the frame count of ``src``:
    resampling can add or drop a few frames, so the result is trimmed or
    padded with silence to the source length, which keeps every Reference STM
    time valid for both variants.
    """
    source = _read_pcm16(src)
    mulaw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "8000", *_MULAW_WAV_ARGS],
        check=True,
        capture_output=True,
    ).stdout
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", *_FFMPEG_WAV_ARGS, *_RAW_PCM16_ARGS],
        input=mulaw,
        check=True,
        capture_output=True,
    ).stdout
    _write_pcm16(dst, decoded[: len(source)].ljust(len(source), b"\x00"))
