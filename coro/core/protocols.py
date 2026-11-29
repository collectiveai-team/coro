"""Core Boundary protocols for adapters and transcription pipelines."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from coro.audio import AudioInput
from coro.core.models import (
    PipelineStreamEvent,
    SpeakerSegment,
    TranscriptionResult,
    TranscriptToken,
)


# MARK: Backend Adapter Protocols
class ASRAdapter(Protocol):
    """Protocol for ASR adapters used by transcription pipelines.

    ``honours_prompt`` declares whether the backend actually consumes the
    ``prompt`` argument. Every adapter accepts one for protocol uniformity, but
    a transducer has no text input port at all, so for those the argument is
    inert. The ASR window cache reads this to decide whether the prompt belongs
    in a window's key, and folds it into its fingerprint so a backend that
    later gains the capability invalidates rather than reuses old entries.
    """

    honours_prompt: bool

    async def transcribe_pcm(
        self,
        pcm: bytes,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[TranscriptToken]: ...


class SpeechSegmenter(Protocol):
    """Protocol for the port that finds Speech Spans in 16 kHz mono s16le PCM.

    Synchronous: callers run it in a worker thread. The threshold is fixed at
    construction.
    """

    def speech_spans(self, pcm: bytes) -> list[tuple[int, int]]:
        """Return the Speech Spans of ``pcm`` as ``[start, end)`` sample ranges."""
        ...


class DiarizationAdapter(Protocol):
    """Protocol for diarization adapters used by transcription pipelines."""

    async def diarize_pcm(self, pcm: bytes) -> list[SpeakerSegment]: ...


class StreamingDiarizer(Protocol):
    """Protocol for a per-request streaming diarizer consumed by the Streaming Pipeline."""

    def ingest_pcm_chunk(self, pcm: bytes) -> None:
        """Feed one sequential PCM chunk into the online diarization model."""

    def finalize(self) -> list[SpeakerSegment]:
        """Flush any buffered audio and return the final speaker timeline."""


class StreamingDiarizerFactory(Protocol):
    """Protocol for factories that produce per-request StreamingDiarizer instances."""

    def __call__(self) -> StreamingDiarizer:
        """Return a fresh StreamingDiarizer bound to the shared model."""


# MARK: Pipeline Protocols
class TranscriptionPipeline(Protocol):
    """Protocol for the configured transcription pipeline."""

    async def transcribe(
        self,
        audio: AudioInput,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> TranscriptionResult: ...

    def stream(
        self,
        audio: AudioInput,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> AsyncIterator[PipelineStreamEvent]: ...
