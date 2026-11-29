"""VAD Segmentation: an ASR Adapter wrapper that decodes only the Speech Spans of a window.

The Speech Segmenter runs in a worker thread before the wrapped adapter is
called, so it holds no admission permit. When the wrapped adapter implements
``transcribe_pcm_batch`` (the providers in ``PROVIDER_DECODES_BATCH``), the
Speech Spans go to it in batches of up to ``SPAN_BATCH_SIZE``, one admission per
batch. Otherwise each Speech Span goes through ``transcribe_pcm`` and takes its
own admission. Either way rejection works as for whole windows.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from coro.audio import BYTES_PER_SAMPLE, SAMPLE_RATE
from coro.core.logger import get_logger
from coro.core.prompt import bounded_prompt
from coro.core.protocols import BatchASRAdapter

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from coro.backends.asr.concurrency import AdmissionController
    from coro.core.models import TranscriptToken
    from coro.core.protocols import ASRAdapter, SpeechSegmenter
    from coro.settings import ServerSettings

logger = get_logger(__name__)

SPAN_BATCH_SIZE: Final = 8
"""The most Speech Spans sent to ``transcribe_pcm_batch`` in one call."""


def shift_tokens(tokens: Sequence[TranscriptToken], seconds: float) -> list[TranscriptToken]:
    """Return ``tokens`` moved ``seconds`` later, keeping their text and probabilities."""
    return [
        replace(token, start=token.start + seconds, end=token.end + seconds) for token in tokens
    ]


def span_prompt(window_prompt: str | None, earlier: Sequence[TranscriptToken]) -> str | None:
    """Return the prompt of a Speech Span: the window prompt, then the text of earlier spans."""
    if not earlier:
        return window_prompt
    return bounded_prompt(earlier, prefix=window_prompt or "")


class LazySpeechSegmenter:
    """A Speech Segmenter that builds the real one on its first call.

    Used when the ASR Adapter stack is built lazily, so a window served from the
    ASR Window Cache never loads the Speech Segmenter.
    """

    def __init__(self, build: Callable[[], SpeechSegmenter]) -> None:
        """Defer construction to ``build``."""
        self._build = build
        self._segmenter: SpeechSegmenter | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        """Whether the real Speech Segmenter has been built."""
        return self._segmenter is not None

    def loaded_segmenter(self) -> SpeechSegmenter:
        """Return the real Speech Segmenter, building it on the first call."""
        with self._lock:
            if self._segmenter is None:
                self._segmenter = self._build()
            return self._segmenter

    def speech_spans(self, pcm: bytes) -> list[tuple[int, int]]:
        """Build the Speech Segmenter if needed, then return its Speech Spans of ``pcm``."""
        return self.loaded_segmenter().speech_spans(pcm)

    def with_threshold(self, threshold: float) -> SpeechSegmenter:
        """Return a Speech Segmenter that uses ``threshold`` and shares this one's model."""
        return _LazyThresholdSpeechSegmenter(self, threshold)


class _LazyThresholdSpeechSegmenter:
    """A Speech Segmenter that uses its own threshold over a ``LazySpeechSegmenter``'s model."""

    def __init__(self, base: LazySpeechSegmenter, threshold: float) -> None:
        self._base = base
        self._threshold = threshold

    def speech_spans(self, pcm: bytes) -> list[tuple[int, int]]:
        """Build the shared model if needed, then return its Speech Spans at this threshold."""
        return self._base.loaded_segmenter().with_threshold(self._threshold).speech_spans(pcm)

    def with_threshold(self, threshold: float) -> SpeechSegmenter:
        """Return a Speech Segmenter that uses ``threshold`` over the same shared model."""
        return _LazyThresholdSpeechSegmenter(self._base, threshold)


def lazy_silero_speech_segmenter(settings: ServerSettings) -> LazySpeechSegmenter:
    """Return a Speech Segmenter that loads Silero, on CPU, on its first call."""
    from coro.backends.asr import silero_segmenter

    parameters = settings.silero_parameters
    return LazySpeechSegmenter(
        lambda: silero_segmenter.build_silero_speech_segmenter(device="cpu", parameters=parameters)
    )


def build_speech_segmenter(settings: ServerSettings, *, lazy: bool) -> SpeechSegmenter | None:
    """Return the Speech Segmenter of VAD Segmentation, or ``None`` when it is off.

    Silero runs on CPU whatever ``asr_device`` is: on CUDA, Silero next to a
    concurrent ASR model failed cuBLAS allocations (#153, issues 08 and 09).
    With ``lazy``, Silero loads on the first window that reaches the model.
    Silero uses ``settings.silero_parameters``.
    """
    from coro.backends.asr import silero_segmenter
    from coro.settings.vad_segmentation import vad_segmentation_wraps_adapter

    if not vad_segmentation_wraps_adapter(settings):
        return None
    if lazy:
        return lazy_silero_speech_segmenter(settings)
    return silero_segmenter.build_silero_speech_segmenter(
        device="cpu", parameters=settings.silero_parameters
    )


class VadSegmentationASRAdapter:
    """ASR Adapter that decodes each Speech Span of a window with the wrapped adapter."""

    def __init__(self, inner: ASRAdapter, *, speech_segmenter: SpeechSegmenter) -> None:
        """Wrap ``inner``.

        Args:
            inner: The ASR Adapter that decodes each Speech Span.
            speech_segmenter: Finds the Speech Spans of each window.

        """
        self._inner = inner
        self._speech_segmenter = speech_segmenter
        self.honours_prompt: bool = bool(getattr(inner, "honours_prompt", True))

    @property
    def inner(self) -> ASRAdapter:
        """The wrapped ASR Adapter."""
        return self._inner

    @property
    def speech_segmenter(self) -> SpeechSegmenter:
        """The Speech Segmenter that splits each window."""
        return self._speech_segmenter

    @property
    def admission(self) -> AdmissionController | None:
        """The wrapped adapter's admission controller, if it has one."""
        return getattr(self._inner, "admission", None)

    @property
    def fallback_language(self) -> str | None:
        """The wrapped adapter's fallback language, if it has one."""
        return getattr(self._inner, "fallback_language", None)

    def resolve_language(self, language: str | None) -> str | None:
        """Resolve ``language`` with the wrapped adapter, or return it unchanged."""
        resolve = getattr(self._inner, "resolve_language", None)
        return language if resolve is None else resolve(language)

    async def detect_language(self, pcm: bytes) -> str | None:
        """Forward to the wrapped adapter's language detection, when it has one."""
        detect = getattr(self._inner, "detect_language", None)
        return None if detect is None else await detect(pcm)

    async def transcribe_pcm(
        self,
        pcm: bytes,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[TranscriptToken]:
        """Transcribe each Speech Span of one window and return window-relative tokens.

        The language is resolved once for the window. A window without Speech
        Spans returns no tokens and makes no decode call.
        """
        language = self.resolve_language(language)
        started = time.perf_counter()
        spans = await asyncio.to_thread(self._speech_segmenter.speech_spans, pcm)
        logger.info(
            "vad_segmentation spans=%d elapsed=%.3fs", len(spans), time.perf_counter() - started
        )
        clips = [pcm[start * BYTES_PER_SAMPLE : end * BYTES_PER_SAMPLE] for start, end in spans]
        if isinstance(self._inner, BatchASRAdapter):
            decoded = await _decode_in_batches(self._inner, clips, language, prompt)
        else:
            decoded = await _decode_in_sequence(self._inner, clips, language, prompt)
        tokens: list[TranscriptToken] = []
        for (start, _), span_tokens in zip(spans, decoded, strict=True):
            tokens.extend(shift_tokens(span_tokens, start / SAMPLE_RATE))
        return tokens


async def _decode_in_batches(
    asr: BatchASRAdapter, clips: list[bytes], language: str | None, prompt: str | None
) -> list[list[TranscriptToken]]:
    """Decode the Speech Spans in batches of ``SPAN_BATCH_SIZE``, each with the window prompt."""
    decoded: list[list[TranscriptToken]] = []
    for first in range(0, len(clips), SPAN_BATCH_SIZE):
        batch = clips[first : first + SPAN_BATCH_SIZE]
        decoded.extend(await asr.transcribe_pcm_batch(batch, language=language, prompt=prompt))
    return decoded


async def _decode_in_sequence(
    asr: ASRAdapter, clips: list[bytes], language: str | None, prompt: str | None
) -> list[list[TranscriptToken]]:
    """Decode the Speech Spans one at a time, each prompted with the text before it."""
    decoded: list[list[TranscriptToken]] = []
    earlier: list[TranscriptToken] = []
    for clip in clips:
        span_tokens = await asr.transcribe_pcm(
            clip, language=language, prompt=span_prompt(prompt, earlier)
        )
        decoded.append(span_tokens)
        earlier.extend(span_tokens)
    return decoded
