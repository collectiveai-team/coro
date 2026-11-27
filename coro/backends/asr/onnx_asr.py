"""ONNX ASR Model Integration (onnx-asr backend).

Wraps the ``onnx-asr`` runtime so NeMo Parakeet/Canary-family ONNX models can serve
as a drop-in ASR backend alongside faster-whisper.

onnx-asr's ``.with_timestamps()`` returns parallel flat lists at *token* (subword)
granularity: ``tokens: list[str]`` (decoded subword pieces where a word start is prefixed
by a space; NeMo models may instead use the SentencePiece ``\u2581`` marker),
``timestamps: list[float]`` (one emission time per token, not start/end pairs), and
``logprobs: list[float]``. The pipeline's Project-Owned ``TranscriptToken`` model is
word-level with both ``start`` and ``end``, and ``core/response.py`` groups segments by
punctuation at token boundaries -- so this adapter reconstructs words from subword tokens
and synthesises each word's ``end`` from the next word's start time.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Final, Literal, Protocol

import numpy as np

from coro.audio import BYTES_PER_SAMPLE
from coro.backends.asr.concurrency import AdmissionController, build_admission_controller
from coro.backends.asr.onnx_session import build_asr_session_options, providers_for_device
from coro.backends.asr.subword_tokens import (
    group_subwords,
    words_from_subword_groups,
    words_from_text,
)
from coro.core.logger import get_logger
from coro.core.models import TranscriptToken

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy.typing as npt

logger = get_logger(__name__)

_SAMPLE_RATE: Final = 16000
# Admission queue depth used when an adapter is built without explicit settings
# (direct construction in tests and tooling); the factory always passes one.
_DEFAULT_QUEUE_DEPTH = 32


class TimestampedRecognizer(Protocol):
    """The slice of an onnx-asr ``.with_timestamps()`` adapter this backend calls.

    Given a list of waveforms, ``recognize`` pads them into one batch, decodes
    it with one ``recognize_batch`` call and returns one ``TimestampedResult``
    per waveform, in order. A single waveform goes through the same path as a
    list of one.
    """

    def recognize(
        self,
        waveform: list[str | Path | npt.NDArray[np.float32]],
        /,
        *,
        sample_rate: Literal[16000],
        language: str | None = ...,
    ) -> Sequence[object]:
        """Recognize a list of waveforms."""
        ...


def convert_onnx_asr_result(
    result: object, *, offset_seconds: float = 0.0, span_end: float | None = None
) -> list[TranscriptToken]:
    """Convert an onnx-asr TimestampedResult into word-level TranscriptTokens.

    NeMo models (Parakeet/Canary) emit parallel ``tokens``/``timestamps`` lists that
    are grouped into words. onnx-asr's Whisper instead leaves those None and only
    fills ``text``; that case falls back to ``words_from_text`` (timings spread over
    ``[offset_seconds, span_end]``).

    Args:
        result: Object with ``tokens``/``timestamps``/``logprobs`` lists or a ``text``.
        offset_seconds: Timestamp offset added to each word's start/end.
        span_end: Absolute end of the result's audio span (used by the text fallback).

    Returns:
        List of TranscriptToken (one per reconstructed word). For the token path each
        word's ``start`` is its first subword's emission time and its ``end`` is the next
        word's start (final word padded by ``LAST_WORD_PAD``); ``probability`` is
        ``exp(mean(logprobs))`` or None.

    """
    tokens = getattr(result, "tokens", None)
    timestamps = getattr(result, "timestamps", None)
    logprobs = getattr(result, "logprobs", None)

    groups = group_subwords(tokens, timestamps, logprobs) if tokens and timestamps else []
    if groups:
        return words_from_subword_groups(groups, offset_seconds=offset_seconds)

    # Text-only result (e.g. onnx-asr Whisper): no token timestamps.
    text = (getattr(result, "text", "") or "").strip()
    return words_from_text(text, offset_seconds, span_end)


class OnnxAsrASRAdapter:
    """ASRAdapter that wraps an onnx-asr timestamped model.

    Adapter Concurrency Policy: **concurrent**. This adapter holds no lock.
    ``onnxruntime.InferenceSession.run`` is documented thread-safe, and every
    piece of onnx-asr state this adapter touches — the encoder/decoder sessions,
    the resampler's per-rate sessions and the vocabulary maps — is built during
    ``load_model`` and only read afterwards. Serialising here would therefore
    buy nothing and would cap throughput at one request.

    Load is bounded instead by an :class:`AdmissionController`, so total backend
    thread demand stays near the core count and overload is rejected with a
    retry hint rather than queued without limit.
    """

    honours_prompt: bool = False
    """A transducer has no text input port, so the carried prompt cannot reach it.

    This is architectural rather than a gap in the integration, and it was
    confirmed by measurement. The ASR window cache uses it to give this backend
    independent per-window keys, which is the best hit rate available: a missing
    window is purely local, recomputed without disturbing its neighbours.
    """

    def __init__(
        self,
        model: TimestampedRecognizer,
        *,
        admission: AdmissionController | None = None,
    ) -> None:
        self._model = model
        self._admission = admission or build_admission_controller(
            max_concurrency=0, max_queue_depth=_DEFAULT_QUEUE_DEPTH
        )

    @property
    def admission(self) -> AdmissionController:
        """Admission controller implementing this adapter's concurrency policy."""
        return self._admission

    async def transcribe_pcm(
        self,
        pcm: bytes,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[TranscriptToken]:
        """Transcribe raw PCM s16le 16 kHz mono bytes.

        Note:
            ``prompt`` is accepted for protocol compatibility but ignored: onnx-asr's
            ``recognize`` has no ``initial_prompt`` equivalent, so cross-window prompt
            carry does not apply to this backend.

        Raises:
            AsrCapacityError: If the admission queue is full.

        """
        async with self._admission.admit():
            (tokens,) = await asyncio.to_thread(self._transcribe_clips, [pcm], language)
        return tokens

    async def transcribe_pcm_batch(
        self,
        pcms: Sequence[bytes],
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[list[TranscriptToken]]:
        """Transcribe several clips with one ``recognize`` call and one admission.

        Each clip's tokens are relative to that clip's start. ``prompt`` is
        ignored, as in :meth:`transcribe_pcm`.

        Raises:
            AsrCapacityError: If the admission queue is full.

        """
        if not pcms:
            return []
        async with self._admission.admit():
            return await asyncio.to_thread(self._transcribe_clips, pcms, language)

    def _transcribe_clips(
        self, pcms: Sequence[bytes], language: str | None
    ) -> list[list[TranscriptToken]]:
        """Decode the clips with one ``recognize`` call and convert each result.

        The text-only (Whisper) fallback spreads word timings across each clip.
        """
        audios: list[str | Path | npt.NDArray[np.float32]] = [
            np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0 for pcm in pcms
        ]
        if language:
            results = self._model.recognize(audios, sample_rate=_SAMPLE_RATE, language=language)
        else:
            results = self._model.recognize(audios, sample_rate=_SAMPLE_RATE)
        return [
            convert_onnx_asr_result(result, span_end=len(pcm) / BYTES_PER_SAMPLE / _SAMPLE_RATE)
            for result, pcm in zip(results, pcms, strict=True)
        ]


def build_onnx_asr_adapter(
    model_asr: str,
    *,
    device: str = "auto",
    quantization: str | None = None,
    providers: Sequence[str] | None = None,
    max_concurrency: int = 0,
    max_queue_depth: int = _DEFAULT_QUEUE_DEPTH,
) -> OnnxAsrASRAdapter:
    """Construct and return an OnnxAsrASRAdapter.

    Speech Segmentation is not done here: the Speech Segmentation ASR Adapter
    wraps this adapter when it is enabled (ADR 0026).

    Args:
        model_asr: onnx-asr model name or HF repo id, e.g. ``"nemo-parakeet-tdt-0.6b-v3"``.
        device: Device selector (``"auto"``, ``"cuda"``, ``"cpu"``) used to derive providers
            when ``providers`` is not given explicitly.
        quantization: onnx-asr quantization selector, e.g. ``None`` or ``"int8"``.
        providers: Explicit onnxruntime providers; overrides ``device`` when supplied.
        max_concurrency: Adapter Concurrency Policy permit count; 0 auto-sizes
            from the usable core count.
        max_queue_depth: Calls allowed to wait for a permit before rejection.

    Returns:
        Initialised adapter ready for use.

    """
    import onnx_asr

    resolved_providers = providers if providers is not None else providers_for_device(device)
    logger.info(
        "Loading onnx-asr model '%s' (quantization=%s, providers=%s, tuned sess_options).",
        model_asr,
        quantization,
        resolved_providers,
    )
    model = onnx_asr.load_model(
        model_asr,
        quantization=quantization,
        sess_options=build_asr_session_options(),
        providers=resolved_providers,
    )
    logger.info("onnx-asr model loaded.")
    return OnnxAsrASRAdapter(
        model.with_timestamps(),
        admission=build_admission_controller(
            max_concurrency=max_concurrency, max_queue_depth=max_queue_depth
        ),
    )
