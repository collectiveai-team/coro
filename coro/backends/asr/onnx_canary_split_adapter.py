"""ASRAdapter for the onnx-canary-split backend.

See ``coro/backends/asr/onnx_canary_split.py``'s module docstring for the
Adapter Concurrency Policy and the forced-language and auto-LID design.
"""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from coro.audio import SAMPLE_RATE
from coro.backends.asr.canary_word_loops import align_reading, recover_word_loop
from coro.backends.asr.concurrency import AdmissionController, build_admission_controller
from coro.backends.asr.errors import AsrUnsupportedLanguageError
from coro.backends.asr.onnx_canary_split_language import (
    _partial_prompt_lid,
    resolve_canary_language,
)
from coro.backends.asr.onnx_canary_split_retry import RetryCountTable, keep_reading, retry_reason
from coro.backends.asr.subword_tokens import words_from_text
from coro.core.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from coro.backends.asr.canary_ctc_alignment import CanaryWordAligner
    from coro.backends.asr.onnx_canary_split_retry import DecoderRetry, RetryReason
    from coro.backends.asr.onnx_canary_split_language import CanaryLidModel

    import numpy.typing as npt

    from coro.core.models import TranscriptToken

logger = get_logger(__name__)

# Admission queue depth used when an adapter is built without explicit settings
# (direct construction in tests and tooling); the factory always passes one.
_DEFAULT_QUEUE_DEPTH = 32


class SplitCanaryAsr(Protocol):
    """The split-decode ``NemoConformerAED`` surface the adapter calls."""

    language_token_ids: dict[str, int]

    def recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: object,
    ) -> Iterator[object]:
        """Recognize a waveform batch, one result per waveform."""
        ...


class OnnxCanarySplitASRAdapter:
    """ASRAdapter wrapping the split-decode Canary pipeline.

    Adapter Concurrency Policy: **concurrent** -- the split-decode K/V cache is
    thread-local and the ONNX Runtime sessions are shared and thread-safe; see
    the module docstring. Load is bounded by an :class:`AdmissionController`
    sized from ``asr_max_concurrency`` (0 = auto-size from the core count).
    """

    honours_prompt: bool = False
    """Canary's decoder has no carried-prompt input port (only `language`/`pnc`
    prefix tokens); this matches `onnx-asr`'s own Canary integration.
    """

    def __init__(
        self,
        asr: SplitCanaryAsr,
        *,
        word_aligner: CanaryWordAligner,
        admission: AdmissionController | None = None,
        fallback_language: str = "en",
        decoder_retry: DecoderRetry | None = None,
    ) -> None:
        self._asr = asr
        self._decoder_retry = decoder_retry
        # The ASR instance's vocab-derived `<|xx|>` map -- this checkpoint's
        # supported-language set, never a hardcoded list.
        self._language_tokens: dict[str, int] = asr.language_token_ids
        self._fallback_language = fallback_language
        self._word_aligner = word_aligner
        self._admission = admission or build_admission_controller(
            max_concurrency=0, max_queue_depth=_DEFAULT_QUEUE_DEPTH
        )
        self._alignment_fallbacks = 0
        self._word_loop_recoveries = 0
        self._decoder_retries: RetryCountTable = {}
        self._counts_lock = threading.Lock()

    @property
    def alignment_fallbacks_total(self) -> int:
        """Windows whose CTC word alignment failed and got evenly spread word timings."""
        return self._alignment_fallbacks

    @property
    def word_loop_recoveries_total(self) -> int:
        """Windows whose word loop exceeded the CTC frame budget and was cut."""
        return self._word_loop_recoveries

    @property
    def decoder_retries_total(self) -> RetryCountTable:
        """Windows decoded again with the INT8 decoder step, per retry reason."""
        with self._counts_lock:
            return RetryCountTable(self._decoder_retries)

    @property
    def admission(self) -> AdmissionController:
        """Admission controller implementing this adapter's concurrency policy."""
        return self._admission

    @property
    def supported_languages(self) -> frozenset[str]:
        """Language codes this checkpoint can decode with, derived from its vocab."""
        return frozenset(self._language_tokens)

    @property
    def fallback_language(self) -> str:
        """Language used when a request carries none (``asr_fallback_language``).

        Public so the ASR Window Cache decorator can key an absent request
        language the same way :meth:`resolve_language` decodes it (base
        subtag of this value), without the cache layer knowing anything else
        about this backend -- see ``coro/cache/adapter.py``.
        """
        return self._fallback_language

    def resolve_language(self, language: str | None) -> str:
        """Resolve a request language to a vocab-backed Canary code.

        A blank or absent request language resolves to the adapter's
        ``fallback_language`` (``asr_fallback_language`` via the factory), so
        the decode prefix is never left to onnx_asr's hardcoded ``<|en|>``.
        Detection (slice 05) will take precedence by passing a detected
        language explicitly -- explicit beats the fallback here.

        Raises:
            AsrUnsupportedLanguageError: If the requested language (or the
                fallback, when the request carries none) matches no ``<|xx|>``
                token in the loaded vocab.

        """
        requested = language if (language or "").strip() else self._fallback_language
        resolved = resolve_canary_language(requested, self._language_tokens)
        if resolved is None:  # blank request and blank fallback
            raise AsrUnsupportedLanguageError("", supported_languages=self._language_tokens)
        return resolved

    async def detect_language(self, pcm: bytes) -> str | None:
        """Detect one window's source language via the Canary2 partial-prompt LID probe.

        Not part of the :class:`~coro.core.protocols.ASRAdapter` protocol --
        the auto-LID sticky pipeline layer (``coro/pipelines/windowing.py``)
        duck-types this (``getattr(asr, "detect_language", None)``), so every
        other backend is unaffected.

        Returns:
            The base-subtag language code (e.g. ``"es"``) when the probe's
            second decoder step emitted one of this checkpoint's ``<|xx|>``
            language tokens, else ``None``. Cross-checked against
            ``self._language_tokens`` (the same vocab-derived set
            :meth:`resolve_language` uses) rather than trusting
            :func:`_partial_prompt_lid`'s own regex match in isolation.

        """

        def _detect() -> str | None:
            lid_model = cast("CanaryLidModel", self._asr)  # noqa: BTTOOL004 -- the split-decode class has these private NemoConformerAED internals; SplitCanaryAsr does not name them
            code = _partial_prompt_lid(lid_model, pcm)
            return code if code in self._language_tokens else None

        async with self._admission.admit():
            return await asyncio.to_thread(_detect)

    async def transcribe_pcm(
        self,
        pcm: bytes,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[TranscriptToken]:
        """Transcribe raw PCM s16le 16 kHz mono bytes with an optional forced language.

        Note:
            ``prompt`` is accepted for protocol compatibility but ignored --
            same as plain ``onnx-asr``'s Canary integration: no text input
            port for a carried prompt, only `language`/`target_language`/`pnc`
            prefix tokens.

        Raises:
            AsrCapacityError: If the admission queue is full.
            AsrUnsupportedLanguageError: If the language (or the fallback,
                when the request carries none) matches no ``<|xx|>`` vocab
                token. Raised at resolution time, before admission, so every
                request surface gets it for free.

        """
        resolved = self.resolve_language(language)
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

        async with self._admission.admit():
            clips = await asyncio.to_thread(self._transcribe_clips, [pcm], [audio], resolved)
        return clips[0]

    async def transcribe_pcm_batch(
        self,
        pcms: Sequence[bytes],
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[list[TranscriptToken]]:
        """Transcribe several clips with one ``recognize_batch`` call and one admission.

        Each clip is aligned on its own, and gets the INT8 retry and the
        alignment fallback on its own, as in :meth:`transcribe_pcm`. Each
        clip's tokens are relative to that clip's start. ``prompt`` is ignored.

        Raises:
            AsrCapacityError: If the admission queue is full.
            AsrUnsupportedLanguageError: As for :meth:`transcribe_pcm`.

        """
        if not pcms:
            return []
        resolved = self.resolve_language(language)
        audios = [np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0 for pcm in pcms]

        async with self._admission.admit():
            return await asyncio.to_thread(self._transcribe_clips, pcms, audios, resolved)

    def _transcribe_clips(
        self, pcms: Sequence[bytes], audios: list[npt.NDArray[np.float32]], language: str
    ) -> list[list[TranscriptToken]]:
        """Decode the clips in one batch, then retry and align each clip on its own.

        A failed alignment does not fail the request: the clip keeps its
        decoded words, with timings spread evenly across the clip.
        """
        texts = _decode_texts(self._asr, audios, language)
        return [
            self._finish_clip(pcm, audio, text, language)
            for pcm, audio, text in zip(pcms, audios, texts, strict=True)
        ]

    def _finish_clip(
        self, pcm: bytes, audio: npt.NDArray[np.float32], text: str, language: str
    ) -> list[TranscriptToken]:
        """Align one decoded clip, retry it with the INT8 step when needed, or spread its words.

        A reading still rejected for exceeding the CTC frame budget has its word
        loop cut and is aligned again, so spread words never keep a loop.
        """
        reading = align_reading(self._word_aligner, audio, text)
        retry = self._decoder_retry
        if retry is not None:
            spans = retry.speech_segmenter.speech_spans(pcm) if reading.tokens is not None else []
            reason = retry_reason(reading.text, reading.tokens, spans, len(audio))
            if reason is not None:
                self._count_retry(reason)
                retried_text = _decode_texts(retry.asr, [audio], language)[0]
                retried = align_reading(self._word_aligner, audio, retried_text)
                reading = keep_reading(reason, reading, retried)
        if reading.tokens is None and (
            recovered := recover_word_loop(self._word_aligner, audio, reading)
        ):
            with self._counts_lock:
                self._word_loop_recoveries += 1
            reading = recovered
        if reading.tokens is not None:
            return reading.tokens
        return self._spread_words(reading.text, len(audio) / SAMPLE_RATE)

    def _spread_words(self, text: str, duration: float) -> list[TranscriptToken]:
        """Count an alignment fallback and spread the window's words across it."""
        with self._counts_lock:
            self._alignment_fallbacks += 1
        logger.warning(
            "CTC word alignment failed for a %.2f s window; spreading word timings.", duration
        )
        return words_from_text(text, 0.0, duration)

    def _count_retry(self, reason: RetryReason) -> None:
        with self._counts_lock:
            self._decoder_retries[reason] = self._decoder_retries.get(reason, 0) + 1


def _decode_texts(
    asr: SplitCanaryAsr, audios: list[npt.NDArray[np.float32]], language: str
) -> list[str]:
    """Decode the clips with one ``recognize_batch`` call and return each stripped text."""
    lengths = np.array([len(audio) for audio in audios], dtype=np.int64)
    batch = np.zeros((len(audios), int(lengths.max())), dtype=np.float32)
    for row, audio in enumerate(audios):
        batch[row, : len(audio)] = audio
    results = asr.recognize_batch(batch, lengths, language=language)
    return [(getattr(result, "text", "") or "").strip() for result in results]
