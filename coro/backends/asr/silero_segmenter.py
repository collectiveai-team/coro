"""Speech Segmenter adapter over onnx-asr's Silero VAD.

``segment_batch`` is not part of onnx-asr's documented API, so this module is
the only one that calls it, and ``pyproject.toml`` pins the ``onnx-asr``
version it was written against. The caller sets the threshold, the padding and
the maximum Speech Span through ``SileroParameters``; the other parameters are
onnx-asr 0.11.0's defaults (exit threshold ``threshold - 0.15``, minimum speech
250 ms, minimum silence 100 ms), except the minimum speech duration, which is
raised to ``2 * speech_pad_ms`` when the padding exceeds 125 ms
(``min_speech_duration_ms``). The adapter then drops the invalid spans that
remain (``valid_speech_spans``) and merges consecutive Speech Spans across
short gaps (``merge_speech_spans``).

onnx-asr 0.11.0's ``BaseVad._merge_segments`` compares the unpadded length of
a segment with ``min_speech_duration_ms - 2 * speech_pad``. With a padding
above 125 ms that bound is negative, and the loop's two sentinels come out as
Speech Spans on every call, on silence too: ``(-INF, -INF)`` as
``(0, -999999999995200)`` and ``(len, len)`` as the last ``speech_pad_ms`` of
the audio. A bound of ``2 * speech_pad_ms`` makes it zero, so every segment
Silero found is kept and the sentinels are not. Evidence: issue 153 / 13.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final, Literal, Protocol

import numpy as np

from coro.backends.asr.onnx_session import build_asr_session_options, providers_for_device
from coro.core.logger import get_logger
from coro.settings.selection import ONNX_ASR_SILERO_PARAMETERS, SileroParameters

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import numpy.typing as npt

logger = get_logger(__name__)

SAMPLE_RATE: Final = 16_000
# One Silero hop (512 samples) plus its context (64) at 16 kHz. Shorter input
# leaves Silero without a single complete frame.
MIN_INPUT_SAMPLES: Final = 576
ONNX_ASR_MIN_SPEECH_MS: Final = 250.0
SPEECH_SPAN_FILTER_REVISION: Final = "1"
"""Version of the minimum speech and ``valid_speech_spans`` rules; part of the ASR Fingerprint."""


class _SileroVad(Protocol):
    def segment_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        sample_rate: Literal[8_000, 16_000],
        **kwargs: float,
    ) -> Iterator[Iterator[tuple[int, int]]]: ...


def min_speech_duration_ms(speech_pad_ms: float) -> float:
    """Return the ``min_speech_duration_ms`` that keeps onnx-asr's bound at zero or above."""
    return max(ONNX_ASR_MIN_SPEECH_MS, 2 * speech_pad_ms)


def valid_speech_spans(spans: Iterable[tuple[int, int]], *, samples: int) -> list[tuple[int, int]]:
    """Clip Speech Spans to ``[0, samples]`` and drop those shorter than ``MIN_INPUT_SAMPLES``.

    Silero cannot find speech in less than one frame, so a shorter span is an
    artefact such as onnx-asr's ``(0, -999999999995200)`` sentinel; sliced, it
    gives a clip that an ASR backend cannot transcribe (Canary decodes an
    empty clip to a word loop up to its decode cap).
    """
    valid: list[tuple[int, int]] = []
    for start, end in spans:
        start, end = max(start, 0), min(end, samples)
        if end - start >= MIN_INPUT_SAMPLES:
            valid.append((start, end))
    return valid


def merge_speech_spans(
    spans: Iterable[tuple[int, int]], *, max_gap_samples: int, max_span_samples: int
) -> list[tuple[int, int]]:
    """Merge consecutive Speech Spans separated by at most ``max_gap_samples``.

    A merge that would make a Speech Span longer than ``max_span_samples``
    does not happen; the next Speech Span starts a new one. ``spans`` must be
    sorted and must not overlap.
    """
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged:
            first, last = merged[-1]
            if start - last <= max_gap_samples and end - first <= max_span_samples:
                merged[-1] = (first, end)
                continue
        merged.append((start, end))
    return merged


class SileroSpeechSegmenter:
    """Speech Segmenter that returns the Speech Spans of onnx-asr's Silero VAD."""

    def __init__(
        self, vad: _SileroVad, *, parameters: SileroParameters = ONNX_ASR_SILERO_PARAMETERS
    ) -> None:
        """Wrap a loaded onnx-asr Silero VAD.

        Args:
            vad: The object ``onnx_asr.load_vad("silero")`` returns.
            parameters: How Silero finds and merges Speech Spans.

        """
        self._vad = vad
        self._parameters = parameters

    @property
    def parameters(self) -> SileroParameters:
        """The Silero parameters this Speech Segmenter uses."""
        return self._parameters

    def with_threshold(self, threshold: float) -> SileroSpeechSegmenter:
        """Return a Speech Segmenter over the same loaded Silero that uses ``threshold``."""
        return SileroSpeechSegmenter(
            self._vad, parameters=replace(self._parameters, threshold=threshold)
        )

    def speech_spans(self, pcm: bytes) -> list[tuple[int, int]]:
        """Return the Speech Spans of 16 kHz mono s16le ``pcm``.

        Input shorter than ``MIN_INPUT_SAMPLES`` returns no Speech Spans
        without calling Silero.
        """
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio) < MIN_INPUT_SAMPLES:
            return []
        parameters = self._parameters
        (spans,) = self._vad.segment_batch(
            audio[None, :],
            np.array([len(audio)], dtype=np.int64),
            SAMPLE_RATE,
            threshold=parameters.threshold,
            speech_pad_ms=parameters.speech_pad_ms,
            max_speech_duration_s=parameters.max_span_seconds,
            min_speech_duration_ms=min_speech_duration_ms(parameters.speech_pad_ms),
        )
        found = valid_speech_spans(
            ((int(start), int(end)) for start, end in spans), samples=len(audio)
        )
        if parameters.merge_gap_seconds <= 0:
            return found
        return merge_speech_spans(
            found,
            max_gap_samples=round(parameters.merge_gap_seconds * SAMPLE_RATE),
            max_span_samples=round(parameters.max_span_seconds * SAMPLE_RATE),
        )


def build_silero_speech_segmenter(
    device: str = "auto", *, parameters: SileroParameters = ONNX_ASR_SILERO_PARAMETERS
) -> SileroSpeechSegmenter:
    """Load onnx-asr's Silero VAD with Coro's tuned session options.

    Args:
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``.
        parameters: How Silero finds and merges Speech Spans.

    Returns:
        A Speech Segmenter ready for use.

    """
    import onnx_asr
    from onnx_asr.vad import BaseVad

    providers = providers_for_device(device)
    logger.info("Loading Silero Speech Segmenter (providers=%s, %s).", providers, parameters)
    vad = onnx_asr.load_vad("silero", sess_options=build_asr_session_options(), providers=providers)
    if not isinstance(vad, BaseVad):
        msg = f"onnx_asr.load_vad('silero') returned {type(vad).__name__}, not a BaseVad"
        raise TypeError(msg)
    return SileroSpeechSegmenter(vad, parameters=parameters)
