"""Speech Segmenter adapter over onnx-asr's Silero VAD.

``segment_batch`` is not part of onnx-asr's documented API, so this module is
the only one that calls it, and ``pyproject.toml`` pins the ``onnx-asr``
version it was written against. Apart from the threshold, which the caller
sets (0.5 by default), the segmentation parameters are onnx-asr 0.11.0's
defaults (exit threshold ``threshold - 0.15``, minimum speech 250 ms, minimum
silence 100 ms, padding 30 ms, maximum Speech Span 20 s).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, Protocol

import numpy as np

from coro.backends.asr.onnx_session import build_asr_session_options, providers_for_device
from coro.core.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy.typing as npt

logger = get_logger(__name__)

SAMPLE_RATE: Final = 16_000
# One Silero hop (512 samples) plus its context (64) at 16 kHz. Shorter input
# leaves Silero without a single complete frame.
MIN_INPUT_SAMPLES: Final = 576
DEFAULT_THRESHOLD: Final = 0.5


class _SileroVad(Protocol):
    def segment_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        sample_rate: Literal[8_000, 16_000],
        **kwargs: float,
    ) -> Iterator[Iterator[tuple[int, int]]]: ...


class SileroSpeechSegmenter:
    """Speech Segmenter that returns the Speech Spans of onnx-asr's Silero VAD."""

    def __init__(self, vad: _SileroVad, *, threshold: float = DEFAULT_THRESHOLD) -> None:
        """Wrap a loaded onnx-asr Silero VAD.

        Args:
            vad: The object ``onnx_asr.load_vad("silero")`` returns.
            threshold: Silero speech probability threshold.

        """
        self._vad = vad
        self._threshold = threshold

    def speech_spans(self, pcm: bytes) -> list[tuple[int, int]]:
        """Return the Speech Spans of 16 kHz mono s16le ``pcm``.

        Input shorter than ``MIN_INPUT_SAMPLES`` returns no Speech Spans
        without calling Silero.
        """
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio) < MIN_INPUT_SAMPLES:
            return []
        (spans,) = self._vad.segment_batch(
            audio[None, :],
            np.array([len(audio)], dtype=np.int64),
            SAMPLE_RATE,
            threshold=self._threshold,
        )
        return [(int(start), int(end)) for start, end in spans]


def build_silero_speech_segmenter(
    device: str = "auto", *, threshold: float = DEFAULT_THRESHOLD
) -> SileroSpeechSegmenter:
    """Load onnx-asr's Silero VAD with Coro's tuned session options.

    Args:
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``.
        threshold: Silero speech probability threshold.

    Returns:
        A Speech Segmenter ready for use.

    """
    import onnx_asr
    from onnx_asr.vad import BaseVad

    providers = providers_for_device(device)
    logger.info("Loading Silero Speech Segmenter (providers=%s).", providers)
    vad = onnx_asr.load_vad("silero", sess_options=build_asr_session_options(), providers=providers)
    if not isinstance(vad, BaseVad):
        msg = f"onnx_asr.load_vad('silero') returned {type(vad).__name__}, not a BaseVad"
        raise TypeError(msg)
    return SileroSpeechSegmenter(vad, threshold=threshold)
