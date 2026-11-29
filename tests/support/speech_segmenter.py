"""In-memory Speech Segmenter for the VAD Segmentation tests."""

from __future__ import annotations

import sys

import pytest

from coro.audio import BYTES_PER_SAMPLE
from coro.backends.asr import silero_segmenter
from coro.settings.selection import SileroParameters


class FixedSpeechSegmenter:
    """A Speech Segmenter that returns the same Speech Spans, clipped to the input."""

    def __init__(self, spans: list[tuple[int, int]], *, threshold: float | None = None) -> None:
        self.spans = spans
        self.threshold = threshold
        self.calls: list[int] = []
        self.thresholds: list[float] = []

    def speech_spans(self, pcm: bytes) -> list[tuple[int, int]]:
        """Return the configured Speech Spans that start inside ``pcm``."""
        samples = len(pcm) // BYTES_PER_SAMPLE
        self.calls.append(samples)
        return [(start, min(end, samples)) for start, end in self.spans if start < samples]

    def with_threshold(self, threshold: float) -> FixedSpeechSegmenter:
        """Keep ``threshold``, then return a Speech Segmenter with the same spans and calls."""
        self.thresholds.append(threshold)
        other = FixedSpeechSegmenter(self.spans, threshold=threshold)
        other.calls = self.calls
        return other


def serve_whole_input_speech_segmenter(monkeypatch: pytest.MonkeyPatch) -> FixedSpeechSegmenter:
    """Make the Silero builder return a Speech Segmenter whose one Speech Span is the whole input.

    The ASR Adapter that VAD Segmentation wraps then receives each window
    unchanged, and no test loads Silero or reaches the network.
    """
    segmenter = FixedSpeechSegmenter([(0, sys.maxsize)])

    def build(device: str = "auto", *, parameters: SileroParameters) -> FixedSpeechSegmenter:
        return segmenter

    monkeypatch.setattr(silero_segmenter, "build_silero_speech_segmenter", build)
    return segmenter
