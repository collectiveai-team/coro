"""In-memory Speech Segmenter for the Speech Segmentation tests."""

from __future__ import annotations

from coro.audio import BYTES_PER_SAMPLE


class FixedSpeechSegmenter:
    """A Speech Segmenter that returns the same Speech Spans, clipped to the input."""

    def __init__(self, spans: list[tuple[int, int]]) -> None:
        self.spans = spans
        self.calls: list[int] = []

    def speech_spans(self, pcm: bytes) -> list[tuple[int, int]]:
        """Return the configured Speech Spans that start inside ``pcm``."""
        samples = len(pcm) // BYTES_PER_SAMPLE
        self.calls.append(samples)
        return [(start, min(end, samples)) for start, end in self.spans if start < samples]
