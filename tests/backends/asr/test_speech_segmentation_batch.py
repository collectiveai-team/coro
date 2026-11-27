"""Speech Segmentation sends Speech Spans in batches to an adapter that decodes batches."""

from __future__ import annotations

import asyncio

import pytest

from coro.audio import BYTES_PER_SAMPLE, SAMPLE_RATE
from coro.backends.asr.concurrency import AdmissionController
from coro.backends.asr.speech_segmentation import SPAN_BATCH_SIZE, SpeechSegmentationASRAdapter
from coro.core.models import TranscriptToken
from support.speech_segmenter import FixedSpeechSegmenter

WINDOW = b"\x00\x00" * SAMPLE_RATE * 30


class BatchSpanASR:
    """An ASR Adapter that decodes batches, one admission per batch.

    Each clip gets one token at 0.1 s named after its length in samples, so a
    test can tell the Speech Spans apart.
    """

    honours_prompt = True

    def __init__(self, admission: AdmissionController | None = None) -> None:
        self.admission = admission or AdmissionController(max_concurrency=1, max_queue_depth=8)
        self.batches: list[tuple[list[int], str | None, str | None]] = []
        self.single_calls = 0

    async def transcribe_pcm(self, pcm, *, language=None, prompt=None):
        """Count the call; Speech Segmentation must not use it for this adapter."""
        self.single_calls += 1
        return []

    async def transcribe_pcm_batch(self, pcms, *, language=None, prompt=None):
        """Keep the batch, then answer one token per clip."""
        async with self.admission.admit():
            await asyncio.sleep(0)
            sizes = [len(pcm) // BYTES_PER_SAMPLE for pcm in pcms]
            self.batches.append((sizes, language, prompt))
            return [
                [TranscriptToken(start=0.1, end=0.2, text=f" s{size}", probability=0.5)]
                for size in sizes
            ]


def _spans(count: int) -> list[tuple[int, int]]:
    """Return ``count`` Speech Spans of distinct lengths, one per second."""
    return [(i * SAMPLE_RATE, i * SAMPLE_RATE + 1000 + i) for i in range(count)]


def _wrap(inner, spans) -> SpeechSegmentationASRAdapter:
    return SpeechSegmentationASRAdapter(inner, speech_segmenter=FixedSpeechSegmenter(spans))


@pytest.mark.asyncio
async def test_spans_go_in_batches_of_at_most_eight():
    inner = BatchSpanASR()

    await _wrap(inner, _spans(19)).transcribe_pcm(WINDOW)

    assert SPAN_BATCH_SIZE == 8
    assert [len(sizes) for sizes, _, _ in inner.batches] == [8, 8, 3]
    assert inner.single_calls == 0


@pytest.mark.asyncio
async def test_each_batch_takes_one_admission():
    inner = BatchSpanASR()

    await _wrap(inner, _spans(9)).transcribe_pcm(WINDOW)

    assert inner.admission.admitted_total == 2


@pytest.mark.asyncio
async def test_batched_tokens_keep_span_order_and_are_shifted_by_each_span_start():
    inner = BatchSpanASR()
    spans = _spans(10)

    tokens = await _wrap(inner, spans).transcribe_pcm(WINDOW)

    assert [t.text for t in tokens] == [f" s{end - start}" for start, end in spans]
    assert [t.start for t in tokens] == pytest.approx([i + 0.1 for i in range(10)], abs=1e-9)


@pytest.mark.asyncio
async def test_every_batch_gets_the_window_prompt_and_the_resolved_language():
    inner = BatchSpanASR()

    await _wrap(inner, _spans(9)).transcribe_pcm(WINDOW, language="es", prompt="Antes.")

    assert [(language, prompt) for _, language, prompt in inner.batches] == [
        ("es", "Antes."),
        ("es", "Antes."),
    ]


@pytest.mark.asyncio
async def test_a_window_without_speech_spans_makes_no_batch_call():
    inner = BatchSpanASR()

    assert await _wrap(inner, []).transcribe_pcm(WINDOW) == []
    assert inner.batches == []
