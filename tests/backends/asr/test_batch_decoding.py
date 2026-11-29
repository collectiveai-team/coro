"""Batched and sequential decoding of the same Speech Spans give the same tokens.

Each fake decoder reads its words from the audio itself: a clip is made of
bursts of constant amplitude, and each burst is one word named after its
amplitude, at the burst's start. A decoder that read the zero padding of a
batch, or mixed up the rows, would answer different words or times.
"""

# botica: ignore-file[test-through-interface] -- the assertions read the in-memory fakes
# this file builds (batch_sizes) and the public counters of the adapters

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from onnx_asr.adapters import TimestampedResultsAsrAdapter
from onnx_asr.asr import TimestampedResult

from coro.backends.asr.onnx_asr import OnnxAsrASRAdapter
from coro.backends.asr.onnx_canary_split import OnnxCanarySplitASRAdapter
from coro.backends.asr.onnx_canary_split_retry import DecoderRetry
from coro.core.models import TranscriptToken
from support.speech_segmenter import FixedSpeechSegmenter

SAMPLE_RATE = 16_000
TIME_TOLERANCE = 0.032


def _clip(*bursts: tuple[float, float, int]) -> bytes:
    """Return a clip of silence with ``(start, end, amplitude)`` bursts, in seconds."""
    end = max(stop for _, stop, _ in bursts) + 0.2
    samples = np.zeros(int(end * SAMPLE_RATE), dtype=np.int16)
    for start, stop, amplitude in bursts:
        samples[int(start * SAMPLE_RATE) : int(stop * SAMPLE_RATE)] = amplitude * 100
    return samples.tobytes()


CLIPS = [
    _clip((0.1, 0.4, 1), (0.6, 0.9, 2)),
    _clip((0.0, 0.2, 3)),
    _clip((0.3, 1.5, 4), (2.0, 2.4, 5), (3.0, 3.1, 6)),
    _clip((0.5, 0.7, 7)),
]


def _bursts(audio: np.ndarray) -> list[tuple[float, str]]:
    """Return each burst of ``audio`` as (start seconds, word)."""
    levels = np.rint(audio * 32768.0 / 100).astype(int)
    words: list[tuple[float, str]] = []
    for index, level in enumerate(levels):
        if level and (index == 0 or levels[index - 1] != level):
            words.append((index / SAMPLE_RATE, f"w{level}"))
    return words


def _assert_same(batched: list[list[TranscriptToken]], sequential: list[list[TranscriptToken]]):
    assert [[t.text for t in clip] for clip in batched] == [
        [t.text for t in clip] for clip in sequential
    ]
    for batched_clip, sequential_clip in zip(batched, sequential, strict=True):
        for b, s in zip(batched_clip, sequential_clip, strict=True):
            assert b.start == pytest.approx(s.start, abs=TIME_TOLERANCE)
            assert b.end == pytest.approx(s.end, abs=TIME_TOLERANCE)


# MARK: onnx-asr
class BurstAsr:
    """An onnx-asr ``Asr`` whose ``recognize_batch`` reads the bursts of each row."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        self.batch_sizes.append(len(waveforms))
        for row, length in zip(waveforms, waveforms_len, strict=True):
            words = _bursts(row[:length])
            yield TimestampedResult(
                text=" ".join(word for _, word in words),
                tokens=[f" {word}" for _, word in words],
                timestamps=[start for start, _ in words],
                logprobs=[-0.1] * len(words),
            )


def _passthrough_resampler(waveforms, waveforms_len, sample_rate):
    return waveforms, waveforms_len


def _onnx_asr_adapter() -> tuple[OnnxAsrASRAdapter, BurstAsr]:
    asr = BurstAsr()
    model = TimestampedResultsAsrAdapter(asr, _passthrough_resampler)  # type: ignore[arg-type]
    return OnnxAsrASRAdapter(model), asr


@pytest.mark.asyncio
async def test_onnx_asr_batched_and_sequential_decoding_give_the_same_tokens():
    adapter, asr = _onnx_asr_adapter()

    sequential = [await adapter.transcribe_pcm(clip, language="es") for clip in CLIPS]
    batched = await adapter.transcribe_pcm_batch(CLIPS, language="es")

    _assert_same(batched, sequential)
    assert [t.text for t in batched[2]] == [" w4", " w5", " w6"]
    assert asr.batch_sizes == [1, 1, 1, 1, 4]


@pytest.mark.asyncio
async def test_onnx_asr_batch_takes_one_admission():
    adapter, _ = _onnx_asr_adapter()

    await adapter.transcribe_pcm_batch(CLIPS)

    assert adapter.admission.admitted_total == 1


@pytest.mark.asyncio
async def test_onnx_asr_empty_batch_decodes_nothing():
    adapter, asr = _onnx_asr_adapter()

    assert await adapter.transcribe_pcm_batch([]) == []
    assert asr.batch_sizes == []


# MARK: onnx-canary-split
class BurstCanary:
    """A split Canary decoder whose text is the bursts of each row.

    A row whose bursts include ``loop_level`` decodes to that word repeated,
    a word loop that the INT8 retry must catch.
    """

    def __init__(self, loop_level: int | None = None) -> None:
        self.language_token_ids = {"es": 171}
        self.loop_level = loop_level
        self.batch_sizes: list[int] = []

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        self.batch_sizes.append(len(waveforms))
        for row, length in zip(waveforms, waveforms_len, strict=True):
            words = [word for _, word in _bursts(row[:length])]
            if f"w{self.loop_level}" in words:
                words = [f"w{self.loop_level}"] * 8
            yield SimpleNamespace(text=" ".join(words))


class BurstAligner:
    """Aligns each word to its burst, and rejects texts that do not match the bursts."""

    def align(self, audio, text):
        bursts = _bursts(audio)
        if [word for _, word in bursts] != text.split():
            raise ValueError("Canary CTC alignment did not match all transcript words")
        return [
            TranscriptToken(start=start, end=start + 0.1, text=f" {word}", probability=1.0)
            for start, word in bursts
        ]


def _canary_adapter(*, loop_level: int | None = None) -> OnnxCanarySplitASRAdapter:
    return OnnxCanarySplitASRAdapter(
        BurstCanary(loop_level),
        word_aligner=BurstAligner(),
        decoder_retry=DecoderRetry(asr=BurstCanary(), speech_segmenter=FixedSpeechSegmenter([])),
    )


@pytest.mark.asyncio
async def test_canary_batched_and_sequential_decoding_give_the_same_tokens():
    adapter = _canary_adapter()

    sequential = [await adapter.transcribe_pcm(clip, language="es") for clip in CLIPS]
    batched = await adapter.transcribe_pcm_batch(CLIPS, language="es")

    _assert_same(batched, sequential)
    assert [t.text for t in batched[0]] == [" w1", " w2"]


@pytest.mark.asyncio
async def test_canary_retries_only_the_misread_clip_of_a_batch():
    adapter = _canary_adapter(loop_level=5)

    sequential = [await adapter.transcribe_pcm(clip, language="es") for clip in CLIPS]
    batched = await adapter.transcribe_pcm_batch(CLIPS, language="es")

    _assert_same(batched, sequential)
    assert [t.text for t in batched[2]] == [" w4", " w5", " w6"]
    assert adapter.decoder_retries_total == {"alignment": 2}


@pytest.mark.asyncio
async def test_canary_spreads_words_of_a_clip_whose_alignment_fails():
    adapter = OnnxCanarySplitASRAdapter(BurstCanary(loop_level=3), word_aligner=BurstAligner())

    batched = await adapter.transcribe_pcm_batch(CLIPS, language="es")

    assert [t.text for t in batched[0]] == [" w1", " w2"]
    assert [t.text.strip() for t in batched[1]] == ["w3"] * 8
    assert adapter.alignment_fallbacks_total == 1


@pytest.mark.asyncio
async def test_canary_batch_decodes_once_with_one_admission():
    asr = BurstCanary()
    adapter = OnnxCanarySplitASRAdapter(asr, word_aligner=BurstAligner())

    await adapter.transcribe_pcm_batch(CLIPS, language="es")

    assert (asr.batch_sizes, adapter.admission.admitted_total) == ([4], 1)
