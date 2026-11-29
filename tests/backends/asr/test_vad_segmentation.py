"""VAD Segmentation: each Speech Span of a window is decoded by the wrapped ASR Adapter."""

# botica: ignore-file[test-through-interface] -- the assertions read the in-memory inner
# adapter this file builds and the public properties of the adapter

from __future__ import annotations

import asyncio

import pytest

from coro.audio import BYTES_PER_SAMPLE, SAMPLE_RATE
from coro.backends.asr.concurrency import AdmissionController
from coro.backends.asr.vad_segmentation import VadSegmentationASRAdapter
from coro.core.models import TranscriptToken
from coro.core.prompt import PROMPT_CHAR_LIMIT
from coro.pipelines.windowing import ASRWindowing
from support.speech_segmenter import FixedSpeechSegmenter

WINDOW = b"\x00\x00" * SAMPLE_RATE * 4


class SpanASR:
    """An ASR Adapter answering ``words`` tokens per call, each 0.1 s long, from 0.1 s.

    With ``admission`` set, each call takes a permit, as the backend adapters do.
    """

    honours_prompt = True

    def __init__(
        self,
        *,
        words: int = 1,
        word: str = " w",
        admission: AdmissionController | None = None,
    ) -> None:
        self.words = words
        self.word = word
        self.admission = admission
        self.calls: list[tuple[int, str | None, str | None]] = []

    async def transcribe_pcm(self, pcm, *, language=None, prompt=None):
        """Keep the call, then answer the tokens."""
        if self.admission is None:
            return self._answer(pcm, language, prompt)
        async with self.admission.admit():
            await asyncio.sleep(0)
            return self._answer(pcm, language, prompt)

    def _answer(self, pcm, language, prompt) -> list[TranscriptToken]:
        self.calls.append((len(pcm) // BYTES_PER_SAMPLE, language, prompt))
        n = len(self.calls)
        return [
            TranscriptToken(
                start=0.1 * (i + 1), end=0.1 * (i + 2), text=f"{self.word}{n}", probability=0.75
            )
            for i in range(self.words)
        ]


class ResolvingASR(SpanASR):
    """A SpanASR that resolves languages to their base subtag, like Canary."""

    fallback_language = "es"

    def __init__(self) -> None:
        super().__init__()
        self.resolved: list[str | None] = []

    def resolve_language(self, language: str | None) -> str:
        self.resolved.append(language)
        return (language or self.fallback_language).split("-")[0]


def _wrap(inner, spans: list[tuple[int, int]]) -> VadSegmentationASRAdapter:
    return VadSegmentationASRAdapter(inner, speech_segmenter=FixedSpeechSegmenter(spans))


@pytest.mark.asyncio
async def test_tokens_are_shifted_by_the_speech_span_start_and_keep_their_probability():
    inner = SpanASR()
    adapter = _wrap(inner, [(8000, 16000), (32000, 40000)])

    tokens = await adapter.transcribe_pcm(WINDOW)

    assert [(t.start, t.end, t.text, t.probability) for t in tokens] == [
        (pytest.approx(0.6), pytest.approx(0.7), " w1", 0.75),
        (pytest.approx(2.1), pytest.approx(2.2), " w2", 0.75),
    ]
    assert [samples for samples, _, _ in inner.calls] == [8000, 8000]


@pytest.mark.asyncio
async def test_a_window_without_speech_spans_never_calls_the_adapter():
    inner = SpanASR()

    tokens = await _wrap(inner, []).transcribe_pcm(WINDOW)

    assert (tokens, inner.calls) == ([], [])


@pytest.mark.asyncio
async def test_the_first_span_gets_the_window_prompt_and_later_spans_the_chained_prompt():
    inner = SpanASR()
    adapter = _wrap(inner, [(0, 1000), (2000, 3000), (4000, 5000)])

    await adapter.transcribe_pcm(WINDOW, prompt="Before.")

    assert [prompt for _, _, prompt in inner.calls] == ["Before.", "Before. w1", "Before. w1 w2"]


@pytest.mark.asyncio
async def test_a_later_span_without_a_window_prompt_gets_the_earlier_text_only():
    inner = SpanASR()

    await _wrap(inner, [(0, 1000), (2000, 3000)]).transcribe_pcm(WINDOW)

    assert [prompt for _, _, prompt in inner.calls] == [None, " w1"]


@pytest.mark.asyncio
async def test_the_chained_prompt_is_cut_to_the_prompt_limits():
    inner = SpanASR(words=60, word=" abcd")

    await _wrap(inner, [(0, 1000), (2000, 3000)]).transcribe_pcm(WINDOW, prompt="P" * 300)

    chained = inner.calls[1][2]
    assert chained is not None
    assert len(chained) == PROMPT_CHAR_LIMIT
    assert chained.endswith(" abcd1")
    assert "P" not in chained


@pytest.mark.asyncio
async def test_the_language_is_resolved_once_per_window_and_reaches_every_span():
    inner = ResolvingASR()

    await _wrap(inner, [(0, 1000), (2000, 3000)]).transcribe_pcm(WINDOW, language="es-US")

    assert inner.resolved == ["es-US"]
    assert [language for _, language, _ in inner.calls] == ["es", "es"]


@pytest.mark.asyncio
async def test_a_serialized_adapter_decodes_several_spans_of_concurrent_windows():
    admission = AdmissionController(max_concurrency=1, max_queue_depth=8)
    inner = SpanASR(admission=admission)
    adapter = _wrap(inner, [(0, 1000), (2000, 3000), (4000, 5000)])

    results = await asyncio.gather(*(adapter.transcribe_pcm(WINDOW) for _ in range(3)))

    assert [len(tokens) for tokens in results] == [3, 3, 3]
    assert admission.admitted_total == 9


@pytest.mark.asyncio
async def test_disabled_vad_segmentation_calls_the_adapter_once_with_the_whole_window():
    inner = SpanASR()

    await ASRWindowing(window_seconds=30.0, overlap_seconds=2.0).transcribe_pcm(WINDOW, asr=inner)

    assert [samples for samples, _, _ in inner.calls] == [len(WINDOW) // BYTES_PER_SAMPLE]


@pytest.mark.asyncio
async def test_asr_windowing_through_vad_segmentation_places_tokens_on_the_audio_timeline():
    inner = SpanASR()
    adapter = _wrap(inner, [(16000, 24000)])

    result = await ASRWindowing(window_seconds=30.0, overlap_seconds=2.0).transcribe_pcm(
        WINDOW, asr=adapter
    )

    assert [(t.start, t.text) for t in result.tokens] == [(pytest.approx(1.1), " w1")]


@pytest.mark.asyncio
async def test_forwards_the_wrapped_adapters_attributes():
    admission = AdmissionController(max_concurrency=2, max_queue_depth=3)
    inner = ResolvingASR()
    inner.admission = admission
    inner.honours_prompt = False

    async def detect_language(pcm: bytes) -> str:
        return "fr"

    inner.detect_language = detect_language  # type: ignore[attr-defined]
    adapter = _wrap(inner, [])

    assert adapter.inner is inner
    assert adapter.admission is admission
    assert adapter.honours_prompt is False
    assert adapter.fallback_language == "es"
    assert adapter.resolve_language("pt-BR") == "pt"
    assert await adapter.detect_language(WINDOW) == "fr"


@pytest.mark.asyncio
async def test_an_adapter_without_optional_attributes_forwards_none():
    adapter = _wrap(SpanASR(), [])

    assert (adapter.admission, adapter.fallback_language) == (None, None)
    assert adapter.resolve_language("es-US") == "es-US"
    assert await adapter.detect_language(WINDOW) is None
