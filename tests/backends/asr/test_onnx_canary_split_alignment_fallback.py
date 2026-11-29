"""onnx-canary-split: a failed CTC alignment keeps the window's words with spread timings."""

from __future__ import annotations

from types import SimpleNamespace

from coro.backends.asr.onnx_canary_split import OnnxCanarySplitASRAdapter
from coro.core.models import TranscriptToken

_SAMPLE_RATE = 16000
_LANGUAGES = {"es": 171}


def _pcm(seconds: float = 1.0) -> bytes:
    return b"\x00\x00" * int(_SAMPLE_RATE * seconds)


class _SequenceAsr:
    """Decodes each window to the next text of a fixed list."""

    language_token_ids = _LANGUAGES

    def __init__(self, texts):
        self._texts = iter(texts)

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        yield SimpleNamespace(text=next(self._texts))


class _AlignerFailingOn:
    """Word aligner that rejects one transcript and aligns the rest at fixed times."""

    def __init__(self, failing_text):
        self._failing_text = failing_text

    def align(self, audio, text):
        if text == self._failing_text:
            raise ValueError("Canary CTC alignment did not match all transcript words")
        return [
            TranscriptToken(start=0.1, end=0.2, text=f" {word}", probability=1.0)
            for word in text.split()
        ]


class TestAlignmentFallback:
    async def test_a_failed_window_keeps_its_words_and_other_windows_stay_aligned(self):
        adapter = _adapter_with_aligner(
            _SequenceAsr(["uno dos", "tres tres tres", "cuatro"]),
            _AlignerFailingOn("tres tres tres"),
        )

        windows = [await adapter.transcribe_pcm(_pcm(3.0), language="es") for _ in range(3)]

        assert [[t.text for t in window] for window in windows] == [
            [" uno", " dos"],
            [" tres", " tres", " tres"],
            [" cuatro"],
        ]
        assert [(t.start, t.end) for t in windows[0]] == [(0.1, 0.2), (0.1, 0.2)]
        assert [(t.start, t.end) for t in windows[1]] == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]

    async def test_fallback_timings_stay_inside_the_window(self):
        adapter = _adapter_with_aligner(
            _SequenceAsr(["a b c d e f g"]), _AlignerFailingOn("a b c d e f g")
        )

        tokens = await adapter.transcribe_pcm(_pcm(1.5), language="es")

        assert min(t.start for t in tokens) >= 0.0
        assert max(t.end for t in tokens) <= 1.5

    async def test_each_fallback_is_counted_once(self):
        adapter = _adapter_with_aligner(
            _SequenceAsr(["mal", "bien", "mal"]), _AlignerFailingOn("mal")
        )

        for _ in range(3):
            await adapter.transcribe_pcm(_pcm(), language="es")

        assert adapter.alignment_fallbacks_total == 2


def _adapter_with_aligner(asr, aligner):
    return OnnxCanarySplitASRAdapter(asr, word_aligner=aligner)
