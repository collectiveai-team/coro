"""A Canary clip whose decode hit its token cap has its word loop cut before alignment."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from coro.backends.asr.onnx_canary_split import OnnxCanarySplitASRAdapter
from coro.core.models import TranscriptToken

SAMPLE_RATE = 16_000
LOOP = "Hola, " + "güey " * 40


class CappedTextAsr:
    """Decodes row ``i`` to ``texts[i]`` and reports ``cap_hits[i]`` per thread, like the model."""

    def __init__(self, texts: list[str], cap_hits: list[bool]) -> None:
        self.language_token_ids = {"es": 171}
        self.texts = texts
        self.cap_hits = cap_hits
        self.batches: list[int] = []
        self._last = threading.local()

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        self.batches.append(len(waveforms_len))
        self._last.hits = self.cap_hits[: len(waveforms_len)]
        return iter([SimpleNamespace(text=text) for text in self.texts[: len(waveforms_len)]])

    def decode_cap_hits(self) -> list[bool]:
        return list(getattr(self._last, "hits", ()))


class WordAligner:
    """Aligns word i to [i, i + 0.5) s; no frame budget, so only the cap cuts a loop."""

    def align(self, audio, text):
        return [
            TranscriptToken(start=float(i), end=i + 0.5, text=f" {word}", probability=1.0)
            for i, word in enumerate(text.split())
        ]


def _pcm(seconds: float) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * seconds)


def _texts(clips: list[list[TranscriptToken]]) -> list[str]:
    return [" ".join(token.text.strip() for token in clip) for clip in clips]


async def test_a_capped_clip_keeps_two_repetitions_of_its_loop():
    asr = CappedTextAsr(["uno dos", LOOP], [False, True])
    adapter = OnnxCanarySplitASRAdapter(asr, word_aligner=WordAligner())

    clips = await adapter.transcribe_pcm_batch([_pcm(1.0), _pcm(2.0)], language="es")

    assert _texts(clips) == ["uno dos", "Hola, güey güey"]
    assert adapter.decode_cap_hits_total == 1
    assert adapter.word_loop_recoveries_total == 0


async def test_a_loop_that_fits_the_frame_budget_is_kept_without_a_cap_hit():
    asr = CappedTextAsr([LOOP], [False])
    adapter = OnnxCanarySplitASRAdapter(asr, word_aligner=WordAligner())

    (clip,) = await adapter.transcribe_pcm_batch([_pcm(2.0)], language="es")

    assert len(clip) == 41
    assert adapter.decode_cap_hits_total == 0


async def test_an_empty_clip_has_no_tokens_and_is_not_decoded():
    asr = CappedTextAsr(["uno dos"], [False])
    adapter = OnnxCanarySplitASRAdapter(asr, word_aligner=WordAligner())

    clips = await adapter.transcribe_pcm_batch([b"", _pcm(1.0), b""], language="es")

    assert _texts(clips) == ["", "uno dos", ""]
    assert asr.batches == [1]
    assert await adapter.transcribe_pcm(b"", language="es") == []
    assert asr.batches == [1]
