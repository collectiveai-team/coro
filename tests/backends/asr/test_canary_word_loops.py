"""Canary word loops that exceed the CTC frame budget are cut before word times."""

# botica: ignore-file[test-through-interface] -- the assertions read the in-memory fakes
# this file builds and the adapter's public counters

from __future__ import annotations

from types import SimpleNamespace

import pytest
from support.speech_segmenter import FixedSpeechSegmenter

from coro.backends.asr.canary_word_loops import cut_at_word_loop, repeated_phrase
from coro.backends.asr.ctc_viterbi import check_ctc_frame_budget
from coro.backends.asr.onnx_canary_split import OnnxCanarySplitASRAdapter
from coro.backends.asr.onnx_canary_split_retry import DecoderRetry
from coro.core.models import TranscriptToken

SAMPLE_RATE = 16_000
LANGUAGES = {"es": 171}
INTRO = "Pero Kelvin no lo demostró."


class TextAsr:
    """Decodes every window to the same text and counts its calls."""

    language_token_ids = LANGUAGES

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        self.calls += 1
        yield SimpleNamespace(text=self.text)


class FrameBudgetAligner:
    """Gives each word one CTC label and ``frames_per_second`` frames per second of audio.

    Texts over the budget are rejected by the production budget check; the
    others get word i at [i * 0.1, i * 0.1 + 0.05) s. Texts in ``rejected`` fail
    for another reason.
    """

    def __init__(self, frames_per_second: float = 2.0, rejected: tuple[str, ...] = ()) -> None:
        self.frames_per_second = frames_per_second
        self.rejected = rejected
        self.texts: list[str] = []

    def align(self, audio, text):
        self.texts.append(text)
        words = text.split()
        labels = [hash(word.lower().strip(",.")) for word in words]
        check_ctc_frame_budget(labels, int(len(audio) / SAMPLE_RATE * self.frames_per_second))
        if text in self.rejected:
            raise ValueError("Canary CTC alignment did not match all transcript words")
        return [
            TranscriptToken(start=i * 0.1, end=i * 0.1 + 0.05, text=f" {word}", probability=1.0)
            for i, word in enumerate(words)
        ]


def _pcm(seconds: float) -> bytes:
    return b"\x00\x00" * int(SAMPLE_RATE * seconds)


async def _tokens(adapter, seconds=10.0) -> list[TranscriptToken]:
    return await adapter.transcribe_pcm(_pcm(seconds), language="es")


# MARK: Loop detection
@pytest.mark.parametrize(
    ("text", "loop"),
    [
        ("92. 92. 92. 92. 92. 92.", "92"),
        ("Güey, güey, güey, güey, güey, güey", "güey"),
        ("a b " * 6, "a b"),
        ("uno dos tres cuatro " * 6, "uno dos tres cuatro"),
    ],
)
def test_loops_of_one_to_four_words_are_found(text, loop):
    assert repeated_phrase(text) == loop


@pytest.mark.parametrize(
    "text",
    [
        "no no no no no",
        "uno dos tres cuatro cinco " * 6,
        "sí, sí, claro, sí, sí, sí, sí",
    ],
)
def test_valid_repetition_is_not_a_loop(text):
    assert repeated_phrase(text) is None


# MARK: Loop cut
def test_a_one_word_loop_keeps_the_text_before_it_and_two_repetitions():
    text = INTRO + " Güey," * 159 + " Gü," * 48 + " Güey,"

    assert cut_at_word_loop(text) == f"{INTRO} Güey, Güey,"


def test_a_drifting_loop_tail_is_cut_with_the_loop():
    text = INTRO + " Güey," * 8 + " Gü, Güey, Gü, Gü, Güey, Gü," * 4

    assert cut_at_word_loop(text) == f"{INTRO} Güey, Güey,"


def test_a_multi_word_loop_keeps_two_repetitions():
    text = "Ello le ahorrará " + "tiempo y dinero, " * 20

    assert cut_at_word_loop(text) == "Ello le ahorrará tiempo y dinero, tiempo y dinero,"


@pytest.mark.parametrize("text", ["no no no no no", "sí, sí, claro, sí, sí, sí, sí", INTRO])
def test_repetition_below_the_loop_threshold_is_not_cut(text):
    assert cut_at_word_loop(text) == text


# MARK: Adapter recovery
async def test_a_loop_over_the_frame_budget_is_aligned_after_the_cut():
    aligner = FrameBudgetAligner()
    asr = TextAsr(INTRO + " Güey," * 159)
    adapter = OnnxCanarySplitASRAdapter(asr, word_aligner=aligner)

    tokens = await _tokens(adapter)

    assert [t.text.strip() for t in tokens] == [*INTRO.split(), "Güey,", "Güey,"]
    assert tokens[-1].start == pytest.approx(0.6, abs=1e-9)
    assert adapter.word_loop_recoveries_total == 1
    assert adapter.alignment_fallbacks_total == 0


async def test_a_loop_that_fits_the_frame_budget_is_kept():
    text = "si " * 8
    adapter = OnnxCanarySplitASRAdapter(TextAsr(text), word_aligner=FrameBudgetAligner())

    tokens = await _tokens(adapter)

    assert [t.text.strip() for t in tokens] == ["si"] * 8
    assert adapter.word_loop_recoveries_total == 0


async def test_valid_fast_speech_over_the_frame_budget_is_spread_unchanged():
    text = " ".join(f"palabra{i}" for i in range(30))
    adapter = OnnxCanarySplitASRAdapter(TextAsr(text), word_aligner=FrameBudgetAligner())

    tokens = await _tokens(adapter)

    assert " ".join(t.text.strip() for t in tokens) == text
    assert adapter.word_loop_recoveries_total == 0
    assert adapter.alignment_fallbacks_total == 1


async def test_a_cut_loop_that_still_fails_alignment_spreads_the_cut_words():
    cut = f"{INTRO} Güey, Güey,"
    aligner = FrameBudgetAligner(rejected=(cut,))
    adapter = OnnxCanarySplitASRAdapter(TextAsr(INTRO + " Güey," * 159), word_aligner=aligner)

    tokens = await _tokens(adapter, seconds=7.0)

    assert [t.text.strip() for t in tokens] == cut.split()
    assert (tokens[0].start, tokens[-1].end) == (0.0, 7.0)
    assert adapter.word_loop_recoveries_total == 1
    assert adapter.alignment_fallbacks_total == 1


async def test_a_loop_is_cut_when_the_int8_retry_also_loops():
    aligner = FrameBudgetAligner()
    retry = DecoderRetry(
        asr=TextAsr("hola " + "dinero, " * 95), speech_segmenter=FixedSpeechSegmenter([])
    )
    adapter = OnnxCanarySplitASRAdapter(
        TextAsr("hola " + "tiempo, " * 95), word_aligner=aligner, decoder_retry=retry
    )

    tokens = await _tokens(adapter)

    assert [t.text.strip() for t in tokens] == ["hola", "dinero,", "dinero,"]
    assert adapter.decoder_retries_total == {"alignment": 1}
    assert adapter.word_loop_recoveries_total == 1
