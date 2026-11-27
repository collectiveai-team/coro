"""Canary word alignment behavior with in-memory and real models."""

from __future__ import annotations

import wave
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from support.fake_canary_ctc import FRAME_SAMPLES, RATE, FakeCanaryCtcModel

from coro.backends.asr.canary_ctc_alignment import NemoCanaryWordAligner
from coro.backends.asr.ctc_viterbi import check_ctc_frame_budget, ctc_frames_needed
from coro.backends.asr.factory import build_asr_adapter
from coro.backends.asr.onnx_canary_split_adapter import OnnxCanarySplitASRAdapter
from coro.bench.data import WARMUP_AUDIO_PATH
from coro.core.models import TranscriptToken
from coro.settings import ServerSettings


class _SpanishDecoder:
    """Return a Spanish transcript without timing information."""

    def __init__(self):
        self.language_token_ids = {"es": 1}

    def recognize_batch(self, waveforms, waveforms_len, /, **kwargs):
        yield SimpleNamespace(text="Hola, mundo.")


class _SpanishAligner:
    """Return nonuniform timestamps for the Spanish transcript."""

    def align(self, audio, text):
        assert audio == pytest.approx(np.full(16000, 0.5))
        assert text == "Hola, mundo."
        return [TranscriptToken(0.16, 0.24, " Hola,"), TranscriptToken(0.64, 0.80, " mundo.")]


class _FailingAligner:
    """Return no valid alignment for the decoded text."""

    def align(self, audio, text):
        raise ValueError("No valid word alignment")


async def test_aligns_canarys_text_using_the_decoded_audio():
    adapter = OnnxCanarySplitASRAdapter(_SpanishDecoder(), word_aligner=_SpanishAligner())

    tokens = await adapter.transcribe_pcm(b"\x00\x40" * 16000, language="es")

    assert tokens == [
        TranscriptToken(0.16, 0.24, " Hola,"),
        TranscriptToken(0.64, 0.80, " mundo."),
    ]


async def test_alignment_failure_spreads_the_decoded_words_across_the_window():
    adapter = OnnxCanarySplitASRAdapter(_SpanishDecoder(), word_aligner=_FailingAligner())

    tokens = await adapter.transcribe_pcm(b"\x00\x40" * 16000, language="es")

    assert [(t.start, t.end, t.text) for t in tokens] == [
        (0.0, 0.5, " Hola,"),
        (0.5, 1.0, " mundo."),
    ]


@pytest.mark.parametrize(
    ("labels", "frames"),
    [([1, 2, 3], 3), ([1, 1, 2], 4), ([5, 5, 5], 5), ([1, 2, 1], 3), ([], 0)],
)
def test_a_ctc_target_needs_a_frame_per_token_and_per_consecutive_repeat(labels, frames):
    assert ctc_frames_needed(labels) == frames


def test_a_ctc_target_fits_when_it_needs_exactly_the_frames_there_are():
    assert check_ctc_frame_budget([1, 1, 2], 4) is None


def test_a_ctc_target_that_needs_one_more_frame_is_rejected():
    with pytest.raises(ValueError, match="needs 4 frames for 3 target tokens, but the audio has 3"):
        check_ctc_frame_budget([1, 1, 2], 3)


def _loud_frames(frames: list[int]) -> np.ndarray:
    """Return one second of silence, loud on the given 80 ms CTC frames."""
    audio = np.zeros(RATE, dtype=np.float32)
    for frame in frames:
        audio[frame * FRAME_SAMPLES : (frame + 1) * FRAME_SAMPLES] = 0.5
    return audio


def test_canary_ctc_aligns_a_repeating_text_that_fills_every_frame():
    """Six repeats of "la" and "sí" need all 12 frames of one second."""
    text = "la la la la la la sí"
    audio = _loud_frames([0, 2, 4, 6, 8, 10, 11])

    words = NemoCanaryWordAligner(FakeCanaryCtcModel(text.split())).align(audio, text)

    assert [(w.start, w.end, w.text) for w in words] == [
        (0.0, 0.08, " la"),
        (0.16, 0.24, " la"),
        (0.32, 0.4, " la"),
        (0.48, 0.56, " la"),
        (0.64, 0.72, " la"),
        (0.8, 0.88, " la"),
        (0.88, 0.96, " sí"),
    ]


def test_canary_ctc_rejects_a_repeating_text_that_needs_more_frames_than_the_audio():
    """Seven repeats of "la" need 13 frames; NeMo's own check counts only 7 tokens."""
    text = "la la la la la la la"
    audio = _loud_frames([0, 2, 4, 6, 8, 10, 11])

    with pytest.raises(
        ValueError, match="needs 13 frames for 7 target tokens, but the audio has 12"
    ):
        NemoCanaryWordAligner(FakeCanaryCtcModel(text.split())).align(audio, text)


@pytest.fixture(scope="module", params=["canary-nemo", "omnilingual-ctc-int8"])
def aligned_canary(request):
    """Load the split decoder with each real alignment model."""
    return build_asr_adapter(
        ServerSettings(
            asr_device="cpu",
            asr_alignment_model=request.param,
            _env_file=None,
        )
    )


@pytest.fixture
def padded_speech():
    """Append two seconds of silence to the warmup speech."""
    with wave.open(str(WARMUP_AUDIO_PATH)) as wav:
        pcm = wav.readframes(wav.getnframes())
        rate = wav.getframerate()
    return pcm + b"\x00\x00" * rate * 2, len(pcm) / (2 * rate) + 2.0


@pytest.mark.real_model
async def test_canary_ctc_aligns_words_before_trailing_silence(aligned_canary, padded_speech):
    """Align a real speech clip without including its trailing silence."""
    pcm, duration = padded_speech

    words = await aligned_canary.transcribe_pcm(pcm, language="en")

    assert " your country" in "".join(word.text for word in words).lower()
    assert words[-1].end < duration - 1.0
    assert all(0 <= word.start < word.end for word in words)
    assert all(left.end <= right.start for left, right in pairwise(words))
