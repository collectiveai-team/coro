"""Short windows reach NeMo's CTC aligner padded only after the original audio.

The CTC model is in memory and, like NeMo's transcribe dataset, pads inputs
shorter than 1 s to 1 s on both sides; NeMo's forced alignment runs unchanged
and measures word times from the first sample of the padded input.
"""

from __future__ import annotations

import numpy as np
from support.fake_canary_ctc import RATE, FakeCanaryCtcModel

from coro.backends.asr.canary_ctc_alignment import NemoCanaryWordAligner
from coro.core.models import TranscriptToken

LOUD = 0.5


def _speech(seconds: float, loud_from: float, loud_until: float) -> np.ndarray:
    audio = np.zeros(round(seconds * RATE), dtype=np.float32)
    audio[round(loud_from * RATE) : round(loud_until * RATE)] = LOUD
    return audio


def test_short_window_times_stay_in_original_coordinates():
    audio = _speech(0.62, 0.32, 0.56)
    model = FakeCanaryCtcModel(["a", "la", "vez"])

    words = NemoCanaryWordAligner(model).align(audio, "a la vez")

    assert words == [
        TranscriptToken(0.32, 0.40, " a"),
        TranscriptToken(0.40, 0.48, " la"),
        TranscriptToken(0.48, 0.56, " vez"),
    ]
    (sent,) = model.heard
    assert len(sent) == RATE
    np.testing.assert_array_equal(sent[: len(audio)], audio)
    np.testing.assert_array_equal(sent[len(audio) :], np.zeros(RATE - len(audio)))


def test_window_of_at_least_one_second_is_sent_unchanged():
    audio = _speech(1.2, 0.16, 0.24)
    model = FakeCanaryCtcModel(["Sí."])

    words = NemoCanaryWordAligner(model).align(audio, "Sí.")

    assert words == [TranscriptToken(0.16, 0.24, " Sí.")]
    (sent,) = model.heard
    assert sent is audio
