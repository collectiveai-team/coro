"""Short windows reach NeMo's CTC aligner padded only after the original audio.

NeMo is replaced by an in-memory forced aligner that keeps the two behaviours
this adapter depends on: inputs shorter than 1 s are padded to 1 s on both
sides, and word times are measured from the first sample of the padded input.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from coro.backends.asr.canary_ctc_alignment import NemoCanaryWordAligner
from coro.core.models import TranscriptToken

RATE = 16000
FRAME = 0.08
LOUD = 0.5


@dataclass
class _Hypothesis:
    score: float
    y_sequence: list
    text: str
    timestamp: dict | None = None


class _ForcedAligner:
    """Place each word on the next loud 80 ms frame of NeMo's padded input."""

    def __init__(self):
        self.inputs: list[np.ndarray] = []

    def __call__(self, *, audio, main_model_predictions, **kwargs):
        (samples,) = audio
        self.inputs.append(samples)
        missing = RATE - len(samples)
        if missing > 0:
            samples = np.pad(samples, (missing // 2, missing - missing // 2))
        frames = len(samples) // int(RATE * FRAME)
        loud = [
            f
            for f in range(frames)
            if np.abs(samples[int(f * RATE * FRAME) : int((f + 1) * RATE * FRAME)]).max() > 0
        ]
        hypothesis = main_model_predictions[0]
        hypothesis.timestamp = {
            "word": [
                {"word": word, "start": round(f * FRAME, 2), "end": round((f + 1) * FRAME, 2)}
                for word, f in zip(hypothesis.text.split(), loud, strict=False)
            ]
        }


@pytest.fixture
def forced_aligner(monkeypatch):
    """Install stand-in NeMo modules and return the recording aligner."""
    aligner = _ForcedAligner()
    utils = ModuleType("nemo.collections.asr.parts.utils")
    rnnt = SimpleNamespace(Hypothesis=_Hypothesis)
    timestamps = SimpleNamespace(get_forced_aligned_timestamps_with_external_model=aligner)
    for name, module in {
        "nemo": ModuleType("nemo"),
        "nemo.collections": ModuleType("nemo.collections"),
        "nemo.collections.asr": ModuleType("nemo.collections.asr"),
        "nemo.collections.asr.parts": ModuleType("nemo.collections.asr.parts"),
        "nemo.collections.asr.parts.utils": utils,
        "nemo.collections.asr.parts.utils.rnnt_utils": rnnt,
        "nemo.collections.asr.parts.utils.timestamp_utils": timestamps,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return aligner


def _speech(seconds: float, loud_from: float, loud_until: float) -> np.ndarray:
    audio = np.zeros(round(seconds * RATE), dtype=np.float32)
    audio[round(loud_from * RATE) : round(loud_until * RATE)] = LOUD
    return audio


def test_short_window_times_stay_in_original_coordinates(forced_aligner):
    audio = _speech(0.62, 0.32, 0.56)

    words = NemoCanaryWordAligner(model=object()).align(audio, "a la vez")

    assert words == [
        TranscriptToken(0.32, 0.40, " a"),
        TranscriptToken(0.40, 0.48, " la"),
        TranscriptToken(0.48, 0.56, " vez"),
    ]
    (sent,) = forced_aligner.inputs
    assert len(sent) == RATE
    np.testing.assert_array_equal(sent[: len(audio)], audio)
    np.testing.assert_array_equal(sent[len(audio) :], np.zeros(RATE - len(audio)))


def test_window_of_at_least_one_second_is_sent_unchanged(forced_aligner):
    audio = _speech(1.2, 0.16, 0.24)

    words = NemoCanaryWordAligner(model=object()).align(audio, "Sí.")

    assert words == [TranscriptToken(0.16, 0.24, " Sí.")]
    (sent,) = forced_aligner.inputs
    assert sent is audio
