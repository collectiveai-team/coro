"""An in-memory Canary CTC model for ``NemoCanaryWordAligner``.

``FakeCanaryCtcModel`` exposes the surface NeMo's forced alignment reads from
the real auxiliary CTC model: ``transcribe`` returning hypotheses whose
``y_sequence`` holds one row of log probs per 80 ms frame, a SentencePiece-like
``tokenizer``, ``blank_id``, ``cfg``, ``encoder.subsampling_factor`` and
``device``. NeMo's own ``get_utt_obj`` and Viterbi then run on it unchanged.

Every word of ``words`` is one token. The model hears the i-th word on the
i-th loud frame and a blank on every other frame. Like NeMo's transcribe
dataset, it pads an input shorter than 1 s to 1 s on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch

RATE = 16000
FRAME_SAMPLES = 1280
UNK = "<unk>"
UNLIKELY = -1e4


@dataclass
class FakeWordTokenizer:
    """Tokenize text into whole words of ``vocab``; id 0 is the unknown token."""

    vocab: list[str]
    unk_id: int = 0

    @property
    def vocab_size(self) -> int:
        """Return the number of tokens without the blank."""
        return len(self.vocab)

    def text_to_tokens(self, text: str) -> list[str]:
        """Return the words of ``text``."""
        return text.split()

    def text_to_ids(self, text: str) -> list[int]:
        """Return the id of each word of ``text``."""
        return [self.vocab.index(word) for word in text.split()]

    def ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Return the word of each id."""
        return [self.vocab[i] for i in ids]

    def ids_to_text(self, ids: list[int]) -> str:
        """Join the words of ``ids``."""
        return " ".join(self.ids_to_tokens(ids))


@dataclass
class FakeCanaryCtcModel:
    """A CTC model that hears ``words`` in order on the loud frames of its input."""

    words: list[str]
    heard: list[np.ndarray] = field(default_factory=list)
    cfg: dict = field(default_factory=lambda: {"preprocessor": {"window_stride": 0.01}})
    encoder: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(subsampling_factor=8))
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def __post_init__(self) -> None:
        self.tokenizer = FakeWordTokenizer([UNK, *dict.fromkeys(self.words)])
        self.blank_id = self.tokenizer.vocab_size

    def transcribe(self, audio, *, return_hypotheses, batch_size, verbose):
        """Return one hypothesis of per-frame log probs for each waveform."""
        assert return_hypotheses
        return [self._hypothesis(samples) for samples in audio]

    def _hypothesis(self, samples: np.ndarray) -> SimpleNamespace:
        self.heard.append(samples)
        missing = RATE - len(samples)
        if missing > 0:
            samples = np.pad(samples, (missing // 2, missing - missing // 2))
        frames = len(samples) // FRAME_SAMPLES
        log_probs = torch.full((frames, self.blank_id + 1), UNLIKELY)
        log_probs[:, self.blank_id] = 0.0
        loud = (
            f
            for f in range(frames)
            if np.abs(samples[f * FRAME_SAMPLES : (f + 1) * FRAME_SAMPLES]).max() > 0
        )
        for frame, word in zip(loud, self.words, strict=False):
            log_probs[frame] = UNLIKELY
            log_probs[frame, self.tokenizer.vocab.index(word)] = 0.0
        return SimpleNamespace(y_sequence=log_probs, text="")
