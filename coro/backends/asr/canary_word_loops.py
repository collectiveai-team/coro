"""Detect the word loops Canary decodes when it fails to reach EOS, and cut them.

A word loop is a phrase of 1 to ``MAX_LOOP_PHRASE_WORDS`` words that repeats
``MIN_LOOP_REPEATS`` times or more in a row. Canary decodes such loops until
its decode step cap (``Güey,`` 159 times in a 30 s window); the text then needs
more CTC frames than the window has, so it cannot be aligned. Such a text is
cut after ``KEPT_LOOP_REPEATS`` repetitions of its first loop, before word
times are assigned, and so is the text of every clip whose decode reached its
token cap (``canary_decode_cap``); any other loop that fits the frame budget
is kept. Evidence: issue 153 / 10 and 13.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, NamedTuple

from coro.backends.asr.ctc_viterbi import CtcFrameBudgetError
from coro.core.logger import get_logger

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from coro.backends.asr.canary_ctc_alignment import CanaryWordAligner
    from coro.core.models import TranscriptToken

logger = get_logger(__name__)

CANARY_WORD_LOOP_RECOVERY_REVISION: Final = "1"
"""Version of the loop cut rule; part of the ASR Fingerprint."""

MIN_LOOP_REPEATS: Final = 6
MAX_LOOP_PHRASE_WORDS: Final = 4
KEPT_LOOP_REPEATS: Final = 2
"""Repetitions a cut loop keeps: a speaker may say a word twice, and two stay
below ``MIN_LOOP_REPEATS``, so a cut text has no loop left."""

_WORD_CHARS = re.compile(r"\W+")


class Reading(NamedTuple):
    """A decoded text and its aligned words; ``tokens`` is None when alignment rejected it."""

    text: str
    tokens: list[TranscriptToken] | None
    over_frame_budget: bool = False
    """The rejection was a text that needs more CTC frames than the window has."""


def align_reading(aligner: CanaryWordAligner, audio: npt.NDArray[np.float32], text: str) -> Reading:
    """Align a decoded text to its window; a rejected alignment gives ``tokens=None``."""
    if not text:
        return Reading(text, [])
    try:
        return Reading(text, aligner.align(audio, text))
    except CtcFrameBudgetError as error:
        logger.info("CTC word alignment rejected a decoded window: %s", error)
        return Reading(text, None, over_frame_budget=True)
    except ValueError as error:
        logger.info("CTC word alignment rejected a decoded window: %s", error)
        return Reading(text, None)


def recover_word_loop(
    aligner: CanaryWordAligner, audio: npt.NDArray[np.float32], reading: Reading
) -> Reading | None:
    """Cut the word loop of a reading that exceeds the CTC frame budget and align it again.

    Returns:
        The cut text with its aligned words, or with ``tokens=None`` when it is
        still rejected; None when the reading is not an over-budget loop.

    """
    if not reading.over_frame_budget:
        return None
    cut = cut_at_word_loop(reading.text)
    if cut == " ".join(reading.text.split()):
        return None
    return align_reading(aligner, audio, cut)


def repeated_phrase(text: str) -> str | None:
    """Return a 1-4 word phrase that repeats ``MIN_LOOP_REPEATS`` times in a row, if any.

    Words are compared lowercased and without punctuation, so ``"92. 92. 92."``
    counts as a loop of ``92``.
    """
    words = [word for _, word in _normalized_words(text.split())]
    run = _first_loop(words)
    if run is None:
        return None
    start, size, _ = run
    return " ".join(words[start : start + size])


def cut_at_word_loop(text: str) -> str:
    """Return ``text`` up to its first word loop plus ``KEPT_LOOP_REPEATS`` repetitions.

    Everything after them is dropped, not only the loop: a decoder stuck in a
    loop drifts between variants (``Güey, Gü, Güey, Gü, Gü``) that no phrase
    rule matches, and on jej8qlzlAGw 476-506 s collapsing each loop on its own
    kept 36 such words. The words before the loop keep their punctuation. A
    text without a loop is returned unchanged.
    """
    words = text.split()
    indexed = _normalized_words(words)
    run = _first_loop([word for _, word in indexed])
    if run is None:
        return " ".join(words)
    start, size, _ = run
    last_kept = indexed[start + KEPT_LOOP_REPEATS * size - 1][0]
    return " ".join(words[: last_kept + 1])


def _normalized_words(words: list[str]) -> list[tuple[int, str]]:
    """Pair each word that has letters or digits with its index, lowercased and unpunctuated."""
    normalized = ((i, _WORD_CHARS.sub("", word.lower())) for i, word in enumerate(words))
    return [(i, word) for i, word in normalized if word]


def _first_loop(words: list[str]) -> tuple[int, int, int] | None:
    """Return the start, phrase size and repeat count of the first loop, shortest phrase first."""
    for size in range(1, MAX_LOOP_PHRASE_WORDS + 1):
        for start in range(len(words) - size * MIN_LOOP_REPEATS + 1):
            phrase = words[start : start + size]
            repeats = 1
            while words[start + repeats * size : start + (repeats + 1) * size] == phrase:
                repeats += 1
            if repeats >= MIN_LOOP_REPEATS:
                return start, size, repeats
    return None
