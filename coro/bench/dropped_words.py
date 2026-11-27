"""Dropped-words metric: reference words lost in long deletion runs.

A model that skips a stretch of speech leaves a run of consecutive deletions
in the word alignment. Scattered deletions are ordinary recognition errors; a
run of ``MIN_DROPPED_RUN`` or more reference words with no hypothesis word
between them is counted as dropped speech.

The alignment is a ``kaldialign`` Levenshtein alignment of the whole Reference
STM text against the whole Hypothesis STM text, both in time order and both
passed through the Normalized Metric Lane (Basic Text Normalizer, ADR 0011).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import kaldialign

from coro.bench.models.quality import DroppedWordsStats, NormalizedMetrics
from coro.bench.quality_stm import normalize_transcript_text

MIN_DROPPED_RUN = 8
"""Shortest run of consecutive deletions counted as dropped speech."""

EPS = "*"
"""Gap symbol of the alignment; never a word after normalization."""

__all__ = [
    "EPS",
    "MIN_DROPPED_RUN",
    "combine_dropped_words",
    "count_dropped_words",
    "dropped_words_for_stm",
    "dropped_words_for_text",
]


def count_dropped_words(
    alignment: Sequence[tuple[str, str]],
    *,
    min_run: int = MIN_DROPPED_RUN,
) -> DroppedWordsStats:
    """Count reference words in deletion runs of at least ``min_run`` words.

    An insertion (``(EPS, word)``) ends a run, the same as a match or a
    substitution, because the model produced output at that point.

    Args:
        alignment: ``(reference_word, hypothesis_word)`` pairs, with
            :data:`EPS` marking the missing side.
        min_run: Shortest deletion run that counts.

    Returns:
        The dropped words and the runs they form.

    """
    runs = _deletion_runs(alignment)
    counted = [run for run in runs if run >= min_run]
    return DroppedWordsStats(dropped_words=sum(counted), dropped_runs=len(counted))


def _deletion_runs(alignment: Sequence[tuple[str, str]]) -> list[int]:
    """Return the length of every maximal run of consecutive deletions."""
    runs: list[int] = []
    run = 0
    for ref_word, hyp_word in alignment:
        if ref_word != EPS and hyp_word == EPS:
            run += 1
            continue
        if run:
            runs.append(run)
        run = 0
    if run:
        runs.append(run)
    return runs


def _words(text: str) -> list[str]:
    return normalize_transcript_text(text).split()


def dropped_words_for_text(reference: str, hypothesis: str) -> DroppedWordsStats:
    """Align two transcripts on the Normalized Metric Lane and count dropped words."""
    alignment = kaldialign.align(_words(reference), _words(hypothesis), EPS)
    return count_dropped_words(alignment)


def _stm_text(path: Path) -> str:
    """Join the transcript fields of an STM file in start-time order."""
    timed: list[tuple[float, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=5)
        if len(parts) < 6 or parts[0].startswith(";;"):
            continue
        timed.append((float(parts[3]), parts[5]))
    return " ".join(text for _, text in sorted(timed, key=lambda item: item[0]))


def dropped_words_for_stm(ref_stm_path: Path, hyp_stm_path: Path) -> DroppedWordsStats:
    """Count dropped words of one Workload Item from its Reference and Hypothesis STM.

    Speaker labels are ignored: the text of every line is joined in start-time
    order, so a dropped stretch counts whichever speaker the hypothesis gave it.
    """
    return dropped_words_for_text(_stm_text(ref_stm_path), _stm_text(hyp_stm_path))


def combine_dropped_words(
    blocks: Sequence[NormalizedMetrics | None],
) -> DroppedWordsStats | None:
    """Sum dropped-words counts over Workload Items.

    Items without a Normalized Metric Lane, or scored before the metric
    existed, are skipped. Returns ``None`` when no item carries the counts.
    """
    counted = [
        block
        for block in blocks
        if block is not None and block.dropped_words is not None and block.dropped_runs is not None
    ]
    if not counted:
        return None
    return DroppedWordsStats(
        dropped_words=sum(block.dropped_words or 0 for block in counted),
        dropped_runs=sum(block.dropped_runs or 0 for block in counted),
    )
