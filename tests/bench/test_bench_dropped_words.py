"""Tests for the dropped-words metric on hand-built alignments."""

from __future__ import annotations

from pathlib import Path

from coro.bench.dropped_words import (
    EPS,
    count_dropped_words,
    dropped_words_for_stm,
    dropped_words_for_text,
)
from coro.bench.models.quality import DroppedWordsStats
from coro.bench.quality import combine_items, score_item


def _write_stm_pair(tmp_path: Path, name: str, ref: str, hyp: str) -> tuple[Path, Path]:
    ref_stm = tmp_path / f"{name}.ref.stm"
    hyp_stm = tmp_path / f"{name}.hyp.stm"
    ref_stm.write_text(ref + "\n", encoding="utf-8")
    hyp_stm.write_text(hyp + "\n", encoding="utf-8")
    return ref_stm, hyp_stm


def _deleted(count: int) -> list[tuple[str, str]]:
    return [(f"w{index}", EPS) for index in range(count)]


def _matched(*words: str) -> list[tuple[str, str]]:
    return [(word, word) for word in words]


class TestCountDroppedWords:
    def test_a_run_of_exactly_eight_counts(self):
        alignment = [*_matched("a"), *_deleted(8), *_matched("b")]

        assert count_dropped_words(alignment) == DroppedWordsStats(dropped_words=8, dropped_runs=1)

    def test_a_run_of_seven_does_not_count(self):
        alignment = [*_matched("a"), *_deleted(7), *_matched("b")]

        assert count_dropped_words(alignment) == DroppedWordsStats(dropped_words=0, dropped_runs=0)

    def test_a_run_at_the_end_of_the_reference_counts(self):
        alignment = [*_matched("a", "b"), *_deleted(9)]

        assert count_dropped_words(alignment) == DroppedWordsStats(dropped_words=9, dropped_runs=1)

    def test_an_insertion_splits_a_run(self):
        alignment = [*_deleted(5), (EPS, "extra"), *_deleted(5)]

        assert count_dropped_words(alignment) == DroppedWordsStats(dropped_words=0, dropped_runs=0)

    def test_runs_add_up(self):
        alignment = [*_deleted(8), ("x", "y"), *_deleted(10)]

        assert count_dropped_words(alignment) == DroppedWordsStats(dropped_words=18, dropped_runs=2)


def test_text_alignment_runs_on_the_normalized_lane():
    reference = "Uno, dos. Tres cuatro cinco seis siete ocho nueve diez ONCE"
    hypothesis = "uno dos once"

    assert dropped_words_for_text(reference, hypothesis) == DroppedWordsStats(
        dropped_words=8, dropped_runs=1
    )


def test_stm_lines_are_joined_in_time_order(tmp_path: Path):
    ref = tmp_path / "ref.stm"
    hyp = tmp_path / "hyp.stm"
    ref.write_text(
        "item 1 1 5.000 9.000 i j k l m n o p\nitem 1 1 0.000 4.000 a b c\n", encoding="utf-8"
    )
    hyp.write_text("item 1 A 0.000 9.000 a b c\n", encoding="utf-8")

    assert dropped_words_for_stm(ref, hyp) == DroppedWordsStats(dropped_words=8, dropped_runs=1)


class TestQualityBenchmark:
    def test_score_item_counts_a_dropped_stretch_on_the_normalized_lane(self, tmp_path: Path):
        ref_stm, hyp_stm = _write_stm_pair(
            tmp_path,
            "drop",
            "drop 1 A 0.00 9.00 Uno dos tres cuatro cinco seis siete ocho nueve diez.",
            "drop 1 A 0.00 9.00 uno diez",
        )

        result = score_item(ref_stm, hyp_stm)

        assert result.metrics is not None
        assert result.metrics.normalized is not None
        assert (
            result.metrics.normalized.dropped_words,
            result.metrics.normalized.dropped_runs,
        ) == (
            8,
            1,
        )

    def test_combine_items_sums_dropped_words_over_items(self, tmp_path: Path):
        text = "uno dos tres cuatro cinco seis siete ocho nueve diez"
        results = []
        for name in ("a", "b"):
            ref_stm, hyp_stm = _write_stm_pair(
                tmp_path, name, f"{name} 1 A 0.00 9.00 {text}", f"{name} 1 A 0.00 9.00 uno"
            )
            result = score_item(ref_stm, hyp_stm)
            result.session_id = name
            results.append(result)

        summary = combine_items(results)

        assert summary.combined is not None
        assert summary.combined.normalized is not None
        assert summary.combined.normalized.dropped_words == 18
        assert summary.combined.normalized.dropped_runs == 2
        assert [row.dropped_words for row in summary.per_item] == [9, 9]
