"""Quality Benchmark scoring models.

Models for the MeetEval Metric Set, per-item score results, and the
workload-level quality summary. Scoring logic that builds them lives in
``bench.quality``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from coro.bench.quality_meeteval import DiaErrorRate, ErrorRate


@dataclass
class WerStats:
    """Word-error-rate breakdown for one metric."""

    wer: float
    errors: int
    length: int
    insertions: int
    deletions: int
    substitutions: int


@dataclass
class DerStats:
    """Diarization-error-rate breakdown."""

    der: float
    false_alarm: float
    missed_detection: float
    speaker_error: float
    total_speech: float


@dataclass
class WderStats:
    """Word Diarization Error Rate breakdown (Shafey, Soltau & Shafran 2019).

    ``WDER = (S_IS + C_IS) / (S + C)`` — speaker errors over the ASR words that
    actually exist in both transcripts. Insertions and deletions are excluded
    from the denominator, so the metric is not diluted by the ASR error floor
    and is blind to segmentation.

    Counts are additive across sessions, so a workload-level value is obtained
    by summing them rather than by averaging rates.
    """

    wder: float | None
    wder_claimed: float | None
    abstention_rate: float | None
    scored: int
    speaker_errors: int
    claimed: int
    claimed_speaker_errors: int
    abstentions: int
    correct: int
    substitutions: int


@dataclass
class DiarizationSanity:
    """Degenerate-diarization check for one item."""

    ref_speakers: int
    hyp_speakers: int
    degenerate: bool


@dataclass
class DroppedWordsStats:
    """Reference words lost in long deletion runs (see ``bench.dropped_words``).

    Counts are additive across Workload Items.
    """

    dropped_words: int
    dropped_runs: int


@dataclass
class NormalizedMetrics:
    """Normalized Metric Lane WER metrics.

    Scored after applying the Basic Text Normalizer identically to the
    Reference STM and the Hypothesis STM. Comparable to published WER.
    ``dropped_words`` and ``dropped_runs`` count the reference words in
    deletion runs of at least eight words, and those runs.
    """

    cpwer: WerStats | None = None
    orcwer: WerStats | None = None
    dicpwer: WerStats | None = None
    wder: WderStats | None = None
    dropped_words: int | None = None
    dropped_runs: int | None = None


@dataclass
class ScoreMetrics:
    """Per-item metric block produced by :func:`score_item`.

    The bare ``cpwer``/``orcwer``/``dicpwer`` fields are the Raw Metric Lane;
    ``normalized`` carries the Normalized Metric Lane. ``der`` is
    lane-independent.
    """

    cpwer: WerStats | None = None
    orcwer: WerStats | None = None
    dicpwer: WerStats | None = None
    wder: WderStats | None = None
    normalized: NormalizedMetrics | None = None
    der: DerStats | None = None


@dataclass
class ScoreError:
    """Captured exception info when scoring an item fails."""

    type: str
    message: str


@dataclass
class ScoreResult:
    """Result of scoring one hypothesis against its reference."""

    session_id: str = ""
    audio_seconds: float = 0.0
    metrics: ScoreMetrics | None = None
    diarization_only: bool = False
    diarization: DiarizationSanity | None = None
    error: ScoreError | None = None
    # Raw meeteval result objects, retained for cross-item combination: WER
    # results keyed by metric, and the DER result. Not JSON-serialisable and
    # never written to artifacts.
    raw: dict[str, ErrorRate] = field(default_factory=dict, repr=False)
    raw_der: DiaErrorRate | None = field(default=None, repr=False)


@dataclass
class CombinedMetrics:
    """Workload-level combined metrics across all succeeded items.

    Carries both metric lanes: the bare fields are the Raw Metric Lane and
    ``normalized`` is the Normalized Metric Lane.
    """

    cpwer: WerStats | None = None
    orcwer: WerStats | None = None
    dicpwer: WerStats | None = None
    wder: WderStats | None = None
    normalized: NormalizedMetrics | None = None
    der: DerStats | None = None


@dataclass
class PerItemEntry:
    """Flattened per-item summary row (WER values, not full breakdowns).

    ``cpwer``/``orcwer``/``dicpwer`` are the Raw Metric Lane; the
    ``normalized_*`` fields are the Normalized Metric Lane.
    """

    session_id: str = ""
    audio_seconds: float | None = None
    diarization_only: bool | None = None
    diarization: DiarizationSanity | None = None
    cpwer: float | None = None
    orcwer: float | None = None
    dicpwer: float | None = None
    der: float | None = None
    wder: float | None = None
    wder_claimed: float | None = None
    abstention_rate: float | None = None
    normalized_cpwer: float | None = None
    normalized_orcwer: float | None = None
    normalized_dicpwer: float | None = None
    normalized_wder: float | None = None
    dropped_words: int | None = None
    dropped_runs: int | None = None


@dataclass
class QualitySummary:
    """Workload-level quality summary written to ``quality/summary.json``."""

    workload_set: list[str] = field(default_factory=list)
    n_succeeded: int = 0
    n_failed: int = 0
    n_degenerate_diarization: int = 0
    combined: CombinedMetrics | None = None
    per_item: list[PerItemEntry] = field(default_factory=list)
    n_skipped: int = 0
