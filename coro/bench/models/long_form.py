"""Long-form Spanish workload models.

Declarative descriptions of the two long-form sets (read speech from FLEURS,
continuous speech from VoxPopuli), the source rows they are built from, and
the manifest written beside a materialised set. Behaviour that consumes these
models lives in ``bench.long_form`` and ``bench.long_form_layout``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from coro.bench.models.spanish import CorpusManifest


@dataclass(frozen=True)
class LongFormSet:
    """One long-form set: its source corpus and how its Workload Items are sized."""

    key: str
    corpus: str
    """Key of the source corpus in ``bench.spanish.SPANISH_CORPORA``."""
    layout: str
    """``"readings"`` (clips joined with seeded gaps) or ``"sessions"``
    (segments of one session placed at their original offsets)."""
    items: int
    item_seconds: float
    description: str


@dataclass(frozen=True)
class SourceClip:
    """One source row: its corpus id, transcript and encoded audio."""

    item_id: str
    text: str
    audio_bytes: bytes


@dataclass(frozen=True)
class SessionSegment:
    """One VoxPopuli ASR segment of a plenary session, from the upstream metadata.

    ``start_seconds`` and ``end_seconds`` are offsets in the original session
    recording. Segments of every split are listed, so a run of test segments
    can stop where a segment of another split sits between two of them.
    """

    audio_id: str
    session_id: str
    split: str
    start_seconds: float
    end_seconds: float


@dataclass
class LongFormSegment:
    """One source clip within a materialised Workload Item."""

    source_item_id: str
    start_seconds: float
    end_seconds: float
    text: str
    source_start_seconds: float | None = None
    """Offset of the clip in its original session (continuous speech only)."""


@dataclass
class LongFormItem:
    """One materialised long-form Workload Item."""

    item_id: str
    audio_seconds: float
    segments: list[LongFormSegment] = field(default_factory=list)


@dataclass
class LongFormManifest:
    """The manifest written beside a materialised long-form set."""

    preset: str
    variant: str
    layout: str
    description: str
    seed: int
    items_requested: int
    item_seconds: float
    source_corpus: CorpusManifest
    items: list[LongFormItem] = field(default_factory=list)
