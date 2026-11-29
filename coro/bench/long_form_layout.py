"""Timeline planning of the long-form Spanish workload.

Pure functions: they decide where each source clip starts within a Workload
Item, and never touch audio. ``bench.long_form`` assembles the audio from the
plan.

- Read speech: clips in dataset order, separated by seeded gaps drawn from
  :data:`GAP_RANGE`.
- Continuous speech: runs of consecutive test segments of one VoxPopuli
  session, each segment at its original offset within the run. The public test
  split holds no session with about 600 s of consecutive segments, so runs are
  joined with seeded gaps until an item reaches its length.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

from coro.bench.models.long_form import SessionSegment

GAP_RANGE = (0.3, 1.0)
"""Bounds in seconds of a seeded gap between two clips or two runs."""

_FRAME_RATE = 16000

MAX_RUN_GAP = 10.0
"""Longest pause in seconds between two segments of one continuous run.

A longer stretch without a transcribed segment usually holds untranscribed
speech (another speaker, the chair), so the run ends there.
"""

__all__ = [
    "GAP_RANGE",
    "MAX_RUN_GAP",
    "Placement",
    "plan_readings",
    "plan_sessions",
    "session_runs",
]


@dataclass(frozen=True)
class Placement:
    """Where one source clip starts within a Workload Item."""

    clip_id: str
    offset_seconds: float


def _gap(rng: random.Random) -> float:
    """Draw a gap as a whole number of 16 kHz frames, so placement never rounds it."""
    low, high = (round(bound * _FRAME_RATE) for bound in GAP_RANGE)
    return rng.randint(low, high) / _FRAME_RATE


def plan_readings(
    clips: Sequence[tuple[str, float]],
    *,
    items: int,
    item_seconds: float,
    seed: int,
) -> list[list[Placement]]:
    """Join ``(clip_id, duration)`` clips in order into items of ``item_seconds``.

    An item closes once its audio reaches ``item_seconds``. A trailing item
    that does not reach it is dropped.
    """
    rng = random.Random(seed)  # noqa: S311 -- reproducible gaps, not security
    plans: list[list[Placement]] = []
    current: list[Placement] = []
    cursor = 0.0
    for clip_id, duration in clips:
        if len(plans) == items:
            break
        if current:
            cursor += _gap(rng)
        current.append(Placement(clip_id, cursor))
        cursor += duration
        if cursor >= item_seconds:
            plans.append(current)
            current = []
            cursor = 0.0
    return plans


def session_runs(
    segments: Sequence[SessionSegment],
    *,
    split: str = "test",
    max_gap: float = MAX_RUN_GAP,
) -> list[list[SessionSegment]]:
    """Group the ``split`` segments of each session into runs of consecutive segments.

    A run ends at a segment of another split, or at a pause longer than
    ``max_gap``. Runs are returned in session order, then in time order.
    """
    runs: list[list[SessionSegment]] = []
    ordered = sorted(segments, key=lambda s: (s.session_id, s.start_seconds))
    for _session, session_segments in groupby(ordered, key=lambda s: s.session_id):
        current: list[SessionSegment] = []
        for segment in session_segments:
            breaks = segment.split != split or (
                current and segment.start_seconds - current[-1].end_seconds > max_gap
            )
            if breaks and current:
                runs.append(current)
                current = []
            if segment.split == split:
                current.append(segment)
        if current:
            runs.append(current)
    return runs


def _run_seconds(run: Sequence[SessionSegment]) -> float:
    return run[-1].end_seconds - run[0].start_seconds


def plan_sessions(
    segments: Sequence[SessionSegment],
    *,
    items: int,
    item_seconds: float,
    seed: int,
) -> list[list[Placement]]:
    """Place the longest continuous runs at their original offsets, into items.

    Runs are taken longest first (ties by session and start time). Within a
    run, every segment keeps its offset from the start of the run; between
    runs a seeded gap is inserted. An item closes once it reaches
    ``item_seconds``; a trailing item that does not reach it is dropped.
    """
    rng = random.Random(seed)  # noqa: S311 -- reproducible gaps, not security
    runs = sorted(
        session_runs(segments),
        key=lambda run: (-_run_seconds(run), run[0].session_id, run[0].start_seconds),
    )
    plans: list[list[Placement]] = []
    current: list[Placement] = []
    cursor = 0.0
    for run in runs:
        if len(plans) == items:
            break
        if current:
            cursor += _gap(rng)
        origin = run[0].start_seconds
        current.extend(Placement(seg.audio_id, cursor + seg.start_seconds - origin) for seg in run)
        cursor += _run_seconds(run)
        if cursor >= item_seconds:
            plans.append(current)
            current = []
            cursor = 0.0
    return plans
