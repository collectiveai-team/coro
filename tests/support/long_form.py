"""In-memory adapter of the long-form workload source port."""

from __future__ import annotations

from collections.abc import Collection, Iterator

from coro.bench.models.long_form import SessionSegment, SourceClip
from coro.bench.models.spanish import SpanishCorpus
from support.factories import make_wav

_RATE = 16000


def clip(item_id: str, seconds: float) -> SourceClip:
    """A transcribed source row whose audio is ``seconds`` of 16 kHz silence."""
    return SourceClip(
        item_id=item_id,
        text=f"texto de {item_id}",
        audio_bytes=make_wav(frames=round(seconds * _RATE)),
    )


def segment(
    session_id: str, index: int, start: float, end: float, split: str = "test"
) -> SessionSegment:
    """One VoxPopuli-shaped segment of ``session_id``."""
    return SessionSegment(
        audio_id=f"{session_id}-{index}",
        session_id=session_id,
        split=split,
        start_seconds=start,
        end_seconds=end,
    )


class InMemoryLongFormSource:
    """Serves canned rows per corpus key and canned session segments."""

    def __init__(
        self,
        clips: dict[str, list[SourceClip]],
        segments: list[SessionSegment] | None = None,
    ) -> None:
        self._clips = clips
        self._segments = segments or []

    def clips(
        self, corpus: SpanishCorpus, *, wanted: Collection[str] | None = None
    ) -> Iterator[SourceClip]:
        for row in self._clips.get(corpus.key, []):
            if wanted is None or row.item_id in wanted:
                yield row

    def session_segments(self) -> list[SessionSegment]:
        return list(self._segments)


def voxpopuli_source() -> InMemoryLongFormSource:
    """Two sessions whose test runs fill two 600 s items.

    Session ``s1`` holds a 640 s run of three segments, then a train segment
    that ends it, then a 300 s run. Session ``s2`` holds a 330 s run whose
    last segment follows a 15 s pause, so it forms its own run.
    """
    segments = [
        segment("s1", 0, 100.0, 300.0),
        segment("s1", 1, 302.5, 500.0),
        segment("s1", 2, 503.0, 740.0),
        segment("s1", 3, 741.0, 760.0, split="train"),
        segment("s1", 4, 762.0, 912.0),
        segment("s1", 5, 913.25, 1062.0),
        segment("s2", 0, 10.0, 200.0),
        segment("s2", 1, 201.0, 340.0),
        segment("s2", 2, 355.0, 375.0),
    ]
    rows = [
        clip(seg.audio_id, seg.end_seconds - seg.start_seconds)
        for seg in segments
        if seg.split == "test"
    ]
    return InMemoryLongFormSource({"voxpopuli": rows}, segments)


def fleurs_source(count: int = 14, seconds: float = 100.0) -> InMemoryLongFormSource:
    """FLEURS rows of ``seconds`` each, the first id read twice."""
    rows = [clip(f"f{index}", seconds) for index in range(count)]
    return InMemoryLongFormSource({"fleurs": [rows[0], *rows]})
