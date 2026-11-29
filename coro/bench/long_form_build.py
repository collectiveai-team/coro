"""Audio assembly of the wideband long-form Workload Items.

Transcodes source rows into 16 kHz clips, plans their placement with
``bench.long_form_layout`` and writes one ``.wav`` and ``.ref.stm`` per item.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from coro.bench.long_form_layout import Placement, plan_readings, plan_sessions
from coro.bench.long_form_sources import LongFormSource
from coro.bench.models.long_form import LongFormItem, LongFormSegment, LongFormSet, SourceClip
from coro.bench.models.spanish import SpanishCorpus
from coro.bench.stm import hyp_segments_to_stm
from coro.bench.utils.audio_clips import (
    place_wav_clips,
    transcode_bytes_to_wav,
    wav_duration_seconds,
)

__all__ = ["build_set_items", "read_manifest_items", "write_reference_stm"]


def write_reference_stm(item_id: str, segments: Sequence[LongFormSegment], out_dir: Path) -> None:
    """Write the Reference STM of one item, one line per source clip."""
    stm_text = hyp_segments_to_stm(
        [
            {"start": seg.start_seconds, "end": seg.end_seconds, "text": seg.text, "speaker": "1"}
            for seg in segments
        ],
        item_id,
    )
    (out_dir / f"{item_id}.ref.stm").write_text(stm_text, encoding="utf-8")


def read_manifest_items(items: Sequence[Mapping[str, object]]) -> list[LongFormItem]:
    """Rebuild the items of a ``long-form.json`` manifest."""
    out: list[LongFormItem] = []
    for item in items:
        segments = item.get("segments")
        out.append(
            LongFormItem(
                item_id=str(item["item_id"]),
                audio_seconds=float(str(item["audio_seconds"])),
                segments=[
                    LongFormSegment(**seg)
                    for seg in (segments if isinstance(segments, list) else [])
                ],
            )
        )
    return out


class _ClipStore:
    """Transcoded source clips of one build, on disk, keyed by source id."""

    def __init__(self, parts_dir: Path) -> None:
        self._parts_dir = parts_dir
        self._paths: dict[str, Path] = {}
        self.texts: dict[str, str] = {}

    def add(self, clip: SourceClip) -> float:
        """Transcode one clip and return its duration in seconds."""
        path = self._parts_dir / f"{len(self._paths):05d}.wav"
        transcode_bytes_to_wav(clip.audio_bytes, path)
        self._paths[clip.item_id] = path
        self.texts[clip.item_id] = clip.text
        return wav_duration_seconds(path)

    def path(self, item_id: str) -> Path:
        return self._paths[item_id]


def _readings(
    long_form_set: LongFormSet,
    clips: Iterable[SourceClip],
    store: _ClipStore,
    count: int,
    seed: int,
) -> list[list[Placement]]:
    """Transcode clips in dataset order until they fill ``count`` items, then plan them.

    Only the first reading of each id is used.
    """
    durations: list[tuple[str, float]] = []
    plans: list[list[Placement]] = []
    needed = count * long_form_set.item_seconds
    for clip in clips:
        if clip.item_id in store.texts:
            continue
        durations.append((clip.item_id, store.add(clip)))
        if sum(duration for _, duration in durations) < needed:
            continue
        plans = plan_readings(
            durations, items=count, item_seconds=long_form_set.item_seconds, seed=seed
        )
        if len(plans) == count:
            break
    return plans


def _sessions(
    long_form_set: LongFormSet,
    corpus: SpanishCorpus,
    source: LongFormSource,
    store: _ClipStore,
    count: int,
    seed: int,
) -> tuple[list[list[Placement]], dict[str, float]]:
    """Plan the continuous runs, then transcode only the segments the plan uses."""
    segments = source.session_segments()
    plans = plan_sessions(segments, items=count, item_seconds=long_form_set.item_seconds, seed=seed)
    wanted = {placement.clip_id for plan in plans for placement in plan}
    for clip in source.clips(corpus, wanted=wanted):
        store.add(clip)
    missing = wanted - set(store.texts)
    if missing:
        raise RuntimeError(f"{len(missing)} planned segments are missing from {corpus.hf_dataset}")
    origins = {seg.audio_id: seg.start_seconds for seg in segments if seg.audio_id in wanted}
    return plans, origins


def _write_item(
    item_id: str,
    plan: Sequence[Placement],
    store: _ClipStore,
    origins: Mapping[str, float],
    out_dir: Path,
) -> LongFormItem:
    spans = place_wav_clips(
        [store.path(p.clip_id) for p in plan],
        [p.offset_seconds for p in plan],
        out_dir / f"{item_id}.wav",
    )
    segments = [
        LongFormSegment(
            source_item_id=placement.clip_id,
            start_seconds=round(start, 3),
            end_seconds=round(end, 3),
            text=store.texts[placement.clip_id],
            source_start_seconds=origins.get(placement.clip_id),
        )
        for placement, (start, end) in zip(plan, spans, strict=True)
    ]
    write_reference_stm(item_id, segments, out_dir)
    return LongFormItem(item_id=item_id, audio_seconds=round(spans[-1][1], 3), segments=segments)


def build_set_items(
    long_form_set: LongFormSet,
    corpus: SpanishCorpus,
    source: LongFormSource,
    count: int,
    seed: int,
    preset_key: str,
    out_dir: Path,
) -> list[LongFormItem]:
    """Build the wideband items of one long-form set into ``out_dir``.

    Item ids are ``<preset_key>-<NNN>``. Transcoded source clips live in a
    scratch directory under ``out_dir`` that is removed afterwards.
    """
    parts_dir = out_dir / ".parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    store = _ClipStore(parts_dir)
    try:
        if long_form_set.layout == "readings":
            plans = _readings(long_form_set, source.clips(corpus), store, count, seed)
            origins: dict[str, float] = {}
        else:
            plans, origins = _sessions(long_form_set, corpus, source, store, count, seed)
        return [
            _write_item(f"{preset_key}-{index:03d}", plan, store, origins, out_dir)
            for index, plan in enumerate(plans)
        ]
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)
