"""Source rows of the long-form Spanish workload: the port and its Hugging Face adapter.

:class:`LongFormSource` is what ``bench.long_form`` reads its rows through.
:class:`HfLongFormSource` reads FLEURS and VoxPopuli rows from the Hugging
Face Parquet export, the same way ``bench.spanish`` does, and the VoxPopuli
ASR metadata that carries the session id and the original offsets of every
segment. The Hugging Face rows
carry neither, so the offsets come from the upstream metadata file
(:data:`VOXPOPULI_METADATA_URL`, about 12 MB, no audio).
"""

from __future__ import annotations

import csv
import gzip
import io
from collections.abc import Collection, Iterator
from typing import Protocol

from coro.bench.models.long_form import SessionSegment, SourceClip
from coro.bench.models.spanish import SpanishCorpus
from coro.bench.utils.hf_parquet import http_get, iter_parquet_rows, resolve_shard_urls

VOXPOPULI_METADATA_URL = "https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_es.tsv.gz"
"""Upstream VoxPopuli Spanish ASR metadata, as read by its ``get_asr_data.py``."""

_ROW_LIMIT = 100_000
"""Upper bound on the rows read from one split; larger than any split used here."""

_METADATA_TIMEOUT = 120

__all__ = [
    "VOXPOPULI_METADATA_URL",
    "HfLongFormSource",
    "LongFormSource",
    "parse_session_segments",
]


class LongFormSource(Protocol):
    """Port to the rows a long-form set is built from."""

    def clips(
        self, corpus: SpanishCorpus, *, wanted: Collection[str] | None = None
    ) -> Iterator[SourceClip]:
        """Yield transcribed rows of ``corpus`` in dataset order, one per id.

        With ``wanted``, only rows whose id is in it.
        """
        ...

    def session_segments(self) -> list[SessionSegment]:
        """Return every VoxPopuli Spanish ASR segment with its session and offsets."""
        ...


class HfLongFormSource:
    """Adapter reading the Hugging Face Parquet export and the VoxPopuli metadata."""

    def __init__(self, metadata_url: str = VOXPOPULI_METADATA_URL) -> None:
        self._metadata_url = metadata_url

    def clips(
        self, corpus: SpanishCorpus, *, wanted: Collection[str] | None = None
    ) -> Iterator[SourceClip]:
        """Yield transcribed rows of ``corpus``; see :func:`iter_source_clips`."""
        return iter_source_clips(corpus, wanted=wanted)

    def session_segments(self) -> list[SessionSegment]:
        """Download and parse the VoxPopuli ASR metadata."""
        return parse_session_segments(http_get(self._metadata_url, timeout=_METADATA_TIMEOUT))


def iter_source_clips(
    corpus: SpanishCorpus,
    *,
    wanted: Collection[str] | None = None,
) -> Iterator[SourceClip]:
    """Yield the transcribed rows of ``corpus`` in dataset order, one per id.

    Rows without text or audio are skipped, and so is every repeat of an id
    already yielded (FLEURS holds several readings of one sentence). With
    ``wanted``, only those ids are yielded, and reading stops once all of them
    were found.
    """
    urls = resolve_shard_urls(corpus.hf_dataset, corpus.hf_config, corpus.hf_split)
    columns = [corpus.audio_column, corpus.id_column, corpus.text_column]
    seen: set[str] = set()
    for row in iter_parquet_rows(urls, limit=_ROW_LIMIT, columns=columns):
        item_id = str(row.get(corpus.id_column))
        text = str(row.get(corpus.text_column) or "").strip()
        audio = row.get(corpus.audio_column)
        audio_bytes = audio.get("bytes") if isinstance(audio, dict) else None
        if item_id in seen or not text or not audio_bytes:
            continue
        if wanted is not None and item_id not in wanted:
            continue
        seen.add(item_id)
        yield SourceClip(item_id=item_id, text=text, audio_bytes=audio_bytes)
        if wanted is not None and len(seen) == len(wanted):
            return


def parse_session_segments(metadata: bytes) -> list[SessionSegment]:
    """Parse the gzipped ``|``-separated VoxPopuli ASR metadata.

    The audio id is ``<session_id>-<id_>``, the id the Hugging Face export
    uses. A segment with an empty transcript is kept with the split
    ``"<split>-untranscribed"``, so it ends a run of test segments.
    """
    text = gzip.decompress(metadata).decode("utf-8")
    segments: list[SessionSegment] = []
    for row in csv.DictReader(io.StringIO(text), delimiter="|"):
        split = row["split"] if row["original_text"].strip() else f"{row['split']}-untranscribed"
        segments.append(
            SessionSegment(
                audio_id=f"{row['session_id']}-{row['id_']}",
                session_id=row["session_id"],
                split=split,
                start_seconds=float(row["start_time"]),
                end_seconds=float(row["end_time"]),
            )
        )
    return segments
